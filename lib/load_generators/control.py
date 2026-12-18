from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3

from lib.types import Action, Settings

PROFILE_KEYS = ("ide_rps", "agent_rps", "mean_input_tokens", "mean_output_tokens", "active_sessions")


def profile(metrics):
    return {key: metrics.get(key, 0) for key in PROFILE_KEYS}


class History:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY, run_id TEXT, observed_at REAL, backend_id TEXT,
            profile TEXT, action TEXT, metrics TEXT, safe INTEGER, switch_cost_s REAL)""")
        self.db.commit()

    def add(self, run_id, observed_at, backend_id, action, metrics, safe, switch_cost_s=0):
        self.db.execute("INSERT INTO observations VALUES(NULL,?,?,?,?,?,?,?,?)", (
            run_id, observed_at, backend_id, json.dumps(profile(metrics)),
            json.dumps(action.to_dict()), json.dumps(metrics, allow_nan=False), int(safe), switch_cost_s,
        ))
        self.db.commit()

    def nearest(self, metrics, at, backend_id, max_distance=0.4):
        """Only already-observed, compatible, safe measurements can influence a decision."""
        wanted = profile(metrics)
        candidates = []
        for observed_at, p, a, m in self.db.execute(
            "SELECT observed_at,profile,action,metrics FROM observations WHERE safe=1 AND observed_at<=? AND backend_id=?",
            (at, backend_id),
        ):
            previous = json.loads(p)
            distance = sum(abs(math.log1p(wanted[k]) - math.log1p(previous[k])) for k in PROFILE_KEYS) / len(PROFILE_KEYS)
            if distance <= max_distance:
                row = json.loads(m)
                candidates.append((distance, -(row.get("agent_steps_per_min_per_session") or 0), -observed_at, Action(**json.loads(a))))
        return min(candidates, key=lambda x: x[:3])[-1] if candidates else None

    def close(self):
        self.db.close()


class Controller:
    """Fixed and AIMD-style threshold policies share actions, history and change budgets."""

    def __init__(self, name: str, settings: Settings, history: History, backend_id: str):
        if name not in ("fixed", "threshold"):
            raise ValueError("pilot policies are fixed and threshold; no LLM is used")
        self.name, self.settings, self.history, self.backend_id = name, settings, history, backend_id
        self.current = Action(settings.initial_agent_limit, True)
        self.last_safe = Action(settings.agent_limits[0], True)
        self.stable = self.changes = self.rollbacks = 0
        self.probing = False
        self.previous_metrics = None

    def safe(self, metrics):
        s = self.settings
        return (
            metrics["ide_samples"] >= s.min_ide_samples
            and not metrics["ide_violation"]
            and metrics["failure_rate"] <= s.max_failure_rate
            and not metrics["progress_violation"]
            and not metrics.get("mixed_actions", False)
        )

    def decide(self, metrics, at):
        s, before = self.settings, self.current
        bad = metrics["ide_violation"] or metrics["failure_rate"] > s.max_failure_rate
        memory_pressure = (metrics.get("kv_cache_usage") or 0) > 0.92
        enough = metrics["ide_samples"] >= s.min_ide_samples
        headroom = enough and not metrics.get("telemetry_error") and metrics["ide_p95_ms"] < s.headroom * s.ide_p95_slo_ms
        reason, chosen, rollback = "hold", before, False
        if self.name == "fixed":
            return before, {"reason": "fixed baseline", "changed": False, "budget_used": 0}
        if self.safe(metrics):
            self.last_safe, self.probing = before, False
        if bad or memory_pressure:
            self.stable = 0
            if self.probing:
                chosen, reason, rollback = self.last_safe, "rollback after failed probe", True
                self.probing = False
            else:
                smaller = [x for x in s.agent_limits if x <= max(1, before.agent_limit // 2)]
                chosen, reason = Action(smaller[-1] if smaller else s.agent_limits[0], True), "latency/failure/KV backoff"
                known = self.history.nearest(metrics, at, self.backend_id)
                if known and known.agent_limit <= chosen.agent_limit and known.agent_limit in s.agent_limits:
                    chosen, reason = known, "reuse safe action on similar load"
        elif headroom:
            self.stable += 1
            if self.stable >= s.stable_windows:
                bigger = [x for x in s.agent_limits if x > before.agent_limit]
                if bigger and metrics["active_sessions"]:
                    chosen, reason = Action(bigger[0], True), "probe one higher admission limit"
                    known = self.history.nearest(metrics, at, self.backend_id)
                    if known and before.agent_limit < known.agent_limit <= bigger[0]:
                        chosen, reason = known, "reuse safe action on returning load"
                self.stable = 0
        else:
            self.stable = 0
        if chosen != before:
            if self.changes >= s.max_changes and not rollback:
                # Safety backoff is allowed after the exploration budget is exhausted.
                if bad or memory_pressure:
                    chosen, reason, rollback = Action(s.agent_limits[0], True), "budget exhausted: conservative fallback", True
                else:
                    chosen, reason = before, "change budget exhausted"
            if chosen != before:
                if rollback:
                    self.rollbacks += 1
                else:
                    self.changes += 1
                self.probing = chosen.agent_limit > before.agent_limit
        self.current = chosen
        return chosen, {
            "reason": reason, "changed": chosen != before, "rollback": rollback,
            "budget_used": self.changes, "safety_rollbacks": self.rollbacks,
            "before_action": before.to_dict(), "after_action": chosen.to_dict(),
            "before_metrics": self.previous_metrics, "after_metrics": metrics,
        }
