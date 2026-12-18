from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from lib.types import Request, Result, Settings


def percentile(values, percentile=0.95):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * percentile) - 1)] if values else None


class Recorder:
    def __init__(self, settings: Settings, directory: Path | None = None, start: float = 0):
        self.settings, self.directory, self.start = settings, directory, start
        self.arrivals: list[tuple[Request, float]] = []
        self.results: list[Result] = []
        self.sessions: dict[str, list[float | None]] = {}
        self.windows: list[dict] = []
        self.handles = {}
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
            for name in ("requests", "windows", "decisions"):
                self.handles[name] = (directory / (name + ".jsonl")).open("w")

    def write(self, name, record):
        if name in self.handles:
            self.handles[name].write(json.dumps(record, allow_nan=False) + "\n")
            self.handles[name].flush()

    def arrival(self, request, when):
        self.arrivals.append((request, when))

    def session_start(self, session_id, when):
        self.sessions[session_id] = [when, None]

    def session_end(self, session_id, when):
        self.sessions[session_id][1] = when

    def finish(self, result):
        self.results.append(result)
        row = result.to_dict()
        for key in ("arrived_at", "admitted_at", "first_token_at", "finished_at"):
            if row[key] is not None:
                row[key] -= self.start
        self.write("requests", row)

    def snapshot(self, now, seconds, state=None, backend=None):
        begin = max(self.start, now - seconds)
        elapsed = max(now - begin, 1e-9)
        completed = [r for r in self.results if begin < r.finished_at <= now]
        arrivals = [(r, t) for r, t in self.arrivals if begin <= t < now]
        ide = [r for r in completed if r.kind == "ide" and r.status == "ok"]
        valid = [r for r in completed if r.status != "cancelled"]
        failed = [r for r in valid if r.status != "ok"]
        rates, session_seconds = [], 0.0
        for session_id, (start, end) in self.sessions.items():
            overlap = max(0, min(now, end if end is not None else now) - max(begin, start))
            if overlap:
                successes = sum(r.status == "ok" and r.session_id == session_id for r in completed)
                rates.append(60 * successes / overlap)
                session_seconds += overlap
        agent_steps = sum(r.kind == "agent" and r.status == "ok" for r in completed)
        row = {
            "at_s": now - self.start, "duration_s": elapsed,
            "arrivals": len(arrivals), "completed": len(completed),
            "ide_rps": sum(r.kind == "ide" for r, _ in arrivals) / elapsed,
            "agent_rps": sum(r.kind == "agent" for r, _ in arrivals) / elapsed,
            "mean_input_tokens": sum(r.input_tokens for r, _ in arrivals) / max(1, len(arrivals)),
            "mean_output_tokens": sum(r.output_tokens for r, _ in arrivals) / max(1, len(arrivals)),
            "ide_samples": len(ide), "ide_p95_ms": percentile([r.latency_ms for r in ide]),
            "ide_queue_p95_ms": percentile([r.queue_ms for r in ide]),
            "ide_ttft_p95_ms": percentile([1000 * (r.first_token_at - r.arrived_at) for r in ide if r.first_token_at is not None]),
            "failure_rate": len(failed) / max(1, len(valid)),
            "status_counts": dict(Counter(r.status for r in completed)),
            "active_sessions": len(rates), "session_seconds": session_seconds,
            "agent_steps": agent_steps,
            "agent_steps_per_min_per_session": 60 * agent_steps / session_seconds if session_seconds else None,
            "min_session_steps_per_min": min(rates) if rates else None,
            "output_tokens_per_s": sum(r.output_tokens for r in completed if r.status == "ok") / elapsed,
            "mixed_actions": len({json.dumps(r.action, sort_keys=True) for r in completed if r.admitted_at is not None}) > 1,
            **(state or {}), **(backend or {}),
        }
        row["ide_violation"] = bool(
            (row["ide_p95_ms"] is not None and row["ide_p95_ms"] > self.settings.ide_p95_slo_ms)
            or row.get("oldest_ide_ms", 0) > self.settings.ide_p95_slo_ms
            or any(r.kind == "ide" and r.status in ("timeout", "rejected", "error") for r in completed)
        )
        row["progress_violation"] = bool(rates and min(rates) < self.settings.min_agent_steps_per_min)
        return row

    def window(self, row):
        self.windows.append(row)
        self.write("windows", row)

    def summary(self, end):
        result = self.snapshot(end, end - self.start + 1e-6)
        eligible = [w for w in self.windows if w["ide_samples"] or w.get("oldest_ide_ms", 0) or w["ide_violation"]]
        ide_attempts = [r for r in self.results if r.kind == "ide" and r.status != "cancelled"]
        result.update(
            ide_violation_window_fraction=sum(w["ide_violation"] for w in eligible) / len(eligible) if eligible else None,
            measured_windows=len(eligible),
            ide_deadline_success_fraction=sum(r.status == "ok" and r.latency_ms <= self.settings.ide_p95_slo_ms for r in ide_attempts) / len(ide_attempts) if ide_attempts else None,
            failed_requests=sum(r.status in ("timeout", "rejected", "error") for r in self.results),
            cancelled_requests=sum(r.status == "cancelled" for r in self.results),
            unfinished_requests=len(self.arrivals) - len(self.results),
        )
        episodes, started = [], None
        for window in eligible:
            if window["ide_violation"] and started is None:
                started = window["at_s"]
            elif not window["ide_violation"] and started is not None:
                episodes.append({"start_s": started, "recovery_s": window["at_s"] - started, "censored": False})
                started = None
        if started is not None:
            episodes.append({"start_s": started, "recovery_s": end - self.start - started, "censored": True})
        result["recovery_episodes"] = episodes
        if self.directory:
            (self.directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result

    def close(self):
        for handle in self.handles.values():
            handle.close()
