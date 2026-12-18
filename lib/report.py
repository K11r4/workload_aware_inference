from __future__ import annotations

import csv
import json
from pathlib import Path

FIELDS = ("run", "policy", "backend_id", "ide_p95_ms", "ide_violation_window_fraction",
          "ide_deadline_success_fraction", "agent_steps_per_min_per_session", "min_session_steps_per_min",
          "failure_rate", "cancelled_requests", "action_changes", "safety_rollbacks", "warmup_s")


def report(root: Path, destination: Path, plots=True):
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for file in sorted(root.rglob("summary.json")):
        row = json.loads(file.read_text())
        rows.append({"run": str(file.parent.relative_to(root)), **row})
    if not rows:
        raise ValueError("no completed runs found")
    with (destination / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (destination / "comparison.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    if plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=(max(8, len(rows) * 0.7), 10), constrained_layout=True)
        for axis, key, label in zip(axes, (
            "ide_p95_ms", "agent_steps_per_min_per_session", "failure_rate",
        ), ("IDE end-to-end p95 (ms)", "Agent steps / active session / minute", "Failure fraction")):
            x = list(range(len(rows)))
            values = [row.get(key) for row in rows]
            axis.bar(x, [v if v is not None else 0 for v in values], color=["#2463A6" if r.get("policy") == "fixed" else "#C76C21" for r in rows])
            for i, value in enumerate(values):
                if value is None:
                    axis.text(i, 0, "N/A", ha="center", va="bottom")
                elif value == 0:
                    axis.text(i, 0, "0", ha="center", va="bottom")
            axis.set_ylim(bottom=0, top=max([v or 0 for v in values], default=0) * 1.12 or 0.01)
            axis.set_ylabel(label)
            axis.set_xticks(x, [row["run"] for row in rows], rotation=30, ha="right")
            axis.grid(axis="y", alpha=0.2)
        fig.suptitle("Single-H100 pilot — descriptive measurements, not a significance claim")
        fig.savefig(destination / "comparison.png", dpi=160)
        fig.savefig(destination / "comparison.pdf")
        plt.close(fig)
        # One time series per run exposes burst response and recovery, rather than only averages.
        for row in rows:
            path = root / row["run"] / "windows.jsonl"
            if not path.exists():
                continue
            windows = [json.loads(line) for line in path.read_text().splitlines()]
            fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
            at = [w["at_s"] for w in windows]
            axes[0].plot(at, [w["ide_p95_ms"] for w in windows], marker=".")
            manifest_path = path.with_name("manifest.json")
            if manifest_path.exists():
                settings = json.loads(manifest_path.read_text())["settings"]
                axes[0].axhline(settings["ide_p95_slo_ms"], color="#B33A3A", linestyle="--", label="IDE SLO")
                axes[0].legend(loc="upper right")
                axes[2].axhline(settings["min_agent_steps_per_min"], color="#B33A3A", linestyle="--")
            axes[0].set_ylabel("IDE p95 (ms)")
            axes[1].step(at, [w["action"]["agent_limit"] for w in windows], where="post")
            axes[1].set_ylabel("Agent in-flight cap")
            axes[2].plot(at, [w["agent_steps_per_min_per_session"] for w in windows], marker=".")
            axes[2].set_ylabel("Steps/session/min")
            axes[2].set_xlabel("Elapsed seconds")
            fig.suptitle(row["run"])
            fig.savefig(destination / (row["run"].replace("/", "_") + ".png"), dpi=160)
            plt.close(fig)
    return rows
