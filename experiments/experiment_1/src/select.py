"""Select the backend using calibration only and export the initial controller history."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

from lib.types import Settings
from .engine import configurations


def choose(candidates, settings):
    baseline = next(c["quality"]["expression_match_rate"] for c in candidates
                    if c["engine"]["kv_cache_dtype"] == "auto")

    def rank(candidate):
        mixed = candidate["profiles"]["mixed"]
        feasible = (not mixed["ide_violation"] and not mixed["progress_violation"]
                    and mixed["failure_rate"] <= settings.max_failure_rate
                    and candidate["quality"]["expression_match_rate"] >= baseline)
        return (not feasible, mixed["ide_violation_window_fraction"] or 0, mixed["failure_rate"],
                -(mixed["agent_steps_per_min_per_session"] or 0), mixed["ide_p95_ms"] or 1e9)

    selected = min(candidates, key=rank)
    return selected, not rank(selected)[0]


def export_history(folder, destination):
    with destination.open("w") as stream:
        for profile in ("ide", "agent", "mixed"):
            source = (folder / profile / "history.sqlite").resolve().as_uri() + "?mode=ro"
            db = sqlite3.connect(source, uri=True)
            db.row_factory = sqlite3.Row
            try:
                for record in db.execute("SELECT run_id,observed_at,backend_id,action,metrics,safe,switch_cost_s "
                                         "FROM observations ORDER BY id"):
                    row = dict(record)
                    for key in ("metrics", "action"):
                        row[key] = json.loads(row[key])
                    stream.write(json.dumps(row) + "\n")
            finally:
                db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    args = parser.parse_args()
    settings = Settings(**json.loads(args.config.read_text()))
    candidates = [json.loads((args.root / "runs" / c.name / "candidate.json").read_text())
                  for c in configurations()]
    selected, feasible = choose(candidates, settings)
    parameters = asdict(settings)
    parameters.pop("base_url")
    report = {"selected": selected, "feasible": feasible, "calibration": candidates,
              "settings": parameters, "selected_before_dynamic_test": True, "failures": []}
    export_history(args.root / "runs" / selected["name"], args.root / "seed-history.jsonl")
    (args.root / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": selected["name"], "feasible": feasible}))


if __name__ == "__main__":
    main()
