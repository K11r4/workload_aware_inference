"""Common inputs for the single-GPU experiments, run from the repository root."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from lib.datasets_generators.traces import PromptFactory, read_jsonl, save_trace, scenario
from lib.load_generators.control import History
from lib.types import Action, Settings


def arguments(description, *, calibrated=False, quality=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--base-url", help="Dedicated test endpoint (the replay resets its prefix cache)")
    parser.add_argument("--out", type=Path, required=True, help="Fresh result directory")
    if not quality:
        parser.add_argument("--tokenizer", type=Path, required=True, help="Qwen tokenizer.json")
    if calibrated:
        parser.add_argument("--calibration", type=Path, default=Path("experiments/experiment_1/results"))
    return parser


def settings_for(args):
    settings = Settings(**json.loads(args.config.read_text()))
    return replace(settings, base_url=args.base_url) if args.base_url else settings


def workload(factory: PromptFactory, output, profile, duration, seed):
    phase_s = duration / 4 if profile == "dynamic" else duration
    requests, total = scenario(seed, phase_s, profile=profile)
    path = output / "traces" / f"{profile}.jsonl"
    save_trace(path, requests, {"seed": seed, "profile": profile, "duration_s": total})
    for request in requests:
        factory.materialize(request)
    return requests, total, hashlib.sha256(path.read_bytes()).hexdigest()


def calibrated_inputs(args):
    selected = json.loads((args.calibration / "selection.json").read_text())["selected"]
    factory = PromptFactory(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    seed = args.out / "seed-history.sqlite"
    history = History(seed)
    try:
        for row in read_jsonl(args.calibration / "seed-history.jsonl"):
            if row["backend_id"] != selected["backend_id"]:
                raise ValueError("Calibration history and selected backend differ")
            history.add(row["run_id"], row["observed_at"], row["backend_id"], Action(**row["action"]),
                        row["metrics"], row["safe"], row["switch_cost_s"])
    finally:
        history.close()
    return factory, selected["backend_id"], seed
