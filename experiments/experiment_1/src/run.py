"""Measure one vLLM configuration. Start the matching server before this command."""
import asyncio
from dataclasses import asdict
import json

from experiments.experiment_4.src.run import measure
from lib.datasets_generators.traces import PromptFactory
from lib.load_generators.replay import run_replay
from lib.runner import arguments, settings_for, workload
from .engine import configurations, backend_id


async def main():
    parser = arguments(__doc__)
    parser.add_argument("--index", type=int, choices=range(1, 9), required=True)
    args = parser.parse_args()
    settings = settings_for(args)
    engine = configurations()[args.index - 1]
    destination = args.out / "runs" / engine.name
    destination.mkdir(parents=True, exist_ok=False)
    factory = PromptFactory(args.tokenizer)
    quality = await measure(settings, args.out / "quality" / engine.name)
    profiles = {}
    for profile in ("ide", "agent", "mixed"):
        requests, duration, digest = workload(factory, args.out, profile, 15, settings.seed)
        profiles[profile] = await run_replay(requests, settings, "fixed", destination / profile,
                                             duration, backend_id=backend_id(engine), trace_hash=digest)
    record = {"name": engine.name, "engine": asdict(engine), "backend_id": backend_id(engine),
              "quality": quality, "profiles": profiles}
    (destination / "candidate.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
