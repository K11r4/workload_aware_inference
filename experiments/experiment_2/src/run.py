"""Compare fixed and threshold admission on the 80-second dynamic trace."""
import asyncio

from lib.load_generators.replay import compare
from lib.runner import arguments, calibrated_inputs, settings_for, workload


async def main():
    args = arguments(__doc__, calibrated=True).parse_args()
    settings = settings_for(args)
    factory, backend_id, seed = calibrated_inputs(args)
    requests, duration, digest = workload(factory, args.out, "dynamic", 80, settings.seed + 1)
    await compare(requests, settings, args.out / "runs", duration, repeats=2,
                  backend_id=backend_id, seed_history=seed, trace_hash=digest)


if __name__ == "__main__":
    asyncio.run(main())
