"""Compare both policies at 4, 8 and 16 offered sessions on the selected backend."""
import asyncio
import json

from lib.runner import arguments, calibrated_inputs, settings_for
from .capacity import capacity_run


async def main():
    args = arguments(__doc__, calibrated=True).parse_args()
    settings = settings_for(args)
    factory, backend_id, seed = calibrated_inputs(args)
    results = await capacity_run(factory, settings, args.out, backend_id, seed,
                                 session_counts=(4, 8, 16), duration_s=15, ide_rps=4)
    print(json.dumps(results["max_feasible_tested_sessions"]))


if __name__ == "__main__":
    asyncio.run(main())
