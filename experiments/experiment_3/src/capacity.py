import hashlib
import json

from lib.load_generators.replay import run_replay
from lib.datasets_generators.traces import save_trace, scenario


async def capacity_run(factory, settings, output, backend_id, seed_history=None,
                       session_counts=(4, 8, 16), duration_s=20, ide_rps=4):
    """Increase offered sessions at fixed IDE rate; report only the tested feasible points."""
    rows = []
    for count in session_counts:
        if count < 1:
            raise ValueError("session counts must be positive")
        requests, duration = scenario(settings.seed, duration_s, ide_rps, count, profile="mixed")
        trace = output / "traces" / f"sessions-{count}.jsonl"
        save_trace(trace, requests,
                   {"offered_sessions": count, "ide_rps": ide_rps, "duration_s": duration})
        for request in requests:
            factory.materialize(request)
        for policy in ("fixed", "threshold"):
            summary = await run_replay(requests, settings, policy, output / "runs" / f"sessions-{count}-{policy}",
                                       duration, backend_id, seed_history,
                                       trace_hash=hashlib.sha256(trace.read_bytes()).hexdigest())
            feasible = (
                summary["ide_samples"] >= settings.min_ide_samples and not summary["ide_violation"]
                and summary["ide_violation_window_fraction"] == 0
                and summary["failure_rate"] <= settings.max_failure_rate
                and summary["min_session_steps_per_min"] is not None
                and summary["min_session_steps_per_min"] >= settings.min_agent_steps_per_min
            )
            rows.append({"offered_sessions": count, "policy": policy, "feasible": feasible, "summary": summary})
    result = {"points": rows, "max_feasible_tested_sessions": {
        policy: max((r["offered_sessions"] for r in rows if r["policy"] == policy and r["feasible"]), default=None)
        for policy in ("fixed", "threshold")}, "claim": "maximum among tested points; not an extrapolated capacity limit"}
    (output / "capacity.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
