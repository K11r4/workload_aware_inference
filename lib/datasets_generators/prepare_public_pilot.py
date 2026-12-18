#!/usr/bin/env python3
"""Prepare an explicitly scaled TraceLab sample plus seeded IDE traffic."""
import argparse
import hashlib
from pathlib import Path

from lib.datasets_generators.traces import import_trace, save_trace, scenario, transform_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--agent-start-span", type=float, default=30)
    parser.add_argument("--token-scale", type=float, default=1 / 64)
    parser.add_argument("--ide-seed", type=int, default=45)
    parser.add_argument("--ide-rps", type=float, default=4)
    args = parser.parse_args()
    if not 0 < args.agent_start_span < args.duration or args.ide_rps < 0:
        parser.error("require 0 < agent-start-span < duration and nonnegative IDE rate")
    if args.out.exists():
        raise FileExistsError(args.out)
    audit = {}
    rows = import_trace(args.input, "tracelab", args.sessions, audit=audit)
    span = max(r.arrival_s for r in rows)
    scale = args.agent_start_span / max(span, 1)
    transformed = transform_trace(rows, args.token_scale, scale)
    ide, _ = scenario(args.ide_seed, args.duration, args.ide_rps, 0, profile="ide")
    requests = sorted(transformed + ide, key=lambda r: (r.arrival_s, r.id))
    save_trace(args.out, requests, {
        "source": "TraceLab v0.0.1 first selected sessions plus generated IDE arrivals",
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(), "import_audit": audit,
        "token_scale": args.token_scale, "time_scale": scale, "original_span_s": span,
        "transformed_arrival_span_s": args.agent_start_span, "ide_seed": args.ide_seed,
        "ide_rps": args.ide_rps, "duration_s": args.duration,
        "description": "Heavily scaled metadata workload; no claim of original traffic fidelity",
    })
    print(f"Prepared {len(requests)} requests, including {len(rows)} agent steps from {audit['sessions']} sessions")


if __name__ == "__main__":
    main()
