from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from .load_generators.replay import compare, run_replay
from .report import report
from .datasets_generators.traces import PromptFactory, import_trace, load_trace, save_trace, scenario, transform_trace
from .types import Settings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Single-H100 vLLM pilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("scenario", help="Generate a seeded burst/long-context/return workload")
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--phase-seconds", type=float, default=20)
    generate.add_argument("--ide-rps", type=float, default=4)
    generate.add_argument("--sessions", type=int, default=8)
    generate.add_argument("--agent-output", type=int, default=128)
    generate.add_argument("--profile", choices=("dynamic", "ide", "agent", "mixed"), default="dynamic")
    convert = commands.add_parser("import-trace", help="Normalize public length/timing metadata")
    convert.add_argument("source", choices=("azure", "mooncake", "copilot", "tracelab"))
    convert.add_argument("input", type=Path)
    convert.add_argument("--out", type=Path, required=True)
    convert.add_argument("--limit", type=int, default=1000)
    convert.add_argument("--kind", choices=("ide", "agent"), default="agent")
    scale = commands.add_parser("transform-trace", help="Explicitly scale metadata lengths and timing; never clip")
    scale.add_argument("input", type=Path)
    scale.add_argument("--out", type=Path, required=True)
    scale.add_argument("--token-scale", type=float, required=True)
    scale.add_argument("--time-scale", type=float, required=True)
    scale.add_argument("--max-model-len", type=int, default=8192)
    for name in ("run", "compare"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--trace", type=Path, required=True)
        cmd.add_argument("--tokenizer", type=Path, required=True)
        cmd.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--duration", type=float, required=True)
        cmd.add_argument("--base-url")
        cmd.add_argument("--backend-id", default="external")
        cmd.add_argument("--seed-history", type=Path)
        cmd.add_argument("--max-model-len", type=int, default=8192)
        cmd.add_argument("--mode", choices=("stream", "batch"), default="stream")
        cmd.add_argument("--no-warmup", action="store_true")
        if name == "run":
            cmd.add_argument("--policy", choices=("fixed", "threshold"), default="fixed")
        else:
            cmd.add_argument("--repeats", type=int, default=2)
    render = commands.add_parser("report")
    render.add_argument("root", type=Path)
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "scenario":
        if args.phase_seconds <= 0 or args.ide_rps < 0 or args.sessions < 0:
            parser.error("phase duration must be positive and load nonnegative")
        requests, duration = scenario(args.seed, args.phase_seconds, args.ide_rps, args.sessions, args.agent_output, args.profile)
        save_trace(args.out, requests, {"source": "generated", "seed": args.seed, "duration_s": duration,
                                      "description": "length/prefix performance workload; not a coding-quality benchmark"})
        print(json.dumps({"requests": len(requests), "duration_s": duration, "path": str(args.out)}))
    elif args.command == "import-trace":
        audit = {}
        requests = import_trace(args.input, args.source, args.limit, args.kind, audit)
        save_trace(args.out, requests, {"source": args.source, "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                                      "source_contains_prompts": False, "requests": len(requests), "import_audit": audit})
        print(json.dumps({"requests": len(requests), "path": str(args.out)}))
    elif args.command == "transform-trace":
        requests = transform_trace(load_trace(args.input), args.token_scale, args.time_scale, args.max_model_len)
        save_trace(args.out, requests, {"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                   "token_scale": args.token_scale, "time_scale": args.time_scale, "max_model_len": args.max_model_len,
                   "source_contains_prompts": False, "description": "Transformed metadata workload; not original traffic."})
        print(json.dumps({"requests": len(requests), "path": str(args.out)}))
    elif args.command == "report":
        print(json.dumps({"runs": len(report(args.root, args.out, not args.no_plots)), "out": str(args.out)}))
    else:
        values = json.loads(args.config.read_text())
        if args.base_url:
            values["base_url"] = args.base_url
        settings = Settings(**values)
        requests = load_trace(args.trace)
        factory = PromptFactory(args.tokenizer)
        for request in requests:
            factory.materialize(request, args.max_model_len)
        kwargs = dict(backend_id=args.backend_id, seed_history=args.seed_history,
                      mode=args.mode, warmup=not args.no_warmup,
                      trace_hash=hashlib.sha256(args.trace.read_bytes()).hexdigest())
        if args.command == "compare":
            result = asyncio.run(compare(requests, settings, args.out, args.duration, args.repeats, **kwargs))
        else:
            result = asyncio.run(run_replay(requests, settings, args.policy, args.out, args.duration, **kwargs))
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
