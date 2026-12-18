from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
import csv
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import random
import math

from tokenizers import Tokenizer

from lib.types import Request


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc


def load_trace(path: Path) -> list[Request]:
    requests = [Request(**row) for row in read_jsonl(path)]
    if len({r.id for r in requests}) != len(requests):
        raise ValueError("duplicate request ids")
    sessions = {}
    for r in requests:
        if r.session_id:
            sessions.setdefault(r.session_id, []).append(r)
    for session, steps in sessions.items():
        if sorted(r.step for r in steps) != list(range(len(steps))):
            raise ValueError(f"session {session}: steps must be contiguous from zero")
    return sorted(requests, key=lambda r: (r.arrival_s, r.id))


def save_trace(path: Path, requests, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for request in requests:
            stream.write(json.dumps(asdict(request), ensure_ascii=False) + "\n")
    if metadata is not None:
        metadata = {**metadata, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")


def transform_trace(requests, token_scale=1, time_scale=1, max_model_len=8192):
    """Explicit metadata-only scaling, preserving dependency and prefix identities."""
    if not all(math.isfinite(x) and x > 0 for x in (token_scale, time_scale)):
        raise ValueError("scales must be finite and positive")
    result = deepcopy(requests)
    for r in result:
        if r.prompt is not None:
            raise ValueError("scale metadata before materializing prompts")
        block_size = r.prefix_block_size * token_scale
        if r.prefix_blocks and (block_size < 1 or not float(block_size).is_integer()):
            raise ValueError("token scale must preserve an integral positive prefix-block size")
        r.prefix_block_size = max(1, int(block_size))
        r.input_tokens = max(1, math.ceil(r.input_tokens * token_scale))
        r.output_tokens = max(1, math.ceil(r.output_tokens * token_scale))
        if r.input_tokens + r.output_tokens > max_model_len:
            raise ValueError(f"{r.id}: transformed context exceeds {max_model_len}; no clipping performed")
        r.arrival_s *= time_scale
        r.think_s *= time_scale
        if r.cancel_after_s is not None:
            r.cancel_after_s *= time_scale
        r.provenance += f";transformed:tokens={token_scale},time={time_scale}"
    return result


class PromptFactory:
    """Length/prefix replay uses deterministic token IDs, never fabricated real prompts."""

    def __init__(self, tokenizer_path: Path):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        raw = json.loads(tokenizer_path.read_text())
        special = {x["id"] for x in raw.get("added_tokens", []) if x.get("special")}
        # A normal code-token pool keeps the generated input valid while varying prefix identity.
        code = "def compute(values):\n    result = []\n    for index, value in enumerate(values):\n        result.append(value + index)\n    return result\n"
        self.pool = sorted(set(self.tokenizer.encode(code, add_special_tokens=False).ids) - special)
        if len(self.pool) < 10:
            raise ValueError("tokenizer does not supply enough normal code tokens")
        self.blocks = {}

    def block(self, identity: str, size: int):
        key = identity, size
        if key not in self.blocks:
            rng = random.Random(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big"))
            self.blocks[key] = rng.choices(self.pool, k=size)
        return self.blocks[key]

    def materialize(self, request: Request, max_model_len=8192):
        if request.input_tokens + request.output_tokens > max_model_len:
            raise ValueError(f"{request.id}: context exceeds {max_model_len}; explicitly scale/filter the trace")
        if request.prompt is None:
            ids = []
            for block in request.prefix_blocks:
                ids.extend(self.block(str(block), request.prefix_block_size))
            if len(ids) < request.input_tokens:
                ids.extend(self.block("suffix:" + request.id, request.input_tokens - len(ids)))
            request.prompt = ids[:request.input_tokens]
        elif isinstance(request.prompt, str):
            actual = len(self.tokenizer.encode(request.prompt, add_special_tokens=False).ids)
            request.input_tokens = actual
            if actual + request.output_tokens > max_model_len:
                raise ValueError(f"{request.id}: text prompt exceeds context")
        elif len(request.prompt) != request.input_tokens:
            raise ValueError(f"{request.id}: prompt IDs do not match input_tokens")
        return request


def scenario(seed=42, phase_s=20, ide_rps=4, sessions=8, agent_output=128, profile="dynamic"):
    rng, requests = random.Random(seed), []
    phases = [("steady", ide_rps, 1024), ("ide_burst", ide_rps * 4, 1024),
              ("long_agents", ide_rps, 4096), ("return", ide_rps, 1024)]
    if profile != "dynamic":
        profiles = {"ide": ("ide", ide_rps, 0), "agent": ("agent", 0, 4096), "mixed": ("mixed", ide_rps, 2048)}
        phases = [profiles[profile]]
    total = phase_s * len(phases)
    for index, (name, rate, _) in enumerate(phases):
        t = index * phase_s
        while rate:
            t += rng.expovariate(rate)
            if t >= (index + 1) * phase_s:
                break
            i = len(requests)
            requests.append(Request(
                f"ide-{i}", "ide", t, 512, 16, phase=name,
                prefix_blocks=[f"ide-file-{i % 8}"],
                cancel_after_s=0.12 if rng.random() < 0.1 else None,
                timeout_s=10,
            ))
    if profile != "ide":
        for session in range(sessions):
            start = session * min(0.1, phase_s / max(1, sessions))
            for step in range(max(2, int(total / 2))):
                planned = start + step * 2
                if planned >= total:
                    break
                index = min(int(planned / phase_s), len(phases) - 1)
                name, _, length = phases[index]
                requests.append(Request(
                    f"agent-{session}-{step}", "agent", planned, length, agent_output,
                    session_id=f"session-{session}", step=step, think_s=0 if step == 0 else 0.2,
                    prefix_blocks=[f"session-{session}-block-{b}" for b in range(max(1, length // 512 - 1))],
                    phase=name, timeout_s=30,
                ))
    return sorted(requests, key=lambda r: (r.arrival_s, r.id)), total


def _timestamp(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def import_trace(path: Path, source: str, limit: int = 1000, kind="agent", audit=None):
    """Normalize public metadata without claiming it contains code or missing session IDs."""
    if limit < 1:
        raise ValueError("limit must be positive")
    requests = []
    audit = audit if audit is not None else {}
    audit.update(skipped_sessions=[], skipped_rows=0)
    if source == "azure":
        with path.open() as stream:
            rows = csv.DictReader(stream)
            for i, row in enumerate(rows):
                if i >= limit:
                    break
                requests.append(Request(f"azure-{i}", kind, _timestamp(row["TIMESTAMP"]),
                    int(row["ContextTokens"]), max(1, int(row["GeneratedTokens"])), provenance="azure-metadata"))
    elif source == "mooncake":
        for i, row in enumerate(read_jsonl(path)):
            if i >= limit:
                break
            requests.append(Request(f"mooncake-{i}", kind, float(row["timestamp"]) / 1000,
                int(row["input_length"]), max(1, int(row["output_length"])),
                prefix_blocks=[f"mooncake:{x}" for x in row["hash_ids"]], provenance="mooncake-metadata"))
    elif source == "copilot":
        for session in read_jsonl(path):
            if len(requests) >= limit:
                break
            calls = sorted((call for turn in session["turns"] for call in turn["llm_calls"]), key=lambda r: r["timestamp"])
            invalid = [c for c in calls if any(c["tokens"].get(k) is None or c["tokens"][k] <= 0 for k in ("prompt", "completion"))]
            overlap = any(_timestamp(b["timestamp"]) < _timestamp(a["timestamp"]) + float(a["duration_ms"]) / 1000
                          for a, b in zip(calls, calls[1:]))
            if invalid or overlap:
                # Do not invent token lengths or turn concurrent calls into a serial chain.
                audit["skipped_sessions"].append({"session_id": str(session["session_id"]),
                    "reason": "missing/nonpositive token lengths" if invalid else "overlapping calls", "calls": len(calls)})
                audit["skipped_rows"] += len(calls)
                continue
            previous_end, previous_blocks = None, []
            for step, call in enumerate(calls):
                # Limit only between sessions: never silently truncate a dependency chain.
                timestamp = _timestamp(call["timestamp"])
                tokens = call["tokens"]
                length, cached = int(tokens["prompt"]), int(tokens.get("cached") or 0)
                blocks = previous_blocks[:min(len(previous_blocks), cached // 512)]
                while len(blocks) < length // 512:
                    blocks.append(f"copilot:{session['session_id']}:{step}:{len(blocks)}")
                requests.append(Request(
                    f"copilot-{session['session_id']}-{step}", "agent", timestamp, length, int(tokens["completion"]),
                    session_id=str(session["session_id"]), step=step,
                    think_s=max(0, timestamp - previous_end) if previous_end is not None else 0,
                    prefix_blocks=blocks, provenance="copilot-metadata-estimated-prefix",
                    cancel_after_s=float(call["duration_ms"]) / 1000 if call.get("result") == "UserCancel" else None,
                ))
                previous_end, previous_blocks = timestamp + float(call["duration_ms"]) / 1000, blocks
    elif source == "tracelab":
        sessions = {}
        selected = set()
        # Read all rows for the selected sessions; preserve whole dependency chains.
        for row in read_jsonl(path):
            session = str(row["session_id"])
            if session not in selected and len(selected) < limit:
                selected.add(session)
            if session in selected:
                sessions.setdefault(session, []).append(row)
        for session, rows in sessions.items():
            previous_end, previous_blocks = None, []
            for row in sorted(rows, key=lambda x: x["round_index"]):
                events = row["timing_events"]
                outputs = [_timestamp(e["timestamp"]) for e in events if e["event_type"] in ("text", "reasoning", "tool_call")]
                if not outputs:
                    audit["skipped_rows"] += 1
                    continue  # No observable LLM output: cannot infer an invocation duration.
                inputs = [_timestamp(e["timestamp"]) for e in events if e["event_type"] in ("user_message", "tool_result") and _timestamp(e["timestamp"]) <= min(outputs)]
                if not inputs:
                    audit["skipped_rows"] += 1
                    continue
                timestamp = max(inputs)
                if previous_end is not None and timestamp < previous_end:
                    raise ValueError(f"TraceLab session {session} has overlapping rounds; do not silently serialize them")
                step = sum(r.session_id == session for r in requests)
                length, cached = int(row["input_tokens_total"]), int(row["prefix_tokens"])
                blocks = previous_blocks[:min(len(previous_blocks), cached // 512)]
                while len(blocks) < length // 512:
                    blocks.append(f"tracelab:{session}:{step}:{len(blocks)}")
                requests.append(Request(f"tracelab-{session}-{step}", "agent", timestamp, max(1, length), max(1, int(row["output_tokens"])),
                    session_id=session, step=step, think_s=max(0, timestamp - previous_end) if previous_end is not None else 0,
                    prefix_blocks=blocks, provenance="tracelab-metadata-estimated-prefix"))
                previous_end, previous_blocks = max(outputs), blocks
    else:
        raise ValueError("source must be azure, mooncake, copilot or tracelab")
    if not requests:
        raise ValueError("trace contains no requests")
    offset = min(r.arrival_s for r in requests)
    for r in requests:
        r.arrival_s -= offset
    audit["requests"] = len(requests)
    audit["sessions"] = len({r.session_id for r in requests if r.session_id})
    audit["time_origin_epoch_s"] = offset
    return sorted(requests, key=lambda r: (r.arrival_s, r.id))
