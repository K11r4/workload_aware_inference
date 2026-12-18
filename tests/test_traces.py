import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from lib.datasets_generators.traces import PromptFactory, import_trace, load_trace, save_trace, scenario, transform_trace
from lib.types import Request


def tokenizer_file(tmp_path):
    chars = list(dict.fromkeys("def compute(values):\n    result = []forindex,ainumeratevalues):return+_0123456789"))
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, **{c: i + 1 for i, c in enumerate(chars)}}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def test_deterministic_exact_length_and_prefix_identity(tmp_path):
    factory = PromptFactory(tokenizer_file(tmp_path))
    a = factory.materialize(Request("a", "ide", 0, 800, 16, prefix_blocks=["shared"]))
    b = factory.materialize(Request("b", "ide", 0, 800, 16, prefix_blocks=["shared"]))
    assert len(a.prompt) == len(b.prompt) == 800
    assert a.prompt[:512] == b.prompt[:512]
    assert a.prompt[512:] != b.prompt[512:]
    assert factory.materialize(Request("a", "ide", 0, 800, 16, prefix_blocks=["shared"])).prompt == a.prompt
    with pytest.raises(ValueError, match="context"):
        factory.materialize(Request("bad", "agent", 0, 8192, 100))


def test_scenario_round_trip_and_seed(tmp_path):
    a, duration = scenario(seed=1, phase_s=2, sessions=2)
    b, _ = scenario(seed=1, phase_s=2, sessions=2)
    assert a == b and duration == 8
    path = tmp_path / "trace.jsonl"
    save_trace(path, a)
    assert load_trace(path) == a
    assert {r.phase for r in a} == {"steady", "ide_burst", "long_agents", "return"}


def test_mooncake_keeps_milliseconds_and_does_not_invent_sessions(tmp_path):
    path = tmp_path / "moon.jsonl"
    rows = [{"timestamp": t, "input_length": 1000, "output_length": 10, "hash_ids": [1, i]} for i, t in enumerate((1000, 2500))]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    requests = import_trace(path, "mooncake")
    assert requests[1].arrival_s == 1.5
    assert all(r.session_id is None for r in requests)
    assert requests[0].prefix_blocks[0] == requests[1].prefix_blocks[0]


def test_copilot_keeps_dependencies_and_tool_pause(tmp_path):
    path = tmp_path / "copilot.jsonl"
    calls = [{"timestamp": f"2026-06-01T00:00:0{t}Z", "duration_ms": 1000,
              "tokens": {"prompt": 1024, "completion": 10, "cached": 512}} for t in (0, 3)]
    path.write_text(json.dumps({"session_id": "s", "turns": [{"llm_calls": calls}]}))
    requests = import_trace(path, "copilot", limit=1)
    assert len(requests) == 2  # A session is not cut in half by a row limit.
    assert requests[1].think_s == 2
    assert requests[0].prefix_blocks[0] == requests[1].prefix_blocks[0]


def test_copilot_audits_incomplete_and_concurrent_sessions(tmp_path):
    def call(t, prompt=1024):
        return {"timestamp": f"2026-06-01T00:00:0{t}Z", "duration_ms": 2000,
                "tokens": {"prompt": prompt, "completion": 10, "cached": None}}
    rows = [{"session_id": name, "turns": [{"llm_calls": calls}]} for name, calls in (
        ("missing", [call(0), call(3, None)]), ("parallel", [call(0), call(1)]), ("valid", [call(0), call(3)]))]
    path = tmp_path / "copilot.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    audit = {}
    requests = import_trace(path, "copilot", audit=audit)
    assert {r.session_id for r in requests} == {"valid"}
    assert audit["skipped_rows"] == 4
    assert len(audit["skipped_sessions"]) == 2
    assert requests[1].think_s == 1


def test_tracelab_reconstructs_completion_dependent_pause(tmp_path):
    rows = [{"session_id": "s", "round_index": i, "input_tokens_total": 1024,
             "prefix_tokens": 512, "output_tokens": 16, "timing_events": [
                 {"event_type": "user_message" if i == 0 else "tool_result", "timestamp": f"2026-06-01T00:00:0{start}Z"},
                 {"event_type": "tool_call", "timestamp": f"2026-06-01T00:00:0{end}Z"}]} for i, (start, end) in enumerate(((0, 2), (5, 6)))]
    path = tmp_path / "tracelab.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    requests = import_trace(path, "tracelab", limit=1)
    assert len(requests) == 2 and requests[1].think_s == 3
    assert requests[1].prefix_blocks[0] == requests[0].prefix_blocks[0]


def test_explicit_transform_preserves_dependencies_and_shared_prefixes():
    original = [Request("a", "agent", 10, 32768, 128, session_id="s", step=0, prefix_blocks=["p"]),
                Request("b", "agent", 20, 33000, 256, session_id="s", step=1, think_s=4, prefix_blocks=["p"])]
    result = transform_trace(original, 1 / 32, 0.1)
    assert result[0].input_tokens == 1024 and result[0].output_tokens == 4
    assert result[1].think_s == 0.4 and result[1].arrival_s == 2
    assert result[1].session_id == "s" and result[1].step == 1
    assert result[0].prefix_block_size == 16 and result[0].prefix_blocks == result[1].prefix_blocks
    assert original[0].input_tokens == 32768
    with pytest.raises(ValueError, match="no clipping"):
        transform_trace(original)
    with pytest.raises(ValueError, match="prefix-block"):
        transform_trace(original, 0.01)
