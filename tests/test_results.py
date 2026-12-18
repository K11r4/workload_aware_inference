"""Offline checks for the exact pilot data distributed with this repository."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from experiments.experiment_1.src.engine import backend_id, configurations
from experiments.experiment_1.src.select import choose
from experiments.experiment_4.src.quality import PROBES
from lib.datasets_generators.traces import load_trace, read_jsonl, scenario
from lib.load_generators.metrics import percentile
from lib.types import Settings

ROOT = Path(__file__).resolve().parents[1] / "experiments"
CALIBRATION = ROOT / "experiment_1" / "results"


def read(path):
    return json.loads(path.read_text())


def test_archived_workloads_match_generator_and_checksums():
    traces = list(ROOT.glob("experiment_*/traces/*.jsonl"))
    assert len(traces) == 7
    for path in traces:
        meta = read(path.with_suffix(".jsonl.meta.json"))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
        if path.stem == "dynamic":
            expected, duration = scenario(43, 20, profile="dynamic")
        elif path.stem.startswith("sessions-"):
            expected, duration = scenario(42, 15, sessions=meta["offered_sessions"], profile="mixed")
        else:
            expected, duration = scenario(42, 15, profile=path.stem)
        assert meta["duration_s"] == duration
        assert load_trace(path) == expected


def test_archived_selection_and_code_checks():
    report = read(CALIBRATION / "selection.json")
    candidates = report["calibration"]
    selected, feasible = choose(candidates, Settings(**report["settings"]))
    assert feasible and selected == report["selected"]
    assert selected["backend_id"] == backend_id(configurations()[4])
    history = list(read_jsonl(CALIBRATION / "seed-history.jsonl"))
    assert len(history) == 11 and {r["backend_id"] for r in history} == {selected["backend_id"]}
    digest = hashlib.sha256(json.dumps(PROBES, sort_keys=True).encode()).hexdigest()
    for engine, candidate in zip(configurations(), candidates, strict=True):
        assert candidate["backend_id"] == backend_id(engine)
        for profile in ("ide", "agent", "mixed"):
            summary = read(CALIBRATION / "runs" / engine.name / profile / "summary.json")
            assert summary == candidate["profiles"][profile]
        quality = read(ROOT / "experiment_4" / "results" / engine.name / "quality.json")
        assert quality["probe_sha256"] == digest
        assert len(quality["results"]) == len(PROBES)
        assert quality["expression_match_rate"] == candidate["quality"]["expression_match_rate"]


def test_request_logs_match_summaries():
    summaries = list(ROOT.glob("experiment_*/results/runs/**/summary.json"))
    assert len(summaries) == read(ROOT / "audit.json")["completed_runs"] == 34
    totals = Counter()
    for path in summaries:
        summary = read(path)
        manifest = read(path.parent / "manifest.json")
        requests = list(read_jsonl(path.parent / "requests.jsonl"))
        counts = Counter(r["status"] for r in requests)
        assert counts == summary["status_counts"]
        assert len(requests) == summary["completed"] == summary["arrivals"]
        assert len(requests) + sum(summary["skipped"].values()) == manifest["requests_in_trace"]
        ide = [r["latency_ms"] for r in requests if r["kind"] == "ide" and r["status"] == "ok"]
        assert percentile(ide) == summary["ide_p95_ms"]
        assert not summary["failed_requests"] and not summary["unfinished_requests"]
        totals.update(counts)
    assert totals == {"ok": 4991, "cancelled": 452}


def test_dynamic_policies_share_inputs_but_complete_different_step_counts():
    experiment = ROOT / "experiment_2"
    digest = read(experiment / "traces" / "dynamic.jsonl.meta.json")["sha256"]
    seeds = set()
    for folder in (experiment / "results" / "runs").glob("repeat-*"):
        manifest = read(folder / "manifest.json")
        seeds.add(manifest["seed_history_sha256"])
        assert manifest["trace_sha256"] == digest
        agents = [r for r in read_jsonl(folder / "requests.jsonl") if r["kind"] == "agent"]
        expected = 208 if manifest["policy"] == "fixed" else 320
        assert sum(r["status"] == "ok" for r in agents) == expected
        assert read(folder / "summary.json")["skipped"]["after_duration"] == 320 - expected
    assert len(seeds) == 1 and None not in seeds
