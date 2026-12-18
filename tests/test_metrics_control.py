from lib.load_generators.control import Controller, History
from lib.load_generators.metrics import Recorder, percentile
from lib.types import Action, Request, Result, Settings


def observation(**updates):
    return dict(ide_samples=20, ide_p95_ms=100, ide_violation=False, failure_rate=0,
                progress_violation=False, mixed_actions=False, active_sessions=4,
                ide_rps=5, agent_rps=2, mean_input_tokens=1000, mean_output_tokens=50,
                agent_steps_per_min_per_session=10, **updates)


def test_p95_includes_external_queue_and_zero_progress_sessions():
    settings = Settings(ide_p95_slo_ms=100)
    recorder = Recorder(settings, start=0)
    request = Request("ide", "ide", 0, 10, 2)
    recorder.arrival(request, 1)
    recorder.session_start("stalled", 0)
    recorder.session_start("active", 0)
    recorder.finish(Result("ide", "ide", None, 0, "test", 1, 1.15, 1.17, 1.2, "ok", 10, 2, 2))
    recorder.finish(Result("a", "agent", "active", 0, "test", 0, 0, 1, 2, "ok", 10, 2, 2))
    snapshot = recorder.snapshot(5, 5)
    assert round(snapshot["ide_p95_ms"]) == 200
    assert round(snapshot["ide_queue_p95_ms"]) == 150
    assert snapshot["ide_violation"]
    assert snapshot["min_session_steps_per_min"] == 0
    assert snapshot["agent_steps_per_min_per_session"] == 6


def test_failures_are_not_hidden_by_successful_latency():
    recorder = Recorder(Settings(), start=0)
    for i, status in enumerate(("ok", "timeout", "rejected", "cancelled")):
        recorder.arrival(Request(str(i), "ide", 0, 10, 2), 0)
        recorder.finish(Result(str(i), "ide", None, 0, "x", 0, None, None, 1, status, 10, 2))
    summary = recorder.summary(2)
    assert summary["failure_rate"] == 2 / 3
    assert summary["cancelled_requests"] == 1
    assert summary["ide_deadline_success_fraction"] == 1 / 3


def test_history_is_causal_and_backend_specific(tmp_path):
    history = History(tmp_path / "history.sqlite")
    metrics = observation()
    history.add("future", 100, "bf16", Action(4), metrics, True)
    history.add("other", 1, "fp8", Action(8), metrics, True)
    assert history.nearest(metrics, 50, "bf16") is None
    assert history.nearest(metrics, 100, "bf16") == Action(4)
    history.close()


def test_controller_backoff_probe_and_rollback(tmp_path):
    settings = Settings(agent_limits=(1, 2, 4, 8), initial_agent_limit=2, stable_windows=1)
    history = History(tmp_path / "h.sqlite")
    controller = Controller("threshold", settings, history, "engine")
    action, decision = controller.decide(observation(), 1)
    assert action.agent_limit == 4 and decision["changed"]
    bad = observation()
    bad.update(ide_violation=True, ide_p95_ms=2000)
    action, decision = controller.decide(bad, 2)
    assert action.agent_limit == 2 and decision["rollback"]
    action, _ = controller.decide(bad, 3)
    assert action.agent_limit == 1
    history.close()


def test_missing_samples_and_telemetry_never_trigger_growth(tmp_path):
    history = History(tmp_path / "h.sqlite")
    settings = Settings(stable_windows=1)
    controller = Controller("threshold", settings, history, "engine")
    metrics = observation()
    metrics.update(ide_samples=0, ide_p95_ms=None)
    assert controller.decide(metrics, 1)[0].agent_limit == 4
    metrics.update(ide_samples=20, ide_p95_ms=10, telemetry_error="down")
    assert controller.decide(metrics, 2)[0].agent_limit == 4
    history.close()


def test_budget_does_not_prevent_safety_fallback(tmp_path):
    history = History(tmp_path / "h.sqlite")
    controller = Controller("threshold", Settings(max_changes=0), history, "engine")
    bad = observation()
    bad.update(ide_violation=True, ide_p95_ms=2000)
    action, decision = controller.decide(bad, 1)
    assert action.agent_limit == 1 and decision["rollback"]
    assert controller.changes == 0
    history.close()
