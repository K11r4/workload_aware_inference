import asyncio
import time

import pytest

from lib.load_generators.metrics import Recorder
from lib.load_generators.scheduler import Scheduler
from lib.types import Action, Generation, Request, Settings


class ControlledBackend:
    def __init__(self):
        self.started = []
        self.gates = {}
        self.active = set()
        self.cancelled = set()

    async def generate(self, request):
        self.started.append(request.id)
        self.active.add(request.id)
        self.gates[request.id] = asyncio.Event()
        try:
            await self.gates[request.id].wait()
            return Generation("ok", 2, time.monotonic())
        except asyncio.CancelledError:
            self.cancelled.add(request.id)
            await asyncio.sleep(0.01)  # Simulate closing the upstream stream.
            raise
        finally:
            self.active.remove(request.id)


async def eventually(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


def req(name, kind="agent", **kwargs):
    return Request(name, kind, 0, 10, 2, prompt=[1] * 10, **kwargs)


async def test_cap_backoff_does_not_cancel_inflight_and_ide_bypasses_blocked_agents():
    backend = ControlledBackend()
    settings = Settings(concurrency=3, agent_limits=(1, 2), initial_agent_limit=2)
    recorder = Recorder(settings)
    scheduler = Scheduler(backend, settings, recorder)
    await scheduler.start()
    try:
        a = scheduler.submit(req("a"))
        b = scheduler.submit(req("b"))
        await eventually(lambda: len(backend.started) == 2)
        scheduler.apply(Action(1, True))
        c = scheduler.submit(req("c"))
        ide = scheduler.submit(req("ide", "ide"))
        await eventually(lambda: "ide" in backend.started)
        assert "c" not in backend.started and not backend.cancelled
        backend.gates["a"].set()
        await a
        await asyncio.sleep(0.01)
        assert "c" not in backend.started
        backend.gates["b"].set()
        await b
        await eventually(lambda: "c" in backend.started)
        backend.gates["c"].set()
        backend.gates["ide"].set()
        assert (await c).status == (await ide).status == "ok"
    finally:
        await scheduler.close()


async def test_timeout_in_queue_counts_wait_and_does_not_reach_backend():
    backend = ControlledBackend()
    settings = Settings(concurrency=1, agent_limits=(1,), initial_agent_limit=1)
    recorder = Recorder(settings)
    scheduler = Scheduler(backend, settings, recorder)
    await scheduler.start()
    try:
        scheduler.submit(req("blocker"))
        await eventually(lambda: "blocker" in backend.started)
        result = await scheduler.submit(req("waiting", "ide", timeout_s=0.03))
        assert result.status == "timeout" and result.admitted_at is None
        assert result.latency_ms >= 25 and "waiting" not in backend.started
    finally:
        await scheduler.close()


async def test_cancellation_releases_transport_before_reusing_slot():
    backend = ControlledBackend()
    settings = Settings(concurrency=1, agent_limits=(1,), initial_agent_limit=1)
    scheduler = Scheduler(backend, settings, Recorder(settings))
    await scheduler.start()
    try:
        a = scheduler.submit(req("cancel", cancel_after_s=0.02))
        await eventually(lambda: "cancel" in backend.started)
        b = scheduler.submit(req("next"))
        assert (await a).status == "cancelled"
        assert "next" not in backend.started
        await eventually(lambda: "next" in backend.started)
        assert "cancel" not in backend.active
        backend.gates["next"].set()
        await b
    finally:
        await scheduler.close()


async def test_bounded_queue_rejection_and_shutdown_leave_no_jobs():
    backend = ControlledBackend()
    settings = Settings(concurrency=1, max_queue=1, agent_limits=(1,), initial_agent_limit=1)
    recorder = Recorder(settings)
    scheduler = Scheduler(backend, settings, recorder)
    await scheduler.start()
    scheduler.submit(req("running"))
    await eventually(lambda: "running" in backend.started)
    queued = scheduler.submit(req("queued"))
    rejected = await scheduler.submit(req("overflow"))
    assert rejected.status == "rejected"
    await scheduler.close()
    assert (await queued).status == "cancelled"
    assert not backend.active
    assert len(recorder.results) == 3
