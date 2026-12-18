from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import time

from lib.types import Action, Request, Result, Settings


@dataclass
class Job:
    request: Request
    arrived: float
    future: asyncio.Future
    admitted: float | None = None
    task: asyncio.Task | None = None
    timer: asyncio.Task | None = None
    action: Action | None = None
    done: bool = False


class Scheduler:
    """Admission control outside vLLM. Lowering a cap never kills admitted work."""

    def __init__(self, backend, settings: Settings, recorder, clock=time.monotonic):
        self.backend, self.settings, self.recorder, self.clock = backend, settings, recorder, clock
        self.action = Action(settings.initial_agent_limit, True)
        self.queues = {"ide": deque(), "agent": deque()}
        self.running: dict[str, Job] = {}
        self.jobs: dict[str, Job] = {}
        self.wakeup = asyncio.Event()
        self.closed = False
        self.dispatcher: asyncio.Task | None = None

    async def start(self):
        self.dispatcher = asyncio.create_task(self._dispatch())

    def apply(self, action: Action):
        if action.agent_limit not in self.settings.agent_limits:
            raise ValueError("action is outside the shared action space")
        self.action = action
        self.wakeup.set()

    def submit(self, request: Request, arrived: float | None = None) -> asyncio.Future:
        if self.closed or request.id in self.jobs:
            raise ValueError("scheduler closed or duplicate request id")
        job = Job(request, self.clock() if arrived is None else arrived,
                  asyncio.get_running_loop().create_future())
        self.jobs[request.id] = job
        self.recorder.arrival(request, job.arrived)
        if self.pending_count >= self.settings.max_queue:
            self._finish(job, "rejected", error="admission queue full")
        else:
            self.queues[request.kind].append(job)
            job.timer = asyncio.create_task(self._deadline(job))
            self.wakeup.set()
        return job.future

    @property
    def pending_count(self):
        return sum(not job.done for queue in self.queues.values() for job in queue)

    def cancel(self, request_id: str):
        job = self.jobs.get(request_id)
        if job and not job.done:
            self._finish(job, "cancelled")

    async def _deadline(self, job):
        request = job.request
        delay, status = request.timeout_s, "timeout"
        if request.cancel_after_s is not None and request.cancel_after_s < delay:
            delay, status = request.cancel_after_s, "cancelled"
        await asyncio.sleep(max(0, job.arrived + delay - self.clock()))
        if not job.done:
            self._finish(job, status)

    def _finish(self, job, status, generation=None, error=None):
        if job.done:
            return
        job.done = True
        current = asyncio.current_task()
        for task in (job.timer, job.task):
            if task is not None and task is not current and not task.done():
                task.cancel()
        # A cancelled stream retains its admission slot until the transport closes.
        if job.task is None:
            self.running.pop(job.request.id, None)
        request = job.request
        result = Result(
            request.id, request.kind, request.session_id, request.step, request.phase,
            job.arrived, job.admitted, generation.first_token_at if generation else None,
            self.clock(), status, request.input_tokens, request.output_tokens,
            generation.output_tokens if generation else 0,
            (job.action or self.action).to_dict(), error,
        )
        self.recorder.finish(result)
        if not job.future.done():
            job.future.set_result(result)
        self.wakeup.set()

    def _next(self):
        for queue in self.queues.values():
            while queue and queue[0].done:
                queue.popleft()
        if len(self.running) >= self.settings.concurrency:
            return None
        candidates = []
        for kind, queue in self.queues.items():
            if not queue:
                continue
            if kind == "agent" and sum(j.request.kind == "agent" for j in self.running.values()) >= self.action.agent_limit:
                continue
            candidates.append(queue[0])
        if not candidates:
            return None
        aged = [j for j in candidates if j.request.kind == "agent" and self.clock() - j.arrived >= self.settings.agent_max_wait_s]
        if aged:
            chosen = aged[0]
        elif self.action.ide_priority:
            chosen = min(candidates, key=lambda j: (j.request.kind != "ide", j.arrived))
        else:
            chosen = min(candidates, key=lambda j: j.arrived)
        self.queues[chosen.request.kind].popleft()
        return chosen

    async def _dispatch(self):
        while not self.closed or self.pending_count or self.running:
            self.wakeup.clear()
            while (job := self._next()) is not None:
                if self.clock() >= job.arrived + job.request.timeout_s:
                    self._finish(job, "timeout")
                    continue
                job.admitted, job.action = self.clock(), self.action
                self.running[job.request.id] = job
                job.task = asyncio.create_task(self._generate(job))
            if self.closed and not self.pending_count and not self.running:
                break
            await self.wakeup.wait()

    async def _generate(self, job):
        try:
            generation = await self.backend.generate(job.request)
            self._finish(job, "ok", generation)
        except asyncio.CancelledError:
            self._finish(job, "cancelled")
        except Exception as exc:
            self._finish(job, "error", error=str(exc)[:500])
        finally:
            self.running.pop(job.request.id, None)
            self.wakeup.set()

    def state(self):
        now = self.clock()
        ide_ages = [now - j.arrived for j in self.jobs.values() if j.request.kind == "ide" and not j.done]
        return {
            "queue_ide": sum(not j.done for j in self.queues["ide"]),
            "queue_agent": sum(not j.done for j in self.queues["agent"]),
            "inflight": len(self.running),
            "oldest_ide_ms": max(ide_ages, default=0) * 1000,
        }

    async def close(self):
        self.closed = True
        for job in list(self.jobs.values()):
            if not job.done:
                self._finish(job, "cancelled")
        tasks = [j.task for j in self.jobs.values() if j.task]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        timers = [j.timer for j in self.jobs.values() if j.timer]
        if timers:
            await asyncio.gather(*timers, return_exceptions=True)
        self.wakeup.set()
        if self.dispatcher:
            await self.dispatcher
