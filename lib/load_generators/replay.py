from __future__ import annotations

import asyncio
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import time

from .backend import VLLMBackend
from .control import Controller, History
from .metrics import Recorder
from .scheduler import Scheduler
from lib.types import Request, Settings


async def run_replay(requests: list[Request], settings: Settings, policy: str, output: Path,
                     duration_s: float, backend_id="external", seed_history: Path | None = None,
                     mode="stream", warmup=True, backend=None, trace_hash=None):
    if duration_s <= 0 or mode not in ("stream", "batch"):
        raise ValueError("positive duration and stream/batch mode required")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite run {output}")
    output.mkdir(parents=True, exist_ok=True)
    requests = deepcopy(requests)
    if mode == "batch":
        for request in requests:
            request.arrival_s, request.session_id, request.step, request.cancel_after_s = 0, None, 0, None
    database = output / "history.sqlite"
    if seed_history:
        # A fresh copy per contender prevents later policies from seeing earlier test results.
        shutil.copy2(seed_history, database)
    history = History(database)
    controller = Controller(policy, settings, history, backend_id)
    own_backend = backend is None
    backend = backend or VLLMBackend(settings.base_url, settings.model, settings.concurrency)
    recorder = scheduler = None
    producers, control_task = [], None
    stop = asyncio.Event()
    started_wall = time.time()
    try:
        await backend.health()
        await backend.reset_cache()
        warm_start = time.monotonic()
        if warmup:
            # Identical representative prefill/decode warm-up for every policy/configuration.
            warm = []
            for kind in ("ide", "agent"):
                candidate = next((r for r in requests if r.kind == kind), None)
                if candidate:
                    warm.append(replace(candidate, output_tokens=min(8, candidate.output_tokens)))
            for request in warm:
                await asyncio.wait_for(backend.generate(request), timeout=60)
        warmup_s = time.monotonic() - warm_start
        initial_metrics = await backend.metrics()
        start = time.monotonic()
        recorder = Recorder(settings, output, start)
        scheduler = Scheduler(backend, settings, recorder)
        await scheduler.start()
        skipped = {"after_duration": 0, "dependency_failed": 0}

        async def submit_one(request, target):
            if target >= start + duration_s:
                skipped["after_duration"] += 1
                return None
            await asyncio.sleep(max(0, target - time.monotonic()))
            if time.monotonic() >= start + duration_s:
                skipped["after_duration"] += 1
                return None
            # The intended arrival is retained: client scheduling lag is not hidden.
            return await scheduler.submit(request, arrived=target)

        async def session(steps):
            steps = sorted(steps, key=lambda r: r.step)
            identifier = steps[0].session_id
            await asyncio.sleep(max(0, start + steps[0].arrival_s - time.monotonic()))
            if time.monotonic() >= start + duration_s:
                skipped["after_duration"] += len(steps)
                return
            recorder.session_start(identifier, time.monotonic())
            previous = None
            try:
                for index, request in enumerate(steps):
                    target = start + request.arrival_s if previous is None else previous.finished_at + request.think_s
                    # Generated phase changes are scheduled globally. Imported sessions retain
                    # completion-dependent steps and measured pauses, without replaying old model latency.
                    if request.provenance.split(";", 1)[0] == "synthetic":
                        target = max(target, start + request.arrival_s)
                    previous = await submit_one(request, target)
                    if previous is None:
                        skipped["after_duration"] += len(steps) - index - 1
                        break
                    if previous.status != "ok":
                        skipped["dependency_failed"] += len(steps) - index - 1
                        break
            finally:
                recorder.session_end(identifier, time.monotonic())

        last_window = start
        async def observe(final=False):
            nonlocal last_window
            telemetry_error = None
            try:
                metrics = await backend.metrics()
            except Exception as exc:
                metrics, telemetry_error = {}, str(exc)[:300]
            now = time.monotonic()
            row = recorder.snapshot(now, now - last_window, scheduler.state(), metrics)
            row.update(action=scheduler.action.to_dict(), telemetry_error=telemetry_error,
                       draining=now - start > duration_s + settings.window_s / 2)
            recorder.window(row)
            observed = time.time()
            safe = controller.safe(row) and telemetry_error is None
            history.add(output.name, observed, backend_id, scheduler.action, row, safe)
            if not final:
                before = time.monotonic()
                action, decision = controller.decide(row, observed)
                # Missing telemetry never justifies probing a larger admission limit.
                if telemetry_error and action.agent_limit > scheduler.action.agent_limit:
                    action = scheduler.action
                    controller.current = action
                    decision.update(changed=False, reason="telemetry unavailable: hold")
                scheduler.apply(action)
                decision.update(at_s=now - start, decision_cost_s=time.monotonic() - before)
                recorder.write("decisions", decision)
                controller.previous_metrics = row
            last_window = now

        async def control_loop():
            while True:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=settings.window_s)
                    return
                except asyncio.TimeoutError:
                    await observe()

        groups = defaultdict(list)
        for request in requests:
            if request.session_id:
                groups[request.session_id].append(request)
            else:
                producers.append(asyncio.create_task(submit_one(request, start + request.arrival_s)))
        producers.extend(asyncio.create_task(session(steps)) for steps in groups.values())
        control_task = asyncio.create_task(control_loop())
        await asyncio.gather(*producers)
        if mode == "stream":
            await asyncio.sleep(max(0, start + duration_s - time.monotonic()))
        stop.set()
        await control_task
        if time.monotonic() - last_window > 0.05:
            await observe(final=True)
        await scheduler.close()
        end = time.monotonic()
        summary = recorder.summary(end)
        summary.update(policy=policy, backend_id=backend_id, duration_requested_s=duration_s,
                       warmup_s=warmup_s, action_changes=controller.changes,
                       safety_rollbacks=controller.rollbacks, skipped=skipped)
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        parameters = asdict(settings)
        parameters.pop("base_url")
        manifest = {
            "settings": parameters, "policy": policy, "backend_id": backend_id,
            "mode": mode, "requests_in_trace": len(requests), "duration_s": duration_s,
            "started_at": started_wall, "finished_at": time.time(), "warmup_s": warmup_s,
            "trace_sha256": trace_hash,
            "seed_history_sha256": hashlib.sha256(seed_history.read_bytes()).hexdigest() if seed_history else None,
            "initial_metrics": initial_metrics,
            "prompt_semantics": "deterministic length/prefix replay unless a request explicitly provides text",
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return summary
    finally:
        stop.set()
        for task in producers:
            if not task.done():
                task.cancel()
        if producers:
            await asyncio.gather(*producers, return_exceptions=True)
        if control_task:
            if not control_task.done():
                control_task.cancel()
            await asyncio.gather(control_task, return_exceptions=True)
        if scheduler:
            await scheduler.close()
        if recorder:
            recorder.close()
        history.close()
        if own_backend:
            await backend.close()


async def compare(requests, settings, output, duration_s, repeats=2, **kwargs):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    results = []
    for repeat in range(repeats):
        order = ("fixed", "threshold") if repeat % 2 == 0 else ("threshold", "fixed")
        for policy in order:
            run = output / f"repeat-{repeat:02d}-{policy}"
            result = await run_replay(requests, settings, policy, run, duration_s, **kwargs)
            results.append({"run": str(run), **result})
    (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
