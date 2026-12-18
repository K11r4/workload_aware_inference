import asyncio
import json
import time

from aiohttp import web
import pytest

from lib.load_generators.backend import VLLMBackend
from lib.load_generators.replay import compare, run_replay
from lib.types import Generation, Request, Settings


@pytest.fixture
async def server():
    async def health(_):
        return web.Response()

    async def models(_):
        return web.json_response({"data": [{"id": "test"}]})

    async def metrics(_):
        return web.Response(text='vllm:kv_cache_usage_perc{model_name="test"} 0.4\nvllm:prefix_cache_queries_total 100\nvllm:prefix_cache_hits_total 20\n')

    async def generate(request):
        payload = await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await asyncio.sleep(0.01)
        await response.write(b'data: {"choices":[{"text":"hello"}]}\n\n')
        await response.write(('data: ' + json.dumps({"choices": [], "usage": {"completion_tokens": payload["max_tokens"]}}) + '\n\n').encode())
        await response.write(b'data: [DONE]\n\n')
        return response

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/reset_prefix_cache", health)
    app.router.add_post("/v1/completions", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


async def test_streaming_backend_parses_usage_and_ttft(server):
    backend = VLLMBackend(server, "test")
    try:
        await backend.health()
        start = time.monotonic()
        result = await backend.generate(Request("x", "ide", 0, 2, 3, prompt=[1, 2]))
        assert result.text == "hello" and result.output_tokens == 3
        assert result.first_token_at >= start
        assert (await backend.metrics())["kv_cache_usage"] == 0.4
    finally:
        await backend.close()


async def test_full_comparison_has_separate_history_and_identical_inputs(server, tmp_path):
    settings = Settings(model="test", base_url=server, concurrency=2, agent_limits=(1, 2), initial_agent_limit=1,
                        window_s=0.05, min_ide_samples=1, stable_windows=1)
    requests = [Request(str(i), "ide", i * 0.015, 2, 2, prompt=[1, 2]) for i in range(8)]
    results = await compare(requests, settings, tmp_path / "comparison", 0.2, repeats=1, warmup=False, trace_hash="same")
    assert len(results) == 2
    for result in results:
        assert result["failed_requests"] == 0 and result["unfinished_requests"] == 0
        assert result["completed"] == 8
    manifests = list((tmp_path / "comparison").glob("*/manifest.json"))
    assert all(json.loads(p.read_text())["trace_sha256"] == "same" for p in manifests)
    assert len(list((tmp_path / "comparison").glob("*/history.sqlite"))) == 2


class PausingBackend:
    def __init__(self):
        self.starts, self.finishes = [], []

    async def health(self): pass
    async def reset_cache(self): pass
    async def metrics(self): return {}
    async def generate(self, request):
        self.starts.append(time.monotonic())
        await asyncio.sleep(0.03)
        self.finishes.append(time.monotonic())
        return Generation("x", 1, self.finishes[-1])


async def test_agent_step_waits_for_previous_result_and_tool_pause(tmp_path):
    backend = PausingBackend()
    requests = [Request(f"step-{i}", "agent", i * 0.01, 2, 1, session_id="s", step=i,
                        think_s=0.025, prompt=[1, 2], provenance="recorded") for i in range(2)]
    settings = Settings(concurrency=1, agent_limits=(1,), initial_agent_limit=1, window_s=0.05)
    await run_replay(requests, settings, "fixed", tmp_path / "run", 0.15, backend=backend, warmup=False)
    assert backend.starts[1] - backend.finishes[0] >= 0.024
