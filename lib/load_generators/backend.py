from __future__ import annotations

import json
import os
import time
from collections.abc import Callable

import httpx
from prometheus_client.parser import text_string_to_metric_families

from lib.types import Generation, Request


class VLLMBackend:
    def __init__(self, base_url: str, model: str, concurrency: int = 16,
                 clock: Callable[[], float] = time.monotonic):
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model, self.clock = model, clock
        headers = {}
        if os.getenv("PILOT_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["PILOT_API_KEY"]
        self.client = httpx.AsyncClient(
            base_url=self.base_url, headers=headers, trust_env=False,
            timeout=httpx.Timeout(30, connect=5),
            limits=httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8),
        )
        self.previous_cache: tuple[float, float] | None = None

    async def close(self):
        await self.client.aclose()

    async def health(self):
        response = await self.client.get("/health", timeout=3)
        response.raise_for_status()
        models = (await self.client.get("/v1/models")).json()
        if self.model not in [m["id"] for m in models["data"]]:
            raise ValueError(f"model {self.model!r} is not served")
        return models

    async def reset_cache(self):
        response = await self.client.post("/reset_prefix_cache")
        response.raise_for_status()
        self.previous_cache = None

    async def generate(self, request: Request) -> Generation:
        if request.prompt is None:
            raise ValueError("materialize prompts before submitting a request")
        payload = {
            "model": self.model, "prompt": request.prompt,
            "max_tokens": request.output_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            # Length-only performance replay must not stop at an early EOS.
            "ignore_eos": True,
        }
        first, count, text, done = None, None, [], False
        async with self.client.stream("POST", "/v1/completions", json=payload, timeout=None) as response:
            if response.is_error:
                body = (await response.aread()).decode(errors="replace")[:500]
                raise RuntimeError(f"backend HTTP {response.status_code}: {body}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                packet = json.loads(data)
                if packet.get("error"):
                    raise RuntimeError(str(packet["error"])[:500])
                for choice in packet.get("choices", []):
                    chunk = choice.get("text", "")
                    if chunk:
                        if first is None:
                            first = self.clock()
                        text.append(chunk)
                if packet.get("usage"):
                    count = packet["usage"]["completion_tokens"]
        if not done or count is None:
            raise RuntimeError("incomplete SSE response or missing token usage")
        return Generation("".join(text), count, first)

    async def metrics(self) -> dict:
        response = await self.client.get("/metrics", timeout=3)
        response.raise_for_status()
        samples: dict[str, float] = {}
        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                if sample.labels.get("model_name", self.model) != self.model:
                    continue
                if sample.name.endswith("_created"):
                    continue
                samples[sample.name] = samples.get(sample.name, 0) + sample.value
        values = {
            "kv_cache_usage": samples.get("vllm:kv_cache_usage_perc"),
            "backend_running": samples.get("vllm:num_requests_running"),
            "backend_waiting": samples.get("vllm:num_requests_waiting"),
        }
        queries = samples.get("vllm:prefix_cache_queries_total")
        hits = samples.get("vllm:prefix_cache_hits_total")
        values["prefix_hit_rate"] = None
        if queries is not None and hits is not None:
            if self.previous_cache is not None:
                dq, dh = queries - self.previous_cache[0], hits - self.previous_cache[1]
                if dq > 0 and 0 <= dh <= dq:
                    values["prefix_hit_rate"] = dh / dq
            self.previous_cache = queries, hits
        return values
