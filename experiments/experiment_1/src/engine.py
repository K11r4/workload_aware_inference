"""Start one pilot configuration on a dedicated local vLLM server."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
import os
import shlex
import sys

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
VLLM_VERSION = "0.11.2"


@dataclass(frozen=True)
class EngineConfig:
    prefix_caching: bool = True
    kv_cache_dtype: str = "auto"
    max_num_batched_tokens: int = 2048

    def __post_init__(self):
        if self.kv_cache_dtype not in ("auto", "fp8_e4m3"):
            raise ValueError("pilot KV formats are BF16 (auto) and FP8 E4M3")
        if self.max_num_batched_tokens not in (2048, 8192):
            raise ValueError("pilot batching budgets are 2048 and 8192")

    @property
    def name(self):
        return f"prefix-{int(self.prefix_caching)}_kv-{self.kv_cache_dtype}_batch-{self.max_num_batched_tokens}"

    def arguments(self):
        args = ["--enable-prefix-caching" if self.prefix_caching else "--no-enable-prefix-caching",
                "--kv-cache-dtype", self.kv_cache_dtype,
                "--max-num-batched-tokens", str(self.max_num_batched_tokens)]
        if self.kv_cache_dtype != "auto":
            args.append("--calculate-kv-scales")
        return args


def configurations():
    return [EngineConfig(prefix, kv, batch)
            for prefix in (False, True) for kv in ("auto", "fp8_e4m3") for batch in (2048, 8192)]


def backend_id(engine):
    identity = {"engine": asdict(engine), "model_revision": REVISION, "vllm_version": VLLM_VERSION,
                "max_model_len": 8192, "max_num_seqs": 16, "cuda_graphs": True}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def server_command(engine):
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", MODEL, "--revision", REVISION, "--served-model-name", MODEL,
            "--host", "127.0.0.1", "--port", "8000", "--dtype", "bfloat16",
            "--max-model-len", "8192", "--max-num-seqs", "16", "--gpu-memory-utilization", "0.85",
            "--enable-chunked-prefill", "--cudagraph-capture-sizes", "1", "2", "4", "8", "16",
            "--generation-config", "vllm", "--seed", "42", *engine.arguments()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    command = server_command(configurations()[args.index - 1])
    environment = {"VLLM_ATTENTION_BACKEND": "FLASH_ATTN", "VLLM_SERVER_DEV_MODE": "1",
                   "VLLM_NO_USAGE_STATS": "1"}
    if args.print_command:
        print(shlex.join(["env", *(f"{k}={v}" for k, v in environment.items()), *command]))
        return
    if version("vllm") != VLLM_VERSION:
        parser.error(f"The pilot requires vllm=={VLLM_VERSION}")
    os.execvpe(command[0], command, {**os.environ, **environment})


if __name__ == "__main__":
    main()
