from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Literal

Kind = Literal["ide", "agent"]
Status = Literal["ok", "rejected", "timeout", "cancelled", "error"]


@dataclass(frozen=True)
class Action:
    agent_limit: int = 4
    ide_priority: bool = True

    def __post_init__(self):
        if self.agent_limit < 1:
            raise ValueError("agent_limit must be positive; agents cannot be disabled")

    def to_dict(self):
        return asdict(self)


@dataclass
class Request:
    id: str
    kind: Kind
    arrival_s: float
    input_tokens: int
    output_tokens: int
    session_id: str | None = None
    step: int = 0
    think_s: float = 0
    timeout_s: float = 30
    cancel_after_s: float | None = None
    prefix_blocks: list[str] = field(default_factory=list)
    prefix_block_size: int = 512
    prompt: str | list[int] | None = None
    phase: str = "unknown"
    provenance: str = "synthetic"

    def __post_init__(self):
        if not self.id or self.kind not in ("ide", "agent"):
            raise ValueError("each request needs an id and ide/agent kind")
        for name in ("arrival_s", "think_s", "timeout_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"invalid {name}")
        if self.timeout_s <= 0 or self.input_tokens < 1 or self.output_tokens < 1:
            raise ValueError("positive timeout and token counts required")
        if self.step < 0 or self.prefix_block_size < 1:
            raise ValueError("invalid step or prefix block size")
        if self.kind == "ide" and self.session_id is not None:
            raise ValueError("session_id is reserved for dependent agent steps")
        if self.cancel_after_s is not None and (
            not math.isfinite(self.cancel_after_s) or self.cancel_after_s < 0
        ):
            raise ValueError("invalid cancellation delay")


@dataclass
class Generation:
    text: str
    output_tokens: int
    first_token_at: float | None


@dataclass
class Result:
    id: str
    kind: Kind
    session_id: str | None
    step: int
    phase: str
    arrived_at: float
    admitted_at: float | None
    first_token_at: float | None
    finished_at: float
    status: Status
    input_tokens: int
    requested_output_tokens: int
    output_tokens: int = 0
    action: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def latency_ms(self):
        return 1000 * (self.finished_at - self.arrived_at)

    @property
    def queue_ms(self):
        return 1000 * ((self.admitted_at or self.finished_at) - self.arrived_at)

    def to_dict(self):
        return {
            **asdict(self),
            "latency_ms": self.latency_ms,
            "queue_ms": self.queue_ms,
            "ttft_ms": None if self.first_token_at is None else 1000 * (self.first_token_at - self.arrived_at),
        }


@dataclass
class Settings:
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    base_url: str = "http://127.0.0.1:8000"
    concurrency: int = 16
    max_queue: int = 512
    window_s: float = 10
    ide_p95_slo_ms: float = 1000
    max_failure_rate: float = 0.02
    min_agent_steps_per_min: float = 2
    agent_limits: tuple[int, ...] = (1, 2, 4, 8, 12)
    initial_agent_limit: int = 4
    max_changes: int = 12
    headroom: float = 0.7
    min_ide_samples: int = 10
    stable_windows: int = 2
    agent_max_wait_s: float = 5
    seed: int = 42

    def __post_init__(self):
        self.agent_limits = tuple(self.agent_limits)
        if self.concurrency < 1 or self.max_queue < 1 or self.window_s <= 0:
            raise ValueError("positive concurrency, queue and window required")
        if not self.agent_limits or tuple(sorted(set(self.agent_limits))) != self.agent_limits:
            raise ValueError("agent_limits must be sorted and unique")
        if min(self.agent_limits) < 1 or max(self.agent_limits) > self.concurrency:
            raise ValueError("agent limits must fit concurrency")
        if self.initial_agent_limit not in self.agent_limits:
            raise ValueError("initial limit must be in agent_limits")
        if not 0 < self.headroom < 1 or not 0 <= self.max_failure_rate < 1:
            raise ValueError("invalid headroom/failure constraint")
        if self.ide_p95_slo_ms <= 0 or self.min_agent_steps_per_min < 0:
            raise ValueError("invalid SLO")
        if self.max_changes < 0 or self.min_ide_samples < 1 or self.stable_windows < 1:
            raise ValueError("invalid controller budget")
        if self.agent_max_wait_s <= 0:
            raise ValueError("agent_max_wait_s must be positive")
