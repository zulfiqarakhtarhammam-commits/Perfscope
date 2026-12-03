"""Common types for the inference engines. The token logger lives here: every engine
records the exact time each generated token became available."""
from __future__ import annotations

import statistics
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

from ..configs import RunConfig

# on_token(request_index, new_text_piece)
TokenCallback = Callable[[int, str], None]


@dataclass
class RequestResult:
    req_idx: int
    prompt_tokens: int
    t_submit: float
    token_times: list[float] = field(default_factory=list)
    text: str = ""

    @property
    def gen_tokens(self) -> int:
        return len(self.token_times)

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.t_submit if self.token_times else float("nan")

    @property
    def e2e(self) -> float:
        return self.token_times[-1] - self.t_submit if self.token_times else float("nan")

    @property
    def itl(self) -> list[float]:
        """Inter token latencies (time between consecutive tokens)."""
        t = self.token_times
        return [b - a for a, b in zip(t, t[1:])]

    @property
    def decode_tps(self) -> float:
        """Decode speed of this request, prefill excluded."""
        if len(self.token_times) < 2:
            return float("nan")
        return (len(self.token_times) - 1) / (self.token_times[-1] - self.token_times[0])


@dataclass
class BatchResult:
    requests: list[RequestResult]
    t_start: float
    t_end: float

    @property
    def total_tokens(self) -> int:
        return sum(r.gen_tokens for r in self.requests)

    @property
    def throughput(self) -> float:
        """Generated tokens per second over the whole batch, prefill included."""
        return self.total_tokens / (self.t_end - self.t_start)

    @property
    def decode_throughput(self) -> float:
        """Aggregate decode tokens per second (from first token to last token)."""
        firsts = [r.token_times[0] for r in self.requests if r.token_times]
        lasts = [r.token_times[-1] for r in self.requests if r.token_times]
        n = sum(max(0, r.gen_tokens - 1) for r in self.requests)
        span = max(lasts) - min(firsts) if firsts else 0
        return n / span if span > 0 else float("nan")

    @property
    def mean_ttft(self) -> float:
        return statistics.fmean(r.ttft for r in self.requests)


class Backend(ABC):
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.loaded = False

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def generate(self, prompts: list[list[int]], new_tokens: int, on_token: TokenCallback | None = None,
                 ignore_eos: bool = True) -> BatchResult:
        """Run all prompts at the same time (len(prompts) == batch size)."""

    @abstractmethod
    def weight_bytes(self) -> int:
        """Bytes of weights that must be read for one decode step."""

    @abstractmethod
    def param_count(self) -> int: ...

    def kv_bytes_per_token(self) -> int:
        """Bytes of key value cache stored per token of context (0 if unknown)."""
        return getattr(self, "_kv_bytes_per_token", 0)

    def engine_pid(self) -> int | None:
        import os
        return os.getpid()

    @staticmethod
    def now() -> float:
        return time.perf_counter()
