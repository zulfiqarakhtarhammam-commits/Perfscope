"""Live runs for the dashboard: keeps one engine loaded and runs a question in a background
thread while the page reads the token counts and the monitor."""
from __future__ import annotations

import threading
import time

from . import prompts as P
from .backends import Backend, BatchResult, make_backend
from .configs import ENGINE_TORCH, RunConfig
from .runner import ProcWatch, metrics


class EngineManager:
    """Keeps at most one engine in memory and swaps it when the switches change."""

    def __init__(self, settings):
        self.s = settings
        self.backend: Backend | None = None
        self.ctx = 0
        self.lock = threading.Lock()

    def get(self, cfg: RunConfig, ctx_per_slot: int = 1024) -> tuple[Backend, float]:
        """Return a loaded engine for cfg and the seconds spent loading (0 if it was already loaded)."""
        with self.lock:
            b = self.backend
            if b is not None and b.loaded and b.cfg.key() == cfg.key() and self.ctx >= ctx_per_slot:
                b.cfg = cfg
                return b, 0.0
            self.close()
            t = time.time()
            b = make_backend(cfg, self.s, ctx_per_slot=ctx_per_slot)
            b.load()
            self.backend, self.ctx = b, ctx_per_slot
            return b, time.time() - t

    def close(self):
        if self.backend is not None:
            try:
                self.backend.close()
            finally:
                self.backend = None


class LiveRun:
    """One question (or one batch of questions) running in a background thread."""

    def __init__(self, backend: Backend, cfg: RunConfig, prompt_ids: list[list[int]], new_tokens: int, ignore_eos: bool):
        self.b, self.cfg = backend, cfg
        self.prompts, self.new_tokens, self.ignore_eos = prompt_ids, new_tokens, ignore_eos
        self.text = ""
        self.counts = [0] * len(prompt_ids)
        self.t_start = self.t_first = self.t_end = None
        self.wall_start = self.wall_end = None
        self.result: BatchResult | None = None
        self.error: Exception | None = None
        self.engine_cpu = None
        self.peak_mem = None
        self._th = threading.Thread(target=self._run, daemon=True)

    def _on_token(self, i: int, piece: str):
        if self.t_first is None:
            self.t_first = time.perf_counter()
        self.counts[i] += 1
        if i == 0:
            self.text += piece

    def _run(self):
        self.wall_start = time.time()
        self.t_start = time.perf_counter()
        try:
            with ProcWatch(self.b.engine_pid(), 0.5) as pw:
                self.result = self.b.generate(self.prompts, self.new_tokens, on_token=self._on_token,
                                              ignore_eos=self.ignore_eos)
            self.engine_cpu, self.peak_mem = pw.cpu_pct, pw.peak_rss_gb
        except Exception as e:  # shown on the page
            self.error = e
        self.t_end = time.perf_counter()
        self.wall_end = time.time()

    def start(self):
        self._th.start()
        return self

    @property
    def running(self) -> bool:
        return self._th.is_alive()

    @property
    def tokens(self) -> int:
        return sum(self.counts)

    def live_tps(self) -> float:
        """Generated tokens per second so far (all requests), counted from the first token."""
        if self.t_first is None:
            return 0.0
        dt = (self.t_end or time.perf_counter()) - self.t_first
        return (self.tokens - len(self.counts)) / dt if dt > 0.05 else 0.0

    def elapsed(self) -> float:
        return (self.t_end or time.perf_counter()) - (self.t_start or time.perf_counter())

    def final_metrics(self) -> dict:
        m = metrics([self.result], self.b, self.cfg, len(self.prompts[0]), self.new_tokens)
        m["engine_cpu_pct"], m["peak_mem_gb"] = self.engine_cpu, self.peak_mem
        return m


def build_requests(settings, question: str, batch: int, backend: Backend) -> list[list[int]]:
    """Request 0 is the user's question; extra requests (batching) are questions from the bundled set,
    as if several users were asking at the same time."""
    texts = [P.chat(question)]
    qs = P.questions()
    ps = P.passages()
    for k in range(batch - 1):
        pi, q = qs[k % len(qs)]
        texts.append(P.chat(f"{ps[pi]['text']}\n\nQuestion: {q}"))
    try:
        tok = P.get_tokenizer(settings.hf_path)
        return [tok.encode(t, add_special_tokens=False) for t in texts]
    except Exception:
        if backend.cfg.engine == ENGINE_TORCH:
            raise
        return [backend.tokenize(t) for t in texts]  # llama.cpp only: let the server tokenise
