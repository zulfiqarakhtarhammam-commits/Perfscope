"""Experiment runner: runs a prompt set through one configuration and turns the token log
into metrics (tokens per second, latency, achieved bandwidth and compute)."""
from __future__ import annotations

import statistics
import threading
import time

import psutil

from .backends import Backend, BatchResult
from .configs import RunConfig


class ProcWatch:
    """Samples CPU use and memory of the engine process (PyTorch: this process, llama.cpp: the server)."""

    def __init__(self, pid: int | None, interval: float = 0.5):
        self.p = psutil.Process(pid) if pid else None
        self.interval = interval
        self.cpu: list[float] = []
        self.rss: list[float] = []
        self._stop = threading.Event()
        self._th = None

    def __enter__(self):
        if self.p is not None:
            self.p.cpu_percent(None)
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()
        return self

    def _loop(self):
        n = psutil.cpu_count() or 1
        while not self._stop.wait(self.interval):
            try:
                self.cpu.append(self.p.cpu_percent(None) / n)
                self.rss.append(self.p.memory_info().rss / 1e9)
            except psutil.Error:
                break

    def __exit__(self, *exc):
        self._stop.set()
        if self._th:
            self._th.join(2)

    @property
    def cpu_pct(self):
        return statistics.fmean(self.cpu) if self.cpu else None

    @property
    def peak_rss_gb(self):
        return max(self.rss) if self.rss else None


def _pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def metrics(results: list[BatchResult], backend: Backend, cfg: RunConfig, prompt_tokens: int, new_tokens: int) -> dict:
    reqs = [r for b in results for r in b.requests]
    gen = sum(r.gen_tokens for r in reqs)
    wall = sum(b.t_end - b.t_start for b in results)
    dec = [b.decode_throughput for b in results if b.decode_throughput == b.decode_throughput]
    decode_tps = statistics.fmean(dec) if dec else float("nan")
    itl = [x for r in reqs for x in r.itl]
    ttft = [r.ttft for r in reqs]
    ctx = prompt_tokens + new_tokens / 2
    step_bytes = backend.weight_bytes() + backend.kv_bytes_per_token() * ctx * cfg.batch
    steps_per_s = decode_tps / cfg.batch
    gbs = step_bytes * steps_per_s / 1e9
    gflops = 2 * backend.param_count() * decode_tps / 1e9
    return {
        "gen_tokens": gen,
        "throughput": gen / wall if wall else float("nan"),
        "decode_tps": decode_tps,
        "ttft_mean": statistics.fmean(ttft),
        "ttft_p50": _pct(ttft, 0.5),
        "tpot_mean": statistics.fmean(itl) if itl else float("nan"),
        "tpot_p50": _pct(itl, 0.5),
        "tpot_p95": _pct(itl, 0.95),
        "weight_bytes": backend.weight_bytes(),
        "kv_bytes_per_token": backend.kv_bytes_per_token(),
        "params": backend.param_count(),
        "achieved_gbs": gbs,
        "achieved_gflops": gflops,
        "arith_intensity": gflops / gbs if gbs else float("nan"),
    }


def run_prompts(backend: Backend, prompts: list[list[int]], new_tokens: int, batch: int,
                ignore_eos: bool = True) -> list[BatchResult]:
    out = []
    for i in range(0, len(prompts), batch):
        group = prompts[i:i + batch]
        if len(group) < batch:  # keep batches full so every batch does the same work
            group = (group + prompts * batch)[:batch]
        out.append(backend.generate(group, new_tokens, ignore_eos=ignore_eos))
    return out


def measure(backend: Backend, cfg: RunConfig, prompts: list[list[int]], new_tokens: int,
            store=None, exp: str = "", repeat: int = 0, model: str = "", notes: str = "",
            sample_source=None, peaks: dict | None = None, keep_tokens: bool = True) -> dict:
    """Run every prompt once, log tokens, compute metrics, diagnose, and store one run row."""
    from . import detector

    t_start = time.time()
    with ProcWatch(backend.engine_pid()) as pw:
        results = run_prompts(backend, prompts, new_tokens, cfg.batch)
    t_end = time.time()
    m = metrics(results, backend, cfg, len(prompts[0]), new_tokens)
    row = {"exp": exp, "label": cfg.label, "engine": cfg.engine, "device": cfg.device,
           "precision": cfg.precision, "threads": cfg.threads, "batch": cfg.batch, "model": model,
           "prompt_tokens": len(prompts[0]), "new_tokens": new_tokens, "repeat": repeat,
           "n_requests": sum(len(b.requests) for b in results), "t_start": t_start, "t_end": t_end,
           "engine_cpu_pct": pw.cpu_pct, "peak_mem_gb": pw.peak_rss_gb, "notes": notes, **m}
    samples = sample_source(t_start, t_end) if sample_source else []
    hs = detector.summarise_samples(samples)
    if cfg.device == "cuda" and hs.get("gpu_power_w"):
        row["energy_j_per_token"] = hs["gpu_power_w"] * (t_end - t_start) / max(1, m["gen_tokens"])
        row["peak_mem_gb"] = hs.get("vram_used_gb", row["peak_mem_gb"])
    diags = detector.diagnose(row, hs, peaks or {})
    row["diagnosis"] = detector.headline(diags)
    row["extra"] = {"hw": hs, "diagnoses": [d.as_text() for d in diags]}
    if store is not None:
        run_id = store.add_run(row)
        reqs, toks = [], []
        k = 0
        for b in results:
            for r in b.requests:
                pidx = k % len(prompts)
                k += 1
                reqs.append({"req_idx": r.req_idx, "prompt_idx": pidx, "prompt_tokens": r.prompt_tokens,
                             "gen_tokens": r.gen_tokens, "ttft": r.ttft, "decode_tps": r.decode_tps, "e2e": r.e2e,
                             "text": r.text if repeat == 0 and pidx < 3 else ""})
                if keep_tokens:
                    toks += [(r.req_idx, pidx, j, t) for j, t in enumerate(r.token_times)]
        store.add_requests(run_id, reqs, toks)
        row["run_id"] = run_id
    row["diagnoses"] = diags
    return row
