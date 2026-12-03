"""Benchmark experiments E1 to E7.

    python -m perfscope.bench all            # everything this machine can run
    python -m perfscope.bench E1 E4          # selected experiments
    python -m perfscope.bench E1 C0 C2       # only some ladder steps
    python -m perfscope.bench all dev        # shorter protocol (10 prompts) for slow machines
    python -m perfscope.bench E3 wikitext2 arc-easy   # standard quality benchmarks (needs huggingface.co)
Results go to results/perfscope.db; then run  python -m perfscope.analyze"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from dataclasses import replace

from . import configs, hw, prompts, quality
from .backends import Unavailable, check, make_backend
from .configs import ENGINE_LLAMA, ENGINE_TORCH, RunConfig
from .runner import measure
from .settings import load
from .store import Store


class MonitorProc:
    """The monitoring agent as a separate process (so it does not slow the model)."""

    def __init__(self, db, interval):
        self.db, self.interval, self.p = db, interval, None

    def start(self, interval=None):
        if self.p is None:
            self.p = subprocess.Popen([sys.executable, "-m", "perfscope.monitor", "--db", str(self.db),
                                       "--interval", str(interval or self.interval)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1.5)

    def stop(self):
        if self.p is not None:
            self.p.terminate()
            self.p.wait(10)
            self.p = None


def _burn(stop_at):
    x = 0
    while time.time() < stop_at:
        x = (x * 1103515245 + 12345) % 2147483648


class Bench:
    def __init__(self, args):
        self.s = load()
        self.args = args
        self.p = self.s.bench_params(args.profile)
        if args.prompts:
            self.p["n_prompts"] = args.prompts
        if args.repeats:
            self.p["repeats"] = args.repeats
        self.store = Store(self.s.db_path)
        self.peaks = self.s.peaks()
        self.mon = MonitorProc(self.s.db_path, self.s.monitor_interval)
        self.n = hw.cpu_info()["physical_cores"]
        self.gpu = hw.gpu_info() is not None
        self._prompt_cache = {}

    def log(self, msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    def prompts(self, n_tokens=None, n_prompts=None):
        key = (n_tokens or self.p["prompt_tokens"], n_prompts or self.p["n_prompts"])
        if key not in self._prompt_cache:
            self._prompt_cache[key] = prompts.prompt_set(self.s.hf_path, key[1], key[0], self.s.results_dir)
        return self._prompt_cache[key]

    def done_before(self, cfg: RunConfig, ptoks, ntoks, nprompts) -> bool:
        if self.args.fresh:
            return False
        q = ("SELECT COUNT(DISTINCT repeat) FROM runs WHERE engine=? AND device=? AND precision=? AND threads=? "
             "AND batch=? AND prompt_tokens=? AND new_tokens=? AND n_requests>=? AND model=? AND exp NOT IN ('E6','E7','dashboard')")
        c = self.store.con.execute(q, (cfg.engine, cfg.device, cfg.precision, cfg.threads, cfg.batch, ptoks, ntoks,
                                       nprompts, self.s.model_name)).fetchone()[0]
        return c >= self.p["repeats"]

    def run(self, cfg: RunConfig, exp: str, ptoks=None, ntoks=None, nprompts=None, repeats=None, notes="",
            reuse=True, backend=None):
        ptoks = ptoks or self.p["prompt_tokens"]
        ntoks = ntoks or self.p["new_tokens"]
        nprompts = nprompts or self.p["n_prompts"]
        repeats = repeats or self.p["repeats"]
        if reuse and self.done_before(cfg, ptoks, ntoks, nprompts):
            self.log(f"[{exp}] {cfg.name()}: already measured, reused")
            return []
        why = check(cfg, self.s)
        if why:
            self.log(f"[{exp}] {cfg.name()}: skipped ({why})")
            return []
        ps = self.prompts(ptoks, nprompts)
        own = backend is None
        b = backend or make_backend(cfg, self.s, ctx_per_slot=ptoks + ntoks + 64)
        if own:
            t = time.time()
            b.load()
            self.log(f"[{exp}] {cfg.name()}: loaded in {time.time() - t:.1f} s")
            b.generate(ps[:cfg.batch] if len(ps) >= cfg.batch else (ps * cfg.batch)[:cfg.batch], 16)  # warm up
        rows = []
        try:
            for r in range(repeats):
                row = measure(b, cfg, ps, ntoks, store=self.store, exp=exp, repeat=r, model=self.s.model_name,
                              notes=notes, sample_source=self.store.samples_between, peaks=self.peaks)
                rows.append(row)
                self.log(f"[{exp}] {cfg.name()} rep {r + 1}/{repeats}: {row['throughput']:.2f} tok/s total, "
                         f"decode {row['decode_tps']:.2f} tok/s, TTFT {row['ttft_mean']:.3f} s, "
                         f"{row['achieved_gbs']:.1f} GB/s -> {row['diagnosis']}")
        finally:
            if own:
                b.close()
        return rows

    # ------------------------------------------------------------------ experiments
    def E1(self):
        lad = configs.ladder(self.n, batch=8)
        for name in self.args.only or list(lad):
            self.run(lad[name], "E1")

    def thread_counts(self):
        ts, t = [], 1
        while t < self.n:
            ts.append(t)
            t *= 2
        ts.append(self.n)
        logical = hw.cpu_info()["logical_cores"]
        if logical > self.n:
            ts.append(logical)  # hyperthreads
        return ts

    def E2(self):
        for t in self.thread_counts():
            self.run(RunConfig(ENGINE_TORCH, "cpu", "fp32", t, 1), "E2")
        for t in self.thread_counts():
            self.run(RunConfig(ENGINE_LLAMA, "cpu", "q4_k_m", t, 1), "E2")
        for t in self.thread_counts()[1:]:  # Gustafson: the work grows with the threads (one request per thread)
            self.run(RunConfig(ENGINE_LLAMA, "cpu", "q4_k_m", t, t), "E2")

    def E3(self):
        cfgs = [RunConfig(ENGINE_TORCH, "cpu", "fp32", self.n), RunConfig(ENGINE_TORCH, "cpu", "int8", self.n)]
        cfgs += [RunConfig(ENGINE_LLAMA, "cpu", p, self.n) for p in ("f16", "q8_0", "q4_k_m")]
        if self.gpu:
            cfgs += [RunConfig(ENGINE_TORCH, "cuda", "fp16", self.n)]
            cfgs += [RunConfig(ENGINE_LLAMA, "cuda", p, self.n) for p in ("f16", "q8_0", "q4_k_m")]
        cfgs = [replace(c, label=configs.ladder_label(c, self.n)) for c in cfgs]
        for c in cfgs:
            self.run(c, "E3")
        if self.args.no_quality:
            return
        for c in cfgs:
            if check(c, self.s):
                continue
            done = self.store.con.execute("SELECT COUNT(*) FROM quality WHERE engine=? AND device=? AND precision=?",
                                          (c.engine, c.device, c.precision)).fetchone()[0]
            if done and not self.args.fresh:
                continue
            t = time.time()
            res = quality.evaluate(c, self.s, ppl_source=self.args.ppl_data, quiz_source=self.args.quiz_data)
            for metric, (v, n) in res.items():
                self.store.add_quality(c.label, c.engine, c.device, c.precision, metric, v, n,
                                       f"{self.args.ppl_data}/{self.args.quiz_data}")
            self.log(f"[E3] quality {c.name()}: perplexity {res['perplexity'][0]:.3f}, "
                     f"quiz {100 * res['quiz_accuracy'][0]:.1f} % ({time.time() - t:.0f} s)")

    def best_engine(self, batch=1) -> RunConfig:
        if self.gpu and not check(RunConfig(ENGINE_LLAMA, "cuda", "f16", self.n), self.s):
            return RunConfig(ENGINE_LLAMA, "cuda", "f16", self.n, batch)
        return RunConfig(ENGINE_LLAMA, "cpu", "q4_k_m", self.n, batch)

    def E4(self):
        sizes = [1, 2, 4, 8, 16] if self.gpu else [1, 2, 4, 8]
        for b in sizes:
            c = self.best_engine(b)
            self.run(replace(c, label=configs.ladder_label(c, self.n)), "E4")

    def E5(self):
        c = self.best_engine(1)
        c = replace(c, label=configs.ladder_label(c, self.n))
        for L in (128, 256, 512, 1024, 2048):
            self.run(c, "E5", ptoks=L, nprompts=min(self.p["n_prompts"], 5))

    def E6(self):
        """Create each bottleneck on purpose and check the detector names it."""
        few = max(3, self.p["n_prompts"] // 3)
        cases = [("Serial-bound (CPU)", RunConfig(ENGINE_TORCH, "cpu", "fp32", 1, 1, "C0"), None)]
        if self.n >= 2:
            cases.append(("CPU interference", RunConfig(ENGINE_LLAMA, "cpu", "q4_k_m", max(1, self.n // 2), 1, "C2"), "burn"))
        cases.append(("Memory-bound decoding", RunConfig(ENGINE_LLAMA, "cpu", "f16", self.n, 1), None))
        if self.gpu:
            cases += [("Overhead-bound", RunConfig(ENGINE_TORCH, "cuda", "fp16", self.n, 1, "C3"), None),
                      ("Memory-bound decoding", RunConfig(ENGINE_LLAMA, "cuda", "f16", self.n, 1, "C4"), None),
                      ("VRAM-limited", RunConfig(ENGINE_LLAMA, "cuda", "f16", self.n, 16, "C5"), "ballast")]
        for expected, cfg, inject in cases:
            if check(cfg, self.s):
                self.log(f"[E6] {expected}: skipped ({check(cfg, self.s)})")
                continue
            procs, ballast = [], None
            if inject == "burn":  # other programs keep half of the cores busy
                stop_at = time.time() + 3600
                procs = [mp.Process(target=_burn, args=(stop_at,), daemon=True) for _ in range(self.n - cfg.threads)]
                for p in procs:
                    p.start()
            if inject == "ballast":  # fill VRAM to about 93 % before the run
                import torch
                free, total = torch.cuda.mem_get_info()
                ballast = torch.empty(int(max(0, free - 0.07 * total - 1.5e9)), dtype=torch.uint8, device="cuda")
            t0 = time.time()
            try:
                self.run(cfg, "E6", nprompts=few, repeats=1, notes=f"expected={expected}", reuse=False)
            except Exception as e:  # for example out of memory: still diagnose it
                from . import detector
                hs = detector.summarise_samples(self.store.samples_between(t0, time.time()))
                diags = detector.diagnose({"device": cfg.device, "batch": cfg.batch, "error": str(e)}, hs, self.peaks)
                self.store.add_run({"exp": "E6", "label": cfg.label, "engine": cfg.engine, "device": cfg.device,
                                    "precision": cfg.precision, "threads": cfg.threads, "batch": cfg.batch,
                                    "model": self.s.model_name, "t_start": t0, "t_end": time.time(),
                                    "diagnosis": detector.headline(diags), "notes": f"expected={expected}",
                                    "extra": {"error": str(e)[:500], "hw": hs,
                                              "diagnoses": [d.as_text() for d in diags]}})
                self.log(f"[E6] {cfg.name()} failed ({str(e)[:120]}) -> {detector.headline(diags)}")
            finally:
                for p in procs:
                    p.terminate()
                if ballast is not None:  # give the VRAM back before the next run
                    del ballast
                    import torch
                    torch.cuda.empty_cache()

    def E7(self):
        """Monitoring overhead: the same run with the monitor off, at 1 Hz and at 10 Hz."""
        cfg = self.best_engine(1)
        cfg = replace(cfg, label=configs.ladder_label(cfg, self.n))
        if check(cfg, self.s):
            return
        b = make_backend(cfg, self.s, ctx_per_slot=self.p["prompt_tokens"] + self.p["new_tokens"] + 64)
        b.load()
        ps = self.prompts()
        b.generate(ps[:1], 16)
        few = max(4, self.p["n_prompts"] // 2)
        try:
            for r in range(3):
                for mode, interval in (("off", None), ("1 Hz", 1.0), ("10 Hz", 0.1)):
                    self.mon.stop()
                    if interval:
                        self.mon.start(interval)
                    self.run(cfg, "E7", nprompts=few, repeats=1, notes=f"monitor={mode}", reuse=False, backend=b)
        finally:
            b.close()
            self.mon.stop()
            self.mon.start()


def main():
    ap = argparse.ArgumentParser(description="PerfScope benchmark experiments")
    ap.add_argument("what", nargs="*", default=["all"],
                    help="experiments (E1 ... E7 or all), ladder steps for E1 (C0 ... C6), profile (full or dev)")
    ap.add_argument("--only", nargs="+", help="ladder steps for E1, for example C0 C2")
    ap.add_argument("--profile", choices=["full", "dev"], default=None)
    ap.add_argument("--prompts", type=int, help="override the number of prompts")
    ap.add_argument("--repeats", type=int, help="override the number of repeats")
    ap.add_argument("--fresh", action="store_true", help="measure again even if results exist")
    ap.add_argument("--no-quality", action="store_true", help="skip perplexity and quiz in E3")
    ap.add_argument("--ppl-data", default="bundled", choices=["bundled", "wikitext2"])
    ap.add_argument("--quiz-data", default="bundled", choices=["bundled", "arc-easy"])
    a = ap.parse_args()
    words = [w.upper() for w in (a.what or ["all"])]
    steps = [w for w in words if w in configs.LADDER_INFO]
    if steps:
        a.only = (a.only or []) + steps
    for w in words:
        if w in ("DEV", "FULL"):
            a.profile = w.lower()
        if w == "WIKITEXT2":
            a.ppl_data = "wikitext2"
        if w == "ARC-EASY":
            a.quiz_data = "arc-easy"
    exps = [w for w in words if w.startswith("E") and w[1:].isdigit()]
    if "ALL" in words or not exps:
        exps = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    bench = Bench(a)
    bench.log(f"PerfScope bench, profile {a.profile or bench.s.profile}: {json.dumps(bench.p)}")
    bench.log(f"hardware: {json.dumps(hw.summary())}")
    if not any(bench.peaks.values()):
        bench.log("no calibration found, run  python -m perfscope.calibrate  first for the roofline")
    bench.mon.start()
    try:
        for e in exps:
            bench.log(f"===== {e} =====")
            getattr(bench, e)()
    finally:
        bench.mon.stop()
    bench.log("done. Next: python -m perfscope.analyze")


if __name__ == "__main__":
    main()
