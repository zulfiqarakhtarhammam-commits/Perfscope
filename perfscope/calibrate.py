"""Measures the practical peaks of this machine (the 'roofs' of the roofline model):
memory bandwidth and arithmetic throughput of the CPU and, if present, the GPU.

    python -m perfscope.calibrate
"""
from __future__ import annotations

import json
import time

from . import hw
from .settings import load


def _best(fn, reps=5):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def cpu_bandwidth(threads: int, mb: int = 512) -> float:
    """Copy bandwidth in GB/s (read + write) with large arrays that do not fit in cache."""
    import torch
    torch.set_num_threads(threads)
    n = mb * 1024 * 1024 // 4
    a = torch.ones(n)
    b = torch.empty(n)
    b.copy_(a)
    t = _best(lambda: b.copy_(a))
    return 2 * n * 4 / t / 1e9


def cpu_gflops(threads: int, size: int = 2048) -> float:
    import torch
    torch.set_num_threads(threads)
    a = torch.randn(size, size)
    b = torch.randn(size, size)
    a @ b
    t = _best(lambda: a @ b)
    return 2 * size ** 3 / t / 1e9


def gpu_bandwidth(mb: int = 1024) -> float:
    import torch
    n = mb * 1024 * 1024 // 2
    a = torch.ones(n, device="cuda", dtype=torch.float16)
    b = torch.empty_like(a)
    def f():
        b.copy_(a)
        torch.cuda.synchronize()
    f()
    return 2 * n * 2 / _best(f, 10) / 1e9


def gpu_tflops(size: int = 4096) -> float:
    import torch
    a = torch.randn(size, size, device="cuda", dtype=torch.float16)
    b = torch.randn(size, size, device="cuda", dtype=torch.float16)
    def f():
        a @ b
        torch.cuda.synchronize()
    f()
    return 2 * size ** 3 / _best(f, 10) / 1e12


def main():
    s = load()
    info = hw.summary()
    n = info["cpu"]["physical_cores"]
    print(f"CPU: {info['cpu']['name']} ({n} physical cores)")
    out = {"hardware": info}
    ts, t = [], 1
    while t < n:
        ts.append(t)
        t *= 2
    ts.append(n)
    bw = {str(t): cpu_bandwidth(t) for t in ts}
    fl = {str(t): cpu_gflops(t) for t in ts}
    out["cpu_bandwidth_by_threads"] = bw
    out["cpu_gflops_by_threads"] = fl
    out["cpu_bandwidth_1t_gbs"] = bw["1"]
    out["cpu_gflops_1t"] = fl["1"]
    out["cpu_peak_bandwidth_gbs"] = max(bw.values())
    out["cpu_peak_gflops"] = max(fl.values())
    for t in ts:
        print(f"  {t:>2} threads: memory bandwidth {bw[str(t)]:6.1f} GB/s, FP32 compute {fl[str(t)]:7.0f} GFLOP/s")
    if hw.has_cuda_torch():
        out["gpu_peak_bandwidth_gbs"] = gpu_bandwidth()
        out["gpu_peak_tflops_fp16"] = gpu_tflops()
        g = info["gpu"] or {}
        print(f"GPU: {g.get('name', 'CUDA device')}")
        print(f"  memory bandwidth: {out['gpu_peak_bandwidth_gbs']:.0f} GB/s measured"
              + (f" (specification {g['spec_bandwidth_gbs']} GB/s)" if g.get("spec_bandwidth_gbs") else ""))
        print(f"  FP16 Tensor Core: {out['gpu_peak_tflops_fp16']:.1f} TFLOP/s")
    else:
        print("GPU: none usable from PyTorch (GPU roofs skipped)")
    path = s.results_dir / "calibration.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
