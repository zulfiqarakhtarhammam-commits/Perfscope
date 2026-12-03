"""Rule based bottleneck detector (Table 3 of the proposal, thresholds tuned in experiment E6)."""
from __future__ import annotations

import statistics
from dataclasses import dataclass

THRESHOLDS = {
    "mem_bound_bw": 0.60,        # achieved bandwidth share of peak
    "mem_bound_compute": 0.20,   # achieved compute share of peak
    "compute_bound": 0.60,
    "overhead_bw": 0.30,         # GPU run that uses less than this share of bandwidth ...
    "overhead_core": 85.0,       # ... while one CPU core is this busy (%)
    "overhead_gpu_util": 60.0,
    "serial_core": 85.0,         # CPU run: busiest core above this (%) ...
    "serial_busy_cores": 1.5,    # ... while fewer than this many cores of work are done
    "vram_pct": 90.0,
    "gpu_temp": 85.0,
    "interference_pct": 25.0,    # other programs use this share of all cores (%)
}


@dataclass
class Diagnosis:
    name: str
    evidence: str
    suggestion: str
    switch: str = ""   # dashboard switch that addresses it

    def as_text(self) -> str:
        return f"{self.name}: {self.evidence} Suggested fix: {self.suggestion}"


def roof_at(table: dict | None, threads, default: float) -> float:
    """Calibrated roof for a given number of threads (closest measured count at or below it)."""
    if not table or not threads:
        return default
    keys = sorted(int(k) for k in table)
    below = [k for k in keys if k <= threads] or keys[:1]
    return float(table[str(below[-1])])


def summarise_samples(samples: list[dict]) -> dict:
    if not samples:
        return {}
    mean = lambda xs: statistics.fmean(xs) if xs else None
    cores = [s["cpu_per_core"] for s in samples if s.get("cpu_per_core")]
    out = {
        "cpu_total": mean([s["cpu_total"] for s in samples if s.get("cpu_total") is not None]),
        "max_core": mean([max(c) for c in cores]) if cores else None,
        "busy_cores": mean([sum(c) / 100 for c in cores]) if cores else None,
        "n_cores": len(cores[0]) if cores else 0,
        "ram_pct": max((s.get("ram_pct") or 0) for s in samples),
    }
    g = [s for s in samples if s.get("gpu_util") is not None]
    if g:
        out.update({
            "gpu_util": mean([s["gpu_util"] for s in g]),
            "vram_pct": max(100 * s["vram_used_gb"] / s["vram_total_gb"] for s in g if s.get("vram_total_gb")),
            "vram_used_gb": max(s["vram_used_gb"] for s in g),
            "gpu_temp": max(s["gpu_temp"] or 0 for s in g),
            "gpu_power_w": mean([s["gpu_power_w"] for s in g if s.get("gpu_power_w") is not None]),
            "throttle": sorted({x for s in g for x in (s.get("gpu_throttle") or "").split(",") if x}),
        })
    return out


def diagnose(run: dict, hwsum: dict, peaks: dict, th: dict | None = None) -> list[Diagnosis]:
    """run: dict with device, engine, precision, batch, achieved_gbs, achieved_gflops, engine_cpu_pct, error.
    hwsum: output of summarise_samples. peaks: from Settings.peaks()."""
    th = {**THRESHOLDS, **(th or {})}
    out: list[Diagnosis] = []
    gpu = run.get("device") == "cuda"
    peak_bw = peaks.get("gpu_peak_bandwidth_gbs" if gpu else "cpu_peak_bandwidth_gbs") or 0
    peak_fl = (peaks.get("gpu_peak_tflops_fp16", 0) * 1000) if gpu else peaks.get("cpu_peak_gflops", 0)
    if not gpu:  # a CPU run can only use the bandwidth and compute of the cores it runs on
        peak_bw = roof_at(peaks.get("cpu_bandwidth_by_threads"), run.get("threads"), peak_bw)
        peak_fl = roof_at(peaks.get("cpu_gflops_by_threads"), run.get("threads"), peak_fl)
    bw = (run.get("achieved_gbs") or 0) / peak_bw if peak_bw else None
    fl = (run.get("achieved_gflops") or 0) / peak_fl if peak_fl else None
    pct = lambda x: f"{100 * x:.0f} %"

    err = (run.get("error") or "").lower()
    if gpu and (("out of memory" in err) or (hwsum.get("vram_pct") or 0) > th["vram_pct"]):
        out.append(Diagnosis("VRAM-limited", f"VRAM use reached {hwsum.get('vram_pct', 0):.0f} %.",
                             "use 4-bit weights, shorter prompts or fewer simultaneous requests.", "Quantisation"))
    thr = [t for t in hwsum.get("throttle", []) if "thermal" in t]
    if gpu and ((hwsum.get("gpu_temp") or 0) >= th["gpu_temp"] or thr):
        out.append(Diagnosis("Thermal throttling", f"GPU temperature {hwsum.get('gpu_temp', 0):.0f} °C"
                             + (f", throttle flags: {', '.join(thr)}." if thr else "."),
                             "use performance mode, connect the charger and improve cooling."))
    eng = run.get("engine_cpu_pct")
    tot = hwsum.get("cpu_total")
    if eng is not None and tot is not None and tot - eng > th["interference_pct"]:
        out.append(Diagnosis("CPU interference", f"other programs used {tot - eng:.0f} % of all CPU time "
                             f"(model {eng:.0f} %, whole system {tot:.0f} %).",
                             "close other programs; they take cores and memory bandwidth from the model."))
    if not gpu and hwsum.get("max_core") is not None and hwsum.get("n_cores", 0) >= 2:
        if hwsum["max_core"] > th["serial_core"] and hwsum["busy_cores"] < th["serial_busy_cores"]:
            out.append(Diagnosis("Serial-bound (CPU)", f"one core is {hwsum['max_core']:.0f} % busy but only "
                                 f"{hwsum['busy_cores']:.1f} of {hwsum['n_cores']} cores are doing work.",
                                 "increase the number of threads.", "Multithreading"))
    if gpu and hwsum.get("max_core") is not None and run.get("batch", 1) == 1:
        low_gpu = (hwsum.get("gpu_util") or 100) < th["overhead_gpu_util"]
        low_bw = bw is not None and bw < th["overhead_bw"]
        if hwsum["max_core"] > th["overhead_core"] and (low_gpu or low_bw):
            out.append(Diagnosis("Overhead-bound", f"one CPU core is {hwsum['max_core']:.0f} % busy launching work, "
                                 f"GPU busy {hwsum.get('gpu_util', 0):.0f} %, bandwidth used "
                                 f"{pct(bw) if bw is not None else 'unknown'}.",
                                 "use the optimised engine (fused kernels and CUDA graphs).", "Optimised engine"))
    if bw is not None and fl is not None and bw > th["mem_bound_bw"] and fl < th["mem_bound_compute"]:
        if run.get("batch", 1) == 1:
            fix, sw = "serve several requests at once (batching) so each read of the weights makes several tokens.", "Batching"
        else:
            fix, sw = "use 8-bit or 4-bit weights so fewer bytes are read per token.", "Quantisation"
        if run.get("precision") in ("fp32", "fp16", "f16") and run.get("batch", 1) == 1:
            fix += " 8-bit or 4-bit weights also help."
        out.append(Diagnosis("Memory-bound decoding", f"bandwidth used {pct(bw)} of peak while compute is "
                             f"only {pct(fl)} of peak.", fix, sw))
    if fl is not None and fl > th["compute_bound"]:
        out.append(Diagnosis("Compute-bound", f"compute used {pct(fl)} of peak.",
                             "use lower precision with Tensor Cores or a smaller model."))
    return out


def headline(diags: list[Diagnosis]) -> str:
    return diags[0].name if diags else "No single limit"
