"""Switches, detector, monitor (with a simulated NVIDIA GPU), runner and store. No model or GPU needed."""
import itertools
import sys
import types

import pytest

from perfscope import configs, detector, hw


@pytest.fixture
def fake_gpu(monkeypatch):
    nv = types.ModuleType("pynvml")
    nv.NVML_CLOCK_MEM, nv.NVML_CLOCK_SM, nv.NVML_TEMPERATURE_GPU = 2, 0, 0
    nv.nvmlInit = lambda: None
    nv.nvmlDeviceGetCount = lambda: 1
    nv.nvmlDeviceGetHandleByIndex = lambda i: "h"
    nv.nvmlDeviceGetName = lambda h: b"NVIDIA GeForce RTX 4060 Laptop GPU"
    nv.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(total=8.0e9, used=7.6e9, free=0.4e9)
    nv.nvmlDeviceGetMemoryBusWidth = lambda h: 128
    nv.nvmlDeviceGetMaxClockInfo = lambda h, k: 8001 if k == 2 else 2370
    nv.nvmlSystemGetDriverVersion = lambda: "580.88"
    nv.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=45, memory=30)
    nv.nvmlDeviceGetPowerUsage = lambda h: 52000
    nv.nvmlDeviceGetCurrentClocksThrottleReasons = lambda h: 0x20 | 0x04
    nv.nvmlDeviceGetTemperature = lambda h, k: 87
    nv.nvmlDeviceGetClockInfo = lambda h, k: 1800
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(hw, "_NVML_OK", None)
    hw.gpu_info.cache_clear()
    yield nv
    hw.gpu_info.cache_clear()
    hw._NVML_OK = None


PEAKS = {"gpu_peak_bandwidth_gbs": 230.0, "gpu_peak_tflops_fp16": 20.0, "cpu_peak_bandwidth_gbs": 21.8,
         "cpu_peak_gflops": 224, "cpu_bandwidth_by_threads": {"1": 13.8, "2": 21.8}, "cpu_gflops_by_threads": {"1": 171, "2": 224}}


def test_gpu_info_and_monitor(fake_gpu):
    from perfscope import monitor
    g = hw.gpu_info()
    assert g["name"].startswith("NVIDIA GeForce RTX 4060") and g["spec_bandwidth_gbs"] == 256.0
    s = monitor.Sampler(interval=0.1).sample()
    assert s["gpu_util"] == 45 and s["gpu_temp"] == 87 and s["gpu_power_w"] == 52.0
    assert set(s["gpu_throttle"].split(",")) == {"sw_thermal", "sw_power_cap"}


def gpu_sample(**kw):
    s = {"t": 0, "cpu_total": 15, "cpu_per_core": [60, 10, 5, 3, 2, 4, 1, 3], "ram_pct": 40, "gpu_util": 92,
         "vram_used_gb": 2.0, "vram_total_gb": 8.0, "gpu_temp": 65, "gpu_power_w": 50, "gpu_throttle": ""}
    s.update(kw)
    return s


def names(run, samples):
    return [d.name for d in detector.diagnose(run, detector.summarise_samples(samples), PEAKS)]


def test_detector_gpu_rules():
    hot = gpu_sample(gpu_util=45, vram_used_gb=7.6, gpu_temp=87, gpu_throttle="sw_thermal",
                     cpu_per_core=[97, 10, 5, 3, 2, 4, 1, 3])
    n = names({"device": "cuda", "batch": 1, "precision": "fp16", "achieved_gbs": 40, "achieved_gflops": 40,
               "engine_cpu_pct": 14}, [hot] * 3)
    assert n[:2] == ["VRAM-limited", "Thermal throttling"] and "Overhead-bound" in n
    d = detector.diagnose({"device": "cuda", "batch": 1, "precision": "f16", "achieved_gbs": 190, "achieved_gflops": 190},
                          detector.summarise_samples([gpu_sample()] * 3), PEAKS)
    assert [x.name for x in d] == ["Memory-bound decoding"] and d[0].switch == "Batching"
    assert names({"device": "cuda", "batch": 16, "error": "CUDA error: out of memory"}, [gpu_sample()])[0] == "VRAM-limited"


def test_detector_cpu_rules():
    one_core = {"t": 0, "cpu_total": 52, "cpu_per_core": [100, 4], "ram_pct": 40}
    n = names({"device": "cpu", "threads": 1, "batch": 1, "precision": "fp32", "achieved_gbs": 9.5,
               "achieved_gflops": 4.4, "engine_cpu_pct": 50}, [one_core] * 3)
    assert n == ["Serial-bound (CPU)", "Memory-bound decoding"]  # C0 on the development machine
    busy = {"t": 0, "cpu_total": 99, "cpu_per_core": [99, 99], "ram_pct": 40}
    n = names({"device": "cpu", "threads": 1, "batch": 1, "precision": "q4_k_m", "achieved_gbs": 4.6,
               "achieved_gflops": 12, "engine_cpu_pct": 50}, [busy] * 3)
    assert n[0] == "CPU interference"


def test_every_switch_combination_runs_somewhere():
    seen = set()
    for mt, gpu, eng, quant, bat in itertools.product([0, 1], [0, 1], [0, 1], ["off", "8-bit", "4-bit"], [0, 1]):
        sw = configs.Switches(bool(mt), 0, bool(gpu), bool(eng), quant, bool(bat), 8)
        cfg, _ = configs.from_switches(sw, torch_int8_ok=True)
        assert cfg.device == ("cuda" if gpu else "cpu") and cfg.batch == (8 if bat else 1)
        assert (cfg.engine == "llamacpp") == bool(eng or quant == "4-bit" or (quant == "8-bit" and gpu))
        seen.add(cfg.label)
    assert {"C0", "C1", "C2", "C3", "C4", "C5", "C6"} <= seen
    for name, c in configs.ladder().items():
        assert configs.ladder_label(c) == name


def test_runner_keeps_batches_full_and_store_roundtrip(tmp_path):
    from perfscope.backends.base import BatchResult, RequestResult
    from perfscope.runner import metrics, run_prompts
    from perfscope.store import Store

    class Fake:
        def generate(self, group, n, ignore_eos=True):
            reqs = [RequestResult(i, len(p), 0.0, [0.5 + 0.1 * k for k in range(n)]) for i, p in enumerate(group)]
            return BatchResult(reqs, 0.0, 0.5 + 0.1 * (n - 1))

        def weight_bytes(self):
            return 1_000_000_000

        def kv_bytes_per_token(self):
            return 0

        def param_count(self):
            return 500_000_000

    for n_prompts, batch in [(2, 8), (10, 8), (50, 16), (3, 2)]:
        res = run_prompts(Fake(), [[1] * 4 for _ in range(n_prompts)], 11, batch)
        assert all(len(b.requests) == batch for b in res)
    res = run_prompts(Fake(), [[1] * 4], 11, 1)
    m = metrics(res, Fake(), configs.RunConfig("llamacpp", "cpu", "q4_k_m", 2), 4, 11)
    assert abs(m["decode_tps"] - 10.0) < 1e-6 and abs(m["achieved_gbs"] - 10.0) < 1e-6
    st = Store(tmp_path / "x.db")
    rid = st.add_run({"exp": "E1", "label": "C2", "engine": "llamacpp", "throughput": m["throughput"], "extra": {"a": 1}})
    st.add_sample({"t": 1.0, "cpu_total": 50, "cpu_per_core": [50, 50]})
    assert rid == 1 and st.samples_between(0, 2)[0]["cpu_per_core"] == [50, 50]
