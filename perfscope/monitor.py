"""Monitoring agent: samples CPU (psutil) and NVIDIA GPU (NVML) once per interval.

Run it as its own process so it does not compete with the model:
    python -m perfscope.monitor                # writes to results/perfscope.db until stopped
The dashboard uses the Sampler class directly in a background thread."""
from __future__ import annotations

import argparse
import collections
import threading
import time

import psutil

from . import hw

THROTTLE_NAMES = {
    0x0000000000000002: "app_clock",       # applications clock setting
    0x0000000000000004: "sw_power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000020: "sw_thermal",
    0x0000000000000040: "hw_thermal",
    0x0000000000000080: "hw_power_brake",
}


class Sampler:
    def __init__(self, interval: float = 1.0, gpu_index: int = 0, store=None, keep: int = 600):
        self.interval = interval
        self.store = store
        self.history: collections.deque = collections.deque(maxlen=keep)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.nv = hw.nvml()
        self.h = None
        if self.nv is not None:
            try:
                self.h = self.nv.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception:
                self.h = None
        psutil.cpu_percent(percpu=True)  # first call primes the counters

    def sample(self) -> dict:
        per_core = psutil.cpu_percent(percpu=True)
        vm = psutil.virtual_memory()
        try:
            freq = psutil.cpu_freq().current
        except Exception:
            freq = None
        s = {
            "t": time.time(),
            "cpu_total": sum(per_core) / max(1, len(per_core)),
            "cpu_per_core": per_core,
            "cpu_freq_mhz": freq,
            "ram_used_gb": (vm.total - vm.available) / 1e9,
            "ram_pct": vm.percent,
        }
        if self.h is not None:
            nv, h = self.nv, self.h
            def g(fn, *a):
                try:
                    return fn(h, *a)
                except Exception:
                    return None
            util = g(nv.nvmlDeviceGetUtilizationRates)
            mem = g(nv.nvmlDeviceGetMemoryInfo)
            power = g(nv.nvmlDeviceGetPowerUsage)
            reasons = g(nv.nvmlDeviceGetCurrentClocksThrottleReasons) or 0
            s.update({
                "gpu_util": util.gpu if util else None,
                "gpu_mem_util": util.memory if util else None,
                "vram_used_gb": mem.used / 1e9 if mem else None,
                "vram_total_gb": mem.total / 1e9 if mem else None,
                "gpu_temp": g(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
                "gpu_power_w": power / 1000 if power is not None else None,
                "gpu_sm_clock": g(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM),
                "gpu_throttle": ",".join(n for b, n in THROTTLE_NAMES.items() if reasons & b),
            })
        return s

    def _loop(self):
        nxt = time.time()
        while not self._stop.is_set():
            s = self.sample()
            self.history.append(s)
            if self.store is not None:
                try:
                    self.store.add_sample(s)
                except Exception:
                    pass
            nxt += self.interval
            self._stop.wait(max(0.0, nxt - time.time()))

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="perfscope-sampler")
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def latest(self) -> dict | None:
        return self.history[-1] if self.history else None

    def window(self, seconds: float) -> list[dict]:
        t = time.time() - seconds
        return [s for s in list(self.history) if s["t"] >= t]


def main():
    from .settings import load
    from .store import Store
    ap = argparse.ArgumentParser(description="PerfScope monitoring agent")
    ap.add_argument("--db", default=None)
    ap.add_argument("--interval", type=float, default=None)
    ap.add_argument("--duration", type=float, default=0, help="seconds, 0 = until stopped")
    a = ap.parse_args()
    s = load()
    store = Store(a.db or s.db_path)
    smp = Sampler(a.interval or s.monitor_interval, store=store)
    smp.start()
    print(f"monitoring every {smp.interval} s into {store.path} (Ctrl+C to stop)", flush=True)
    try:
        t0 = time.time()
        while not a.duration or time.time() - t0 < a.duration:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    smp.stop()


if __name__ == "__main__":
    main()
