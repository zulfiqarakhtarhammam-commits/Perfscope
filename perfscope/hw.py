"""Hardware detection: CPU cores, RAM, NVIDIA GPU (through NVML)."""
from __future__ import annotations

import functools
import platform

import psutil


@functools.lru_cache(maxsize=1)
def cpu_info() -> dict:
    name = platform.processor() or platform.machine()
    try:  # nicer name on Linux
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            import winreg  # type: ignore
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    phys = psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
    logical = psutil.cpu_count() or phys
    return {
        "name": name,
        "physical_cores": int(phys),
        "logical_cores": int(logical),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": f"{platform.system()} {platform.release()}",
    }


_NVML_OK = None


def nvml():
    """Return the pynvml module after init, or None when no NVIDIA GPU or driver."""
    global _NVML_OK
    if _NVML_OK is False:
        return None
    try:
        import pynvml  # provided by the nvidia-ml-py package
        if not _NVML_OK:
            pynvml.nvmlInit()
            _NVML_OK = True
        return pynvml
    except Exception:
        _NVML_OK = False
        return None


@functools.lru_cache(maxsize=1)
def gpu_info(index: int = 0) -> dict | None:
    nv = nvml()
    if nv is None:
        return None
    try:
        if nv.nvmlDeviceGetCount() <= index:
            return None
        h = nv.nvmlDeviceGetHandleByIndex(index)
        name = nv.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        info = {"name": name, "vram_gb": round(mem.total / 1e9, 1)}
        try:
            bus = nv.nvmlDeviceGetMemoryBusWidth(h)  # bits
            mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
            # NVML reports the GDDR6 memory clock such that bandwidth = bus/8 * clock * 2.
            info["spec_bandwidth_gbs"] = round(bus / 8 * mclk * 2 / 1000, 1)
            info["bus_width_bits"] = bus
        except Exception:
            pass
        try:
            info["max_sm_clock_mhz"] = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)
        except Exception:
            pass
        try:
            drv = nv.nvmlSystemGetDriverVersion()
            info["driver"] = drv.decode() if isinstance(drv, bytes) else drv
        except Exception:
            pass
        return info
    except Exception:
        return None


def has_cuda_torch() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def summary() -> dict:
    return {"cpu": cpu_info(), "gpu": gpu_info(), "torch_cuda": has_cuda_torch()}


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2))
