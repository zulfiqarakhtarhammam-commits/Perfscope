"""Run configurations: the optimisation ladder (C0 to C6) and the dashboard switches."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from . import hw

ENGINE_TORCH = "torch"      # PyTorch + Hugging Face Transformers, eager mode
ENGINE_LLAMA = "llamacpp"   # llama.cpp (SIMD kernels on CPU, fused kernels and CUDA graphs on GPU)


@dataclass(frozen=True)
class RunConfig:
    engine: str            # "torch" or "llamacpp"
    device: str            # "cpu" or "cuda"
    precision: str         # torch: fp32 | fp16 | int8 ; llamacpp: f16 | q8_0 | q4_k_m
    threads: int = 1
    batch: int = 1
    label: str = ""        # ladder name, for example "C3"

    def key(self) -> str:
        return f"{self.engine}|{self.device}|{self.precision}|t{self.threads}|b{self.batch}"

    def short(self) -> str:
        eng = "PyTorch" if self.engine == ENGINE_TORCH else "llama.cpp"
        dev = "GPU" if self.device == "cuda" else f"CPU {self.threads}T"
        s = f"{eng} {dev} {self.precision.upper()}"
        if self.batch > 1:
            s += f" x{self.batch}"
        return s

    def name(self) -> str:
        return f"{self.label} {self.short()}" if self.label else self.short()

    def as_dict(self) -> dict:
        return asdict(self)

    def bytes_per_weight(self) -> float:
        return {"fp32": 4, "fp16": 2, "int8": 1, "f16": 2, "q8_0": 1.0625, "q4_k_m": 0.5625}[self.precision]


LADDER_INFO = {
    "C0": ("CPU, 1 thread", "Baseline: PyTorch FP32 on one CPU thread"),
    "C1": ("CPU, N threads", "Shared memory multithreading over all physical cores"),
    "C2": ("CPU, 4-bit, SIMD", "llama.cpp SIMD kernels with 4-bit weights on all cores"),
    "C3": ("GPU FP16", "Offload to the GPU in half precision (PyTorch)"),
    "C4": ("GPU engine", "Optimised GPU engine: fused kernels and CUDA graphs (llama.cpp)"),
    "C5": ("GPU + batching", "Several requests share each read of the weights"),
    "C6": ("GPU 4-bit", "Stretch goal: 4-bit weights on the GPU"),
}


def ladder(threads: int | None = None, batch: int = 8) -> dict[str, RunConfig]:
    n = threads or hw.cpu_info()["physical_cores"]
    return {
        "C0": RunConfig(ENGINE_TORCH, "cpu", "fp32", 1, 1, "C0"),
        "C1": RunConfig(ENGINE_TORCH, "cpu", "fp32", n, 1, "C1"),
        "C2": RunConfig(ENGINE_LLAMA, "cpu", "q4_k_m", n, 1, "C2"),
        "C3": RunConfig(ENGINE_TORCH, "cuda", "fp16", n, 1, "C3"),
        "C4": RunConfig(ENGINE_LLAMA, "cuda", "f16", n, 1, "C4"),
        "C5": RunConfig(ENGINE_LLAMA, "cuda", "f16", n, batch, "C5"),
        "C6": RunConfig(ENGINE_LLAMA, "cuda", "q4_k_m", n, 1, "C6"),
    }


def ladder_label(cfg: RunConfig, n_cores: int | None = None) -> str:
    """Name the ladder rung that matches a configuration, or 'custom'."""
    n = n_cores or hw.cpu_info()["physical_cores"]
    for name, rc in ladder(n, cfg.batch if cfg.batch > 1 else 8).items():
        same = (rc.engine, rc.device, rc.precision) == (cfg.engine, cfg.device, cfg.precision)
        if not same:
            continue
        if name == "C5" and cfg.batch > 1:
            return "C5"
        if name != "C5" and cfg.batch == 1:
            if cfg.device == "cpu" and cfg.engine == ENGINE_TORCH:
                return "C0" if cfg.threads == 1 else "C1"
            return name
    return "custom"


@dataclass
class Switches:
    """The HPC switches shown in the dashboard."""
    multithreading: bool = False
    threads: int = 0              # 0 means all physical cores
    gpu: bool = False
    engine: bool = False          # optimised engine (llama.cpp)
    quant: str = "off"            # off | 8-bit | 4-bit
    batching: bool = False
    batch: int = 8


def from_switches(sw: Switches, torch_int8_ok: bool = True) -> tuple[RunConfig, list[str]]:
    """Turn the switches into a runnable configuration. Returns (config, notes)."""
    notes: list[str] = []
    n = hw.cpu_info()["physical_cores"]
    threads = (sw.threads or n) if sw.multithreading else 1
    device = "cuda" if sw.gpu else "cpu"
    engine = ENGINE_LLAMA if sw.engine else ENGINE_TORCH
    batch = max(2, sw.batch) if sw.batching else 1

    if engine == ENGINE_TORCH:
        if sw.quant == "off":
            precision = "fp16" if device == "cuda" else "fp32"
        elif device == "cpu" and sw.quant == "8-bit" and torch_int8_ok:
            precision = "int8"
            notes.append("PyTorch 8-bit uses dynamic INT8 quantisation of the linear layers.")
        else:
            engine = ENGINE_LLAMA
            notes.append(f"{sw.quant} weights need the optimised engine, so llama.cpp is used.")
    if engine == ENGINE_LLAMA:
        precision = {"off": "f16", "8-bit": "q8_0", "4-bit": "q4_k_m"}[sw.quant]

    cfg = RunConfig(engine, device, precision, threads, batch)
    cfg = replace(cfg, label=ladder_label(cfg, n))
    return cfg, notes
