"""Engine factory."""
from __future__ import annotations

from ..configs import ENGINE_TORCH, RunConfig
from ..settings import Settings
from .base import Backend, BatchResult, RequestResult
from .llamacpp_backend import LlamaServerBackend
from .torch_backend import TorchBackend, torch_int8_available


class Unavailable(RuntimeError):
    """The configuration cannot run on this machine (no GPU, missing file, ...)."""


def check(cfg: RunConfig, s: Settings) -> str | None:
    """Return a reason why cfg cannot run here, or None if it can."""
    if cfg.device == "cuda":
        from .. import hw
        if cfg.engine == ENGINE_TORCH and not hw.has_cuda_torch():
            return "PyTorch was installed without CUDA or no NVIDIA GPU was found"
        if cfg.engine != ENGINE_TORCH and hw.gpu_info() is None:
            return "no NVIDIA GPU was found"
    if cfg.engine == ENGINE_TORCH:
        if cfg.precision == "int8" and not torch_int8_available():
            return "this PyTorch version has no dynamic INT8 quantisation"
        return None
    if s.llama_tool("llama-server") is None:
        return ("llama.cpp is not installed yet. Run setup_windows.bat (Linux and macOS: bash setup.sh) again: "
                "its step 4 downloads it into tools/llama.cpp")
    if not s.gguf(cfg.precision).exists():
        return (f"model file {s.gguf(cfg.precision).name} is missing. Run setup_windows.bat "
                "(Linux and macOS: bash setup.sh) again: its step 5 downloads it")
    return None


def make_backend(cfg: RunConfig, s: Settings, ctx_per_slot: int = 1024) -> Backend:
    why = check(cfg, s)
    if why:
        raise Unavailable(why)
    if cfg.engine == ENGINE_TORCH:
        return TorchBackend(cfg, s.hf_path)
    return LlamaServerBackend(cfg, s.llama_tool("llama-server"), s.gguf(cfg.precision),
                              ctx_per_slot=ctx_per_slot, log_dir=s.results_dir / "logs")


__all__ = ["Backend", "BatchResult", "RequestResult", "make_backend", "check", "Unavailable",
           "torch_int8_available"]
