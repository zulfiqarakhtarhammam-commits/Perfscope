"""Project settings: reads config/perfscope.toml and finds tools and model files."""
from __future__ import annotations

import json
import os
import platform
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "perfscope.toml"
IS_WINDOWS = platform.system() == "Windows"


def _abs(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (ROOT / p)


@dataclass
class Settings:
    raw: dict
    path: Path

    # model ---------------------------------------------------------------
    @property
    def model_name(self) -> str:
        return self.raw["model"]["name"]

    @property
    def hf_path(self) -> str:
        """HF id or local folder for the PyTorch engine."""
        hp = self.raw["model"]["hf_path"]
        local = _abs(hp)
        return str(local) if local.exists() else hp

    def gguf(self, precision: str) -> Path:
        key = {"f16": "gguf_f16", "q8_0": "gguf_q8_0", "q4_k_m": "gguf_q4_k_m"}[precision]
        return _abs(self.raw["model"]["gguf_dir"]) / self.raw["model"][key]

    def available_gguf(self) -> dict[str, Path]:
        out = {}
        for prec in ("f16", "q8_0", "q4_k_m"):
            p = self.gguf(prec)
            if p.exists():
                out[prec] = p
        return out

    # llama.cpp -------------------------------------------------------------
    def llama_tool(self, name: str) -> Path | None:
        exe = name + (".exe" if IS_WINDOWS else "")
        candidates = [
            _abs(self.raw["llamacpp"]["bin_dir"]),
            _abs(self.raw["llamacpp"]["bin_dir"]) / "bin",
            _abs(self.raw["llamacpp"]["bin_dir"]) / "build" / "bin",
            ROOT / "tools" / "llama.cpp",
        ]
        for c in candidates:
            if (c / exe).exists():
                return c / exe
        found = shutil.which(exe)
        if found:
            return Path(found)
        # a release unzipped somewhere else inside tools/ (for example tools/llama-b7300-bin-win-cuda-12.4-x64/)
        hits = sorted((ROOT / "tools").rglob(exe)) if (ROOT / "tools").exists() else []
        return hits[0] if hits else None

    # bench -----------------------------------------------------------------
    @property
    def profile(self) -> str:
        return os.environ.get("PERFSCOPE_PROFILE", self.raw["bench"]["profile"])

    def bench_params(self, profile: str | None = None) -> dict:
        prof = profile or self.profile
        return dict(self.raw["bench"][prof])

    @property
    def results_dir(self) -> Path:
        p = _abs(self.raw["bench"]["results_dir"])
        p.mkdir(parents=True, exist_ok=True)
        (p / "figures").mkdir(exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        return self.results_dir / "perfscope.db"

    @property
    def monitor_interval(self) -> float:
        return float(self.raw["monitor"]["interval_s"])

    # hardware peaks ---------------------------------------------------------
    def peaks(self) -> dict:
        """Peak bandwidth and compute, from config or from calibration.json."""
        hw = self.raw.get("hardware", {})
        calib = {}
        cfile = self.results_dir / "calibration.json"
        if cfile.exists():
            calib = json.loads(cfile.read_text())
        def pick(key):
            v = float(hw.get(key, 0) or 0)
            return v if v > 0 else float(calib.get(key, 0) or 0)
        return {
            "cpu_peak_bandwidth_gbs": pick("cpu_peak_bandwidth_gbs"),
            "cpu_peak_gflops": pick("cpu_peak_gflops"),
            "gpu_peak_bandwidth_gbs": pick("gpu_peak_bandwidth_gbs"),
            "gpu_peak_tflops_fp16": pick("gpu_peak_tflops_fp16"),
            "cpu_bandwidth_by_threads": calib.get("cpu_bandwidth_by_threads", {}),
            "cpu_gflops_by_threads": calib.get("cpu_gflops_by_threads", {}),
        }


def load(path: str | Path | None = None) -> Settings:
    path = Path(path) if path else Path(os.environ.get("PERFSCOPE_CONFIG", DEFAULT_CONFIG))
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return Settings(raw=raw, path=path)
