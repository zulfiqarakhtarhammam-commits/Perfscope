"""PerfScope installer: one command sets up everything, and running it again only does what is missing.

    Windows:        double click setup_windows.bat
    Linux / macOS:  bash setup.sh
    By hand:        python install.py          (python install.py cpu forces the CPU version,
                                                 python install.py check only reports the status)

Steps: check Python, create .venv, install PyTorch (CUDA build if an NVIDIA GPU is found),
install the other packages, download llama.cpp, download the model, measure the machine's peaks."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
IS_WIN = os.name == "nt"
TORCH_INDEX = {"cuda": "https://download.pytorch.org/whl/cu128", "cpu": "https://download.pytorch.org/whl/cpu"}
MIN_PY, MAX_PY = (3, 11), (3, 13)


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if IS_WIN else "bin/python")


LOG = ROOT / "setup_log.txt"


class _Tee:
    """Everything printed also goes to setup_log.txt, so a failed setup can be read afterwards."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        try:
            self.stream.write(text)
        except UnicodeEncodeError:  # a console that cannot show some character
            self.stream.write(text.encode("ascii", "replace").decode())
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.stream.flush()


def say(step: str, msg: str):
    print(f"\n[{step}] {msg}", flush=True)


def run(cmd, env=None):
    cmd = [str(c) for c in cmd]
    print("    " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(f"\nSetup stopped: the command above failed (exit code {rc}).\n"
                         "Read the message above it, fix the cause, and run the setup again: "
                         "finished steps are skipped.\n"
                         f"Everything is saved in {LOG.name}; send that file if you need help.")


def venv_ok(code: str) -> bool:
    """True if this Python code runs without error inside .venv."""
    if not venv_python().exists():
        return False
    return subprocess.run([str(venv_python()), "-c", code], cwd=ROOT, capture_output=True).returncode == 0


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=30)
        return r.returncode == 0 and "GPU" in r.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def torch_target(force_cpu: bool, nvidia: bool, system: str) -> str:
    if system == "Darwin":
        return "mac"
    return "cuda" if nvidia and not force_cpu else "cpu"


def torch_command(target: str) -> list[str]:
    """pip arguments that install the right PyTorch build."""
    cmd = [str(venv_python()), "-m", "pip", "install", "torch"]
    index = os.environ.get("PERFSCOPE_TORCH_INDEX")  # "pypi" uses the default index (for testing)
    if index == "pypi" or target == "mac":
        return cmd
    return cmd + ["-i", index or TORCH_INDEX[target]]


def settings():
    sys.path.insert(0, str(ROOT))
    from perfscope.settings import load
    return load()


def models_ready(s) -> bool:
    files = [s.gguf(p) for p in ("f16", "q8_0", "q4_k_m")]
    marker = files[0].parent / ".perfscope_models_ok"
    return all(f.exists() for f in files) and marker.exists()


def status():
    s = settings()
    nv = has_nvidia()
    rows = [
        ("Python", f"{sys.version.split()[0]} ({'ok' if MIN_PY <= sys.version_info[:2] <= MAX_PY else 'use 3.11, 3.12 or 3.13'})"),
        ("NVIDIA GPU", "found" if nv else "not found (CPU steps only)"),
        (".venv", "ready" if venv_python().exists() else "missing"),
        ("PyTorch", "with CUDA" if venv_ok("import torch; assert torch.cuda.is_available()") else
         ("CPU only" if venv_ok("import torch") else "missing")),
        ("Other packages", "ready" if venv_ok("import transformers, streamlit, plotly, psutil, gguf") else "missing"),
        ("llama.cpp", str(s.llama_tool("llama-server") or "missing")),
        ("Model files", "ready" if models_ready(s) else "missing"),
        ("Calibration", "done" if (s.results_dir / "calibration.json").exists() else "not yet"),
    ]
    w = max(len(r[0]) for r in rows)
    for k, v in rows:
        print(f"  {k:<{w}}  {v}")
    return rows


def main(argv: list[str]) -> int:
    mode = (argv[1] if len(argv) > 1 else "auto").lower()
    if mode != "check":
        log = open(LOG, "w", encoding="utf-8")
        sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    if mode in ("-h", "help"):
        print(__doc__)
        return 0
    v = sys.version_info[:2]
    if v < MIN_PY:
        raise SystemExit(f"PerfScope needs Python 3.11 or newer; this is {sys.version.split()[0]}.\n"
                         "Install Python 3.12 from https://www.python.org/downloads/ "
                         "(on Windows tick 'Add python.exe to PATH') and run the setup again.")
    if mode == "check":
        status()
        return 0
    if v > MAX_PY:
        print(f"Warning: Python {v[0]}.{v[1]} is newer than PyTorch may support yet. If the PyTorch step fails, "
              "install Python 3.12 and run the setup again.")
    system = platform.system()
    nvidia = has_nvidia()
    target = torch_target(mode == "cpu", nvidia, system)
    print(f"PerfScope setup in {ROOT}\n  system: {system} {platform.machine()}, Python {sys.version.split()[0]}, "
          f"NVIDIA GPU: {'yes' if nvidia else 'no'}, PyTorch build: {target}")

    say("1/7", "Python environment (.venv)")
    if venv_python().exists():
        print("    already there")
    else:
        run([sys.executable, "-m", "venv", VENV])
        run([venv_python(), "-m", "pip", "install", "-U", "pip"])

    say("2/7", f"PyTorch ({'CUDA' if target == 'cuda' else 'CPU'} build, about {'2.5' if target == 'cuda' else '0.3'} GB)")
    want_cuda = target == "cuda"
    if venv_ok("import torch" + ("; assert torch.cuda.is_available()" if want_cuda else "")):
        print("    already installed")
    else:
        if want_cuda and venv_ok("import torch"):  # a CPU build is installed but a GPU is present
            run([venv_python(), "-m", "pip", "uninstall", "-y", "torch"])
        run(torch_command(target))

    say("3/7", "Other Python packages (requirements.txt)")
    if venv_ok("import transformers, streamlit, plotly, psutil, gguf, pandas, matplotlib, huggingface_hub, pynvml, truststore"):
        print("    already installed")
    else:
        run([venv_python(), "-m", "pip", "install", "-r", ROOT / "requirements.txt"])

    s = settings()
    say("4/7", "llama.cpp (the optimised engine, downloaded automatically)")
    found = s.llama_tool("llama-server")
    if found and (ROOT / "tools") not in found.parents:
        print(f"    using your own build: {found}")
    else:  # checks the installed copy, uses files you already downloaded, or downloads it
        run([venv_python(), ROOT / "scripts" / "get_llamacpp.py"] + (["cpu"] if mode == "cpu" else []))
        if not s.llama_tool("llama-server"):
            raise SystemExit("\nSetup stopped: llama.cpp was not installed, so C2, C4, C5 and C6 cannot run.\n"
                             "Read the message above and run the setup again.")

    say("5/7", f"Model files for {s.model_name} (about 4 GB the first time)")
    if models_ready(s):
        print("    already downloaded")
    else:
        run([venv_python(), ROOT / "scripts" / "get_models.py"])

    say("6/7", "Hardware check")
    run([venv_python(), "-m", "perfscope.hw"])

    say("7/7", "Measuring this machine's peak bandwidth and compute (about 1 minute)")
    if (s.results_dir / "calibration.json").exists():
        print("    already measured (delete results/calibration.json to measure again)")
    else:
        run([venv_python(), "-m", "perfscope.calibrate"])

    print("\nSetup finished. Status:")
    status()
    start = "start_dashboard.bat" if IS_WIN else "bash start_dashboard.sh"
    bench = "run_benchmarks.bat" if IS_WIN else "bash run_benchmarks.sh"
    print(f"\nNext:\n  {start:<24} opens the dashboard in your browser\n  {bench:<24} runs all experiments and makes the charts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
