"""install.py decisions: which PyTorch build, which paths, when a step is skipped."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("install", ROOT / "install.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_torch_build_choice(monkeypatch):
    m = load()
    monkeypatch.delenv("PERFSCOPE_TORCH_INDEX", raising=False)
    assert m.torch_target(False, True, "Windows") == "cuda"
    assert m.torch_target(True, True, "Windows") == "cpu"
    assert m.torch_target(False, False, "Linux") == "cpu"
    assert m.torch_target(False, False, "Darwin") == "mac"
    assert m.torch_command("cuda")[-2:] == ["-i", "https://download.pytorch.org/whl/cu128"]
    assert m.torch_command("cpu")[-2:] == ["-i", "https://download.pytorch.org/whl/cpu"]
    assert m.torch_command("mac")[-1] == "torch"


def test_windows_paths(monkeypatch):
    m = load()
    monkeypatch.setattr(m, "IS_WIN", True)
    assert m.venv_python().as_posix().endswith(".venv/Scripts/python.exe")
    monkeypatch.setattr(m, "IS_WIN", False)
    assert m.venv_python().as_posix().endswith(".venv/bin/python")


def test_models_ready_needs_files_and_marker(tmp_path):
    m = load()
    cfg = (ROOT / "config" / "perfscope.toml").read_text().replace('gguf_dir = "models"', f'gguf_dir = "{tmp_path.as_posix()}"')
    (tmp_path / "t.toml").write_text(cfg)
    from perfscope import settings
    s = settings.load(tmp_path / "t.toml")
    assert not m.models_ready(s)
    for p in ("f16", "q8_0", "q4_k_m"):
        s.gguf(p).write_bytes(b"x")
    assert not m.models_ready(s)
    (tmp_path / ".perfscope_models_ok").write_text("ok")
    assert m.models_ready(s)
