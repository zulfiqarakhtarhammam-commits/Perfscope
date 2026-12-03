"""The download scripts, with GitHub and Hugging Face simulated (no network needed)."""
import importlib.util
import io
import sys
import types
import zipfile
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent

ASSETS = ["llama-b7300-bin-macos-arm64.zip", "llama-b7300-bin-macos-x64.zip", "llama-b7300-bin-ubuntu-x64.zip",
          "llama-b7300-bin-ubuntu-vulkan-x64.zip", "llama-b7300-bin-win-cpu-arm64.zip", "llama-b7300-bin-win-cpu-x64.zip",
          "llama-b7300-bin-win-cuda-12.4-x64.zip", "llama-b7300-bin-win-cuda-13.1-x64.zip",
          "llama-b7300-bin-win-vulkan-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip",
          "cudart-llama-bin-win-cuda-13.1-x64.zip"]
ZIPS = {"llama-b7300-bin-win-cuda-12.4-x64.zip": ["llama-server.exe", "llama-quantize.exe", "ggml-cuda.dll"],
        "cudart-llama-bin-win-cuda-12.4-x64.zip": ["cudart64_12.dll", "cublas64_12.dll"],
        "llama-b7300-bin-win-cpu-x64.zip": ["llama-server.exe", "ggml-cpu.dll"],
        "llama-b7300-bin-ubuntu-x64.zip": ["build/bin/llama-server", "build/bin/llama-quantize", "build/bin/libggml.so"],
        "llama-b7300-bin-macos-arm64.zip": ["build/bin/llama-server", "build/bin/libggml.dylib"]}


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_zip(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n in files:
            z.writestr(n, b"x")
    return b.getvalue()


class FakeResponse:
    def __init__(self, status=200, json_data=None, content=b"", headers=None, text=""):
        self.status_code, self._json, self.content, self.headers, self.text = status, json_data, content, headers or {}, text

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise __import__("requests").HTTPError(str(self.status_code))

    def iter_content(self, n):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_github(fetched, api_ok=True, broken=()):
    def get(url, headers=None, timeout=0, stream=False, allow_redirects=True):
        if url.endswith("/releases/latest") and "api.github.com" in url:
            if not api_ok:
                return FakeResponse(403, {"message": "API rate limit exceeded for 1.2.3.4."})
            return FakeResponse(200, {"tag_name": "b7300", "assets": [
                {"name": n, "size": 10_000_000, "browser_download_url": "https://github.com/x/" + n} for n in ASSETS]})
        if url.endswith("/releases/latest"):
            return FakeResponse(302, headers={"Location": "https://github.com/ggml-org/llama.cpp/releases/tag/b7300"})
        if "/expanded_assets/b7300" in url:
            links = "".join(f'<a href="/ggml-org/llama.cpp/releases/download/b7300/{n}" rel="nofollow">' for n in ASSETS)
            return FakeResponse(200, text="<div>" + links + "</div>")
        name = url.rsplit("/", 1)[1]
        fetched.append(name)
        if name in broken:
            return FakeResponse(503)
        return FakeResponse(200, content=fake_zip(ZIPS[name]), headers={"Content-Length": "100"})
    return get


def run_get_llamacpp(tmp_path, system, machine, nvidia, args, api_ok=True, broken=()):
    m = load("get_llamacpp")
    m.ROOT = tmp_path
    m.DEST = tmp_path / "tools" / "llama.cpp"
    m.DOWNLOADS = tmp_path / "Downloads"
    fetched = []
    with mock.patch.object(m.requests, "get", fake_github(fetched, api_ok, broken)), \
            mock.patch.object(m.platform, "system", lambda: system), mock.patch.object(m.platform, "machine", lambda: machine), \
            mock.patch.object(m, "has_nvidia", lambda: nvidia), mock.patch.object(m, "verify", lambda: None), \
            mock.patch.object(m.time, "sleep", lambda s: None), mock.patch.object(sys, "argv", ["x"] + args):
        m.main()
    return m, fetched


@pytest.mark.parametrize("system,machine,nvidia,args,expected", [
    ("Windows", "AMD64", True, [], ["llama-b7300-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]),
    ("Windows", "AMD64", False, [], ["llama-b7300-bin-win-cpu-x64.zip"]),
    ("Windows", "AMD64", True, ["cpu"], ["llama-b7300-bin-win-cpu-x64.zip"]),
    ("Linux", "x86_64", False, [], ["llama-b7300-bin-ubuntu-x64.zip"]),
    ("Linux", "x86_64", True, [], ["llama-b7300-bin-ubuntu-x64.zip"]),
    ("Darwin", "arm64", False, [], ["llama-b7300-bin-macos-arm64.zip"]),
])
def test_get_llamacpp_picks_the_right_build(tmp_path, system, machine, nvidia, args, expected):
    m, fetched = run_get_llamacpp(tmp_path, system, machine, nvidia, args)
    assert fetched == expected
    server = "llama-server.exe" if system == "Windows" else "llama-server"
    assert (m.DEST / server).exists()  # flattened into one folder


def test_get_llamacpp_works_when_the_api_limit_is_hit(tmp_path):
    m, fetched = run_get_llamacpp(tmp_path, "Windows", "AMD64", True, [], api_ok=False)
    assert fetched == ["llama-b7300-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"]
    assert (m.DEST / "llama-server.exe").exists() and (m.DEST / "cudart64_12.dll").exists()


def test_get_llamacpp_falls_back_to_cpu_build_if_cuda_download_fails(tmp_path):
    m, fetched = run_get_llamacpp(tmp_path, "Windows", "AMD64", True, [], broken=("llama-b7300-bin-win-cuda-12.4-x64.zip",))
    assert fetched[-1] == "llama-b7300-bin-win-cpu-x64.zip" and fetched.count("llama-b7300-bin-win-cuda-12.4-x64.zip") == 3
    assert (m.DEST / "llama-server.exe").exists()


def _adopt(tmp_path, nvidia=True):
    m = load("get_llamacpp")
    m.ROOT, m.DEST, m.DOWNLOADS = tmp_path, tmp_path / "tools" / "llama.cpp", tmp_path / "Downloads"
    with mock.patch.object(m.platform, "system", lambda: "Windows"):
        return m, m.adopt_local(nvidia)


def test_uses_a_release_unzipped_into_the_wrong_folder(tmp_path):
    for folder, files in (("llama-b7300-bin-win-cuda-12.4-x64", ["llama-server.exe", "ggml-cuda.dll"]),
                          ("cudart-llama-bin-win-cuda-12.4-x64", ["cudart64_12.dll", "cublas64_12.dll"])):
        d = tmp_path / "tools" / folder
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_bytes(b"x")
    m, ok = _adopt(tmp_path)
    assert ok and {"llama-server.exe", "ggml-cuda.dll", "cudart64_12.dll", "cublas64_12.dll"} <= {p.name for p in m.DEST.iterdir()}


def test_uses_release_zips_saved_in_downloads(tmp_path):
    dl = tmp_path / "Downloads"
    dl.mkdir()
    for name, files in (("llama-b7300-bin-win-cuda-12.4-x64.zip", ["llama-server.exe", "ggml-cuda.dll"]),
                        ("cudart-llama-bin-win-cuda-12.4-x64.zip", ["cudart64_12.dll"]),
                        ("llama-b7300-bin-win-cpu-x64.zip", ["llama-server.exe"])):
        (dl / name).write_bytes(fake_zip(files))
    m, ok = _adopt(tmp_path, nvidia=True)
    assert ok and {"llama-server.exe", "ggml-cuda.dll", "cudart64_12.dll"} <= {p.name for p in m.DEST.iterdir()}


def test_nothing_local_means_download(tmp_path):
    m, ok = _adopt(tmp_path)
    assert not ok


def test_settings_find_llama_server_anywhere_under_tools(tmp_path, monkeypatch):
    from perfscope import settings
    monkeypatch.setattr(settings, "ROOT", tmp_path)
    monkeypatch.setattr(settings, "IS_WINDOWS", True)
    d = tmp_path / "tools" / "llama-b7300-bin-win-cuda-12.4-x64"
    d.mkdir(parents=True)
    (d / "llama-server.exe").write_bytes(b"x")
    s = settings.load(ROOT / "config" / "perfscope.toml")
    monkeypatch.setattr(settings.shutil, "which", lambda e: None)
    assert s.llama_tool("llama-server") == d / "llama-server.exe"


def test_verify_reports_missing_server(tmp_path):
    m = load("get_llamacpp")
    m.DEST = tmp_path
    with pytest.raises(SystemExit) as e:
        m.verify()
    assert "Manual fix" in str(e.value)


def test_get_models_downloads_and_converts(tmp_path, monkeypatch):
    calls = {"download": [], "snapshot": [], "quantize": []}
    files = {"unsloth/Qwen3-0.6B-GGUF": ["README.md", "Qwen3-0.6B-BF16.gguf", "Qwen3-0.6B-Q4_K_M.gguf",
                                         "Qwen3-0.6B-Q8_0.gguf", "Qwen3-0.6B-UD-Q4_K_XL.gguf"]}

    def fake_list(repo):
        if repo not in files:
            raise FileNotFoundError(repo)
        return files[repo]

    def fake_download(repo, name):
        p = tmp_path / "cache" / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"GGUF")
        calls["download"].append(name)
        return str(p)

    hub = types.ModuleType("huggingface_hub")
    hub.list_repo_files = fake_list
    hub.hf_hub_download = fake_download
    hub.snapshot_download = lambda repo, allow_patterns=None: calls["snapshot"].append(repo)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    m = load("get_models")
    cfg = (ROOT / "config" / "perfscope.toml").read_text().replace('gguf_dir = "models"', f'gguf_dir = "{tmp_path.as_posix()}/m"')
    (tmp_path / "t.toml").write_text(cfg)
    from perfscope import settings
    s = settings.load(tmp_path / "t.toml")

    def fake_run(cmd, check=False):
        calls["quantize"].append(cmd[-1])
        Path(cmd[-2]).write_bytes(b"GGUF")

    with mock.patch.object(m, "load", lambda: s), mock.patch.object(s, "llama_tool", lambda n: Path("llama-quantize")), \
            mock.patch.object(m.subprocess, "run", fake_run), mock.patch.object(sys, "argv", ["x"]):
        m.main()
    assert calls["snapshot"] == ["Qwen/Qwen3-0.6B"]
    assert sorted(p.name for p in (tmp_path / "m").glob("*.gguf")) == [
        "Qwen3-0.6B-F16.gguf", "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf"]
    assert calls["quantize"] == ["F16"]  # BF16 converted to F16
    assert (tmp_path / "m" / ".perfscope_models_ok").exists()
