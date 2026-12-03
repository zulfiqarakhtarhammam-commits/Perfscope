"""Download a prebuilt llama.cpp release into tools/llama.cpp (the optimised engine for C2, C4, C5, C6).

Windows + NVIDIA: the CUDA build and its CUDA runtime DLLs (no CUDA toolkit needed, only the NVIDIA driver).
Windows without NVIDIA, Linux and macOS: the CPU build. For CUDA on Linux, build from source (see README).

    python scripts/get_llamacpp.py            # pick automatically
    python scripts/get_llamacpp.py cpu        # force the CPU build

If the GitHub API refuses (for example its limit of 60 requests per hour, shared by everyone behind one campus
network address), the release page itself is read instead. Set GITHUB_TOKEN to use a personal token."""
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "tools" / "llama.cpp"
REPO = "ggml-org/llama.cpp"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
MANUAL = (f"Manual fix: open https://github.com/{REPO}/releases/latest, download the zip files for your system\n"
          "(Windows with NVIDIA: 'llama-...-bin-win-cuda-12...-x64.zip' AND 'cudart-llama-bin-win-cuda-12...-x64.zip';\n"
          " Windows without NVIDIA: 'llama-...-bin-win-cpu-x64.zip'), unzip ALL files of both into\n"
          f"  {DEST}\nso that llama-server.exe is directly in that folder, then run the setup again.")


def has_nvidia() -> bool:
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        return False


def _get(url, **kw):
    headers = {"User-Agent": "perfscope-setup"}
    if os.environ.get("GITHUB_TOKEN") and "api.github.com" in url:
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    return requests.get(url, headers=headers, timeout=kw.pop("timeout", 60), **kw)


def release_assets() -> tuple[str, list[dict]]:
    """(tag, assets) of the latest release: GitHub API first, the release web page as a fallback."""
    for attempt in range(3):
        try:
            r = _get(API)
            data = r.json()
            if r.status_code == 200 and data.get("assets"):
                return data["tag_name"], [{"name": a["name"], "url": a["browser_download_url"], "size": a.get("size", 0)}
                                          for a in data["assets"]]
            print(f"GitHub API answered {r.status_code}: {str(data.get('message', ''))[:120]}")
            break
        except (requests.RequestException, ValueError) as e:
            print(f"GitHub API not reachable ({e.__class__.__name__}), retrying ...")
            time.sleep(2 * (attempt + 1))
    print("reading the release page instead of the API")
    r = _get(f"https://github.com/{REPO}/releases/latest", allow_redirects=False)
    loc = r.headers.get("Location", "")
    m = re.search(r"/releases/tag/([^/?#]+)", loc)
    if not m:
        raise SystemExit("could not find the latest llama.cpp release.\n" + MANUAL)
    tag = m.group(1)
    html = _get(f"https://github.com/{REPO}/releases/expanded_assets/{tag}").text
    links = sorted(set(re.findall(r'href="(/' + re.escape(REPO) + r'/releases/download/[^"]+?\.zip)"', html)))
    if not links:
        raise SystemExit("the llama.cpp release page listed no files.\n" + MANUAL)
    return tag, [{"name": l.rsplit("/", 1)[1], "url": "https://github.com" + l, "size": 0} for l in links]


def pick(assets, must, avoid=()):
    for a in assets:
        n = a["name"].lower()
        if all(m in n for m in must) and not any(x in n for x in avoid) and n.endswith(".zip"):
            return a
    return None


def fetch(asset):
    """Download (with retries and progress) and unzip every file flat into DEST."""
    if asset is None:
        raise RuntimeError("no matching file in this release")
    size = f" ({asset['size'] / 1e6:.0f} MB)" if asset.get("size") else ""
    print(f"downloading {asset['name']}{size}", flush=True)
    tmp = Path(tempfile.gettempdir()) / asset["name"]
    for attempt in range(3):
        try:
            with _get(asset["url"], stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0)) or asset.get("size", 0)
                done, shown = 0, -10
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if total and 100 * done // total >= shown + 10:
                            shown = 100 * done // total
                            print(f"  {shown:3d} %", flush=True)
            with zipfile.ZipFile(tmp) as z:
                for m in z.infolist():
                    if m.is_dir():
                        continue
                    with z.open(m) as src, open(DEST / Path(m.filename).name, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            tmp.unlink(missing_ok=True)
            return
        except (requests.RequestException, zipfile.BadZipFile, OSError) as e:
            print(f"  download failed ({e.__class__.__name__}: {str(e)[:100]}), retry {attempt + 1} of 3")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"could not download {asset['name']}")


def server_path() -> Path:
    return DEST / ("llama-server.exe" if platform.system() == "Windows" else "llama-server")


def verify() -> None:
    exe = server_path()
    if not exe.exists():
        raise SystemExit("llama-server was not installed.\n" + MANUAL)
    try:
        out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60)
        text = (out.stdout + out.stderr).strip().splitlines()
        if out.returncode != 0:
            raise OSError(text[-1] if text else f"exit code {out.returncode}")
        print("llama-server works: " + next((l for l in text if "version" in l.lower()), text[-1] if text else "ok"))
    except (OSError, subprocess.TimeoutExpired) as e:
        hint = ("\nOn Windows this usually means the Microsoft Visual C++ runtime is missing: install "
                "https://aka.ms/vs/17/release/vc_redist.x64.exe and run the setup again."
                if platform.system() == "Windows" else "")
        raise SystemExit(f"llama-server is there but does not start ({e}).{hint}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="auto", choices=["auto", "cpu"])
    a = ap.parse_args()
    a.cpu = a.mode == "cpu"
    tag, assets = release_assets()
    print(f"llama.cpp release {tag}")
    DEST.mkdir(parents=True, exist_ok=True)
    system = platform.system()
    if system == "Windows":
        cpu_build = pick(assets, ["bin-win-cpu", "x64"]) or pick(assets, ["bin-win", "x64"],
                                                                 avoid=["cuda", "vulkan", "sycl", "hip", "arm", "opencl"])
        if not a.cpu and has_nvidia():
            main_a = pick(assets, ["bin-win-cuda-12", "x64"], avoid=["cudart"]) or pick(assets, ["bin-win-cuda", "x64"], avoid=["cudart"])
            rt = (pick(assets, ["cudart", "win", main_a["name"].split("cuda-")[1].split("-")[0]]) if main_a else None) \
                or pick(assets, ["cudart", "win", "cuda-12"]) or pick(assets, ["cudart", "win"])
            try:
                fetch(main_a)
                fetch(rt)
            except RuntimeError as e:
                print(f"The CUDA build could not be installed ({e}); installing the CPU build so C2 works.\n"
                      "The GPU engine steps C4 to C6 stay unavailable until the CUDA build is installed.")
                fetch(cpu_build)
        else:
            fetch(cpu_build)
    elif system == "Linux":
        if has_nvidia() and not a.cpu:
            print("Prebuilt Linux CUDA binaries are not published, so the CPU build is installed now.\n"
                  "For the GPU steps C4 to C6, build llama.cpp with CUDA:\n"
                  "  git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp\n"
                  "  cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && make -C build -j\n"
                  "then set [llamacpp] bin_dir = \"<path>/llama.cpp/build/bin\" in config/perfscope.toml")
        fetch(pick(assets, ["bin-ubuntu-x64"], avoid=["vulkan"]))
    elif system == "Darwin":  # CPU only (Metal is not part of the ladder)
        arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
        fetch(pick(assets, [f"bin-macos-{arch}"]))
    else:
        sys.exit(f"{system} is not supported; install llama.cpp by hand and set [llamacpp] bin_dir")
    if system != "Windows":
        for f in DEST.iterdir():
            if f.name.startswith("llama-"):
                f.chmod(0o755)
    verify()
    print(f"installed into {DEST}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"{e}\n{MANUAL}")
