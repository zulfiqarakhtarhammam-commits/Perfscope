"""Download the model for both engines.

PyTorch engine: the original Hugging Face weights (BF16 safetensors).
llama.cpp engine: GGUF files in F16, Q8_0 and Q4_K_M, named as in config/perfscope.toml.

    python scripts/get_models.py                 # Qwen3-0.6B (default in the config)
    python scripts/get_models.py Qwen/Qwen3-1.7B
If a precision is not published, it is made from the best available GGUF with llama-quantize."""
from __future__ import annotations

import argparse
import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perfscope.settings import load  # noqa: E402

try:  # use the Windows / macOS certificate store, like the browser does
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

GGUF_REPOS = ["unsloth/{name}-GGUF", "Qwen/{name}-GGUF", "ggml-org/{name}-GGUF", "bartowski/Qwen_{name}-GGUF"]
WANT = {"f16": ["*-F16.gguf", "*-f16.gguf", "*-BF16.gguf", "*-bf16.gguf"], "q8_0": ["*Q8_0.gguf"],
        "q4_k_m": ["*Q4_K_M.gguf", "*q4_k_m.gguf"]}


def main():
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
    s = load()
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None, help="Hugging Face id, default: [model] hf_path in the config")
    ap.add_argument("--skip-hf", action="store_true", help="only download the GGUF files")
    a = ap.parse_args()
    hf_id = a.model or s.raw["model"]["hf_path"]
    name = hf_id.split("/")[-1]
    if not a.skip_hf:
        print(f"PyTorch weights: {hf_id}")
        snapshot_download(hf_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    gdir = s.gguf("f16").parent
    gdir.mkdir(parents=True, exist_ok=True)
    got: dict[str, Path] = {}
    for repo_t in GGUF_REPOS:
        repo = repo_t.format(name=name)
        try:
            files = list_repo_files(repo)
        except Exception:
            continue
        for prec, pats in WANT.items():
            if prec in got:
                continue
            for pat in pats:
                hit = [f for f in files if fnmatch.fnmatch(f, pat) and "/" not in f]
                if hit:
                    print(f"GGUF {prec}: {repo}/{hit[0]}")
                    got[prec] = Path(hf_hub_download(repo, hit[0]))
                    break
        if len(got) == 3:
            break
    if not got:
        sys.exit("no GGUF repository found; convert with llama.cpp's convert_hf_to_gguf.py instead (see README)")
    quant = s.llama_tool("llama-quantize")
    for prec in ("f16", "q8_0", "q4_k_m"):
        dst = s.gguf(prec)
        if prec in got:
            src = got[prec]
            if prec == "f16" and "bf16" in src.name.lower():  # convert BF16 to F16 so CPU and GPU both run it
                if quant is None:
                    sys.exit("need llama-quantize to turn the BF16 file into F16 (run scripts/get_llamacpp.py first)")
                subprocess.run([str(quant), str(src), str(dst), "F16"], check=True)
            else:
                shutil.copyfile(src, dst)
        else:
            src = got.get("f16") or got.get("q8_0") or got.get("q4_k_m")
            if quant is None:
                sys.exit(f"{prec} is not published and llama-quantize was not found")
            print(f"making {dst.name} from {src.name} (requantised)")
            subprocess.run([str(quant), "--allow-requantize", str(src), str(dst), prec.upper()], check=True)
        print(f"  -> {dst}")
    (gdir / ".perfscope_models_ok").write_text(hf_id + "\n")  # lets install.py skip this step next time
    print("done")


if __name__ == "__main__":
    main()
