"""Answer quality checks: perplexity on a fixed text and accuracy on a multiple choice quiz.

Both are computed the same way for every engine, so a faster configuration can be checked
for any loss in quality. Perplexity follows llama-perplexity: the text is cut into chunks of
512 tokens and only the second half of each chunk is scored (the first half is context)."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from . import prompts
from .configs import ENGINE_TORCH, RunConfig

DATA = Path(__file__).resolve().parent / "data"
LETTERS = "ABCD"


def corpus(source: str = "bundled") -> str:
    if source == "wikitext2":  # needs the 'datasets' package and access to huggingface.co
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        return "\n".join(ds["text"])
    return prompts.corpus_text()


def quiz_items(source: str = "bundled", limit: int = 200) -> list[dict]:
    if source == "arc-easy":
        from datasets import load_dataset
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        items = []
        for ex in ds:
            if ex["choices"]["label"] == list("ABCD"):
                items.append({"q": ex["question"], "choices": ex["choices"]["text"], "answer": ex["answerKey"]})
            if len(items) >= limit:
                break
        return items
    return json.loads((DATA / "quiz.json").read_text(encoding="utf-8"))[:limit]


def quiz_prompt(item: dict) -> str:
    opts = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, item["choices"]))
    return prompts.chat(f"Answer the question with the letter of the correct choice only.\n\n{item['q']}\n{opts}") + "Answer: "


# ---------------------------------------------------------------- PyTorch engine
def torch_perplexity(backend, text: str, ctx: int = 512) -> tuple[float, int]:
    import torch
    tok, model = backend.tok, backend.model
    ids = tok.encode(text, add_special_tokens=False)
    nll, n = 0.0, 0
    first = ctx // 2
    with torch.inference_mode():
        for i in range(0, len(ids) - ctx + 1, ctx):
            chunk = torch.tensor([ids[i:i + ctx]], device=backend.cfg.device)
            logits = model(chunk).logits.float()
            logp = torch.log_softmax(logits[0, first - 1:ctx - 1], dim=-1)
            tgt = chunk[0, first:ctx]
            nll -= logp.gather(1, tgt[:, None]).sum().item()
            n += ctx - first
    return math.exp(nll / n), n


def torch_quiz(backend, items: list[dict]) -> tuple[float, int]:
    import torch
    tok, model = backend.tok, backend.model
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    correct = 0
    with torch.inference_mode():
        for it in items:
            ids = torch.tensor([tok.encode(quiz_prompt(it), add_special_tokens=False)], device=backend.cfg.device)
            logits = model(ids).logits[0, -1]
            pred = LETTERS[int(torch.argmax(logits[letter_ids]))]
            correct += pred == it["answer"]
    return correct / len(items), len(items)


# ---------------------------------------------------------------- llama.cpp engine
def llama_perplexity(tool: Path, gguf: Path, cfg: RunConfig, text: str, ctx: int = 512, workdir: Path | None = None):
    workdir = workdir or Path(".")
    f = workdir / "ppl_corpus.txt"
    f.write_text(text, encoding="utf-8")
    cmd = [str(tool), "-m", str(gguf), "-f", str(f), "-c", str(ctx), "-b", str(ctx), "-t", str(cfg.threads),
           "-ngl", "99" if cfg.device == "cuda" else "0"]
    import os
    env = os.environ.copy()
    if cfg.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", out.stdout + out.stderr)
    if not m:
        raise RuntimeError("llama-perplexity failed:\n" + (out.stderr or out.stdout)[-2000:])
    n = re.search(r"(\d+) chunks", out.stdout + out.stderr)
    return float(m.group(1)), int(n.group(1)) * (ctx - ctx // 2) if n else 0


def llama_quiz(backend, items: list[dict]) -> tuple[float, int]:
    import requests
    correct = 0
    for it in items:
        body = {"prompt": quiz_prompt(it), "n_predict": 1, "temperature": 0.0, "grammar": "root ::= [ABCD]",
                "cache_prompt": False}
        r = requests.post(backend.url + "/completion", json=body, timeout=120).json()
        correct += r.get("content", "").strip()[:1] == it["answer"]
    return correct / len(items), len(items)


def evaluate(cfg: RunConfig, settings, backend=None, ppl_source="bundled", quiz_source="bundled", quiz_limit=200):
    """Return {'perplexity': (value, n_tokens), 'quiz_accuracy': (value, n_items)}."""
    from .backends import make_backend
    text = corpus(ppl_source)
    items = quiz_items(quiz_source, quiz_limit)
    res = {}
    own = backend is None
    if cfg.engine == ENGINE_TORCH:
        backend = backend or make_backend(cfg, settings)
        if not backend.loaded:
            backend.load()
        res["perplexity"] = torch_perplexity(backend, text)
        res["quiz_accuracy"] = torch_quiz(backend, items)
    else:
        res["perplexity"] = llama_perplexity(settings.llama_tool("llama-perplexity"), settings.gguf(cfg.precision),
                                             cfg, text, workdir=settings.results_dir)
        backend = backend or make_backend(cfg, settings)
        if not backend.loaded:
            backend.load()
        res["quiz_accuracy"] = llama_quiz(backend, items)
    if own:
        backend.close()
    return res
