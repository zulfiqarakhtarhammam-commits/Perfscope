"""Fixed prompt set: 50 questions about 10 passages, each prompt exactly N tokens long."""
from __future__ import annotations

import functools
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

USER = "<|im_start|>user\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # Qwen3 chat format, thinking off


def chat(text: str) -> str:
    """Wrap a user message in the Qwen chat format (works for Qwen2.5, Qwen3 and Qwen3.5)."""
    return f"{USER}{text}{ASSISTANT}"


@functools.lru_cache(maxsize=4)
def get_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def passages() -> list[dict]:
    return json.loads((DATA / "passages.json").read_text(encoding="utf-8"))


def questions() -> list[tuple[int, str]]:
    """All 50 (passage index, question) pairs in a fixed order."""
    out = []
    ps = passages()
    for qi in range(5):
        for pi, p in enumerate(ps):
            out.append((pi, p["questions"][qi]))
    return out


def corpus_text() -> str:
    return "\n\n".join(p["text"] for p in passages())


def build_prompt(tok, passage_idx: int, question: str, n_tokens: int) -> list[int]:
    """Return token ids of exactly n_tokens: instruction + passage (cut or repeated) + question."""
    ps = passages()
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    head = enc(USER + "Read the text and answer the question in two or three sentences.\n\nText: ")
    tail = enc("\n\nQuestion: " + question + ASSISTANT)
    room = n_tokens - len(head) - len(tail)
    if room < 8:
        raise ValueError(f"prompt length {n_tokens} is too short")
    body: list[int] = []
    k = 0
    while len(body) < room:  # own passage first, then the following ones if more room is needed
        body += enc(ps[(passage_idx + k) % len(ps)]["text"] + " ")
        k += 1
    ids = head + body[:room] + tail
    assert len(ids) == n_tokens
    return ids


def prompt_set(tokenizer_path: str, n_prompts: int, n_tokens: int, cache_dir: Path | None = None) -> list[list[int]]:
    cache = None
    if cache_dir is not None:
        name = Path(tokenizer_path).name.replace("/", "_")
        cache = cache_dir / f"prompts_{name}_{n_prompts}x{n_tokens}.json"
        if cache.exists():
            return json.loads(cache.read_text())
    tok = get_tokenizer(tokenizer_path)
    qs = questions()
    ids = [build_prompt(tok, pi, q, n_tokens) for pi, q in (qs[i % len(qs)] for i in range(n_prompts))]
    if cache is not None:
        cache.write_text(json.dumps(ids))
    return ids
