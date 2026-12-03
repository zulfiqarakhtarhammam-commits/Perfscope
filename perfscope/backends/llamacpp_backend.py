"""llama.cpp engine (C2, C4, C5, C6), driven through llama-server.

llama-server gives SIMD kernels and quantised weights on the CPU, fused CUDA kernels and
CUDA graphs on the GPU, and continuous batching of several requests (one slot per request)."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from ..configs import RunConfig
from .base import Backend, BatchResult, RequestResult, TokenCallback


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gguf_stats(path: Path) -> dict:
    """Parameter count, weight bytes and KV cache bytes per token, read from the GGUF header."""
    out = {"params": 0, "weight_bytes": path.stat().st_size, "kv_bytes_per_token": 0}
    try:
        from gguf import GGUFReader
        r = GGUFReader(str(path))
        out["params"] = int(sum(int(t.n_elements) for t in r.tensors))
        out["weight_bytes"] = int(sum(int(t.n_bytes) for t in r.tensors))
        arch = None
        f = r.fields.get("general.architecture")
        if f is not None:
            arch = bytes(f.parts[f.data[0]]).decode()
        def val(key):
            fld = r.fields.get(f"{arch}.{key}")
            return int(fld.parts[fld.data[0]][0]) if fld is not None else None
        layers, kvh, klen = val("block_count"), val("attention.head_count_kv"), val("attention.key_length")
        if not klen:
            emb, heads = val("embedding_length"), val("attention.head_count")
            klen = emb // heads if emb and heads else None
        if layers and kvh and klen:
            out["kv_bytes_per_token"] = 2 * layers * kvh * klen * 2  # K and V, F16 cache
    except Exception:
        pass
    return out


class LlamaServerBackend(Backend):
    def __init__(self, cfg: RunConfig, server: Path, gguf: Path, ctx_per_slot: int = 1024,
                 log_dir: Path | None = None, extra_args: list[str] | None = None):
        super().__init__(cfg)
        self.server = Path(server)
        self.gguf = Path(gguf)
        self.ctx_per_slot = ctx_per_slot
        self.log_dir = log_dir
        self.extra_args = extra_args or []
        self.proc: subprocess.Popen | None = None
        self.port = 0
        st = gguf_stats(self.gguf)
        self._params = st["params"]
        self._weight_bytes = st["weight_bytes"]
        self._kv_bytes_per_token = st["kv_bytes_per_token"]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def load(self) -> None:
        self.port = _free_port()
        n = self.cfg.batch
        cmd = [str(self.server), "-m", str(self.gguf), "--host", "127.0.0.1", "--port", str(self.port),
               "-t", str(self.cfg.threads), "-tb", str(self.cfg.threads),
               "-c", str(self.ctx_per_slot * n), "-np", str(n),
               "-ngl", "99" if self.cfg.device == "cuda" else "0"] + self.extra_args
        env = os.environ.copy()
        if self.cfg.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # a CUDA build must not borrow the GPU for CPU runs
        log = subprocess.DEVNULL
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log = open(self.log_dir / f"llama-server-{self.cfg.device}-{self.cfg.precision}-b{n}.log", "w")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags)
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}. Command: {' '.join(cmd)}")
            try:
                if requests.get(self.url + "/health", timeout=1).status_code == 200:
                    self.loaded = True
                    return
            except requests.RequestException:
                pass
            time.sleep(0.25)
        self.close()
        raise TimeoutError("llama-server did not become ready within 180 s")

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.loaded = False

    def engine_pid(self):
        return self.proc.pid if self.proc else None

    def weight_bytes(self) -> int:
        return self._weight_bytes

    def param_count(self) -> int:
        return self._params

    # ------------------------------------------------------------------
    def _one(self, i: int, prompt, new_tokens: int, ignore_eos: bool, res: RequestResult,
             on_token: TokenCallback | None, barrier: threading.Barrier, errors: list):
        body = {"prompt": prompt, "n_predict": new_tokens, "temperature": 0.0, "top_k": 1,
                "ignore_eos": ignore_eos, "cache_prompt": False, "stream": True}
        try:
            barrier.wait()
            res.t_submit = time.perf_counter()
            with requests.post(self.url + "/completion", json=body, stream=True, timeout=600) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line or not line.startswith(b"data: "):
                        continue
                    t = time.perf_counter()
                    msg = json.loads(line[6:])
                    if msg.get("stop"):
                        res.server_timings = msg.get("timings", {})  # type: ignore[attr-defined]
                        break
                    res.token_times.append(t)
                    piece = msg.get("content", "")
                    res.text += piece
                    if on_token is not None:
                        on_token(i, piece)
        except Exception as e:  # reported by generate()
            errors.append(e)

    def generate(self, prompts, new_tokens, on_token: TokenCallback | None = None, ignore_eos=True) -> BatchResult:
        if len(prompts) > self.cfg.batch:
            raise ValueError("more prompts than server slots")
        n = len(prompts)
        barrier = threading.Barrier(n + 1)
        reqs = [RequestResult(i, len(p) if isinstance(p, list) else 0, 0.0) for i, p in enumerate(prompts)]
        errors: list = []
        ths = [threading.Thread(target=self._one, args=(i, p, new_tokens, ignore_eos, reqs[i], on_token, barrier, errors),
                                daemon=True) for i, p in enumerate(prompts)]
        for th in ths:
            th.start()
        t0 = time.perf_counter()
        barrier.wait()
        for th in ths:
            th.join()
        t1 = time.perf_counter()
        if errors:
            raise RuntimeError(f"llama-server request failed: {errors[0]}")
        for r in reqs:
            if not r.prompt_tokens:
                r.prompt_tokens = getattr(r, "server_timings", {}).get("prompt_n", 0)
        return BatchResult(reqs, t0, t1)

    def tokenize(self, text: str) -> list[int]:
        r = requests.post(self.url + "/tokenize", json={"content": text, "add_special": False, "parse_special": True}, timeout=30)
        return r.json()["tokens"]
