"""PyTorch + Hugging Face Transformers engine (C0, C1, C3).

Eager mode on purpose: this is the 'plain' way most people run a model, so it shows the
Python and kernel launch overhead that the optimised engine removes."""
from __future__ import annotations

import ctypes
import gc
import sys
import time

from ..configs import RunConfig
from .base import Backend, BatchResult, RequestResult, TokenCallback


def release_memory() -> None:
    """Give freed memory back to the operating system. On Linux, glibc keeps large freed blocks
    (several GB after the INT8 conversion), which can push the next model out of RAM; Windows
    returns large blocks by itself."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def torch_int8_available() -> bool:
    try:
        import torch
        return hasattr(torch, "ao") and hasattr(torch.ao.quantization, "quantize_dynamic")
    except Exception:
        return False


class TorchBackend(Backend):
    def __init__(self, cfg: RunConfig, model_path: str):
        super().__init__(cfg)
        self.model_path = model_path
        self.model = None
        self.tok = None
        self._weight_bytes = 0
        self._params = 0

    # ------------------------------------------------------------------
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(self.cfg.threads)
        if self.cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this PyTorch install")
        dtype = torch.float16 if self.cfg.precision == "fp16" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dtype)
        model.eval()
        params = {id(p): p for p in model.parameters()}.values()
        self._params = sum(p.numel() for p in params)
        if self.cfg.precision == "int8":
            lin = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
            # tied embedding/lm_head: the lm_head Linear is quantised, the embedding table stays FP32
            self._weight_bytes = lin * 1 + (self._params - lin) * 4
            # per-channel weight scales; activations are still quantised per tensor at run time
            qc = torch.ao.quantization.per_channel_dynamic_qconfig
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear: qc}, dtype=torch.qint8)
        else:
            self._weight_bytes = sum(p.numel() * p.element_size() for p in params)
        if self.cfg.device == "cuda":
            model = model.to("cuda")
        gc_cfg = model.generation_config
        for k in ("temperature", "top_p", "top_k", "min_p"):
            if hasattr(gc_cfg, k):
                setattr(gc_cfg, k, None)
        gc_cfg.do_sample = False
        c = model.config
        n_kv = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        kv_dtype_bytes = 2 if self.cfg.device == "cuda" else 4
        self._kv_bytes_per_token = 2 * c.num_hidden_layers * n_kv * head_dim * kv_dtype_bytes
        self.model = model
        self.loaded = True

    def close(self) -> None:
        import torch
        self.model = None
        self.tok = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        release_memory()
        self.loaded = False

    def weight_bytes(self) -> int:
        return self._weight_bytes

    def param_count(self) -> int:
        return self._params

    # ------------------------------------------------------------------
    def generate(self, prompts, new_tokens, on_token: TokenCallback | None = None, ignore_eos=True) -> BatchResult:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        torch.set_num_threads(self.cfg.threads)
        tok = self.tok
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        eos_ids = set()
        for e in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            if isinstance(e, int) and e >= 0:
                eos_ids.add(e)
        L = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), L), pad, dtype=torch.long)
        mask = torch.zeros((len(prompts), L), dtype=torch.long)
        for i, p in enumerate(prompts):  # left padding (prompts normally have equal length)
            ids[i, L - len(p):] = torch.tensor(p)
            mask[i, L - len(p):] = 1
        dev = self.cfg.device
        ids, mask = ids.to(dev), mask.to(dev)
        sync = dev == "cuda"
        n = len(prompts)
        reqs: list[RequestResult] = []
        gen_ids: list[list[int]] = [[] for _ in range(n)]
        done = [False] * n
        texts = [""] * n

        class Timer(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                if sync:
                    torch.cuda.synchronize()
                t = time.perf_counter()
                last = input_ids[:, -1].tolist()
                for i in range(n):
                    if done[i]:
                        continue
                    reqs[i].token_times.append(t)
                    gen_ids[i].append(last[i])
                    if not ignore_eos and last[i] in eos_ids:
                        done[i] = True
                    if on_token is not None:  # only request 0 is decoded live; the others just count
                        piece = ""
                        if i == 0:
                            new = tok.decode(gen_ids[i], skip_special_tokens=True)
                            piece, texts[i] = new[len(texts[i]):], new
                        on_token(i, piece)
                return torch.zeros((input_ids.shape[0],), dtype=torch.bool, device=input_ids.device)

        if sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        reqs.extend(RequestResult(i, len(prompts[i]), t0) for i in range(n))
        kwargs = dict(input_ids=ids, attention_mask=mask, max_new_tokens=new_tokens, do_sample=False,
                      pad_token_id=pad, stopping_criteria=StoppingCriteriaList([Timer()]))
        if ignore_eos:
            kwargs["min_new_tokens"] = new_tokens
        with torch.inference_mode():
            self.model.generate(**kwargs)
        t1 = time.perf_counter()
        for i, r in enumerate(reqs):
            r.text = tok.decode(gen_ids[i], skip_special_tokens=True)
        return BatchResult(reqs, t0, t1)
