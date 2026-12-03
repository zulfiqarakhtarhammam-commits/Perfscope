"""Make a Hugging Face model folder from a GGUF file (only needed when huggingface.co is not reachable).

The weights are dequantised to FP32, so the PyTorch engine gets a model with exactly the same
architecture and size as the original. Speed results are valid; quality results then reflect
the precision of the GGUF that was converted.

    python scripts/gguf_to_hf.py models/Qwen3-0.6B-Q4_K_M.gguf models/hf/Qwen3-0.6B
"""
import sys
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer


def main(gguf: str, out: str):
    g = Path(gguf).resolve()
    tok = AutoTokenizer.from_pretrained(str(g.parent), gguf_file=g.name)
    loaded = AutoModelForCausalLM.from_pretrained(str(g.parent), gguf_file=g.name, dtype="float32")
    cfg = loaded.config
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config  # the weights are already dequantised to FP32
    model = AutoModelForCausalLM.from_config(cfg, dtype="float32")
    missing, unexpected = model.load_state_dict(loaded.state_dict(), strict=False)
    missing = [k for k in missing if "lm_head" not in k]  # tied to the embedding table
    if missing or unexpected:
        raise RuntimeError(f"weights did not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.tie_weights()
    Path(out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
