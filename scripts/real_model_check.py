"""Pack a real Hugging Face causal LM with ``XenoInfLinear`` and measure it.

Reports the packed weight bytes, the logit delta on one forward pass (weights are
bit-exact; the delta is bf16 accumulation order), and warm prefill / decode times
for the dense and packed variants. CPU by default: it is the only device where
the whole model runs here.

Run: python scripts/real_model_check.py --model Qwen/Qwen2.5-0.5B-Instruct
     python scripts/real_model_check.py --model orderondemand/Bitnet-Llama-105M --local-only

Needs ``transformers`` (and the model in the HF cache with ``--local-only``).
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

if os.name == "nt":
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

import torch  # noqa: E402

from xeno_py.xeno_py.xeno_inf import replace_linear_with_xeno  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--min-features", type=int, default=64)
    ap.add_argument("--skip", default="lm_head")
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--local-only", action="store_true")
    cfg = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    kw = dict(local_files_only=cfg.local_only)
    tok = AutoTokenizer.from_pretrained(cfg.model, **kw)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16, **kw).eval()
    ids = tok("The capital of France is", return_tensors="pt").input_ids

    def time_prefill(reps=3):
        model(ids)  # warm
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            model(ids)
            best = min(best, time.perf_counter() - t0)
        return best

    def time_decode(n):
        past = model(ids).past_key_values
        t = ids[:, -1:]
        past = model(t, past_key_values=past).past_key_values
        t0 = time.perf_counter()
        for _ in range(n):
            past = model(t, past_key_values=past).past_key_values
        return (time.perf_counter() - t0) / n

    ref = model(ids).logits
    pre_dense, dec_dense = time_prefill(), time_decode(cfg.decode_steps)

    n, raw, packed = replace_linear_with_xeno(
        model, min_features=cfg.min_features, skip=(cfg.skip,))
    got = model(ids).logits
    pre_xeno, dec_xeno = time_prefill(), time_decode(cfg.decode_steps)

    print(f"model      : {cfg.model} | {n} linears replaced")
    print(f"weights    : {raw/1e6:.1f} -> {packed/1e6:.1f} MB "
          f"({100*packed/raw:.1f} %, {100*(1-packed/raw):.1f} % saved)")
    print(f"logits     : max|dy| {(ref-got).abs().max().item():.3e} "
          f"(scale {ref.abs().max().item():.1f}) | argmax equal "
          f"{(ref.argmax(-1) == got.argmax(-1)).all().item()}")
    print(f"prefill    : dense {pre_dense*1e3:7.1f} ms | xeno {pre_xeno*1e3:7.1f} ms | {pre_dense/pre_xeno:5.2f}x")
    print(f"decode/tok : dense {dec_dense*1e3:7.1f} ms | xeno {dec_xeno*1e3:7.1f} ms | {dec_dense/dec_xeno:5.2f}x")


if __name__ == "__main__":
    main()
