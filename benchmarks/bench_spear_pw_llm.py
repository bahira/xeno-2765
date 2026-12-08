"""Downstream LLM evaluation of fused AVX2 SPEAR activations in Qwen2.5-0.5B-Instruct.

Compares PyTorch exact F.silu against three fused C/AVX2 kernels loaded from
benchmarks/xeno_spear_act.dll (no intermediate Python tensor ops):
  - silu_fast : superspear 2-param .fast slot (1.016356*relu(x) - 0.15849)
  - silu_pw8  : branchless 9-knot hat basis on [-4, 4] + linear tail (step 1.0)
  - silu_pw16 : branchless 17-knot hat basis on [-4, 4] + linear tail (step 0.5)

Measures bare-op ns/element, model prefill speedup, 24-token greedy generation
speedup, top-1 token agreement, and max relative logit error against fp32 F.silu.

Usage: python benchmarks/bench_spear_pw_llm.py
"""
import ctypes
import os
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = (
    "Explain in two sentences why lossless compression helps deploy large language models. "
    "Then describe, in a short paragraph, how a block codec splits a 16-bit float into an "
    "exponent code and a sign-mantissa plane, why the exponent plane carries most of the "
    "redundancy, and how a table-driven asymmetric numeral system turns symbol frequencies "
    "into bits without arithmetic coding. Finish with one sentence on the difference between "
    "a lossless codec and 8-bit weight quantization, mentioning bandwidth, memory footprint, "
    "and numerical error."
)

DLL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xeno_spear_act.dll")
lib = ctypes.CDLL(DLL_PATH)
for fname in ("spear_silu_fast", "spear_silu_pw8", "spear_silu_pw16"):
    fn = getattr(lib, fname)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    fn.restype = None


def wrap_avx2(cfn):
    def _fn(x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        y = torch.empty_like(xc)
        cfn(xc.data_ptr(), y.data_ptr(), xc.numel())
        return y
    return _fn


def act_ns(fn, n=1 << 21, reps=7):
    x = torch.randn(n) * 1.5
    fn(x)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e9 / n


SILU_EXACT = F.silu
VARIANTS = [
    ("silu_fast_avx2", wrap_avx2(lib.spear_silu_fast)),
    ("silu_pw8_avx2", wrap_avx2(lib.spear_silu_pw8)),
    ("silu_pw16_avx2", wrap_avx2(lib.spear_silu_pw16)),
]

print(f"bare-op exact F.silu: {act_ns(SILU_EXACT):.2f} ns/el", flush=True)
for name, fn in VARIANTS:
    print(f"bare-op {name:<15s}: {act_ns(fn):.2f} ns/el", flush=True)

tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
ids = tok(PROMPT, return_tensors="pt").input_ids
model = AutoModelForCausalLM.from_pretrained(
    MID, torch_dtype=torch.float32, local_files_only=True
).eval()


def measure(reps=1, n_gen=12):
    pfs, gs = [], []
    with torch.no_grad():
        model(ids)
        for _ in range(reps):
            t0 = time.perf_counter()
            model(ids)
            pfs.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            model.generate(ids, max_new_tokens=n_gen, do_sample=False)
            gs.append(n_gen / (time.perf_counter() - t0))
    return statistics.median(pfs), statistics.median(gs)


with torch.no_grad():
    logits_f = model(ids).logits
pf0, ts0 = measure()
print(f"\nbaseline exact F.silu: prefill {pf0:.3f}s | gen {ts0:.2f} tok/s", flush=True)

for name, fn in VARIANTS:
    F.silu = fn
    with torch.no_grad():
        logits_q = model(ids).logits
    pf1, ts1 = measure()
    F.silu = SILU_EXACT
    d = logits_q - logits_f
    top1 = (logits_q.argmax(-1) == logits_f.argmax(-1)).float().mean().item()
    rel = d.abs().max().item() / logits_f.abs().max().item()
    print(
        f"{name:<15s}: prefill {pf0 / pf1:5.2f}x  gen {ts1 / ts0:5.2f}x | "
        f"top-1 {top1:.3f}  max rel logit err {rel:.3e}",
        flush=True,
    )
