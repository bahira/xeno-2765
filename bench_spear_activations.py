"""Downstream cost of SPEAR fast activations in Qwen2.5-0.5B-Instruct.

Replaces F.silu (the SwiGLU activation) with the SPEAR fast slot
`1.016356*relu(x) - 0.15849` (from superspear/packages/spear-kernels) and
measures, in one process window: activation ns/element, prefill and generation
speed, top-1 agreement and max relative logit error against the fp32 baseline.

Answers the question "fast formula, not 100% accurate - is that ok?" with
numbers: the per-element gain is real, but what matters is the downstream
top-1/logit cost, measured here.

Usage: python bench_spear_activations.py
"""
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

SILU_EXACT = F.silu


def silu_fast(x):
    return 1.016356 * torch.relu(x) - 0.15848979653132886


def act_ns(fn, n=1 << 22, reps=9):
    x = torch.randn(n) * 2.0
    fn(x)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e9 / n


tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
ids = tok(PROMPT, return_tensors="pt").input_ids
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32,
                                            local_files_only=True).eval()


def measure(reps=3, n=32):
    pfs, gs = [], []
    with torch.no_grad():
        model(ids)
        for _ in range(reps):
            t0 = time.perf_counter()
            model(ids)
            pfs.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            model.generate(ids, max_new_tokens=n, do_sample=False)
            gs.append(n / (time.perf_counter() - t0))
    return statistics.median(pfs), statistics.median(gs)


print(f"activation cost: exact silu {act_ns(SILU_EXACT):.2f} ns/el | "
      f"fast silu {act_ns(silu_fast):.2f} ns/el")

with torch.no_grad():
    logits_f = model(ids).logits
pf0, ts0 = measure()

F.silu = silu_fast
with torch.no_grad():
    logits_q = model(ids).logits
pf1, ts1 = measure()
F.silu = SILU_EXACT

d = (logits_q - logits_f)
top1 = (logits_q.argmax(-1) == logits_f.argmax(-1)).float().mean().item()
print(f"fast silu: prefill {pf0 / pf1:5.2f}x  gen {ts1 / ts0:5.2f}x | top-1 {top1:.3f}  "
      f"max rel logit err {d.abs().max().item() / logits_f.abs().max().item():.3e}")
