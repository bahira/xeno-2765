"""Interleaved A/B: native BF16 vs XENO-unpacked weights, paired in time.

The weights are identical after a bit-exact unpack, so the honest metric is the
per-pair ratio B/A: it should be 1.0 within noise. Any systematic gap would mean
the unpack changed something it should not have.
"""
import statistics
import time

import torch
import xeno_py.xeno_py as xp
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why lossless compression helps deploy large language models."
N, PAIRS = 32, 6

tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MID, torch_dtype=torch.bfloat16, local_files_only=True).eval()
ids = tok(PROMPT, return_tensors="pt").input_ids

sd = model.state_dict()
new_sd = {}
for k, v in sd.items():
    if v.dtype == torch.bfloat16:
        w = v.contiguous().view(torch.uint16).flatten().numpy()
        p, o = xp.compress_bf16(w)
        new_sd[k] = torch.from_numpy(xp.decompress_bf16(p, o, w.size).copy()).view(
            torch.bfloat16).reshape(v.shape)
    else:
        new_sd[k] = v
assert all(torch.equal(new_sd[k], sd[k]) for k in sd)


def run():
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model.generate(ids, max_new_tokens=N, do_sample=False)
        return time.perf_counter() - t0, out.shape[1] - ids.shape[1]


run()  # warmup
ratios, a_t, b_t = [], [], []
for i in range(PAIRS):
    order = ["A", "B"] if i % 2 == 0 else ["B", "A"]
    for which in order:
        model.load_state_dict(sd if which == "A" else new_sd)
        s, made = run()
        (a_t if which == "A" else b_t).append(s / made)

pairs = [b / a for a, b in zip(a_t, b_t)]
print(f"native  tok/s: {1 / statistics.mean(a_t):.2f}")
print(f"unpacked tok/s: {1 / statistics.mean(b_t):.2f}")
print(f"per-pair ratio B/A: median {statistics.median(pairs):.3f}  "
      f"min {min(pairs):.3f}  max {max(pairs):.3f}  (1.000 = no change)")
