"""Inference bench: Qwen2.5-0.5B-Instruct native BF16 vs XENO-packed weights.

Measures, in one process so the comparison is fair under load:
  - native generation speed (tokens/s)
  - XENO pack time and compressed size (all tensors)
  - XENO unpack time, bit-exact check
  - generation speed after unpacking (same weights, so the honest question
    is whether XENO costs anything at inference time)
"""
import time

import numpy as np
import torch
import xeno_py.xeno_py as xp
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why lossless compression helps deploy large language models."

tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MID, torch_dtype=torch.bfloat16, local_files_only=True).eval()
ids = tok(PROMPT, return_tensors="pt").input_ids


def gen(n=32, reps=2):
    best = 1e9
    with torch.no_grad():
        model.generate(ids, max_new_tokens=8, do_sample=False)  # warmup
        for _ in range(reps):
            t0 = time.perf_counter()
            out = model.generate(ids, max_new_tokens=n, do_sample=False)
            best = min(best, time.perf_counter() - t0)
    made = out.shape[1] - ids.shape[1]
    return made / best, best


t_base, s_base = gen()
print(f"native BF16      : {t_base:6.2f} tok/s  ({s_base:.1f}s)", flush=True)

sd = model.state_dict()
raw = sum(v.numel() * v.element_size() for v in sd.values() if torch.is_tensor(v))

t0 = time.perf_counter()
packed = {}
for k, v in sd.items():
    if v.dtype == torch.bfloat16:
        w = v.contiguous().view(torch.uint16).flatten().numpy()
        p, o = xp.compress_bf16(w)
        packed[k] = (p, o, w.size)
    else:
        packed[k] = None
t_pack = time.perf_counter() - t0
comp = sum(len(p) + len(o) for p, o, _ in packed.values() if p is not None)
print(f"xeno pack        : {t_pack:6.1f}s  {raw / 1e6:.0f} MB -> {comp / 1e6:.0f} MB "
      f"({100 * comp / raw:.2f}%)", flush=True)

t0 = time.perf_counter()
new_sd, bad = {}, 0
for k, ent in packed.items():
    if ent is None:
        new_sd[k] = sd[k]
        continue
    p, o, n = ent
    t = torch.from_numpy(xp.decompress_bf16(p, o, n).copy()).view(torch.bfloat16).reshape(sd[k].shape)
    bad += not torch.equal(t, sd[k])
    new_sd[k] = t
t_unpack = time.perf_counter() - t0
print(f"xeno unpack      : {t_unpack:6.1f}s  {bad} mismatches", flush=True)

model.load_state_dict(new_sd)
t_after, s_after = gen()
print(f"after XENO unpack: {t_after:6.2f} tok/s  ({s_after:.1f}s)", flush=True)
print(f"delta            : {100 * (t_after - t_base) / t_base:+.1f}% "
      f"(zero-cost is the expected result: same BF16 weights)", flush=True)
print(f"one-time cost    : pack {t_pack:.0f}s + unpack {t_unpack:.0f}s", flush=True)
