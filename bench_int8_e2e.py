"""End-to-end A/B: Qwen2.5-0.5B-Instruct BF16 vs dynamic int8 (per-row) on CPU.

Does the ~2x int8 GEMV kernel gain survive at the model level, and at what
quality cost? Same process, same prompt, so the comparison is fair under load.
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why lossless compression helps deploy large language models."

tok = AutoTokenizer.from_pretrained(MID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32, local_files_only=True).eval()
ids = tok(PROMPT, return_tensors="pt").input_ids


def measure(m, n=32, reps=2):
    best_pf, best_gen = 1e9, 1e9
    with torch.no_grad():
        m(ids)                                             # warmup
        for _ in range(reps):
            t0 = time.perf_counter(); m(ids); best_pf = min(best_pf, time.perf_counter() - t0)
        for _ in range(reps):
            t0 = time.perf_counter()
            out = m.generate(ids, max_new_tokens=n, do_sample=False)
            best_gen = min(best_gen, time.perf_counter() - t0)
    return best_pf, n / best_gen, out


with torch.no_grad():
    logits_bf16 = model(ids).logits

pf0, ts0, out0 = measure(model)
print(f"bf16 : prefill {pf0 * 1e3:7.1f} ms   gen {ts0:6.2f} tok/s", flush=True)

q = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

with torch.no_grad():
    logits_q = q(ids).logits
pf1, ts1, out1 = measure(q)
print(f"int8 : prefill {pf1 * 1e3:7.1f} ms   gen {ts1:6.2f} tok/s", flush=True)
print(f"speed: prefill {pf0 / pf1:5.2f}x   generation {ts1 / ts0:5.2f}x", flush=True)

d = (logits_q.float() - logits_bf16.float())
rel = d.abs().max() / logits_bf16.float().abs().max()
top1 = (logits_q.argmax(-1) == logits_bf16.argmax(-1)).float().mean()
print(f"quality: max|dlogit| {d.abs().max():.3e}  rel {rel:.3e}  top-1 agree {top1:.3f}", flush=True)
print("bf16 text:", tok.decode(out0[0, ids.shape[1]:], skip_special_tokens=True)[:120], flush=True)
print("int8 text:", tok.decode(out1[0, ids.shape[1]:], skip_special_tokens=True)[:120], flush=True)
