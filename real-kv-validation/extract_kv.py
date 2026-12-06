"""Extract real post-RoPE Q/K from Qwen2.5-0.5B on a long local prompt.

No network: the model is read from the local HuggingFace cache.
We patch torch.nn.functional.scaled_dot_product_attention and record the
(q, k) tensors it receives for one chosen layer, so the vectors are exactly
what the model's attention uses (RoPE applied, GQA repeated).

usage: python extract_kv.py [layer] [seq_len]
writes: kv_layer<L>.npz  (q: [S, Hq, 64] float32, k: [S, Hkv, 64] float32)
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SEQ = int(sys.argv[2]) if len(sys.argv) > 2 else 2048

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()

# long prompt: local markdown docs, then truncate to SEQ tokens
import glob
chunks = []
for pat in [r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\*.md",
            r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\code\*.md",
            r"C:\Users\Yuri\Documents\XENO-2765\shor-cpu\*.md"]:
    for f in sorted(glob.glob(pat)):
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            chunks.append(fh.read())
text = "\n\n".join(chunks)
ids = tok(text, return_tensors="pt", truncation=True, max_length=SEQ)["input_ids"]
S = ids.shape[1]

captured = {}
orig = F.scaled_dot_product_attention
calls = {"n": 0}

def patched(query, key, value, *a, **kw):
    # one call per layer, in layer order; query/key are [B, H, S, D]
    if calls["n"] == LAYER:
        captured["q"] = query.detach().to(torch.float32).cpu()
        captured["k"] = key.detach().to(torch.float32).cpu()
    calls["n"] += 1
    return orig(query, key, value, *a, **kw)

F.scaled_dot_product_attention = patched
with torch.no_grad():
    model(ids)
F.scaled_dot_product_attention = orig

q = captured["q"][0].permute(1, 0, 2).numpy()  # [S, Hq, 64]
k = captured["k"][0].permute(1, 0, 2).numpy()  # [S, Hkv, 64]
out = f"kv_layer{LAYER}.npz"
np.savez(out, q=q, k=k, ids=ids.numpy())
print(f"saved {out}: S={S} Hq={q.shape[1]} Hkv={k.shape[1]} D={q.shape[2]}")
