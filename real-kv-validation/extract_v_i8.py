"""Extract int8 V planes from the real Qwen KV tensors for the block-context
bench (issue #27: v_i8 was not measured because kv_layer*.npz has no v).

Same harness as extract_kv.py (patch scaled_dot_product_attention, local model
cache), but captures the `value` argument and quantizes it to int8 per
token-head, symmetric. Writes one raw int8 plane per layer.

Usage: python real-kv-validation/extract_v_i8.py [seq_len]
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v_i8_planes")
os.makedirs(OUT, exist_ok=True)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYERS = (0, 12, 23)
SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 2048

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()

chunks = []
for pat in (r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\*.md",
            r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\code\*.md",
            r"C:\Users\Yuri\Documents\XENO-2765\shor-cpu\*.md"):
    for f in sorted(glob.glob(pat)):
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            chunks.append(fh.read())
if not chunks:
    chunks = ["XENO userfaultfd lazy virtual filesystem paging test " * 200]
ids = tok("\n\n".join(chunks), return_tensors="pt", truncation=True, max_length=SEQ)["input_ids"]

captured = {}
calls = {"n": 0}
orig = F.scaled_dot_product_attention


def patched(query, key, value, *a, **kw):
    # one call per layer, in layer order
    if calls["n"] in LAYERS:
        captured[calls["n"]] = value.detach().to(torch.float32).cpu()
    calls["n"] += 1
    return orig(query, key, value, *a, **kw)


F.scaled_dot_product_attention = patched
with torch.no_grad():
    model(ids)
F.scaled_dot_product_attention = orig

for layer in LAYERS:
    v = captured[layer].numpy()              # (1, Hkv, S, 64)
    v = v[0].transpose(1, 0, 2)              # (S, Hkv, 64)
    scale = np.abs(v).max(axis=-1, keepdims=True) / 127.0
    q = np.clip(np.round(v / np.maximum(scale, 1e-12)), -127, 127).astype(np.int8)
    path = os.path.join(OUT, f"v_i8_layer{layer}.bin")
    q.tofile(path)
    print(f"layer {layer:2d}: v {v.shape} -> {q.size} bytes int8  {path}")
