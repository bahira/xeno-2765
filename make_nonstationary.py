"""Build a genuinely non-stationary BF16 stream: exponent planes from very
different tensors of Qwen2.5-0.5B-Instruct, one per quarter, so the Fractal-L1
bench sees four disjoint regimes instead of one stationary plane."""
import glob
import os

import numpy as np
from safetensors.torch import load_file
import torch

HUB = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct")
ST = glob.glob(os.path.join(HUB, "snapshots", "*", "*.safetensors"))[0]

# very different statistics on purpose: embedding, early MLP, mid attention, late attention
WANT = ["model.embed_tokens.weight", "model.layers.0.mlp.down_proj.weight",
        "model.layers.12.self_attn.q_proj.weight", "model.layers.23.self_attn.o_proj.weight"]

sd = load_file(ST)
avail = set(sd.keys())
names = [w for w in WANT if w in avail]
if len(names) < 4:   # fallback: just take four distinct tensors
    names = sorted(avail)[:4]
arrs = [sd[k].reshape(-1).view(torch.uint16).numpy() for k in names]
print("tensors:", names)

n = min(a.size for a in arrs)
out = np.concatenate([a[:n] for a in arrs])
out.tofile("gemv-work/nonstationary.bin")
print(f"wrote gemv-work/nonstationary.bin: {out.size} uint16 ({out.size * 2 / 1e6:.1f} MB), 4 regimes of {n} each")
