"""Prepare a real BF16 weight slice + its v7 payload for the compressed-domain GEMV bench."""
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
import xeno_py.xeno_py as xp

WORK = Path(r"C:\Users\Yuri\Documents\XENO-2765\gemv-work")
WORK.mkdir(exist_ok=True)
COLS = 512
NBLK = 4096                      # 4096 * 16384 = 67M weights = 128 MiB BF16
f = next(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/model.safetensors"))

with safe_open(str(f), "pt") as sf:
    t = sf.get_tensor("model.embed_tokens.weight").contiguous()
w = t.view(torch.uint16).flatten().numpy()[: NBLK * 16384].copy()

(WORK / "raw.bin").write_bytes(w.tobytes())
payload, off = xp.compress_bf16_v7(w)
(WORK / "payload.bin").write_bytes(payload.tobytes())
(WORK / "offs.bin").write_bytes(off)
print(f"cols={COLS} blocks={NBLK} weights={w.size} raw={w.nbytes/1e6:.1f}MB "
      f"v7={len(payload)/1e6:.1f}MB ({100*len(payload)/w.nbytes:.2f}%)")
