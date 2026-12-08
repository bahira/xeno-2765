"""Fresh same-bytes codec race on real Qwen BF16 weights: XENO vs zstd-19 vs zlib-9 vs lzma-6/-9.

Reports ratio AND MB/s so the x-speedup is against the codec that reaches the
best ratio, not against a strawman.
"""
import lzma
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import zstandard
from safetensors import safe_open
import xeno_py.xeno_py as xp

f = next(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/model.safetensors"))
with safe_open(str(f), "pt") as sf:
    w = sf.get_tensor("model.embed_tokens.weight").contiguous().view(torch.uint16).flatten().numpy()
w = w[: 16 * 1024 * 1024]  # 16M weights = 32 MiB: enough for stable ratios, lzma-9 stays tractable
raw = w.tobytes()
n = len(raw)
zc19 = zstandard.ZstdCompressor(level=19)

def race(name, comp, decomp):
    t0 = time.perf_counter(); c = comp(); tc = time.perf_counter() - t0
    t0 = time.perf_counter(); d = decomp(c); td = time.perf_counter() - t0
    assert d == raw, name
    print(f"{name:<10} {100*len(c)/n:6.2f}%  enc {n/1e6/tc:8.1f} MB/s  dec {n/1e6/td:8.1f} MB/s")

race("xeno", lambda: b"".join(xp.compress_bf16(w)[0:1]), lambda c: None) if False else None

t0 = time.perf_counter(); p, o = xp.compress_bf16(w); tc = time.perf_counter() - t0
t0 = time.perf_counter(); back = xp.decompress_bf16(p, o, w.size); td = time.perf_counter() - t0
assert np.array_equal(back, w)
print(f"{'xeno':<10} {100*(len(p)+len(o))/n:6.2f}%  enc {n/1e6/tc:8.1f} MB/s  dec {n/1e6/td:8.1f} MB/s")
race("zstd-19", lambda: zc19.compress(raw), zstandard.ZstdDecompressor().decompress)
race("zlib-9", lambda: zlib.compress(raw, 9), zlib.decompress)
race("lzma-6", lambda: lzma.compress(raw, preset=6), lzma.decompress)
race("lzma-9", lambda: lzma.compress(raw, preset=9), lzma.decompress)
