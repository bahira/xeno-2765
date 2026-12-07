"""Real KV-cache compression: XENO on real Qwen2.5-0.5B attention keys.

kv_layer{L}.npz holds k as float32 (2048 tokens x 2 KV heads x 64 dim = 128
elements per token per layer). We round to BF16 (what XENO codes), compress with
both codecs, check the roundtrip is bit-exact, and extrapolate to the full
24-layer K+V cache (12 KB/token in fp16, the paper's E3 baseline).
"""
import time

import numpy as np

import xeno_py.xeno_py as xp


def to_bf16(a):
    b = np.ascontiguousarray(a).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)  # round-to-nearest-even


def bench(name, w, comp, decomp):
    t0 = time.perf_counter(); p, o = comp(w); tc = time.perf_counter() - t0
    t0 = time.perf_counter(); back = decomp(p, o, w.size); td = time.perf_counter() - t0
    ok = bool(np.array_equal(back, w))
    n, c = w.nbytes, len(p) + len(o)
    print(f"  {name:<5} {c / n * 100:6.2f}%  enc {n / 1e6 / tc:7.1f} MB/s  dec {n / 1e6 / td:7.1f} MB/s  bit-exact={ok}")
    return c / n


print("real KV keys, 2048 tokens x 2 heads x 64 dim per layer, BF16")
ratios = {"v7": [], "xnt": []}
for L in (0, 12, 23):
    w = to_bf16(np.load(f"kv_layer{L}.npz")["k"]).ravel()
    print(f"layer {L} ({w.size} weights, {w.nbytes / 1e3:.0f} kB):")
    ratios["v7"].append(bench("v7", w, xp.compress_bf16_v7, xp.decompress_bf16_v7))
    ratios["xnt"].append(bench("xnt", w, xp.compress_bf16, xp.decompress_bf16))

for name, rs in ratios.items():
    m = float(np.mean(rs))
    k_tok = 24 * 128 * 2 * m / 1024          # 24 layers, 128 K elems/token/layer, 2 B each
    print(f"\n{name}: mean ratio {m * 100:.2f}%  -> 24 layers: K = {k_tok:.2f} KB/token, K+V = {2 * k_tok:.2f} KB/token")
print("fp16 baseline: K = 6.00 KB/token, K+V = 12.00 KB/token")
print("paper E3 (XENO): 8.09 KB/token")
print("note: the npz only stores k (no v); K+V is extrapolated as 2x K.")
