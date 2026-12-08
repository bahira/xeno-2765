"""Extract int8 KV planes from the real Qwen KV tensors for the block-context
bench (issue #27).

Quantizes k (per token-head, symmetric int8) from kv_layer{0,12,23}.npz and
writes one raw int8 plane per layer, plus the flat entropy, so the C bench can
code them with real contexts.

Usage: python real-kv-validation/extract_k_i8.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "k_i8_planes")
os.makedirs(OUT, exist_ok=True)

for layer in (0, 12, 23):
    z = np.load(os.path.join(HERE, f"kv_layer{layer}.npz"))
    k = z["k"].astype(np.float32)            # (T, heads, 64)
    scale = np.abs(k).max(axis=-1, keepdims=True) / 127.0
    q = np.clip(np.round(k / np.maximum(scale, 1e-12)), -127, 127).astype(np.int8)
    path = os.path.join(OUT, f"k_i8_layer{layer}.bin")
    q.tofile(path)
    print(f"layer {layer:2d}: k {k.shape} -> {q.size} bytes int8  {path}")
