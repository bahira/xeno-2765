"""Does a Hadamard / decorrelating pre-transform help the lossless BF16 codec?

Inspired by EXL3 (mul1 codebook + WHT-128 Hadamard) from catonooka/nefon.
EXL3 is lossy; this bench asks what survives in a *lossless* pipeline:
  - float WHT-128 (upper bound only: bf16 rounding is lossy, errors measured)
  - reversible transforms on the 16-bit pattern (exact bijections, roundtrip
    verified bit-for-bit before any size is trusted):
      * monotone map (float flip) alone
      * monotone map + 1-level delta
      * monotone map + 3-level Haar lifting
and finally a per-tensor allocator over {plain, best reversible variant}.

usage: python benchmarks/bench_wht_codec.py
"""
import glob
import os
import subprocess
import tempfile
import time

import numpy as np
import torch
from safetensors import safe_open

XENO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "xeno.exe")
snap = glob.glob(os.path.join(os.environ["USERPROFILE"], ".cache", "huggingface", "hub",
                             "models--Qwen--Qwen2.5-0.5B-Instruct",
                             "snapshots", "*", "model.safetensors"))[0]

picks = [
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.12.mlp.down_proj.weight",
    "model.layers.12.mlp.gate_proj.weight",
    "model.layers.12.mlp.up_proj.weight",
]

tmp = tempfile.mkdtemp()


def codec_size(buf):
    src = os.path.join(tmp, "t.u16le")
    out = os.path.join(tmp, "t.xn27")
    with open(src, "wb") as fh:
        fh.write(buf)
    t0 = time.time()
    subprocess.run([XENO, "p", src, out], check=True, capture_output=True)
    dt = time.time() - t0
    return os.path.getsize(out), dt


# ---------- float WHT-128 (lossy upper bound) ----------
def fwht128(a):
    a = a.astype(np.float32).copy()
    n = a.shape[-1]
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            x = a[..., i:i + h].copy()
            y = a[..., i + h:i + 2 * h].copy()
            a[..., i:i + h] = x + y
            a[..., i + h:i + 2 * h] = x - y
        h *= 2
    return a / np.sqrt(n)


# ---------- exact transforms on the 16-bit pattern ----------
def monotone(u):
    """Order-preserving float flip (uint16 -> monotone uint16)."""
    u = u.astype(np.uint32)
    return np.where(u & 0x8000, ~u & 0xFFFF, u | 0x8000).astype(np.uint16)


def monotone_inv(m):
    m = m.astype(np.uint32)
    return np.where(m & 0x8000, m ^ 0x8000, ~m & 0xFFFF).astype(np.uint16)


def delta_fwd(x):
    d = np.empty_like(x)
    d[..., 0] = x[..., 0]
    d[..., 1:] = (x[..., 1:].astype(np.int32) - x[..., :-1].astype(np.int32)) & 0xFFFF
    return d


def delta_inv(d):
    x = np.cumsum(d.astype(np.uint32), axis=-1, dtype=np.uint32).astype(np.uint16)
    return x


def haar_fwd(x, levels):
    x = x.copy()
    n = x.shape[-1]
    for _ in range(levels):
        half = x[..., :n // 2]
        rest = x[..., n // 2:n]
        d = (rest.astype(np.int32) - half.astype(np.int32)) & 0xFFFF
        x = np.concatenate([half, d.astype(np.uint16), x[..., n:]], axis=-1)
        n //= 2
    return x


def haar_inv(x, levels):
    x = x.copy()
    n0 = x.shape[-1]
    for lv in range(levels - 1, -1, -1):
        block = n0 >> lv
        h = block // 2
        s = x[..., :h]
        d = x[..., h:block]
        rec = (s.astype(np.int32) + d.astype(np.int32)) & 0xFFFF
        x = np.concatenate([s, rec.astype(np.uint16), x[..., 2 * h:]], axis=-1)
    return x


HEADER = f"{'tensor':42s} {'KiB':>8s} {'plain':>7s} {'WHT128*':>8s} {'mono':>7s} {'mono+d':>7s} {'mono+h3':>8s} {'alloc':>7s}"
print(HEADER)
rows = []
with safe_open(snap, framework="pt") as f:
    for name in picks:
        if name not in f.keys():
            continue
        t = f.get_tensor(name)
        if t.dtype != torch.bfloat16:
            continue
        u = t.view(torch.uint16).numpy()
        raw = u.tobytes()

        # float WHT upper bound (bf16 rounding after the rotation = lossy)
        vals = t.float().numpy().reshape(-1, 128)
        rot = fwht128(vals)
        rot_bf16 = torch.from_numpy(rot.astype(np.float32)).to(torch.bfloat16)
        rot_raw = rot_bf16.view(torch.uint16).numpy().tobytes()
        max_err = float(np.abs(rot_bf16.float().numpy() - rot).max())
        mean_err = float(np.abs(rot_bf16.float().numpy() - rot).mean())

        # exact variants
        m = monotone(u.reshape(-1, 128)).reshape(u.shape)
        v_mono = m.tobytes()
        d = delta_fwd(m)
        v_delta = d.tobytes()
        h3 = haar_fwd(m, 3)
        v_h3 = h3.tobytes()

        # roundtrip verification (bit-exact) before trusting sizes
        assert np.array_equal(haar_inv(h3, 3), m)
        assert np.array_equal(delta_inv(d), m)
        assert np.array_equal(monotone_inv(m), u)

        s_plain, _ = codec_size(raw)
        s_wht, _ = codec_size(rot_raw)
        s_mono, _ = codec_size(v_mono)
        s_delta, _ = codec_size(v_delta)
        s_h3, _ = codec_size(v_h3)
        rev = [s_plain - s_mono, s_plain - s_delta, s_plain - s_h3]
        s_alloc = s_plain - max(0, max(rev))

        n = len(raw)
        print(f"{name:42s} {n//1024:8d} {100*s_plain/n:6.2f}% {100*s_wht/n:7.2f}% "
              f"{100*s_mono/n:6.2f}% {100*s_delta/n:6.2f}% {100*s_h3/n:7.2f}% {100*s_alloc/n:6.2f}%")
        rows.append((name, n, s_plain, s_wht, s_mono, s_delta, s_h3, s_alloc, max_err, mean_err))

print("\nWHT128* = lossy upper bound (bf16 rounding after rotation, NOT admissible for lossless .xnt)")
tot = np.array([r[1:8] for r in rows], dtype=np.float64).sum(axis=0)
print(f"{'TOTAL':42s} {int(tot[0])//1024:8d} {100*tot[1]/tot[0]:6.2f}% {100*tot[2]/tot[0]:7.2f}% "
      f"{100*tot[3]/tot[0]:6.2f}% {100*tot[4]/tot[0]:6.2f}% {100*tot[5]/tot[0]:7.2f}% {100*tot[6]/tot[0]:6.2f}%")
print("\nWHT rounding error (bf16):")
for r in rows:
    print(f"  {r[0]:42s} max {r[8]:.3e}  mean {r[9]:.3e}")

# ---------- allocator check on the real .xnt pack ----------
import glob
import struct
import json

xnts = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "qwen4-work", "*.xnt")))
if xnts:
    path = xnts[0]
    with open(path, "rb") as fh:
        assert fh.read(4) == b"XNT1"
        n = struct.unpack("<I", fh.read(4))[0]
        h = json.loads(fh.read(n))
    es = h["entries"]
    raw = sum(e["raw_len"] for e in es)
    stored = sum(e["stored_len"] for e in es)
    elems = raw // 2
    print(f"\n.xnt allocator check on {os.path.basename(path)} ({len(es)} tensors)")
    print(f"  raw {raw/2**20:.1f} MiB -> stored {stored/2**20:.1f} MiB = {100*stored/raw:.2f}% ({8*stored/elems:.2f} bpw)")
    over = [e for e in es if e["stored_len"] > e["raw_len"]]
    print(f"  tensors stored larger than raw: {len(over)} (allocator gain {sum(e['stored_len']-e['raw_len'] for e in over)/2**20:.3f} MiB)")
    raw_mode = [e for e in es if e["method"] != "bf16"]
    print(f"  raw-fallback tensors: {len(raw_mode)} / {len(es)} = {100*sum(e['raw_len'] for e in raw_mode)/raw:.2f}% of raw bytes")
    ratios = sorted(100 * e["stored_len"] / e["raw_len"] for e in es)
    print(f"  per-tensor ratio: min {ratios[0]:.2f}%  median {ratios[len(ratios)//2]:.2f}%  max {ratios[-1]:.2f}%")
    # a per-tensor allocator only pays if a tensor has a choice; with one lossless
    # mode + raw fallback the optimum is already taken (greedy == optimal).

