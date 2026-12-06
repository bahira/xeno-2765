"""Compress REAL Qwen2.5-0.5B-Instruct BF16 weights with xeno vs zstd vs deflate.

Reads the BF16 tensors from the local safetensors, writes their raw uint16le
bytes, then compares:
  xeno   : bin/xeno.exe p  (BF16 router v7/v7e/raw, the real codec)
  zstd   : python-zstandard level 19
  deflate: zlib level 9
ZipNN is not installed on this machine, so it is not measured here.

usage: python codec_real.py
"""
import glob
import os
import struct
import subprocess
import tempfile
import zlib
import zstandard as zstd
import torch
from safetensors import safe_open

XENO = r"C:\Users\Yuri\Documents\XENO-2765\bin\xeno.exe"
snap = glob.glob(os.path.join(os.environ["USERPROFILE"], ".cache", "huggingface",
                             "hub", "models--Qwen--Qwen2.5-0.5B-Instruct",
                             "snapshots", "*", "model.safetensors"))[0]

bufs, names = [], []
with safe_open(snap, framework="pt") as f:
    for name in f.keys():
        t = f.get_tensor(name)
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
            bufs.append(raw)
            names.append((name, len(raw)))

raw = b"".join(bufs)
tmp = tempfile.mkdtemp()
src = os.path.join(tmp, "weights.u16le")
with open(src, "wb") as fh:
    fh.write(raw)
packed = os.path.join(tmp, "weights.xn27")
subprocess.run([XENO, "p", src, packed], check=True, capture_output=True)

xeno = os.path.getsize(packed)
zs = len(zstd.ZstdCompressor(level=19).compress(raw))
df = len(zlib.compress(raw, 9))
print(f"BF16 tensors: {len(bufs)} | raw {len(raw)} B")
print(f"  xeno    {xeno:10d} B  ({100*xeno/len(raw):5.2f}%)")
print(f"  zstd-19 {zs:10d} B  ({100*zs/len(raw):5.2f}%)")
print(f"  deflate {df:10d} B  ({100*df/len(raw):5.2f}%)")
print(f"  xeno vs zstd: {zs/xeno:.3f}x  | xeno vs deflate: {df/xeno:.3f}x")
print("  (ZipNN not installed here: not measured)")
