"""gen_chunks.py - build a chunked XENO container (XN2G-like) for the kernel demo.

Each chunk is compressed independently with the real XENO CLI, so the kernel can
decode chunks on demand (lazy) instead of all of them (eager).

Layout (little endian):
  'XNCH' | u32 n | u32 chunk_size | n*(u32 clen, u32 olen) | blobs...
Also writes big.src (the original) so the kernel can verify each chunk.
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
XENO = os.path.join(HERE, "..", "..", "bin", "xeno.exe")
N = 64
CS = 16384

words = ("the quick brown fox jumps over the lazy dog. "
         "XENO compresses with tANS and BWT. ").encode()
src = bytearray()
i = 0
while len(src) < N * CS:
    src += words[i % len(words):] + str(i).encode() + b" "
    i += 1
src = bytes(src[: N * CS])
open(os.path.join(HERE, "big.src"), "wb").write(src)

tmp_in = os.path.join(HERE, "_c.bin")
tmp_out = os.path.join(HERE, "_c.xn27")
blobs = []
for k in range(N):
    chunk = src[k * CS:(k + 1) * CS]
    open(tmp_in, "wb").write(chunk)
    r = subprocess.run([XENO, "c", tmp_in, tmp_out], capture_output=True)
    if r.returncode != 0:
        sys.exit("xeno failed: " + r.stderr.decode(errors="replace"))
    blobs.append(open(tmp_out, "rb").read())
os.remove(tmp_in)
os.remove(tmp_out)

hdr = b"XNCH" + struct.pack("<II", N, CS)
table = b"".join(struct.pack("<II", len(b), CS) for b in blobs)
open(os.path.join(HERE, "big.xnch"), "wb").write(hdr + table + b"".join(blobs))
print(f"N={N} chunk={CS} src={len(src)} container={len(hdr)+len(table)+sum(len(b) for b in blobs)}")
