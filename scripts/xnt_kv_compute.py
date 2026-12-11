"""Exact KV attention computed directly over a compressed (.xnt-style) KV store.

The KV cache is kept compressed with the XENO BF16 codec (xeno_py.compress_bf16),
one 16K-element block per chunk (256 keys x 64 dims), plus small per-chunk metadata
(mean and radius). A query then:

  1. bounds every chunk from the metadata alone -- no decompression;
  2. two exact discovery rounds: decompress only the chunks whose bound can still
     reach the running max m (m only grows, so skips stay certified);
  3. decompresses ONLY the open chunks (K and V) and runs the exact attention.

Everything is lossless: the compressed store round-trips to the same bf16 tensors,
so the result is compared against dense attention on the decoded cache.

Run: python scripts/xnt_kv_compute.py
"""
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

if os.name == "nt":
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

import numpy as np
import torch

import xeno_py.xeno_py as xp

D = 64
CH = 256  # keys per chunk == xp.v7.BLK elements (256 * 64 = 16384)


def _bf16(t):
    return t.to(torch.bfloat16)


def _pack(t):
    """bf16 tensor -> (payload bytes, offsets bytes); lossless."""
    w = t.contiguous().view(torch.uint16).numpy()
    payload, offs = xp.compress_bf16(w)
    return bytes(payload), bytes(offs)


def _unpack(payload, offs, n):
    w = xp.decompress_bf16(np.frombuffer(payload, dtype=np.uint8), offs, n)
    return torch.from_numpy(w.copy()).view(torch.bfloat16).float()


class XntKV:
    """Compressed K/V store: chunk c holds K[c*CH:(c+1)*CH] and the same V rows."""

    def __init__(self, K, V):
        N = K.shape[0]
        assert N % CH == 0
        self.N, self.nc = N, N // CH
        self.Kc = [_pack(K[i * CH:(i + 1) * CH]) for i in range(self.nc)]
        self.Vc = [_pack(V[i * CH:(i + 1) * CH]) for i in range(self.nc)]
        Kf = K.float()
        self.mu = torch.stack([Kf[i * CH:(i + 1) * CH].mean(0) for i in range(self.nc)])
        self.R = torch.stack([(Kf[i * CH:(i + 1) * CH] - self.mu[i]).norm(dim=1).max()
                              for i in range(self.nc)]) * (1 + 1e-6)
        self.n_elem = CH * D
        self.raw_bytes = N * D * 2 * 2  # K + V, bf16
        self.comp_bytes = sum(len(p) + len(o) for p, o in self.Kc + self.Vc)

    def _k(self, c):
        p, o = self.Kc[c]
        return _unpack(p, o, self.n_elem).view(CH, D)

    def _v(self, c):
        p, o = self.Vc[c]
        return _unpack(p, o, self.n_elem).view(CH, D)

    def _bytes(self, decoded):
        return sum(len(self.Kc[c][0]) + len(self.Kc[c][1]) + len(self.Vc[c][0]) + len(self.Vc[c][1])
                   for c in decoded)

    def attention(self, q, beta, delta):
        """Exact pruned attention over the compressed store. Returns (out, lnZ, stats)."""
        ub = -0.5 * beta * (q - self.mu).norm(dim=1).sub(self.R).clamp_min(0) ** 2
        decoded = set()

        def score(c):
            decoded.add(c)
            return float((-0.5 * beta * ((q - self._k(c)) ** 2).sum(1)).max())

        c0 = int(ub.argmax())
        m = score(c0)
        cand = [c for c in range(self.nc) if c != c0 and float(ub[c]) >= m - delta]
        for c in cand:
            m = max(m, score(c))
        open_c = [c for c in range(self.nc) if float(ub[c]) >= m - delta]
        W = E = 0.0
        out = torch.zeros(D)
        for c in open_c:
            s = -0.5 * beta * ((q - self._k(c)) ** 2).sum(1)
            w = torch.exp(s - m)
            W += float(w.sum())
            out += (w[:, None] * self._v(c)).sum(0)
        lnZ = m + float(torch.log(torch.tensor(W)))
        stats = {"open": len(open_c), "decoded": len(decoded | set(open_c)),
                 "bytes": self._bytes(decoded | set(open_c))}
        return out / W, lnZ, stats

    def dense_attention(self, q, beta):
        """Baseline: decompress everything, then dense attention."""
        K = torch.cat([self._k(c) for c in range(self.nc)])
        V = torch.cat([self._v(c) for c in range(self.nc)])
        s = -0.5 * beta * ((q - K) ** 2).sum(1)
        w = torch.exp(s - s.max())
        return (w[:, None] * V).sum(0) / w.sum(), s.max() + torch.log(w.sum())


def bench(store, q, beta, delta, reps=3):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out, lnZ, st = store.attention(q, beta, delta)
        t.append(time.perf_counter() - t0)
    t_pr = min(t)
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ref, ref_lnZ = store.dense_attention(q, beta)
        t.append(time.perf_counter() - t0)
    t_de = min(t)
    err = float((out - ref).abs().max())
    lnZ_err = float(abs(lnZ - ref_lnZ))
    return t_pr, t_de, err, lnZ_err, st


def main():
    torch.manual_seed(0)
    N = 65536
    q = torch.randn(D)
    V = _bf16(torch.randn(N, D))

    cases = []
    Kg = _bf16(torch.randn(N, D))
    cases.append(("generic", Kg))
    Kp = _bf16(torch.randn(N, D) + 8.0)
    Kp[:512] = _bf16(q + 0.01 * torch.randn(512, D))
    cases.append(("peaked", Kp))

    for name, K in cases:
        store = XntKV(K, V)
        t_pr, t_de, err, lnZ_err, st = bench(store, q, beta=4.0, delta=28.0)
        frac = 100 * st["bytes"] / store.comp_bytes
        print(f"[{name}] compressed {store.comp_bytes / store.raw_bytes:.2%} of raw bf16 | "
              f"open {st['open']}/{store.nc} chunks, decoded {st['decoded']} "
              f"({frac:.1f}% of compressed bytes read)")
        print(f"  pruned {t_pr * 1e3:7.2f} ms | dense-decode {t_de * 1e3:7.2f} ms | "
              f"{t_de / t_pr:5.2f}x | out err {err:.2e} | lnZ err {lnZ_err:.2e}")


if __name__ == "__main__":
    main()
