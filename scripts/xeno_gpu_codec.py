"""GPU-ready XENO v7 BF16 codec in torch: compress / decompress whole blocks with
tensor ops, so the SAME code runs on CUDA or CPU.

Format (core/xeno_cross.h, XENO_V7_BLK = 16384 elements per block):
    header: lut16[16] | u32 n_exc | u32 exc_off | u32 total_bytes
    then  : nibbles (8192 B, exponent code per element, 15 = exception)
            sm plane (16384 B: sign bit 7 | mantissa bits 0..6)
            exceptions (3 B each: u16 idx | u8 exp_val)

Everything is per-element except the exception list, so it vectorises: one tensor
row per block, no sequential bitstream. Verified against the C codec in both
directions (torch decodes C output; C decodes torch output).

Run: python scripts/xeno_gpu_codec.py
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

BLK = 16384          # XENO_V7_BLK
HDR = 28             # sizeof(XenoV7Hdr): 16 + 4 + 4 + 4
NIB = BLK // 2       # 8192
SM = BLK             # 16384


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _lut_from_sample(w, dev):
    """The 15 most frequent exponents (same tie-break as the C encoder)."""
    samp = w[: min(w.numel(), 262144)].to(dev)
    cnt = torch.bincount((samp >> 7) & 0xFF, minlength=256)
    return torch.argsort(cnt, descending=True, stable=True)[:15]


def compress(w, dev=None):
    """w: int32 [N] (N a multiple of BLK) -> (payload uint8, offsets int64)."""
    dev = dev or w.device
    w = w.to(dev)
    nblk = w.numel() // BLK
    wb = w.view(nblk, BLK)
    lut = _lut_from_sample(w, dev)
    table = torch.full((256,), 15, dtype=torch.int32, device=dev)
    table[lut] = torch.arange(15, dtype=torch.int32, device=dev)

    exp = (wb >> 7) & 0xFF
    code = table[exp]
    sm = (((wb >> 8) & 0x80) | (wb & 0x7F)).to(torch.uint8)
    # AVX2 packing: byte j of a 16-byte group = code[i+j] | code[i+16+j] << 4
    cg = code.view(nblk, BLK // 32, 2, 16)
    nib = (cg[:, :, 0, :] | (cg[:, :, 1, :] << 4)).reshape(nblk, NIB).to(torch.uint8)

    mask = code == 15
    blk_id, pos = mask.nonzero(as_tuple=True)       # sorted by block, then position
    n_exc = mask.sum(1)
    exc = torch.stack([(pos & 0xFF).to(torch.uint8), (pos >> 8).to(torch.uint8),
                       exp[blk_id, pos].to(torch.uint8)], dim=1)

    exc_off = HDR + NIB + SM
    offs = torch.zeros(nblk, dtype=torch.int64, device=dev)
    offs[1:] = torch.cumsum(HDR + NIB + SM + 3 * n_exc, 0)[:-1]
    total = int(offs[-1] + HDR + NIB + SM + 3 * n_exc[-1]) if nblk else 0
    payload = torch.zeros(max(total, 1), dtype=torch.uint8, device=dev)
    lut16 = torch.zeros(16, dtype=torch.uint8, device=dev)
    lut16[:15] = lut.to(torch.uint8)
    payload[offs[:, None] + torch.arange(16, device=dev)] = lut16
    hdr = torch.stack([n_exc, torch.full_like(n_exc, exc_off),
                       exc_off + 3 * n_exc], 1).to(torch.int32)
    payload[offs[:, None] + 16 + torch.arange(12, device=dev)] = hdr.view(torch.uint8).reshape(nblk, 12)
    payload[offs[:, None] + HDR + torch.arange(NIB, device=dev)] = nib
    payload[offs[:, None] + HDR + NIB + torch.arange(SM, device=dev)] = sm
    if exc.numel():
        k = torch.arange(exc.shape[0], device=dev) - torch.repeat_interleave(
            torch.cumsum(n_exc, 0) - n_exc, n_exc)
        base = offs[blk_id] + exc_off + 3 * k
        payload[base[:, None] + torch.arange(3, device=dev)] = exc
    return payload[:total], offs


def decompress(payload, offs, n, dev=None):
    """payload/offs from compress() -> int32 [n] bf16 words (bit-exact)."""
    dev = dev or payload.device
    payload = payload.to(dev)
    offs = offs.to(dev)
    nblk = offs.numel()
    hdr = payload[offs[:, None] + torch.arange(HDR, device=dev)].view(torch.int32)
    lut16 = payload[offs[:, None] + torch.arange(16, device=dev)].to(torch.int64)
    n_exc = hdr[:, 4]
    exc_off = hdr[:, 5]

    nib_flat = payload[offs[:, None] + HDR + torch.arange(NIB, device=dev)].view(nblk, NIB)
    sm_flat = payload[offs[:, None] + HDR + NIB + torch.arange(SM, device=dev)].view(nblk, SM)
    lo, hi = nib_flat & 0xF, nib_flat >> 4
    # AVX2 packing: group p, byte j -> element 32p+j (low nibble), 32p+16+j (high)
    cg = torch.empty((nblk, BLK // 32, 2, 16), dtype=torch.int64, device=dev)
    cg[:, :, 0, :] = lo.view(nblk, BLK // 32, 16)
    cg[:, :, 1, :] = hi.view(nblk, BLK // 32, 16)
    code = cg.reshape(nblk, BLK)

    lut = lut16[:, :15]
    exp = lut[torch.arange(nblk, device=dev)[:, None], code.clamp(max=14)]
    sm = sm_flat.to(torch.int32)
    w = (((sm & 0x80) << 8) | (exp.to(torch.int32) << 7) | (sm & 0x7F))

    tot = int(n_exc.sum())
    if tot:
        blk_id = torch.repeat_interleave(torch.arange(nblk, device=dev), n_exc.to(torch.int64))
        k = torch.arange(tot, device=dev) - torch.repeat_interleave(
            torch.cumsum(n_exc.to(torch.int64), 0) - n_exc, n_exc.to(torch.int64))
        base = offs[blk_id] + exc_off[blk_id].to(torch.int64) + 3 * k
        e = payload[base[:, None] + torch.arange(3, device=dev)].reshape(tot, 3).to(torch.int64)
        idx = e[:, 0] | (e[:, 1] << 8)
        ev = e[:, 2]
        s = sm_flat[blk_id, idx].to(torch.int32)
        w[blk_id, idx] = ((s & 0x80) << 8) | (ev.to(torch.int32) << 7) | (s & 0x7F)
    return w.reshape(-1)[:n]


def main():
    dev = device()
    torch.manual_seed(0)
    N = 65536
    print(f"device: {dev}")
    w = torch.randint(0, 65535, (N,), dtype=torch.int32)

    # ---- reference: the C codec, plain v7 path (same block format) ----
    wp = w.numpy().astype(np.uint16)
    p, o = xp.compress_bf16_v7(wp)
    ref = torch.from_numpy(xp.decompress_bf16_v7(p, o, N).astype(np.int32))

    # ---- torch codec ----
    t0 = time.perf_counter()
    payload, offs = compress(w)
    t_c = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = decompress(payload, offs, N)
    t_d = time.perf_counter() - t0
    payload_c, offs_c = payload.cpu(), offs.cpu()
    ok = torch.equal(out.cpu(), ref) and torch.equal(out.cpu(), w)
    print(f"torch decode == C decode : {torch.equal(out.cpu(), ref)}")
    print(f"torch roundtrip exact    : {torch.equal(out.cpu(), w)}")
    print(f"sizes: torch {payload.numel()} B | C v7 {len(p)} B")

    # ---- C decodes what torch encoded ----
    back = torch.from_numpy(xp.decompress_bf16_v7(np.frombuffer(payload_c.numpy().tobytes(), dtype=np.uint8),
                                                 offs_c.numpy().astype(np.uint64).tobytes(),
                                                 N).astype(np.int32))
    print(f"C decodes torch payload  : {torch.equal(back, w)}")
    ok = ok and torch.equal(back, w)

    # ---- the _best container is the same block behind an 8-byte mode prefix ----
    blocks = [payload_c[int(offs_c[b]):int(offs_c[b + 1]) if b + 1 < offs_c.numel() else payload_c.numel()]
              for b in range(offs_c.numel())]
    pre = torch.cat([torch.cat([torch.zeros(8, dtype=torch.uint8), blk]) for blk in blocks])
    po = torch.zeros_like(offs_c)
    po[1:] = torch.cumsum(torch.tensor([8 + blk.numel() for blk in blocks[:-1]]), 0)
    best = torch.from_numpy(xp.decompress_bf16(np.frombuffer(pre.numpy().tobytes(), dtype=np.uint8),
                                              po.numpy().astype(np.uint64).tobytes(),
                                              N).astype(np.int32))
    print(f"_best decodes torch v7   : {torch.equal(best, w)}")
    ok = ok and torch.equal(best, w)

    if dev.type == "cuda":
        wg = w.to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        payload_g, offs_g = compress(wg)
        torch.cuda.synchronize()
        t_cg = time.perf_counter() - t0
        t0 = time.perf_counter()
        out_g = decompress(payload_g, offs_g, N, dev=dev)
        torch.cuda.synchronize()
        t_dg = time.perf_counter() - t0
        print(f"GPU roundtrip exact      : {torch.equal(out_g.cpu(), w)}")
        ok = ok and torch.equal(out_g.cpu(), w)
        print(f"GPU times: compress {t_cg * 1e3:.2f} ms | decompress {t_dg * 1e3:.2f} ms")
    else:
        print(f"CPU times: torch compress {t_c * 1e3:.1f} ms | torch decompress {t_d * 1e3:.1f} ms")
    print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
