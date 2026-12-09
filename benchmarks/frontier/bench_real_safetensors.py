#!/usr/bin/env python3
"""Benchmark XENO-BF16 v4 (Mode 0x06 + AVX2) on a real HuggingFace .safetensors model.

Zero external dependencies beyond Python stdlib + libxeno_spear_v3.so:
parses the safetensors JSON header directly, packs/unpacks every BF16 tensor
via ctypes, verifies byte-exact reconstruction (memcmp == 0), and reports
per-family compression ratios and AVX2 decode throughput (GB/s).
"""

import argparse
import ctypes
import json
import mmap
import os
import struct
import time
from collections import defaultdict
from pathlib import Path


def load_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.xeno_v3_pack_bf16.argtypes = [vp, sz, sz, vp, vp, vp]
    lib.xeno_v3_pack_bf16.restype = sz
    lib.xeno_v3_unpack_bf16.argtypes = [vp, vp, sz, sz, vp]
    lib.xeno_v3_unpack_bf16.restype = None
    lib.xeno_detect_isa.argtypes = []
    lib.xeno_detect_isa.restype = ctypes.c_int
    lib.xeno_isa_name.argtypes = [ctypes.c_int]
    lib.xeno_isa_name.restype = ctypes.c_char_p
    return lib


def classify_tensor(name: str) -> str:
    if "embed_tokens" in name or "lm_head" in name:
        return "embed_tokens"
    for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        if k in name:
            return k
    if "norm" in name:
        return "layernorm"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description="Real safetensors BF16 benchmark for XENO-BF16 v4")
    ap.add_argument("safetensors", type=Path, help="Path to model.safetensors")
    ap.add_argument(
        "--lib",
        type=Path,
        default=Path("/tmp/build-xeno-v07/lib/libxeno_spear_v3.so"),
        help="Path to libxeno_spear_v3.so",
    )
    ap.add_argument("--dec-iters", type=int, default=5, help="Decode timing iterations per tensor")
    ap.add_argument(
        "--flat256",
        action="store_true",
        help="Reshape tensors to 256-element blocks (storage/transfer layout without row-tail overhead)",
    )
    args = ap.parse_args()

    lib = load_lib(args.lib)
    isa = lib.xeno_isa_name(lib.xeno_detect_isa()).decode("utf-8")

    with open(args.safetensors, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

        entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
        entries.sort(key=lambda kv: kv[1]["data_offsets"][0])

        total_raw = 0
        total_cmp = 0
        total_bf16_tensors = 0
        total_exact_ok = 0
        total_dec_sec = 0.0
        total_dec_bytes = 0

        fam_stats = defaultdict(lambda: {"count": 0, "raw": 0, "cmp": 0, "dec_s": 0.0, "dec_b": 0})

        # Reusable scratch buffers grown on demand
        max_raw_seen = 0
        src_buf = None
        dec_buf = None
        cmp_buf = None
        off_buf = None
        sz_buf = None

        for name, meta in entries:
            if meta["dtype"] != "BF16":
                continue
            start, end = meta["data_offsets"]
            nbytes = end - start
            shape = meta["shape"]
            if nbytes == 0:
                continue

            nel = nbytes // 2
            if args.flat256 and nel >= 256 and (nel % 256 == 0):
                rows, cols = nel // 256, 256
            elif len(shape) == 2:
                rows, cols = shape[0], shape[1]
            elif len(shape) == 1:
                rows, cols = 1, shape[0]
            else:
                rows = shape[0]
                cols = nel // rows

            max_row_bytes = (cols // 256) * 513 + (cols % 256) * 2 + 64
            need_cmp = rows * max_row_bytes

            if nbytes > max_raw_seen:
                max_raw_seen = nbytes
                src_buf = (ctypes.c_ubyte * max_raw_seen)()
                dec_buf = (ctypes.c_ubyte * max_raw_seen)()
            if cmp_buf is None or len(cmp_buf) < need_cmp:
                cmp_buf = (ctypes.c_ubyte * need_cmp)()
            if off_buf is None or len(off_buf) < rows + 1:
                off_buf = (ctypes.c_size_t * (rows + 1))()
                sz_buf = (ctypes.c_size_t * rows)()

            raw_slice = mm[data_base + start : data_base + end]
            ctypes.memmove(src_buf, raw_slice, nbytes)

            cmp_bytes = int(
                lib.xeno_v3_pack_bf16(
                    ctypes.addressof(src_buf),
                    rows,
                    cols,
                    ctypes.addressof(cmp_buf),
                    ctypes.addressof(off_buf),
                    ctypes.addressof(sz_buf),
                )
            )

            # Warmup + exactness check
            lib.xeno_v3_unpack_bf16(
                ctypes.addressof(cmp_buf),
                ctypes.addressof(off_buf),
                rows,
                cols,
                ctypes.addressof(dec_buf),
            )
            exact = ctypes.string_at(dec_buf, nbytes) == raw_slice

            # Timed AVX2 decode (for tensors >= 128 KiB to avoid call-overhead noise)
            dec_s = 0.0
            dec_b = 0
            if nbytes >= 131072 and args.dec_iters > 0:
                t0 = time.perf_counter()
                for _ in range(args.dec_iters):
                    lib.xeno_v3_unpack_bf16(
                        ctypes.addressof(cmp_buf),
                        ctypes.addressof(off_buf),
                        rows,
                        cols,
                        ctypes.addressof(dec_buf),
                    )
                dec_s = (time.perf_counter() - t0) / args.dec_iters
                dec_b = nbytes
                total_dec_sec += dec_s
                total_dec_bytes += dec_b

            total_bf16_tensors += 1
            total_exact_ok += int(exact)
            total_raw += nbytes
            total_cmp += cmp_bytes

            fam = classify_tensor(name)
            fs = fam_stats[fam]
            fs["count"] += 1
            fs["raw"] += nbytes
            fs["cmp"] += cmp_bytes
            fs["dec_s"] += dec_s
            fs["dec_b"] += dec_b

        mm.close()

    print(f"=== XENO-BF16 v4 (Mode 0x06 + AVX2) REAL MODEL BENCHMARK ===")
    print(f"Model file     : {args.safetensors.name} | ISA: {isa} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'default')}")
    print(f"BF16 tensors   : {total_bf16_tensors} ({total_raw / (1024**2):.2f} MiB raw, {total_raw // 2:,} params)")
    print(f"Compressed     : {total_cmp / (1024**2):.2f} MiB ({100.0 * total_cmp / total_raw:.2f}% | saved {(total_raw - total_cmp) / (1024**2):.2f} MiB)")
    print(f"Bit-exact audit: {total_exact_ok}/{total_bf16_tensors} PASS (memcmp == 0 on ALL tensors: {total_exact_ok == total_bf16_tensors})")
    if total_dec_sec > 0:
        print(f"Aggregate dec  : {(total_dec_bytes / 1e9) / total_dec_sec:.2f} GB/s ({total_dec_sec * 1e3:.2f} ms for {total_dec_bytes / (1024**2):.1f} MiB)")
    print()
    print(f"  {'Layer Family':<16} | {'Count':>5} | {'Raw MiB':>8} | {'XENO MiB':>8} | {'Ratio':>7} | {'AVX2 Dec':>10}")
    print(f"  {'-'*16}-+-{'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*10}")
    for fam in sorted(fam_stats.keys(), key=lambda k: -fam_stats[k]["raw"]):
        fs = fam_stats[fam]
        gbps = f"{(fs['dec_b'] / 1e9) / fs['dec_s']:.2f} GB/s" if fs["dec_s"] > 0 else "   (small)"
        print(
            f"  {fam:<16} | {fs['count']:>5} | {fs['raw']/(1024**2):>8.2f} | "
            f"{fs['cmp']/(1024**2):>8.2f} | {100.0*fs['cmp']/fs['raw']:>6.2f}% | {gbps:>10}"
        )


if __name__ == "__main__":
    main()
