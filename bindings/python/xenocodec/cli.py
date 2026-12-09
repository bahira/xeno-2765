#!/usr/bin/env python3
"""Official xenocodec v3 CLI: xeno pack / verify / info / bench on PyTorch tensors."""
import argparse
import ctypes
import struct
import time
import zlib
from pathlib import Path

import torch

from .torch_v3 import detect_isa, load_xeno_v3_lib

XENO_HEADER_FMT = "<4sIQQQII24x"
XENO_HEADER_SIZE = struct.calcsize(XENO_HEADER_FMT)
assert XENO_HEADER_SIZE == 64


def _load_tensor_bf16(path: Path) -> torch.Tensor:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, torch.Tensor):
        raise ValueError(f"Expected a single torch.Tensor in {path}, got {type(obj).__name__}")
    return obj.to(torch.bfloat16).contiguous()


def cmd_pack(inp: Path, out: Path) -> None:
    lib = load_xeno_v3_lib()
    t = _load_tensor_bf16(inp)
    rows = t.shape[0] if t.ndim >= 2 else 1
    cols = t.numel() // rows
    w2d = t.view(rows, cols)
    max_row = (cols // 256) * 513 + (cols % 256) * 2 + 32
    dst = torch.empty(rows * max_row, dtype=torch.uint8)
    off = torch.empty(rows + 1, dtype=torch.int64)
    szs = torch.empty(rows, dtype=torch.int64)

    t0 = time.perf_counter()
    cb = int(lib.xeno_v3_pack_bf16(w2d.data_ptr(), rows, cols, dst.data_ptr(), off.data_ptr(), szs.data_ptr()))
    dt = time.perf_counter() - t0

    payload = ctypes.string_at(dst.data_ptr(), cb)
    off_bytes = ctypes.string_at(off.data_ptr(), (rows + 1) * 8)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr = struct.pack(XENO_HEADER_FMT, b"XENO", 3, rows, cols, cb, crc, 0)
    with open(out, "wb") as f:
        f.write(hdr)
        f.write(off_bytes)
        f.write(payload)
    raw_b = rows * cols * 2
    print(
        f"[xeno pack] {inp.name} ({raw_b / 1048576:.2f} MiB) -> {out.name} "
        f"({cb / 1048576:.2f} MiB, {100.0 * cb / raw_b:.2f}%) in {dt * 1e3:.2f} ms | CRC32={crc:#010x}"
    )


def cmd_verify(xeno_file: Path, ref_pt: Path) -> None:
    lib = load_xeno_v3_lib()
    blob = xeno_file.read_bytes()
    magic, ver, rows, cols, cb, crc_stored, _ = struct.unpack(XENO_HEADER_FMT, blob[:XENO_HEADER_SIZE])
    if magic != b"XENO" or ver != 3:
        raise ValueError(f"Invalid .xeno header: magic={magic!r}, version={ver}")
    off_end = XENO_HEADER_SIZE + (rows + 1) * 8
    off = torch.frombuffer(bytearray(blob[XENO_HEADER_SIZE:off_end]), dtype=torch.int64)
    payload_bytes = blob[off_end : off_end + cb]
    if (zlib.crc32(payload_bytes) & 0xFFFFFFFF) != crc_stored:
        raise ValueError("CRC32 mismatch!")
    payload = torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8)
    dec = torch.empty((rows, cols), dtype=torch.bfloat16)
    lib.xeno_v3_unpack_bf16(payload.data_ptr(), off.data_ptr(), rows, cols, dec.data_ptr())
    ref = _load_tensor_bf16(ref_pt).view(rows, cols)
    ok = bool(torch.equal(ref.view(torch.int16), dec.view(torch.int16)))
    print(f"[xeno verify] {xeno_file.name} | CRC32=PASS | memcmp==0: {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


def cmd_info(xeno_file: Path) -> None:
    blob = xeno_file.read_bytes()
    magic, ver, rows, cols, cb, crc_stored, _ = struct.unpack(XENO_HEADER_FMT, blob[:XENO_HEADER_SIZE])
    if magic != b"XENO":
        raise ValueError(f"Not a .xeno container: magic={magic!r}")
    off_end = XENO_HEADER_SIZE + (rows + 1) * 8
    payload_bytes = blob[off_end : off_end + cb]
    crc_ok = (zlib.crc32(payload_bytes) & 0xFFFFFFFF) == crc_stored
    raw_b = rows * cols * 2
    print(
        f"[xeno info] {xeno_file.name} | v{ver} | shape=({rows}, {cols}) | "
        f"raw={raw_b / 1048576:.2f} MiB | payload={cb / 1048576:.2f} MiB ({100.0 * cb / raw_b:.2f}%) | "
        f"CRC32={crc_stored:#010x} ({'OK' if crc_ok else 'CORRUPT'}) | ISA={detect_isa()}"
    )
    if not crc_ok:
        raise SystemExit(1)


def main() -> None:
    p = argparse.ArgumentParser(prog="xeno", description="XENO-BF16 v3 bit-exact container CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_pk = sub.add_parser("pack", help="Compress a PyTorch tensor (.pt) into a .xeno v3 container")
    p_pk.add_argument("inp", type=Path)
    p_pk.add_argument("out", type=Path)
    p_vf = sub.add_parser("verify", help="Verify CRC32 and bit-exact memcmp==0 against reference .pt")
    p_vf.add_argument("xeno_file", type=Path)
    p_vf.add_argument("ref_pt", type=Path)
    p_in = sub.add_parser("info", help="Inspect header metadata and CRC32 of a .xeno v3 container")
    p_in.add_argument("xeno_file", type=Path)
    args = p.parse_args()
    if args.cmd == "pack":
        cmd_pack(args.inp, args.out)
    elif args.cmd == "verify":
        cmd_verify(args.xeno_file, args.ref_pt)
    elif args.cmd == "info":
        cmd_info(args.xeno_file)


if __name__ == "__main__":
    main()
