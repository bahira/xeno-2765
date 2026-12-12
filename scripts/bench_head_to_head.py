"""Head-to-head: XENO vs zstd / lzma / zlib on the same real BF16 weights.

One command, same payload for every compressor (the BF16 bytes of every
floating tensor in the model), so the ratios are directly comparable:

    python scripts/bench_head_to_head.py --model Qwen/Qwen2.5-0.5B-Instruct --local-only

XENO is lossless on the BF16 payload (``memcmp == 0``); zstd/lzma/zlib are
generic byte compressors that do not know about BF16 structure.

Not included: GGUF/Q4, AWQ/GPTQ, EXL3. They are *lossy quantizers*, they need
their own toolchains, and the honest comparison against them is accuracy vs
size, not bytes vs bytes. Adding one row here would be a category error.
"""
import argparse
import glob
import json
import lzma
import os
import sys
import time
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bindings", "python"))

if os.name == "nt":
    for d in (r"C:\ProgramData\mingw64\mingw64\bin",):
        if os.path.isdir(d):
            os.add_dll_directory(d)


def find_safetensors(model, local_only):
    if local_only:
        hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        key = "models--" + model.replace("/", "--")
        files = glob.glob(os.path.join(hub, key, "snapshots", "*", "*.safetensors"))
        if not files:
            raise SystemExit(f"no safetensors for {model} in the local cache")
        return sorted(files)
    from huggingface_hub import snapshot_download
    return sorted(glob.glob(os.path.join(snapshot_download(model), "*.safetensors")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--zstd-level", type=int, default=19)
    ap.add_argument("--limit-tensors", type=int, default=0,
                    help="0 = all; >0 keeps only the first N tensors (quick run)")
    cfg = ap.parse_args()

    import torch
    import zstandard
    from safetensors.torch import load_file
    import xenocodec

    files = find_safetensors(cfg.model, cfg.local_only)
    tensors = []
    for f in files:
        for name, t in load_file(f).items():
            if t.dtype == torch.bfloat16:
                tensors.append((name, t.contiguous().view(-1)))
    if cfg.limit_tensors:
        tensors = tensors[:cfg.limit_tensors]

    zstd = zstandard.ZstdCompressor(level=cfg.zstd_level)
    raw = 0
    totals = {"xeno": 0, "zstd": 0, "lzma": 0, "zlib": 0}
    times = {k: 0.0 for k in totals}

    for i, (name, t) in enumerate(tensors):
        data = t.view(torch.uint16).numpy().tobytes()
        raw += len(data)
        t0 = time.perf_counter()
        totals["xeno"] += len(xenocodec.pack_bf16_storage(t))
        times["xeno"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        totals["zstd"] += len(zstd.compress(data))
        times["zstd"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        totals["lzma"] += len(lzma.compress(data, preset=9))
        times["lzma"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        totals["zlib"] += len(zlib.compress(data, 9))
        times["zlib"] += time.perf_counter() - t0
        if i % 10 == 0:
            print(f"  {i + 1}/{len(tensors)} {name}", flush=True)

    print(f"\nmodel : {cfg.model} | {len(tensors)} bf16 tensors | raw {raw/1e6:.1f} MB")
    print(f"{'method':8s} {'bytes':>12s} {'ratio':>7s} {'encode':>10s}")
    for k in ("xeno", "zstd", "lzma", "zlib"):
        print(f"{k:8s} {totals[k]:12d} {100*totals[k]/raw:6.2f}% {times[k]:9.1f}s")
    print(json.dumps({"model": cfg.model, "raw": raw, "totals": totals, "seconds": times}))


if __name__ == "__main__":
    main()
