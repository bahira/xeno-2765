"""Pack Qwen4 safetensors shards tensor by tensor with the XENO BF16 codec.

BF16 tensors go through xeno_py.compress_bf16 (lossless on the BF16 payload);
every other dtype is stored raw. Each shard becomes one .xnt container:

    b"XNT1" | u32 header_len (LE) | JSON header | concatenated blobs

The JSON header lists, per tensor: name, dtype, shape, method, n, lengths,
offset and the sha256 of the original bytes, so unpack verifies every tensor.

Usage:
  python qwen4_xnt.py pack   --shards 33
  python qwen4_xnt.py unpack --shards 33            # rebuild + verify hashes
  python qwen4_xnt.py pack   --shards 33 --publish  # pack then upload

HF_TOKEN must be set for --publish. Source repo: Qwen/Qwen4-35B-A3B (Apache-2.0).
"""
import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import xeno_py.xeno_py as xp

SRC_REPO = "Qwen/Qwen4-35B-A3B"
TOTAL_SHARDS = 33
WORK = Path(__file__).resolve().parent / "qwen4-work"
MAGIC = b"XNT1"


def shard_name(i: int) -> str:
    return f"model-{i:05d}-of-{TOTAL_SHARDS:05d}.safetensors"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pack_shard(n: int) -> Path:
    raw = WORK / shard_name(n)
    if not raw.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(SRC_REPO, raw.name, local_dir=WORK)
    out = WORK / (raw.name + ".xnt")

    entries, blobs, pos = [], [], 0
    with safe_open(str(raw), "pt") as f:
        for name in f.keys():
            t = f.get_tensor(name).contiguous()
            buf = t.view(torch.uint8).numpy().tobytes()
            e = {"name": name, "dtype": str(t.dtype).replace("torch.", ""),
                 "shape": list(t.shape), "raw_len": len(buf), "sha256": sha256(buf)}
            if t.dtype == torch.bfloat16:
                payload, off = xp.compress_bf16(t.view(torch.uint16).flatten().numpy())
                e.update(method="bf16", n=t.numel(), payload_len=len(payload), off_len=len(off))
                data = payload.tobytes() + off
            else:
                e.update(method="raw", data_len=len(buf))
                data = buf
            if len(data) >= len(buf):  # tiny tensors: padding can expand
                e.update(method="raw", data_len=len(buf))
                data = buf
            e["offset"] = pos
            e["stored_len"] = len(data)
            pos += len(data)
            entries.append(e)
            blobs.append(data)

    header = json.dumps({"shard": raw.name, "entries": entries}).encode()
    out.write_bytes(MAGIC + struct.pack("<I", len(header)) + header + b"".join(blobs))
    raw_bytes = raw.stat().st_size
    print(f"  packed {out.name}: {out.stat().st_size / 1e9:.2f} GB "
          f"({100 * out.stat().st_size / raw_bytes:.2f}%)", flush=True)
    return out


def unpack_shard(n: int) -> None:
    src = WORK / (shard_name(n) + ".xnt")
    blob = src.read_bytes()
    assert blob[:4] == MAGIC
    hlen = struct.unpack("<I", blob[4:8])[0]
    header = json.loads(blob[8:8 + hlen])
    body = blob[8 + hlen:]
    tensors, bad = {}, 0
    for e in header["entries"]:
        data = body[e["offset"]:e["offset"] + e["stored_len"]]
        if e["method"] == "bf16":
            arr = xp.decompress_bf16(np.frombuffer(data[:e["payload_len"]], dtype=np.uint8),
                                     data[e["payload_len"]:], e["n"])
            t = torch.from_numpy(arr.reshape(e["shape"]).copy()).view(torch.bfloat16)
        else:
            t = torch.frombuffer(bytearray(data), dtype=getattr(torch, e["dtype"])).reshape(e["shape"])
        if sha256(t.view(torch.uint8).numpy().tobytes()) != e["sha256"]:
            bad += 1
            print(f"  MISMATCH {e['name']}")
        tensors[e["name"]] = t
    out = WORK / ("roundtrip-" + shard_name(n))
    save_file(tensors, str(out))
    print(f"  unpacked {len(tensors)} tensors, {bad} mismatches -> {out.name}", flush=True)


def bench_file(path: Path, sample: int = 0) -> None:
    """Compression ratio and speed per tensor, versus zstd-19 and zlib-9."""
    import time
    import zlib
    import zstandard
    zc = zstandard.ZstdCompressor(level=19)
    rows = []
    with safe_open(str(path), "pt") as f:
        keys = [k for k in f.keys()]
        if sample:
            keys = sorted(keys, key=lambda k: -f.get_slice(k).get_shape().numel())[:sample]
        for name in keys:
            t = f.get_tensor(name).contiguous()
            if t.dtype != torch.bfloat16 or t.numel() < 4096:
                continue
            w = t.view(torch.uint16).flatten().numpy()
            buf = w.tobytes()
            t0 = time.perf_counter()
            payload, off = xp.compress_bf16(w)
            tc = time.perf_counter() - t0
            t0 = time.perf_counter()
            back = xp.decompress_bf16(payload, off, w.size)
            td = time.perf_counter() - t0
            if not np.array_equal(back, w):
                print(f"  ROUNDTRIP MISMATCH {name}")
                continue
            rows.append((t.numel() * 2, len(payload) + len(off), len(zc.compress(buf)),
                         len(zlib.compress(buf, 9)), tc, td, name))
    raw = sum(r[0] for r in rows)
    xsz = sum(r[1] for r in rows)
    zsz = sum(r[2] for r in rows)
    dsz = sum(r[3] for r in rows)
    tc = sum(r[4] for r in rows)
    td = sum(r[5] for r in rows)
    print(f"tensors: {len(rows)}  raw: {raw / 1e9:.3f} GB")
    print(f"xeno  : {xsz / 1e9:.3f} GB ({100 * xsz / raw:.2f}%)  zstd-19: {100 * zsz / raw:.2f}%  zlib-9: {100 * dsz / raw:.2f}%")
    print(f"speed : compress {raw / 1e6 / tc:.1f} MB/s   decompress {raw / 1e6 / td:.1f} MB/s   (this machine, shared CPU)")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[6][:60]:60s} {r[0] / 1e6:7.1f} MB -> {100 * r[1] / r[0]:.2f}%")


def publish(path: Path, repo: str, token: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo, token=token)
    print(f"  uploaded {path.name}", flush=True)


def parse_shards(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [i for i in out if 1 <= i <= TOTAL_SHARDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "unpack", "bench"])
    ap.add_argument("--shards", required=True, help="shard range (pack/unpack) or ignored with --file")
    ap.add_argument("--file", help="safetensors file to bench")
    ap.add_argument("--sample", type=int, default=0, help="bench only the N largest tensors")
    ap.add_argument("--repo-id", default="ichibanm/Qwen4-35B-A3B-XENO")
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if args.publish and not token:
        sys.exit("HF_TOKEN is not set")
    WORK.mkdir(exist_ok=True)
    if args.cmd == "bench":
        if not args.file:
            sys.exit("--file is required for bench")
        bench_file(Path(args.file), args.sample)
        return
    for n in parse_shards(args.shards):
        print(f"[{n}/{TOTAL_SHARDS}] {shard_name(n)}", flush=True)
        if args.cmd == "pack":
            p = pack_shard(n)
            if args.publish:
                publish(p, args.repo_id, token)
                (WORK / shard_name(n)).unlink(missing_ok=True)
                p.unlink(missing_ok=True)
        else:
            unpack_shard(n)


if __name__ == "__main__":
    main()
