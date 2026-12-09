#!/usr/bin/env python3
"""Audit .xnt shards without decoding them (runs on any arch, including DGX Spark Arm64).

Reads the XNT1 header of each shard, checks magic/offset integrity and reports
per-shard raw vs stored bytes. Writes results/inspect.json for charts.py.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

MAGIC = b"XNT1"


def inspect_shard(path: Path) -> dict:
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8 or head[:4] != MAGIC:
            raise ValueError(f"{path.name}: bad magic {head[:4]!r}")
        hlen = struct.unpack("<I", head[4:8])[0]
        if 8 + hlen > size:
            raise ValueError(f"{path.name}: header_len {hlen} > file size {size}")
        header = json.loads(f.read(hlen).decode("utf-8"))
    entries = header["entries"]
    body = 8 + hlen
    raw = stored = 0
    methods = {"bf16": 0, "raw": 0}
    pos = 0
    problems = []
    for e in entries:
        if e["offset"] != pos:
            problems.append(f"{e['name']}: offset {e['offset']} != running {pos}")
        pos = e["offset"] + e["stored_len"]
        raw += e["raw_len"]
        stored += e["stored_len"]
        methods[e["method"]] = methods.get(e["method"], 0) + 1
        if "sha256" not in e:
            problems.append(f"{e['name']}: no sha256")
    if body + pos > size:
        problems.append(f"body end {body + pos} > file size {size}")
    return {
        "shard": path.name,
        "file_bytes": size,
        "header_bytes": hlen,
        "tensors": len(entries),
        "methods": methods,
        "raw_bytes": raw,
        "stored_bytes": stored,
        "ratio_pct": 100.0 * stored / raw if raw else 0.0,
        "integrity_ok": not problems,
        "problems": problems[:20],
    }


def fmt_gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help=".xnt files or a directory containing them")
    ap.add_argument("--out", default="results/inspect.json")
    args = ap.parse_args()

    shards = []
    for p in map(Path, args.paths):
        shards.extend(sorted(p.glob("*.xnt")) if p.is_dir() else [p])
    if not shards:
        print("no .xnt shards found", file=sys.stderr)
        return 1

    rows, bad = [], 0
    print(f"{'shard':40s} {'raw':>10s} {'xnt':>10s} {'ratio':>7s} {'tensors':>8s}  ok")
    for s in shards:
        try:
            r = inspect_shard(s)
        except Exception as exc:  # keep auditing the other shards
            bad += 1
            print(f"{s.name:40s} {exc}")
            continue
        bad += 0 if r["integrity_ok"] else 1
        rows.append(r)
        print(f"{r['shard']:40s} {fmt_gb(r['raw_bytes']):>10s} {fmt_gb(r['stored_bytes']):>10s} "
              f"{r['ratio_pct']:6.2f}% {r['tensors']:8d}  {'yes' if r['integrity_ok'] else 'NO'}")

    raw = sum(r["raw_bytes"] for r in rows)
    stored = sum(r["stored_bytes"] for r in rows)
    total = {
        "shards": len(rows),
        "raw_bytes": raw,
        "stored_bytes": stored,
        "ratio_pct": 100.0 * stored / raw if raw else 0.0,
        "tensors": sum(r["tensors"] for r in rows),
        "bad_shards": bad,
    }
    print(f"\nTOTAL {total['shards']} shards · {fmt_gb(raw)} -> {fmt_gb(stored)} "
          f"({total['ratio_pct']:.2f}%) · {total['tensors']} tensors · {bad} bad")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"shards": rows, "total": total}, indent=2))
    print(f"wrote {out}")
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
