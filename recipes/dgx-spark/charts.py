#!/usr/bin/env python3
"""Turn results/inspect.json and results/bench.json into charts (PNG + SVG).

Runs anywhere matplotlib runs, including the DGX Spark. Missing inputs are
skipped, so you can chart the XNT audit before the server benchmark exists.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_XENO, C_ACC, C_MUT = "#0b7285", "#e8590c", "#868e96"


def save(fig, outdir: Path, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png / .svg")


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def chart_inspect(doc, outdir: Path) -> None:
    shards = doc["shards"]
    names = [s["shard"].replace("model-", "").replace("-of-00033.safetensors.xnt", "") for s in shards]
    ratios = [s["ratio_pct"] for s in shards]
    fig, ax = plt.subplots(figsize=(min(14, 2 + 0.32 * len(shards)), 4.2))
    ax.bar(range(len(shards)), ratios, color=C_XENO, width=0.7)
    ax.axhline(doc["total"]["ratio_pct"], color=C_ACC, ls="--", lw=1.2,
               label=f"total {doc['total']['ratio_pct']:.2f}%")
    ax.set_xticks(range(len(shards)), names, rotation=90, fontsize=7)
    ax.set_ylim(0, max(ratios) * 1.08 if ratios else 1)
    ax.set_ylabel("stored / raw (%)")
    ax.set_title(f"XNT per-shard ratio · {doc['total']['raw_bytes']/1e9:.2f} → "
                 f"{doc['total']['stored_bytes']/1e9:.2f} GB")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, outdir, "xnt_shard_ratio")


def chart_bench(doc, outdir: Path) -> None:
    lv = doc["levels"]
    x = [l["concurrency"] for l in lv]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(x, [l["output_tok_s"] for l in lv], "o-", color=C_XENO, label="output tok/s")
    ax.plot(x, [l["request_s"] for l in lv], "s--", color=C_ACC, label="request/s")
    ax.set_xlabel("concurrency")
    ax.set_title(f"Throughput · {doc['server']['model']}")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, outdir, "throughput_vs_concurrency")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(x, [l["ttft_ms"]["median"] for l in lv], "o-", color=C_XENO)
    axes[0].set_title("TTFT (median, ms)")
    axes[1].plot(x, [l["tpot_ms"]["median"] for l in lv], "o-", color=C_ACC)
    axes[1].set_title("TPOT (median, ms/token)")
    for ax in axes:
        ax.set_xlabel("concurrency")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, outdir, "latency_vs_concurrency")

    mem = [(l["concurrency"], l["gpu_mem_before_mib"], l["gpu_mem_after_mib"]) for l in lv
           if l.get("gpu_mem_after_mib")]
    if mem:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        w = 0.35
        ax.bar([m[0] - w / 2 for m in mem], [m[1] / 1024 for m in mem], w, color=C_MUT, label="before")
        ax.bar([m[0] + w / 2 for m in mem], [m[2] / 1024 for m in mem], w, color=C_XENO, label="after")
        ax.set_xlabel("concurrency")
        ax.set_ylabel("GPU memory (GiB)")
        ax.set_title(f"Unified memory · {doc.get('gpu', {}).get('name', 'GPU')}")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        save(fig, outdir, "gpu_memory")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inspect", default="results/inspect.json")
    ap.add_argument("--bench", default="results/bench.json")
    ap.add_argument("--outdir", default="results/charts")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ins, ben = load(Path(args.inspect)), load(Path(args.bench))
    if not ins and not ben:
        print(f"no data: expected {args.inspect} and/or {args.bench}", file=sys.stderr)
        return 1
    print(f"charts -> {outdir}")
    if ins:
        chart_inspect(ins, outdir)
    if ben:
        chart_bench(ben, outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
