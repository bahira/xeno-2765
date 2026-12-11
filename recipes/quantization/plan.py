"""Pick a quantization that fits a memory budget for Qwen4-35B-A3B.

Pure arithmetic on the measured checkpoint size: no hardware access, no
download, no model. The numbers are estimates (bits per weight x parameter
count); always check the real file size before trusting a fit.

Usage:
    python plan.py --memory 16          # 16 GB laptop
    python plan.py --memory 24 --gpu    # 24 GB GPU
    python plan.py --memory 128 --reserve 0.15
"""
import argparse

# Measured: model.safetensors.index.json metadata.total_size (113,646,523,896 B).
BF16_GB = 113.65

# (name, bits per weight, quality note, producer)
QUANTS = [
    ("BF16", 16.0, "lossless (reference)", "native / load_xnt_into_model"),
    ("Q8_0", 8.5, "near-lossless", "llama.cpp"),
    ("FP8", 8.0, "near-lossless", "vLLM fp8"),
    ("Q6_K", 6.56, "very good", "llama.cpp"),
    ("Q5_K_M", 5.67, "good", "llama.cpp"),
    ("Q4_K_M", 4.85, "good, usual default", "llama.cpp"),
    ("AWQ / GPTQ 4-bit", 4.25, "good, GPU only", "vLLM"),
    ("NF4", 4.13, "fair", "transformers + bitsandbytes"),
    ("Q3_K_M", 3.91, "degraded", "llama.cpp"),
    ("Q2_K", 2.63, "poor", "llama.cpp"),
    ("IQ2_XXS", 2.06, "very poor", "llama.cpp"),
]


def size_gb(bits: float) -> float:
    return BF16_GB * bits / 16.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", type=float, required=True, help="available RAM or VRAM in GB")
    ap.add_argument("--gpu", action="store_true", help="reserve CUDA/driver overhead")
    ap.add_argument("--reserve", type=float, default=0.10,
                    help="fraction kept for OS, KV cache and overhead (default 0.10)")
    ap.add_argument("--context", type=float, default=0.0,
                    help="extra GB to reserve for the KV cache")
    args = ap.parse_args()

    budget = args.memory * (1.0 - args.reserve) - args.context - (2.0 if args.gpu else 0.0)
    print(f"memory {args.memory} GB -> weights budget ~{budget:.1f} GB "
          f"(reserve {args.reserve:.0%}{', GPU overhead 2 GB' if args.gpu else ''}"
          f"{f', KV {args.context} GB' if args.context else ''})\n")
    print(f"{'quant':<18}{'size GB':>9}  {'fits':<5} quality / producer")
    best = None
    for name, bits, quality, producer in QUANTS:
        gb = size_gb(bits)
        fits = gb <= budget
        if fits and best is None:  # list is largest-first: keep the best quality
            best = (name, gb, producer)
        print(f"{name:<18}{gb:>9.1f}  {'yes' if fits else 'no':<5} {quality} ({producer})")

    print()
    if best is None:
        print("Nothing fits fully. Closest option with mmap/offload would be IQ2_XXS "
              f"({size_gb(2.06):.1f} GB) - expect disk swapping and very low speed.")
    else:
        name, gb, producer = best
        print(f"Best fit: {name} ({gb:.1f} GB) via {producer}")
    # sanity: the list must be ordered from largest to smallest
    sizes = [size_gb(b) for _, b, _, _ in QUANTS]
    assert sizes == sorted(sizes, reverse=True), "QUANTS is not ordered by bits"


if __name__ == "__main__":
    main()
