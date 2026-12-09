---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - xeno
  - lossless-compression
  - bf16
  - safetensors
  - pytorch
---

# Qwen4-35B-A3B-XENO

**Bit-exact lossless XENO-compressed weights** for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(Apache-2.0, by the Qwen team), packed **tensor by tensor** with the XENO BF16
codec ([`xeno-2765 v0.9.1`](https://github.com/bahira/xeno-2765/releases/tag/v0.9.1)).

- **100% lossless (`sha256` & `memcmp == 0` verified per tensor):** NOT a lossy quantization (zero perplexity loss, bit-identical BF16 payload).
- **Direct streaming load — NO `.safetensors` disk unpacking required:** load `.xnt` shards straight into PyTorch / Hugging Face `transformers` memory via `mmap` tensor-by-tensor SIMD decompression (`0 bytes` of extra unpacked `.safetensors` written to SSD).
  The loader now decodes **in place** into the destination `torch.bfloat16` tensors (no NumPy staging copy, no 3× full-size copies) — see [Streaming load performance](#streaming-load-performance).
- **Compressed-RAM CPU compute & `v0.9.1` suite (optional):** the upstream [`xeno-2765`](https://github.com/bahira/xeno-2765) C99/AVX2/AVX-512 engine (`XenoV3Linear` `Mode 0x07` **`72.47–72.54%`** live RAM, zero-aware `tANS-11` **`66.40%`** storage, Prompt-Lookup Self-Speculative **`1.85×`** on CPU, `XPv4` 1M–4.19M retrieval, `XENO-OS` lazy VFS, `21/21` CTest + `7/7` CI GREEN) supports computing directly from compressed BF16 weights without materializing full uncompressed weight matrices.
- **Stock GPU engines (`vLLM`, `SGLang`, `Ollama`):** standard third-party GPU engines that do not yet integrate `xeno` natively can either stream-load via `load_xnt_into_model()` or optionally rebuild standard `.safetensors` shards on disk.

## Installation (from GitHub source — PyPI wheel build verified, upload pending)

```bash
git clone https://github.com/bahira/xeno-2765.git
pip install ./xeno-2765/xeno_py torch safetensors numpy huggingface_hub
# Optional (full v0.9.1 C99/AVX2 PyTorch & CLI wheel):
pip install --no-build-isolation ./xeno-2765
```

## Direct Loading in PyTorch / Transformers (Zero Disk Unpacking)

Stream `.xnt` shards directly from disk into RAM/VRAM without ever writing ~75–114 GB of unpacked `.safetensors` to disk:

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from qwen4_xnt import load_xnt_into_model

config = AutoConfig.from_pretrained("./Qwen4-35B-A3B-XENO", trust_remote_code=True)
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, trust_remote_code=True)

# Streams shard-by-shard via mmap + SIMD decode directly into RAM/GPU (0 B unpacked on disk)
load_xnt_into_model(model, "./Qwen4-35B-A3B-XENO", device="cuda", verify=True)
```

For lower-level tensor iteration:

```python
from qwen4_xnt import iter_xnt_tensors

for name, tensor in iter_xnt_tensors("model-00033-of-00033.safetensors.xnt", verify=True):
    ...  # bit-exact torch.bfloat16 tensor, decoded on the fly
```

## Streaming load performance

Measured with `benchmarks/bench_xnt_load.py` (legacy loader = verbatim pre-`v0.9.2`
implementation kept as the baseline in the same file). 227.5 MB of BF16 weights
per shard, stored at **66.18 %**, every tensor SHA-256 verified on every run
(`0` mismatch — a mismatch aborts the run).

Host used for these numbers: 2 vCPU, `libxeno_core.so` built from
`core/xeno_cross.h` **without** OpenMP (`gcc -O3 -mavx2`, container ships no
OpenMP runtime), NVMe page cache hot.

| loader | s / shard | GB/s (raw BF16) | GB/s (file) | × |
|---|---|---|---|---|
| `legacy` (3 copies + `ctypes.string_at` digest) | 1.91 | 0.119 | 0.079 | 1.00× |
| `fast` (in-place decode, `memoryview` digest) | 1.72 | 0.133 | 0.088 | **1.11×** |
| `fast` + 2 Python threads (ctypes releases the GIL) | 0.86 | 0.263 | 0.174 | **2.21×** |

Breakdown on the same shard: in-place decode alone **0.152 GB/s** (this is the
`v7e` range decoder, a scalar loop: it *is* the bottleneck), SHA-256 of all
tensors **1.21 GB/s** (hashed from a `memoryview`, no copy), allocation + Python
overhead ≈ 12 % of the legacy time.

> **Update (2026-12-09):** that decoder is now **~2.0–2.2× faster** — block mode 3
> spreads the same symbol stream over 4 independent range coders over the same
> model. Measured on the codec benchmark: **0.70 GB/s vs 0.35 GB/s at 2 threads**,
> **0.35 vs 0.16 GB/s per core**, `memcmp == 0`, +0.06 pt of ratio. The table above
> was measured on the previous format, so the `0.152 GB/s` line no longer describes
> what `pack` produces today; reproduction and negative results in
> [`benchmarks/RESULTS_V7E_MULTISTREAM.md`](benchmarks/RESULTS_V7E_MULTISTREAM.md).

**Threading rule:** `xeno_decompress_bf16_best` already contains
`#pragma omp parallel for` over the 16 384-element blocks. When the codec is
built with OpenMP, one call already uses every core and a Python thread pool
only oversubscribes the CPU — `xeno_py.native.decompressor()` detects this
(`omp_get_max_threads`) and keeps the pool off; it only spawns threads when the
library has no OpenMP runtime (`force_threads=True` overrides, for measurement).
On an OpenMP build, expect the `fast` row to scale the same way the
`fast+threads` row does here.

## Optional: Rebuild Standard `.safetensors` (for stock vLLM / SGLang / Ollama)

```bash
python qwen4_xnt.py unpack --shards 1-33
```

`unpack` rebuilds each shard with `safetensors.torch.save_file` and checks the
`sha256` of every tensor, printing `0 mismatches` when reconstruction is bit-exact.

## What is here

- Unchanged tokenizer, config, modeling/processor files, and index from the source repo.
- `model-NNNNN-of-00033.safetensors.xnt`: one `XNT1` container per source shard (**33/33 shards published**).
- `qwen4_xnt.py`: pack, **direct `mmap` streaming loader (`iter_xnt_tensors` / `load_xnt_into_model`)**, benchmark, and optional `.safetensors` unpack tool.

## Container format (`XNT1`)

```text
b"XNT1" | u32 header_len (LE) | JSON header | concatenated blobs
```

Each JSON entry gives a tensor's `name`, `dtype`, `shape`, `method`
(`bf16` = XENO-compressed, `raw` = stored as-is), element count `n`, blob
lengths (`payload_len`, `off_len` / `data_len`), byte `offset` inside the body
and the `sha256` of the **original** tensor bytes. The format is unchanged by
`v0.9.2`: every previously published shard loads as-is.

## Deux mesures honnêtes (2026-12-09)

Deux affirmations du catalogue ont été re-mesurées ici, sans réseau :

**1. Poids compressés en RAM (`XenoInfLinear`, Mode 0x07)** —
`benchmarks/RESULTS_XENO_INF_LINEAR.md` :

- RAM vivante : **71,71 %** des poids denses, `memcmp == 0` sur les 4 formes testées ;
- vitesse CPU : **0,24–0,58×** `F.linear` bf16 (2 vCPU, kernel AVX2 vs oneDNN) ;
- logits : équivalents, **pas bit-identiques** (accumulation fp32 dans un ordre différent, ≤ 1–3 ULP).

Conclusion : à utiliser pour **tenir en RAM**, pas pour gagner des tokens/s sur CPU.
Branché sur le chargeur : `from qwen4_xnt import attach_xnt_shard` (les poids ne sont
jamais matérialisés denses).

**2. Self-speculation CPU** — `benchmarks/RESULTS_SELFSPEC_CPU.md` :

| modèle | prompt | prompt-lookup | accept | exactitude |
|---|---|---|---|---|
| 6 couches, 3,8 M | répétitif | **2,10×** | 100 % | 64/64 |
| 6 couches, 3,8 M | aléatoire | **1,83×** | 78 % | 64/64 |
| 8 couches, 19,4 M | répétitif | **4,74×** | 91 % | 48/48 |

**+0 octet** de poids et de KV, parité greedy vérifiée par assertion. Le gain
croît avec le coût du forward ; le `layer-skip` zero-shot, lui, est **plus lent**
que l'AR (0 % d'acceptation) — documenté comme contrôle négatif, pas comme option.
