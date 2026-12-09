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
lengths, offset, and the `sha256` of the original bytes. BF16 tensors use
`xeno_py.compress_bf16`; every other dtype is stored raw.

## Measured ratios (honest bands, bit-exact)

- **Full model, 33/33 shards:** `113.65 GB → 75.38 GB` = **66.32 %** (sizes from the HF repo tree, raw total from `model.safetensors.index.json` `metadata.total_size`): a ~33.7 % lossless reduction.
- **Shard 33** (`model-00033-of-00033.safetensors`): `1,775,812,056 B → 1.19 GB`, **67.11 %**, 617 tensors, `0 mismatches`.
- **Observed shard band:** **66.2–67.1 %** (shards `1–3` at `66.2 %`, shard `33` at `67.11 %`). Read this as a band rather than a single point, as each shard's tensor mix varies.
- The generic raw-file codec (`xeno c`) only reaches `93.53 %` on shard 33; the per-tensor BF16 path delivers the full `~33 %` lossless reduction.
- Verification scope, stated plainly: every tensor's `sha256` is recorded in its header and checked at pack time, and shard 33 was fully unpack-verified (`0 mismatches`). A full unpack check of all 33 shards was not run (it needs ~113 GB of disk); `load_xnt_into_model(..., verify=True)` re-checks any shard you load.

## Attribution & Links

- **Base model weights & tokenizer:** the Qwen team (`Qwen/Qwen4-35B-A3B`, Apache-2.0). See `LICENSE`.
- **XENO × SuperSpear engine (`v0.9.1`), C99/AVX2 kernels & benchmarks:** [github.com/bahira/xeno-2765](https://github.com/bahira/xeno-2765) · [Release v0.9.1](https://github.com/bahira/xeno-2765/releases/tag/v0.9.1)
- **Support:** [ko-fi.com/bahira](https://ko-fi.com/bahira)

