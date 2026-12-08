---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - xeno
  - compression
  - safetensors
---

# Qwen4-35B-A3B-XENO

XENO-compressed copy of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(Apache-2.0, by the Qwen team), packed **tensor by tensor** with the XENO BF16
codec ([`xenocodec`](https://pypi.org/project/xenocodec/)).

This is **lossless on the BF16 payload**: every tensor is verified bit-exact by
sha256 after unpacking. It is not a quantized model and it does not run as-is;
you must unpack it back to safetensors first.

## What is here

- The tokenizer, config and index files, unchanged from the source repo.
- `model-NNNNN-of-00033.safetensors.xnt`: one container per source shard.
- `qwen4_xnt.py`: the pack/unpack tool (needs `torch`, `safetensors`, `numpy`,
  `huggingface_hub` and `xenocodec`).

## Container format

```
b"XNT1" | u32 header_len (LE) | JSON header | concatenated blobs
```

Each JSON entry gives a tensor's `name`, `dtype`, `shape`, `method`
(`bf16` = XENO-compressed, `raw` = stored as-is), element count `n`, blob
lengths, offset, and the `sha256` of the original bytes. BF16 tensors use
`xeno_py.compress_bf16`; every other dtype is stored raw.

## Unpack

```bash
pip install xenocodec torch safetensors numpy huggingface_hub
HF_TOKEN=... python qwen4_xnt.py unpack --shards 1-33
```

`unpack` rebuilds each shard with `safetensors.torch.save_file` and checks the
sha256 of every tensor, printing `0 mismatches` when the reconstruction is
bit-exact.

## Measured on this machine

Shard 33 (`model-00033-of-00033.safetensors`): 1 775 812 056 B -> 1.19 GB,
**67.11 %**, 617 tensors, 0 mismatches. Measured shards land in a **66.2-67.1 %
band** (shards 1-3 at 66.2 %, shard 33 at 67.11 %): read it as a band, not a
point, since the ratio moves with each shard's tensor mix. The raw-file codec
(`xeno c`) only reaches 93.53 % on the same shard; the per-tensor BF16 path is
what gets the savings. The full-model figure is written when the upload of
shards 1-32 finishes.

## Attribution

Model weights and tokenizer: the Qwen team, Apache-2.0. See `LICENSE`.

## Support

If you find XENO useful, consider [buying me a coffee on Ko-fi](https://ko-fi.com/bahira).
