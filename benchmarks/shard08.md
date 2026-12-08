# Robustness on real Qwen4 safetensors weights (issue #14)

- Date: 2026-12-08 15:11
- Source: Qwen/Qwen4-35B-A3B, shard 1 (model-00008-of-00033.safetensors, 3.84 GB)
- Method: XENO BF16 codec (`xeno_py.compress_bf16` / `decompress_bf16`, core/xeno_core.h), same path as qwen4_xnt.py pack
- Sample: 4 real tensors, 1.28 GB raw (deterministic spread across the shard)
- Machine: i7-7660U 2C/4T, no GPU, shared with the concurrent HF upload/pack process

## Roundtrip verification (primary)

**sha256-exact: 4/4 tensors.**

Each tensor: compress -> decompress -> sha256(reconstructed) == sha256(original bytes).

## Compression ratio (band)

- Aggregate: 66.18% of raw (0.85 GB / 1.28 GB)
- Per-tensor band: min 66.18% / median 66.18% / max 66.18%

## Per-tensor detail

| tensor | numel | raw MB | stored MB | ratio % | sha256 |
|---|---|---|---|---|---|
| model.language_model.layers.1.ple.ple_embedding.ngram_embedd | 160003584 | 320.0 | 211.79 | 66.18 | OK |
| model.language_model.layers.1.ple.ple_embedding.ngram_embedd | 160003584 | 320.0 | 211.78 | 66.18 | OK |
| model.language_model.layers.1.ple.ple_embedding.ngram_embedd | 160003584 | 320.0 | 211.79 | 66.18 | OK |
| model.language_model.layers.1.ple.ple_embedding.ngram_embedd | 160003584 | 320.0 | 211.78 | 66.18 | OK |

## Notes

- Shard was copied aside before the `--publish` uploader deleted the raw file.
- Speeds are noisy here (CPU shared with the concurrent pack/upload); ratios are deterministic.
- Sample includes tensors with numel not a multiple of the 16384-element codec block (padding path).
