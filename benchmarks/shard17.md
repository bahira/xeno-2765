# Robustness on real Qwen4 safetensors weights (issue #14)

- Date: 2026-12-08 14:28
- Source: Qwen/Qwen4-35B-A3B, shard 1 (robustness-sample-17.safetensors, 3.22 GB)
- Method: XENO BF16 codec (`xeno_py.compress_bf16` / `decompress_bf16`, core/xeno_core.h), same path as qwen4_xnt.py pack
- Sample: 5 real tensors, 3.22 GB raw (deterministic spread across the shard)
- Machine: i7-7660U 2C/4T, no GPU, shared with the concurrent HF upload/pack process

## Roundtrip verification (primary)

**sha256-exact: 5/5 tensors.**

Each tensor: compress -> decompress -> sha256(reconstructed) == sha256(original bytes).

## Compression ratio (band)

- Aggregate: 66.31% of raw (2.14 GB / 3.22 GB)
- Per-tensor band: min 66.29% / median 66.32% / max 70.92%

## Per-tensor detail

| tensor | numel | raw MB | stored MB | ratio % | sha256 |
|---|---|---|---|---|---|
| model.language_model.layers.12.linear_attn.conv1d.weight | 32768 | 0.1 | 0.05 | 70.92 | OK |
| model.language_model.layers.11.mlp.experts.down_proj | 268435456 | 536.9 | 356.07 | 66.32 | OK |
| model.language_model.layers.12.mlp.experts.down_proj | 268435456 | 536.9 | 356.14 | 66.34 | OK |
| model.language_model.layers.11.mlp.experts.gate_up_proj | 536870912 | 1073.7 | 711.83 | 66.29 | OK |
| model.language_model.layers.12.mlp.experts.gate_up_proj | 536870912 | 1073.7 | 712.05 | 66.32 | OK |

## Notes

- Shard was copied aside before the `--publish` uploader deleted the raw file.
- Speeds are noisy here (CPU shared with the concurrent pack/upload); ratios are deterministic.
- Sample includes tensors with numel not a multiple of the 16384-element codec block (padding path).
