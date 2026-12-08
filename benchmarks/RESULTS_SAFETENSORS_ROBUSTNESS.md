# Robustness on real Qwen4 safetensors weights (issue #14)

- Date: 2026-12-08 15:12
- Source: Qwen/Qwen4-35B-A3B (Apache-2.0), real shards downloaded from HF:

  - shard 17 copy: `robustness-sample-17.safetensors` (3.22 GB sampled, 5/5 sha256-exact, band 66.29-70.92%)
  - shard 8 copy: `model-00008-of-00033.safetensors` (1.28 GB sampled, 4/4 sha256-exact, band 66.18-66.18%)

- Method: XENO BF16 codec (`xeno_py.compress_bf16` / `decompress_bf16`, core/xeno_core.h), the exact per-tensor path used by `qwen4_xnt.py pack` for the HF upload.
- Sample: 9 real tensors across 2 shards, 4.50 GB raw.
- Machine: i7-7660U 2C/4T, no GPU; CPU shared with the concurrent HF upload/pack process (timings noisy, ratios deterministic).

## Roundtrip verification (primary)

**sha256-exact: 9/9 tensors.**

Per tensor: compress -> decompress -> sha256(reconstructed bytes) == sha256(original bytes), plus `np.array_equal` as a second check.

## Compression ratio (band)

- Aggregate over sample: **66.28%** of raw (2.98 GB / 4.50 GB)
- Per-tensor band: **min 66.18% / median 66.29% / max 70.92%**

Per-shard aggregates:

- `robustness-sample-17.safetensors`: 66.31% aggregate, band 66.29-70.92% (5/5 exact)
- `model-00008-of-00033.safetensors`: 66.18% aggregate, band 66.18-66.18% (4/4 exact)

## Per-tensor detail

| shard | tensor | numel | raw MB | stored MB | ratio % | sha256 |
|---|---|---|---|---|---|---|
| shard 17 | model.language_model.layers.12.linear_attn.conv1d.weigh | 32768 | 0.1 | 0.05 | 70.92 | OK |
| shard 17 | model.language_model.layers.11.mlp.experts.down_proj | 268435456 | 536.9 | 356.07 | 66.32 | OK |
| shard 17 | model.language_model.layers.12.mlp.experts.down_proj | 268435456 | 536.9 | 356.14 | 66.34 | OK |
| shard 17 | model.language_model.layers.11.mlp.experts.gate_up_proj | 536870912 | 1073.7 | 711.83 | 66.29 | OK |
| shard 17 | model.language_model.layers.12.mlp.experts.gate_up_proj | 536870912 | 1073.7 | 712.05 | 66.32 | OK |
| shard 8 | model.language_model.layers.1.ple.ple_embedding.ngram_e | 160003584 | 320.0 | 211.79 | 66.18 | OK |
| shard 8 | model.language_model.layers.1.ple.ple_embedding.ngram_e | 160003584 | 320.0 | 211.78 | 66.18 | OK |
| shard 8 | model.language_model.layers.1.ple.ple_embedding.ngram_e | 160003584 | 320.0 | 211.79 | 66.18 | OK |
| shard 8 | model.language_model.layers.1.ple.ple_embedding.ngram_e | 160003584 | 320.0 | 211.78 | 66.18 | OK |

## Notes

- Shard 17 was copied aside from `qwen4-work/` before the `--publish` uploader deleted the raw file;
  shard 8 was downloaded independently (already-published range, no lock contention).
- Shard 17 is an MoE-expert shard (5 huge tensors); shard 8 is PLE n-gram embedding shards (12 identical-shape tensors, 4 sampled). Sizes not multiples of the 16384-element codec block exercise the padding path.
- Reproduce: `python benchmarks/robustness_safetensors.py --src <shard> --out-prefix <tag>`; merge with `python benchmarks/merge_robustness.py`.
- Raw per-shard data: `benchmarks/shard17.json`, `benchmarks/shard08.json`.
