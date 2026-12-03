# Real checkpoint test: Unified-4K and Hölder KV pruning on Qwen3.5-4B-Base (BF16)

This replaces the synthetic prototypes with **real BF16 weights and a real KV cache**:
a real forward pass on a 4096-token prompt, with real activation outliers.

## Which checkpoint and why

The sandbox cannot reach the usual hosts for model weights: huggingface.co, hf-mirror, GitHub LFS and
release assets are all blocked. We searched PyPI, npm and GitHub for non-LFS files and found only
quantized GGUFs (Q4_K_M / Q4_1). Those are not valid for a BF16 codec test.

The one real BF16 Qwen checkpoint we could reach is
`github.com/YONEK0/llm-hybrid-loop/export/hybridloop-v0.1-hf`. It is a fine-tune of
**Qwen/Qwen3.5-4B-Base**, exported as FP32 safetensors split into 95 MB git blobs (not LFS).

**Provenance check.** `q35_fetch.py` checks every FP32 tensor. A tensor whose 16 low bits are all zero
was loaded from BF16 and never updated, so it holds the original BF16 weights. Truncating it gives them
back **bit-exactly**.

- **BF16-exact (370 of 464 tensors):**
  - layers 0–7 and 20–31 in full;
  - the Gated-DeltaNet input projections and the norms of every layer;
  - embed and lm_head.
- **Fine-tuned (FP32):**
  - layers 8–19: `mlp.*`, `linear_attn.out_proj`, and the q/k/v/o projections of full-attention layers 11/15/19;
  - the added `router.*` and `l1gate.*` modules.

  The **codec benchmark uses only the BF16-exact tensors**. The forward pass uses all tensors, so layers
  8–19 are the fine-tuned ones.

See `results/qwen3.5-4b-base/tensor_provenance.json`.

Architecture (from `config.json`):
- 32 layers in a 3:1 pattern of Gated-DeltaNet (linear attention) and gated full attention;
- d=2560, ff=9216;
- full attention: 16 Q / 4 KV heads, head_dim=256, partial RoPE 25 %, θ=1e7.

The KV cache exists only in the 8 full-attention layers: 3, 7, …, 31.

## The forward pass is correct

`qwen35_forward.py` is a NumPy reimplementation of HF `qwen3_5`. It has zero-centred RMSNorm,
gated attention with q/k-norm, partial RoPE, Gated-DeltaNet (causal conv1d, L2-normalised q/k, gated
delta rule) and SwiGLU.

| check | top-1 next token | perplexity |
|---|---:|---:|
| GPL-3 text, 256 tokens (memorised by any LM) | **99.0 %** | 1.02 |
| repo docs, 4096 tokens, last 512 positions | **56.6 %** | 8.50 |

A broken implementation cannot reproduce GPL-3 at 99 %. The KV caches, queries and `down_proj`
inputs dumped by this run are therefore real model activations.

## Real activation outliers (`act_stats.json`)

| | value |
|---|---|
| `down_proj` input, max/σ | 857 (L6), 791 (L26), 515 (L18); 100–400 elsewhere; kurtosis up to 4274 |
| residual stream | massive dim 261 at token 0 from L6 to L18 (|x|≈17–33), dim 0 later (|x| = 123 at L26, 187 at L31) |
| K cache | max/σ ≤ 12, kurtosis 4–6: q/k-norm removes the K outliers |
| V cache | max/σ up to 52, kurtosis up to 49 (L27) |

## Result 1 — Unified-4K on real tensors (`u4k_results.json`)

The router and codec are the external reference (`external/unified4k_selfspec.c`), included unchanged,
with real encode, AVX2 decode and memcmp. **memcmp = OK on all 213 tensors.**

| group | tensors | ratio (reference) | + v6 tANS tables | v7 baseline (repo) | tiles Top7 / v7 / v6 |
|---|---:|---:|---:|---:|---|
| **down_proj** (L0–7, L20–31) | 20 | 66.96 % | 71.80 % | 75.12 % | 0 / 0 / 115200 |
| gate_proj / up_proj | 40 | 67.00 / 66.97 % | 71.84 / 71.80 % | 75.11 % | all v6 |
| q / k / v / o_proj (full attention) | 20 | 67.06–67.33 % | 71.90–72.18 % | 75.12 % | all v6 |
| DeltaNet in_proj_qkv / z, out_proj | 63 | 67.04–67.08 % | 71.87–71.92 % | 75.13 % | all v6 |
| embed / lm_head (64 M-weight sample) | 2 | 66.91 % | 71.74 % | – | all v6 |
| **all weights** | 193 | **67.01 %** | **71.85 %** | 75.1 % | 100 % v6 |
| **KV cache K** (8 layers, T=4096) | 8 | 67.76 % | 72.63 % | 75.14 % | all v6 |
| **KV cache V** | 8 | 68.09 % | 72.96 % | 75.15 % | all v6 |
| `down_proj` input activations | 4 | 70.22 % | 75.24 % | 75.6 % | all v6 |

Honest reading:
- **The router never picks Top7-3bit or v7-4bit on real data.** Every tile goes to v6-tANS:
  - Top7 covers only 96–97.6 % of exponents, so 2.5–4 % of weights become 4-byte exceptions;
  - v6 is cheaper even under the reference cost model.
- **The reference ratio ignores the tANS frequency tables of v6 tiles.** Counting them as a per-tile
  container must store them (sparse list or dense 256×11-bit) adds about **+4.85 points**.
  - So the real figure is **≈ 71.8 %** (×1.39) on weights.
  - It is still 3.3 points better than the repo's v7 (75.1 %), but nowhere near the ×2 hoped for.
  - 67.0 % is the lower bound if a single table is shared per tensor.
- **The outliers barely move the ratio.**
  - `down_proj` (max/σ = 60) compresses like `up_proj` (max/σ = 22): it is the exponent distribution
    that matters, not the extremes.
  - The `down_proj` inputs (max/σ up to 857, kurtosis up to 4274) are the hardest case: 70.2 % without
    tables, 75.2 % with them, since H(E)=3.15 bits versus 2.58 for the weights.
- The measured floor `Rmin = (H(E)+H(S+M|E))/16` is **65.5–65.9 %** for weights. The reference v6
  sits 1.3 points above it, so the codec is close to the 0-order entropy of BF16.
- Encode speed is 0.13 GB/s and decode 0.8–1.2 GB/s on 2 cores (medians). That is far from the "≈19 GB/s" of the
  BW-aware README, which was measured on 8 cores with a different router.

## Result 2 — Hölder KV pruning on the real KV cache (`holder_eval.json`)

Setup:
- 64-token pages and 64 decode positions in the second half of the prompt, across all 16 heads and the
  8 full-attention layers;
- two bounds:
  - **holder**: the XENO_WILD D metadata, 1 exponent byte per dimension per page;
  - **minmax**: a signed per-dimension interval, Quest-style, 2 BF16 per dimension;
- three thresholds:
  - **doc** = `gmax − 0.5` with an oracle gmax, exactly as in XENO_WILD;
  - **safe** = `gmax − ln(t/1e-3)`;
  - **online** = safe with gmax estimated from the kept pages.

| layer | median slack holder | median slack minmax | pages pruned (all 6 variants) | oracle: pages needed for 99 % / 99.9 % of attention mass |
|---|---:|---:|---:|---:|
| L3 | 60.8 | 30.4 | **0 %** | 85 % / 97 % |
| L7 | 70.6 | 35.8 | **0 %** | 72 % / 91 % |
| L11 | 72.5 | 37.0 | **0 %** | 70 % / 90 % |
| L15 | 71.9 | 36.8 | **0 %** | 71 % / 91 % |
| L19 | 73.9 | 36.8 | **0 %** | 61 % / 84 % |
| L23 | 65.9 | 33.2 | **0 %** | 77 % / 93 % |
| L27 | 61.3 | 31.3 | **0 %** | 82 % / 95 % |
| L31 | 59.4 | 30.3 | **0 %** | 74 % / 91 % |

Honest reading:
- **The synthetic 93.8 % becomes 0 % on a real cache, even with the oracle threshold.**
  - Slack is the bound minus the true page maximum, in logits.
  - The Hölder bound is 52–74 logits above the true page maximum (p10 ≈ 50).
  - A page is pruned only if the bound falls 0.5 logit under the best score.
- Why the bound fails:
  - with head_dim = 256, q·k gains a lot from sign cancellation that an L1 bound cannot see;
  - the 2× from exponent rounding and the per-page max over 64 tokens make it worse.
- The signed min-max bound halves the slack (≈30 logits) and still prunes nothing.
- This is **not about K outliers**. After q/k-norm, K has max/σ ≤ 12, and the top 8 of 256 dims hold
  only 5–9 % of the bound budget.
- Even with perfect knowledge, attention over this real prompt is **not page-sparse**: keeping 99 % of
  the mass needs 61–85 % of the pages.
- The prototype's "4 needle pages among noise" setup is not representative. A certified (exact) skip is
  not viable here; only approximate top-k page selection (Quest-style) could save time, and it would
  need a quality metric.

## Reproduce

```
bash usecases/real_ckpt/run_all.sh      # ~35 min on 2 cores / 4 GB, ~22 GB peak disk in /tmp/q35
```

Files:
- `q35_fetch.py` — download, BF16-exact check and conversion;
- `qwen35_forward.py` — forward pass and dumps;
- `holder_kv_eval.py` — the pruning evaluation;
- `u4k_real.c` + `u4k_driver.py` — Unified-4K and statistics;
- `v7_real.c` — the v7 baseline.

Scope:
- one model (Qwen3.5-4B-Base, not Qwen2.5 / Llama-3), one 4096-token prompt, 64 decode positions;
- the middle layers 8–19 of the forward pass come from the fine-tune;
- the codec results cover only bit-exact BF16 tensors.
