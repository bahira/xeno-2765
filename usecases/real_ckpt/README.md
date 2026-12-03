# Real checkpoint tests: Unified-4K and Hölder KV pruning on real BF16 models

Two real checkpoints, two real 4096-token forward passes, same tools:

| model | params | weights tested | source check | forward check |
|---|---:|---|---|---|
| **Qwen/Qwen3-0.6B** (official, unmodified) | 0.6 B | all 311 tensors, native BF16 | file SHA-256 == official HF SHA-256 | induction 100 %, docs ppl 18.6 |
| Qwen3.5-4B-Base fine-tune (YONEK0) | 4.85 B | 370/464 BF16-exact tensors | low-16-bit check per tensor | GPL-3 top-1 99 %, docs ppl 8.5 |

Headline (both models agree):
- **Unified-4K ≈ 72 % with tables** on weights (Qwen3-0.6B 72.09 %, Qwen3.5-4B 71.85 %) vs **75.1 % for the
  repo's v7**: a real but small gain (×1.39 vs ×1.33), far from ×2. memcmp OK on every tensor.
- **Hölder KV pruning: 0 % of pages pruned** on every layer of both models (28 + 8 layers); the bound is
  40–85 logits too loose. Attention on a real prompt is not page-sparse.

# Model 2 — Qwen/Qwen3-0.6B, official BF16 (`results/qwen3-0.6b/`)

## Source: the official file, byte for byte

huggingface.co is still blocked from the sandbox, but `github.com/lsb/Qwen3-0.6B` (branch `trunk`, commit
`3ac0686`) mirrors the official repo with `model.safetensors` split into 72 plain git blobs of 20 MiB (no LFS).
`gh_split_fetch.py` downloads them through the GitHub API, reassembles the file and checks it:

```
model.safetensors  1,503,300,328 bytes
sha256 f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b   (= Qwen/Qwen3-0.6B on HF)
```

So these are **the original Qwen weights, not a fine-tune and not quantized**. All 311 tensors are stored
natively as BF16; `st_split.py` copies their bytes verbatim (per-tensor SHA-256 in `tensor_sha256.txt`).
`lm_head.weight` is byte-identical to `embed_tokens` (tied) and is benchmarked once.

Architecture: 28 dense layers, d=1024, ff=3072, GQA 16 Q / 8 KV heads, head_dim=128, q/k-norm, RoPE θ=1e6.
Every layer has a KV cache, so the Hölder test covers **all 28 layers**.

## The forward pass is correct (`llama_forward.py`, `sanity_evals.json`)

`llama_forward.py` is a generic NumPy forward for dense Llama-family models (llama / qwen2 / qwen3:
optional QKV bias, optional q/k-norm, GQA, RoPE, SwiGLU, tied head). Validated here on qwen3; the qwen2
QKV-bias path has only run on the rejected checkpoint below.

| check | top-1 next token | perplexity |
|---|---:|---:|
| text repeated twice, 2nd copy (induction heads), 150 positions | **100 %** | 1.005 |
| "The capital of France is Paris. … Russia is Moscow." | **87.5 %** | 1.56 |
| GPL-3 text, 256 tokens | 51.5 % | 15.8 |
| repo docs, 4096 tokens, last 512 positions | **49.8 %** | 18.6 |

(The 4B model reached 56.6 % / ppl 8.5 on the same 4096-token prompt; a 0.6B model is expected to be weaker.)

## Real activation outliers (`act_stats.json`)

| | value |
|---|---|
| residual stream | **massive activation dim 35 at token 0 from L2 to L26: |x| ≈ 6 550** (median |x| 0.15–6.7) |
| `down_proj` input, max/σ | **2 203 at L2** (kurtosis 3.8 M — the spike that writes the massive activation), 373 (L7), 309 (L26) |
| K cache | max/σ up to 24, kurtosis up to 200 (L0) — larger K outliers than Qwen3.5 |
| V cache | max/σ up to 45, kurtosis up to 57 |

## Result 1 — Unified-4K (`u4k_results.json`), memcmp OK on all 258 tensors

| group | tensors | ratio (reference) | + v6 tANS tables | v7 baseline (repo) | tiles |
|---|---:|---:|---:|---:|---|
| **down_proj** | 28 | 67.22 % | 72.05 % | 75.12–75.13 % | 100 % v6 |
| gate_proj / up_proj | 56 | 67.27 / 67.21 % | 72.11 / 72.05 % | – | 100 % v6 |
| q / k / v / o_proj | 112 | 67.27–67.56 % | 72.10–72.40 % | – | 100 % v6 |
| embed (= tied lm_head, 64 M-weight sample) | 1 | 66.92 % | 71.74 % | – | 100 % v6 |
| **all weights** | 197 | **67.25 %** | **72.09 %** | ≈ 75.1 % | 100 % v6 |
| **KV cache K** (28 layers, T=4096) | 28 | 69.74 % | 74.72 % | 75.42 % (75.20–76.21) | 100 % v6 |
| **KV cache V** | 28 | 67.58 % | 72.44 % | 75.14 % | 100 % v6 |
| `down_proj` inputs (L0/2/7/14/27) | 5 | 70.06 % | 75.22 % | 75.3–78.35 % | 100 % v6 |

- Same picture as on the 4B model: the router **never** uses Top7 or v7 tiles; v6-tANS everywhere.
- Weights: Rmin (0-order entropy floor) 65.5–66.7 %, Top7 exponent coverage 96–97.3 %.
- **K cache is harder here** (Top7 coverage 91.9 %, H(E) higher): with tables U4K is only 0.7 point better than v7.
- The worst activation tile, `down_proj` input of L27, is a tie: 78.30 % (U4K + tables) vs 78.35 % (v7).
- The massive outlier of L2 (max/σ 2 203) does not hurt: 73.94 % with tables. Extremes cost a few
  exceptions; the ratio is driven by the exponent histogram.
- Speed (median, measured while the Hölder job used the other core): encode 0.07 GB/s, decode 0.63 GB/s.

## Result 2 — Hölder KV pruning, all 28 layers (`holder_eval.json`)

Same protocol as below (64-token pages, 64 decode positions in the 2nd half, all 16 heads, 3 rules × 2 bounds).

| layer | median slack holder | median slack minmax | pruned: holder (all rules) | pruned: minmax doc (oracle) | oracle pages for 99 % / 99.9 % mass |
|---|---:|---:|---:|---:|---:|
| L0 | 71.0 | 30.3 | **0 %** | 0 % | 46 % / 66 % |
| L2 | 54.3 | 23.5 | **0 %** | 0 % | 69 % / 91 % |
| L4 | 71.9 | 24.5 | **0 %** | 5.1 % | 33 % / 57 % |
| L5 | 85.5 | 26.5 | **0 %** | 2.5 % | 18 % / 40 % |
| L7 | 75.9 | 23.9 | **0 %** | 0.1 % | 43 % / 66 % |
| L14 | 51.8 | 23.0 | **0 %** | 0 % | 58 % / 86 % |
| L21 | 49.2 | 22.5 | **0 %** | 0 % | 56 % / 84 % |
| L27 | 57.5 | 20.5 | **0 %** | 0 % | 29 % / 66 % |
| **all 28** | 42–85 | 20–30 | **0 % everywhere** | 0–5.1 % (5 layers > 0) | 18–69 % / 40–91 % |

- **Hölder (the XENO_WILD D bound) prunes 0 pages on all 28 layers, under every rule**, as on the 4B model.
- The signed min-max bound with the *oracle* `gmax − 0.5` rule prunes up to 5.1 % (L4), but it drops up to
  3.1 % of the attention mass (output error up to 3.4 %), so it is not certified; the safe and online
  rules prune **0 %** on every layer.
- Qwen3-0.6B attention is sparser than Qwen3.5-4B's (some layers need only 18–33 % of pages for 99 % of
  the mass), so approximate top-k page selection has room here — but no certified bound finds it.

## Reproduce

```
bash usecases/real_ckpt/run_qwen3_0.6b.sh   # ~2 min download, ~3 min forward + codecs, ~35 min Hölder (2 cores)
```

## Rejected candidate

`github.com/cinuo/cognitive_chunking_for_soft_prompts` holds a full fine-tune of Qwen2.5-0.5B-Instruct in
BF16 (1.3 GB, split blobs). It was downloaded and run, but it is a *soft-prompt compressor* (trained only through its hidden
states; the LM head is unused): next-token perplexity is 1.5·10⁷ (top-1 1 %), and 10⁵–10¹⁰ with a logit lens on every layer.
It is not a usable language model, so it was not used for the KV / activation tests.

# Model 1 — Qwen3.5-4B-Base fine-tune (`results/qwen3.5-4b-base/`)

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
bash usecases/real_ckpt/run_all.sh      # Model 1: ~35 min on 2 cores / 4 GB, ~22 GB peak disk in /tmp/q35
```

Files:
- `q35_fetch.py` — download, BF16-exact check and conversion;
- `qwen35_forward.py` — forward pass and dumps;
- `holder_kv_eval.py` — the pruning evaluation;
- `u4k_real.c` + `u4k_driver.py` — Unified-4K and statistics;
- `v7_real.c` — the v7 baseline;
- Model 2 only: `gh_split_fetch.py` (split-blob download + SHA-256 check), `st_split.py` (verbatim per-tensor split), `llama_forward.py` (dense Llama/Qwen2/Qwen3 forward), `run_qwen3_0.6b.sh`.

Scope:
- Model 1: one model (Qwen3.5-4B-Base), one 4096-token prompt, 64 decode positions;
- the middle layers 8–19 of the forward pass come from the fine-tune;
- the codec results cover only bit-exact BF16 tensors.
