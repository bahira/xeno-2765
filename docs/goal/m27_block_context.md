# #27 - block-context model for int8 planes

Bench: `benchmarks/bench_block_context.c` (shipped tANS10, per-context tables,
table overhead included) on real Qwen KV keys quantized to int8
(`real-kv-validation/extract_k_i8.py`). Data: 262144 B per layer.

| layer | scheme | ratio | ideal floor (H) |
|---|---|---|---|
| 0 | flat | 69.76% | 69.05% (H0) |
| 0 | order-1 | 53.91% | 45.25% (H1) |
| 0 | dim | **38.59%** | - |
| 0 | dim x hi4 | 36.14% | - |
| 12 | flat | 89.99% | 88.84% (H0) |
| 12 | order-1 | 129.32% | 86.87% (H1) |
| 12 | dim | 97.80% | - |
| 23 | flat | 89.41% | 88.74% (H0) |
| 23 | order-1 | 135.28% | 85.16% (H1) |

- Context helps only when the plane is structured: layer 0 drops from 69.8% to
  38.6% with the cheap 64-table dimension context (1.8x smaller).
- On near-uniform planes (layers 12/23, H0 ~ 89%) every context model LOSES to
  flat: the per-context table overhead exceeds the ~2 pt entropy gain. This is
  the same 91.7% floor the issue describes.
- Caveat: real KV k planes, not the XPv4 index planes (`bench_index_compress.c`
  is stale: `xp_v4_portable.c` no longer exists, the XPv4 API moved to
  `core/xeno_xpv4.h`).

## v_i8 (same bench, `real-kv-validation/extract_v_i8.py`)

| layer | flat | order-1 | dim | dim x hi4 |
|---|---|---|---|---|
| 0 | **86.92%** | 104.10% | 92.57% | 123.69% |
| 12 | **93.90%** | 148.12% | 111.08% | 227.72% |
| 23 | **94.65%** | 150.73% | 112.31% | 234.08% |

On v_i8 the flat model wins on every layer: the H2 floor is low (21.8-39.7%)
but the per-context table overhead always exceeds the entropy gain.

Status: measured ratios delivered; conclusion is "context helps only on
structured k planes, never on v planes".
