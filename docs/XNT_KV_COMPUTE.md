# Exact KV attention over a compressed .xnt KV store

`scripts/xnt_kv_compute.py` -- measured locally (CPU, Intel Haswell, 2026-12-11).

The KV cache is stored compressed with the XENO BF16 codec (`xeno_py.compress_bf16`,
one 16 384-element block per chunk = 256 keys x 64 dims) plus small per-chunk metadata
(mean, radius). A query bounds every chunk from the metadata alone (no decompression),
runs two exact discovery rounds and then decodes **only the chunks that stay open**.
Lossless: the codec round-trips the bf16 payload, so the result is compared against
dense attention on the fully decoded cache.

N = 65 536 keys, D = 64, beta = 4, delta = 28, min of 3 runs.

| data | compressed size | open chunks | compressed bytes read | pruned | decode-all + dense | speedup | out err |
|---|---|---|---|---|---|---|---|
| generic Gaussian | 66.2% of raw bf16 | 256/256 | 100% | 303.2 ms | 194.8 ms | **0.64x** | 3.0e-08 |
| peaked (512 keys near q) | 61.4% of raw bf16 | 2/256 | **0.8%** | 8.3 ms | 213.7 ms | **25.8x** | 7.5e-09 |

## Honest reading
- On structured data, computing directly over the compressed store is **25.8x faster**
  than decompressing everything, because only 0.8% of the compressed bytes are ever read.
  This is much better than the decoded-cache pruning (0.62x on T4): the expensive part
  (decode) is skipped, not just the attention.
- On generic data the bound cannot prune, so it is slower (0.64x): the metadata bounds
  cost more than they save. Same workload dependence as everywhere else.
- The compression ratio here is modest (61-66%) because random bf16 values are close to
  incompressible; the codec's ratio on real weights is what `.xnt` shards measure.
- This is CPU code (the codec is a CPU library). The attention part is torch, so the
  decoded chunks could run on a GPU, but the decode stays on the host.
- Not measured: a real attention KV cache (memory-bound dense attention), where the
  pruning argument is strongest.
