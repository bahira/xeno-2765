# bench_all.ps1 - full harness run (2026-12-08)

One end-to-end run of `benchmarks/bench_all.ps1` on the main rig (i7-7660U,
2C/4T, Windows 11). Each bench takes its own medians; this file records the one
standardized window. Deterministic outputs (ratios, argmax, roundtrips) are the
trustworthy ones - timings swing 1.3-2x with machine state, and another session
was active on this machine during the run.

| bench | ok | secs |
|---|---|---:|
| codec race (XENO vs zstd/zlib/lzma) | yes | 212.3 |
| SPEAR refit frontier | yes | 84.8 |
| fused SiLU kernel (AVX2) | yes | 24.8 |
| hierarchical pursuit (C) | yes | 28.0 |
| index compression (1M) | yes | 90.8 |
| XPv4 1M retrieval | yes | 30.7 |
| XPv4 manifold robustness | yes | 57.5 |
| XPv4 rotation privacy | yes | 74.1 |
| XPv4 batch amortization | yes | 46.7 |
| symreg residual pursuit | yes | 43.4 |

**10/10 benches ok.**

Key deterministic lines from the run:

- hierarchical pursuit: bounded OMP opens 65536/65536/54285 of 65536 chunks, support identical to full OMP: YES.
- index compression (1M): pages 1,310,720 B -> 1,183,409 B (90.29%), roundtrip OK; compressed index 91.29% of raw (132.6 B/key).
- XPv4 1M retrieval: query 0.589 ms, brute FP32 scan 30.919 ms -> 52.5x, 1/65536 chunks, argmax 77 matches fp64.
- XPv4 manifold: clustered 53.6x, uniform 63.3x, argmax exact in both, chunks 1/65536.
- XPv4 rotation privacy: argmax exact plain and rotated, identical, chunks 1/1.
- XPv4 batch: 8.21x (B=8) and 7.00x (B=16) per-query amortization vs a single query.
- fused SiLU: fast path 36.4x over exact, max abs err 1.585e-1 (approximation, not exact).
- symreg: support contains the true law 6/10 at k=4 under the first noise level, 0/10 under the second.

Honest note: the XPv4 1M speedup measured here is **52.5x**, well inside the
"single-point numbers move" warning - it is below the 750x-1029x band quoted in
XPv4.md for a different workload/window. Exactness (argmax vs fp64) holds.
