# Issue #15 (B4) — rANS decoder, ARC-2099, exhaustive 2^32 phi: validation results

Date: 2026-12-08. Machine: i7-7660U (2C/4T, no GPU), Windows, GCC 15.2.0 (MinGW-w64).
Harness: `benchmarks/validate_issue15.c` (this folder), raw output in
`benchmarks/validate_issue15_output.txt`.

Build:

```
gcc -O2 -mbmi2 -fopenmp benchmarks/validate_issue15.c -o benchmarks/validate_issue15.exe -lm
benchmarks\validate_issue15.exe   # exit 0 = all pass; wall ~107 s (2^32 sweep dominates)
```

exe SHA-256: `5CFDD47B8905CFE10D92EB8189EE8CF18ACC918FCE9A62A3C9504A6F96FCBC88`

Determinism: fixed splitmix64 seeds everywhere, no timing-dependent logic, no
sampling anywhere — all three checks are exhaustive or fixed-dataset.

Engines used **verbatim** (nothing reimplemented):

- tANS: `usecases/xeno_bucket/xeno_bucket_common.h` (11-bit zero-gap 5-lane,
  TLOG=11, Δ=1283, `_bzhi_u64`) — the codebase's rANS-family entropy coder.
- ARC-2099: `usecases/xeno_batch/gpr_kern.c` `xeno_gpr_q16_arc_score`
  (Q16.16 logistic mixer, same LUT construction as `benchmarks/bench_arc2099.c`).
- phi32: logic of `real-kv-validation/phi32_verify.c` run in-process.

## 1. rANS/tANS decoder roundtrip — PASS

Encode → decode with the shipped engine, model built from the data's own
histogram; verified bit-exact by `memcmp` **and** SHA-256 of both buffers.

| dataset | n | enc bytes | ratio | memcmp | sha256 |
|---|---:|---:|---:|---|---|
| random 1 MiB (splitmix64) | 1 048 576 | 1 059 335 | 101.03% | OK | OK |
| skewed 8-symbol (256 KiB) | 65 536 | 31 071 | 47.41% | OK | OK |
| all-zero 4 KiB | 4 096 | 110 | 2.69% | OK | OK |
| all-0xFF 4 KiB | 4 096 | 110 | 2.69% | OK | OK |
| random len=1..33 (all residues mod 5, tail path) | 1..33 | 11..32 | — | OK | OK |
| `bench/tinyshakespeare.txt` (real corpus) | 1 115 394 | 691 662 | 62.01% | OK | OK |

SHA-256 of the 1 MiB random source (reproduce with the same splitmix64 seed):
`ceb591bf45d1bd69abbcee4c763b0455a38ebc1f12e5c820ea62ba6908fda187`

The len=1..33 sweep covers every lane/residue of the 5-lane interleaving and
the decoder's scalar tail loop. Ratios >100% on incompressible data are
expected (11 B header + zero-gap bit packing).

**rANS reciprocal exactness** (paper §1.3, `XENO_PAPER_CODEX_v2.md`): for all
Fs ∈ [1, 4096] and probes x ∈ {0, Fs−1, 2^20+12345, 2^28−1}, the 128-bit
reciprocal division `q = (x·⌈2^48/Fs⌉) >> 48` equals `x / Fs` exactly:
**err = 0 → EXACT** (4 probes × 4096 frequencies = 16 384 checks).

## 2. ARC-2099 Q16.16 logistic mixer vs reference — PASS

Reference: double-precision implementation of the *same* recurrence with the
*same* quantized LUT (`p = sigmoid(−8 + i·16/256)`, `lut = round(p·65536)`
clamped to [1, 65535]), so the measured delta isolates the fixed-point
arithmetic (floor-shift vs exact /4, int32 vs double), not LUT quantization.
Both sides chunked identically at 4 KiB (the shipped scorer is int32 and is
documented for 4 KiB calls), summed in int64.

| dataset (64 KiB) | fixed-point score | double reference | rel err | deterministic |
|---|---:|---:|---:|---|
| random (splitmix64) | 67 100 670 | 67 100 775.2 | 1.567e-06 | YES |
| structured bits (m07 pattern) | 54 382 980 | 54 385 558.0 | 4.740e-05 | YES |
| all-zero bytes | 902 496 | 903 802.0 | 1.445e-03 | YES |
| all-0xFF bytes | 913 536 | 911 986.5 | 1.699e-03 | YES |

Max rel err 1.699e-03 < 1e-2 threshold. Every case run twice, scores identical.
Chance baseline on random bytes: **0.9999 × chance** (RESULTS.md §10 reports
1.0000 on the 67 MB Qwen exp plane — consistent).

## 3. Exhaustive 2^32 phi32 check — PASS

All 2^32 uint32 patterns, three invariants (same as `phi32_verify.c`):

1. `phi32_inv(phi32(u)) == u` — **0 errors**
2. phi strictly order-preserving w.r.t. the IEEE total order
   `t(u) = (u & 0x80000000) ? ~u : (u | 0x80000000)` — **0 errors**
3. zigzag `Z(d) = (d<<1) ^ (0 − (d>>31))` invertible: `Zinv(Z(u)) == u` — **0 errors**

No sampling: the full 2^32 domain was swept in-process (~95 s of the 107 s run).

## Verdict

```
OVERALL: PASS (tANS roundtrip=PASS, ARC-2099=PASS, phi32 exhaustive=PASS)
```

## Caveats / what was NOT checked

- The ARC reference shares the quantized LUT with the fixed-point engine by
  design; the LUT-quantization error itself (≤ 0.5 Q16 units per lookup) is
  not part of the measured delta.
- The tANS roundtrip validates the encoder+decoder pair against each other
  (bit-exactness), not against an independent ANS reference implementation;
  the shipped engine is the same one used by the v6/v7 benches in RESULTS.md.
- phi32 check validates the bijection/order/zigzag invariants, not the
  float-domain Mode-5 pipeline that consumes it (that is covered by
  `tests/harness.c`'s 2^16 float sweep, not re-run here).
- Two harness bugs were found and fixed during development (NULL-pointer
  deref in the determinism re-run; use-after-free in the chance baseline,
  which initially printed 0.0491 instead of 0.9999). The engine code itself
  was never modified.
- Timings are secondary per the evidence protocol; only the 2^32 sweep wall
  time (~95 s) is quoted, as a scale note, not a performance claim.
