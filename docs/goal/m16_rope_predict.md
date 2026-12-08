# #16 - rotation-form RoPE-KV predictor

Bench: `benchmarks/xeno_rope_predict.c` (same KV generator and tANS11 coder as
`usecases/part3/xeno_rope_kv.c`).

| predictor | memcmp | ratio | zero residuals | pages skipped |
|---|---|---|---|---|
| AR(2) | OK | 56.28% | 0.86% | 0/2048 |
| rotation (Paeth Q16.16) | OK | 55.23% | 0.90% | 0/2048 |

- The AR(2) line reproduces the issue's 56.28% exactly: faithful harness.
- Rotation predictor: `pred[t] = PaethRot(1/10000^(2j/D)) * KV[t-1]`, exact
  per-step RoPE angle, integer bijection, predicting from the decoded previous
  value so rounding does not accumulate (this is what `xeno_system` at 73.39%
  lacks).
- Lossless skip is guaranteed by construction (zero residual is exactly
  reversible), but the measured page-skip is 0/2048 on homogeneous KV: the
  99.2% pruning figure only appears with outlier pages. Not reproduced here.

Status: predictor + guarantee delivered; 99.2% pruning not reproduced.
