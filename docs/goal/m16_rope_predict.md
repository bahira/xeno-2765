# #16 - rotation-form RoPE-KV predictor

Bench: `benchmarks/xeno_rope_predict.c` (same KV generator and tANS11 coder as
`usecases/part3/xeno_rope_kv.c`; modes ``, `outliers`, `const`).

| scenario | predictor | memcmp | ratio | exact-zero residuals | pages skipped |
|---|---|---|---|---|---|
| baseline | AR(2) | OK | 56.28% | 0.86% | 0/2048 |
| baseline | rotation | OK | 55.23% | 0.90% | 0/2048 |
| outlier pages | AR(2) | OK | 84.31% | 10.18% | 0/2048 |
| outlier pages | rotation | OK | 78.60% | 5.25% | 0/2048 |
| repeated token | AR(2) | OK | 55.64% | 0.96% | 0/2048 |
| repeated token | rotation | OK | 54.03% | **5.54%** | 0/2048 |

- The AR(2) baseline reproduces the issue's 56.28% exactly: faithful harness.
- Rotation predictor: `pred[t] = PaethRot(1/10000^(2j/D)) * KV[t-1]`, exact
  per-step RoPE angle, integer bijection, predicting from the decoded previous
  value so rounding does not accumulate.
- Where the rotation form is structurally right (repeated tokens), it gives 5.8x
  more exact-zero residuals than AR(2) (5.54% vs 0.96%) and a better coded
  ratio. On magnitude outliers AR(2) wins (its linear fit absorbs the scaling).
- Lossless skip holds by construction (a zero residual is exactly reversible),
  but a page (512 coords) is never all-zero: 99.2% page pruning is NOT
  reproduced by zero-residual skipping in any scenario tested. It would need a
  bound-based exact pruning criterion, not residual sparsity.

Status: predictor + bit-exact guarantee delivered; 99.2% pruning not reproduced.
