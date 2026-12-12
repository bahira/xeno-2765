# Changelog

## 0.9.1 (2026-12-12)

- Mode `0x08`: 2-bit index into a 4-value full-bf16 palette (73 B / 256
  weights). Ternary `{-1,0,+1}` blocks land there and are the first case where
  the packed layer beats dense at batch 1 on CPU (1.33-1.51x, 85 % of the
  block-linear bytes saved).
- `scripts/real_model_check.py`: pack a real HF causal LM and report bytes,
  logit delta, prefill and decode time.
- `bench_tok_s.py --ternary` and a corrected memory ratio (the denominator no
  longer counts the untouched dense `lm_head`).
- `examples/quickstart.py`, `CITATION.cff`, `docs/BUILD.md`.
- Published on PyPI: sdist + win_amd64 wheel.

## 0.9.0

- `.xnt` streaming loader: 2.0-2.2x faster in-place decode, bit-exact.
- `XenoInfLinear` as a real `nn.Module`, swappable into a model.

## 0.9

- XENO-BF16 v0.9: adaptive block modes (Top7-3Bit `0x07`, NF12 `0x06`, ...),
  zero-aware tANS storage, fused in-register GEMV, AVX2/AVX-512 dispatch.
- `xeno_exact`, `LoopKV v2`, SuperSpear kernels.
