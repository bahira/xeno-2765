# Trinity report: XENO-2765 · xeno-lang · SuperSpear

Three repos, one stack. This report separates what was **measured in this session** from
what is **documented earlier** and was not re-run here.

| Repo | Role | Local path |
|---|---|---|
| **XENO-2765** | Lossless codec, BF16/KV kernels, XPv4 retrieval, the paper experiments | `C:\Users\Yuri\Documents\XENO-2765` |
| **xeno-lang (XL)** | Small statically shaped language compiling to C99; portable kernel layer | `C:\Users\Yuri\Documents\xeno-lang` |
| **SuperSpear** | Pareto-optimal algebraic/minimax kernels without `libm`, retrieval index | `C:\Users\Yuri\Documents\superspear` |

## 1. Measured in this session (re-runnable)

### xeno-lang evolution
- Added `print(x)` (str, numbers, bool) and `newline()` to `xlc.py` + `xl_runtime.h`
  (stdlib `stdio.h`), with an end-to-end gcc test (`tests/test_print.py`) and docs.
- Compiler suite: **59/59 tests OK**; generics suite OK; print test OK.

### XL kernels ported from the paper experiments (`xl/xeno_kernels.xl`)
Compiled with `xlc.py`, checked against an FP64 brute-force C reference:

| Kernel | XL vs FP64 reference |
|---|---|
| `denoise` (exact Tweedie denoiser, ln Z, S, N_eff) | D* err 1.0e-7, ln Z err 1.8e-7, N_eff 4.2903 both |
| `mppi_control` (isometric advantage embedding) | u* err 5.0e-9 |
| `kv_attention_pruned` (exact chunk pruning) | out err 2.5e-8, ln Z err 1.0e-5 |
| `ub_ball` (isometric UB_ball,L2) | err 1.4e-5 absolute (f32 sqrt, relative ~1e-7) |

KV pruning opened **100%** of chunks on generic Gaussian data and **6.2%** on peaked data
(one chunk on the query, the rest far). The bound is exact; its efficiency is a property
of the data geometry.

### XENO-2765 (same session)
- Qwen4 shard `critic_verify`: **12/12 tensors bit-exact**, 3.84 GB, after rebuilding the
  stale Windows codec DLL from `xeno_cross.h`.
- `XenoInfLinear` on real shard weights: **77.35%** compressed RAM, bit-exact round trip,
  **1.55x** vs `F.linear` bf16 on this shape; forward max|dy| 1.9e-6.
- Schrödinger-Flow and MPPI Python reimplementations: exact to **1e-15** vs brute force
  (`docs/goal/RESULTS.md`).

## 2. Documented earlier, NOT re-run in this session

From `SPEAR-FAST-SLOTS.md` (source: `superspear/spear-rs`, `superspear/packages/spear-kernels`):

- `superspear/scripts/xpv4-index-demo.mjs`: 90 real SPEAR formulas, rank 1 at 5% noise;
  65,536 clustered mutants -> **65.0x fewer dot products** (1,008 / 65,536, 63 / 4,096
  chunks), `SCORE_EXACT=true`.
- `superspear/scripts/xeno-ledger.mjs`: 91/91 ledger JSON files bit-exact round-trip
  (sha256 verified) with `XENO-2765/bin/xeno.exe`: 2,953,233 B -> 114,483 B (**3.88%**)
  vs deflate -9 at 135,578 B (4.59%) -> **1.18x smaller than deflate-9**.
- `superspear` KV eviction (`4.5*S + A + R`) on real Qwen2.5-0.5B KV: **+2.77 pts** vs H2O
  (recorded in the XENO-2765 README).

These are cited from the repo documents; treat them as prior measurements, not as results
of this session.

## 3. The bridge, as it actually works

- **SuperSpear -> XENO-2765**: Pareto `exp`/`softmax`/`RMSNorm` primitives and the
  `4.5S+A+R` eviction score are integrated in `core/bf16/` (see `papers/XENO_SPEAR_v6.md`).
- **XENO-2765 -> xeno-lang**: the numerical kernels (denoiser, MPPI control, exact KV
  pruning, UB bound) are now expressible in XL and match the C/Python references. XL has
  static shapes and no SVD/model loading, so the experiment harness stays Python/C.
- **xeno-lang -> everything**: `lib/xpv4.xl` and `lib/xeno.xl` expose the retrieval engine
  and codec in XL; `runtime/xl_v04.h` carries the native `xeno_v7` GEMV and XPv4 retrieval.

## 4. Honest gaps

- XL has no dynamic shapes, no SVD, no Python model loading: full experiments cannot be
  written in XL, only their kernels.
- The `superspear` numbers above were not re-executed here (node toolchain + ledger data
  needed); they are quoted with their source.
- KV pruning efficiency depends on data geometry (100% vs 6.2% open rate measured).

## 5. Next integration work (concrete)

1. ~~Port SuperSpear's `exp`/`softmax` primitives into XL and verify parity.~~ Done:
   `lib/spear.xl` (softmax, logsumexp, pareto exp) + `tests/test_spear.py`; XL is 8-17x
   faster than scalar C under its own flags (see `docs/XL_SPEAR_TRINITY_REPORT.pdf`).
2. Add an XL `@export` driver path so an XL-only experiment can run without hand-written C
   (the new `print`/`newline` is the first step).
3. Re-run `superspear/scripts/xeno-ledger.mjs` against the rebuilt `xeno.exe` to refresh
   the 3.88% figure.
