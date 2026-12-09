# GOAL plan and ledger

Objective: advance every issue and milestone that can be done without a GPU or
admin rights, with measured evidence, and close what is provably done.

## Milestones

| # | milestone | done criterion | status |
|---|---|---|---|
| M1 | close #18 (userfaultfd) | Linux run bit-exact, evidence posted | DONE (issue & M1 milestone closed) |
| M2 | #16 rotation-form predictor | measured predictor + bit-exact skip guarantee | DONE (rotation 5.8x more exact zeros than AR(2) on repeated tokens; 99.2% pruning not reproduced — needs a bound-based criterion) |
| M3 | #27 block-context int8 | measured ratio on k_i8 AND v_i8 | DONE (k dim 38.59% vs 69.76% on structured layer 0; v flat always wins; issue & M3 milestone closed) |
| M4 | #31 tANS tail | fix merged to main + 0/300 fail | DONE (`fix/tans-tail` fast-forwarded into `main`, `tans_tail_test` 0/300 fail, legacy CLI/core bit-exact, issue closed) |
| M4b | #30 SPEAR × XENO v3–v6 unified suite | unified CMake/CTest/CI, promoted v4/v5 core APIs, PyTorch/CLI parity | DONE (15/15 CTest PASS under GCC 13, Clang 18, Windows MinGW64 `-Werror`, PyTorch Mini-LLaMA `72.10%` `max_loss_diff=5.70e-5`, pure-PyTorch `xeno` CLI PASS; issue & `v0.6` milestone closed) |
| M4c | #32/#33/#34 `v0.7` XENO-BF16 v4 + Frontier Kernels | Mode `0x06` NF12-AVX2, promoted mHC Sinkhorn (C+Py), Paged KV & XOR-delta | DONE (16/16 CTest PASS under GCC 13 & Clang 18 `-Werror`, Mode `0x06` 75.69% @ 9.55–13.12 GB/s, mHC Sinkhorn 6.20–6.65× `err=7.45e-7`, SSA Paged KV 5.91×, XOR-delta 21.87% `memcmp==0`, PyTorch parity PASS) |
| M5 | #29 HF upload | 33/33 shards on the Hub | IN PROGRESS (`32/33` shards live on `ichibanm/Qwen4-35B-A3B-XENO`; only shard `32` remaining; direct `mmap` zero-disk-unpack loader & updated model card published) |
| M6 | #25 XENO kernel in llama.cpp | XENO kernel wired into pinned llama.cpp + real tok/s | DONE (wired `XENO-BF16 v4` into `llama.cpp` `756aea7` `ggml-cpu`, `integrations/llama.cpp/`: `169/169` BF16 tensors `942.16 → 713.66 MiB` = **`75.75%`**, `memcmp==0`, `65,741` calls; `pp512` **`96.86 ± 6.65 t/s`** vs stock `99.97 ± 3.02 t/s` (`0.97×`), `tg128` `5.27 ± 0.59` vs `12.86 ± 0.37 t/s` (`0.41×` honest 2T readout)) |
| M7 | #11 / #10 | - | BLOCKED (no GPU / no Windows admin) |
| M8 | #13 self-speculative | trained Transformer + end-to-end speedup | BLOCKED (CPU prototype 0.48x; needs GPU) |

## Verification

- `#18`: ALL PASS bit-exact, 0 mismatches (WSL Alpine).
- `#16`: AR(2) 56.28% reproduced; rotation 55.23%; zeros 5.54% vs 0.96% on repeated tokens; pages skipped 0/2048 everywhere.
- `#27`: all roundtrips OK; `k_i8` dim 38.59% vs flat 69.76% on layer 0; `v_i8` flat wins on all layers.
- `#31`: merged into `main`; `tans_tail_test` 0/300 fail; `cli/xeno` + `core/xeno_lib` verified bit-exact.
- `#30` (`v0.6 — XENO-SPEAR v3–v6`):
  - GCC 13.3, Clang 18.1, Windows MinGW64 `-Wall -Wextra -Werror`: 15/15 CTest PASS (`spear_codegen_parity` 4/4, `xeno_mmap_fuzz_5054` 5054/5054, `xeno_isa_dispatch_parity`, `v6_mcp_xenocc_bridge`, Combos #1–#3, v4/v5/v6 benchmarks, `frontier_2026_synergies`).
- `#32/#33/#34` (`v0.7 — XENO-BF16 v4 & 2026 Frontier Kernels`):
  - GCC 13.3 & Clang 18.1 `-Wall -Wextra -Werror`: 17/17 CTest PASS (including `v4_frontier_api_tests`, `frontier_loopmax_xeno`, and `xeno_mmap_fuzz_5054` 5054/5054 with Mode `0x06` + 64-elem sub-block tails).
  - `#32`: Mode `0x06` (NF12 fixed-12b shift-nibble) + 64-elem sub-block tails + AVX2 32-BF16/iter unpack → Gauss `75.69%` @ `9.55 GB/s`, Outliers `75.74%` @ `13.12 GB/s`, `cols=896` Qwen2.5 width `75.94%` (down from `79.16%`), Pruned 2:4 `56.84%`, Sparse 70% `36.82%` (`memcmp == 0`).
  - `#33`: `spear_mhc_sinkhorn_4x4_avx2` (`6.20×` on `16,384 × 4×4`, `6.65×` on odd tail `4109`, `max_abs_err = 7.45e-7`) + PyTorch `spear_mhc_sinkhorn` (`max_err ≤ 5.96e-7`).
  - `#34`: `xeno_v3_unpack_pages_bf16` (SSA top-4% over 16,384 tokens: **5.91×** speedup vs dense BF16, `75.26%` RAM, `err = 2.24e-8`) + `xeno_v3_pack/unpack_xor_delta_bf16` (`21.87%`, `3.44×` smaller, `memcmp == 0`).
  - `xenocodec 0.7.0` wheel (`57 KiB`) & sdist (`66 KiB`): `twine check` PASSED; isolated venv install with `XENO_NO_JIT_BUILD=1` verified `XenoV3Linear(896,128)` `75.93% PASS`, `spear_mhc_sinkhorn PASS`, and `xeno` CLI OK.
- `#25`: `llama.cpp` `756aea7` (`Qwen2.5-0.5B-Instruct` BF16 GGUF, `-p 512 -n 128 -t 2 -r 3`): stock `pp512 99.97 ± 3.02 t/s` / `tg128 12.86 ± 0.37 t/s` vs wired `XENO-BF16 v4` **`pp512 96.86 ± 6.65 t/s` (`0.97×`)** / `tg128 5.27 ± 0.59 t/s` (`0.41×`) with `169/169` BF16 weight matrices compressed `942.16 → 713.66 MiB` (**`75.75%`**, `0` verify fails).

## Residual risk

- `#29` HF upload has `32/33` shards live; awaiting final shard `32` to record full-model band and close.
- `#10`, `#11`, `#13` remain hardware/OS-blocked (Windows ProjFS admin / real GPU).
- Timing ratios move with thread count & L3 residency (e.g., Combo #1 FFN is `1.66x` at 8T DRAM-bound vs `0.94x` on 2T VM; `llama.cpp` `tg128` is `0.41x` at `batch=1` on 2T while `pp512` hits `0.97x`); all claims attribute hardware explicitly.
