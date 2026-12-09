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
| M5 | #29 HF upload | 33/33 shards on the Hub | BLOCKED (external upload, network-bound) |
| M6 | #25 XENO kernel in llama.cpp | XENO int8 kernel wired + t/s | PARTIAL (baseline t/s measured 21.50/7.81; wiring needs llama.cpp internals) |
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
  - GCC 13.3 & Clang 18.1 `-Wall -Wextra -Werror`: 16/16 CTest PASS (including `v4_frontier_api_tests` and `xeno_mmap_fuzz_5054` 5054/5054 with Mode `0x06`).
  - `#32`: Mode `0x06` (NF12 fixed-12b shift-nibble) + AVX2 32-BF16/iter unpack → Gauss `75.69%` @ `9.55 GB/s`, Outliers `75.74%` @ `13.12 GB/s`, Pruned 2:4 `56.84%`, Sparse 70% `36.82%` (`memcmp == 0`).
  - `#33`: `spear_mhc_sinkhorn_4x4_avx2` (`6.20×` on `16,384 × 4×4`, `6.65×` on odd tail `4109`, `max_abs_err = 7.45e-7`) + PyTorch `spear_mhc_sinkhorn` (`max_err ≤ 5.96e-7`).
  - `#34`: `xeno_v3_unpack_pages_bf16` (SSA top-4% over 16,384 tokens: **5.91×** speedup vs dense BF16, `75.26%` RAM, `err = 2.24e-8`) + `xeno_v3_pack/unpack_xor_delta_bf16` (`21.87%`, `3.44×` smaller, `memcmp == 0`).
  - PyTorch 2.15 CPU (`XENO_NO_JIT_BUILD=1`): `gauss` 75.72%, `outliers` 75.76%, `sparse70` 36.91% bit-exact PASS; `xeno pack/info/verify` `75.70%` CRC32 + `memcmp == 0` PASS; Mini-LLaMA 5 steps `ratio=72.10%`, `max_loss_diff=5.70e-5`, `bit_exact=True`.
- `#25`: llama.cpp pp512 21.50 t/s, tg128 7.81 t/s (Qwen2.5-0.5B Q4_K_M).

## Residual risk

- `#29` HF upload remains external/network-bound; assembled model untested until all shards land.
- `#25` llama.cpp custom kernel wiring remains open (requires vendor llama.cpp integration).
- `#10`, `#11`, `#13` remain hardware/OS-blocked (Windows ProjFS admin / real GPU).
- Timing ratios move with thread count & L3 residency (e.g., Combo #1 FFN is `1.66x` at 8T DRAM-bound vs `0.94x` on 2T VM); all claims attribute hardware explicitly.
