# Next steps - complete plan (2026-12-08)

State verified today against `origin/main` (synchronized at `21e6ad5`), the GitHub
API (issues + milestones), and the local process table (HF upload PID 20132 still
alive, 4495 s CPU). Standing rule: GPU-free issues first, every claim measured,
bands not points, commit + push each result.

## 0. Verified snapshot

Milestones (open/closed):

| milestone | open | closed |
|---|---:|---:|
| M1 Retrieval and exactness | 4 (#20 #21 #22 #23) | 0 |
| M2 Dense inference quality | 2 (#24 #25) | 1 (#26) |
| M3 Compression frontier | 1 (#27) | 0 |
| M4 Integration and reproducibility | 1 (#29) | 1 (#28) |
| v0.5 - hardware & robustness | 9 (#10-#18) | 0 |

Already done but still open on GitHub:

- **#22 rotation privacy**: measured (argmax/chunks identical, query 19.2x slower,
  commit `5ba75a4`, RESULTS.md). Open only because it was never closed.
- **#20 real KV**: measured (exact at 196,608 keys, 12/12288 chunks, but 0.3x vs
  BLAS brute force). Honest result, issue never closed.
- **#24 per-channel x**: measured (8bs 1.020x/top-1 0.943, 8bsh 1.019x/0.951,
  commit `e637751`, issue commented). The per-token asymmetric half is still open.

HF upload: `qwen4_xnt.py pack --shards 1-32 --publish`, PID 20132, started
07/12 16:27. Anonymous HF MCP cannot see the repo (private/gated), so progress
is only visible locally or to a logged-in user.

## Phase A - housekeeping (immediate, ~1 h, no dependencies)

1. **Close #22** with a comment quoting the measured result: exactness holds,
   privacy holds, speed cost 19.2x on query. Honest negative on speed, positive
   on the privacy claim.
2. **Close #20** with the measured result: exact at 4096-token KV (196,608 keys),
   12/12288 chunks, but 0.3x vs brute force at this scale. The x200 band only
   applies at millions of keys; 24k-196k is the honest regime.
3. **Split #24**: close the per-channel part (done, measured), open a new issue
   for per-token asymmetric x quantization if we want it, or close #24 entirely
   with the caveat that calibration-on-eval-corpus makes 8bs/8bsh slightly
   optimistic. Decision: close with caveat (lazy, honest) vs new issue (complete).
   Recommendation: close with caveat, the remaining gain is speculative.

Effect: M1 goes 4 open -> 2 open (#21 #23 left).

## Phase B - GPU-free execution (ordered by value, ~1-3 days each)

### B1. #23 mmap the XPv4 index (M1) - highest value

The 8M/16M key regimes are RAM-bound on this machine (15.9 GB, ~5 GB free).
mmap the index file, measure query time and argmax exactness at 8M keys.
Acceptance: argmax exact vs fp64 at 8M, timing band (not point), RAM usage
report. If 8M fits in page cache, the speedup band becomes measurable where the
paper claims it.

### B2. #21 exact softmax: Dinkelbach + dual bounds (M1)

Prototype in C (matches the kernel style), compare against naive softmax on
random inputs: exactness (bit-identical or bounded error) and speed. The
dual-bounds C prototype already exists (`d528df7`); #21 is about Dinkelbach
iteration on top. Acceptance: exactness proof or measured bound + timing band.

### B3. #12 Unified-4K router into the CLI (v0.5)

Refactor `unified4k_selfspec.c` main() into a library, wire the router into the
CLI. Acceptance: CLI builds, router path exercised by an existing bench, no
regression in `bench_all.ps1`.

### B4. #15 rANS decoder validation (v0.5)

Deterministic: roundtrip validation of the rANS decoder, ARC-2099 mixing, and
the exhaustive 2^32 phi check. Acceptance: test passes, recorded in RESULTS.md.
Pure CPU, no timing noise.

### B5. #17 fuse LUT-ALU SiLU into SwiGLU (v0.5)

The fused SiLU kernel exists (36.4x over exact, but max abs err 1.585e-1 - it is
an approximation). #17 is about fusing it into the SwiGLU pattern. Acceptance:
fused kernel measured, error bound stated, speedup band vs unfused.

### B6. #14 robustness on real .safetensors weights (v0.5)

We have the real Qwen4 shards locally (the upload is reading them). Run the
codec on actual safetensors tensors, not synthetic ones. Acceptance: roundtrip
sha256-exact on N real tensors, compression ratio band.

### B7. #18 userfaultfd lazy VFS on Linux (v0.5)

WSL (Alpine, gcc 15.2) is available. userfaultfd is Linux-only; implement and
test there. Acceptance: lazy page-in works on a .xeno file, measured fault rate.

## Phase C - HF upload completion (#29, M4)

Blocked on PID 20132. When it finishes:

1. Count published shards (local log or logged-in HF page).
2. Write the full-model figure into `qwen4-xeno-readme.md` (band, not point).
3. Close #29.

If the upload dies or stalls: restart from the last published shard (the tool
should be resumable; verify before restarting).

## Phase D - decisions needed (not executable without input)

### D1. #25 llama.cpp path (M2) - the big one

Current state: Q6/Q8 quality unusable (PPL 14.86x/22.50x on Qwen2.5-0.5B despite
weight cos 0.9997/0.9945; LUT covers only exponents 112-126). Two sub-decisions:

- **Vendor llama.cpp?** (~200 MB, build on Windows CPU is doable without GPU.)
  Without it, #25 cannot close.
- **Redesign codec precision?** The Q6/Q8 failure is structural (LUT exponent
  range), not a tuning bug. Options: widen the LUT, fall back to raw for
  out-of-range exponents, or accept Q8-only. This is research, not engineering.

Recommendation: vendor llama.cpp first (mechanical), then measure tokens/s with
the existing Q8 path even if quality is bad - #25 asks for tokens/s, not quality.
Close #25 with the honest "fast but quality-limited" result, keep quality as a
separate issue.

### D2. #27 block-context model (M3)

Entropy measured: H1 useless, H2 = 7.042 bits (floor ~88%). The block-context
model is the remaining lever. Research-y: try a small context model (order-3
byte context, or a learned context tree) on the index planes. Acceptance:
measured bits/symbol below 7.042 on the same corpus, or a documented negative.

### D3. #13 self-speculative decoding (v0.5)

Needs a trained draft model. CPU-only training of a small draft (e.g. 2-layer
transformer) is feasible but slow. Decide: attempt, or defer to a GPU session.

### D4. #16 RoPE-KV rotation predictor (v0.5)

Research. The exact pruning guarantee is the claim to verify. Decide: attempt
with a synthetic KV first, or defer.

## Phase E - explicitly blocked (no GPU, no admin)

- **#10 Windows ProjFS**: needs admin + projectedfslib.h. Out of scope.
- **#11 WGSL Top7 GEMV on real GPU**: needs a GPU. Out of scope.

These two stay open; the v0.5 milestone cannot reach 100% without hardware.

## Milestone closure projection

| milestone | can reach 100%? | what closes it |
|---|---|---|
| M1 | yes | Phase A (#20 #22) + B1 (#23) + B2 (#21) |
| M2 | only with D1 | #24 closed (Phase A) + #25 (vendor + measure) |
| M3 | yes if D2 succeeds | #27 block-context model |
| M4 | yes | Phase C (#29) |
| v0.5 | no (hardware) | B3-B7 close 5 of 9; #10 #11 stay blocked |

## Evidence protocol (what counts as done)

- Deterministic quantities (argmax, sha256, ratios, roundtrips) are the primary
  evidence; timings are secondary and quoted as bands from one window.
- Every result lands in `real-kv-validation/RESULTS.md` or
  `benchmarks/BENCH_ALL_RESULTS.md` before the issue is commented.
- Every issue comment quotes the commit hash that contains the result.
- Negative results are closed with the negative number, not hidden.
