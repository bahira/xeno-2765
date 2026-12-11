# XenoInfLinear: v3 decode on the GPU (torch port)

`XenoInfLinear` keeps a BF16 weight matrix packed with the XENO v3 row codec
(`core/bf16/xeno_bf16_v3.c`) and never materialises the dense matrix. The C
decoder is AVX2 (CPU only). `xeno_py/xeno_py/xeno_inf_gpu.py` is a bit-exact
torch port of the 256-column block decoder so the decode itself can run on a
CUDA device.

## Split of work

| Step | Where |
|------|-------|
| Block structure (offsets + modes) | Host: one vectorised numpy step per block index, all rows in parallel |
| Bit unpacking, palette gathers, escape lanes, bf16 assembly | Device: batched torch ops over every block of the chunk |
| Matmul | Device |

Only one chunk of packed bytes plus its decoded block window lives on the
device at a time (`row_chunk` rows, 1024 by default). `row_offsets` are absolute
from the start of `w_cmp`, so the chunk is sliced with the row range and the
offsets rebased on it.

## Modes

All eight 256-block modes are implemented and verified: `0x00` (one exponent +
sign/mantissa), `0x01` (4-entry palette, 2-bit), `0x02` (16-entry palette,
4-bit + escapes), `0x03` (raw), `0x04` (3-entry palette, 2-bit + escapes),
`0x05` (sparse mask + values), `0x06` (1-byte base + 4-bit + escapes), `0x07`
(7-entry palette, 3-bit + escapes). Escape bytes are assigned in ascending lane
order, exactly as the C decoder consumes them; `exp` wraps modulo 256 for
`0x06`.

## Verification (this machine, CPU, no GPU)

`tests/test_xeno_inf_gpu.py` crafts one tensor per block mode (asserting the
planner really picks that mode), decodes with `decode_rows(..., "cpu")` and
compares **bit-for-bit** with `XenoInfLinear.rehydrate()` (the C decoder):

- 8/8 modes bit-exact;
- a sub-range (`rows 7..107`) bit-exact, checking the host parse when starting
  mid-matrix;
- `_forward_chunked` (5 chunks) matches the fused native path within the same
  1e-2 bf16 tolerance as `F.linear` (the matmul accumulates in a different
  order; the decoded weights themselves are bit-exact);
- `cols % 256 != 0` raises `NotImplementedError` (tail path is C-only).

`17 passed` together with the existing `tests/test_xeno_inf.py`.

## Limits

- GPU decode requires `in_features % 256 == 0`. Otherwise `_forward_chunked`
  falls back to the C decoder on the host (pinned staging + device matmul), as
  before. The sub-block/tail path is not ported.
- The block parse is a host numpy scan; it is cheap but not on the device.
- **Not verified here**: actual CUDA execution (no GPU on this machine). The T4
  notebook section 7 decodes the same matrix on the T4, asserts
  `torch.equal` against the C decode, and reports both decode times. Until that
  run, GPU speed is unmeasured; only correctness on CPU is proven.
