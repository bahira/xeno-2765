# GPU-ready XENO BF16 codec (`scripts/xeno_gpu_codec.py`)

The v7 block codec (`core/xeno_cross.h`) reimplemented in torch tensor ops, so the
same `compress` / `decompress` run on CUDA or CPU.

Format per 16 384-element block: `lut16[16] | u32 n_exc | u32 exc_off | u32 total`,
then the nibble plane (exponent code, 15 = exception), the sign/mantissa plane and
the exception list `[u16 idx][u8 exp]`. Everything is per element except the
exception list, so it vectorises; there is no sequential bitstream (unlike the
range-coded v7e modes).

## Verified locally (CPU, 65 536 elements, random bf16 words)
- `torch decode == C decode` : **True**
- `torch roundtrip exact` : **True**
- sizes identical to the C encoder: **282 079 B** both
- `C decodes torch payload` : **True** (interop both directions)
- `_best` container (8-byte mode prefix) decodes the torch v7 blocks : **True**

Timings are not quoted: this machine is heavily loaded and repeated runs varied
from 14 ms to 325 ms for the same operation.

## Honest limits
- Only the plain v7 block is implemented; the entropy-coded modes (v7e, v7e4) are
  sequential range coders and are not ported. The `_best` container reads torch
  blocks because mode 0 is v7.
- Correctness on CUDA is not verified here (no GPU); the code uses only portable
  tensor ops, and the notebook re-checks the roundtrip on the GPU.
- Compression ratio is the C codec's ratio (same format, same LUT choice).
