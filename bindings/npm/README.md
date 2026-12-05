# xenocodec (npm)

**Lossless BF16 weight compression for Node.js.** Native N-API addon for the
XENO codec: entropy-coded exponent stream, ~66% of raw size on weight-like data,
bit-exact roundtrip.

```js
const { compress, decompress } = require('xenocodec');

const w = new Uint16Array(bf16Weights);          // BF16 values as uint16
const { payload, offsets } = compress(w);        // Buffers
const back = decompress(payload, offsets, w.length);  // Buffer of w.length * 2 bytes
```

`payload` and `offsets` are opaque; keep both. `n` is the number of BF16 values
(it is also returned by `compress`).

## What it does

Each 16384-weight block is encoded three ways and the smallest wins:

- **v7** - fixed 4-bit exponent codes (fast, ~75% of raw).
- **v7e** - the 16-symbol exponent code stream range-coded with a per-block
  model (~66% on gaussian weights, close to the 65.38% BF16 Shannon bound).
- **raw** - stored as-is, so incompressible input never expands.

Roundtrip is `memcmp == 0` on the uint16 BF16 payload. `compress` works on
`Uint16Array` or `Buffer` (little-endian uint16); `decompress` returns a `Buffer`.

Measured on a 2-core i7-7660U: gaussian weights 66.17%, uniform random BF16
100.05%, decode ~0.47 GB/s for the entropy path (v7 alone decodes at ~3.8 GB/s).

## Install

`npm install xenocodec`

- Windows x64: ships a prebuilt addon (N-API, node >= 18).
- Other platforms: builds from source with `node-gyp` - you need a C compiler
  (gcc/clang) and Python.

## API

| Function | Arguments | Returns |
|---|---|---|
| `compress(w)` | `Uint16Array` or `Buffer` | `{ payload: Buffer, offsets: Buffer, n: number }` |
| `decompress(payload, offsets, n)` | Buffers + count | `Buffer` (`n * 2` bytes) |

## License

MIT.
