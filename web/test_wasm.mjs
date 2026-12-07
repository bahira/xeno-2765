// Verify every decoded bit against both the existing JS decoder and the BF16 fixture.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { decodeXV7 } from './xeno_decode.js';
const buf = fs.readFileSync(new URL('./points.xv7', import.meta.url));
const reference = fs.readFileSync(new URL('./points.bf16', import.meta.url));
const { instance } = await WebAssembly.instantiate(fs.readFileSync(new URL('./xeno_wasm.wasm', import.meta.url)));
const {memory, __heap_base, decode_xv7, dot_xv7} = instance.exports;
const n = reference.length / 2, input = __heap_base.value, output = (input + buf.length + 15) & ~15;
const needed = output + n * 4; if (needed > memory.buffer.byteLength) memory.grow(Math.ceil((needed - memory.buffer.byteLength) / 65536));
new Uint8Array(memory.buffer, input, buf.length).set(buf);
for (const tier of ['T0', 'T1', 'T2']) {
  assert.equal(decode_xv7(input, buf.length, output, n, tier === 'T0' ? 0 : 1), n);
  const actual = new Uint32Array(memory.buffer, output, n);
  const arrayBuffer = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const js = decodeXV7(arrayBuffer, tier); const expected = new Uint32Array(js.buffer);
  let diff = 0;
  for (let i = 0; i < n; i++) {
    assert.equal(actual[i], expected[i], `${tier}: JS mismatch at ${i}`);
    if (actual[i] !== reference.readUInt16LE(i * 2) * 65536) diff++;
  }
  if (tier !== 'T0') assert.equal(diff, 0, `${tier} differs from reference`);
  console.log(`${tier}: WASM == JS across ${n} values; ${diff} BF16 reference differences`);
}
const fused = dot_xv7(input, buf.length);
let baseline = 0;
const bits = new ArrayBuffer(4), bitsU32 = new Uint32Array(bits), bitsF32 = new Float32Array(bits);
for (let i = 0; i < n; i++) { bitsU32[0] = reference.readUInt16LE(i * 2) * 65536; baseline += bitsF32[0] * ((i % 17) - 8) / 8; }
assert.ok(Math.abs(fused - baseline) <= 1e-9 * Math.max(1, Math.abs(baseline)), `fused ${fused} vs ${baseline}`);
assert.ok(Number.isNaN(dot_xv7(input, 19)));
console.log(`Fused dot product matches reference: ${fused}, delta ${Math.abs(fused-baseline)}`);
assert.ok(decode_xv7(input, 19, output, n, 2) < 0, 'truncated header must fail');
assert.ok(decode_xv7(input, buf.length, output, n - 1, 2) < 0, 'small output must fail');
assert.ok(decode_xv7(input, buf.length - 1, output, n, 2) < 0, 'truncated block must fail');
console.log('WASM validation: PASS');
