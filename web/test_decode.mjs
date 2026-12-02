// Node test: JS decoder vs C-generated XV7 (bin/xeno p) — T2 bit-exact, T1 cosine, T0 smoke.
import fs from 'fs';
import { decodeXV7 } from './xeno_decode.js';
import { execSync } from 'child_process';

const N = 16384 * 5;
// build the same uint16 le file the C tests use
const buf = Buffer.alloc(N * 2);
for (let i = 0; i < N; i++) { const v = ((118 + (i % 14)) << 7) | (i & 127); buf[2 * i] = v & 255; buf[2 * i + 1] = v >> 8; }
fs.writeFileSync('t.js.bf16', buf);
execSync('.\\bin\\xeno.exe p t.js.bf16 t.js.xv7');
const raw = new Uint16Array(fs.readFileSync('t.js.bf16').buffer, 0, N);
const container = fs.readFileSync('t.js.xv7');
const ab = container.buffer.slice(container.byteOffset, container.byteOffset + container.byteLength);

const t2 = decodeXV7(ab, 'T2');
const conv = new Float32Array(N); // exact bf16->f32 of the raw patterns
{
  const u32 = new Uint32Array(N);
  for (let i = 0; i < N; i++) u32[i] = raw[i] << 16;
  conv.set(new Float32Array(u32.buffer));
}
let exact = true;
for (let i = 0; i < N; i++) if (t2[i] !== conv[i]) { exact = false; break; }
console.log('T2 bit-exact vs C:', exact);

const cos = (a, b) => { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / Math.sqrt(na * nb); };
const t1 = decodeXV7(ab, 'T1');
console.log('T1 cosine vs truth:', cos(t1, conv).toFixed(5));
const t0 = decodeXV7(ab, 'T0');
console.log('T0 finite everywhere:', t0.every(Number.isFinite));
console.log('sizes: raw', 2 * N, 'xv7', container.length, `(${(100 * container.length / (2 * N)).toFixed(2)}%)`);
fs.unlinkSync('t.js.bf16'); fs.unlinkSync('t.js.xv7');
if (!exact) process.exit(1);
console.log('XenoLoader JS decode: PASS');
