// bench_xeno.mjs - decode/convert benchmark: XENO v7 tiers vs raw BF16->F32.
// Run: node web/bench_xeno.mjs
import fs from 'fs';
import { decodeXV7 } from './xeno_decode.js';

const bf16 = fs.readFileSync('web/points.bf16');
const xv7 = fs.readFileSync('web/points.xv7');
const ab = xv7.buffer.slice(xv7.byteOffset, xv7.byteOffset + xv7.byteLength);
const n = bf16.length / 2;

// ground truth: exact bf16 -> f32 (bulk, the way you would really do it)
function bf16ToF32(buf) {
  const u16 = new Uint16Array(buf.buffer, buf.byteOffset, n);
  const u32 = new Uint32Array(n);
  for (let i = 0; i < n; i++) u32[i] = u16[i] << 16;
  return new Float32Array(u32.buffer);
}
const truth = bf16ToF32(bf16);

const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
// CPU time, not wall time: stable even when other processes load the machine.
// Windows CPU accounting is coarse (~16 ms), so time a batch and divide.
function time(fn, reps = 7, batch = 50) {
  fn(); fn(); // warm-up
  const t = [];
  for (let i = 0; i < reps; i++) {
    const a = process.cpuUsage();
    for (let k = 0; k < batch; k++) fn();
    const d = process.cpuUsage(a);
    t.push((d.user + d.system) / 1000 / batch);
  }
  return median(t);
}
function cos(a, b) { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / Math.sqrt(na * nb); }
function maxErr(a, b) { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; }
function exact(a, b) { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; }

const rows = [];
// warm every path first so the JIT is hot for all of them, not just the last tier
bf16ToF32(bf16);
for (const t of ['T0', 'T1', 'T2']) decodeXV7(ab, t);

// without XENO: read raw BF16, convert every weight to F32
rows.push(['raw BF16 -> F32', bf16.length, time(() => bf16ToF32(bf16)), 'exact']);

for (const tier of ['T0', 'T1', 'T2']) {
  const out = decodeXV7(ab, tier);
  const ms = time(() => decodeXV7(ab, tier));
  const q = exact(out, truth) ? 'exact' : `cos ${cos(out, truth).toFixed(5)} maxErr ${maxErr(out, truth).toExponential(2)}`;
  rows.push([`XENO ${tier}`, xv7.length, ms, q]);
}

// reuse the output buffer across decodes: what a renderer does between frames
const reuse = new Float32Array(n);
for (const tier of ['T0', 'T1', 'T2']) {
  decodeXV7(ab, tier, reuse);
  const ms = time(() => decodeXV7(ab, tier, reuse));
  rows.push([`XENO ${tier} +reuse`, xv7.length, ms, 'same']);
}

const bytes = (b) => (b / 1024).toFixed(0) + ' KiB';
console.log(`point cloud: ${n} weights (${n / 3} points x vec3)\n`);
console.log('path'.padEnd(18), 'disk'.padStart(9), 'decode'.padStart(9), 'MiB/s'.padStart(9), 'quality');
for (const [name, sz, ms, q] of rows) {
  console.log(name.padEnd(18), bytes(sz).padStart(9), (ms.toFixed(2) + ' ms').padStart(9),
    ((n * 4 / 1048576) / (ms / 1000)).toFixed(0).padStart(9), q);
}
const t2 = rows.find(r => r[0] === 'XENO T2')[2], raw = rows[0][2];
console.log(`\nT2 vs raw convert: ${(raw / t2).toFixed(2)}x  |  disk: ${bytes(xv7.length)} vs ${bytes(bf16.length)} (${(100 * xv7.length / bf16.length).toFixed(1)}%) vs ${bytes(n * 4)} F32 (${(100 * xv7.length / (n * 4)).toFixed(1)}%)`);
