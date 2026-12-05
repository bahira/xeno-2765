'use strict';
const { compress, decompress } = require('./index.js');

// deterministic pseudo-random BF16 weights with a peaked exponent distribution
function gaussWeights(n) {
    const w = new Uint16Array(n);
    let s = 12345;
    const rnd = () => { s = (s * 1103515245 + 12345) >>> 0; return s / 4294967296; };
    for (let i = 0; i < n; i += 2) {
        const u1 = rnd() + 1e-9, u2 = rnd();
        const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * 0.02;
        const f = new Float32Array([g]); const u = new Uint32Array(f.buffer)[0];
        w[i] = (u + 0x7FFF + ((u >> 16) & 1)) >>> 16;
    }
    return w;
}

const n = 16384 * 16;
const w = gaussWeights(n);
const { payload, offsets } = compress(w);
const back = new Uint16Array(decompress(payload, offsets, n).buffer, 0, n);
let ok = true;
for (let i = 0; i < n; i++) if (w[i] !== back[i]) { ok = false; break; }
const ratio = (payload.length + offsets.length) / (n * 2);
console.log(`xenocodec npm: ${n} weights -> ${(ratio * 100).toFixed(2)}% (bit-exact: ${ok})`);
if (!ok) process.exit(1);

const noise = new Uint16Array(n);
for (let i = 0; i < n; i++) noise[i] = (Math.random() * 65536) | 0;
const nc = compress(noise);
const nback = new Uint16Array(decompress(nc.payload, nc.offsets, n).buffer, 0, n);
const nratio = (nc.payload.length + nc.offsets.length) / (n * 2);
let nok = true;
for (let i = 0; i < n; i++) if (noise[i] !== nback[i]) { nok = false; break; }
console.log(`xenocodec npm: random BF16 -> ${(nratio * 100).toFixed(2)}% (bit-exact: ${nok})`);
process.exit(nok ? 0 : 1);
