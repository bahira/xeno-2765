// gen_points.mjs - build a real point cloud (torus knot) as BF16, pack it to XV7.
// Writes web/points.bf16 (raw) and web/points.xv7 (XENO v7) via bin/xeno.exe p.
import fs from 'fs';
import { execSync } from 'child_process';

const PTS = 131072;                       // * 3 weights = 393216 BF16 values
const out = Buffer.alloc(PTS * 3 * 2);

function f32ToBf16(x) {
  const ab = new ArrayBuffer(4), u = new Uint32Array(ab), f = new Float32Array(ab);
  f[0] = x;
  const b = u[0];
  const r = (b + 0x7fff + ((b >> 16) & 1)) >>> 16; // round to nearest even
  return r & 0xffff;
}

let k = 0;
for (let i = 0; i < PTS; i++) {
  const t = (i / PTS) * Math.PI * 2;
  // torus knot (p=2, q=3): a 3D curve with a dense, uneven shape
  const p = 2, q = 3, r = 1.6 + Math.cos(q * t);
  const x = r * Math.cos(p * t);
  const y = r * Math.sin(p * t);
  const z = Math.sin(q * t) * 1.2;
  for (const v of [x, y, z]) out.writeUInt16LE(f32ToBf16(v), (k++) * 2);
}

fs.writeFileSync('web/points.bf16', out);
execSync('.\\bin\\xeno.exe p web/points.bf16 web/points.xv7', { stdio: 'inherit' });
const raw = out.length, comp = fs.statSync('web/points.xv7').size;
console.log(`points=${PTS} weights=${PTS * 3} raw_bf16=${raw} xv7=${comp} (${(100 * comp / raw).toFixed(2)}%)`);
