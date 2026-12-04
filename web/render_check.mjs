// render_check.mjs - headless proof that the render path works without a browser:
// decode points.xv7, project every point with the same math as the Canvas2D viewer,
// rasterize to ASCII. Run: node web/render_check.mjs
import fs from 'fs';
import { decodeXV7 } from './xeno_decode.js';

const xv7 = fs.readFileSync('web/points.xv7');
const ab = xv7.buffer.slice(xv7.byteOffset, xv7.byteOffset + xv7.byteLength);
const w = decodeXV7(ab, 'T2');
const pos = w.subarray(0, w.length - (w.length % 3));

// same projection as xeno_points_2d.html
const angle = 0.7, ca = Math.cos(angle), sa = Math.sin(angle), cb = Math.cos(0.5), sb = Math.sin(0.5);
let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
const pts = [];
for (let i = 0; i < pos.length; i += 3) {
  const x = pos[i], y = pos[i + 1], z = pos[i + 2];
  const x1 = x * ca - z * sa, z1 = x * sa + z * ca;
  const y1 = y * cb - z1 * sb, z2 = y * sb + z1 * cb;
  const d = 6 / (6 + z2), px = x1 * d, py = y1 * d;
  minX = Math.min(minX, px); maxX = Math.max(maxX, px);
  minY = Math.min(minY, py); maxY = Math.max(maxY, py);
  pts.push([px, py]);
}

const W = 64, H = 30, grid = Array.from({ length: H }, () => new Array(W).fill(0));
for (const [px, py] of pts) {
  const gx = Math.min(W - 1, Math.max(0, Math.round((px - minX) / (maxX - minX) * (W - 1))));
  const gy = Math.min(H - 1, Math.max(0, Math.round((py - minY) / (maxY - minY) * (H - 1))));
  grid[H - 1 - gy][gx]++;
}
const max = Math.max(...grid.flat());
const ramp = ' .:-=+*#%@';
const ascii = grid.map(row => row.map(c => ramp[Math.min(ramp.length - 1, Math.ceil(c / max * (ramp.length - 1)))]).join('')).join('\n');
const filled = grid.flat().filter(c => c > 0).length;

console.log(`points=${pts.length / 1} bbox x[${minX.toFixed(2)},${maxX.toFixed(2)}] y[${minY.toFixed(2)},${maxY.toFixed(2)}]`);
console.log(`raster ${W}x${H}: ${filled}/${W * H} cells non-empty`);
console.log(ascii);
if (filled < 0.1 * W * H) { console.error('render check FAILED: too few cells'); process.exit(1); }
console.log('render check: PASS');
