// xeno_points.js - Three.js point-cloud viewer for XV7 (v7 BF16), progressive T0/T1/T2.
// Serves as the render side of the XENO web path; bench tiers vs raw BF16 in the panel.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { decodeXV7 } from './xeno_decode.js';

const URL_XV7 = './points.xv7';
const URL_BF16 = './points.bf16';
const TIERS = ['T0', 'T1', 'T2'];

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0e14);
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.01, 100);
camera.position.set(0, 1.5, 8);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.GridHelper(10, 10, 0x1f2937, 0x1f2937));

const stats = document.getElementById('stats');
const tiersEl = document.getElementById('tiers');
let container, rawBf16, points, tier = 'T2', decodeMs = 0, outBuf = null;

// native path (no XENO): BF16 -> F32 in bulk, the cheapest possible conversion
function rawConvert(buf) {
  const u16 = new Uint16Array(buf), u32 = new Uint32Array(u16.length);
  for (let i = 0; i < u16.length; i++) u32[i] = u16[i] << 16;
  return new Float32Array(u32.buffer);
}

// colors by direction so the shape reads without lighting
function colorsFor(pos) {
  const n = pos.length / 3, c = new Float32Array(pos.length);
  for (let i = 0; i < n; i++) {
    const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    const l = Math.hypot(x, y, z) || 1;
    c[3 * i] = 0.5 + 0.5 * x / l;
    c[3 * i + 1] = 0.5 + 0.5 * y / l;
    c[3 * i + 2] = 0.5 + 0.5 * z / l;
  }
  return c;
}

function show(t) {
  tier = t;
  const a = performance.now();
  const w = decodeXV7(container, t, outBuf);
  outBuf = w;
  decodeMs = performance.now() - a;
  const pos = w.subarray(0, w.length - (w.length % 3));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colorsFor(pos), 3));
  if (points) { points.geometry.dispose(); scene.remove(points); }
  points = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.012, vertexColors: true }));
  scene.add(points);
  [...tiersEl.querySelectorAll('button')].forEach(b => b.classList.toggle('on', b.textContent === t));
  updateStats();
}

function updateStats() {
  const weights = points.geometry.getAttribute('position').count * 3;
  stats.textContent = `tier ${tier}\ncontainer ${(container.byteLength / 1024).toFixed(0)} KiB\nweights ${weights}\ndecode ${decodeMs.toFixed(2)} ms\n${(weights * 4 / 1048576 / (decodeMs / 1000)).toFixed(0)} MiB/s out\nfps ${fps ? fps.toFixed(0) : '…'}`;
}

for (const t of TIERS) {
  const b = document.createElement('button');
  b.textContent = t;
  b.onclick = () => show(t);
  tiersEl.appendChild(b);
}

document.getElementById('bench').onclick = () => {
  if (!container) return; // page still loading
  const med = a => [...a].sort((x, y) => x - y)[a.length >> 1];
  const n = rawBf16 ? rawBf16.byteLength / 2 : 0;
  const mibs = ms => n ? ((n * 4 / 1048576) / (ms / 1000)).toFixed(0) : '?';
  const lines = [];
  if (rawBf16) rawConvert(rawBf16);
  for (const t of TIERS) decodeXV7(container, t); // warm every path, fair JIT
  if (rawBf16) {
    const runs = [];
    for (let i = 0; i < 7; i++) { const a = performance.now(); rawConvert(rawBf16); runs.push(performance.now() - a); }
    const ms = med(runs);
    lines.push(`raw   ${ms.toFixed(2)} ms  ${mibs(ms)} MiB/s`);
  }
  const buf = new Float32Array(outBuf.length); // reused across runs: no GC in the measurement
  for (const t of TIERS) {
    decodeXV7(container, t, buf);
    const runs = [];
    for (let i = 0; i < 7; i++) { const a = performance.now(); decodeXV7(container, t, buf); runs.push(performance.now() - a); }
    const ms = med(runs);
    lines.push(`${t}   ${ms.toFixed(2)} ms  ${mibs(ms)} MiB/s`);
  }
  stats.textContent = lines.join('\n') + `\ndisk xv7 ${(container.byteLength / 1024).toFixed(0)} KiB` + (rawBf16 ? ` / bf16 ${(rawBf16.byteLength / 1024).toFixed(0)} KiB` : '');
};

Promise.all([
  fetch(URL_XV7).then(r => r.arrayBuffer()),
  fetch(URL_BF16).then(r => r.arrayBuffer()).catch(() => null),
]).then(([xv7, bf16]) => {
  container = xv7; rawBf16 = bf16;
  show('T2');
}).catch(e => { stats.textContent = 'load failed: ' + e.message; });

let fps = 0, last = performance.now(), frames = 0;
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  frames++;
  const now = performance.now();
  if (now - last > 1000) { fps = frames * 1000 / (now - last); frames = 0; last = now; if (stats.textContent.startsWith('tier')) updateStats(); }
});

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
