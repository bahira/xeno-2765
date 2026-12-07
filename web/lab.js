const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const buttons = [...document.querySelectorAll('.tier')];
let wasm, memory, inputPtr, outputPtr, count, inputLength, raw, positions, tier = 'T2';
let dirty = true;
let angle = 0.35, tilt = 0.35, spinning = !matchMedia('(prefers-reduced-motion: reduce)').matches, dragging = false, lastX = 0, lastY = 0, width = 0, height = 0, pixelRatio = 1;
const format = n => new Intl.NumberFormat('fr-FR').format(n);

async function fetchBytes(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} : HTTP ${response.status}`);
  return response.arrayBuffer();
}
function decode(t) {
  const start = performance.now();
  const result = wasm.decode_xv7(inputPtr, inputLength, outputPtr, count, t === 'T0' ? 0 : 1);
  const elapsed = performance.now() - start;
  if (result !== count) throw new Error(`Conteneur XV7 invalide (code ${result}).`);
  return elapsed;
}
function setTier(t) {
  try {
    tier = t; dirty = true;
    const ms = decode(t);
    positions = new Float32Array(memory.buffer, outputPtr, count);
    const bits = new Uint32Array(memory.buffer, outputPtr, count);
    let differences = 0;
    for (let i = 0; i < count; i++) if (bits[i] !== raw.getUint16(i * 2, true) * 65536) differences++;
    $('time').textContent = ms.toFixed(2); $('current-tier').textContent = t;
    $('verification').textContent = differences === 0 ? 'BIT-EXACT' : `${format(differences)} écarts`;
    $('verification').style.color = differences === 0 ? 'var(--lime)' : 'var(--orange)';
    $('verify-detail').textContent = differences === 0 ? 'Identique à la référence BF16' : `Sur ${format(count)} valeurs BF16`;
    buttons.forEach(b => { const active = b.dataset.tier === t; b.classList.toggle('selected', active); b.setAttribute('aria-pressed', String(active)); });
  } catch (error) { reportError(error); throw error; }
}
function reportError(error) {
  $('status').textContent = 'ERREUR'; $('status').style.color = '#ff9a68';
  $('loading').hidden = false; $('loading').textContent = `Impossible de charger la démo : ${error.message}`;
  console.error(error);
}
function resize() {
  dirty = true;
  const r = canvas.getBoundingClientRect(); pixelRatio = Math.min(devicePixelRatio || 1, 2);
  width = r.width; height = r.height; canvas.width = Math.round(width * pixelRatio); canvas.height = Math.round(height * pixelRatio);
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
}
function frame() {
  if (!spinning && !dragging && !dirty) { requestAnimationFrame(frame); return; }
  dirty = false;
  ctx.clearRect(0, 0, width, height);
  if (positions) {
    const ca = Math.cos(angle), sa = Math.sin(angle), cb = Math.cos(tilt), sb = Math.sin(tilt);
    const scale = Math.min(width, height) * 0.17, cx = width / 2, cy = height / 2;
    // Sample evenly for an interactive canvas; metrics always cover the full dataset.
    for (let i = 0; i < positions.length; i += 12) {
      const x = positions[i], y = positions[i + 1], z = positions[i + 2];
      if (!Number.isFinite(x + y + z)) continue;
      const x1 = x * ca - z * sa, z1 = x * sa + z * ca;
      const y1 = y * cb - z1 * sb, z2 = y * sb + z1 * cb;
      const d = 6 / (6 + z2), px = cx + x1 * scale * d, py = cy + y1 * scale * d;
      const hue = 185 + (z + 2.5) * 19 + (x + 2) * 7;
      ctx.fillStyle = `hsla(${hue}, 85%, ${Math.max(48, Math.min(77, 60 + z2 * 5))}%, .68)`;
      const size = Math.max(0.7, 1.3 * d); ctx.fillRect(px, py, size, size);
    }
  }
  if (spinning && !dragging) angle += 0.003;
  requestAnimationFrame(frame);
}
canvas.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') angle -= 0.15; else if (e.key === 'ArrowRight') angle += 0.15; else if (e.key === 'ArrowUp') tilt = Math.max(-1.4, tilt - 0.15); else if (e.key === 'ArrowDown') tilt = Math.min(1.4, tilt + 0.15); else return; dirty = true; e.preventDefault(); });
if (!spinning) { $('motion').textContent = '▶'; $('motion').setAttribute('aria-label', "Reprendre l'animation"); }
canvas.addEventListener('pointerdown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => { if (!dragging) return; angle += (e.clientX - lastX) * 0.009; tilt = Math.max(-1.4, Math.min(1.4, tilt + (e.clientY - lastY) * 0.009)); lastX = e.clientX; lastY = e.clientY; dirty = true; });
canvas.addEventListener('pointerup', () => { dragging = false; });
canvas.addEventListener('pointercancel', () => { dragging = false; });
$('motion').addEventListener('click', e => { spinning = !spinning; e.currentTarget.textContent = spinning ? 'Ⅱ' : '▶'; e.currentTarget.setAttribute('aria-label', spinning ? "Mettre en pause l'animation" : "Reprendre l'animation"); });
buttons.forEach(b => b.addEventListener('click', () => { if (wasm) { try { setTier(b.dataset.tier); } catch (_) {} } }));
$('compute').addEventListener('click', () => {
  try {
    const start = performance.now();
    const fused = wasm.dot_xv7(inputPtr, inputLength);
    const elapsed = performance.now() - start;
    if (!Number.isFinite(fused)) throw new Error('Calcul fusionné invalide');
    // Independent reference: materialize T2 then compute the same input vector.
    decode('T2');
    const values = new Float32Array(memory.buffer, outputPtr, count);
    let baseline = 0;
    for (let i = 0; i < count; i++) baseline += values[i] * ((i % 17) - 8) / 8;
    const delta = Math.abs(fused - baseline);
    const valid = delta <= 1e-9 * Math.max(1, Math.abs(baseline));
    $('dot-result').textContent = fused.toFixed(8);
    $('dot-diff').textContent = delta.toExponential(2);
    $('dot-status').textContent = valid ? 'CONFORME ✓' : 'DIFFÉRENT';
    $('dot-status').style.color = valid ? 'var(--lime)' : 'var(--orange)';
    $('dot-caption').textContent = `Calcul fusionné : ${elapsed.toFixed(2)} ms · Vecteur déterministe · Comparaison à T2 avec tolérance numérique. Pas une inférence de modèle.`;
    $('compute').firstChild.textContent = 'Relancer le calcul ';
    setTier(tier);
  } catch (error) { reportError(error); }
});
$('benchmark').addEventListener('click', async () => {
  const btn = $('benchmark'); btn.disabled = true; btn.firstChild.textContent = 'Mesure en cours… ';
  await new Promise(r => setTimeout(r, 30));
  try {
    const results = {};
    for (const t of ['T0', 'T1', 'T2']) {
      decode(t); const times = []; for (let i = 0; i < 7; i++) times.push(decode(t));
      times.sort((a,b) => a-b); results[t] = times[3];
    }
    const max = Math.max(...Object.values(results), 0.001);
    for (const t of Object.keys(results)) { $(`bench-${t}`).textContent = `${results[t].toFixed(2)} ms`; $(`bar-${t}`).style.width = `${Math.max(2, results[t] / max * 100)}%`; }
    $('bench-caption').innerHTML = '<span class="small-dot"></span> TERMINÉ · PLUS COURT = PLUS RAPIDE';
    setTier(tier);
  } catch(error) { reportError(error); }
  btn.disabled = false; btn.firstChild.textContent = 'Relancer le benchmark ';
});
window.addEventListener('resize', resize); resize(); requestAnimationFrame(frame);
try {
  const [moduleBytes, compressed, reference] = await Promise.all([fetchBytes('./xeno_wasm.wasm'), fetchBytes('./points.xv7'), fetchBytes('./points.bf16')]);
  const instance = await WebAssembly.instantiate(moduleBytes); wasm = instance.instance.exports; memory = wasm.memory;
  const header = new DataView(compressed); if (compressed.byteLength < 20) throw new Error('En-tête incomplet');
  const n = header.getBigUint64(8, true); if (n > 10000000n || n === 0n || Number(n) * 2 !== reference.byteLength || Number(n) % 3) throw new Error('Dimensions de données invalides');
  count = Number(n); inputPtr = wasm.__heap_base.value; inputLength = compressed.byteLength;
  outputPtr = (inputPtr + inputLength + 15) & ~15;
  const required = outputPtr + count * 4; if (required > memory.buffer.byteLength) memory.grow(Math.ceil((required - memory.buffer.byteLength) / 65536));
  new Uint8Array(memory.buffer, inputPtr, inputLength).set(new Uint8Array(compressed)); raw = new DataView(reference);
  $('size').textContent = (inputLength / 1024).toFixed(0); $('points').textContent = format(count / 3);
  const ratio = inputLength / reference.byteLength * 100; $('ratio').textContent = `${ratio.toFixed(1)} % du BF16 brut`; $('ratio-bar').style.width = `${Math.min(100, ratio)}%`;
  setTier('T2'); $('loading').hidden = true; $('status').textContent = 'MOTEUR PRÊT'; $('benchmark').disabled = false; $('compute').disabled = false;
} catch (error) { reportError(error); }
