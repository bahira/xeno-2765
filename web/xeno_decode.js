// xeno_decode.js - dependency-free XENO v7 BF16 block decoder (mirror of xeno_v7_dec_blk).
// Progressive tiers: 'T0' exponents-only preview, 'T1' skip exceptions, 'T2' bit-exact.
export const BLK = 16384;

const EXP = new Uint32Array(16); // per-block: code -> exponent bits already placed in F32

export function decodeBlock(u8, o, out, wStart, count, tier = 'T2') {
  // header: 16 lut bytes, nExc u32, excOff u32 = 28 bytes, then nibbles, then mantissas
  const nib = o + 28, sm = nib + BLK / 2;
  for (let c = 0; c < 16; c++) EXP[c] = c < 15 ? u8[o + c] << 23 : 0; // BF16 exp -> F32 bits 30..23
  const nExc = u8[o + 16] | (u8[o + 17] << 8) | (u8[o + 18] << 16) | (u8[o + 19] << 24);
  const excOff = u8[o + 20] | (u8[o + 21] << 8) | (u8[o + 22] << 16) | (u8[o + 23] << 24);

  // one 16-byte nibble byte covers 32 weights: low nibble = elem r, high = elem r+16.
  // write F32 bits straight into the u32 view: no float conversion per element.
  let i = 0, g = 0;
  for (; i + 32 <= count; i += 32, g++) {
    const nb = nib + (g << 4), mb = sm + i, w = wStart + i;
    for (let r = 0; r < 16; r++) {
      const byte = u8[nb + r];
      const ml = u8[mb + r], mh = u8[mb + r + 16];
      out[w + r] = EXP[byte & 15] | ((ml & 0x80) << 24) | ((ml & 0x7f) << 16);
      out[w + r + 16] = EXP[byte >> 4] | ((mh & 0x80) << 24) | ((mh & 0x7f) << 16);
    }
  }
  if (i < count) { // tail of the last block
    const nb = nib + (g << 4), mb = sm + i;
    const lim = count - i < 16 ? count - i : 16;
    for (let r = 0; r < lim; r++) {
      const byte = u8[nb + r];
      const ml = u8[mb + r];
      out[wStart + i + r] = EXP[byte & 15] | ((ml & 0x80) << 24) | ((ml & 0x7f) << 16);
      const j = r + 16;
      if (j < count - i) { const mh = u8[mb + j]; out[wStart + i + j] = EXP[byte >> 4] | ((mh & 0x80) << 24) | ((mh & 0x7f) << 16); }
    }
  }
  if (tier !== 'T0' && nExc > 0) {
    const e0 = o + excOff;
    for (let k = 0; k < nExc; k++) {
      const e = e0 + k * 3;
      const idx = u8[e] | (u8[e + 1] << 8);
      if (idx >= count) continue; // pad tail of last block
      const me = u8[sm + idx];
      out[wStart + idx] = ((me & 0x80) << 24) | (u8[e + 2] << 23) | ((me & 0x7f) << 16);
    }
  }
}

// out (optional Float32Array) lets a caller reuse the buffer across decodes (no GC).
export function decodeXV7(buffer, tier = 'T2', out = null) {
  const v = new DataView(buffer);
  if (v.getUint8(0) !== 0x58 || v.getUint8(1) !== 0x56 || v.getUint8(2) !== 0x37 || v.getUint8(3) !== 0x21)
    throw new Error('xeno_decode: not an XV7 container (magic XV7!)');
  const nWeights = Number(v.getBigUint64(8, true));
  const nBlk = v.getUint32(16, true);
  const u8 = new Uint8Array(buffer);
  const offAt = i => Number(v.getBigUint64(20 + i * 8, true));
  const data0 = 20 + nBlk * 8;
  const f32 = out || new Float32Array(nWeights);
  const u32 = new Uint32Array(f32.buffer, f32.byteOffset, nWeights);
  for (let b = 0; b < nBlk; b++) {
    const count = Math.min(BLK, nWeights - b * BLK);
    decodeBlock(u8, data0 + offAt(b), u32, b * BLK, count, tier);
  }
  return f32;
}
