// xeno_decode.js — dependency-free XENO v7 BF16 block decoder (mirror of xeno_v7_dec_blk).
// Progressive tiers: 'T0' exponents-only preview, 'T1' skip exceptions, 'T2' bit-exact.
export const BLK = 16384;

const f32BufB = new ArrayBuffer(4), f32Buf = { u32: new Uint32Array(f32BufB), f32: new Float32Array(f32BufB) };
function bitsToF32(bits) { f32Buf.u32[0] = bits << 16; return f32Buf.f32[0]; }

export function decodeBlock(u8, o, out, wStart, count, tier = 'T2') {
  const lut = u8.subarray(o, o + 16);
  const nib = o + 28, sm = nib + BLK / 2; // hdr packed = 16 lut + 3x u32 = 28
  const nExc = u8[o + 16] | (u8[o + 17] << 8) | (u8[o + 18] << 16) | (u8[o + 19] << 24);
  const excOff = u8[o + 20] | (u8[o + 21] << 8) | (u8[o + 22] << 16) | (u8[o + 23] << 24);
  for (let i = 0; i < count; i++) {
    // encoder layout (verified vs C): byte m of each 32-elem group = elem m lo, elem m+16 hi
    const g = i >> 5, r = i & 31;
    const byte = u8[nib + g * 16 + (r & 15)];
    const code = (r & 16) ? (byte >> 4) : (byte & 15);
    const exp = code < 15 ? lut[code] : 0; // code 15 always has an exception entry (T2 fixes below)
    const m = u8[sm + i];
    out[wStart + i] = bitsToF32(((m & 0x80) << 8) | (exp << 7) | (m & 0x7F));
  }
  if (tier !== 'T0' && nExc > 0) {
    const e0 = o + excOff;
    for (let k = 0; k < nExc; k++) {
      const e = e0 + k * 3;
      const idx = u8[e] | (u8[e + 1] << 8);
      if (idx >= count) continue; // pad tail of last block
      const m = u8[sm + idx];
      out[wStart + idx] = bitsToF32(((m & 0x80) << 8) | (u8[e + 2] << 7) | (m & 0x7F));
    }
  } else if (tier === 'T0') {
    for (let i = 0; i < count; i++) out[wStart + i] = Math.fround(out[wStart + i]); // no-op keepaway
  }
}

export function decodeXV7(buffer, tier = 'T2') {
  const v = new DataView(buffer);
    if (v.getUint8(0) !== 0x58 || v.getUint8(1) !== 0x56 || v.getUint8(2) !== 0x37 || v.getUint8(3) !== 0x21)
      throw new Error('xeno_decode: not an XV7 container (magic XV7!)');
  const nWeights = Number(v.getBigUint64(8, true));
  const nBlk = v.getUint32(16, true);
  const u8 = new Uint8Array(buffer);
  const offAt = i => Number(v.getBigUint64(20 + i * 8, true));
  const data0 = 20 + nBlk * 8;
  const out = new Float32Array(nWeights);
  for (let b = 0; b < nBlk; b++) {
    const count = Math.min(BLK, nWeights - b * BLK);
    decodeBlock(u8, data0 + offAt(b), out, b * BLK, count, tier);
  }
  return out;
}
