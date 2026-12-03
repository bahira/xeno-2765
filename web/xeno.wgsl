// xeno.wgsl — WebGPU compute decoder for XENO v7 BF16 (mirror of xeno_v7_dec_blk).
// src: u32 words of the XV7 payload with the 20-byte container header stripped:
//      words [0, 2*nBlocks) = offset table as (lo,hi) u32 pairs, then raw block bytes.
// dst: u32 words, 2 bf16 weights each; block b at words [b*8192, (b+1)*8192).
// Three kernels, barrier between each:
//   A decodeMain : 1 thread = 1 output word. 32 workgroups(256) per block. Code-15
//                  lanes get exp=0 placeholder (encoder guarantees an exception entry).
//   B excScatter : 1 thread = 1 exception pair. Writes each exception's bf16 to
//                  excVal[element] and marks hasExc[element] (atomics for the bitmap).
//                  Pair = entries (2k,2k+1); encoder emits indices ascending.
//   C excMerge   : 1 thread = 1 output word. If hasExc for e0/e1, overwrite that lane
//                  from excVal. Single writer per word -> no race anywhere.

const BLK: u32 = 16384u;
const HDR: u32 = 28u;
const SM: u32 = HDR + BLK / 2u; // 8220

struct Cfg { nBlocks: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read>        src    : array<u32>;
@group(0) @binding(1) var<storage, read_write>  dst    : array<u32>;
@group(0) @binding(2) var<storage, read_write>  excVal : array<u32>;     // per element, bf16 bits
@group(0) @binding(3) var<storage, read_write>  hasExc : array<u32>; // 1 per element, written by unique threads
@group(0) @binding(4) var<uniform>              cfg    : Cfg;

fn byte(addr: u32) -> u32 { // addr: byte offset in the stripped buffer (u32 LE view)
    return (src[addr >> 2u] >> ((addr & 3u) * 8u)) & 0xFFu;
}
fn blockBase(b: u32) -> u32 { // assumes blob < 4 GiB (hi offset word is 0 in practice)
    return cfg.nBlocks * 8u + src[b * 2u] + src[b * 2u + 1u] * 65536u * 65536u;
}
fn u32at(addr: u32) -> u32 {
    return byte(addr) | (byte(addr + 1u) << 8u) | (byte(addr + 2u) << 16u) | (byte(addr + 3u) << 24u);
}
fn bf16from(exp: u32, smByte: u32) -> u32 {
    return ((smByte & 0x80u) << 8u) | (exp << 7u) | (smByte & 0x7Fu);
}

@compute @workgroup_size(256)
fn decodeMain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x / 8192u;
    if (block >= cfg.nBlocks) { return; }
    let inBlk = gid.x % 8192u;              // output word index in block
    let base = blockBase(block);
    var acc = 0u;
    for (var j: u32 = 0u; j < 2u; j = j + 1u) {
        let e = inBlk * 2u + j;             // element index in block
        let nb = byte(base + HDR + (e >> 5u) * 16u + (e & 15u));
        let code = select(nb & 15u, nb >> 4u, (e & 31u) >= 16u);
        let exp = select(byte(base + code), 0u, code >= 15u);
        let sm = byte(base + SM + e);
        acc = acc | (bf16from(exp, sm) << (16u * j));
    }
    dst[block * 8192u + inBlk] = acc;
}

@compute @workgroup_size(256)
fn excScatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x / 8192u;
    if (block >= cfg.nBlocks) { return; }
    let k = gid.x % 8192u;                  // pair index candidate; 8192 >= max pairs
    let base = blockBase(block);
    let nExc = u32at(base + 16u);
    if (k * 2u >= nExc) { return; }
    let eBase = base + u32at(base + 20u);   // exception records: (idx u16, exp u8) *3
    let elemBase = block * BLK;
    let a = eBase + k * 6u;
    let i0 = byte(a) | (byte(a + 1u) << 8u);
    excVal[elemBase + i0] = bf16from(byte(a + 2u), byte(base + SM + i0));
    hasExc[elemBase + i0] = 1u;
    if (k * 2u + 1u < nExc) {
        let c = a + 3u;
        let i1 = byte(c) | (byte(c + 1u) << 8u);
        excVal[elemBase + i1] = bf16from(byte(c + 2u), byte(base + SM + i1));
        hasExc[elemBase + i1] = 1u;
    }
}

@compute @workgroup_size(256)
fn excMerge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x / 8192u;
    if (block >= cfg.nBlocks) { return; }
    let inBlk = gid.x % 8192u;
    let w = block * 8192u + inBlk;
    let e0 = inBlk * 2u;
    let elemBase = block * BLK;
    var acc = dst[w];
    if (hasExc[elemBase + e0] != 0u) {
        acc = (acc & 0xFFFF0000u) | excVal[elemBase + e0];      // e0 = low half
    }
    if (hasExc[elemBase + e0 + 1u] != 0u) {
        acc = (acc & 0xFFFFu) | (excVal[elemBase + e0 + 1u] << 16u);
    }
    dst[w] = acc;
}
