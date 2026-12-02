import numpy as np
import lzma
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. XENO-Neural-Git : Commit & Checkout Bit-Exact de Checkpoints AdamW
# ---------------------------------------------------------------------------
def to_bf16(arr):
    u = arr.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def phi_u32_vec(u):
    mag = (u & np.uint32(0x7FFFFFFF)).astype(np.int64)
    neg = (u & np.uint32(0x80000000)) != 0
    return np.where(neg, -mag - 1, mag).astype(np.int32)

def inv_phi_u32_vec(v):
    neg = v < 0
    return np.where(neg, np.uint32(0x80000000) | (-(v.astype(np.int64) + 1)).astype(np.uint32), v.astype(np.uint32))

def xeno_git_fp32_commit(base_f32, cur_f32):
    ub, uc = base_f32.view(np.uint32).ravel(), cur_f32.view(np.uint32).ravel()
    udiff = (phi_u32_vec(uc).astype(np.uint32) - phi_u32_vec(ub).astype(np.uint32)).astype(np.int32)
    s = udiff.astype(np.int64)
    zz = ((s << 1) ^ (s >> 31)).astype(np.uint32)
    comp_planes = [lzma.compress(((zz >> (8 * k)) & 0xFF).astype(np.uint8).tobytes()) for k in range(4)]
    # Vérification checkout bit-exact
    rec_zz = np.zeros_like(zz)
    for k, cp in enumerate(comp_planes):
        rec_zz |= (np.frombuffer(lzma.decompress(cp), dtype=np.uint8).astype(np.uint32) << (8 * k))
    rec_udiff = ((rec_zz >> 1) ^ (-(rec_zz & 1).astype(np.int32))).astype(np.uint32)
    rec_uc = inv_phi_u32_vec((phi_u32_vec(ub).astype(np.uint32) + rec_udiff).astype(np.int32))
    assert np.array_equal(uc, rec_uc)
    return sum(len(cp) for cp in comp_planes)

def xeno_git_bf16_commit(base_bf16, cur_bf16):
    xor = (base_bf16 ^ cur_bf16).ravel()
    c_hi = lzma.compress(((xor >> 8) & 0xFF).astype(np.uint8).tobytes())
    c_lo = lzma.compress((xor & 0xFF).astype(np.uint8).tobytes())
    r_xor = (np.frombuffer(lzma.decompress(c_hi), dtype=np.uint8).astype(np.uint16) << 8) | \
            np.frombuffer(lzma.decompress(c_lo), dtype=np.uint8).astype(np.uint16)
    assert np.array_equal(base_bf16.ravel() ^ r_xor, cur_bf16.ravel())
    return len(c_hi) + len(c_lo)

# ---------------------------------------------------------------------------
# 2. Kernel GPU Triton (32 voies par Warp, table LUT 8 Ko en Shared Memory)
# ---------------------------------------------------------------------------
TRITON_KERNEL_SRC = '''
import triton
import triton.language as tl

@triton.jit
def xeno_tans_decode_bf16_kernel(
    stream_ptr, lane_offs_ptr, hdrs_ptr, dec_table_ptr, sm_ptr, out_bf16_ptr,
    STEPS_PER_LANE: tl.constexpr, MEGA_TILE_DIV: tl.constexpr,
):
    tile_id = tl.program_id(0)
    mega_id = tile_id // MEGA_TILE_DIV
    lane = tl.arange(0, 32)
    hdr = tl.load(hdrs_ptr + tile_id * 32 + lane).to(tl.uint32)
    state = hdr & 0x7FF
    bpos = (hdr >> 11) & 7
    byte_off = tl.load(lane_offs_ptr + tile_id * 32 + lane)
    lut_base = dec_table_ptr + mega_id * 2048
    out_base = out_bf16_ptr + tile_id * (STEPS_PER_LANE * 32)
    sm_base  = sm_ptr + tile_id * (STEPS_PER_LANE * 32)
    for step in range(STEPS_PER_LANE):
        win = (tl.load(stream_ptr + byte_off).to(tl.uint32)
             | (tl.load(stream_ptr + byte_off + 1).to(tl.uint32) << 8)
             | (tl.load(stream_ptr + byte_off + 2).to(tl.uint32) << 16)
             | (tl.load(stream_ptr + byte_off + 3).to(tl.uint32) << 24))
        e = tl.load(lut_base + state)
        exp_u16 = (e & 0xFF).to(tl.uint16)
        nb = (e >> 16) & 0xF
        bits = (win >> bpos) & ((1 << nb) - 1)
        bpos += nb
        byte_off += (bpos >> 3).to(tl.int32)
        bpos &= 7
        state = (e >> 20) + bits
        idx = step * 32 + lane
        sm_u16 = tl.load(sm_base + idx).to(tl.uint16)
        tl.store(out_base + idx, ((sm_u16 & 0x80) << 8) | (exp_u16 << 7) | (sm_u16 & 0x7F))
'''

if __name__ == "__main__":
    digits = load_digits()
    X = StandardScaler().fit_transform(digits.data).astype(np.float32)
    Y = np.eye(10, dtype=np.float32)[digits.target]
    rng = np.random.default_rng(42)
    W1 = rng.normal(0, np.sqrt(2/64), (64, 512)).astype(np.float32)
    W2 = rng.normal(0, np.sqrt(2/512), (512, 512)).astype(np.float32)
    W3 = rng.normal(0, np.sqrt(2/512), (512, 10)).astype(np.float32)
    params, m, v = [W1, W2, W3], [np.zeros_like(W1), np.zeros_like(W2), np.zeros_like(W3)], [np.zeros_like(W1), np.zeros_like(W2), np.zeros_like(W3)]
    snaps_f, snaps_b = {}, {}
    for step in range(1, 61):
        idx = rng.integers(0, len(X), size=256)
        xb, yb = X[idx], Y[idx]
        z1 = xb @ W1; h1 = np.maximum(0.0, z1); z2 = h1 @ W2; h2 = np.maximum(0.0, z2)
        lg = h2 @ W3; lg -= lg.max(axis=1, keepdims=True); ep = np.exp(lg); pr = ep / ep.sum(axis=1, keepdims=True)
        dl = (pr - yb) / len(xb); dW3 = h2.T @ dl; dz2 = (dl @ W3.T) * (z2 > 0)
        dW2 = h1.T @ dz2; dz1 = (dz2 @ W2.T) * (z1 > 0); dW1 = xb.T @ dz1
        for k, (p, g) in enumerate(zip(params, [dW1, dW2, dW3])):
            m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * (g * g)
            p -= 1e-3 * ((m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8) + 1e-2 * p)
        if step in (50, 51, 60):
            snaps_f[step], snaps_b[step] = W2.copy(), to_bf16(W2)
    for s in (51, 60):
        print(f"Neural-Git 50->{s}: FP32={xeno_git_fp32_commit(snaps_f[50], snaps_f[s])} B | BF16={xeno_git_bf16_commit(snaps_b[50], snaps_b[s])} B (bit-exact OK)")
