// =============================================================================
// XENO XPv4 CUDA 15-bit __dp4a Exact Retrieval Kernel (sm_75+ Turing/Ampere+)
// Implements XENO-PHOTON Master Codex v8.0 §2.2:
//   - 15-bit query split: q_hi = Q_q >> 7 in [-127, 127], q_lo in [0, 127]
//   - Exact inner product via 2x __dp4a(int8x4, int8x4, int32): (hi << 7) + lo
//   - Branchless UB_box corner selection: b4 = (l4 & m4) | (u4 & ~m4)
//   - Dual conjunction min(UB_box, UB_ball) guarded by eta = 1 + 1e-5
//   - Warp-parallel coalescing (__shfl_xor_sync) + lock-free 64-bit atomicMax
//     using monotone IEEE-754 float->uint32 bijection phi(f)
//
// Build ultra-fast shared library for ctypes.CDLL zero-copy PyTorch (~1.7 s):
//   nvcc -O3 -arch=sm_75 --use_fast_math -shared -Xcompiler -fPIC \
//        core/cuda/xeno_xpv4_dp4a.cu -o libxpv4_cuda.so
// =============================================================================

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define XPV4_CUDA_ETA        1.00001f
#define XPV4_CUDA_MQ         16256.0f
#define XPV4_CUDA_CHUNK      16
#define XPV4_CUDA_SP         256
#define XPV4_CUDA_CK_PER_SP  16

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    uint32_t bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int warp_sum_i32(int v, int width) {
    for (int off = width >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Quantize query Q[D] on device into int8x4 packed q_hi, q_lo, and byte sign-mask m4
// (0xFF where Q_q < 0, 0x00 otherwise), plus (q_s, eps_q1, q_norm2).
__global__ void xpv4_quantize_query_kernel(
    const float *__restrict__ Q,
    int D,
    int *__restrict__ q_hi_packed,  // [D/4]
    int *__restrict__ q_lo_packed,  // [D/4]
    int *__restrict__ m4_packed,    // [D/4]
    float *__restrict__ q_meta)     // [3]: q_s, eps_q1, q_norm2
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float max_a = 0.0f;
    float n2 = 0.0f;
    for (int d = 0; d < D; d++) {
        float v = Q[d];
        float a = fabsf(v);
        if (a > max_a) max_a = a;
        n2 += v * v;
    }
    float qs = (max_a > 0.0f) ? ((max_a / XPV4_CUDA_MQ) * XPV4_CUDA_ETA) : 1.0f;
    float eps = 0.0f;
    int words = D >> 2;
    for (int w = 0; w < words; w++) {
        uint32_t wh = 0, wl = 0, wm = 0;
        for (int b = 0; b < 4; b++) {
            float v = Q[(w << 2) + b];
            int q = __float2int_rn(v / qs);
            if (q < -16256) q = -16256;
            if (q >  16256) q =  16256;
            eps += fabsf(v - (float)q * qs);
            // Arithmetic right shift: q_hi in [-127, 127], q_lo in [0, 127]
            int q_hi = (q >= 0) ? (q >> 7) : -(((-q) + 127) >> 7);
            int q_lo = q - (q_hi << 7);
            uint32_t bh = (uint32_t)((uint8_t)(int8_t)q_hi);
            uint32_t bl = (uint32_t)((uint8_t)(int8_t)q_lo);
            uint32_t bm = (q < 0) ? 0xFFu : 0x00u;
            wh |= (bh << (b * 8));
            wl |= (bl << (b * 8));
            wm |= (bm << (b * 8));
        }
        q_hi_packed[w] = (int)wh;
        q_lo_packed[w] = (int)wl;
        m4_packed[w]   = (int)wm;
    }
    q_meta[0] = qs;
    q_meta[1] = eps * XPV4_CUDA_ETA;
    q_meta[2] = sqrtf(n2);
}

// Phase 1: Evaluate Dual min(UB_box, UB_ball) per block (Super-Page or Chunk)
// using 15-bit __dp4a and branchless b4 = (l4 & m4) | (u4 & ~m4).
// 1 warp per block (D=64 -> 16 active lanes, D=128 -> 32 active lanes).
__global__ void xpv4_dual_ub_dp4a_kernel(
    const int *__restrict__ L_i8x4,     // [n_blocks * (D/4)]
    const int *__restrict__ U_i8x4,     // [n_blocks * (D/4)]
    const int *__restrict__ mu_i8x4,    // [n_blocks * (D/4)]
    const float *__restrict__ s_B,      // [n_blocks]
    const float *__restrict__ s_mu,     // [n_blocks]
    const float *__restrict__ R_B,      // [n_blocks]
    const int *__restrict__ q_hi,       // [D/4]
    const int *__restrict__ q_lo,       // [D/4]
    const int *__restrict__ m4,         // [D/4]
    const float *__restrict__ q_meta,   // [3]: q_s, eps_q1, q_norm2
    int n_blocks,
    int D,
    float inv_sqrt_d,
    float *__restrict__ out_ub,         // [n_blocks]
    float *__restrict__ out_mean)       // [n_blocks]
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    if (warp_id >= n_blocks) return;

    int words = D >> 2; // 16 for D=64, 32 for D=128
    int acc_b_hi = 0, acc_b_lo = 0;
    int acc_m_hi = 0, acc_m_lo = 0;

    int base = warp_id * words;
    for (int w = lane; w < words; w += 32) {
        int l4  = L_i8x4[base + w];
        int u4  = U_i8x4[base + w];
        int mu4 = mu_i8x4[base + w];
        int qh  = q_hi[w];
        int ql  = q_lo[w];
        int mm  = m4[w];

        // Branchless optimal corner selection across 4 int8 lanes simultaneously
        int b4 = (l4 & mm) | (u4 & ~mm);

        acc_b_hi = __dp4a(qh, b4,  acc_b_hi);
        acc_b_lo = __dp4a(ql, b4,  acc_b_lo);
        acc_m_hi = __dp4a(qh, mu4, acc_m_hi);
        acc_m_lo = __dp4a(ql, mu4, acc_m_lo);
    }

    int dot_box = (warp_sum_i32(acc_b_hi, 32) << 7) + warp_sum_i32(acc_b_lo, 32);
    int dot_mu  = (warp_sum_i32(acc_m_hi, 32) << 7) + warp_sum_i32(acc_m_lo, 32);

    if (lane == 0) {
        float qs   = q_meta[0];
        float eq1  = q_meta[1];
        float qn2  = q_meta[2];
        float sb   = s_B[warp_id];
        float smu  = s_mu[warp_id];
        float rb   = R_B[warp_id];

        float ub_box  = ((float)dot_box * qs * sb  + 127.0f * eq1 * sb) * inv_sqrt_d;
        float mean_sc = ((float)dot_mu  * qs * smu) * inv_sqrt_d;
        float ub_ball = mean_sc + (127.0f * eq1 * smu + qn2 * rb) * inv_sqrt_d;

        out_ub[warp_id]   = fminf(ub_box, ub_ball);
        out_mean[warp_id] = mean_sc;
    }
}

// Phase 3: Warp-Parallel Exact L0 Chunk Scoring + Lock-Free 64-bit atomicMax Argmax
// 1 warp evaluates all 16 tokens in a surviving chunk using 15-bit __dp4a.
__global__ void xpv4_l0_argmax_dp4a_kernel(
    const int *__restrict__ K_i8x4,     // [N * (D/4)]
    const float *__restrict__ K_sc,     // [N]
    const float *__restrict__ ck_ub,    // [n_chunks]
    const int *__restrict__ q_hi,       // [D/4]
    const int *__restrict__ q_lo,       // [D/4]
    const float *__restrict__ q_meta,   // [3]
    int n_chunks,
    int N,
    int D,
    float inv_sqrt_d,
    float threshold,
    unsigned long long *__restrict__ g_best_packed, // (phi(score) << 32) | tok
    int *__restrict__ g_chunks_opened)
{
    int c    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (c >= n_chunks) return;

    if (ck_ub[c] < threshold) return;
    if (lane == 0) atomicAdd(g_chunks_opened, 1);

    int words = D >> 2;
    float qs  = q_meta[0];
    int t0    = c * XPV4_CUDA_CHUNK;
    int t1    = min(t0 + XPV4_CUDA_CHUNK, N);

    float local_best = -1e30f;
    int   local_tok  = t0;

    for (int t = t0; t < t1; t++) {
        int acc_hi = 0, acc_lo = 0;
        const int *kt = K_i8x4 + (size_t)t * (size_t)words;
        for (int w = lane; w < words; w += 32) {
            int k4 = kt[w];
            acc_hi = __dp4a(q_hi[w], k4, acc_hi);
            acc_lo = __dp4a(q_lo[w], k4, acc_lo);
        }
        int dot = (warp_sum_i32(acc_hi, 32) << 7) + warp_sum_i32(acc_lo, 32);
        if (lane == 0) {
            float sc = (float)dot * qs * K_sc[t] * inv_sqrt_d;
            if (sc > local_best) {
                local_best = sc;
                local_tok  = t;
            }
        }
    }

    if (lane == 0) {
        unsigned long long packed =
            ((unsigned long long)float_to_ordered_u32(local_best) << 32) |
            (unsigned long long)(uint32_t)local_tok;
        atomicMax(g_best_packed, packed);
    }
}

// =============================================================================
// extern "C" C ABI for zero-copy ctypes.CDLL launch with PyTorch data_ptr()
// =============================================================================
extern "C" {

void xpv4_cuda_quantize_query(
    const float *Q, int D,
    int *q_hi, int *q_lo, int *m4, float *q_meta,
    void *stream_ptr)
{
    cudaStream_t st = (cudaStream_t)stream_ptr;
    xpv4_quantize_query_kernel<<<1, 1, 0, st>>>(Q, D, q_hi, q_lo, m4, q_meta);
}

void xpv4_cuda_dual_ub(
    const int *L_i8x4, const int *U_i8x4, const int *mu_i8x4,
    const float *s_B, const float *s_mu, const float *R_B,
    const int *q_hi, const int *q_lo, const int *m4, const float *q_meta,
    int n_blocks, int D, int scale_inv_sqrt_d,
    float *out_ub, float *out_mean, void *stream_ptr)
{
    cudaStream_t st = (cudaStream_t)stream_ptr;
    float inv_sd = scale_inv_sqrt_d ? (1.0f / sqrtf((float)D)) : 1.0f;
    int threads = 256; // 8 warps per block
    int warps_per_blk = threads >> 5;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    xpv4_dual_ub_dp4a_kernel<<<grid, threads, 0, st>>>(
        L_i8x4, U_i8x4, mu_i8x4, s_B, s_mu, R_B,
        q_hi, q_lo, m4, q_meta, n_blocks, D, inv_sd, out_ub, out_mean);
}

void xpv4_cuda_l0_argmax(
    const int *K_i8x4, const float *K_sc, const float *ck_ub,
    const int *q_hi, const int *q_lo, const float *q_meta,
    int n_chunks, int N, int D, int scale_inv_sqrt_d, float threshold,
    unsigned long long *g_best_packed, int *g_chunks_opened, void *stream_ptr)
{
    cudaStream_t st = (cudaStream_t)stream_ptr;
    float inv_sd = scale_inv_sqrt_d ? (1.0f / sqrtf((float)D)) : 1.0f;
    int threads = 256;
    int warps_per_blk = threads >> 5;
    int grid = (n_chunks + warps_per_blk - 1) / warps_per_blk;
    xpv4_l0_argmax_dp4a_kernel<<<grid, threads, 0, st>>>(
        K_i8x4, K_sc, ck_ub, q_hi, q_lo, q_meta,
        n_chunks, N, D, inv_sd, threshold, g_best_packed, g_chunks_opened);
}

} // extern "C"
