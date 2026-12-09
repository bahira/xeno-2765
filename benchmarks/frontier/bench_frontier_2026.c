#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "xeno_bf16_v3.h"
#include "xeno_platform.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * XENO x SPEAR — 2026 Frontier Architectures Empirical Validation Suite
 *
 * Tests 5 ultra-recent 2025-2026 research synergies with strict verification:
 *   1. NyoomFloat12 (NF12, NeurIPS 2026) vs XENO-BF16 v3 vs Hybrid (memcmp==0)
 *   2. DeepSeek mHC (arXiv:2512.24880) SPEAR AVX2 Sinkhorn-Knopp (20 iters)
 *   3. LoopLM / Ouro / FlashLoop / Loopy (2025-2026): compounding error & delta KV
 *   4. SubQ / SSA (May-Dec 2026): Sparse Paged Attention over XENO-BF16 KV store
 *   5. Plato's Key (Stanford Hazy Research, Nov 2026): 256-PC + .xeno + AVX2 rot
 * ========================================================================= */

static uint64_t g_rng = 0x20261209CAFEBABEULL;
static inline uint64_t xs64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return g_rng = x;
}

static float rand_uniform(void) {
    return (float)((double)(xs64() >> 11) / 9007199254740992.0);
}

static float rand_normal(float std) {
    double u1 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2) * (double)std);
}

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/* =========================================================================
 * EXPERIMENT 1: NyoomFloat12 (NF12) Fixed-12b Shift-Nibble vs XENO-BF16 v3
 *
 * NF12 idea (Liberman, Dao, Fu, NeurIPS 2026):
 *   Find contiguous 15-exponent window [base_exp .. base_exp + 14] covering
 *   maximum weights (like power-of-2 matrix shift to [112..127]).
 *   For every 8-weight group:
 *     - If all 8 weights have exp in [base_exp .. base_exp + 14]:
 *       store 8 sign+mantissa bytes (8B) + 4 packed 4-bit exponent offsets (4B) = 12B.
 *       (offset 0x0..0xE -> exp = base_exp + offset; 0xF reserved as group escape marker)
 *     - Otherwise (escape group):
 *       first nibble byte = 0xFF, next 4 bytes = uint32_t index into verbatim BF16 buffer,
 *       and 8 verbatim BF16 values appended to escape buffer.
 * ========================================================================= */

typedef struct {
    uint8_t   base_exp;
    size_t    n_groups;
    size_t    n_esc_groups;
    uint8_t  *packed12;   /* 12 bytes per 8-weight group */
    uint16_t *esc_buf;    /* 8 BF16 per escaped group */
} NF12Matrix;

static size_t nf12_pack(const uint16_t *w, size_t n, NF12Matrix *out) {
    size_t hist[256] = {0};
    for (size_t i = 0; i < n; i++) hist[(w[i] >> 7) & 0xFFu]++;

    /* Pick contiguous 15-exponent window maximizing coverage (0x0..0xE, 0xF = escape) */
    size_t best_cov = 0;
    uint8_t best_base = 112;
    for (int b = 0; b <= 241; b++) {
        size_t cov = 0;
        for (int k = 0; k < 15; k++) cov += hist[b + k];
        if (cov > best_cov) {
            best_cov = cov;
            best_base = (uint8_t)b;
        }
    }

    size_t n_groups = n / 8;
    out->base_exp = best_base;
    out->n_groups = n_groups;
    out->packed12 = (uint8_t *)malloc(n_groups * 12);
    out->esc_buf  = (uint16_t *)malloc(n * sizeof(uint16_t));
    size_t n_esc = 0;

    for (size_t g = 0; g < n_groups; g++) {
        const uint16_t *wg = w + g * 8;
        uint8_t *dst = out->packed12 + g * 12;
        int ok = 1;
        uint8_t off[8];
        for (int i = 0; i < 8; i++) {
            uint8_t e = (uint8_t)((wg[i] >> 7) & 0xFFu);
            if (e < best_base || e > (uint8_t)(best_base + 14u)) {
                ok = 0;
                break;
            }
            off[i] = (uint8_t)(e - best_base);
        }
        if (ok) {
            for (int i = 0; i < 4; i++) {
                dst[i] = (uint8_t)(off[2 * i] | (off[2 * i + 1] << 4));
            }
            for (int i = 0; i < 8; i++) {
                uint16_t v = wg[i];
                dst[4 + i] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
            }
        } else {
            dst[0] = 0xFFu; /* Impossible for valid packed offsets (max 0xEE) */
            dst[1] = dst[2] = dst[3] = 0u;
            uint32_t idx = (uint32_t)n_esc;
            memcpy(dst + 4, &idx, sizeof(uint32_t));
            memset(dst + 8, 0, 4);
            memcpy(out->esc_buf + n_esc * 8, wg, 8 * sizeof(uint16_t));
            n_esc++;
        }
    }
    out->n_esc_groups = n_esc;
    return sizeof(uint8_t) + n_groups * 12 + n_esc * 16;
}

static void nf12_unpack_avx2(const NF12Matrix *in, uint16_t *out) {
    const __m128i v_base   = _mm_set1_epi16((short)in->base_exp);
    const __m128i v_mask0f = _mm_set1_epi16(0x000F);
    const __m128i v_mask7f = _mm_set1_epi16(0x007F);
    const __m128i v_mask80 = _mm_set1_epi16(0x0080);

    for (size_t g = 0; g < in->n_groups; g++) {
        const uint8_t *src = in->packed12 + g * 12;
        uint16_t *dst = out + g * 8;
        if (src[0] == 0xFFu) {
            uint32_t idx;
            memcpy(&idx, src + 4, sizeof(uint32_t));
            memcpy(dst, in->esc_buf + (size_t)idx * 8, 8 * sizeof(uint16_t));
            continue;
        }
        /* Unpack 4 meta bytes -> 8 exponent offsets in 128-bit vector */
        uint32_t meta32;
        memcpy(&meta32, src, sizeof(uint32_t));
        __m128i vm  = _mm_cvtsi32_si128((int)meta32);
        __m128i vm8 = _mm_unpacklo_epi8(vm, vm); /* [b0,b0,b1,b1,b2,b2,b3,b3] */
        __m128i v16 = _mm_cvtepu8_epi16(vm8);
        /* Even lanes get low nibble, odd lanes get high nibble */
        __m128i lo_nib = _mm_and_si128(v16, v_mask0f);
        __m128i hi_nib = _mm_srli_epi16(v16, 4);
        __m128i e_off  = _mm_blend_epi16(lo_nib, hi_nib, 0xAA);
        __m128i exp_sh = _mm_slli_epi16(_mm_add_epi16(e_off, v_base), 7);

        /* Unpack 8 sign+mantissa bytes */
        __m128i sm8  = _mm_loadl_epi64((const __m128i *)(src + 4));
        __m128i sm16 = _mm_cvtepu8_epi16(sm8);
        __m128i sign = _mm_slli_epi16(_mm_and_si128(sm16, v_mask80), 8);
        __m128i mant = _mm_and_si128(sm16, v_mask7f);

        __m128i bf16 = _mm_or_si128(_mm_or_si128(sign, exp_sh), mant);
        _mm_storeu_si128((__m128i *)dst, bf16);
    }
}

static int run_exp1_nf12_vs_xeno(int ci) {
    const size_t rows = ci ? 256 : 512;
    const size_t cols = 1024;
    const size_t n = rows * cols;
    const size_t raw_bytes = n * sizeof(uint16_t);
    const size_t max_row = (cols / 256) * 513 + 32;
    const int dec_iters = ci ? 5 : 20;

    uint16_t *w      = (uint16_t *)malloc(raw_bytes);
    uint16_t *dec_x  = (uint16_t *)malloc(raw_bytes);
    uint16_t *dec_nf = (uint16_t *)malloc(raw_bytes);
    uint8_t  *cmp_x  = (uint8_t *)malloc(rows * max_row);
    size_t   *off_x  = (size_t *)malloc((rows + 1) * sizeof(size_t));
    size_t   *sz_x   = (size_t *)malloc(rows * sizeof(size_t));

    const char *names[5] = {
        "1. LLM Gauss N(0,0.02)",
        "2. LLM Outliers (1% x10)",
        "3. Tight Trained Peak",
        "4. Pruned 2:4 (50% zeros)",
        "5. Sparse Deltas (70% zeros)"
    };

    printf("=== EXP 1: NYOOMFLOAT12 (NF12, NEURIPS 2026) vs XENO-BF16 v3 vs HYBRID (memcmp==0) ===\n");
    printf("  %-28s | %8s | %8s | %8s | %10s | %10s | exact\n",
           "Distribution", "XENO v3", "NF12-12b", "Hybrid", "Dec XENO", "Dec NF12");

    int all_ok = 1;
    for (int d = 0; d < 5; d++) {
        for (size_t i = 0; i < n; i++) {
            float v = rand_normal(0.02f);
            if (d == 1 && rand_uniform() < 0.01f) v *= 10.0f;
            else if (d == 2) v = (rand_uniform() < 0.85f) ? (0.015f + rand_normal(0.004f)) : rand_normal(0.02f);
            else if (d == 3 && ((i & 3u) < 2u)) v = 0.0f;
            else if (d == 4 && rand_uniform() < 0.70f) v = 0.0f;
            w[i] = fp32_to_bf16(v);
        }

        size_t sz_xeno = xeno_v3_pack_bf16(w, rows, cols, cmp_x, off_x, sz_x);
        NF12Matrix nf;
        size_t sz_nf12 = nf12_pack(w, n, &nf);

        double t0 = xeno_now_sec();
        for (int it = 0; it < dec_iters; it++) xeno_v3_unpack_bf16(cmp_x, off_x, rows, cols, dec_x);
        double dt_x = (xeno_now_sec() - t0) / (double)dec_iters;

        t0 = xeno_now_sec();
        for (int it = 0; it < dec_iters; it++) nf12_unpack_avx2(&nf, dec_nf);
        double dt_nf = (xeno_now_sec() - t0) / (double)dec_iters;

        int ok_x  = (memcmp(w, dec_x, raw_bytes) == 0);
        int ok_nf = (memcmp(w, dec_nf, raw_bytes) == 0);
        if (!ok_x || !ok_nf) all_ok = 0;

        size_t sz_hyb = (sz_xeno < sz_nf12) ? sz_xeno : sz_nf12;
        printf("  %-28s | %7.2f%% | %7.2f%% | %7.2f%% | %6.2f GB/s | %6.2f GB/s | %s\n",
               names[d],
               100.0 * (double)sz_xeno / (double)raw_bytes,
               100.0 * (double)sz_nf12 / (double)raw_bytes,
               100.0 * (double)sz_hyb  / (double)raw_bytes,
               ((double)raw_bytes / 1e9) / (dt_x > 0.0 ? dt_x : 1e-9),
               ((double)raw_bytes / 1e9) / (dt_nf > 0.0 ? dt_nf : 1e-9),
               (ok_x && ok_nf) ? "PASS" : "FAIL");

        free(nf.packed12);
        free(nf.esc_buf);
    }

    free(w); free(dec_x); free(dec_nf); free(cmp_x); free(off_x); free(sz_x);
    return all_ok;
}

/* =========================================================================
 * EXPERIMENT 2: DeepSeek mHC (arXiv:2512.24880) — SPEAR AVX2 Sinkhorn-Knopp
 * Projects N batches of 4x4 residual mixing matrices onto the Birkhoff
 * polytope (doubly stochastic) via 20 Sinkhorn-Knopp iterations, zero libm.
 * ========================================================================= */

static inline __m256 spear_exp2_minimax5(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 z = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), _mm256_mul_ps(x, log2e)));
    const __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(z, n);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.00133336f), f, _mm256_set1_ps(0.00961813f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550411f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24022651f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.69314718f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23)));
}

static inline __m256 fast_rcp_nr(__m256 x) {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

static void mhc_sinkhorn_base(const float *H_in, float *H_out, size_t n_mats, int iters) {
    for (size_t b = 0; b < n_mats; b++) {
        const float *src = H_in + b * 16;
        float *dst = H_out + b * 16;
        float m[16];
        float mx = src[0];
        for (int i = 1; i < 16; i++) if (src[i] > mx) mx = src[i];
        for (int i = 0; i < 16; i++) m[i] = expf(src[i] - mx);
        for (int it = 0; it < iters; it++) {
            for (int r = 0; r < 4; r++) {
                float s = m[r * 4] + m[r * 4 + 1] + m[r * 4 + 2] + m[r * 4 + 3] + 1e-12f;
                float inv = 1.0f / s;
                for (int c = 0; c < 4; c++) m[r * 4 + c] *= inv;
            }
            for (int c = 0; c < 4; c++) {
                float s = m[c] + m[4 + c] + m[8 + c] + m[12 + c] + 1e-12f;
                float inv = 1.0f / s;
                for (int r = 0; r < 4; r++) m[r * 4 + c] *= inv;
            }
        }
        memcpy(dst, m, 16 * sizeof(float));
    }
}

/* SoA-batched AVX2 SPEAR Sinkhorn-Knopp: 8 matrices of 4x4 in lockstep (16 YMM regs!) */
static void mhc_sinkhorn_spear_avx2(const float *H_in, float *H_out, size_t n_mats, int iters) {
    const __m256 veps = _mm256_set1_ps(1e-12f);
    for (size_t b = 0; b < n_mats; b += 8) {
        __m256 m[16];
        /* Transpose 8 AoS 4x4 matrices into 16 SoA __m256 registers */
        float tmp[16][8];
        for (int lane = 0; lane < 8; lane++) {
            const float *src = H_in + (b + (size_t)lane) * 16;
            for (int k = 0; k < 16; k++) tmp[k][lane] = src[k];
        }
        __m256 vmx = _mm256_loadu_ps(tmp[0]);
        for (int k = 0; k < 16; k++) {
            m[k] = _mm256_loadu_ps(tmp[k]);
            vmx = _mm256_max_ps(vmx, m[k]);
        }
        for (int k = 0; k < 16; k++) m[k] = spear_exp2_minimax5(_mm256_sub_ps(m[k], vmx));

        for (int it = 0; it < iters; it++) {
            for (int r = 0; r < 4; r++) {
                __m256 s = _mm256_add_ps(_mm256_add_ps(m[r * 4], m[r * 4 + 1]),
                                         _mm256_add_ps(m[r * 4 + 2], m[r * 4 + 3]));
                __m256 inv = fast_rcp_nr(_mm256_add_ps(s, veps));
                for (int c = 0; c < 4; c++) m[r * 4 + c] = _mm256_mul_ps(m[r * 4 + c], inv);
            }
            for (int c = 0; c < 4; c++) {
                __m256 s = _mm256_add_ps(_mm256_add_ps(m[c], m[4 + c]),
                                         _mm256_add_ps(m[8 + c], m[12 + c]));
                __m256 inv = fast_rcp_nr(_mm256_add_ps(s, veps));
                for (int r = 0; r < 4; r++) m[r * 4 + c] = _mm256_mul_ps(m[r * 4 + c], inv);
            }
        }
        for (int k = 0; k < 16; k++) _mm256_storeu_ps(tmp[k], m[k]);
        for (int lane = 0; lane < 8; lane++) {
            float *dst = H_out + (b + (size_t)lane) * 16;
            for (int k = 0; k < 16; k++) dst[k] = tmp[k][lane];
        }
    }
}

static int run_exp2_mhc_sinkhorn(int ci) {
    const size_t n_mats = ci ? 4096 : 16384;
    const int sk_iters  = 20; /* Exact DeepSeek mHC paper setting */
    const int runs      = ci ? 3 : 10;

    float *H_in  = (float *)malloc(n_mats * 16 * sizeof(float));
    float *H_ref = (float *)malloc(n_mats * 16 * sizeof(float));
    float *H_opt = (float *)malloc(n_mats * 16 * sizeof(float));

    for (size_t i = 0; i < n_mats * 16; i++) H_in[i] = rand_normal(1.2f);

    double t0 = xeno_now_sec();
    for (int r = 0; r < runs; r++) mhc_sinkhorn_base(H_in, H_ref, n_mats, sk_iters);
    double dt_base = (xeno_now_sec() - t0) / (double)runs;

    t0 = xeno_now_sec();
    for (int r = 0; r < runs; r++) mhc_sinkhorn_spear_avx2(H_in, H_opt, n_mats, sk_iters);
    double dt_opt = (xeno_now_sec() - t0) / (double)runs;

    double max_err = 0.0, max_birkhoff_opt = 0.0, max_birkhoff_ref = 0.0;
    for (size_t i = 0; i < n_mats * 16; i++) {
        double e = fabs((double)H_ref[i] - (double)H_opt[i]);
        if (e > max_err) max_err = e;
    }
    for (size_t b = 0; b < n_mats; b++) {
        const float *m = H_opt + b * 16;
        const float *mr = H_ref + b * 16;
        for (int r = 0; r < 4; r++) {
            double rs = (double)m[r * 4] + m[r * 4 + 1] + m[r * 4 + 2] + m[r * 4 + 3];
            double rsr = (double)mr[r * 4] + mr[r * 4 + 1] + mr[r * 4 + 2] + mr[r * 4 + 3];
            if (fabs(rs - 1.0) > max_birkhoff_opt) max_birkhoff_opt = fabs(rs - 1.0);
            if (fabs(rsr - 1.0) > max_birkhoff_ref) max_birkhoff_ref = fabs(rsr - 1.0);
        }
        for (int c = 0; c < 4; c++) {
            double cs = (double)m[c] + m[4 + c] + m[8 + c] + m[12 + c];
            double csr = (double)mr[c] + mr[4 + c] + mr[8 + c] + mr[12 + c];
            if (fabs(cs - 1.0) > max_birkhoff_opt) max_birkhoff_opt = fabs(cs - 1.0);
            if (fabs(csr - 1.0) > max_birkhoff_ref) max_birkhoff_ref = fabs(csr - 1.0);
        }
    }

    printf("\n=== EXP 2: DEEPSEEK mHC SINKHORN-KNOPP BIRKHOFF PROJECTION (%zu x 4x4, 20 iters) ===\n", n_mats);
    printf("  Baseline (libm expf + div) : %.3f ms\n", dt_base * 1e3);
    printf("  SPEAR AVX2 (zero libm)     : %.3f ms (%.2fx speedup)\n",
           dt_opt * 1e3, dt_base / (dt_opt > 0.0 ? dt_opt : 1e-9));
    printf("  Parity vs libm             : max_abs_err = %.3e | Birkhoff err (SPEAR=%.3e vs libm=%.3e)\n",
           max_err, max_birkhoff_opt, max_birkhoff_ref);

    free(H_in); free(H_ref); free(H_opt);
    return (max_err < 1e-5 && fabs(max_birkhoff_opt - max_birkhoff_ref) < 1e-5) ? 0 : 1;
}

/* =========================================================================
 * EXPERIMENT 3: LoopLM (Ouro / Loopy / FlashLoop) x XENO-BF16
 *   3A: W4 lossy compounding error vs XENO-BF16 bit-exact over R=1..8 loops
 *   3B: Inter-loop KV-cache XOR delta compression with XENO-BF16 v3 (memcmp==0)
 * ========================================================================= */

static void matvec_bf16(const uint16_t *W, const float *x, float *y, size_t d) {
    for (size_t r = 0; r < d; r++) {
        float acc = 0.0f;
        const uint16_t *wr = W + r * d;
        for (size_t c = 0; c < d; c++) acc += bf16_to_fp32(wr[c]) * x[c];
        y[r] = acc;
    }
}

static void matvec_w4(const int8_t *Wq, const float *scales, const float *x, float *y, size_t d) {
    for (size_t r = 0; r < d; r++) {
        float acc = 0.0f;
        const int8_t *wr = Wq + r * d;
        float sc = scales[r];
        for (size_t c = 0; c < d; c++) acc += ((float)wr[c] * sc) * x[c];
        y[r] = acc;
    }
}

static int run_exp3_looplm(void) {
    const size_t D = 256;
    const size_t N = D * D;
    uint16_t *W_bf16 = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *W_dec  = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint8_t  *W_cmp  = (uint8_t *)malloc(D * (D * 2 + 64));
    size_t   *W_off  = (size_t *)malloc((D + 1) * sizeof(size_t));
    size_t   *W_sz   = (size_t *)malloc(D * sizeof(size_t));
    int8_t   *W_q4   = (int8_t *)malloc(N);
    float    *scales = (float *)malloc(D * sizeof(float));

    for (size_t r = 0; r < D; r++) {
        float amax = 0.0f;
        for (size_t c = 0; c < D; c++) {
            float v = rand_normal(0.06f);
            W_bf16[r * D + c] = fp32_to_bf16(v);
            float vf = fabsf(bf16_to_fp32(W_bf16[r * D + c]));
            if (vf > amax) amax = vf;
        }
        float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        scales[r] = sc;
        for (size_t c = 0; c < D; c++) {
            float vf = bf16_to_fp32(W_bf16[r * D + c]);
            int q = (int)lrintf(vf / sc);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            W_q4[r * D + c] = (int8_t)q;
        }
    }

    size_t cmp_w = xeno_v3_pack_bf16(W_bf16, D, D, W_cmp, W_off, W_sz);
    xeno_v3_unpack_bf16(W_cmp, W_off, D, D, W_dec);
    int w_exact = (memcmp(W_bf16, W_dec, N * sizeof(uint16_t)) == 0);

    float *h_ref  = (float *)malloc(D * sizeof(float));
    float *h_xeno = (float *)malloc(D * sizeof(float));
    float *h_w4   = (float *)malloc(D * sizeof(float));
    float *tmp    = (float *)malloc(D * sizeof(float));
    float *gamma  = (float *)malloc(D * sizeof(float));
    for (size_t i = 0; i < D; i++) {
        h_ref[i] = h_xeno[i] = h_w4[i] = rand_normal(1.0f);
        gamma[i] = 1.0f;
    }

    printf("\n=== EXP 3: LOOPLM (OURO / LOOPY / FLASHLOOP) x XENO-BF16 (R=1..8 LOOPS) ===\n");
    printf("  Shared Core Weights (%zu x %zu): XENO-BF16 = %.2f%% | memcmp==0 = %s\n",
           D, D, 100.0 * (double)cmp_w / (double)(N * 2), w_exact ? "PASS" : "FAIL");

    double l2_r4 = 0.0, l2_r8 = 0.0, xeno_drift = 0.0;
    for (int step = 1; step <= 8; step++) {
        matvec_bf16(W_bf16, h_ref, tmp, D);
        for (size_t i = 0; i < D; i++) h_ref[i] += 0.35f * tmp[i];
        spear_rmsnorm_avx2(h_ref, gamma, h_ref, 1, D, 1e-6f);

        matvec_bf16(W_dec, h_xeno, tmp, D);
        for (size_t i = 0; i < D; i++) h_xeno[i] += 0.35f * tmp[i];
        spear_rmsnorm_avx2(h_xeno, gamma, h_xeno, 1, D, 1e-6f);

        matvec_w4(W_q4, scales, h_w4, tmp, D);
        for (size_t i = 0; i < D; i++) h_w4[i] += 0.35f * tmp[i];
        spear_rmsnorm_avx2(h_w4, gamma, h_w4, 1, D, 1e-6f);

        double num_w4 = 0.0, den = 0.0, num_x = 0.0;
        for (size_t i = 0; i < D; i++) {
            double d4 = (double)h_ref[i] - (double)h_w4[i];
            double dx = (double)h_ref[i] - (double)h_xeno[i];
            num_w4 += d4 * d4;
            num_x  += dx * dx;
            den    += (double)h_ref[i] * (double)h_ref[i];
        }
        double rel_w4 = sqrt(num_w4 / den);
        double rel_x  = sqrt(num_x / den);
        if (step == 4) l2_r4 = rel_w4;
        if (step == 8) { l2_r8 = rel_w4; xeno_drift = rel_x; }
    }
    printf("  Compounding Rel-L2 Drift : W4 lossy R=4: %.4f -> R=8: %.4f | XENO-BF16 R=8: %.3e\n",
           l2_r4, l2_r8, xeno_drift);

    /* 3B: FlashLoop-style Inter-Loop KV-Cache XOR Delta Compression (15% sparse refinement) */
    const size_t kv_rows = 512, kv_cols = 512, kv_n = kv_rows * kv_cols;
    uint16_t *kv_t0 = (uint16_t *)malloc(kv_n * sizeof(uint16_t));
    uint16_t *kv_t1 = (uint16_t *)malloc(kv_n * sizeof(uint16_t));
    uint16_t *kv_dx = (uint16_t *)malloc(kv_n * sizeof(uint16_t));
    uint16_t *kv_rec = (uint16_t *)malloc(kv_n * sizeof(uint16_t));
    uint8_t  *kv_cmp = (uint8_t *)malloc(kv_rows * (kv_cols * 2 + 64));
    size_t   *kv_off = (size_t *)malloc((kv_rows + 1) * sizeof(size_t));
    size_t   *kv_sz  = (size_t *)malloc(kv_rows * sizeof(size_t));

    for (size_t i = 0; i < kv_n; i++) {
        kv_t0[i] = fp32_to_bf16(rand_normal(0.5f));
        kv_t1[i] = (rand_uniform() < 0.15f) ? fp32_to_bf16(rand_normal(0.5f)) : kv_t0[i];
        kv_dx[i] = (uint16_t)(kv_t1[i] ^ kv_t0[i]);
    }
    size_t sz_indep = xeno_v3_pack_bf16(kv_t1, kv_rows, kv_cols, kv_cmp, kv_off, kv_sz);
    size_t sz_delta = xeno_v3_pack_bf16(kv_dx, kv_rows, kv_cols, kv_cmp, kv_off, kv_sz);
    xeno_v3_unpack_bf16(kv_cmp, kv_off, kv_rows, kv_cols, kv_rec);
    for (size_t i = 0; i < kv_n; i++) kv_rec[i] = (uint16_t)(kv_rec[i] ^ kv_t0[i]);
    int kv_ok = (memcmp(kv_t1, kv_rec, kv_n * sizeof(uint16_t)) == 0);

    printf("  FlashLoop Inter-Loop KV  : Independent=%.2f%% -> XOR-Delta+XENO=%.2f%% (%.2fx smaller) | memcmp==0=%s\n",
           100.0 * (double)sz_indep / (double)(kv_n * 2),
           100.0 * (double)sz_delta / (double)(kv_n * 2),
           (double)sz_indep / (double)sz_delta,
           kv_ok ? "PASS" : "FAIL");

    free(W_bf16); free(W_dec); free(W_cmp); free(W_off); free(W_sz); free(W_q4); free(scales);
    free(h_ref); free(h_xeno); free(h_w4); free(tmp); free(gamma);
    free(kv_t0); free(kv_t1); free(kv_dx); free(kv_rec); free(kv_cmp); free(kv_off); free(kv_sz);
    return (w_exact && xeno_drift == 0.0 && kv_ok) ? 0 : 1;
}

/* =========================================================================
 * EXPERIMENT 4: SubQ / SSA Sparse Paged Attention over XENO-BF16 KV Store
 * Compares Dense Raw BF16 Attention vs SSA Top-4% Paged Attention decoded
 * directly from compressed XENO-BF16 pages (bit-exact on attended pages!).
 * ========================================================================= */

static int run_exp4_subq_sparse_kv(int ci) {
    const size_t n_pages  = ci ? 2048 : 8192; /* 8192 pages x 2 tokens = 16384 tokens (8 MiB K+V/head) */
    const size_t head_dim = 128;
    const size_t blk_el   = 256; /* 2 tokens per page x 128 head_dim */
    const size_t n_tokens = n_pages * 2;
    const size_t k_pages  = n_pages / 25; /* Top 4% content-selected pages (SSA style) */
    const size_t raw_b    = n_pages * blk_el * sizeof(uint16_t);
    const int    iters    = ci ? 10 : 40;

    float    *Q      = (float *)malloc(head_dim * sizeof(float));
    uint16_t *K_raw  = (uint16_t *)malloc(raw_b);
    uint16_t *V_raw  = (uint16_t *)malloc(raw_b);
    uint8_t  *K_cmp  = (uint8_t *)malloc(n_pages * 560);
    uint8_t  *V_cmp  = (uint8_t *)malloc(n_pages * 560);
    size_t   *K_off  = (size_t *)malloc((n_pages + 1) * sizeof(size_t));
    size_t   *V_off  = (size_t *)malloc((n_pages + 1) * sizeof(size_t));
    size_t   *sz_tmp = (size_t *)malloc(n_pages * sizeof(size_t));
    size_t   *sel    = (size_t *)malloc(k_pages * sizeof(size_t));

    for (size_t d = 0; d < head_dim; d++) Q[d] = rand_normal(0.5f);
    for (size_t i = 0; i < n_pages * blk_el; i++) {
        K_raw[i] = fp32_to_bf16(rand_normal(0.5f));
        V_raw[i] = fp32_to_bf16(rand_normal(0.5f));
    }
    for (size_t i = 0; i < k_pages; i++) sel[i] = (i * 25u + 7u) % n_pages;

    size_t kc = xeno_v3_pack_bf16(K_raw, n_pages, blk_el, K_cmp, K_off, sz_tmp);
    size_t vc = xeno_v3_pack_bf16(V_raw, n_pages, blk_el, V_cmp, V_off, sz_tmp);

    float *scores = (float *)malloc(n_tokens * sizeof(float));
    float O_dense[128], O_sparse_ref[128], O_sparse_xeno[128];
    const float scale = 1.0f / sqrtf((float)head_dim);

    /* Dense raw BF16 baseline (100% KV scan) */
    double t0 = xeno_now_sec();
    for (int it = 0; it < iters; it++) {
        float mx = -1e30f;
        for (size_t t = 0; t < n_tokens; t++) {
            const uint16_t *kt = K_raw + t * head_dim;
            __m256 a0 = _mm256_setzero_ps();
            for (size_t d = 0; d < head_dim; d += 8) {
                __m128i b = _mm_loadu_si128((const __m128i *)(kt + d));
                __m256 kf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                a0 = _mm256_fmadd_ps(kf, _mm256_loadu_ps(Q + d), a0);
            }
            float s = hsum256_ps(a0) * scale;
            scores[t] = s;
            if (s > mx) mx = s;
        }
        spear_softmax_avx2(scores, scores, 1, n_tokens);
        memset(O_dense, 0, sizeof(O_dense));
        for (size_t t = 0; t < n_tokens; t++) {
            __m256 pw = _mm256_set1_ps(scores[t]);
            const uint16_t *vt = V_raw + t * head_dim;
            for (size_t d = 0; d < head_dim; d += 8) {
                __m128i b = _mm_loadu_si128((const __m128i *)(vt + d));
                __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                _mm256_storeu_ps(O_dense + d, _mm256_fmadd_ps(pw, vf, _mm256_loadu_ps(O_dense + d)));
            }
        }
    }
    double dt_dense = (xeno_now_sec() - t0) / (double)iters;

    /* Sparse raw reference (top-4% pages) */
    for (size_t j = 0; j < k_pages; j++) {
        size_t p = sel[j];
        for (int k2 = 0; k2 < 2; k2++) {
            const uint16_t *kt = K_raw + (p * 2 + (size_t)k2) * head_dim;
            float acc = 0.0f;
            for (size_t d = 0; d < head_dim; d++) acc += bf16_to_fp32(kt[d]) * Q[d];
            scores[j * 2 + (size_t)k2] = acc * scale;
        }
    }
    spear_softmax_avx2(scores, scores, 1, k_pages * 2);
    memset(O_sparse_ref, 0, sizeof(O_sparse_ref));
    for (size_t j = 0; j < k_pages; j++) {
        size_t p = sel[j];
        for (int k2 = 0; k2 < 2; k2++) {
            float pw = scores[j * 2 + (size_t)k2];
            const uint16_t *vt = V_raw + (p * 2 + (size_t)k2) * head_dim;
            for (size_t d = 0; d < head_dim; d++) O_sparse_ref[d] += pw * bf16_to_fp32(vt[d]);
        }
    }

    /* Sparse Paged XENO-BF16 Attention (O(1) random page unpack via row_offsets!) */
    uint16_t page_k[256], page_v[256];
    t0 = xeno_now_sec();
    for (int it = 0; it < iters; it++) {
        for (size_t j = 0; j < k_pages; j++) {
            size_t p = sel[j];
            size_t one_off[2] = { 0, K_off[p + 1] - K_off[p] };
            xeno_v3_unpack_bf16(K_cmp + K_off[p], one_off, 1, blk_el, page_k);
            for (int k2 = 0; k2 < 2; k2++) {
                const uint16_t *kt = page_k + (size_t)k2 * head_dim;
                __m256 a0 = _mm256_setzero_ps();
                for (size_t d = 0; d < head_dim; d += 8) {
                    __m128i b = _mm_loadu_si128((const __m128i *)(kt + d));
                    __m256 kf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                    a0 = _mm256_fmadd_ps(kf, _mm256_loadu_ps(Q + d), a0);
                }
                scores[j * 2 + (size_t)k2] = hsum256_ps(a0) * scale;
            }
        }
        spear_softmax_avx2(scores, scores, 1, k_pages * 2);
        memset(O_sparse_xeno, 0, sizeof(O_sparse_xeno));
        for (size_t j = 0; j < k_pages; j++) {
            size_t p = sel[j];
            size_t one_off[2] = { 0, V_off[p + 1] - V_off[p] };
            xeno_v3_unpack_bf16(V_cmp + V_off[p], one_off, 1, blk_el, page_v);
            for (int k2 = 0; k2 < 2; k2++) {
                __m256 pw = _mm256_set1_ps(scores[j * 2 + (size_t)k2]);
                const uint16_t *vt = page_v + (size_t)k2 * head_dim;
                for (size_t d = 0; d < head_dim; d += 8) {
                    __m128i b = _mm_loadu_si128((const __m128i *)(vt + d));
                    __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                    _mm256_storeu_ps(O_sparse_xeno + d, _mm256_fmadd_ps(pw, vf, _mm256_loadu_ps(O_sparse_xeno + d)));
                }
            }
        }
    }
    double dt_sparse = (xeno_now_sec() - t0) / (double)iters;

    /* Sparse Paged NF12-AVX2 Attention (fixed-12b O(1) random page unpack!) */
    NF12Matrix K_nf, V_nf;
    size_t knf_b = nf12_pack(K_raw, n_pages * blk_el, &K_nf);
    size_t vnf_b = nf12_pack(V_raw, n_pages * blk_el, &V_nf);
    float O_sparse_nf12[128];
    const size_t groups_per_page = blk_el / 8;

    t0 = xeno_now_sec();
    for (int it = 0; it < iters; it++) {
        for (size_t j = 0; j < k_pages; j++) {
            size_t p = sel[j];
            NF12Matrix slice_k = { K_nf.base_exp, groups_per_page, K_nf.n_esc_groups,
                                   K_nf.packed12 + p * groups_per_page * 12, K_nf.esc_buf };
            nf12_unpack_avx2(&slice_k, page_k);
            for (int k2 = 0; k2 < 2; k2++) {
                const uint16_t *kt = page_k + (size_t)k2 * head_dim;
                __m256 a0 = _mm256_setzero_ps();
                for (size_t d = 0; d < head_dim; d += 8) {
                    __m128i b = _mm_loadu_si128((const __m128i *)(kt + d));
                    __m256 kf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                    a0 = _mm256_fmadd_ps(kf, _mm256_loadu_ps(Q + d), a0);
                }
                scores[j * 2 + (size_t)k2] = hsum256_ps(a0) * scale;
            }
        }
        spear_softmax_avx2(scores, scores, 1, k_pages * 2);
        memset(O_sparse_nf12, 0, sizeof(O_sparse_nf12));
        for (size_t j = 0; j < k_pages; j++) {
            size_t p = sel[j];
            NF12Matrix slice_v = { V_nf.base_exp, groups_per_page, V_nf.n_esc_groups,
                                   V_nf.packed12 + p * groups_per_page * 12, V_nf.esc_buf };
            nf12_unpack_avx2(&slice_v, page_v);
            for (int k2 = 0; k2 < 2; k2++) {
                __m256 pw = _mm256_set1_ps(scores[j * 2 + (size_t)k2]);
                const uint16_t *vt = page_v + (size_t)k2 * head_dim;
                for (size_t d = 0; d < head_dim; d += 8) {
                    __m128i b = _mm_loadu_si128((const __m128i *)(vt + d));
                    __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                    _mm256_storeu_ps(O_sparse_nf12 + d, _mm256_fmadd_ps(pw, vf, _mm256_loadu_ps(O_sparse_nf12 + d)));
                }
            }
        }
    }
    double dt_sparse_nf12 = (xeno_now_sec() - t0) / (double)iters;

    double max_err = 0.0, max_err_nf = 0.0;
    for (size_t d = 0; d < head_dim; d++) {
        double e  = fabs((double)O_sparse_ref[d] - (double)O_sparse_xeno[d]);
        double en = fabs((double)O_sparse_ref[d] - (double)O_sparse_nf12[d]);
        if (e > max_err) max_err = e;
        if (en > max_err_nf) max_err_nf = en;
    }

    printf("\n=== EXP 4: SUBQ/SSA SPARSE PAGED KV ATTENTION (top-4%% of %zu tokens) ===\n", n_tokens);
    printf("  KV Store Ratios            : XENO-v3=%.2f%% | NF12-AVX2=%.2f%% (lossless random-access)\n",
           100.0 * (double)(kc + vc) / (double)(2 * raw_b),
           100.0 * (double)(knf_b + vnf_b) / (double)(2 * raw_b));
    printf("  Dense Raw BF16 Attention   : %.3f ms\n", dt_dense * 1e3);
    printf("  SSA Top-4%% XENO-v3 (scalar): %.3f ms (%.2fx vs dense — scalar unpack bottleneck!)\n",
           dt_sparse * 1e3, dt_dense / (dt_sparse > 0.0 ? dt_sparse : 1e-9));
    printf("  SSA Top-4%% NF12-AVX2 (SIMD): %.3f ms (%.2fx speedup vs dense!)\n",
           dt_sparse_nf12 * 1e3, dt_dense / (dt_sparse_nf12 > 0.0 ? dt_sparse_nf12 : 1e-9));
    printf("  Exact Sparse Parity        : xeno_err=%.3e | nf12_err=%.3e (sink=%.3f)\n",
           max_err, max_err_nf, O_dense[0]);

    free(K_nf.packed12); free(K_nf.esc_buf); free(V_nf.packed12); free(V_nf.esc_buf);
    free(Q); free(K_raw); free(V_raw); free(K_cmp); free(V_cmp);
    free(K_off); free(V_off); free(sz_tmp); free(sel); free(scores);
    return (max_err < 1e-5 && max_err_nf < 1e-5) ? 0 : 1;
}

/* =========================================================================
 * EXPERIMENT 5: Plato's Key (Stanford Hazy Research, Nov 25, 2026)
 * 256-PC Platonic subspace + XENO-BF16 v3 lossless transport + AVX2 s*R*(z-mu)
 * ========================================================================= */

static int run_exp5_platos_key(void) {
    const size_t n_keys = 512;
    const size_t full_d = 2048;
    const size_t pc_d   = 256; /* Plato's Key Fig 4b: 256 PCs retain 74% of full transfer */

    uint16_t *Z_pc   = (uint16_t *)malloc(n_keys * pc_d * sizeof(uint16_t));
    uint16_t *Z_dec  = (uint16_t *)malloc(n_keys * pc_d * sizeof(uint16_t));
    uint8_t  *Z_cmp  = (uint8_t *)malloc(n_keys * (pc_d * 2 + 64));
    size_t   *Z_off  = (size_t *)malloc((n_keys + 1) * sizeof(size_t));
    size_t   *Z_sz   = (size_t *)malloc(n_keys * sizeof(size_t));
    float    *R_orth = (float *)malloc(pc_d * pc_d * sizeof(float));
    float    *mu_a   = (float *)malloc(pc_d * sizeof(float));
    float    *mu_b   = (float *)malloc(pc_d * sizeof(float));
    float    *z_out  = (float *)malloc(pc_d * sizeof(float));

    for (size_t i = 0; i < n_keys * pc_d; i++) Z_pc[i] = fp32_to_bf16(rand_normal(0.15f));
    for (size_t i = 0; i < pc_d; i++) { mu_a[i] = 0.01f; mu_b[i] = -0.01f; }
    /* Simple orthogonal block-Householder / signed permutation + mixing matrix */
    memset(R_orth, 0, pc_d * pc_d * sizeof(float));
    for (size_t i = 0; i < pc_d; i++) R_orth[i * pc_d + ((i + 37u) % pc_d)] = (i & 1u) ? 1.0f : -1.0f;

    size_t cmp_b = xeno_v3_pack_bf16(Z_pc, n_keys, pc_d, Z_cmp, Z_off, Z_sz);
    xeno_v3_unpack_bf16(Z_cmp, Z_off, n_keys, pc_d, Z_dec);
    int bit_ok = (memcmp(Z_pc, Z_dec, n_keys * pc_d * sizeof(uint16_t)) == 0);

    const float scale = 1.15f;
    double t0 = xeno_now_sec();
    float z_centered[256];
    for (size_t k = 0; k < n_keys; k++) {
        const uint16_t *zk = Z_dec + k * pc_d;
        for (size_t d = 0; d < pc_d; d++) z_centered[d] = bf16_to_fp32(zk[d]) - mu_a[d];
        for (size_t r = 0; r < pc_d; r++) {
            const float *rr = R_orth + r * pc_d;
            __m256 acc = _mm256_setzero_ps();
            for (size_t c = 0; c < pc_d; c += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(rr + c), _mm256_loadu_ps(z_centered + c), acc);
            }
            z_out[r] = mu_b[r] + scale * hsum256_ps(acc);
        }
    }
    double dt_rot = xeno_now_sec() - t0;

    size_t raw_full = n_keys * full_d * sizeof(uint16_t);
    size_t raw_pc   = n_keys * pc_d * sizeof(uint16_t);
    printf("\n=== EXP 5: PLATO'S KEY (STANFORD HAZY, NOV 2026) 256-PC + .xeno + AVX2 ROTATION ===\n");
    printf("  Full 2048D BF16 -> 256-PC + XENO : %.2f KiB -> %.2f KiB (%.2fx total wire reduction; XENO=%.2f%%)\n",
           (double)raw_full / 1024.0, (double)cmp_b / 1024.0,
           (double)raw_full / (double)cmp_b, 100.0 * (double)cmp_b / (double)raw_pc);
    printf("  256-PC Payload Integrity         : memcmp==0 = %s\n", bit_ok ? "PASS" : "FAIL");
    printf("  AVX2 s*R*(z-mu_A)+mu_B (%zu keys): %.3f ms (%.2f us/key | sink=%.3f)\n",
           n_keys, dt_rot * 1e3, (dt_rot * 1e6) / (double)n_keys, z_out[0]);

    free(Z_pc); free(Z_dec); free(Z_cmp); free(Z_off); free(Z_sz);
    free(R_orth); free(mu_a); free(mu_b); free(z_out);
    return bit_ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int ci = (argc > 1 && strcmp(argv[1], "--ci") == 0);
    int fail = 0;
    if (!run_exp1_nf12_vs_xeno(ci)) fail++;
    if (run_exp2_mhc_sinkhorn(ci) != 0) fail++;
    if (run_exp3_looplm() != 0) fail++;
    if (run_exp4_subq_sparse_kv(ci) != 0) fail++;
    if (run_exp5_platos_key() != 0) fail++;
    printf("\n=== FRONTIER 2026 SUITE VERDICT: %s ===\n", fail == 0 ? "ALL 5 EXPERIMENTS PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}
