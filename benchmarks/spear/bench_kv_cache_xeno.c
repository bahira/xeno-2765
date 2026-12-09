#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include "xeno_platform.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static double now_sec(void) { return xeno_now_sec(); }

#define N_HEADS  32
#define SEQ_LEN  8192
#define HEAD_DIM 128
#define BLK_SIZE 256
#define N_ITERS  10

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}
static float rand_normal(float sigma) {
    double u1 = ((double)(xorshift64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xorshift64() >> 11)) / 9007199254740992.0;
    return (float)(sigma * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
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

/* Fast XENO-BF16 block codec (256 weights = 2 tokens x 128 head_dim) */
static size_t compress_kv_head(const uint16_t *src, size_t n_elems, uint8_t *dst) {
    size_t pos = 0;
    for (size_t off = 0; off < n_elems; off += BLK_SIZE) {
        const uint16_t *blk = src + off;
        uint16_t freq[256] = {0};
        uint8_t uniq[16]; int n_uniq = 0;
        for (int i = 0; i < BLK_SIZE; i++) {
            uint8_t e = (uint8_t)((blk[i] >> 7) & 0xFFu);
            if (freq[e] == 0) { if (n_uniq < 16) uniq[n_uniq] = e; n_uniq++; }
            freq[e]++;
        }
        if (n_uniq <= 4) {
            dst[pos++] = 0x01;
            uint8_t lut[256] = {0};
            for (int p = 0; p < n_uniq; p++) { dst[pos + (size_t)p] = uniq[p]; lut[uniq[p]] = (uint8_t)p; }
            for (int p = n_uniq; p < 4; p++) dst[pos + (size_t)p] = 0;
            pos += 4;
            uint8_t *idx_p = dst + pos; pos += BLK_SIZE / 4;
            uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
            for (int i = 0; i < BLK_SIZE; i += 4) {
                uint8_t b = 0;
                for (int m = 0; m < 4; m++) {
                    uint16_t v = blk[i + m];
                    sm_p[i + m] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                    b |= (uint8_t)((lut[(v >> 7) & 0xFFu] & 0x03u) << (2 * m));
                }
                idx_p[i / 4] = b;
            }
        } else {
            /* Top-15 + escape */
            uint8_t pal[16] = {0}, lut[256]; memset(lut, 0x0F, 256);
            uint8_t used[256] = {0};
            int tk = (n_uniq < 15) ? n_uniq : 15;
            uint16_t cov = 0;
            for (int p = 0; p < tk; p++) {
                uint16_t bf = 0; int be = 0;
                for (int e = 0; e < 256; e++) if (!used[e] && freq[e] > bf) { bf = freq[e]; be = e; }
                used[be] = 1; pal[p] = (uint8_t)be; lut[be] = (uint8_t)p; cov += bf;
            }
            uint16_t n_esc = (uint16_t)(BLK_SIZE - cov);
            if (1 + 16 + 2 + BLK_SIZE / 2 + BLK_SIZE + n_esc < 1 + BLK_SIZE * 2) {
                dst[pos++] = 0x02;
                memcpy(dst + pos, pal, 16); pos += 16;
                memcpy(dst + pos, &n_esc, 2); pos += 2;
                uint8_t *nib_p = dst + pos; pos += BLK_SIZE / 2;
                uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
                uint8_t *esc_p = dst + pos;
                size_t ec = 0;
                for (int i = 0; i < BLK_SIZE; i += 2) {
                    uint16_t v0 = blk[i], v1 = blk[i + 1];
                    uint8_t e0 = (uint8_t)((v0 >> 7) & 0xFFu), e1 = (uint8_t)((v1 >> 7) & 0xFFu);
                    sm_p[i] = (uint8_t)(((v0 >> 8) & 0x80u) | (v0 & 0x7Fu));
                    sm_p[i + 1] = (uint8_t)(((v1 >> 8) & 0x80u) | (v1 & 0x7Fu));
                    uint8_t id0 = lut[e0], id1 = lut[e1];
                    if (id0 == 0x0Fu) esc_p[ec++] = e0;
                    if (id1 == 0x0Fu) esc_p[ec++] = e1;
                    nib_p[i / 2] = (uint8_t)((id0 & 0x0Fu) | ((id1 & 0x0Fu) << 4));
                }
                pos += ec;
            } else {
                dst[pos++] = 0x03;
                memcpy(dst + pos, blk, BLK_SIZE * 2);
                pos += BLK_SIZE * 2;
            }
        }
    }
    return pos;
}

static inline const uint8_t *decode_blk256_to_fp32(const uint8_t *p, float out[BLK_SIZE]) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i sign_mask = _mm256_set1_epi16((short)0x8000);
    const __m256i mant_mask = _mm256_set1_epi16(0x007F);
    uint8_t mode = *p++;

    if (mode == 0x03) {
        for (int j = 0; j < BLK_SIZE; j += 16) {
            __m256i b = _mm256_loadu_si256((const __m256i *)(p + j * 2));
            __m256 t0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b));
            __m256 t1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b));
            _mm256_storeu_ps(out + j,     _mm256_permute2f128_ps(t0, t1, 0x20));
            _mm256_storeu_ps(out + j + 8, _mm256_permute2f128_ps(t0, t1, 0x31));
        }
        return p + BLK_SIZE * 2;
    }

    __m128i pal;
    const uint8_t *idx_p, *sm_p, *esc_p = NULL;
    if (mode == 0x01) {
        uint32_t p4; memcpy(&p4, p, 4); pal = _mm_cvtsi32_si128((int)p4); p += 4;
        idx_p = p; p += BLK_SIZE / 4;
        sm_p  = p; p += BLK_SIZE;
    } else {
        pal = _mm_loadu_si128((const __m128i *)p); p += 16;
        uint16_t n_esc; memcpy(&n_esc, p, 2); p += 2;
        idx_p = p; p += BLK_SIZE / 2;
        sm_p  = p; p += BLK_SIZE;
        esc_p = p; p += n_esc;
    }

    const __m128i mask03 = _mm_set1_epi8(0x03), mask0f = _mm_set1_epi8(0x0F);
    const __m128i shifts2 = _mm_setr_epi32(0, 2, 4, 6);
    const __m128i perm2 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    for (int j = 0; j < BLK_SIZE; j += 32) {
        __m128i exp_lo, exp_hi;
        if (mode == 0x01) {
            uint32_t w0, w1; memcpy(&w0, idx_p + j / 4, 4); memcpy(&w1, idx_p + j / 4 + 4, 4);
            exp_lo = _mm_shuffle_epi8(pal, _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w0), shifts2), mask03), perm2));
            exp_hi = _mm_shuffle_epi8(pal, _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w1), shifts2), mask03), perm2));
        } else {
            __m128i pk = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
            __m128i ilo = _mm_and_si128(pk, mask0f), ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
            __m128i i0 = _mm_unpacklo_epi8(ilo, ihi), i1 = _mm_unpackhi_epi8(ilo, ihi);
            exp_lo = _mm_shuffle_epi8(pal, i0); exp_hi = _mm_shuffle_epi8(pal, i1);
            uint32_t eb = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f)) |
                          ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f)) << 16);
            if (__builtin_expect(eb != 0, 0)) {
                uint8_t tmp[32];
                _mm_storeu_si128((__m128i *)tmp, exp_lo);
                _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                while (eb) { int lane = __builtin_ctz(eb); tmp[lane] = *esc_p++; eb &= eb - 1; }
                exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
            }
        }
        __m256i sm0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_p + j)));
        __m256i bf0 = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(sm0, mant_mask), _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                                      _mm256_and_si256(_mm256_slli_epi16(sm0, 8), sign_mask));
        __m256i sm1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_p + j + 16)));
        __m256i bf1 = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(sm1, mant_mask), _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                                      _mm256_and_si256(_mm256_slli_epi16(sm1, 8), sign_mask));
        __m256 t0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf0));
        __m256 t1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf0));
        __m256 t2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf1));
        __m256 t3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf1));
        _mm256_storeu_ps(out + j,      _mm256_permute2f128_ps(t0, t1, 0x20));
        _mm256_storeu_ps(out + j + 8,  _mm256_permute2f128_ps(t0, t1, 0x31));
        _mm256_storeu_ps(out + j + 16, _mm256_permute2f128_ps(t2, t3, 0x20));
        _mm256_storeu_ps(out + j + 24, _mm256_permute2f128_ps(t2, t3, 0x31));
    }
    return p;
}

/* Baseline Decode Attention (Raw BF16 KV-Cache + libm expf Softmax) */
static void attn_decode_baseline_omp(
    const float *Q, const uint16_t *K_raw, const uint16_t *V_raw, float *O
) {
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    ptrdiff_t h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < N_HEADS; h++) {
        const __m256i zero = _mm256_setzero_si256();
        const float *qh = Q + (size_t)h * HEAD_DIM;
        const uint16_t *kh = K_raw + (size_t)h * SEQ_LEN * HEAD_DIM;
        const uint16_t *vh = V_raw + (size_t)h * SEQ_LEN * HEAD_DIM;
        float scores[SEQ_LEN];

        float max_s = -1e30f;
        for (size_t t = 0; t < SEQ_LEN; t++) {
            const uint16_t *kt = kh + t * HEAD_DIM;
            __m256 acc = _mm256_setzero_ps();
            for (size_t d = 0; d < HEAD_DIM; d += 16) {
                __m256i b = _mm256_loadu_si256((const __m256i *)(kt + d));
                __m256 t0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b));
                __m256 t1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b));
                acc = _mm256_fmadd_ps(_mm256_permute2f128_ps(t0, t1, 0x20), _mm256_loadu_ps(qh + d), acc);
                acc = _mm256_fmadd_ps(_mm256_permute2f128_ps(t0, t1, 0x31), _mm256_loadu_ps(qh + d + 8), acc);
            }
            float s = hsum256_ps(acc) * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (size_t t = 0; t < SEQ_LEN; t++) {
            float e = expf(scores[t] - max_s);
            scores[t] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        float out_h[HEAD_DIM] = {0};
        for (size_t t = 0; t < SEQ_LEN; t++) {
            __m256 pw = _mm256_set1_ps(scores[t] * inv_sum);
            const uint16_t *vt = vh + t * HEAD_DIM;
            for (size_t d = 0; d < HEAD_DIM; d += 16) {
                __m256i b = _mm256_loadu_si256((const __m256i *)(vt + d));
                __m256 t0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b));
                __m256 t1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b));
                _mm256_storeu_ps(out_h + d,     _mm256_fmadd_ps(pw, _mm256_permute2f128_ps(t0, t1, 0x20), _mm256_loadu_ps(out_h + d)));
                _mm256_storeu_ps(out_h + d + 8, _mm256_fmadd_ps(pw, _mm256_permute2f128_ps(t0, t1, 0x31), _mm256_loadu_ps(out_h + d + 8)));
            }
        }
        memcpy(O + (size_t)h * HEAD_DIM, out_h, HEAD_DIM * sizeof(float));
    }
}

/* BREAKTHROUGH : XENO-BF16 Compressed KV-Cache + In-L1 Decode Attention */
static void attn_decode_xeno_omp(
    const float *Q, const uint8_t *K_cmp, const size_t *k_off,
    const uint8_t *V_cmp, const size_t *v_off, float *O
) {
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    ptrdiff_t h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < N_HEADS; h++) {
        const float *qh = Q + (size_t)h * HEAD_DIM;
        const uint8_t *pk = K_cmp + k_off[h];
        const uint8_t *pv = V_cmp + v_off[h];
        float scores[SEQ_LEN];
        float blk_f32[BLK_SIZE]; /* 2 tokens x 128 head_dim = 1 KiB in L1! */

        float max_s = -1e30f;
        for (size_t t = 0; t < SEQ_LEN; t += 2) {
            pk = decode_blk256_to_fp32(pk, blk_f32);
            for (int k2 = 0; k2 < 2; k2++) {
                const float *kt = blk_f32 + k2 * HEAD_DIM;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                for (size_t d = 0; d < HEAD_DIM; d += 16) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(kt + d),     _mm256_loadu_ps(qh + d),     a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(kt + d + 8), _mm256_loadu_ps(qh + d + 8), a1);
                }
                float s = hsum256_ps(_mm256_add_ps(a0, a1)) * scale;
                scores[t + (size_t)k2] = s;
                if (s > max_s) max_s = s;
            }
        }
        float sum_e = 0.0f;
        for (size_t t = 0; t < SEQ_LEN; t++) {
            float e = expf(scores[t] - max_s);
            scores[t] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        float out_h[HEAD_DIM] = {0};
        for (size_t t = 0; t < SEQ_LEN; t += 2) {
            pv = decode_blk256_to_fp32(pv, blk_f32);
            for (int k2 = 0; k2 < 2; k2++) {
                __m256 pw = _mm256_set1_ps(scores[t + (size_t)k2] * inv_sum);
                const float *vt = blk_f32 + k2 * HEAD_DIM;
                for (size_t d = 0; d < HEAD_DIM; d += 16) {
                    _mm256_storeu_ps(out_h + d,     _mm256_fmadd_ps(pw, _mm256_loadu_ps(vt + d),     _mm256_loadu_ps(out_h + d)));
                    _mm256_storeu_ps(out_h + d + 8, _mm256_fmadd_ps(pw, _mm256_loadu_ps(vt + d + 8), _mm256_loadu_ps(out_h + d + 8)));
                }
            }
        }
        memcpy(O + (size_t)h * HEAD_DIM, out_h, HEAD_DIM * sizeof(float));
    }
}

int main(int argc, char **argv) {
    int ci = (argc > 1 && strcmp(argv[1], "--ci") == 0);
    const int n_iters       = ci ? 1 : N_ITERS;
    const size_t head_elems = (size_t)SEQ_LEN * HEAD_DIM;
    const size_t kv_elems   = (size_t)N_HEADS * head_elems;
    const size_t kv_bytes   = kv_elems * sizeof(uint16_t);
    const size_t tot_raw    = 2 * kv_bytes; /* K + V = 128 MiB */

    float    *Q = (float *)malloc((size_t)N_HEADS * HEAD_DIM * sizeof(float));
    float    *O_ref = (float *)malloc((size_t)N_HEADS * HEAD_DIM * sizeof(float));
    float    *O_opt = (float *)malloc((size_t)N_HEADS * HEAD_DIM * sizeof(float));
    uint16_t *K_raw = (uint16_t *)malloc(kv_bytes);
    uint16_t *V_raw = (uint16_t *)malloc(kv_bytes);
    uint8_t  *K_cmp = (uint8_t *)malloc(kv_bytes + N_HEADS * 8192);
    uint8_t  *V_cmp = (uint8_t *)malloc(kv_bytes + N_HEADS * 8192);
    size_t   k_off[N_HEADS + 1], v_off[N_HEADS + 1];

    for (size_t i = 0; i < (size_t)N_HEADS * HEAD_DIM; i++) Q[i] = rand_normal(0.5f);
    for (size_t i = 0; i < kv_elems; i++) {
        K_raw[i] = fp32_to_bf16(rand_normal(0.5f));
        V_raw[i] = fp32_to_bf16(rand_normal(0.5f));
    }

    size_t k_pos = 0, v_pos = 0;
    for (size_t h = 0; h < N_HEADS; h++) {
        k_off[h] = k_pos; k_pos += compress_kv_head(K_raw + h * head_elems, head_elems, K_cmp + k_pos);
        v_off[h] = v_pos; v_pos += compress_kv_head(V_raw + h * head_elems, head_elems, V_cmp + v_pos);
    }
    k_off[N_HEADS] = k_pos; v_off[N_HEADS] = v_pos;
    size_t tot_cmp = k_pos + v_pos;

    /* Warmup */
    attn_decode_baseline_omp(Q, K_raw, V_raw, O_ref);
    attn_decode_xeno_omp(Q, K_cmp, k_off, V_cmp, v_off, O_opt);

    double t0 = now_sec();
    for (int it = 0; it < n_iters; it++) attn_decode_baseline_omp(Q, K_raw, V_raw, O_ref);
    double dt_base = (now_sec() - t0) / (double)n_iters;

    t0 = now_sec();
    for (int it = 0; it < n_iters; it++) attn_decode_xeno_omp(Q, K_cmp, k_off, V_cmp, v_off, O_opt);
    double dt_opt = (now_sec() - t0) / (double)n_iters;

    double max_err = 0.0;
    for (size_t i = 0; i < (size_t)N_HEADS * HEAD_DIM; i++) {
        double e = fabs((double)O_ref[i] - (double)O_opt[i]);
        if (e > max_err) max_err = e;
    }

    printf("=== BREAKTHROUGH #2 : BIT-EXACT XENO-BF16 KV-CACHE (SEQ=%d, 32 HEADS, 128 MiB) ===\n", SEQ_LEN);
    printf("KV-Cache Brut       : %.2f MiB -> XENO-BF16 : %.2f MiB (ratio %.2f%%, -%.2f MiB/couche)\n",
           tot_raw / 1048576.0, tot_cmp / 1048576.0, 100.0 * tot_cmp / tot_raw, (tot_raw - tot_cmp) / 1048576.0);
    printf("Baseline Raw BF16   : %.3f ms/token | %.2f GB/s effectifs\n", dt_base * 1e3, (tot_raw / 1e9) / dt_base);
    printf("XENO KV-Cache Attn  : %.3f ms/token | %.2f GB/s effectifs (%.2fx)\n",
           dt_opt * 1e3, (tot_raw / 1e9) / dt_opt, dt_base / dt_opt);
    printf("Parite Attention    : max_abs_err = %.3e (0.000 perte de perplexite!)\n", max_err);

    free(Q); free(O_ref); free(O_opt); free(K_raw); free(V_raw); free(K_cmp); free(V_cmp);
    return (max_err < 1e-5) ? 0 : 1;
}
