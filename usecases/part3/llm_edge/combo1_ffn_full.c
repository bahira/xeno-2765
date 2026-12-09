#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#define HIDDEN_DIM 4096
#define INTER_DIM  11264
#define BLK_SIZE   512
#define N_ITERS    10

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_state = x;
}

static float rand_normal(float sigma) {
    double u1 = ((double)(xorshift64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xorshift64() >> 11)) / 9007199254740992.0;
    return (float)(sigma * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static size_t compress_bf16_matrix(
    const uint16_t *w, size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets
) {
    size_t out_pos = 0;
    for (size_t r = 0; r < rows; r++) {
        row_offsets[r] = out_pos;
        const uint16_t *row = w + r * cols;
        for (size_t c = 0; c < cols; c += BLK_SIZE) {
            uint8_t lo_buf[BLK_SIZE];
            uint8_t pal[16] = {0};
            uint8_t idx_buf[BLK_SIZE];
            int n_uniq = 0;
            int overflow = 0;

            for (int i = 0; i < BLK_SIZE; i++) {
                uint16_t v = row[c + i];
                uint8_t hi = (uint8_t)(v >> 8);
                lo_buf[i]  = (uint8_t)(v & 0xFFu);

                if (!overflow) {
                    int found = -1;
                    for (int p = 0; p < n_uniq; p++) {
                        if (pal[p] == hi) { found = p; break; }
                    }
                    if (found >= 0) {
                        idx_buf[i] = (uint8_t)found;
                    } else if (n_uniq < 16) {
                        pal[n_uniq] = hi;
                        idx_buf[i] = (uint8_t)n_uniq;
                        n_uniq++;
                    } else {
                        overflow = 1;
                    }
                }
            }

            if (!overflow && n_uniq == 1) {
                dst[out_pos++] = 0x00;
                dst[out_pos++] = pal[0];
                memcpy(dst + out_pos, lo_buf, BLK_SIZE);
                out_pos += BLK_SIZE;
            } else if (!overflow) {
                dst[out_pos++] = 0x01;
                memcpy(dst + out_pos, pal, 16);
                out_pos += 16;
                for (int i = 0; i < BLK_SIZE; i += 2) {
                    dst[out_pos++] = (uint8_t)((idx_buf[i] & 0x0Fu) | ((idx_buf[i + 1] & 0x0Fu) << 4));
                }
                memcpy(dst + out_pos, lo_buf, BLK_SIZE);
                out_pos += BLK_SIZE;
            } else {
                dst[out_pos++] = 0x02;
                memcpy(dst + out_pos, row + c, BLK_SIZE * sizeof(uint16_t));
                out_pos += BLK_SIZE * sizeof(uint16_t);
            }
        }
    }
    row_offsets[rows] = out_pos;
    return out_pos;
}

static void decompress_bf16_matrix(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
) {
    ptrdiff_t r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        const uint8_t *p = src + row_offsets[r];
        uint16_t *dst_row = out + (size_t)r * cols;
        for (size_t c = 0; c < cols; c += BLK_SIZE) {
            uint8_t mode = *p++;
            if (mode == 0x00) {
                uint16_t hi = (uint16_t)(*p++) << 8;
                for (int i = 0; i < BLK_SIZE; i++) dst_row[c + i] = hi | (uint16_t)p[i];
                p += BLK_SIZE;
            } else if (mode == 0x01) {
                const uint8_t *pal = p; p += 16;
                const uint8_t *nib = p; p += BLK_SIZE / 2;
                const uint8_t *lo_ptr = p; p += BLK_SIZE;
                for (int i = 0; i < BLK_SIZE; i += 2) {
                    uint8_t b = nib[i / 2];
                    dst_row[c + i]     = ((uint16_t)pal[b & 0x0Fu] << 8)        | (uint16_t)lo_ptr[i];
                    dst_row[c + i + 1] = ((uint16_t)pal[(b >> 4) & 0x0Fu] << 8) | (uint16_t)lo_ptr[i + 1];
                }
            } else {
                memcpy(dst_row + c, p, BLK_SIZE * sizeof(uint16_t));
                p += BLK_SIZE * sizeof(uint16_t);
            }
        }
    }
}

/* Kernel SPEAR v2 exp2 minimax-5 + RCP-NR */
static inline __m256 spear_silu_avx2(__m256 x) {
    const __m256 neg_log2e = _mm256_set1_ps(-1.4426950408889634f);
    const __m256 zmin      = _mm256_set1_ps(-126.0f);
    const __m256 zmax      = _mm256_set1_ps(126.0f);
    const __m256 c0        = _mm256_set1_ps(1.00000000f);
    const __m256 c1        = _mm256_set1_ps(0.69314718f);
    const __m256 c2        = _mm256_set1_ps(0.24022651f);
    const __m256 c3        = _mm256_set1_ps(0.05550411f);
    const __m256 c4        = _mm256_set1_ps(0.00961813f);
    const __m256 c5        = _mm256_set1_ps(0.00133336f);
    const __m256i bias127  = _mm256_set1_epi32(127);
    const __m256 two       = _mm256_set1_ps(2.0f);

    __m256 z = _mm256_max_ps(zmin, _mm256_min_ps(zmax, _mm256_mul_ps(x, neg_log2e)));
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(z, n);

    __m256 p = _mm256_fmadd_ps(c5, f, c4);
    p = _mm256_fmadd_ps(p, f, c3);
    p = _mm256_fmadd_ps(p, f, c2);
    p = _mm256_fmadd_ps(p, f, c1);
    p = _mm256_fmadd_ps(p, f, c0);

    __m256i ni    = _mm256_add_epi32(_mm256_cvtps_epi32(n), bias127);
    __m256  pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    __m256  e     = _mm256_mul_ps(p, pow2n);

    __m256 denom = _mm256_add_ps(c0, e);
    __m256 r0    = _mm256_rcp_ps(denom);
    __m256 r1    = _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, two));
    return _mm256_mul_ps(x, r1);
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

static inline void gemv4_raw_bf16(
    const uint16_t *w, size_t base_r, size_t cols,
    const float *x, __m256i zero, float out_dots[4]
) {
    const uint16_t *r0 = w + (base_r + 0) * cols;
    const uint16_t *r1 = w + (base_r + 1) * cols;
    const uint16_t *r2 = w + (base_r + 2) * cols;
    const uint16_t *r3 = w + (base_r + 3) * cols;

    __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps();
    __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps();
    __m256 a0_2 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps();
    __m256 a0_3 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();

    for (size_t c = 0; c < cols; c += 16) {
        __m256 x0  = _mm256_loadu_ps(x + c);
        __m256 x1  = _mm256_loadu_ps(x + c + 8);
        __m256 xp0 = _mm256_permute2f128_ps(x0, x1, 0x20);
        __m256 xp1 = _mm256_permute2f128_ps(x0, x1, 0x31);

        __m256i b0 = _mm256_loadu_si256((const __m256i *)(r0 + c));
        a0_0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b0)), xp0, a0_0);
        a1_0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b0)), xp1, a1_0);

        __m256i b1 = _mm256_loadu_si256((const __m256i *)(r1 + c));
        a0_1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b1)), xp0, a0_1);
        a1_1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b1)), xp1, a1_1);

        __m256i b2 = _mm256_loadu_si256((const __m256i *)(r2 + c));
        a0_2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b2)), xp0, a0_2);
        a1_2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b2)), xp1, a1_2);

        __m256i b3 = _mm256_loadu_si256((const __m256i *)(r3 + c));
        a0_3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b3)), xp0, a0_3);
        a1_3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b3)), xp1, a1_3);
    }

    out_dots[0] = hsum256_ps(_mm256_add_ps(a0_0, a1_0));
    out_dots[1] = hsum256_ps(_mm256_add_ps(a0_1, a1_1));
    out_dots[2] = hsum256_ps(_mm256_add_ps(a0_2, a1_2));
    out_dots[3] = hsum256_ps(_mm256_add_ps(a0_3, a1_3));
}

static void ffn_baseline_omp(
    const uint16_t *w_gate, const uint16_t *w_up, const uint16_t *w_down,
    const float *x, float *h, float *y, size_t hidden_dim, size_t inter_dim
) {
    #pragma omp parallel
    {
        const __m256i zero = _mm256_setzero_si256();
        ptrdiff_t r;

        #pragma omp for schedule(static)
        for (r = 0; r < (ptrdiff_t)inter_dim; r += 16) {
            for (size_t sub = 0; sub < 16; sub += 4) {
                size_t base_r = (size_t)r + sub;
                float g[4], u[4];
                gemv4_raw_bf16(w_gate, base_r, hidden_dim, x, zero, g);
                gemv4_raw_bf16(w_up,   base_r, hidden_dim, x, zero, u);
                for (int k = 0; k < 4; k++) {
                    h[base_r + (size_t)k] = (g[k] / (1.0f + expf(-g[k]))) * u[k];
                }
            }
        }

        #pragma omp for schedule(static)
        for (r = 0; r < (ptrdiff_t)hidden_dim; r += 16) {
            for (size_t sub = 0; sub < 16; sub += 4) {
                size_t base_r = (size_t)r + sub;
                gemv4_raw_bf16(w_down, base_r, inter_dim, h, zero, &y[base_r]);
            }
        }
    }
}

static inline void decode_fma_32_mode1(
    const uint8_t *nib_j, const uint8_t *lo_j,
    __m128i pal, __m128i mask0f, __m256i zero,
    __m256 xp0, __m256 xp1, __m256 xp2, __m256 xp3,
    __m256 *acc0, __m256 *acc1
) {
    __m128i pk  = _mm_loadu_si128((const __m128i *)nib_j);
    __m128i ilo = _mm_and_si128(pk, mask0f);
    __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
    __m128i he  = _mm_shuffle_epi8(pal, ilo);
    __m128i ho  = _mm_shuffle_epi8(pal, ihi);

    __m128i hi_0_15  = _mm_unpacklo_epi8(he, ho);
    __m128i hi_16_31 = _mm_unpackhi_epi8(he, ho);
    __m256i hi256    = _mm256_inserti128_si256(_mm256_castsi128_si256(hi_0_15), hi_16_31, 1);
    __m256i lo256    = _mm256_loadu_si256((const __m256i *)lo_j);

    __m256i bf_0_15  = _mm256_unpacklo_epi8(lo256, hi256);
    __m256i bf_16_31 = _mm256_unpackhi_epi8(lo256, hi256);

    __m256 wf0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_0_15));
    __m256 wf1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_0_15));
    __m256 wf2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf_16_31));
    __m256 wf3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf_16_31));

    *acc0 = _mm256_fmadd_ps(wf0, xp0, *acc0);
    *acc1 = _mm256_fmadd_ps(wf1, xp1, *acc1);
    *acc0 = _mm256_fmadd_ps(wf2, xp2, *acc0);
    *acc1 = _mm256_fmadd_ps(wf3, xp3, *acc1);
}

static inline const uint8_t *eval_block_512(
    const uint8_t *p, const float *x_blk,
    __m128i mask0f, __m256i zero,
    __m256 *acc0, __m256 *acc1
) {
    uint8_t mode = *p++;
    if (mode == 0x01) {
        __m128i pal = _mm_loadu_si128((const __m128i *)p); p += 16;
        const uint8_t *nib = p; p += BLK_SIZE / 2;
        const uint8_t *lo_ptr = p; p += BLK_SIZE;
        for (int j = 0; j < BLK_SIZE; j += 32) {
            const float *xp = x_blk + j;
            __m256 x0 = _mm256_loadu_ps(xp), x1 = _mm256_loadu_ps(xp + 8);
            __m256 x2 = _mm256_loadu_ps(xp + 16), x3 = _mm256_loadu_ps(xp + 24);
            decode_fma_32_mode1(
                nib + j / 2, lo_ptr + j, pal, mask0f, zero,
                _mm256_permute2f128_ps(x0, x2, 0x20), _mm256_permute2f128_ps(x0, x2, 0x31),
                _mm256_permute2f128_ps(x1, x3, 0x20), _mm256_permute2f128_ps(x1, x3, 0x31),
                acc0, acc1
            );
        }
    } else if (mode == 0x00) {
        __m256i hi256 = _mm256_set1_epi8((char)(*p++));
        const uint8_t *lo_ptr = p; p += BLK_SIZE;
        for (int j = 0; j < BLK_SIZE; j += 32) {
            const float *xp = x_blk + j;
            __m256 x0 = _mm256_loadu_ps(xp), x1 = _mm256_loadu_ps(xp + 8);
            __m256 x2 = _mm256_loadu_ps(xp + 16), x3 = _mm256_loadu_ps(xp + 24);
            __m256i lo256 = _mm256_loadu_si256((const __m256i *)(lo_ptr + j));
            __m256i bf0 = _mm256_unpacklo_epi8(lo256, hi256);
            __m256i bf1 = _mm256_unpackhi_epi8(lo256, hi256);
            *acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf0)), _mm256_permute2f128_ps(x0, x2, 0x20), *acc0);
            *acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf0)), _mm256_permute2f128_ps(x0, x2, 0x31), *acc1);
            *acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf1)), _mm256_permute2f128_ps(x1, x3, 0x20), *acc0);
            *acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf1)), _mm256_permute2f128_ps(x1, x3, 0x31), *acc1);
        }
    } else {
        const uint16_t *raw = (const uint16_t *)p;
        p += BLK_SIZE * sizeof(uint16_t);
        for (int j = 0; j < BLK_SIZE; j += 16) {
            const float *xp = x_blk + j;
            __m256 x0 = _mm256_loadu_ps(xp), x1 = _mm256_loadu_ps(xp + 8);
            __m256i b = _mm256_loadu_si256((const __m256i *)(raw + j));
            *acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b)), _mm256_permute2f128_ps(x0, x1, 0x20), *acc0);
            *acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b)), _mm256_permute2f128_ps(x0, x1, 0x31), *acc1);
        }
    }
    return p;
}

static inline void gemv4_xeno_bf16(
    const uint8_t *w_comp, const size_t *row_offsets,
    size_t base_r, size_t cols, const float *x,
    __m128i mask0f, __m256i zero, float out_dots[4]
) {
    const uint8_t *p0 = w_comp + row_offsets[base_r + 0];
    const uint8_t *p1 = w_comp + row_offsets[base_r + 1];
    const uint8_t *p2 = w_comp + row_offsets[base_r + 2];
    const uint8_t *p3 = w_comp + row_offsets[base_r + 3];

    __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps();
    __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps();
    __m256 a0_2 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps();
    __m256 a0_3 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();

    for (size_t c = 0; c < cols; c += BLK_SIZE) {
        if ((p0[0] & p1[0] & p2[0] & p3[0]) == 0x01 &&
            (p0[0] | p1[0] | p2[0] | p3[0]) == 0x01) {
            __m128i pal0 = _mm_loadu_si128((const __m128i *)(p0 + 1));
            __m128i pal1 = _mm_loadu_si128((const __m128i *)(p1 + 1));
            __m128i pal2 = _mm_loadu_si128((const __m128i *)(p2 + 1));
            __m128i pal3 = _mm_loadu_si128((const __m128i *)(p3 + 1));
            const uint8_t *nib0 = p0 + 17, *lo0 = p0 + 17 + BLK_SIZE / 2;
            const uint8_t *nib1 = p1 + 17, *lo1 = p1 + 17 + BLK_SIZE / 2;
            const uint8_t *nib2 = p2 + 17, *lo2 = p2 + 17 + BLK_SIZE / 2;
            const uint8_t *nib3 = p3 + 17, *lo3 = p3 + 17 + BLK_SIZE / 2;

            for (int j = 0; j < BLK_SIZE; j += 32) {
                const float *xp = x + c + j;
                __m256 x0 = _mm256_loadu_ps(xp), x1 = _mm256_loadu_ps(xp + 8);
                __m256 x2 = _mm256_loadu_ps(xp + 16), x3 = _mm256_loadu_ps(xp + 24);
                __m256 xp0 = _mm256_permute2f128_ps(x0, x2, 0x20);
                __m256 xp1 = _mm256_permute2f128_ps(x0, x2, 0x31);
                __m256 xp2 = _mm256_permute2f128_ps(x1, x3, 0x20);
                __m256 xp3 = _mm256_permute2f128_ps(x1, x3, 0x31);

                decode_fma_32_mode1(nib0 + j / 2, lo0 + j, pal0, mask0f, zero, xp0, xp1, xp2, xp3, &a0_0, &a1_0);
                decode_fma_32_mode1(nib1 + j / 2, lo1 + j, pal1, mask0f, zero, xp0, xp1, xp2, xp3, &a0_1, &a1_1);
                decode_fma_32_mode1(nib2 + j / 2, lo2 + j, pal2, mask0f, zero, xp0, xp1, xp2, xp3, &a0_2, &a1_2);
                decode_fma_32_mode1(nib3 + j / 2, lo3 + j, pal3, mask0f, zero, xp0, xp1, xp2, xp3, &a0_3, &a1_3);
            }
            const size_t blk_stride = 1 + 16 + BLK_SIZE / 2 + BLK_SIZE;
            p0 += blk_stride; p1 += blk_stride; p2 += blk_stride; p3 += blk_stride;
        } else {
            p0 = eval_block_512(p0, x + c, mask0f, zero, &a0_0, &a1_0);
            p1 = eval_block_512(p1, x + c, mask0f, zero, &a0_1, &a1_1);
            p2 = eval_block_512(p2, x + c, mask0f, zero, &a0_2, &a1_2);
            p3 = eval_block_512(p3, x + c, mask0f, zero, &a0_3, &a1_3);
        }
    }

    out_dots[0] = hsum256_ps(_mm256_add_ps(a0_0, a1_0));
    out_dots[1] = hsum256_ps(_mm256_add_ps(a0_1, a1_1));
    out_dots[2] = hsum256_ps(_mm256_add_ps(a0_2, a1_2));
    out_dots[3] = hsum256_ps(_mm256_add_ps(a0_3, a1_3));
}

static void ffn_xeno_spear_omp(
    const uint8_t *wg_comp, const size_t *off_gate,
    const uint8_t *wu_comp, const size_t *off_up,
    const uint8_t *wd_comp, const size_t *off_down,
    const float *x, float *h, float *y, size_t hidden_dim, size_t inter_dim
) {
    #pragma omp parallel
    {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i zero   = _mm256_setzero_si256();
        ptrdiff_t r;

        #pragma omp for schedule(static)
        for (r = 0; r < (ptrdiff_t)inter_dim; r += 16) {
            float g_dots[8], u_dots[8];
            for (size_t blk8 = 0; blk8 < 16; blk8 += 8) {
                size_t r8 = (size_t)r + blk8;
                gemv4_xeno_bf16(wg_comp, off_gate, r8 + 0, hidden_dim, x, mask0f, zero, &g_dots[0]);
                gemv4_xeno_bf16(wu_comp, off_up,   r8 + 0, hidden_dim, x, mask0f, zero, &u_dots[0]);
                gemv4_xeno_bf16(wg_comp, off_gate, r8 + 4, hidden_dim, x, mask0f, zero, &g_dots[4]);
                gemv4_xeno_bf16(wu_comp, off_up,   r8 + 4, hidden_dim, x, mask0f, zero, &u_dots[4]);

                __m256 vg = _mm256_loadu_ps(g_dots);
                __m256 vu = _mm256_loadu_ps(u_dots);
                _mm256_storeu_ps(h + r8, _mm256_mul_ps(spear_silu_avx2(vg), vu));
            }
        }

        #pragma omp for schedule(static)
        for (r = 0; r < (ptrdiff_t)hidden_dim; r += 16) {
            for (size_t sub = 0; sub < 16; sub += 4) {
                size_t base_r = (size_t)r + sub;
                gemv4_xeno_bf16(wd_comp, off_down, base_r, inter_dim, h, mask0f, zero, &y[base_r]);
            }
        }
    }
}

int main(int argc, char **argv) {
    int n_iters = (argc > 1 && strcmp(argv[1], "--ci") == 0) ? 2 : N_ITERS;
    const size_t n_elems   = (size_t)INTER_DIM * HIDDEN_DIM;
    const size_t mat_bytes = n_elems * sizeof(uint16_t);
    const size_t tot_raw   = 3 * mat_bytes;
    const size_t n_blocks  = n_elems / BLK_SIZE;
    const size_t max_cmp   = n_blocks * (1 + BLK_SIZE * 2);

    uint16_t *Wg_raw = (uint16_t *)malloc(mat_bytes);
    uint16_t *Wu_raw = (uint16_t *)malloc(mat_bytes);
    uint16_t *Wd_raw = (uint16_t *)malloc(mat_bytes);
    uint16_t *W_dec  = (uint16_t *)malloc(mat_bytes);
    uint8_t  *Wg_cmp = (uint8_t *)malloc(max_cmp);
    uint8_t  *Wu_cmp = (uint8_t *)malloc(max_cmp);
    uint8_t  *Wd_cmp = (uint8_t *)malloc(max_cmp);
    size_t   *off_g  = (size_t *)malloc((INTER_DIM + 1) * sizeof(size_t));
    size_t   *off_u  = (size_t *)malloc((INTER_DIM + 1) * sizeof(size_t));
    size_t   *off_d  = (size_t *)malloc((HIDDEN_DIM + 1) * sizeof(size_t));
    float    *x      = (float *)malloc(HIDDEN_DIM * sizeof(float));
    float    *h_ref  = (float *)malloc(INTER_DIM * sizeof(float));
    float    *h_opt  = (float *)malloc(INTER_DIM * sizeof(float));
    float    *y_ref  = (float *)malloc(HIDDEN_DIM * sizeof(float));
    float    *y_opt  = (float *)malloc(HIDDEN_DIM * sizeof(float));

    for (size_t i = 0; i < n_elems; i++)    Wg_raw[i] = fp32_to_bf16(rand_normal(0.02f));
    for (size_t i = 0; i < n_elems; i++)    Wu_raw[i] = fp32_to_bf16(rand_normal(0.02f));
    for (size_t i = 0; i < n_elems; i++)    Wd_raw[i] = fp32_to_bf16(rand_normal(0.02f));
    for (size_t i = 0; i < HIDDEN_DIM; i++) x[i]      = rand_normal(1.0f);

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    size_t cmp_g   = compress_bf16_matrix(Wg_raw, INTER_DIM, HIDDEN_DIM, Wg_cmp, off_g);
    size_t cmp_u   = compress_bf16_matrix(Wu_raw, INTER_DIM, HIDDEN_DIM, Wu_cmp, off_u);
    size_t cmp_d   = compress_bf16_matrix(Wd_raw, HIDDEN_DIM, INTER_DIM, Wd_cmp, off_d);
    size_t tot_cmp = cmp_g + cmp_u + cmp_d;

    double t0 = now_sec();
    decompress_bf16_matrix(Wg_cmp, off_g, INTER_DIM, HIDDEN_DIM, W_dec);
    int exact_g = (memcmp(Wg_raw, W_dec, mat_bytes) == 0);
    decompress_bf16_matrix(Wu_cmp, off_u, INTER_DIM, HIDDEN_DIM, W_dec);
    int exact_u = (memcmp(Wu_raw, W_dec, mat_bytes) == 0);
    decompress_bf16_matrix(Wd_cmp, off_d, HIDDEN_DIM, INTER_DIM, W_dec);
    int exact_d = (memcmp(Wd_raw, W_dec, mat_bytes) == 0);
    double t1 = now_sec();
    int exact = exact_g && exact_u && exact_d;

    printf("=== COMBO #1 : BLOC FFN TRANSFORMER COMPLET (OPENMP + AVX2) ===\n");
    printf("Dimensions     : hidden=%d -> inter=%d -> hidden=%d\n", HIDDEN_DIM, INTER_DIM, HIDDEN_DIM);
    printf("Threads OpenMP : %d\n", n_threads);
    printf("Tenseurs       : W_gate + W_up + W_down = %.2f MiB bruts\n", tot_raw / 1048576.0);
    printf("Compresse      : %.2f MiB (ratio %.2f%%)\n", tot_cmp / 1048576.0, 100.0 * tot_cmp / tot_raw);
    printf("Bit-exact      : %s (gate=%s, up=%s, down=%s, memcmp == 0)\n",
           exact ? "PASS" : "FAIL", exact_g ? "OK" : "ERR", exact_u ? "OK" : "ERR", exact_d ? "OK" : "ERR");
    printf("Decode pur OMP : %.2f GB/s\n\n", (tot_raw / 1e9) / (t1 - t0));

    ffn_baseline_omp(Wg_raw, Wu_raw, Wd_raw, x, h_ref, y_ref, HIDDEN_DIM, INTER_DIM);
    ffn_xeno_spear_omp(Wg_cmp, off_g, Wu_cmp, off_u, Wd_cmp, off_d, x, h_opt, y_opt, HIDDEN_DIM, INTER_DIM);

    volatile float sink = 0.0f;
    t0 = now_sec();
    for (int it = 0; it < n_iters; it++) {
        ffn_baseline_omp(Wg_raw, Wu_raw, Wd_raw, x, h_ref, y_ref, HIDDEN_DIM, INTER_DIM);
        sink += y_ref[it & (HIDDEN_DIM - 1)];
    }
    double dt_base = (now_sec() - t0) / n_iters;

    t0 = now_sec();
    for (int it = 0; it < n_iters; it++) {
        ffn_xeno_spear_omp(Wg_cmp, off_g, Wu_cmp, off_u, Wd_cmp, off_d, x, h_opt, y_opt, HIDDEN_DIM, INTER_DIM);
        sink += y_opt[it & (HIDDEN_DIM - 1)];
    }
    double dt_opt = (now_sec() - t0) / n_iters;

    double max_err_h = 0.0, sq_err_h = 0.0, max_err_y = 0.0, sq_err_y = 0.0;
    for (size_t i = 0; i < INTER_DIM; i++) {
        double e = fabs((double)h_ref[i] - (double)h_opt[i]);
        if (e > max_err_h) max_err_h = e;
        sq_err_h += e * e;
    }
    for (size_t i = 0; i < HIDDEN_DIM; i++) {
        double e = fabs((double)y_ref[i] - (double)y_opt[i]);
        if (e > max_err_y) max_err_y = e;
        sq_err_y += e * e;
    }

    const double flops = 6.0 * (double)INTER_DIM * (double)HIDDEN_DIM + 2.0 * (double)INTER_DIM;
    printf("Baseline FFN (4-way Raw + expf)      : %.3f ms | %.2f GB/s eff. | %.2f GFLOP/s\n",
           dt_base * 1e3, (tot_raw / 1e9) / dt_base, (flops / 1e9) / dt_base);
    printf("XENO+SPEAR FFN (In-Reg + Minimax-5)  : %.3f ms | %.2f GB/s eff. | %.2f GFLOP/s (%.2fx)\n",
           dt_opt * 1e3, (tot_raw / 1e9) / dt_opt, (flops / 1e9) / dt_opt, dt_base / dt_opt);
    printf("Parite SwiGLU (intermediaire h)      : max_abs_err = %.3e | RMSE = %.3e\n",
           max_err_h, sqrt(sq_err_h / INTER_DIM));
    printf("Parite FFN    (sortie finale y)      : max_abs_err = %.3e | RMSE = %.3e (sink=%.3f)\n",
           max_err_y, sqrt(sq_err_y / HIDDEN_DIM), sink);

    free(Wg_raw); free(Wu_raw); free(Wd_raw); free(W_dec);
    free(Wg_cmp); free(Wu_cmp); free(Wd_cmp);
    free(off_g);  free(off_u);  free(off_d);
    free(x); free(h_ref); free(h_opt); free(y_ref); free(y_opt);
    return exact ? 0 : 1;
}
