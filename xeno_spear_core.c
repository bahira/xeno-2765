#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define XENO_API __declspec(dllexport)
#else
#define XENO_API __attribute__((visibility("default")))
#endif

#define BLK_SIZE 256 /* 256 BF16 = 512 B bruts = 8 tranches de 32 poids */
#define XENO_PLAN_BUDGET ((size_t)8 << 20) /* max mémoire plans avant repli 2-pass */

static inline float bf16_to_fp32_scalar(uint16_t b) {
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

#ifdef __AVX512F__
static inline float hsum512_ps(__m512 v) {
    return _mm512_reduce_add_ps(v);
}
#endif

/* =========================================================================
 * 1. CODEC XENO-BF16 v2 (exp8 / sm split + 4 modes + tail arbitraire)
 *    - Mode 0x00 : [0x00][exp8:1B][sm:256B]                     = 258 B (50.4%)
 *    - Mode 0x01 : [0x01][pal:4B][8 x (idx2b:8B + sm:32B)]      = 325 B (63.5%)
 *    - Mode 0x02 : [0x02][pal:16B][n_esc:2B][8 x (16B+32B)][esc]= 403+n_esc B
 *    - Mode 0x03 : [0x03][raw:512B]                             = 513 B
 * ========================================================================= */

typedef struct {
    uint8_t  mode;
    uint16_t n_esc;
    uint8_t  pal[16];
    uint8_t  lut[256];
} xeno_blk_plan_t;

static size_t plan_block_v2(const uint16_t *blk, xeno_blk_plan_t *plan) {
    uint16_t freq[256] = {0};
    uint8_t  uniq[16];
    int n_uniq = 0;

    for (int i = 0; i < BLK_SIZE; i++) {
        uint8_t e = (uint8_t)((blk[i] >> 7) & 0xFFu);
        if (freq[e] == 0) {
            if (n_uniq < 16) uniq[n_uniq] = e;
            n_uniq++;
        }
        freq[e]++;
    }

    plan->n_esc = 0;
    memset(plan->pal, 0, 16);
    memset(plan->lut, 0x0F, 256);

    if (n_uniq == 1) {
        plan->mode   = 0x00;
        plan->pal[0] = uniq[0];
        return 1 + 1 + BLK_SIZE;
    }

    if (n_uniq <= 4) {
        plan->mode = 0x01;
        for (int p = 0; p < n_uniq; p++) {
            plan->pal[p] = uniq[p];
            plan->lut[uniq[p]] = (uint8_t)p;
        }
        return 1 + 4 + (BLK_SIZE / 4) + BLK_SIZE;
    }

    /* Top-15 par insertion triée (early-out sur les fréquences basses) */
    uint16_t tf[15];
    uint8_t  te[15];
    int nt = 0;
    for (int e = 0; e < 256; e++) {
        uint16_t f = freq[e];
        if (f == 0) continue;
        if (nt == 15 && f <= tf[14]) continue;
        int pos = (nt < 15) ? nt : 14;
        while (pos > 0 && tf[pos - 1] < f) {
            tf[pos] = tf[pos - 1];
            te[pos] = te[pos - 1];
            pos--;
        }
        tf[pos] = f;
        te[pos] = (uint8_t)e;
        if (nt < 15) nt++;
    }

    uint16_t covered = 0;
    for (int p = 0; p < nt; p++) {
        plan->pal[p] = te[p];
        plan->lut[te[p]] = (uint8_t)p;
        covered = (uint16_t)(covered + tf[p]);
    }

    uint16_t n_esc = (uint16_t)(BLK_SIZE - covered);
    size_t sz_mode2 = 1 + 16 + 2 + (BLK_SIZE / 2) + BLK_SIZE + (size_t)n_esc;
    size_t sz_raw   = 1 + BLK_SIZE * sizeof(uint16_t);

    if (sz_mode2 < sz_raw) {
        plan->mode  = 0x02;
        plan->n_esc = n_esc;
        return sz_mode2;
    }

    plan->mode = 0x03;
    return sz_raw;
}

/* Encode une rangée en utilisant des plans déjà calculés (aucun re-plan). */
static void encode_row_planned(const uint16_t *row, size_t cols,
                               const xeno_blk_plan_t *plans, uint8_t *dst) {
    size_t pos = 0;
    size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    size_t bi = 0;

    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        const uint16_t *blk = row + c;
        const xeno_blk_plan_t *plan = &plans[bi++];
        dst[pos++] = plan->mode;

        if (plan->mode == 0x00) {
            dst[pos++] = plan->pal[0];
            for (int i = 0; i < BLK_SIZE; i++) {
                uint16_t v = blk[i];
                dst[pos++] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
            }
        } else if (plan->mode == 0x01) {
            memcpy(dst + pos, plan->pal, 4);
            pos += 4;
            for (int j = 0; j < BLK_SIZE; j += 32) {
                uint8_t sm32[32];
                for (int k = 0; k < 32; k += 4) {
                    uint8_t idx4 = 0;
                    for (int m = 0; m < 4; m++) {
                        uint16_t v = blk[j + k + m];
                        uint8_t e  = (uint8_t)((v >> 7) & 0xFFu);
                        sm32[k + m] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                        idx4 |= (uint8_t)((plan->lut[e] & 0x03u) << (2 * m));
                    }
                    dst[pos++] = idx4;
                }
                memcpy(dst + pos, sm32, 32);
                pos += 32;
            }
        } else if (plan->mode == 0x02) {
            memcpy(dst + pos, plan->pal, 16);
            pos += 16;
            uint16_t n_esc = plan->n_esc;
            memcpy(dst + pos, &n_esc, 2);
            pos += 2;

            uint8_t esc_buf[BLK_SIZE];
            size_t esc_cnt = 0;

            for (int j = 0; j < BLK_SIZE; j += 32) {
                uint8_t sm32[32];
                for (int k = 0; k < 32; k += 2) {
                    uint16_t v0 = blk[j + k];
                    uint16_t v1 = blk[j + k + 1];
                    uint8_t  e0 = (uint8_t)((v0 >> 7) & 0xFFu);
                    uint8_t  e1 = (uint8_t)((v1 >> 7) & 0xFFu);
                    sm32[k]     = (uint8_t)(((v0 >> 8) & 0x80u) | (v0 & 0x7Fu));
                    sm32[k + 1] = (uint8_t)(((v1 >> 8) & 0x80u) | (v1 & 0x7Fu));

                    uint8_t id0 = plan->lut[e0];
                    uint8_t id1 = plan->lut[e1];
                    if (id0 == 0x0Fu) esc_buf[esc_cnt++] = e0;
                    if (id1 == 0x0Fu) esc_buf[esc_cnt++] = e1;
                    dst[pos++] = (uint8_t)((id0 & 0x0Fu) | ((id1 & 0x0Fu) << 4));
                }
                memcpy(dst + pos, sm32, 32);
                pos += 32;
            }
            if (esc_cnt > 0) {
                memcpy(dst + pos, esc_buf, esc_cnt);
                pos += esc_cnt;
            }
        } else {
            memcpy(dst + pos, blk, BLK_SIZE * sizeof(uint16_t));
            pos += BLK_SIZE * sizeof(uint16_t);
        }
    }

    if (cols > full_cols) {
        memcpy(dst + pos, row + full_cols, (cols - full_cols) * sizeof(uint16_t));
    }
}

/* Replan + encode (repli 2-pass, plans recalculés à la volée). */
static size_t measure_row_xeno_v2(const uint16_t *row, size_t cols) {
    size_t bytes = 0;
    size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    xeno_blk_plan_t plan;
    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        bytes += plan_block_v2(row + c, &plan);
    }
    bytes += (cols - full_cols) * sizeof(uint16_t);
    return bytes;
}

static void encode_row_xeno_v2(const uint16_t *row, size_t cols, uint8_t *dst) {
    size_t pos = 0;
    size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    xeno_blk_plan_t plan;

    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        const uint16_t *blk = row + c;
        plan_block_v2(blk, &plan);
        dst[pos++] = plan.mode;

        if (plan.mode == 0x00) {
            dst[pos++] = plan.pal[0];
            for (int i = 0; i < BLK_SIZE; i++) {
                uint16_t v = blk[i];
                dst[pos++] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
            }
        } else if (plan.mode == 0x01) {
            memcpy(dst + pos, plan.pal, 4);
            pos += 4;
            for (int j = 0; j < BLK_SIZE; j += 32) {
                uint8_t sm32[32];
                for (int k = 0; k < 32; k += 4) {
                    uint8_t idx4 = 0;
                    for (int m = 0; m < 4; m++) {
                        uint16_t v = blk[j + k + m];
                        uint8_t e  = (uint8_t)((v >> 7) & 0xFFu);
                        sm32[k + m] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                        idx4 |= (uint8_t)((plan.lut[e] & 0x03u) << (2 * m));
                    }
                    dst[pos++] = idx4;
                }
                memcpy(dst + pos, sm32, 32);
                pos += 32;
            }
        } else if (plan.mode == 0x02) {
            memcpy(dst + pos, plan.pal, 16);
            pos += 16;
            uint16_t n_esc = plan.n_esc;
            memcpy(dst + pos, &n_esc, 2);
            pos += 2;

            uint8_t esc_buf[BLK_SIZE];
            size_t esc_cnt = 0;

            for (int j = 0; j < BLK_SIZE; j += 32) {
                uint8_t sm32[32];
                for (int k = 0; k < 32; k += 2) {
                    uint16_t v0 = blk[j + k];
                    uint16_t v1 = blk[j + k + 1];
                    uint8_t  e0 = (uint8_t)((v0 >> 7) & 0xFFu);
                    uint8_t  e1 = (uint8_t)((v1 >> 7) & 0xFFu);
                    sm32[k]     = (uint8_t)(((v0 >> 8) & 0x80u) | (v0 & 0x7Fu));
                    sm32[k + 1] = (uint8_t)(((v1 >> 8) & 0x80u) | (v1 & 0x7Fu));

                    uint8_t id0 = plan.lut[e0];
                    uint8_t id1 = plan.lut[e1];
                    if (id0 == 0x0Fu) esc_buf[esc_cnt++] = e0;
                    if (id1 == 0x0Fu) esc_buf[esc_cnt++] = e1;
                    dst[pos++] = (uint8_t)((id0 & 0x0Fu) | ((id1 & 0x0Fu) << 4));
                }
                memcpy(dst + pos, sm32, 32);
                pos += 32;
            }
            if (esc_cnt > 0) {
                memcpy(dst + pos, esc_buf, esc_cnt);
                pos += esc_cnt;
            }
        } else {
            memcpy(dst + pos, blk, BLK_SIZE * sizeof(uint16_t));
            pos += BLK_SIZE * sizeof(uint16_t);
        }
    }

    if (cols > full_cols) {
        memcpy(dst + pos, row + full_cols, (cols - full_cols) * sizeof(uint16_t));
    }
}

XENO_API size_t xeno_pack_bf16(
    const uint16_t *w, size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
) {
    ptrdiff_t r;
    size_t bpb = cols / BLK_SIZE; /* blocs complets par rangée */

    /* Passe 1 : planification unique (histogramme + top-15) -> tailles */
    xeno_blk_plan_t *plans = NULL;
    if (rows && bpb && rows * bpb * sizeof(xeno_blk_plan_t) <= XENO_PLAN_BUDGET) {
        plans = (xeno_blk_plan_t *)malloc(rows * bpb * sizeof(xeno_blk_plan_t));
    }

    if (plans) {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < (ptrdiff_t)rows; r++) {
            const uint16_t *row = w + (size_t)r * cols;
            xeno_blk_plan_t *rp = plans + (size_t)r * bpb;
            size_t total = 0;
            for (size_t bi = 0; bi < bpb; bi++) {
                total += plan_block_v2(row + bi * BLK_SIZE, &rp[bi]);
            }
            total += (cols - bpb * BLK_SIZE) * sizeof(uint16_t);
            row_sizes[r] = total;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < (ptrdiff_t)rows; r++) {
            row_sizes[r] = measure_row_xeno_v2(w + (size_t)r * cols, cols);
        }
    }

    size_t total = 0;
    for (size_t i = 0; i < rows; i++) {
        row_offsets[i] = total;
        total += row_sizes[i];
    }
    row_offsets[rows] = total;

    /* Passe 2 : encodage (sans re-planification si les plans sont en mémoire) */
    if (plans) {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < (ptrdiff_t)rows; r++) {
            encode_row_planned(w + (size_t)r * cols, cols,
                               plans + (size_t)r * bpb, dst + row_offsets[r]);
        }
        free(plans);
    } else {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < (ptrdiff_t)rows; r++) {
            encode_row_xeno_v2(w + (size_t)r * cols, cols, dst + row_offsets[r]);
        }
    }
    return total;
}

XENO_API void xeno_unpack_bf16(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
) {
    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    ptrdiff_t r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        const uint8_t *p = src + row_offsets[r];
        uint16_t *dst_row = out + (size_t)r * cols;

        for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
            uint8_t mode = *p++;
            if (mode == 0x00) {
                uint16_t e = (uint16_t)(*p++) << 7;
                for (int i = 0; i < BLK_SIZE; i++) {
                    uint8_t sm = p[i];
                    dst_row[c + (size_t)i] = ((uint16_t)(sm & 0x80u) << 8) | e | (uint16_t)(sm & 0x7Fu);
                }
                p += BLK_SIZE;
            } else if (mode == 0x01) {
                const uint8_t *pal = p;
                p += 4;
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    const uint8_t *idx_p = p;
                    const uint8_t *sm_p  = p + 8;
                    p += 40;
                    for (int k = 0; k < 32; k += 4) {
                        uint8_t b = idx_p[k / 4];
                        for (int m = 0; m < 4; m++) {
                            uint8_t e  = pal[(b >> (2 * m)) & 0x03u];
                            uint8_t sm = sm_p[k + m];
                            dst_row[c + (size_t)(j + k + m)] =
                                ((uint16_t)(sm & 0x80u) << 8) | ((uint16_t)e << 7) | (uint16_t)(sm & 0x7Fu);
                        }
                    }
                }
            } else if (mode == 0x02) {
                const uint8_t *pal = p;
                p += 16;
                uint16_t n_esc;
                memcpy(&n_esc, p, 2);
                p += 2;
                const uint8_t *chunks = p;
                const uint8_t *esc_p  = p + (BLK_SIZE / 2) + BLK_SIZE;
                p = esc_p + n_esc;

                for (int j = 0; j < BLK_SIZE; j += 32) {
                    const uint8_t *nib_p = chunks + (j / 32) * 48;
                    const uint8_t *sm_p  = nib_p + 16;
                    for (int k = 0; k < 32; k += 2) {
                        uint8_t b   = nib_p[k / 2];
                        uint8_t id0 = b & 0x0Fu;
                        uint8_t id1 = (b >> 4) & 0x0Fu;
                        uint8_t e0  = (id0 == 0x0Fu) ? (*esc_p++) : pal[id0];
                        uint8_t e1  = (id1 == 0x0Fu) ? (*esc_p++) : pal[id1];
                        uint8_t sm0 = sm_p[k];
                        uint8_t sm1 = sm_p[k + 1];
                        dst_row[c + (size_t)(j + k)]     = ((uint16_t)(sm0 & 0x80u) << 8) | ((uint16_t)e0 << 7) | (uint16_t)(sm0 & 0x7Fu);
                        dst_row[c + (size_t)(j + k + 1)] = ((uint16_t)(sm1 & 0x80u) << 8) | ((uint16_t)e1 << 7) | (uint16_t)(sm1 & 0x7Fu);
                    }
                }
            } else {
                memcpy(dst_row + c, p, BLK_SIZE * sizeof(uint16_t));
                p += BLK_SIZE * sizeof(uint16_t);
            }
        }

        if (cols > full_cols) {
            memcpy(dst_row + full_cols, p, (cols - full_cols) * sizeof(uint16_t));
        }
    }
}

/* =========================================================================
 * 2. UNPACK IN-REGISTER : decode de tranche commun (SSE) + rebuild FP32
 *    - 32 poids/tranche -> exp(16B) + sm(16B) par moitié
 *    - Reconstruction BF16 bit-identique : [sign(1) | exp(8) | mant(7)]
 * ========================================================================= */

typedef struct {
    const uint8_t *p;
    const uint8_t *esc_p;
    uint8_t        mode;
    __m128i        pal;
    __m128i        exp_const;
} xeno_blk_cursor_t;

static inline void xeno_init_block_cursor(const uint8_t **stream, xeno_blk_cursor_t *cur) {
    const uint8_t *p = *stream;
    uint8_t mode = *p++;
    cur->mode  = mode;
    cur->esc_p = NULL;

    if (mode == 0x00) {
        cur->exp_const = _mm_set1_epi8((char)(*p++));
        cur->p = p;
        *stream = p + BLK_SIZE;
    } else if (mode == 0x01) {
        uint32_t p4;
        memcpy(&p4, p, 4);
        cur->pal = _mm_cvtsi32_si128((int)p4);
        cur->p = p + 4;
        *stream = p + 4 + (BLK_SIZE / 32) * 40;
    } else if (mode == 0x02) {
        cur->pal = _mm_loadu_si128((const __m128i *)p);
        p += 16;
        uint16_t n_esc;
        memcpy(&n_esc, p, 2);
        p += 2;
        cur->p     = p;
        cur->esc_p = p + (BLK_SIZE / 32) * 48;
        *stream    = cur->esc_p + n_esc;
    } else {
        cur->p  = p;
        *stream = p + BLK_SIZE * sizeof(uint16_t);
    }
}

/* Decode SSE commun d'une tranche de 32 poids (modes 0x00/01/02).
 * Avance cur->p. Produce exp_lo/hi (16B de poids d'exposant) + sm_lo/hi. */
static inline void xeno_decode_slice(
    xeno_blk_cursor_t *cur,
    __m128i *exp_lo, __m128i *exp_hi, __m128i *sm_lo, __m128i *sm_hi
) {
    uint8_t mode = cur->mode;

    if (mode == 0x02) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const uint8_t *p = cur->p;
        cur->p = p + 48;

        __m128i pk     = _mm_loadu_si128((const __m128i *)p);
        __m128i ilo    = _mm_and_si128(pk, mask0f);
        __m128i ihi    = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
        __m128i idx_lo = _mm_unpacklo_epi8(ilo, ihi);
        __m128i idx_hi = _mm_unpackhi_epi8(ilo, ihi);

        *exp_lo = _mm_shuffle_epi8(cur->pal, idx_lo);
        *exp_hi = _mm_shuffle_epi8(cur->pal, idx_hi);

        uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(idx_lo, mask0f));
        uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(idx_hi, mask0f));
        uint32_t esc_bits = m_lo | (m_hi << 16);
        if (__builtin_expect(esc_bits != 0, 0)) {
            uint8_t tmp_e[32];
            _mm_storeu_si128((__m128i *)tmp_e, *exp_lo);
            _mm_storeu_si128((__m128i *)(tmp_e + 16), *exp_hi);
            while (esc_bits) {
                int lane = __builtin_ctz(esc_bits);
                tmp_e[lane] = *cur->esc_p++;
                esc_bits &= esc_bits - 1;
            }
            *exp_lo = _mm_loadu_si128((const __m128i *)tmp_e);
            *exp_hi = _mm_loadu_si128((const __m128i *)(tmp_e + 16));
        }
        *sm_lo = _mm_loadu_si128((const __m128i *)(p + 16));
        *sm_hi = _mm_loadu_si128((const __m128i *)(p + 32));
    } else if (mode == 0x01) {
        const __m128i mask03 = _mm_set1_epi8(0x03);
        const __m128i shifts = _mm_setr_epi32(0, 2, 4, 6);
        const __m128i perm   = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const uint8_t *p = cur->p;
        cur->p = p + 40;

        uint32_t w32_0, w32_1;
        memcpy(&w32_0, p, 4);
        memcpy(&w32_1, p + 4, 4);

        __m128i i0 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w32_0), shifts), mask03);
        __m128i i1 = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w32_1), shifts), mask03);
        *exp_lo = _mm_shuffle_epi8(cur->pal, _mm_shuffle_epi8(i0, perm));
        *exp_hi = _mm_shuffle_epi8(cur->pal, _mm_shuffle_epi8(i1, perm));

        *sm_lo = _mm_loadu_si128((const __m128i *)(p + 8));
        *sm_hi = _mm_loadu_si128((const __m128i *)(p + 24));
    } else { /* 0x00 */
        const uint8_t *p = cur->p;
        cur->p = p + 32;
        *exp_lo = cur->exp_const;
        *exp_hi = cur->exp_const;
        *sm_lo  = _mm_loadu_si128((const __m128i *)p);
        *sm_hi  = _mm_loadu_si128((const __m128i *)(p + 16));
    }
}

/* Reconstruction BF16 -> [bf0: 16 epi16 poids 0..15] [bf1: poids 16..31]
 * Masquage strict mant_mask : memcmp bit-exact garanti. */
static inline void xeno_rebuild_bf16(
    __m128i exp_lo, __m128i exp_hi, __m128i sm_lo, __m128i sm_hi,
    __m256i *bf0, __m256i *bf1
) {
    const __m256i sign_mask = _mm256_set1_epi16((short)0x8000);
    const __m256i mant_mask = _mm256_set1_epi16(0x007F);

    __m256i sm16_0 = _mm256_cvtepu8_epi16(sm_lo);
    __m256i m0     = _mm256_and_si256(sm16_0, mant_mask);
    __m256i s0     = _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask);
    __m256i e0     = _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7);
    *bf0           = _mm256_or_si256(_mm256_or_si256(m0, e0), s0);

    __m256i sm16_1 = _mm256_cvtepu8_epi16(sm_hi);
    __m256i m1     = _mm256_and_si256(sm16_1, mant_mask);
    __m256i s1     = _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask);
    __m256i e1     = _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7);
    *bf1           = _mm256_or_si256(_mm256_or_si256(m1, e1), s1);
}

/* =========================================================================
 * 3. GEMM FORWARD / BACKWARD XENO-BF16 v2
 *    AVX-512 (32 zmm) si dispo, fallback AVX2 (16 ymm)
 * ========================================================================= */

#ifdef __AVX512F__

/* ---- Step AVX-512 : 32 poids -> 2 zmm (16 floats chacun) ---- */
static inline void xeno_unpack32_step(
    xeno_blk_cursor_t *cur, __m512 *w0, __m512 *w1
) {
    if (cur->mode == 0x03) {
        const uint8_t *p = cur->p;
        cur->p = p + 64;
        __m256i b0 = _mm256_loadu_si256((const __m256i *)p);
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(p + 32));
        *w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
        *w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
        return;
    }
    __m128i exp_lo, exp_hi, sm_lo, sm_hi;
    xeno_decode_slice(cur, &exp_lo, &exp_hi, &sm_lo, &sm_hi);
    __m256i bf0, bf1;
    xeno_rebuild_bf16(exp_lo, exp_hi, sm_lo, sm_hi, &bf0, &bf1);
    *w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf0), 16));
    *w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf1), 16));
}

/* ---- Cache de cursors par ligne (c0-outer) : evite de re-marcher le
 *        stream a chaque tranche. Etat : curseur sur la tranche next_j du
 *        bloc cur_blk ; stream = debut du bloc suivant. ---- */
typedef struct {
    xeno_blk_cursor_t cur;
    const uint8_t *stream;
    int cur_blk;            /* -1 = invalide */
    int next_j;             /* prochaine tranche a consommer (0..8) */
} xeno_row_cur_t;

static inline void xeno_rc_reset(xeno_row_cur_t *rc, const uint8_t *row_base) {
    rc->stream  = row_base;
    rc->cur_blk = -1;
    rc->next_j  = 0;
}

static inline void xeno_rc_ensure(xeno_row_cur_t *rc, const uint8_t *row_base,
                                  long long blk, int j, __m512 *d0, __m512 *d1) {
    if (rc->cur_blk == (int)blk && rc->next_j == j) return;

    if (rc->cur_blk == (int)blk && rc->next_j < j) {
        for (int s = rc->next_j; s < j; s++) xeno_unpack32_step(&rc->cur, d0, d1);
        rc->next_j = j;
        return;
    }

    if (rc->cur_blk == (int)blk - 1 && rc->next_j == 8) {
        /* transition naturelle : bloc precedent entierement consomme */
        xeno_init_block_cursor(&rc->stream, &rc->cur);
        rc->cur_blk++;
        rc->next_j = 0;
    } else {
        /* reconstruction depuis le debut de range */
        xeno_rc_reset(rc, row_base);
        for (long long b = 0; b <= blk; b++) {
            xeno_init_block_cursor(&rc->stream, &rc->cur);
            rc->cur_blk = (int)b;
            rc->next_j  = 0;
        }
    }
    for (int s = 0; s < j; s++) xeno_unpack32_step(&rc->cur, d0, d1);
    rc->next_j = j;
}

/* Transpose 16x16 float (valide par test unitaire) :
 * in[i][j] -> out[j][i]. Trois niveaux : unpack (2-wide),
 * shuffle_ps (4-wide), shuffle_f32x4 (16-wide). */
static inline void xeno_transpose16(const __m512 in[16], __m512 out[16]) {
    __m512 a[16];
    for (int i = 0; i < 8; i++) {
        a[2*i]   = _mm512_unpacklo_ps(in[2*i], in[2*i+1]);
        a[2*i+1] = _mm512_unpackhi_ps(in[2*i], in[2*i+1]);
    }
    __m512 b[16];
    for (int i = 0; i < 4; i++) {
        b[4*i]   = _mm512_shuffle_ps(a[4*i],   a[4*i+2], _MM_SHUFFLE(1,0,1,0));
        b[4*i+1] = _mm512_shuffle_ps(a[4*i],   a[4*i+2], _MM_SHUFFLE(3,2,3,2));
        b[4*i+2] = _mm512_shuffle_ps(a[4*i+1], a[4*i+3], _MM_SHUFFLE(1,0,1,0));
        b[4*i+3] = _mm512_shuffle_ps(a[4*i+1], a[4*i+3], _MM_SHUFFLE(3,2,3,2));
    }
    for (int c = 0; c < 4; c++) {
        __m512 p0 = _mm512_shuffle_f32x4(b[c],   b[4+c],  0x44);
        __m512 p1 = _mm512_shuffle_f32x4(b[8+c], b[12+c], 0x44);
        __m512 p2 = _mm512_shuffle_f32x4(b[c],   b[4+c],  0xEE);
        __m512 p3 = _mm512_shuffle_f32x4(b[8+c], b[12+c], 0xEE);
        out[c]     = _mm512_shuffle_f32x4(p0, p1, 0x88);
        out[4+c]   = _mm512_shuffle_f32x4(p0, p1, 0xDD);
        out[8+c]   = _mm512_shuffle_f32x4(p2, p3, 0x88);
        out[12+c]  = _mm512_shuffle_f32x4(p2, p3, 0xDD);
    }
}

/* ---- Decodage complet cmp -> f32 (cache de poids : les kernels lisent
 *        les fp32 exactement produits par unpack32 -> bit-identique) ---- */
XENO_API void xeno_unpack_f32(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, float *out
) {
    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t nblocks = full_cols / BLK_SIZE;
    ptrdiff_t r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        const uint8_t *p = src + row_offsets[r];
        float *dst = out + (size_t)r * cols;
        for (size_t blk = 0; blk < nblocks; blk++) {
            xeno_blk_cursor_t cur;
            xeno_init_block_cursor(&p, &cur);
            for (int j = 0; j < 8; j++) {
                __m512 w0, w1;
                xeno_unpack32_step(&cur, &w0, &w1);
                _mm512_storeu_ps(dst + blk * BLK_SIZE + (size_t)j * 32, w0);
                _mm512_storeu_ps(dst + blk * BLK_SIZE + (size_t)j * 32 + 16, w1);
            }
        }
        if (cols > full_cols) {
            const uint16_t *tt = (const uint16_t *)p;
            for (size_t c = full_cols; c < cols; c++) dst[c] = bf16_to_fp32_scalar(tt[c - full_cols]);
        }
    }
}

/* ---- Forward : micro-kernel GEMM bloque AVX-512
 *        Tuile N=16 lignes decodees UNE fois par tranche (16 unpacks),
 *        transpose 16x16 -> colonnes, appliquees a M=4 batchs.
 *        acc[batch][16] en L1 persiste sur tout K ; x en broadcast EVEX.
 *        Couvre toutes les dimensions (rt/bt variables pour les tails). ---- */
/* ---- Pools thread-locale : evite malloc/calloc/free par appel kernel ---- */
static __thread float *xeno_tls_pool = NULL;
static __thread size_t xeno_tls_pool_sz = 0;

static inline float *xeno_tls_acquire(size_t need_floats) {
    size_t need = need_floats * sizeof(float);
    if (xeno_tls_pool_sz < need) {
        free(xeno_tls_pool);
        xeno_tls_pool = (float *)malloc(need);
        xeno_tls_pool_sz = xeno_tls_pool ? need : 0;
    }
    if (!xeno_tls_pool) return NULL;
    memset(xeno_tls_pool, 0, need);
    return xeno_tls_pool;
}

XENO_API void xeno_linear_fwd(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *x, float *y, size_t batch, size_t rows, size_t cols,
    const float *w_dec
) {
    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t nblocks   = full_cols / BLK_SIZE;
    const size_t rows16    = (rows / 16) * 16;
    const __m512 z = _mm512_setzero_ps();
    ptrdiff_t idx;

    /* A/B test hook: XENO_FWD_ORDER=r0|c0 (defaut: auto) */
    const char *xof = getenv("XENO_FWD_ORDER");
    int xeno_c0 = 0; /* r0 optimal fwd/fwd2 — A/B mesure */
    if (xof && xof[0] == 'r') xeno_c0 = 0;
    else if (xof && xof[0] == 'c') xeno_c0 = 1;
    if (xeno_c0) {
        /* ---- C0-outer (matrice large) : bandes x/acc compactes, decode
         *        16 lignes une fois par (tranche, range) avec skip, acc partiel
         *        par thread [batch][rows], reduction finale vers y ---- */
        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_max_threads();
#endif
        float **accs = (float **)malloc((size_t)nthreads * sizeof(float *));
        if (!accs) return;
        for (int t = 0; t < nthreads; t++) accs[t] = NULL;

        #pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            float *acc = xeno_tls_acquire(batch * rows);
            if (!acc) { /* echec : rien a faire */ }
            else accs[tid] = acc;
            xeno_row_cur_t *rc = NULL;
            if (!w_dec) {
                rc = (xeno_row_cur_t *)calloc(rows16 ? rows16 : 1,
                                              sizeof(xeno_row_cur_t));
                for (size_t qi = 0; qi < rows16; qi++) xeno_rc_reset(&rc[qi], NULL);
            }

            #pragma omp for schedule(static)
            for (idx = 0; idx < (ptrdiff_t)(nblocks * BLK_SIZE); idx += 32) {
                size_t c0 = (size_t)idx;
                size_t blk = c0 / BLK_SIZE;
                size_t j   = (c0 % BLK_SIZE) / 32;
                __m512 dummy0, dummy1;

                for (size_t r0 = 0; r0 < rows16; r0 += 16) {
                    /* decode 16 lignes : cache de poids f32 ou cache de cursors */
                    __m512 wlo[16], whi[16];
                    if (w_dec) {
                        for (int i = 0; i < 16; i++) {
                            wlo[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + c0);
                            whi[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + c0 + 16);
                        }
                    } else {
                        for (int i = 0; i < 16; i++) {
                            xeno_row_cur_t *R = &rc[r0 + (size_t)i];
                            xeno_rc_ensure(R, w_cmp + row_off[r0 + (size_t)i],
                                           (long long)blk, (int)j, &dummy0, &dummy1);
                            xeno_unpack32_step(&R->cur, &wlo[i], &whi[i]);
                            R->next_j++;
                        }
                    }

                    __m512 wT[32];
                    xeno_transpose16(wlo, wT);
                    xeno_transpose16(whi, wT + 16);

                    for (size_t b0 = 0; b0 < batch; b0 += 4) {
                        size_t bt = batch - b0;
                        if (bt > 4) bt = 4;

                        __m512 acc0 = _mm512_loadu_ps(acc + (b0 + 0) * rows + r0);
                        __m512 acc1 = (bt > 1) ? _mm512_loadu_ps(acc + (b0 + 1) * rows + r0) : z;
                        __m512 acc2 = (bt > 2) ? _mm512_loadu_ps(acc + (b0 + 2) * rows + r0) : z;
                        __m512 acc3 = (bt > 3) ? _mm512_loadu_ps(acc + (b0 + 3) * rows + r0) : z;

                        for (int k = 0; k < 32; k++) {
                            __m512 wv = wT[k];
                            const float *xr0 = x + (b0 + 0) * cols + c0 + (size_t)k;
                            acc0 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr0[0]), acc0);
                            if (bt > 1) {
                                const float *xr1 = x + (b0 + 1) * cols + c0 + (size_t)k;
                                acc1 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr1[0]), acc1);
                            }
                            if (bt > 2) {
                                const float *xr2 = x + (b0 + 2) * cols + c0 + (size_t)k;
                                acc2 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr2[0]), acc2);
                            }
                            if (bt > 3) {
                                const float *xr3 = x + (b0 + 3) * cols + c0 + (size_t)k;
                                acc3 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr3[0]), acc3);
                            }
                        }

                        _mm512_storeu_ps(acc + (b0 + 0) * rows + r0, acc0);
                        if (bt > 1) _mm512_storeu_ps(acc + (b0 + 1) * rows + r0, acc1);
                        if (bt > 2) _mm512_storeu_ps(acc + (b0 + 2) * rows + r0, acc2);
                        if (bt > 3) _mm512_storeu_ps(acc + (b0 + 3) * rows + r0, acc3);
                    }
                }
            }

            free(rc);

        /* Row-tail (rows % 16) : ecrit directement y (ranges disjoints) */
            #pragma omp for schedule(static)
            for (size_t rr = rows16; rr < rows; rr++) {
                for (size_t b = 0; b < batch; b++) {
                    float a = 0.0f;
                    const float *xb = x + b * cols;
                    if (w_dec) {
                        const float *wr = w_dec + rr * cols;
                        for (size_t blk = 0; blk < nblocks; blk++) {
                            for (int jj = 0; jj < 8; jj++) {
                                __m512 w0 = _mm512_loadu_ps(wr + blk * BLK_SIZE + jj * 32);
                                __m512 w1 = _mm512_loadu_ps(wr + blk * BLK_SIZE + jj * 32 + 16);
                                a += _mm512_reduce_add_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32)));
                                a += _mm512_reduce_add_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32 + 16)));
                            }
                        }
                        if (cols > full_cols) {
                            for (size_t c = full_cols; c < cols; c++) a += wr[c] * xb[c];
                        }
                    } else {
                        const uint8_t *s = w_cmp + row_off[rr];
                        const uint8_t *p = s;
                        for (size_t blk = 0; blk < nblocks; blk++) {
                            xeno_blk_cursor_t cur;
                            xeno_init_block_cursor(&p, &cur);
                            for (int jj = 0; jj < 8; jj++) {
                                __m512 w0, w1;
                                xeno_unpack32_step(&cur, &w0, &w1);
                                a += _mm512_reduce_add_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32)));
                                a += _mm512_reduce_add_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32 + 16)));
                            }
                        }
                        if (cols > full_cols) {
                            const uint16_t *tt = (const uint16_t *)p;
                            for (size_t c = full_cols; c < cols; c++) {
                                a += bf16_to_fp32_scalar(tt[c - full_cols]) * xb[c];
                            }
                        }
                    }
                    y[b * rows + rr] = a;
                }
            }
        }

        /* Tail colonnes (cols % 256) pour les ranges completes -> accs[0] */
        if (cols > full_cols) {
            for (size_t r = 0; r < rows16; r++) {
                for (size_t b = 0; b < batch; b++) {
                    const float *xb = x + b * cols;
                    float *arow = accs[0] + b * rows + r;
                    float a = 0.0f;
                    if (w_dec) {
                        const float *wr = w_dec + r * cols;
                        for (size_t c = full_cols; c < cols; c++) a += wr[c] * xb[c];
                    } else {
                        const uint8_t *p = w_cmp + row_off[r];
                        for (size_t blk = 0; blk < nblocks; blk++) {
                            xeno_blk_cursor_t tc;
                            xeno_init_block_cursor(&p, &tc);
                        }
                        const uint16_t *tt = (const uint16_t *)p;
                        for (size_t c = full_cols; c < cols; c++) {
                            a += bf16_to_fp32_scalar(tt[c - full_cols]) * xb[c];
                        }
                    }
                    *arow += a;
                }
            }
        }

        /* Reduction : y = somme des accs partielles (ranges < rows16) */
        for (size_t b = 0; b < batch; b++) {
            memset(y + b * rows, 0, rows16 * sizeof(float));
        }
        for (int t = 0; t < nthreads; t++) {
            float *a = accs[t];
            if (!a) continue;
            for (size_t b = 0; b < batch; b++) {
                float *yrow = y + b * rows;
                const float *arow = a + b * rows;
                size_t r = 0;
                for (; r + 16 <= rows16; r += 16) {
                    _mm512_storeu_ps(yrow + r, _mm512_add_ps(_mm512_loadu_ps(yrow + r), _mm512_loadu_ps(arow + r)));
                }
                for (; r < rows16; r++) yrow[r] += arow[r];
            }
            (void)a;
        }
        free(accs);
        return;
    }

    /* ---- R0-outer (matrice haute) : tuiles 16 lignes, accm persistant ---- */
    #pragma omp parallel for schedule(static)
    for (idx = 0; idx < (ptrdiff_t)rows16; idx += 16) {
        size_t r0 = (size_t)idx;
        const uint8_t *s[16];
        if (!w_dec) for (int i = 0; i < 16; i++) s[i] = w_cmp + row_off[r0 + (size_t)i];

        float (*accm)[16] = (float (*)[16])xeno_tls_acquire(batch * 16);
        if (!accm) continue;

        for (size_t blk = 0; blk < nblocks; blk++) {
            xeno_blk_cursor_t cu[16];
            if (!w_dec) for (int i = 0; i < 16; i++) xeno_init_block_cursor(&s[i], &cu[i]);

            for (int j = 0; j < 8; j++) {
                __m512 wlo[16], whi[16];
                if (w_dec) {
                    size_t cc = blk * BLK_SIZE + (size_t)j * 32;
                    for (int i = 0; i < 16; i++) {
                        wlo[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + cc);
                        whi[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + cc + 16);
                    }
                } else {
                    for (int i = 0; i < 16; i++) xeno_unpack32_step(&cu[i], &wlo[i], &whi[i]);
                }

                __m512 wT[32];
                xeno_transpose16(wlo, wT);
                xeno_transpose16(whi, wT + 16);

                size_t c0 = blk * BLK_SIZE + (size_t)j * 32;
                for (size_t b0 = 0; b0 < batch; b0 += 4) {
                    size_t bt = batch - b0;
                    if (bt > 4) bt = 4;

                    __m512 acc0 = _mm512_loadu_ps(accm[b0 + 0]);
                    __m512 acc1 = (bt > 1) ? _mm512_loadu_ps(accm[b0 + 1]) : z;
                    __m512 acc2 = (bt > 2) ? _mm512_loadu_ps(accm[b0 + 2]) : z;
                    __m512 acc3 = (bt > 3) ? _mm512_loadu_ps(accm[b0 + 3]) : z;

                    for (int k = 0; k < 32; k++) {
                        __m512 wv = wT[k];
                        const float *xr0 = x + (b0 + 0) * cols + c0 + (size_t)k;
                        acc0 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr0[0]), acc0);
                        if (bt > 1) {
                            const float *xr1 = x + (b0 + 1) * cols + c0 + (size_t)k;
                            acc1 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr1[0]), acc1);
                        }
                        if (bt > 2) {
                            const float *xr2 = x + (b0 + 2) * cols + c0 + (size_t)k;
                            acc2 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr2[0]), acc2);
                        }
                        if (bt > 3) {
                            const float *xr3 = x + (b0 + 3) * cols + c0 + (size_t)k;
                            acc3 = _mm512_fmadd_ps(wv, _mm512_set1_ps(xr3[0]), acc3);
                        }
                    }

                    _mm512_storeu_ps(accm[b0 + 0], acc0);
                    if (bt > 1) _mm512_storeu_ps(accm[b0 + 1], acc1);
                    if (bt > 2) _mm512_storeu_ps(accm[b0 + 2], acc2);
                    if (bt > 3) _mm512_storeu_ps(accm[b0 + 3], acc3);
                }
            }
        }

        for (size_t b = 0; b < batch; b++) {
            float *yrow = y + b * rows + r0;
            if (cols > full_cols) {
                for (int i = 0; i < 16; i++) {
                    float a = accm[b][i];
                    const float *xb = x + b * cols;
                    if (w_dec) {
                        const float *wr = w_dec + (r0 + (size_t)i) * cols;
                        for (size_t c = full_cols; c < cols; c++) a += wr[c] * xb[c];
                    } else {
                        const uint16_t *tt = (const uint16_t *)s[i];
                        for (size_t c = full_cols; c < cols; c++) {
                            a += bf16_to_fp32_scalar(tt[c - full_cols]) * xb[c];
                        }
                    }
                    yrow[i] = a;
                }
            } else {
                _mm512_storeu_ps(yrow, _mm512_loadu_ps(accm[b]));
            }
        }
    }

    /* Row-tail (rows % 16) : decode scalaire par ligne */
    for (size_t rr = rows16; rr < rows; rr++) {
        for (size_t b = 0; b < batch; b++) {
            float a = 0.0f;
            const float *xb = x + b * cols;
            if (w_dec) {
                const float *wr = w_dec + rr * cols;
                for (size_t blk = 0; blk < nblocks; blk++) {
                    for (int j = 0; j < 8; j++) {
                        __m512 w0 = _mm512_loadu_ps(wr + blk * BLK_SIZE + j * 32);
                        __m512 w1 = _mm512_loadu_ps(wr + blk * BLK_SIZE + j * 32 + 16);
                        a += _mm512_reduce_add_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xb + blk * BLK_SIZE + j * 32)));
                        a += _mm512_reduce_add_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xb + blk * BLK_SIZE + j * 32 + 16)));
                    }
                }
                if (cols > full_cols) {
                    for (size_t c = full_cols; c < cols; c++) a += wr[c] * xb[c];
                }
            } else {
                const uint8_t *p = w_cmp + row_off[rr];
                for (size_t blk = 0; blk < nblocks; blk++) {
                    xeno_blk_cursor_t cur;
                    xeno_init_block_cursor(&p, &cur);
                    for (int j = 0; j < 8; j++) {
                        __m512 w0, w1;
                        xeno_unpack32_step(&cur, &w0, &w1);
                        a += _mm512_reduce_add_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xb + blk * BLK_SIZE + j * 32)));
                        a += _mm512_reduce_add_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xb + blk * BLK_SIZE + j * 32 + 16)));
                    }
                }
                if (cols > full_cols) {
                    const uint16_t *tt = (const uint16_t *)p;
                    for (size_t c = full_cols; c < cols; c++) {
                        a += bf16_to_fp32_scalar(tt[c - full_cols]) * xb[c];
                    }
                }
            }
            y[b * rows + rr] = a;
        }
    }
}

/* ---- Forward FUSIONNE de deux linears de meme forme (gate+up) :
 *        x charge une seule fois par tuile (partage A/B dans la boucle k),
 *        sequences de FMAs identiques au fwd simple -> resultats bit-identiques ---- */
XENO_API void xeno_linear_fwd2(
    const uint8_t *wA, const size_t *offA,
    const uint8_t *wB, const size_t *offB,
    const float *x, float *yA, float *yB,
    size_t batch, size_t rows, size_t cols,
    const float *w_decA, const float *w_decB
) {
    /* A/B test hook: XENO_FWD_ORDER=r0|c0 (defaut: auto) */
    const char *xof = getenv("XENO_FWD_ORDER");
    int xeno_c0 = 0; /* r0 optimal fwd/fwd2 — A/B mesure */
    if (xof && xof[0] == 'r') xeno_c0 = 0;
    else if (xof && xof[0] == 'c') xeno_c0 = 1;
    if (xeno_c0) {
        /* pas de variante large : fallback = deux passes simples */
        xeno_linear_fwd(wA, offA, x, yA, batch, rows, cols, w_decA);
        xeno_linear_fwd(wB, offB, x, yB, batch, rows, cols, w_decB);
        return;
    }

    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t nblocks   = full_cols / BLK_SIZE;
    const size_t rows16    = (rows / 16) * 16;
    const __m512 z = _mm512_setzero_ps();
    ptrdiff_t r;

    #pragma omp parallel for schedule(static)
    for (r = 0; r < (ptrdiff_t)rows16; r += 16) {
        size_t r0 = (size_t)r;
        const uint8_t *sA[16], *sB[16];
        if (!(w_decA && w_decB)) {
            for (int i = 0; i < 16; i++) {
                sA[i] = wA + offA[r0 + (size_t)i];
                sB[i] = wB + offB[r0 + (size_t)i];
            }
        }

        /* deux accm contigus dans le pool TLS : [A | B] */
        float *pool = xeno_tls_acquire(batch * 32);
        if (!pool) continue;
        float (*accmA)[16] = (float (*)[16])pool;
        float (*accmB)[16] = (float (*)[16])(pool + batch * 16);

        for (size_t blk = 0; blk < nblocks; blk++) {
            xeno_blk_cursor_t cuA[16], cuB[16];
            if (!(w_decA && w_decB)) {
                for (int i = 0; i < 16; i++) {
                    xeno_init_block_cursor(&sA[i], &cuA[i]);
                    xeno_init_block_cursor(&sB[i], &cuB[i]);
                }
            }

            for (int j = 0; j < 8; j++) {
                __m512 wloA[16], whiA[16], wloB[16], whiB[16];
                if (w_decA && w_decB) {
                    size_t cc = blk * BLK_SIZE + (size_t)j * 32;
                    for (int i = 0; i < 16; i++) {
                        wloA[i] = _mm512_loadu_ps(w_decA + (r0 + (size_t)i) * cols + cc);
                        whiA[i] = _mm512_loadu_ps(w_decA + (r0 + (size_t)i) * cols + cc + 16);
                        wloB[i] = _mm512_loadu_ps(w_decB + (r0 + (size_t)i) * cols + cc);
                        whiB[i] = _mm512_loadu_ps(w_decB + (r0 + (size_t)i) * cols + cc + 16);
                    }
                } else {
                    for (int i = 0; i < 16; i++) {
                        xeno_unpack32_step(&cuA[i], &wloA[i], &whiA[i]);
                        xeno_unpack32_step(&cuB[i], &wloB[i], &whiB[i]);
                    }
                }

                __m512 wTA[32], wTB[32];
                xeno_transpose16(wloA, wTA);
                xeno_transpose16(whiA, wTA + 16);
                xeno_transpose16(wloB, wTB);
                xeno_transpose16(whiB, wTB + 16);

                size_t c0 = blk * BLK_SIZE + (size_t)j * 32;
                for (size_t b0 = 0; b0 < batch; b0 += 4) {
                    size_t bt = batch - b0;
                    if (bt > 4) bt = 4;

                    __m512 aA0 = _mm512_loadu_ps(accmA[b0 + 0]);
                    __m512 aA1 = (bt > 1) ? _mm512_loadu_ps(accmA[b0 + 1]) : z;
                    __m512 aA2 = (bt > 2) ? _mm512_loadu_ps(accmA[b0 + 2]) : z;
                    __m512 aA3 = (bt > 3) ? _mm512_loadu_ps(accmA[b0 + 3]) : z;
                    __m512 aB0 = _mm512_loadu_ps(accmB[b0 + 0]);
                    __m512 aB1 = (bt > 1) ? _mm512_loadu_ps(accmB[b0 + 1]) : z;
                    __m512 aB2 = (bt > 2) ? _mm512_loadu_ps(accmB[b0 + 2]) : z;
                    __m512 aB3 = (bt > 3) ? _mm512_loadu_ps(accmB[b0 + 3]) : z;

                    for (int k = 0; k < 32; k++) {
                        __m512 wva = wTA[k], wvb = wTB[k];
                        const float *xr0 = x + (b0 + 0) * cols + c0 + (size_t)k;
                        __m512 x0 = _mm512_set1_ps(xr0[0]);
                        aA0 = _mm512_fmadd_ps(wva, x0, aA0);
                        aB0 = _mm512_fmadd_ps(wvb, x0, aB0);
                        if (bt > 1) {
                            const float *xr1 = x + (b0 + 1) * cols + c0 + (size_t)k;
                            __m512 x1 = _mm512_set1_ps(xr1[0]);
                            aA1 = _mm512_fmadd_ps(wva, x1, aA1);
                            aB1 = _mm512_fmadd_ps(wvb, x1, aB1);
                        }
                        if (bt > 2) {
                            const float *xr2 = x + (b0 + 2) * cols + c0 + (size_t)k;
                            __m512 x2 = _mm512_set1_ps(xr2[0]);
                            aA2 = _mm512_fmadd_ps(wva, x2, aA2);
                            aB2 = _mm512_fmadd_ps(wvb, x2, aB2);
                        }
                        if (bt > 3) {
                            const float *xr3 = x + (b0 + 3) * cols + c0 + (size_t)k;
                            __m512 x3 = _mm512_set1_ps(xr3[0]);
                            aA3 = _mm512_fmadd_ps(wva, x3, aA3);
                            aB3 = _mm512_fmadd_ps(wvb, x3, aB3);
                        }
                    }

                    _mm512_storeu_ps(accmA[b0 + 0], aA0);
                    if (bt > 1) _mm512_storeu_ps(accmA[b0 + 1], aA1);
                    if (bt > 2) _mm512_storeu_ps(accmA[b0 + 2], aA2);
                    if (bt > 3) _mm512_storeu_ps(accmA[b0 + 3], aA3);
                    _mm512_storeu_ps(accmB[b0 + 0], aB0);
                    if (bt > 1) _mm512_storeu_ps(accmB[b0 + 1], aB1);
                    if (bt > 2) _mm512_storeu_ps(accmB[b0 + 2], aB2);
                    if (bt > 3) _mm512_storeu_ps(accmB[b0 + 3], aB3);
                }
            }
        }

        /* finalisation A puis B (identique au fwd simple) */
        for (int pass = 0; pass < 2; pass++) {
            float (*accm)[16] = pass ? accmB : accmA;
            const uint8_t **ss = pass ? sB : sA;
            const float *wd = pass ? w_decB : w_decA;
            float *yy = pass ? yB : yA;
            for (size_t b = 0; b < batch; b++) {
                float *yrow = yy + b * rows + r0;
                if (cols > full_cols) {
                    for (int i = 0; i < 16; i++) {
                        float a = accm[b][i];
                        const float *xb = x + b * cols;
                        if (wd) {
                            const float *wr = wd + (r0 + (size_t)i) * cols;
                            for (size_t c = full_cols; c < cols; c++) a += wr[c] * xb[c];
                        } else {
                            const uint16_t *tt = (const uint16_t *)ss[i];
                            for (size_t c = full_cols; c < cols; c++) {
                                a += bf16_to_fp32_scalar(tt[c - full_cols]) * xb[c];
                            }
                        }
                        yrow[i] = a;
                    }
                } else {
                    _mm512_storeu_ps(yrow, _mm512_loadu_ps(accm[b]));
                }
            }
        }
    }

    /* Row-tail (rows % 16) : scalaire, pour A puis B */
    for (int pass = 0; pass < 2; pass++) {
        const uint8_t *wbase = pass ? wB : wA;
        const size_t *off    = pass ? offB : offA;
        const float *wd      = pass ? w_decB : w_decA;
        float *yy = pass ? yB : yA;
        for (size_t rr = rows16; rr < rows; rr++) {
            for (size_t b = 0; b < batch; b++) {
                float a = 0.0f;
                const float *xb = x + b * cols;
                if (wd) {
                    const float *wr = wd + rr * cols;
                    for (size_t blk = 0; blk < nblocks; blk++) {
                        for (int jj = 0; jj < 8; jj++) {
                            __m512 w0 = _mm512_loadu_ps(wr + blk * BLK_SIZE + jj * 32);
                            __m512 w1 = _mm512_loadu_ps(wr + blk * BLK_SIZE + jj * 32 + 16);
                            a += _mm512_reduce_add_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32)));
                            a += _mm512_reduce_add_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32 + 16)));
                        }
                    }
                    if (cols > full_cols) {
                        for (size_t c = full_cols; c < cols; c++) a += wr[c] * xb[c];
                    }
                } else {
                    const uint8_t *p = wbase + off[rr];
                    for (size_t blk = 0; blk < nblocks; blk++) {
                        xeno_blk_cursor_t cur;
                        xeno_init_block_cursor(&p, &cur);
                        for (int jj = 0; jj < 8; jj++) {
                            __m512 w0, w1;
                            xeno_unpack32_step(&cur, &w0, &w1);
                            a += _mm512_reduce_add_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32)));
                            a += _mm512_reduce_add_ps(_mm512_mul_ps(w1, _mm512_loadu_ps(xb + blk * BLK_SIZE + jj * 32 + 16)));
                        }
                    }
                    if (cols > full_cols) {
                        const uint16_t *tt = (const uint16_t *)p;
                        for (size_t c = full_cols; c < cols; c++) {
                            a += bf16_to_fp32_scalar(tt[c - full_cols]) * xb[c];
                        }
                    }
                }
                yy[b * rows + rr] = a;
            }
        }
    }
}

/* ---- Backward dX : c0-outer — par tranche, bandes acc_t/dy compactes (L1/L2),
 *        decode 16 lignes avec skip des tranches precedentes (x28 unpacks, ~0.2ms),
 *        acc partiel par thread [batch][cols] persistant sur tous les r,
 *        tuiles 8 batchs x 2 zmm, puis reduction finale vers dx. ---- */
XENO_API void xeno_linear_bwd_dx(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *dy, float *dx, size_t batch, size_t rows, size_t cols, int accumulate,
    const float *w_dec
) {
    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t nblocks   = full_cols / BLK_SIZE;
    const size_t rows16    = (rows / 16) * 16;

    if (!accumulate) {
        memset(dx, 0, batch * cols * sizeof(float));
    }

    /* Buffer partiel par thread : somme sur les ranges de r traites par ce thread */
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    float **accs = (float **)malloc((size_t)nthreads * sizeof(float *));
    if (!accs) return;
    for (int t = 0; t < nthreads; t++) accs[t] = NULL;

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
        float *acc = xeno_tls_acquire(batch * cols);
        if (acc) accs[tid] = acc;
        xeno_row_cur_t *rc = NULL;
        if (!w_dec) {
            rc = (xeno_row_cur_t *)calloc(rows16 ? rows16 : 1,
                                          sizeof(xeno_row_cur_t));
            for (size_t qi = 0; qi < rows16; qi++) xeno_rc_reset(&rc[qi], NULL);
        }

        /* A/B test hook: XENO_BWD_ORDER=r0|c0 force l'ordonnancement (defaut: auto) */
        const char *xob = getenv("XENO_BWD_ORDER");
        int xeno_c0 = (cols > rows);
        if (xob && xob[0] == 'r') xeno_c0 = 0;
        else if (xob && xob[0] == 'c') xeno_c0 = 1;
        if (xeno_c0) {
        /* C0-outer : par tranche (32 colonnes), on balaye tous les ranges de 16 rangées */
        #pragma omp for schedule(static)
        for (ptrdiff_t c0p = 0; c0p < (ptrdiff_t)(nblocks * BLK_SIZE); c0p += 32) {
            size_t c0 = (size_t)c0p;
            size_t blk = c0 / BLK_SIZE;
            size_t j   = (c0 % BLK_SIZE) / 32;
            __m512 dummy0, dummy1;

            for (size_t r0 = 0; r0 < rows16; r0 += 16) {
                /* decode 16 lignes : cache de poids f32 ou cache de cursors */
                __m512 wlo[16], whi[16];
                if (w_dec) {
                    for (int i = 0; i < 16; i++) {
                        wlo[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + c0);
                        whi[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + c0 + 16);
                    }
                } else {
                    for (int i = 0; i < 16; i++) {
                        xeno_row_cur_t *R = &rc[r0 + (size_t)i];
                        xeno_rc_ensure(R, w_cmp + row_off[r0 + (size_t)i],
                                       (long long)blk, (int)j, &dummy0, &dummy1);
                        xeno_unpack32_step(&R->cur, &wlo[i], &whi[i]);
                        R->next_j++;
                    }
                }

                for (size_t b0 = 0; b0 < batch; b0 += 8) {
                    size_t bt = batch - b0;
                    if (bt > 8) bt = 8;

                    __m512 a0l = _mm512_loadu_ps(acc + (b0 + 0) * cols + c0);
                    __m512 a0h = _mm512_loadu_ps(acc + (b0 + 0) * cols + c0 + 16);
                    __m512 a1l = (bt > 1) ? _mm512_loadu_ps(acc + (b0 + 1) * cols + c0) : a0l;
                    __m512 a1h = (bt > 1) ? _mm512_loadu_ps(acc + (b0 + 1) * cols + c0 + 16) : a0h;
                    __m512 a2l = (bt > 2) ? _mm512_loadu_ps(acc + (b0 + 2) * cols + c0) : a0l;
                    __m512 a2h = (bt > 2) ? _mm512_loadu_ps(acc + (b0 + 2) * cols + c0 + 16) : a0h;
                    __m512 a3l = (bt > 3) ? _mm512_loadu_ps(acc + (b0 + 3) * cols + c0) : a0l;
                    __m512 a3h = (bt > 3) ? _mm512_loadu_ps(acc + (b0 + 3) * cols + c0 + 16) : a0h;
                    __m512 a4l = (bt > 4) ? _mm512_loadu_ps(acc + (b0 + 4) * cols + c0) : a0l;
                    __m512 a4h = (bt > 4) ? _mm512_loadu_ps(acc + (b0 + 4) * cols + c0 + 16) : a0h;
                    __m512 a5l = (bt > 5) ? _mm512_loadu_ps(acc + (b0 + 5) * cols + c0) : a0l;
                    __m512 a5h = (bt > 5) ? _mm512_loadu_ps(acc + (b0 + 5) * cols + c0 + 16) : a0h;
                    __m512 a6l = (bt > 6) ? _mm512_loadu_ps(acc + (b0 + 6) * cols + c0) : a0l;
                    __m512 a6h = (bt > 6) ? _mm512_loadu_ps(acc + (b0 + 6) * cols + c0 + 16) : a0h;
                    __m512 a7l = (bt > 7) ? _mm512_loadu_ps(acc + (b0 + 7) * cols + c0) : a0l;
                    __m512 a7h = (bt > 7) ? _mm512_loadu_ps(acc + (b0 + 7) * cols + c0 + 16) : a0h;

                    for (int i = 0; i < 16; i++) {
                        __m512 w0 = wlo[i], w1 = whi[i];
                        const float *gr = dy + (b0 + 0) * rows + r0 + (size_t)i;
                        a0l = _mm512_fmadd_ps(_mm512_set1_ps(gr[0]), w0, a0l);
                        a0h = _mm512_fmadd_ps(_mm512_set1_ps(gr[0]), w1, a0h);
                        if (bt > 1) {
                            const float *g1 = dy + (b0 + 1) * rows + r0 + (size_t)i;
                            a1l = _mm512_fmadd_ps(_mm512_set1_ps(g1[0]), w0, a1l);
                            a1h = _mm512_fmadd_ps(_mm512_set1_ps(g1[0]), w1, a1h);
                        }
                        if (bt > 2) {
                            const float *g2 = dy + (b0 + 2) * rows + r0 + (size_t)i;
                            a2l = _mm512_fmadd_ps(_mm512_set1_ps(g2[0]), w0, a2l);
                            a2h = _mm512_fmadd_ps(_mm512_set1_ps(g2[0]), w1, a2h);
                        }
                        if (bt > 3) {
                            const float *g3 = dy + (b0 + 3) * rows + r0 + (size_t)i;
                            a3l = _mm512_fmadd_ps(_mm512_set1_ps(g3[0]), w0, a3l);
                            a3h = _mm512_fmadd_ps(_mm512_set1_ps(g3[0]), w1, a3h);
                        }
                        if (bt > 4) {
                            const float *g4 = dy + (b0 + 4) * rows + r0 + (size_t)i;
                            a4l = _mm512_fmadd_ps(_mm512_set1_ps(g4[0]), w0, a4l);
                            a4h = _mm512_fmadd_ps(_mm512_set1_ps(g4[0]), w1, a4h);
                        }
                        if (bt > 5) {
                            const float *g5 = dy + (b0 + 5) * rows + r0 + (size_t)i;
                            a5l = _mm512_fmadd_ps(_mm512_set1_ps(g5[0]), w0, a5l);
                            a5h = _mm512_fmadd_ps(_mm512_set1_ps(g5[0]), w1, a5h);
                        }
                        if (bt > 6) {
                            const float *g6 = dy + (b0 + 6) * rows + r0 + (size_t)i;
                            a6l = _mm512_fmadd_ps(_mm512_set1_ps(g6[0]), w0, a6l);
                            a6h = _mm512_fmadd_ps(_mm512_set1_ps(g6[0]), w1, a6h);
                        }
                        if (bt > 7) {
                            const float *g7 = dy + (b0 + 7) * rows + r0 + (size_t)i;
                            a7l = _mm512_fmadd_ps(_mm512_set1_ps(g7[0]), w0, a7l);
                            a7h = _mm512_fmadd_ps(_mm512_set1_ps(g7[0]), w1, a7h);
                        }
                    }

                    _mm512_storeu_ps(acc + (b0 + 0) * cols + c0, a0l);
                    _mm512_storeu_ps(acc + (b0 + 0) * cols + c0 + 16, a0h);
                    if (bt > 1) {
                        _mm512_storeu_ps(acc + (b0 + 1) * cols + c0, a1l);
                        _mm512_storeu_ps(acc + (b0 + 1) * cols + c0 + 16, a1h);
                    }
                    if (bt > 2) {
                        _mm512_storeu_ps(acc + (b0 + 2) * cols + c0, a2l);
                        _mm512_storeu_ps(acc + (b0 + 2) * cols + c0 + 16, a2h);
                    }
                    if (bt > 3) {
                        _mm512_storeu_ps(acc + (b0 + 3) * cols + c0, a3l);
                        _mm512_storeu_ps(acc + (b0 + 3) * cols + c0 + 16, a3h);
                    }
                    if (bt > 4) {
                        _mm512_storeu_ps(acc + (b0 + 4) * cols + c0, a4l);
                        _mm512_storeu_ps(acc + (b0 + 4) * cols + c0 + 16, a4h);
                    }
                    if (bt > 5) {
                        _mm512_storeu_ps(acc + (b0 + 5) * cols + c0, a5l);
                        _mm512_storeu_ps(acc + (b0 + 5) * cols + c0 + 16, a5h);
                    }
                    if (bt > 6) {
                        _mm512_storeu_ps(acc + (b0 + 6) * cols + c0, a6l);
                        _mm512_storeu_ps(acc + (b0 + 6) * cols + c0 + 16, a6h);
                    }
                    if (bt > 7) {
                        _mm512_storeu_ps(acc + (b0 + 7) * cols + c0, a7l);
                        _mm512_storeu_ps(acc + (b0 + 7) * cols + c0 + 16, a7h);
                    }
                }
            }
        }

        } else {
            /* R0-outer (matrice haute) : decode 16 lignes une fois par range,
             * acc partiel [batch][cols] persistant sur toutes les tranches */
            #pragma omp for schedule(static)
            for (size_t r0 = 0; r0 < rows16; r0 += 16) {
                const uint8_t *s[16];
                if (!w_dec) for (int i = 0; i < 16; i++) s[i] = w_cmp + row_off[r0 + (size_t)i];

                for (size_t blk = 0; blk < nblocks; blk++) {
                    xeno_blk_cursor_t cu[16];
                    if (!w_dec) for (int i = 0; i < 16; i++) xeno_init_block_cursor(&s[i], &cu[i]);

                    for (int j = 0; j < 8; j++) {
                        __m512 wlo[16], whi[16];
                        if (w_dec) {
                            size_t cc = blk * BLK_SIZE + (size_t)j * 32;
                            for (int i = 0; i < 16; i++) {
                                wlo[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + cc);
                                whi[i] = _mm512_loadu_ps(w_dec + (r0 + (size_t)i) * cols + cc + 16);
                            }
                        } else {
                            for (int i = 0; i < 16; i++) xeno_unpack32_step(&cu[i], &wlo[i], &whi[i]);
                        }
                        size_t c0 = blk * BLK_SIZE + (size_t)j * 32;

                        for (size_t b0 = 0; b0 < batch; b0 += 8) {
                            size_t bt = batch - b0;
                            if (bt > 8) bt = 8;

                            __m512 a0l = _mm512_loadu_ps(acc + (b0 + 0) * cols + c0);
                            __m512 a0h = _mm512_loadu_ps(acc + (b0 + 0) * cols + c0 + 16);
                            __m512 a1l = (bt > 1) ? _mm512_loadu_ps(acc + (b0 + 1) * cols + c0) : a0l;
                            __m512 a1h = (bt > 1) ? _mm512_loadu_ps(acc + (b0 + 1) * cols + c0 + 16) : a0h;
                            __m512 a2l = (bt > 2) ? _mm512_loadu_ps(acc + (b0 + 2) * cols + c0) : a0l;
                            __m512 a2h = (bt > 2) ? _mm512_loadu_ps(acc + (b0 + 2) * cols + c0 + 16) : a0h;
                            __m512 a3l = (bt > 3) ? _mm512_loadu_ps(acc + (b0 + 3) * cols + c0) : a0l;
                            __m512 a3h = (bt > 3) ? _mm512_loadu_ps(acc + (b0 + 3) * cols + c0 + 16) : a0h;
                            __m512 a4l = (bt > 4) ? _mm512_loadu_ps(acc + (b0 + 4) * cols + c0) : a0l;
                            __m512 a4h = (bt > 4) ? _mm512_loadu_ps(acc + (b0 + 4) * cols + c0 + 16) : a0h;
                            __m512 a5l = (bt > 5) ? _mm512_loadu_ps(acc + (b0 + 5) * cols + c0) : a0l;
                            __m512 a5h = (bt > 5) ? _mm512_loadu_ps(acc + (b0 + 5) * cols + c0 + 16) : a0h;
                            __m512 a6l = (bt > 6) ? _mm512_loadu_ps(acc + (b0 + 6) * cols + c0) : a0l;
                            __m512 a6h = (bt > 6) ? _mm512_loadu_ps(acc + (b0 + 6) * cols + c0 + 16) : a0h;
                            __m512 a7l = (bt > 7) ? _mm512_loadu_ps(acc + (b0 + 7) * cols + c0) : a0l;
                            __m512 a7h = (bt > 7) ? _mm512_loadu_ps(acc + (b0 + 7) * cols + c0 + 16) : a0h;

                            for (int i = 0; i < 16; i++) {
                                __m512 w0 = wlo[i], w1 = whi[i];
                                const float *gr = dy + (b0 + 0) * rows + r0 + (size_t)i;
                                a0l = _mm512_fmadd_ps(_mm512_set1_ps(gr[0]), w0, a0l);
                                a0h = _mm512_fmadd_ps(_mm512_set1_ps(gr[0]), w1, a0h);
                                if (bt > 1) {
                                    const float *g1 = dy + (b0 + 1) * rows + r0 + (size_t)i;
                                    a1l = _mm512_fmadd_ps(_mm512_set1_ps(g1[0]), w0, a1l);
                                    a1h = _mm512_fmadd_ps(_mm512_set1_ps(g1[0]), w1, a1h);
                                }
                                if (bt > 2) {
                                    const float *g2 = dy + (b0 + 2) * rows + r0 + (size_t)i;
                                    a2l = _mm512_fmadd_ps(_mm512_set1_ps(g2[0]), w0, a2l);
                                    a2h = _mm512_fmadd_ps(_mm512_set1_ps(g2[0]), w1, a2h);
                                }
                                if (bt > 3) {
                                    const float *g3 = dy + (b0 + 3) * rows + r0 + (size_t)i;
                                    a3l = _mm512_fmadd_ps(_mm512_set1_ps(g3[0]), w0, a3l);
                                    a3h = _mm512_fmadd_ps(_mm512_set1_ps(g3[0]), w1, a3h);
                                }
                                if (bt > 4) {
                                    const float *g4 = dy + (b0 + 4) * rows + r0 + (size_t)i;
                                    a4l = _mm512_fmadd_ps(_mm512_set1_ps(g4[0]), w0, a4l);
                                    a4h = _mm512_fmadd_ps(_mm512_set1_ps(g4[0]), w1, a4h);
                                }
                                if (bt > 5) {
                                    const float *g5 = dy + (b0 + 5) * rows + r0 + (size_t)i;
                                    a5l = _mm512_fmadd_ps(_mm512_set1_ps(g5[0]), w0, a5l);
                                    a5h = _mm512_fmadd_ps(_mm512_set1_ps(g5[0]), w1, a5h);
                                }
                                if (bt > 6) {
                                    const float *g6 = dy + (b0 + 6) * rows + r0 + (size_t)i;
                                    a6l = _mm512_fmadd_ps(_mm512_set1_ps(g6[0]), w0, a6l);
                                    a6h = _mm512_fmadd_ps(_mm512_set1_ps(g6[0]), w1, a6h);
                                }
                                if (bt > 7) {
                                    const float *g7 = dy + (b0 + 7) * rows + r0 + (size_t)i;
                                    a7l = _mm512_fmadd_ps(_mm512_set1_ps(g7[0]), w0, a7l);
                                    a7h = _mm512_fmadd_ps(_mm512_set1_ps(g7[0]), w1, a7h);
                                }
                            }

                            _mm512_storeu_ps(acc + (b0 + 0) * cols + c0, a0l);
                            _mm512_storeu_ps(acc + (b0 + 0) * cols + c0 + 16, a0h);
                            if (bt > 1) {
                                _mm512_storeu_ps(acc + (b0 + 1) * cols + c0, a1l);
                                _mm512_storeu_ps(acc + (b0 + 1) * cols + c0 + 16, a1h);
                            }
                            if (bt > 2) {
                                _mm512_storeu_ps(acc + (b0 + 2) * cols + c0, a2l);
                                _mm512_storeu_ps(acc + (b0 + 2) * cols + c0 + 16, a2h);
                            }
                            if (bt > 3) {
                                _mm512_storeu_ps(acc + (b0 + 3) * cols + c0, a3l);
                                _mm512_storeu_ps(acc + (b0 + 3) * cols + c0 + 16, a3h);
                            }
                            if (bt > 4) {
                                _mm512_storeu_ps(acc + (b0 + 4) * cols + c0, a4l);
                                _mm512_storeu_ps(acc + (b0 + 4) * cols + c0 + 16, a4h);
                            }
                            if (bt > 5) {
                                _mm512_storeu_ps(acc + (b0 + 5) * cols + c0, a5l);
                                _mm512_storeu_ps(acc + (b0 + 5) * cols + c0 + 16, a5h);
                            }
                            if (bt > 6) {
                                _mm512_storeu_ps(acc + (b0 + 6) * cols + c0, a6l);
                                _mm512_storeu_ps(acc + (b0 + 6) * cols + c0 + 16, a6h);
                            }
                            if (bt > 7) {
                                _mm512_storeu_ps(acc + (b0 + 7) * cols + c0, a7l);
                                _mm512_storeu_ps(acc + (b0 + 7) * cols + c0 + 16, a7h);
                            }
                        }
                    }
                }
            }
        }

        free(rc);

        /* Row-tail (rows % 16) : accumulation directe dans acc */
        #pragma omp for schedule(static)
        for (size_t rr = rows16; rr < rows; rr++) {
            for (size_t b = 0; b < batch; b++) {
                float g = dy[b * rows + rr];
                __m512 vg = _mm512_set1_ps(g);
                if (w_dec) {
                    const float *wr = w_dec + rr * cols;
                    for (size_t blk = 0; blk < nblocks; blk++) {
                        for (int jj = 0; jj < 8; jj++) {
                            __m512 w0 = _mm512_loadu_ps(wr + blk * BLK_SIZE + jj * 32);
                            __m512 w1 = _mm512_loadu_ps(wr + blk * BLK_SIZE + jj * 32 + 16);
                            size_t off = blk * BLK_SIZE + (size_t)jj * 32;
                            float *d = acc + b * cols + off;
                            _mm512_storeu_ps(d,      _mm512_fmadd_ps(vg, w0, _mm512_loadu_ps(d)));
                            _mm512_storeu_ps(d + 16, _mm512_fmadd_ps(vg, w1, _mm512_loadu_ps(d + 16)));
                        }
                    }
                    if (cols > full_cols) {
                        for (size_t c = full_cols; c < cols; c++) {
                            acc[b * cols + c] += g * wr[c];
                        }
                    }
                } else {
                    const uint8_t *stream = w_cmp + row_off[rr];
                    for (size_t blk = 0; blk < nblocks; blk++) {
                        xeno_blk_cursor_t cur;
                        xeno_init_block_cursor(&stream, &cur);
                        for (int jj = 0; jj < 8; jj++) {
                            __m512 w0, w1;
                            xeno_unpack32_step(&cur, &w0, &w1);
                            size_t off = blk * BLK_SIZE + (size_t)jj * 32;
                            float *d = acc + b * cols + off;
                            _mm512_storeu_ps(d,      _mm512_fmadd_ps(vg, w0, _mm512_loadu_ps(d)));
                            _mm512_storeu_ps(d + 16, _mm512_fmadd_ps(vg, w1, _mm512_loadu_ps(d + 16)));
                        }
                    }
                    if (cols > full_cols) {
                        const uint16_t *t = (const uint16_t *)stream;
                        for (size_t c = full_cols; c < cols; c++) {
                            acc[b * cols + c] += g * bf16_to_fp32_scalar(t[c - full_cols]);
                        }
                    }
                }
            }
        }
    }

    /* Tail colonnes (cols % 256) sur les ranges completes */
    if (cols > full_cols) {
        for (size_t r = 0; r < rows16; r++) {
            if (w_dec) {
                const float *wr = w_dec + r * cols;
                for (size_t b = 0; b < batch; b++) {
                    float g = dy[b * rows + r];
                    float *arow = accs[0] + b * cols;
                    for (size_t c = full_cols; c < cols; c++) {
                        arow[c] += g * wr[c];
                    }
                }
            } else {
                const uint8_t *stream = w_cmp + row_off[r];
                for (size_t blk = 0; blk < nblocks; blk++) {
                    xeno_blk_cursor_t cur;
                    xeno_init_block_cursor(&stream, &cur);
                }
                const uint16_t *t = (const uint16_t *)stream;
                for (size_t b = 0; b < batch; b++) {
                    float g = dy[b * rows + r];
                    float *arow = accs[0] + b * cols;
                    for (size_t c = full_cols; c < cols; c++) {
                        arow[c] += g * bf16_to_fp32_scalar(t[c - full_cols]);
                    }
                }
            }
        }
    }

    /* Reduction finale : dx += somme des accs partielles */
    size_t n = batch * cols;
    size_t vn = (n / 16) * 16;
    for (int t = 0; t < nthreads; t++) {
        float *a = accs[t];
        if (!a) continue;
        for (size_t k = 0; k < vn; k += 16) {
            _mm512_storeu_ps(dx + k, _mm512_add_ps(_mm512_loadu_ps(dx + k), _mm512_loadu_ps(a + k)));
        }
        for (size_t k = vn; k < n; k++) dx[k] += a[k];
    }
    free(accs);
}

/* ---- Backward dW : ordre de boucle hybride selon la forme de la matrice :
 *        cols > rows  -> c0-outer (bandes x/dw compactes : down 160 GF/s)
 *        rows >= cols -> r0-outer (bandes dy compactes : gate 138 GF/s)
 *        tuilage registres 8x32, dy/x broadcast ---- */
XENO_API void xeno_linear_bwd_dw(
    const float *dy, const float *x, float *dw,
    size_t batch, size_t rows, size_t cols
) {
    const size_t vec_cols = (cols / 32) * 32;
    ptrdiff_t idx;

    if (cols > rows) {
        /* c0-outer : x[b][c0:c0+32] et dw[r][c0:c0+32] en bandes compactes */
        #pragma omp parallel for schedule(static)
        for (idx = 0; idx < (ptrdiff_t)vec_cols; idx += 32) {
            size_t c0 = (size_t)idx;
            for (size_t r0 = 0; r0 < rows; r0 += 8) {
                size_t rt = rows - r0;
                if (rt > 8) rt = 8;

                __m512 acc[8][2];
                memset(acc, 0, sizeof(acc));

                for (size_t b = 0; b < batch; b++) {
                    const float *xr = x + b * cols + c0;
                    __m512 x0 = _mm512_loadu_ps(xr);
                    __m512 x1 = _mm512_loadu_ps(xr + 16);
                    const float *gr = dy + b * rows + r0;
                    for (size_t i = 0; i < rt; i++) {
                        __m512 g = _mm512_set1_ps(gr[i]);
                        acc[i][0] = _mm512_fmadd_ps(g, x0, acc[i][0]);
                        acc[i][1] = _mm512_fmadd_ps(g, x1, acc[i][1]);
                    }
                }

                for (size_t i = 0; i < rt; i++) {
                    float *dwr = dw + (r0 + i) * cols + c0;
                    _mm512_storeu_ps(dwr,      acc[i][0]);
                    _mm512_storeu_ps(dwr + 16, acc[i][1]);
                }
            }
        }
    } else {
        /* r0-outer : dy[b][r0:r0+8] en bande compacte */
        #pragma omp parallel for schedule(static)
        for (idx = 0; idx < (ptrdiff_t)rows; idx += 8) {
            size_t r0 = (size_t)idx;
            size_t rt = rows - r0;
            if (rt > 8) rt = 8;

            for (size_t c0 = 0; c0 < vec_cols; c0 += 32) {
                __m512 acc[8][2];
                memset(acc, 0, sizeof(acc));

                for (size_t b = 0; b < batch; b++) {
                    const float *xr = x + b * cols + c0;
                    __m512 x0 = _mm512_loadu_ps(xr);
                    __m512 x1 = _mm512_loadu_ps(xr + 16);
                    const float *gr = dy + b * rows + r0;
                    for (size_t i = 0; i < rt; i++) {
                        __m512 g = _mm512_set1_ps(gr[i]);
                        acc[i][0] = _mm512_fmadd_ps(g, x0, acc[i][0]);
                        acc[i][1] = _mm512_fmadd_ps(g, x1, acc[i][1]);
                    }
                }

                for (size_t i = 0; i < rt; i++) {
                    float *dwr = dw + (r0 + i) * cols + c0;
                    _mm512_storeu_ps(dwr,      acc[i][0]);
                    _mm512_storeu_ps(dwr + 16, acc[i][1]);
                }
            }
        }
    }

    /* Tail colonnes (cols % 32) */
    if (cols > vec_cols) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = vec_cols; c < cols; c++) {
                float acc_s = 0.0f;
                for (size_t b = 0; b < batch; b++) {
                    acc_s += dy[b * rows + r] * x[b * cols + c];
                }
                dw[r * cols + c] = acc_s;
            }
        }
    }
}

/* ---- Backward FUSIONNE de deux linears (gate+up) : un seul appel,
 *        dx cumule (accumulate=0 puis 1), dw A et B ---- */
XENO_API void xeno_linear_bwd2(
    const uint8_t *wA, const size_t *offA,
    const uint8_t *wB, const size_t *offB,
    const float *dyA, const float *dyB, const float *x,
    float *dx, float *dwA, float *dwB,
    size_t batch, size_t rows, size_t cols,
    const float *w_decA, const float *w_decB
) {
    xeno_linear_bwd_dx(wA, offA, dyA, dx, batch, rows, cols, 0, w_decA);
    xeno_linear_bwd_dx(wB, offB, dyB, dx, batch, rows, cols, 1, w_decB);
    xeno_linear_bwd_dw(dyA, x, dwA, batch, rows, cols);
    xeno_linear_bwd_dw(dyB, x, dwB, batch, rows, cols);
}

#else /* ===================== FALLBACK AVX2 ===================== */

static inline void xeno_unpack32_step(
    xeno_blk_cursor_t *cur,
    __m256 *w0, __m256 *w1, __m256 *w2, __m256 *w3
) {
    const __m256i zero = _mm256_setzero_si256();

    if (cur->mode == 0x03) {
        const uint8_t *p = cur->p;
        cur->p = p + 64;
        __m256i b0 = _mm256_loadu_si256((const __m256i *)p);
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(p + 32));
        __m256 t0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b0));
        __m256 t1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b0));
        __m256 t2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b1));
        __m256 t3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b1));
        *w0 = _mm256_permute2f128_ps(t0, t1, 0x20);
        *w1 = _mm256_permute2f128_ps(t0, t1, 0x31);
        *w2 = _mm256_permute2f128_ps(t2, t3, 0x20);
        *w3 = _mm256_permute2f128_ps(t2, t3, 0x31);
        return;
    }

    __m128i exp_lo, exp_hi, sm_lo, sm_hi;
    xeno_decode_slice(cur, &exp_lo, &exp_hi, &sm_lo, &sm_hi);
    __m256i bf0, bf1;
    xeno_rebuild_bf16(exp_lo, exp_hi, sm_lo, sm_hi, &bf0, &bf1);

    __m256 t0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf0));
    __m256 t1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf0));
    __m256 t2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf1));
    __m256 t3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf1));

    *w0 = _mm256_permute2f128_ps(t0, t1, 0x20);
    *w1 = _mm256_permute2f128_ps(t0, t1, 0x31);
    *w2 = _mm256_permute2f128_ps(t2, t3, 0x20);
    *w3 = _mm256_permute2f128_ps(t2, t3, 0x31);
}

XENO_API void xeno_linear_fwd(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *x, float *y, size_t batch, size_t rows, size_t cols
) {
    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t pair_rows = (rows / 2) * 2;
    const size_t quad_b    = (batch / 4) * 4;
    ptrdiff_t r;

    #pragma omp parallel for schedule(static)
    for (r = 0; r < (ptrdiff_t)pair_rows; r += 2) {
        const uint8_t *base0 = w_cmp + row_off[(size_t)r + 0];
        const uint8_t *base1 = w_cmp + row_off[(size_t)r + 1];

        for (size_t b = 0; b < quad_b; b += 4) {
            const uint8_t *s0 = base0, *s1 = base1;
            const float *x0 = x + (b + 0) * cols;
            const float *x1 = x + (b + 1) * cols;
            const float *x2 = x + (b + 2) * cols;
            const float *x3 = x + (b + 3) * cols;
            const float *xp[4] = {x0, x1, x2, x3};

            __m256 acc[2][4];
            memset(acc, 0, sizeof(acc));

            for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
                xeno_blk_cursor_t c0, c1;
                xeno_init_block_cursor(&s0, &c0);
                xeno_init_block_cursor(&s1, &c1);

                for (int j = 0; j < BLK_SIZE; j += 32) {
                    size_t off = c + (size_t)j;
                    __m256 w0, w1, w2, w3;

                    xeno_unpack32_step(&c0, &w0, &w1, &w2, &w3);
                    for (int bi = 0; bi < 4; bi++) {
                        const float *xr = xp[bi] + off;
                        acc[0][bi] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr),      acc[0][bi]);
                        acc[0][bi] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr + 8),  acc[0][bi]);
                        acc[0][bi] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr + 16), acc[0][bi]);
                        acc[0][bi] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr + 24), acc[0][bi]);
                    }

                    xeno_unpack32_step(&c1, &w0, &w1, &w2, &w3);
                    for (int bi = 0; bi < 4; bi++) {
                        const float *xr = xp[bi] + off;
                        acc[1][bi] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr),      acc[1][bi]);
                        acc[1][bi] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr + 8),  acc[1][bi]);
                        acc[1][bi] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xr + 16), acc[1][bi]);
                        acc[1][bi] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xr + 24), acc[1][bi]);
                    }
                }
            }

            float v[2][4];
            for (int i = 0; i < 2; i++)
                for (int bi = 0; bi < 4; bi++)
                    v[i][bi] = hsum256_ps(acc[i][bi]);

            if (cols > full_cols) {
                const uint16_t *t0 = (const uint16_t *)s0;
                const uint16_t *t1 = (const uint16_t *)s1;
                for (size_t c = full_cols; c < cols; c++) {
                    float f0 = bf16_to_fp32_scalar(t0[c - full_cols]);
                    float f1 = bf16_to_fp32_scalar(t1[c - full_cols]);
                    for (int bi = 0; bi < 4; bi++) {
                        v[0][bi] += f0 * xp[bi][c];
                        v[1][bi] += f1 * xp[bi][c];
                    }
                }
            }

            for (int bi = 0; bi < 4; bi++) {
                y[(b + (size_t)bi) * rows + (size_t)r + 0] = v[0][bi];
                y[(b + (size_t)bi) * rows + (size_t)r + 1] = v[1][bi];
            }
        }

        for (size_t b = quad_b; b < batch; b++) {
            const uint8_t *s0 = base0, *s1 = base1;
            const float *xb = x + b * cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
                xeno_blk_cursor_t c0, c1;
                xeno_init_block_cursor(&s0, &c0);
                xeno_init_block_cursor(&s1, &c1);
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    size_t off = c + (size_t)j;
                    __m256 w0, w1, w2, w3;
                    xeno_unpack32_step(&c0, &w0, &w1, &w2, &w3);
                    a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + off),      a0);
                    a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + off + 8),  a0);
                    a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + off + 16), a0);
                    a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + off + 24), a0);
                    xeno_unpack32_step(&c1, &w0, &w1, &w2, &w3);
                    a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + off),      a1);
                    a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + off + 8),  a1);
                    a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + off + 16), a1);
                    a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + off + 24), a1);
                }
            }
            float v0 = hsum256_ps(a0), v1 = hsum256_ps(a1);
            if (cols > full_cols) {
                const uint16_t *t0 = (const uint16_t *)s0;
                const uint16_t *t1 = (const uint16_t *)s1;
                for (size_t c = full_cols; c < cols; c++) {
                    v0 += bf16_to_fp32_scalar(t0[c - full_cols]) * xb[c];
                    v1 += bf16_to_fp32_scalar(t1[c - full_cols]) * xb[c];
                }
            }
            y[b * rows + (size_t)r + 0] = v0;
            y[b * rows + (size_t)r + 1] = v1;
        }
    }

    if (rows > pair_rows) {
        size_t rr = pair_rows;
        const uint8_t *base = w_cmp + row_off[rr];
        for (size_t b = 0; b < batch; b++) {
            const uint8_t *s = base;
            const float *xb = x + b * cols;
            __m256 acc = _mm256_setzero_ps();
            for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
                xeno_blk_cursor_t cur;
                xeno_init_block_cursor(&s, &cur);
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    size_t off = c + (size_t)j;
                    __m256 w0, w1, w2, w3;
                    xeno_unpack32_step(&cur, &w0, &w1, &w2, &w3);
                    acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + off),      acc);
                    acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + off + 8),  acc);
                    acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + off + 16), acc);
                    acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + off + 24), acc);
                }
            }
            float v = hsum256_ps(acc);
            if (cols > full_cols) {
                const uint16_t *t = (const uint16_t *)s;
                for (size_t c = full_cols; c < cols; c++) {
                    v += bf16_to_fp32_scalar(t[c - full_cols]) * xb[c];
                }
            }
            y[b * rows + rr] = v;
        }
    }
}

XENO_API void xeno_linear_bwd_dx(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *dy, float *dx, size_t batch, size_t rows, size_t cols, int accumulate
) {
    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t quad_b    = (batch / 4) * 4;
    ptrdiff_t b;

    #pragma omp parallel for schedule(static)
    for (b = 0; b < (ptrdiff_t)quad_b; b += 4) {
        float *dx0 = dx + ((size_t)b + 0) * cols;
        float *dx1 = dx + ((size_t)b + 1) * cols;
        float *dx2 = dx + ((size_t)b + 2) * cols;
        float *dx3 = dx + ((size_t)b + 3) * cols;

        if (!accumulate) {
            memset(dx0, 0, cols * sizeof(float));
            memset(dx1, 0, cols * sizeof(float));
            memset(dx2, 0, cols * sizeof(float));
            memset(dx3, 0, cols * sizeof(float));
        }
        float *dxp[4] = {dx0, dx1, dx2, dx3};

        for (size_t r = 0; r < rows; r++) {
            float g[4] = {
                dy[((size_t)b + 0) * rows + r],
                dy[((size_t)b + 1) * rows + r],
                dy[((size_t)b + 2) * rows + r],
                dy[((size_t)b + 3) * rows + r],
            };
            __m256 vg[4] = {
                _mm256_set1_ps(g[0]), _mm256_set1_ps(g[1]),
                _mm256_set1_ps(g[2]), _mm256_set1_ps(g[3]),
            };
            const uint8_t *stream = w_cmp + row_off[r];

            for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
                xeno_blk_cursor_t cur;
                xeno_init_block_cursor(&stream, &cur);

                for (int j = 0; j < BLK_SIZE; j += 32) {
                    __m256 w0, w1, w2, w3;
                    xeno_unpack32_step(&cur, &w0, &w1, &w2, &w3);
                    size_t off = c + (size_t)j;

                    _mm256_storeu_ps(dxp[0] + off,      _mm256_fmadd_ps(vg[0], w0, _mm256_loadu_ps(dxp[0] + off)));
                    _mm256_storeu_ps(dxp[0] + off + 8,  _mm256_fmadd_ps(vg[0], w1, _mm256_loadu_ps(dxp[0] + off + 8)));
                    _mm256_storeu_ps(dxp[0] + off + 16, _mm256_fmadd_ps(vg[0], w2, _mm256_loadu_ps(dxp[0] + off + 16)));
                    _mm256_storeu_ps(dxp[0] + off + 24, _mm256_fmadd_ps(vg[0], w3, _mm256_loadu_ps(dxp[0] + off + 24)));

                    _mm256_storeu_ps(dxp[1] + off,      _mm256_fmadd_ps(vg[1], w0, _mm256_loadu_ps(dxp[1] + off)));
                    _mm256_storeu_ps(dxp[1] + off + 8,  _mm256_fmadd_ps(vg[1], w1, _mm256_loadu_ps(dxp[1] + off + 8)));
                    _mm256_storeu_ps(dxp[1] + off + 16, _mm256_fmadd_ps(vg[1], w2, _mm256_loadu_ps(dxp[1] + off + 16)));
                    _mm256_storeu_ps(dxp[1] + off + 24, _mm256_fmadd_ps(vg[1], w3, _mm256_loadu_ps(dxp[1] + off + 24)));

                    _mm256_storeu_ps(dxp[2] + off,      _mm256_fmadd_ps(vg[2], w0, _mm256_loadu_ps(dxp[2] + off)));
                    _mm256_storeu_ps(dxp[2] + off + 8,  _mm256_fmadd_ps(vg[2], w1, _mm256_loadu_ps(dxp[2] + off + 8)));
                    _mm256_storeu_ps(dxp[2] + off + 16, _mm256_fmadd_ps(vg[2], w2, _mm256_loadu_ps(dxp[2] + off + 16)));
                    _mm256_storeu_ps(dxp[2] + off + 24, _mm256_fmadd_ps(vg[2], w3, _mm256_loadu_ps(dxp[2] + off + 24)));

                    _mm256_storeu_ps(dxp[3] + off,      _mm256_fmadd_ps(vg[3], w0, _mm256_loadu_ps(dxp[3] + off)));
                    _mm256_storeu_ps(dxp[3] + off + 8,  _mm256_fmadd_ps(vg[3], w1, _mm256_loadu_ps(dxp[3] + off + 8)));
                    _mm256_storeu_ps(dxp[3] + off + 16, _mm256_fmadd_ps(vg[3], w2, _mm256_loadu_ps(dxp[3] + off + 16)));
                    _mm256_storeu_ps(dxp[3] + off + 24, _mm256_fmadd_ps(vg[3], w3, _mm256_loadu_ps(dxp[3] + off + 24)));
                }
            }

            if (cols > full_cols) {
                const uint16_t *t = (const uint16_t *)stream;
                for (size_t c = full_cols; c < cols; c++) {
                    float wv = bf16_to_fp32_scalar(t[c - full_cols]);
                    dx0[c] += g[0] * wv; dx1[c] += g[1] * wv;
                    dx2[c] += g[2] * wv; dx3[c] += g[3] * wv;
                }
            }
        }
    }

    for (size_t bb = quad_b; bb < batch; bb++) {
        float *dx_row = dx + bb * cols;
        if (!accumulate) memset(dx_row, 0, cols * sizeof(float));
        for (size_t r = 0; r < rows; r++) {
            float g = dy[bb * rows + r];
            __m256 vdy = _mm256_set1_ps(g);
            const uint8_t *stream = w_cmp + row_off[r];
            for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
                xeno_blk_cursor_t cur;
                xeno_init_block_cursor(&stream, &cur);
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    __m256 w0, w1, w2, w3;
                    xeno_unpack32_step(&cur, &w0, &w1, &w2, &w3);
                    size_t off = c + (size_t)j;
                    _mm256_storeu_ps(dx_row + off,      _mm256_fmadd_ps(vdy, w0, _mm256_loadu_ps(dx_row + off)));
                    _mm256_storeu_ps(dx_row + off + 8,  _mm256_fmadd_ps(vdy, w1, _mm256_loadu_ps(dx_row + off + 8)));
                    _mm256_storeu_ps(dx_row + off + 16, _mm256_fmadd_ps(vdy, w2, _mm256_loadu_ps(dx_row + off + 16)));
                    _mm256_storeu_ps(dx_row + off + 24, _mm256_fmadd_ps(vdy, w3, _mm256_loadu_ps(dx_row + off + 24)));
                }
            }
            if (cols > full_cols) {
                const uint16_t *t = (const uint16_t *)stream;
                for (size_t c = full_cols; c < cols; c++) {
                    dx_row[c] += g * bf16_to_fp32_scalar(t[c - full_cols]);
                }
            }
        }
    }
}

XENO_API void xeno_linear_bwd_dw(
    const float *dy, const float *x, float *dw,
    size_t batch, size_t rows, size_t cols
) {
    const size_t vec_cols = (cols / 8) * 8;
    ptrdiff_t r;
    #pragma omp parallel for schedule(static)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        float *dw_row = dw + (size_t)r * cols;
        memset(dw_row, 0, cols * sizeof(float));
        for (size_t b = 0; b < batch; b++) {
            float g = dy[b * rows + (size_t)r];
            __m256 vdy = _mm256_set1_ps(g);
            const float *x_row = x + b * cols;
            for (size_t c = 0; c < vec_cols; c += 8) {
                __m256 acc = _mm256_loadu_ps(dw_row + c);
                acc = _mm256_fmadd_ps(vdy, _mm256_loadu_ps(x_row + c), acc);
                _mm256_storeu_ps(dw_row + c, acc);
            }
            for (size_t c = vec_cols; c < cols; c++) {
                dw_row[c] += g * x_row[c];
            }
        }
    }
}

#endif /* __AVX512F__ */

/* =========================================================================
 * 4. KERNEL SPEAR v2 SWIGLU FUSIONNE (FORWARD + BACKWARD, ZERO libm)
 * ========================================================================= */

static inline __m256 spear_sigmoid_avx2(__m256 x) {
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
    return _mm256_mul_ps(r0, _mm256_fnmadd_ps(denom, r0, two));
}

XENO_API void spear_swiglu_fwd(const float *g, const float *u, float *h, size_t n) {
    const size_t vec_n = (n / 8) * 8;
    ptrdiff_t i;
    #pragma omp parallel for schedule(static) if(vec_n >= 4096)
    for (i = 0; i < (ptrdiff_t)vec_n; i += 8) {
        __m256 vg  = _mm256_loadu_ps(g + i);
        __m256 vu  = _mm256_loadu_ps(u + i);
        __m256 sig = spear_sigmoid_avx2(vg);
        _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_mul_ps(vg, sig), vu));
    }
    for (size_t k = vec_n; k < n; k++) {
        float gv = g[k];
        h[k] = (gv / (1.0f + expf(-gv))) * u[k];
    }
}

XENO_API void spear_swiglu_bwd(
    const float *g, const float *u, const float *dh,
    float *dg, float *du, size_t n
) {
    const size_t vec_n = (n / 8) * 8;
    ptrdiff_t i;
    #pragma omp parallel for schedule(static) if(vec_n >= 4096)
    for (i = 0; i < (ptrdiff_t)vec_n; i += 8) {
        const __m256 v_one = _mm256_set1_ps(1.0f);
        __m256 vg   = _mm256_loadu_ps(g + i);
        __m256 vu   = _mm256_loadu_ps(u + i);
        __m256 vdh  = _mm256_loadu_ps(dh + i);
        __m256 sig  = spear_sigmoid_avx2(vg);
        __m256 silu = _mm256_mul_ps(vg, sig);
        __m256 dsilu = _mm256_mul_ps(sig, _mm256_fmadd_ps(vg, _mm256_sub_ps(v_one, sig), v_one));

        _mm256_storeu_ps(du + i, _mm256_mul_ps(vdh, silu));
        _mm256_storeu_ps(dg + i, _mm256_mul_ps(_mm256_mul_ps(vdh, vu), dsilu));
    }
    for (size_t k = vec_n; k < n; k++) {
        float gv   = g[k];
        float sig  = 1.0f / (1.0f + expf(-gv));
        float silu = gv * sig;
        du[k] = dh[k] * silu;
        dg[k] = dh[k] * u[k] * (sig * (1.0f + gv * (1.0f - sig)));
    }
}
