#define XENO_BUILDING_DLL 1
#include "xeno_bf16_v3.h"
#include "xeno_container.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define XENO_API XENO_V3_EXPORT

#define BLK_SIZE 256

#ifdef _MSC_VER
#include <intrin.h>
static inline int xeno_ctz32(uint32_t x) {
    unsigned long idx;
    _BitScanForward(&idx, x);
    return (int)idx;
}
#define XENO_UNLIKELY(cond) (cond)
#else
#define xeno_ctz32(x)       __builtin_ctz(x)
#define XENO_UNLIKELY(cond) __builtin_expect(!!(cond), 0)
#endif

#define KC_TILE  256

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

/* =========================================================================
 * 1. CODEC XENO-BF16 v3 (9 MODES ADAPTATIFS, BIT-EXACT memcmp == 0)
 *   0x00 : Const Exp        [0x00][exp:1B][sm:256B]                          = 258 B (50.4%)
 *   0x01 : 2-bit 4-exp      [0x01][pal:4B][idx2b:64B][sm:256B]               = 325 B (63.5%)
 *   0x08 : 2-bit 4-value    [0x08][pal16:8B][idx2b:64B]                     = 73 B (14.3%)
 *   0x04 : 2-bit Top-3+Esc  [0x04][pal:3B][n_esc:2B][idx2b:64B][sm:256B][esc]= 326+n_esc B (~67-73%)
 *   0x06 : NF12 Shift-Nib   [0x06][base:1B][n_esc:2B][nib:128B][sm:256B][esc]= 388+n_esc B (~75.8%, AVX2)
 *   0x02 : 4-bit Top-15+Esc [0x02][pal:16B][n_esc:2B][nib:128B][sm:256B][esc]= 403+n_esc B (~78.7%)
 *   0x05 : Sparse ZeroMask  [0x05][mask:32B][nz:2B][nz_bf16:2*nz]            = 35+2*nz B (~37% @70%z)
 *   0x03 : Raw Fallback     [0x03][raw:512B]                                 = 513 B
 * ========================================================================= */

typedef struct {
    uint8_t  mode;
    uint8_t  base_exp;
    uint16_t n_esc;
    uint16_t nz_count;
    uint8_t  pal[16];
    uint8_t  lut[256];
} xeno_v3_plan_t;

static size_t plan_block_v3(const uint16_t *blk, xeno_v3_plan_t *plan) {
    uint16_t freq[256] = {0};
    uint8_t  uniq[16];
    int n_uniq = 0;
    uint16_t nz_count = 0;

    for (int i = 0; i < BLK_SIZE; i++) {
        uint16_t v = blk[i];
        if (v != 0) nz_count++;
        uint8_t e = (uint8_t)((v >> 7) & 0xFFu);
        if (freq[e] == 0) {
            if (n_uniq < 16) uniq[n_uniq] = e;
            n_uniq++;
        }
        freq[e]++;
    }

    /* Palette de valeurs complètes (mode 0x08) : jusqu'à 4 valeurs bf16 distinctes */
    uint16_t uniq_v[4];
    int n_uniq_v = 0, many_v = 0;
    for (int i = 0; i < BLK_SIZE; i++) {
        uint16_t v = blk[i];
        int m = 0;
        while (m < n_uniq_v && uniq_v[m] != v) m++;
        if (m < n_uniq_v) continue;
        if (n_uniq_v == 4) { many_v = 1; break; }
        uniq_v[n_uniq_v++] = v;
    }

    /* Trier top-15 exposants par fréquence décroissante */
    uint8_t top_exp[16] = {0};
    uint16_t top_freq[16] = {0};
    uint8_t used[256] = {0};
    int top_k = (n_uniq < 15) ? n_uniq : 15;
    for (int p = 0; p < top_k; p++) {
        uint16_t best_f = 0;
        int best_e = 0;
        for (int e = 0; e < 256; e++) {
            if (!used[e] && freq[e] > best_f) { best_f = freq[e]; best_e = e; }
        }
        used[best_e] = 1;
        top_exp[p]  = (uint8_t)best_e;
        top_freq[p] = best_f;
    }

    uint16_t cov3 = (top_k >= 1 ? top_freq[0] : 0) +
                    (top_k >= 2 ? top_freq[1] : 0) +
                    (top_k >= 3 ? top_freq[2] : 0);
    uint16_t cov7 = 0;
    int k7_lim = (top_k < 7) ? top_k : 7;
    for (int p = 0; p < k7_lim; p++) cov7 = (uint16_t)(cov7 + top_freq[p]);
    uint16_t cov15 = 0;
    for (int p = 0; p < top_k; p++) cov15 = (uint16_t)(cov15 + top_freq[p]);

    /* Mode 0x06 (NF12): O(256) sliding contiguous 15-exponent window [b .. b+14] */
    uint16_t win_sum = 0;
    for (int e = 0; e < 15; e++) win_sum = (uint16_t)(win_sum + freq[e]);
    uint16_t best_nf_cov = win_sum;
    uint8_t  best_nf_base = 0;
    for (int b = 1; b <= 241; b++) {
        win_sum = (uint16_t)(win_sum - freq[b - 1] + freq[b + 14]);
        if (win_sum > best_nf_cov) {
            best_nf_cov = win_sum;
            best_nf_base = (uint8_t)b;
        }
    }

    uint16_t esc3  = (uint16_t)(BLK_SIZE - cov3);
    uint16_t esc7  = (uint16_t)(BLK_SIZE - cov7);
    uint16_t esc15 = (uint16_t)(BLK_SIZE - cov15);
    uint16_t esc6  = (uint16_t)(BLK_SIZE - best_nf_cov);

    /* Coût en octets de chaque mode candidat */
    size_t best_sz = 1 + BLK_SIZE * sizeof(uint16_t);
    uint8_t best_mode = 0x03;

    size_t sz_sparse = 1 + (BLK_SIZE / 8) + 2 + (size_t)nz_count * 2;
    if (sz_sparse < best_sz) { best_sz = sz_sparse; best_mode = 0x05; }

    if (n_uniq == 1) {
        size_t sz0 = 1 + 1 + BLK_SIZE;
        if (sz0 < best_sz) { best_sz = sz0; best_mode = 0x00; }
    } else if (n_uniq <= 4) {
        size_t sz1 = 1 + 4 + (BLK_SIZE / 4) + BLK_SIZE;
        if (sz1 < best_sz) { best_sz = sz1; best_mode = 0x01; }
    }

    size_t sz4 = 1 + 3 + 2 + (BLK_SIZE / 4) + BLK_SIZE + (size_t)esc3;
    if (sz4 < best_sz) { best_sz = sz4; best_mode = 0x04; }

    /* Mode 0x07 (Top7-3Bit): [mode:1][pal:7][n_esc:2][p3:96][sm:256][esc:n_esc] = 362 + n_esc B (~72.0%) */
    size_t sz7 = 1 + 7 + 2 + (BLK_SIZE * 3) / 8 + BLK_SIZE + (size_t)esc7;
    if (sz7 < best_sz) { best_sz = sz7; best_mode = 0x07; }

    size_t sz6 = 1 + 1 + 2 + (BLK_SIZE / 2) + BLK_SIZE + (size_t)esc6;
    if (sz6 < best_sz) { best_sz = sz6; best_mode = 0x06; }

    size_t sz2 = 1 + 16 + 2 + (BLK_SIZE / 2) + BLK_SIZE + (size_t)esc15;
    if (sz2 < best_sz) { best_sz = sz2; best_mode = 0x02; }

    /* Mode 0x08 (2-bit 4-value palette): only when the block has 2..4 distinct
       values. A constant block keeps 0x00, its dedicated one-exponent format. */
    if (n_uniq_v >= 2 && !many_v) {
        size_t sz8 = 1 + 8 + BLK_SIZE / 4;
        if (sz8 < best_sz) { best_sz = sz8; best_mode = 0x08; }
    }

    plan->mode     = best_mode;
    plan->base_exp = best_nf_base;
    plan->nz_count = nz_count;
    plan->n_esc    = 0;
    memset(plan->pal, 0, 16);

    if (best_mode == 0x00) {
        plan->pal[0] = uniq[0];
    } else if (best_mode == 0x01) {
        memset(plan->lut, 0, 256);
        for (int p = 0; p < n_uniq; p++) {
            plan->pal[p] = uniq[p];
            plan->lut[uniq[p]] = (uint8_t)p;
        }
    } else if (best_mode == 0x04) {
        memset(plan->lut, 0x03, 256);
        int k3 = (top_k < 3) ? top_k : 3;
        for (int p = 0; p < k3; p++) {
            plan->pal[p] = top_exp[p];
            plan->lut[top_exp[p]] = (uint8_t)p;
        }
        plan->n_esc = esc3;
    } else if (best_mode == 0x07) {
        memset(plan->lut, 0x07, 256);
        for (int p = 0; p < k7_lim; p++) {
            plan->pal[p] = top_exp[p];
            plan->lut[top_exp[p]] = (uint8_t)p;
        }
        plan->n_esc = esc7;
    } else if (best_mode == 0x06) {
        memset(plan->lut, 0x0F, 256);
        for (int k = 0; k < 15; k++) {
            plan->lut[best_nf_base + k] = (uint8_t)k;
        }
        plan->n_esc = esc6;
    } else if (best_mode == 0x02) {
        memset(plan->lut, 0x0F, 256);
        for (int p = 0; p < top_k; p++) {
            plan->pal[p] = top_exp[p];
            plan->lut[top_exp[p]] = (uint8_t)p;
        }
        plan->n_esc = esc15;
    } else if (best_mode == 0x08) {
        for (int p = 0; p < n_uniq_v; p++) memcpy(plan->pal + 2 * p, &uniq_v[p], 2);
    }

    return best_sz;
}

/* 64-element adaptive sub-block for non-256-multiple row tails (e.g. cols=896 -> 3x256 + 2x64) */
static size_t plan_subblk64(const uint16_t *blk, uint8_t *out_mode, uint8_t *out_base, uint8_t *out_aux) {
    uint8_t hist[256] = {0};
    uint8_t nz = 0;
    for (int i = 0; i < 64; i++) {
        hist[(blk[i] >> 7) & 0xFFu]++;
        if (blk[i] != 0) nz++;
    }
    int uniq = 0;
    uint8_t first_e = 0;
    for (int e = 0; e < 256; e++) {
        if (hist[e]) {
            if (uniq == 0) first_e = (uint8_t)e;
            uniq++;
        }
    }
    /* Mode 0x00: constant exponent (66 B) */
    size_t best_sz = 129u; /* Mode 0x03 raw fallback: 1 + 128 B */
    uint8_t best_mode = 0x03u, best_base = 0u, best_aux = 0u;
    if (uniq == 1) {
        best_sz = 66u;
        best_mode = 0x00u;
        best_base = first_e;
    }
    /* Mode 0x05: sparse zero-bitmap (1 + 8 + 1 + 2*nz = 10 + 2*nz B) */
    size_t sz5 = 10u + (size_t)nz * 2u;
    if (sz5 < best_sz) {
        best_sz = sz5;
        best_mode = 0x05u;
        best_aux = nz;
    }
    /* Mode 0x06: NF12 contiguous 15-exponent window (1 + 1 + 1 + 32 + 64 + n_esc = 99 + n_esc B) */
    int win = 0;
    for (int k = 0; k < 15; k++) win += hist[k];
    int best_cov = win;
    uint8_t nf_base = 0;
    for (int b = 1; b <= 241; b++) {
        win += hist[b + 14] - hist[b - 1];
        if (win > best_cov) {
            best_cov = win;
            nf_base = (uint8_t)b;
        }
    }
    uint8_t n_esc = (uint8_t)(64 - best_cov);
    size_t sz6 = 99u + (size_t)n_esc;
    if (sz6 < best_sz) {
        best_sz = sz6;
        best_mode = 0x06u;
        best_base = nf_base;
        best_aux = n_esc;
    }
    *out_mode = best_mode;
    *out_base = best_base;
    *out_aux  = best_aux;
    return best_sz;
}

static size_t encode_subblk64(const uint16_t *blk, uint8_t *dst) {
    uint8_t mode, base_e, aux;
    plan_subblk64(blk, &mode, &base_e, &aux);
    size_t pos = 0;
    dst[pos++] = mode;
    if (mode == 0x00u) {
        dst[pos++] = base_e;
        for (int i = 0; i < 64; i++) {
            uint16_t v = blk[i];
            dst[pos++] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
        }
    } else if (mode == 0x05u) {
        uint8_t *mask_p = dst + pos; pos += 8;
        memset(mask_p, 0, 8);
        dst[pos++] = aux;
        uint16_t *nz_dst = (uint16_t *)(dst + pos);
        size_t k = 0;
        for (int i = 0; i < 64; i++) {
            if (blk[i] != 0) {
                mask_p[i >> 3] |= (uint8_t)(1u << (i & 7));
                nz_dst[k++] = blk[i];
            }
        }
        pos += k * sizeof(uint16_t);
    } else if (mode == 0x06u) {
        dst[pos++] = base_e;
        dst[pos++] = aux;
        uint8_t *nib_p = dst + pos; pos += 32;
        uint8_t *sm_p  = dst + pos; pos += 64;
        uint8_t *esc_p = dst + pos;
        size_t ec = 0;
        for (int i = 0; i < 64; i += 2) {
            uint16_t v0 = blk[i], v1 = blk[i + 1];
            uint8_t e0 = (uint8_t)((v0 >> 7) & 0xFFu), e1 = (uint8_t)((v1 >> 7) & 0xFFu);
            sm_p[i]     = (uint8_t)(((v0 >> 8) & 0x80u) | (v0 & 0x7Fu));
            sm_p[i + 1] = (uint8_t)(((v1 >> 8) & 0x80u) | (v1 & 0x7Fu));
            uint8_t id0 = (e0 >= base_e && e0 <= (uint8_t)(base_e + 14u)) ? (uint8_t)(e0 - base_e) : 0x0Fu;
            uint8_t id1 = (e1 >= base_e && e1 <= (uint8_t)(base_e + 14u)) ? (uint8_t)(e1 - base_e) : 0x0Fu;
            if (id0 == 0x0Fu) esc_p[ec++] = e0;
            if (id1 == 0x0Fu) esc_p[ec++] = e1;
            nib_p[i / 2] = (uint8_t)(id0 | (id1 << 4));
        }
        pos += ec;
    } else {
        memcpy(dst + pos, blk, 64 * sizeof(uint16_t));
        pos += 64 * sizeof(uint16_t);
    }
    return pos;
}

static inline size_t decode_subblk64_to_bf16(const uint8_t *p0, uint16_t *out) {
    const uint8_t *p = p0;
    uint8_t mode = *p++;
    if (mode == 0x03u) {
        memcpy(out, p, 64 * sizeof(uint16_t));
        return (size_t)(p + 128 - p0);
    }
    if (mode == 0x05u) {
        const uint8_t *mask_p = p; p += 8;
        uint8_t nz = *p++;
        const uint16_t *nz_src = (const uint16_t *)p;
        p += (size_t)nz * sizeof(uint16_t);
        memset(out, 0, 64 * sizeof(uint16_t));
        size_t k = 0;
        for (int bi = 0; bi < 8; bi++) {
            uint32_t m = mask_p[bi];
            while (m) {
                int bit = xeno_ctz32(m);
                out[bi * 8 + bit] = nz_src[k++];
                m &= m - 1;
            }
        }
        return (size_t)(p - p0);
    }
    const __m256i sign_mask = _mm256_set1_epi16((short)0x8000);
    const __m256i mant_mask = _mm256_set1_epi16(0x007F);
    const __m128i mask0f    = _mm_set1_epi8(0x0F);
    if (mode == 0x00u) {
        __m128i exp_c = _mm_set1_epi8((char)(*p++));
        const uint8_t *sm_p = p; p += 64;
        for (int j = 0; j < 64; j += 32) {
            __m128i sm_lo = _mm_loadu_si128((const __m128i *)(sm_p + j));
            __m128i sm_hi = _mm_loadu_si128((const __m128i *)(sm_p + j + 16));
            __m256i sm16_0 = _mm256_cvtepu8_epi16(sm_lo);
            __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(sm16_0, mant_mask),
                                _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_c), 7)),
                _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask));
            __m256i sm16_1 = _mm256_cvtepu8_epi16(sm_hi);
            __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(sm16_1, mant_mask),
                                _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_c), 7)),
                _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask));
            _mm256_storeu_si256((__m256i *)(out + j),      bf0);
            _mm256_storeu_si256((__m256i *)(out + j + 16), bf1);
        }
        return (size_t)(p - p0);
    }
    /* Mode 0x06 */
    __m128i exp_c = _mm_set1_epi8((char)(*p++));
    uint8_t n_esc = *p++;
    const uint8_t *idx_p = p; p += 32;
    const uint8_t *sm_p  = p; p += 64;
    const uint8_t *esc_p = p; p += n_esc;
    for (int j = 0; j < 64; j += 32) {
        __m128i nb = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
        __m128i lo = _mm_and_si128(nb, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(nb, 4), mask0f);
        __m128i i0 = _mm_unpacklo_epi8(lo, hi);
        __m128i i1 = _mm_unpackhi_epi8(lo, hi);
        __m128i exp_lo = _mm_add_epi8(i0, exp_c);
        __m128i exp_hi = _mm_add_epi8(i1, exp_c);
        uint32_t eb = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f)) |
                      ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f)) << 16);
        if (XENO_UNLIKELY(eb != 0)) {
            uint8_t tmp[32];
            _mm_storeu_si128((__m128i *)tmp, exp_lo);
            _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
            while (eb) {
                int bit = xeno_ctz32(eb);
                tmp[bit] = *esc_p++;
                eb &= eb - 1;
            }
            exp_lo = _mm_loadu_si128((const __m128i *)tmp);
            exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
        }
        __m128i sm_lo  = _mm_loadu_si128((const __m128i *)(sm_p + j));
        __m128i sm_hi  = _mm_loadu_si128((const __m128i *)(sm_p + j + 16));
        __m256i sm16_0 = _mm256_cvtepu8_epi16(sm_lo);
        __m256i bf0    = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(sm16_0, mant_mask),
                            _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
            _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask));
        __m256i sm16_1 = _mm256_cvtepu8_epi16(sm_hi);
        __m256i bf1    = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(sm16_1, mant_mask),
                            _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
            _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask));
        _mm256_storeu_si256((__m256i *)(out + j),      bf0);
        _mm256_storeu_si256((__m256i *)(out + j + 16), bf1);
    }
    return (size_t)(p - p0);
}

static size_t measure_row_v3(const uint16_t *row, size_t cols) {
    size_t bytes = 0;
    size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    xeno_v3_plan_t plan;
    for (size_t c = 0; c < full_cols; c += BLK_SIZE) bytes += plan_block_v3(row + c, &plan);
    size_t rem_c = full_cols;
    while (rem_c + 64u <= cols) {
        uint8_t m, b, a;
        bytes += plan_subblk64(row + rem_c, &m, &b, &a);
        rem_c += 64u;
    }
    bytes += (cols - rem_c) * sizeof(uint16_t);
    return bytes;
}

static size_t encode_block_v3(const uint16_t *blk, uint8_t *dst) {
    size_t pos = 0;
    xeno_v3_plan_t plan;
    plan_block_v3(blk, &plan);
    dst[pos++] = plan.mode;

    if (plan.mode == 0x00) {
        dst[pos++] = plan.pal[0];
        for (int i = 0; i < BLK_SIZE; i++) {
            uint16_t v = blk[i];
            dst[pos++] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
        }
    } else if (plan.mode == 0x01) {
        memcpy(dst + pos, plan.pal, 4); pos += 4;
        uint8_t *idx_p = dst + pos; pos += BLK_SIZE / 4;
        uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
        for (int i = 0; i < BLK_SIZE; i += 4) {
            uint8_t b = 0;
            for (int m = 0; m < 4; m++) {
                uint16_t v = blk[i + m];
                sm_p[i + m] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                b |= (uint8_t)((plan.lut[(v >> 7) & 0xFFu] & 0x03u) << (2 * m));
            }
            idx_p[i / 4] = b;
        }
    } else if (plan.mode == 0x08) {
        uint16_t p16[4];
        memcpy(p16, plan.pal, 8);
        memcpy(dst + pos, p16, 8); pos += 8;
        uint8_t *idx_p = dst + pos; pos += BLK_SIZE / 4;
        for (int i = 0; i < BLK_SIZE; i += 4) {
            uint8_t b = 0;
            for (int m = 0; m < 4; m++) {
                uint16_t v = blk[i + m];
                uint8_t id = 0;
                while (id < 3 && p16[id] != v) id++;
                b |= (uint8_t)(id << (2 * m));
            }
            idx_p[i / 4] = b;
        }
    } else if (plan.mode == 0x04) {
        memcpy(dst + pos, plan.pal, 3); pos += 3;
        uint16_t n_esc = plan.n_esc;
        memcpy(dst + pos, &n_esc, 2); pos += 2;
        uint8_t *idx_p = dst + pos; pos += BLK_SIZE / 4;
        uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
        uint8_t *esc_p = dst + pos;
        size_t ec = 0;
        for (int i = 0; i < BLK_SIZE; i += 4) {
            uint8_t b = 0;
            for (int m = 0; m < 4; m++) {
                uint16_t v = blk[i + m];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFu);
                sm_p[i + m] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                uint8_t id = plan.lut[e];
                if (id == 0x03u) esc_p[ec++] = e;
                b |= (uint8_t)((id & 0x03u) << (2 * m));
            }
            idx_p[i / 4] = b;
        }
        pos += ec;
    } else if (plan.mode == 0x07) {
        memcpy(dst + pos, plan.pal, 7); pos += 7;
        uint16_t n_esc = plan.n_esc;
        memcpy(dst + pos, &n_esc, 2); pos += 2;
        uint8_t *p3_p  = dst + pos; pos += (BLK_SIZE * 3) / 8;
        uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
        uint8_t *esc_p = dst + pos;
        size_t ec = 0;
        for (int i = 0; i < BLK_SIZE; i += 8) {
            uint32_t acc24 = 0;
            for (int k = 0; k < 8; k++) {
                uint16_t v = blk[i + k];
                uint8_t e = (uint8_t)((v >> 7) & 0xFFu);
                sm_p[i + k] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
                uint8_t id = plan.lut[e];
                if (id == 0x07u) esc_p[ec++] = e;
                acc24 |= ((uint32_t)(id & 0x07u) << (3 * k));
            }
            int bo = (i >> 3) * 3;
            p3_p[bo]     = (uint8_t)(acc24 & 0xFFu);
            p3_p[bo + 1] = (uint8_t)((acc24 >> 8) & 0xFFu);
            p3_p[bo + 2] = (uint8_t)((acc24 >> 16) & 0xFFu);
        }
        pos += ec;
    } else if (plan.mode == 0x06) {
        dst[pos++] = plan.base_exp;
        uint16_t n_esc = plan.n_esc;
        memcpy(dst + pos, &n_esc, 2); pos += 2;
        uint8_t *nib_p = dst + pos; pos += BLK_SIZE / 2;
        uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
        uint8_t *esc_p = dst + pos;
        size_t ec = 0;
        for (int i = 0; i < BLK_SIZE; i += 2) {
            uint16_t v0 = blk[i], v1 = blk[i + 1];
            uint8_t e0 = (uint8_t)((v0 >> 7) & 0xFFu), e1 = (uint8_t)((v1 >> 7) & 0xFFu);
            sm_p[i]     = (uint8_t)(((v0 >> 8) & 0x80u) | (v0 & 0x7Fu));
            sm_p[i + 1] = (uint8_t)(((v1 >> 8) & 0x80u) | (v1 & 0x7Fu));
            uint8_t id0 = plan.lut[e0], id1 = plan.lut[e1];
            if (id0 == 0x0Fu) esc_p[ec++] = e0;
            if (id1 == 0x0Fu) esc_p[ec++] = e1;
            nib_p[i / 2] = (uint8_t)((id0 & 0x0Fu) | ((id1 & 0x0Fu) << 4));
        }
        pos += ec;
    } else if (plan.mode == 0x02) {
        memcpy(dst + pos, plan.pal, 16); pos += 16;
        uint16_t n_esc = plan.n_esc;
        memcpy(dst + pos, &n_esc, 2); pos += 2;
        uint8_t *nib_p = dst + pos; pos += BLK_SIZE / 2;
        uint8_t *sm_p  = dst + pos; pos += BLK_SIZE;
        uint8_t *esc_p = dst + pos;
        size_t ec = 0;
        for (int i = 0; i < BLK_SIZE; i += 2) {
            uint16_t v0 = blk[i], v1 = blk[i + 1];
            uint8_t e0 = (uint8_t)((v0 >> 7) & 0xFFu), e1 = (uint8_t)((v1 >> 7) & 0xFFu);
            sm_p[i]     = (uint8_t)(((v0 >> 8) & 0x80u) | (v0 & 0x7Fu));
            sm_p[i + 1] = (uint8_t)(((v1 >> 8) & 0x80u) | (v1 & 0x7Fu));
            uint8_t id0 = plan.lut[e0], id1 = plan.lut[e1];
            if (id0 == 0x0Fu) esc_p[ec++] = e0;
            if (id1 == 0x0Fu) esc_p[ec++] = e1;
            nib_p[i / 2] = (uint8_t)((id0 & 0x0Fu) | ((id1 & 0x0Fu) << 4));
        }
        pos += ec;
    } else if (plan.mode == 0x05) {
        uint8_t *mask_p = dst + pos; pos += BLK_SIZE / 8;
        memset(mask_p, 0, BLK_SIZE / 8);
        uint16_t nz = plan.nz_count;
        memcpy(dst + pos, &nz, 2); pos += 2;
        uint16_t *nz_dst = (uint16_t *)(dst + pos);
        size_t k = 0;
        for (int i = 0; i < BLK_SIZE; i++) {
            if (blk[i] != 0) {
                mask_p[i >> 3] |= (uint8_t)(1u << (i & 7));
                nz_dst[k++] = blk[i];
            }
        }
        pos += k * sizeof(uint16_t);
    } else {
        memcpy(dst + pos, blk, BLK_SIZE * sizeof(uint16_t));
        pos += BLK_SIZE * sizeof(uint16_t);
    }
    return pos;
}

static void encode_row_v3(const uint16_t *row, size_t cols, uint8_t *dst) {
    size_t pos = 0;
    size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        pos += encode_block_v3(row + c, dst + pos);
    }
    size_t rem_c = full_cols;
    while (rem_c + 64u <= cols) {
        pos += encode_subblk64(row + rem_c, dst + pos);
        rem_c += 64u;
    }
    if (cols > rem_c) memcpy(dst + pos, row + rem_c, (cols - rem_c) * sizeof(uint16_t));
}

XENO_API size_t xeno_v3_pack_bf16(
    const uint16_t *w, size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
) {
    ptrdiff_t r;
    #pragma omp parallel for schedule(static) if(rows >= 8)
    for (r = 0; r < (ptrdiff_t)rows; r++) row_sizes[r] = measure_row_v3(w + (size_t)r * cols, cols);
    size_t total = 0;
    for (size_t i = 0; i < rows; i++) { row_offsets[i] = total; total += row_sizes[i]; }
    row_offsets[rows] = total;
    #pragma omp parallel for schedule(static) if(rows >= 8)
    for (r = 0; r < (ptrdiff_t)rows; r++) encode_row_v3(w + (size_t)r * cols, cols, dst + row_offsets[r]);
    return total;
}

/* 4-op AVX2 Top7-3Bit unpack: 6 bytes (followed by >=2 bytes of p3/sm) -> 16 uint8 codes in [0..7] */
static inline __m128i unpack16_3bit_avx2(const uint8_t *p3_ptr) {
    const __m128i shuf0 = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3);
    const __m128i shuf1 = _mm_setr_epi8(3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6);
    const __m128i mul3  = _mm_setr_epi16(128, 16, 2, 64, 8, 1, 32, 4);
    const __m128i m07   = _mm_set1_epi16(0x0007);
    __m128i raw = _mm_loadl_epi64((const __m128i *)p3_ptr);
    __m128i c0  = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shuf0), mul3), 7), m07);
    __m128i c1  = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shuf1), mul3), 7), m07);
    return _mm_packus_epi16(c0, c1);
}

/* 16 bytes of 2-bit codes (64 weights) -> four __m128i of 16 ordered code bytes */
static inline void unpack2bit64(const uint8_t *p, __m128i out[4]) {
    const __m128i m03 = _mm_set1_epi8(0x03);
    __m128i b = _mm_loadu_si128((const __m128i *)p);
    __m128i a = _mm_and_si128(b, m03);
    __m128i c = _mm_and_si128(_mm_srli_epi16(b, 2), m03);
    __m128i d = _mm_and_si128(_mm_srli_epi16(b, 4), m03);
    __m128i e = _mm_and_si128(_mm_srli_epi16(b, 6), m03);
    __m128i ac0 = _mm_unpacklo_epi8(a, c), ac1 = _mm_unpackhi_epi8(a, c);
    __m128i de0 = _mm_unpacklo_epi8(d, e), de1 = _mm_unpackhi_epi8(d, e);
    out[0] = _mm_unpacklo_epi16(ac0, de0);
    out[1] = _mm_unpackhi_epi16(ac0, de0);
    out[2] = _mm_unpacklo_epi16(ac1, de1);
    out[3] = _mm_unpackhi_epi16(ac1, de1);
}

/* Décode une ligne compressée v3/v4 en BF16 brut (AVX2 vectorisé, 32 BF16/iter, bit-exact, option NT) */
static inline void decode_row_v3_to_bf16_impl(
    const uint8_t *p, size_t cols, uint16_t *dst_row, int use_nt
) {
    const size_t full_cols  = (cols / BLK_SIZE) * BLK_SIZE;
    const int nt_safe       = use_nt && ((((uintptr_t)dst_row) & 31u) == 0u);
    const __m256i sign_mask = _mm256_set1_epi16((short)0x8000);
    const __m256i mant_mask = _mm256_set1_epi16(0x007F);
    const __m128i mask03    = _mm_set1_epi8(0x03);
    const __m128i mask07    = _mm_set1_epi8(0x07);
    const __m128i mask0f    = _mm_set1_epi8(0x0F);
    const __m128i shifts2   = _mm_setr_epi32(0, 2, 4, 6);
    const __m128i perm2     = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        uint8_t mode = *p++;
        uint16_t *out = dst_row + c;

        if (mode == 0x03) {
            if (nt_safe) {
                for (int j = 0; j < BLK_SIZE; j += 16) {
                    _mm256_stream_si256((__m256i *)(out + j),
                                        _mm256_loadu_si256((const __m256i *)(p + j * 2)));
                }
            } else {
                memcpy(out, p, BLK_SIZE * sizeof(uint16_t));
            }
            p += BLK_SIZE * sizeof(uint16_t);
            continue;
        }
        if (mode == 0x05) {
            const uint8_t *mask_p = p; p += BLK_SIZE / 8;
            uint16_t nz; memcpy(&nz, p, 2); p += 2;
            const uint16_t *nz_src = (const uint16_t *)p;
            p += (size_t)nz * sizeof(uint16_t);
            memset(out, 0, BLK_SIZE * sizeof(uint16_t));
            size_t k = 0;
            for (int byte_i = 0; byte_i < BLK_SIZE / 8; byte_i++) {
                uint32_t m = mask_p[byte_i];
                while (m) {
                    int bit = xeno_ctz32(m);
                    out[byte_i * 8 + bit] = nz_src[k++];
                    m &= m - 1;
                }
            }
            continue;
        }

        if (mode == 0x08) {
            uint16_t p16[4];
            memcpy(p16, p, 8); p += 8;
            const uint8_t *idx_p = p; p += BLK_SIZE / 4;
            __m256i pal8 = _mm256_setr_epi32(p16[0], p16[1], p16[2], p16[3],
                                            p16[0], p16[1], p16[2], p16[3]);
            for (int j = 0; j < BLK_SIZE; j += 64) {
                __m128i i[4];
                unpack2bit64(idx_p + j / 4, i);
                for (int q = 0; q < 4; q++) {
                    __m256i v0 = _mm256_permutevar8x32_epi32(pal8, _mm256_cvtepu8_epi32(i[q]));
                    __m256i v1 = _mm256_permutevar8x32_epi32(pal8, _mm256_cvtepu8_epi32(_mm_srli_si128(i[q], 8)));
                    __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
                    _mm256_storeu_si256((__m256i *)(out + j + q * 16), pk);
                }
            }
            continue;
        }

        if (mode == 0x07) {
            uint64_t p7 = 0;
            memcpy(&p7, p, 7);
            __m128i pal = _mm_cvtsi64_si128((long long)p7);
            p += 7;
            uint16_t n_esc; memcpy(&n_esc, p, 2); p += 2;
            const uint8_t *idx_p = p; p += (BLK_SIZE * 3) / 8;
            const uint8_t *sm_p  = p; p += BLK_SIZE;
            const uint8_t *esc_p = p; p += n_esc;

            for (int j = 0; j < BLK_SIZE; j += 32) {
                __m128i i0 = unpack16_3bit_avx2(idx_p + (j >> 3) * 3);
                __m128i i1 = unpack16_3bit_avx2(idx_p + ((j + 16) >> 3) * 3);
                __m128i exp_lo = _mm_shuffle_epi8(pal, i0);
                __m128i exp_hi = _mm_shuffle_epi8(pal, i1);
                uint32_t eb = 0;
                if (n_esc > 0) {
                    eb = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask07)) |
                         ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask07)) << 16);
                }
                if (nt_safe && XENO_UNLIKELY(eb != 0)) {
                    uint8_t tmp[32];
                    _mm_storeu_si128((__m128i *)tmp, exp_lo);
                    _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                    while (eb) { int lane = xeno_ctz32(eb); tmp[lane] = *esc_p++; eb &= eb - 1; }
                    exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                    exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                }
                __m256i sm16_0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_p + j)));
                __m256i bf0    = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(sm16_0, mant_mask),
                                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                    _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask));
                __m256i sm16_1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_p + j + 16)));
                __m256i bf1    = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(sm16_1, mant_mask),
                                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                    _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask));
                if (nt_safe) {
                    _mm256_stream_si256((__m256i *)(out + j),      bf0);
                    _mm256_stream_si256((__m256i *)(out + j + 16), bf1);
                } else {
                    _mm256_storeu_si256((__m256i *)(out + j),      bf0);
                    _mm256_storeu_si256((__m256i *)(out + j + 16), bf1);
                    while (eb) {
                        int lane = xeno_ctz32(eb);
                        uint16_t s = sm_p[j + lane];
                        uint16_t ev = *esc_p++;
                        out[j + lane] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
                        eb &= eb - 1;
                    }
                }
            }
            continue;
        }
        if (mode == 0x06) {
            __m128i exp_c = _mm_set1_epi8((char)(*p++));
            uint16_t n_esc; memcpy(&n_esc, p, 2); p += 2;
            const uint8_t *idx_p = p; p += BLK_SIZE / 2;
            const uint8_t *sm_p  = p; p += BLK_SIZE;
            const uint8_t *esc_p = p; p += n_esc;

            for (int j = 0; j < BLK_SIZE; j += 32) {
                __m128i pk  = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
                __m128i ilo = _mm_and_si128(pk, mask0f);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                __m128i i0  = _mm_unpacklo_epi8(ilo, ihi);
                __m128i i1  = _mm_unpackhi_epi8(ilo, ihi);
                __m128i exp_lo = _mm_add_epi8(i0, exp_c);
                __m128i exp_hi = _mm_add_epi8(i1, exp_c);
                uint32_t eb = 0;
                if (n_esc > 0) {
                    eb = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f)) |
                         ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f)) << 16);
                }
                if (nt_safe && XENO_UNLIKELY(eb != 0)) {
                    uint8_t tmp[32];
                    _mm_storeu_si128((__m128i *)tmp, exp_lo);
                    _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                    while (eb) { int lane = xeno_ctz32(eb); tmp[lane] = *esc_p++; eb &= eb - 1; }
                    exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                    exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                }
                __m256i sm16_0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_p + j)));
                __m256i bf0    = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(sm16_0, mant_mask),
                                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                    _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask));
                __m256i sm16_1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(sm_p + j + 16)));
                __m256i bf1    = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(sm16_1, mant_mask),
                                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                    _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask));
                if (nt_safe) {
                    _mm256_stream_si256((__m256i *)(out + j),      bf0);
                    _mm256_stream_si256((__m256i *)(out + j + 16), bf1);
                } else {
                    _mm256_storeu_si256((__m256i *)(out + j),      bf0);
                    _mm256_storeu_si256((__m256i *)(out + j + 16), bf1);
                    while (eb) {
                        int lane = xeno_ctz32(eb);
                        uint16_t s = sm_p[j + lane];
                        uint16_t ev = *esc_p++;
                        out[j + lane] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
                        eb &= eb - 1;
                    }
                }
            }
            continue;
        }

        __m128i pal   = _mm_setzero_si128();
        __m128i exp_c = _mm_setzero_si128();
        uint16_t n_esc = 0;
        const uint8_t *idx_p = NULL, *sm_p = NULL, *esc_p = NULL;

        if (mode == 0x00) {
            exp_c = _mm_set1_epi8((char)(*p++));
            sm_p = p; p += BLK_SIZE;
        } else if (mode == 0x01) {
            uint32_t p4; memcpy(&p4, p, 4); pal = _mm_cvtsi32_si128((int)p4); p += 4;
            idx_p = p; p += BLK_SIZE / 4;
            sm_p  = p; p += BLK_SIZE;
        } else if (mode == 0x04) {
            uint32_t p4 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            pal = _mm_cvtsi32_si128((int)p4); p += 3;
            memcpy(&n_esc, p, 2); p += 2;
            idx_p = p; p += BLK_SIZE / 4;
            sm_p  = p; p += BLK_SIZE;
            esc_p = p; p += n_esc;
        } else { /* mode == 0x02 */
            pal = _mm_loadu_si128((const __m128i *)p); p += 16;
            memcpy(&n_esc, p, 2); p += 2;
            idx_p = p; p += BLK_SIZE / 2;
            sm_p  = p; p += BLK_SIZE;
            esc_p = p; p += n_esc;
        }

        for (int j = 0; j < BLK_SIZE; j += 32) {
            __m128i exp_lo, exp_hi;
            if (mode == 0x00) {
                exp_lo = exp_c; exp_hi = exp_c;
            } else if (mode == 0x01 || mode == 0x04) {
                uint32_t w0, w1;
                memcpy(&w0, idx_p + (j / 4), 4);
                memcpy(&w1, idx_p + (j / 4) + 4, 4);
                __m128i i0 = _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w0), shifts2), mask03), perm2);
                __m128i i1 = _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w1), shifts2), mask03), perm2);
                exp_lo = _mm_shuffle_epi8(pal, i0);
                exp_hi = _mm_shuffle_epi8(pal, i1);
                if (mode == 0x04 && n_esc > 0) {
                    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask03));
                    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask03));
                    uint32_t eb = m_lo | (m_hi << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) {
                            int lane = xeno_ctz32(eb);
                            tmp[lane] = *esc_p++;
                            eb &= eb - 1;
                        }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
            } else { /* mode == 0x02 */
                __m128i pk  = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
                __m128i ilo = _mm_and_si128(pk, mask0f);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                __m128i i0  = _mm_unpacklo_epi8(ilo, ihi);
                __m128i i1  = _mm_unpackhi_epi8(ilo, ihi);
                exp_lo = _mm_shuffle_epi8(pal, i0);
                exp_hi = _mm_shuffle_epi8(pal, i1);
                if (n_esc > 0) {
                    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f));
                    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f));
                    uint32_t eb = m_lo | (m_hi << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) {
                            int lane = xeno_ctz32(eb);
                            tmp[lane] = *esc_p++;
                            eb &= eb - 1;
                        }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
            }

            __m128i sm_lo  = _mm_loadu_si128((const __m128i *)(sm_p + j));
            __m128i sm_hi  = _mm_loadu_si128((const __m128i *)(sm_p + j + 16));
            __m256i sm16_0 = _mm256_cvtepu8_epi16(sm_lo);
            __m256i bf0    = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(sm16_0, mant_mask),
                                _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask));
            __m256i sm16_1 = _mm256_cvtepu8_epi16(sm_hi);
            __m256i bf1    = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(sm16_1, mant_mask),
                                _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask));

            if (nt_safe) {
                _mm256_stream_si256((__m256i *)(out + j),      bf0);
                _mm256_stream_si256((__m256i *)(out + j + 16), bf1);
            } else {
                _mm256_storeu_si256((__m256i *)(out + j),      bf0);
                _mm256_storeu_si256((__m256i *)(out + j + 16), bf1);
            }
        }
    }
    size_t rem_c = full_cols;
    while (rem_c + 64u <= cols) {
        p += decode_subblk64_to_bf16(p, dst_row + rem_c);
        rem_c += 64u;
    }
    if (cols > rem_c) memcpy(dst_row + rem_c, p, (cols - rem_c) * sizeof(uint16_t));
}

static inline void decode_row_v3_to_bf16(const uint8_t *p, size_t cols, uint16_t *dst_row) {
    decode_row_v3_to_bf16_impl(p, cols, dst_row, 0);
}

/* Décode une ligne compressée v3/v4/v0.9 directement en FP32 (AVX2 accéléré pour L1 tile) */
static inline void decode_row_v3_to_fp32(const uint8_t *p, size_t cols, float *dst_f32) {
    const size_t full_cols  = (cols / BLK_SIZE) * BLK_SIZE;
    const __m256i sign_mask = _mm256_set1_epi16((short)0x8000);
    const __m256i mant_mask = _mm256_set1_epi16(0x007F);
    const __m128i mask03    = _mm_set1_epi8(0x03);
    const __m128i mask07    = _mm_set1_epi8(0x07);
    const __m128i mask0f    = _mm_set1_epi8(0x0F);
    const __m128i shifts2   = _mm_setr_epi32(0, 2, 4, 6);
    const __m128i perm2     = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        uint8_t mode = *p++;
        float *out = dst_f32 + c;

        if (mode == 0x03) {
            for (int j = 0; j < BLK_SIZE; j += 8) {
                __m128i b = _mm_loadu_si128((const __m128i *)(p + j * 2));
                __m256 f  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
                _mm256_storeu_ps(out + j, f);
            }
            p += BLK_SIZE * sizeof(uint16_t);
            continue;
        }
        if (mode == 0x05) {
            const uint8_t *mask_p = p; p += BLK_SIZE / 8;
            uint16_t nz; memcpy(&nz, p, 2); p += 2;
            const uint16_t *nz_src = (const uint16_t *)p;
            p += (size_t)nz * sizeof(uint16_t);
            memset(out, 0, BLK_SIZE * sizeof(float));
            size_t k = 0;
            for (int byte_i = 0; byte_i < BLK_SIZE / 8; byte_i++) {
                uint32_t m = mask_p[byte_i];
                while (m) {
                    int bit = xeno_ctz32(m);
                    out[byte_i * 8 + bit] = bf16_to_fp32_scalar(nz_src[k++]);
                    m &= m - 1;
                }
            }
            continue;
        }

        if (mode == 0x08) {
            uint16_t p16[4];
            memcpy(p16, p, 8); p += 8;
            const uint8_t *idx_p = p; p += BLK_SIZE / 4;
            __m256 palps = _mm256_setr_ps(bf16_to_fp32_scalar(p16[0]), bf16_to_fp32_scalar(p16[1]),
                                         bf16_to_fp32_scalar(p16[2]), bf16_to_fp32_scalar(p16[3]),
                                         bf16_to_fp32_scalar(p16[0]), bf16_to_fp32_scalar(p16[1]),
                                         bf16_to_fp32_scalar(p16[2]), bf16_to_fp32_scalar(p16[3]));
            for (int j = 0; j < BLK_SIZE; j += 64) {
                __m128i i[4];
                unpack2bit64(idx_p + j / 4, i);
                for (int q = 0; q < 4; q++) {
                    __m256 f0 = _mm256_permutevar8x32_ps(palps, _mm256_cvtepu8_epi32(i[q]));
                    __m256 f1 = _mm256_permutevar8x32_ps(palps, _mm256_cvtepu8_epi32(_mm_srli_si128(i[q], 8)));
                    _mm256_storeu_ps(out + j + q * 16, f0);
                    _mm256_storeu_ps(out + j + q * 16 + 8, f1);
                }
            }
            continue;
        }

        __m128i pal   = _mm_setzero_si128();
        __m128i exp_c = _mm_setzero_si128();
        uint16_t n_esc = 0;
        const uint8_t *idx_p = NULL, *sm_p = NULL, *esc_p = NULL;

        if (mode == 0x00) {
            exp_c = _mm_set1_epi8((char)(*p++));
            sm_p = p; p += BLK_SIZE;
        } else if (mode == 0x01) {
            uint32_t p4; memcpy(&p4, p, 4); pal = _mm_cvtsi32_si128((int)p4); p += 4;
            idx_p = p; p += BLK_SIZE / 4;
            sm_p  = p; p += BLK_SIZE;
        } else if (mode == 0x04) {
            uint32_t p4 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            pal = _mm_cvtsi32_si128((int)p4); p += 3;
            memcpy(&n_esc, p, 2); p += 2;
            idx_p = p; p += BLK_SIZE / 4;
            sm_p  = p; p += BLK_SIZE;
            esc_p = p; p += n_esc;
        } else if (mode == 0x07) {
            uint64_t p7 = 0;
            memcpy(&p7, p, 7);
            pal = _mm_cvtsi64_si128((long long)p7);
            p += 7;
            memcpy(&n_esc, p, 2); p += 2;
            idx_p = p; p += (BLK_SIZE * 3) / 8;
            sm_p  = p; p += BLK_SIZE;
            esc_p = p; p += n_esc;
        } else if (mode == 0x06) {
            exp_c = _mm_set1_epi8((char)(*p++));
            memcpy(&n_esc, p, 2); p += 2;
            idx_p = p; p += BLK_SIZE / 2;
            sm_p  = p; p += BLK_SIZE;
            esc_p = p; p += n_esc;
        } else { /* mode == 0x02 */
            pal = _mm_loadu_si128((const __m128i *)p); p += 16;
            memcpy(&n_esc, p, 2); p += 2;
            idx_p = p; p += BLK_SIZE / 2;
            sm_p  = p; p += BLK_SIZE;
            esc_p = p; p += n_esc;
        }

        for (int j = 0; j < BLK_SIZE; j += 32) {
            __m128i exp_lo, exp_hi;
            if (mode == 0x00) {
                exp_lo = exp_c; exp_hi = exp_c;
            } else if (mode == 0x01 || mode == 0x04) {
                uint32_t w0, w1;
                memcpy(&w0, idx_p + (j / 4), 4);
                memcpy(&w1, idx_p + (j / 4) + 4, 4);
                __m128i i0 = _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w0), shifts2), mask03), perm2);
                __m128i i1 = _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w1), shifts2), mask03), perm2);
                exp_lo = _mm_shuffle_epi8(pal, i0);
                exp_hi = _mm_shuffle_epi8(pal, i1);
                if (mode == 0x04 && n_esc > 0) {
                    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask03));
                    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask03));
                    uint32_t eb = m_lo | (m_hi << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) {
                            int lane = xeno_ctz32(eb);
                            tmp[lane] = *esc_p++;
                            eb &= eb - 1;
                        }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
            } else if (mode == 0x07) {
                __m128i i0 = unpack16_3bit_avx2(idx_p + (j >> 3) * 3);
                __m128i i1 = unpack16_3bit_avx2(idx_p + ((j + 16) >> 3) * 3);
                exp_lo = _mm_shuffle_epi8(pal, i0);
                exp_hi = _mm_shuffle_epi8(pal, i1);
                if (n_esc > 0) {
                    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask07));
                    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask07));
                    uint32_t eb = m_lo | (m_hi << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) {
                            int lane = xeno_ctz32(eb);
                            tmp[lane] = *esc_p++;
                            eb &= eb - 1;
                        }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
            } else if (mode == 0x06) {
                __m128i pk = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
                __m128i ilo = _mm_and_si128(pk, mask0f);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                __m128i i0 = _mm_unpacklo_epi8(ilo, ihi);
                __m128i i1 = _mm_unpackhi_epi8(ilo, ihi);
                exp_lo = _mm_add_epi8(i0, exp_c);
                exp_hi = _mm_add_epi8(i1, exp_c);
                if (n_esc > 0) {
                    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f));
                    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f));
                    uint32_t eb = m_lo | (m_hi << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) {
                            int lane = xeno_ctz32(eb);
                            tmp[lane] = *esc_p++;
                            eb &= eb - 1;
                        }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
            } else { /* mode == 0x02 */
                __m128i pk = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
                __m128i ilo = _mm_and_si128(pk, mask0f);
                __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                __m128i i0 = _mm_unpacklo_epi8(ilo, ihi);
                __m128i i1 = _mm_unpackhi_epi8(ilo, ihi);
                exp_lo = _mm_shuffle_epi8(pal, i0);
                exp_hi = _mm_shuffle_epi8(pal, i1);
                if (n_esc > 0) {
                    uint32_t m_lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f));
                    uint32_t m_hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f));
                    uint32_t eb = m_lo | (m_hi << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) {
                            int lane = xeno_ctz32(eb);
                            tmp[lane] = *esc_p++;
                            eb &= eb - 1;
                        }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
            }

            __m128i sm_lo  = _mm_loadu_si128((const __m128i *)(sm_p + j));
            __m128i sm_hi  = _mm_loadu_si128((const __m128i *)(sm_p + j + 16));
            __m256i sm16_0 = _mm256_cvtepu8_epi16(sm_lo);
            __m256i bf0    = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(sm16_0, mant_mask),
                                _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                _mm256_and_si256(_mm256_slli_epi16(sm16_0, 8), sign_mask));
            __m256i sm16_1 = _mm256_cvtepu8_epi16(sm_hi);
            __m256i bf1    = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(sm16_1, mant_mask),
                                _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                _mm256_and_si256(_mm256_slli_epi16(sm16_1, 8), sign_mask));

            __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf0)), 16));
            __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf0, 1)), 16));
            __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf1)), 16));
            __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf1, 1)), 16));

            _mm256_storeu_ps(out + j,      f0);
            _mm256_storeu_ps(out + j + 8,  f1);
            _mm256_storeu_ps(out + j + 16, f2);
            _mm256_storeu_ps(out + j + 24, f3);
        }
    }

    size_t rem_c = full_cols;
    while (rem_c + 64u <= cols) {
        uint16_t sub_bf16[64];
        p += decode_subblk64_to_bf16(p, sub_bf16);
        for (size_t j = 0; j < 64u; j += 8u) {
            __m128i b = _mm_loadu_si128((const __m128i *)(sub_bf16 + j));
            __m256 f  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
            _mm256_storeu_ps(dst_f32 + rem_c + j, f);
        }
        rem_c += 64u;
    }
    if (cols > rem_c) {
        const uint16_t *tail = (const uint16_t *)p;
        for (size_t c = rem_c; c < cols; c++) dst_f32[c] = bf16_to_fp32_scalar(tail[c - rem_c]);
    }
}

/* Fused in-register decode->FMA dot product for batch == 1 (ZERO intermediate w_buf!) */
static inline float dot_row_v3_fused_f32(const uint8_t *p, size_t cols, const float *x) {
    const size_t full_cols  = (cols / BLK_SIZE) * BLK_SIZE;
    const __m256i sign_mask = _mm256_set1_epi16((short)0x8000);
    const __m256i mant_mask = _mm256_set1_epi16(0x007F);
    const __m128i mask03    = _mm_set1_epi8(0x03);
    const __m128i mask07    = _mm_set1_epi8(0x07);
    const __m128i mask0f    = _mm_set1_epi8(0x0F);
    const __m128i shifts2   = _mm_setr_epi32(0, 2, 4, 6);
    const __m128i perm2     = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    float scalar_acc = 0.0f;

    #define XENO_FUSED_ACC32(EXP_LO, EXP_HI, SM_PTR, X_PTR) do { \
        __m256i _sm0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(SM_PTR))); \
        __m256i _bf0 = _mm256_or_si256( \
            _mm256_or_si256(_mm256_and_si256(_sm0, mant_mask), \
                            _mm256_slli_epi16(_mm256_cvtepu8_epi16(EXP_LO), 7)), \
            _mm256_and_si256(_mm256_slli_epi16(_sm0, 8), sign_mask)); \
        __m256i _sm1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)((SM_PTR) + 16))); \
        __m256i _bf1 = _mm256_or_si256( \
            _mm256_or_si256(_mm256_and_si256(_sm1, mant_mask), \
                            _mm256_slli_epi16(_mm256_cvtepu8_epi16(EXP_HI), 7)), \
            _mm256_and_si256(_mm256_slli_epi16(_sm1, 8), sign_mask)); \
        __m256 _f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(_bf0)), 16)); \
        __m256 _f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(_bf0, 1)), 16)); \
        __m256 _f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(_bf1)), 16)); \
        __m256 _f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(_bf1, 1)), 16)); \
        a0 = _mm256_fmadd_ps(_f0, _mm256_loadu_ps((X_PTR)),      a0); \
        a1 = _mm256_fmadd_ps(_f1, _mm256_loadu_ps((X_PTR) + 8),  a1); \
        a2 = _mm256_fmadd_ps(_f2, _mm256_loadu_ps((X_PTR) + 16), a2); \
        a3 = _mm256_fmadd_ps(_f3, _mm256_loadu_ps((X_PTR) + 24), a3); \
    } while (0)

    for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
        uint8_t mode = *p++;
        const float *xc = x + c;

        if (mode == 0x07) {
            uint64_t p7 = 0;
            memcpy(&p7, p, 7);
            __m128i pal = _mm_cvtsi64_si128((long long)p7);
            p += 7;
            uint16_t n_esc; memcpy(&n_esc, p, 2); p += 2;
            const uint8_t *idx_p = p; p += (BLK_SIZE * 3) / 8;
            const uint8_t *sm_p  = p; p += BLK_SIZE;
            const uint8_t *esc_p = p; p += n_esc;
            if (n_esc == 0) {
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    __m128i i0 = unpack16_3bit_avx2(idx_p + (j >> 3) * 3);
                    __m128i i1 = unpack16_3bit_avx2(idx_p + ((j + 16) >> 3) * 3);
                    XENO_FUSED_ACC32(_mm_shuffle_epi8(pal, i0), _mm_shuffle_epi8(pal, i1), sm_p + j, xc + j);
                }
            } else {
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    __m128i i0  = unpack16_3bit_avx2(idx_p + (j >> 3) * 3);
                    __m128i i1  = unpack16_3bit_avx2(idx_p + ((j + 16) >> 3) * 3);
                    __m128i eq0 = _mm_cmpeq_epi8(i0, mask07);
                    __m128i eq1 = _mm_cmpeq_epi8(i1, mask07);
                    __m128i exp_lo = _mm_andnot_si128(eq0, _mm_shuffle_epi8(pal, i0));
                    __m128i exp_hi = _mm_andnot_si128(eq1, _mm_shuffle_epi8(pal, i1));
                    __m128i sm_lo  = _mm_andnot_si128(eq0, _mm_loadu_si128((const __m128i *)(sm_p + j)));
                    __m128i sm_hi  = _mm_andnot_si128(eq1, _mm_loadu_si128((const __m128i *)(sm_p + j + 16)));

                    __m256i sm0 = _mm256_cvtepu8_epi16(sm_lo);
                    __m256i bf0 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(sm0, mant_mask),
                                        _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                        _mm256_and_si256(_mm256_slli_epi16(sm0, 8), sign_mask));
                    __m256i sm1 = _mm256_cvtepu8_epi16(sm_hi);
                    __m256i bf1 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(sm1, mant_mask),
                                        _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                        _mm256_and_si256(_mm256_slli_epi16(sm1, 8), sign_mask));
                    a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf0)), 16)), _mm256_loadu_ps(xc + j),      a0);
                    a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf0, 1)), 16)), _mm256_loadu_ps(xc + j + 8),  a1);
                    a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf1)), 16)), _mm256_loadu_ps(xc + j + 16), a2);
                    a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf1, 1)), 16)), _mm256_loadu_ps(xc + j + 24), a3);

                    uint32_t eb = (uint32_t)_mm_movemask_epi8(eq0) | ((uint32_t)_mm_movemask_epi8(eq1) << 16);
                    while (eb) {
                        int lane = xeno_ctz32(eb);
                        uint16_t s = sm_p[j + lane];
                        uint16_t ev = *esc_p++;
                        uint16_t bf = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
                        scalar_acc += bf16_to_fp32_scalar(bf) * xc[j + lane];
                        eb &= eb - 1;
                    }
                }
            }
            continue;
        }
        if (mode == 0x06) {
            __m128i exp_c = _mm_set1_epi8((char)(*p++));
            uint16_t n_esc; memcpy(&n_esc, p, 2); p += 2;
            const uint8_t *idx_p = p; p += BLK_SIZE / 2;
            const uint8_t *sm_p  = p; p += BLK_SIZE;
            const uint8_t *esc_p = p; p += n_esc;
            if (n_esc == 0) {
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    __m128i pk  = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
                    __m128i ilo = _mm_and_si128(pk, mask0f);
                    __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                    __m128i exp_lo = _mm_add_epi8(_mm_unpacklo_epi8(ilo, ihi), exp_c);
                    __m128i exp_hi = _mm_add_epi8(_mm_unpackhi_epi8(ilo, ihi), exp_c);
                    XENO_FUSED_ACC32(exp_lo, exp_hi, sm_p + j, xc + j);
                }
            } else {
                for (int j = 0; j < BLK_SIZE; j += 32) {
                    __m128i pk  = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
                    __m128i ilo = _mm_and_si128(pk, mask0f);
                    __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
                    __m128i i0  = _mm_unpacklo_epi8(ilo, ihi);
                    __m128i i1  = _mm_unpackhi_epi8(ilo, ihi);
                    __m128i eq0 = _mm_cmpeq_epi8(i0, mask0f);
                    __m128i eq1 = _mm_cmpeq_epi8(i1, mask0f);
                    __m128i exp_lo = _mm_andnot_si128(eq0, _mm_add_epi8(i0, exp_c));
                    __m128i exp_hi = _mm_andnot_si128(eq1, _mm_add_epi8(i1, exp_c));
                    __m128i sm_lo  = _mm_andnot_si128(eq0, _mm_loadu_si128((const __m128i *)(sm_p + j)));
                    __m128i sm_hi  = _mm_andnot_si128(eq1, _mm_loadu_si128((const __m128i *)(sm_p + j + 16)));

                    __m256i sm0 = _mm256_cvtepu8_epi16(sm_lo);
                    __m256i bf0 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(sm0, mant_mask),
                                        _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_lo), 7)),
                        _mm256_and_si256(_mm256_slli_epi16(sm0, 8), sign_mask));
                    __m256i sm1 = _mm256_cvtepu8_epi16(sm_hi);
                    __m256i bf1 = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(sm1, mant_mask),
                                        _mm256_slli_epi16(_mm256_cvtepu8_epi16(exp_hi), 7)),
                        _mm256_and_si256(_mm256_slli_epi16(sm1, 8), sign_mask));
                    a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf0)), 16)), _mm256_loadu_ps(xc + j),      a0);
                    a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf0, 1)), 16)), _mm256_loadu_ps(xc + j + 8),  a1);
                    a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf1)), 16)), _mm256_loadu_ps(xc + j + 16), a2);
                    a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf1, 1)), 16)), _mm256_loadu_ps(xc + j + 24), a3);

                    uint32_t eb = (uint32_t)_mm_movemask_epi8(eq0) | ((uint32_t)_mm_movemask_epi8(eq1) << 16);
                    while (eb) {
                        int lane = xeno_ctz32(eb);
                        uint16_t s = sm_p[j + lane];
                        uint16_t ev = *esc_p++;
                        uint16_t bf = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
                        scalar_acc += bf16_to_fp32_scalar(bf) * xc[j + lane];
                        eb &= eb - 1;
                    }
                }
            }
            continue;
        }
        if (mode == 0x05) {
            const uint8_t *mask_p = p; p += BLK_SIZE / 8;
            uint16_t nz; memcpy(&nz, p, 2); p += 2;
            const uint16_t *nz_src = (const uint16_t *)p;
            p += (size_t)nz * sizeof(uint16_t);
            size_t k = 0;
            for (int byte_i = 0; byte_i < BLK_SIZE / 8; byte_i++) {
                uint32_t m = mask_p[byte_i];
                while (m) {
                    int bit = xeno_ctz32(m);
                    scalar_acc += bf16_to_fp32_scalar(nz_src[k++]) * xc[byte_i * 8 + bit];
                    m &= m - 1;
                }
            }
            continue;
        }
        if (mode == 0x08) {
            uint16_t p16[4];
            memcpy(p16, p, 8); p += 8;
            const uint8_t *idx_p = p; p += BLK_SIZE / 4;
            __m256 palps = _mm256_setr_ps(bf16_to_fp32_scalar(p16[0]), bf16_to_fp32_scalar(p16[1]),
                                         bf16_to_fp32_scalar(p16[2]), bf16_to_fp32_scalar(p16[3]),
                                         bf16_to_fp32_scalar(p16[0]), bf16_to_fp32_scalar(p16[1]),
                                         bf16_to_fp32_scalar(p16[2]), bf16_to_fp32_scalar(p16[3]));
            for (int j = 0; j < BLK_SIZE; j += 64) {
                __m128i i[4];
                unpack2bit64(idx_p + j / 4, i);
                for (int q = 0; q < 4; q++) {
                    __m256 f0 = _mm256_permutevar8x32_ps(palps, _mm256_cvtepu8_epi32(i[q]));
                    __m256 f1 = _mm256_permutevar8x32_ps(palps, _mm256_cvtepu8_epi32(_mm_srli_si128(i[q], 8)));
                    a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + j + q * 16), a0);
                    a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + j + q * 16 + 8), a1);
                }
            }
            continue;
        }
        if (mode == 0x03) {
            for (int j = 0; j < BLK_SIZE; j += 32) {
                __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + (j + 0) * 2))), 16));
                __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + (j + 8) * 2))), 16));
                __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + (j + 16) * 2))), 16));
                __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + (j + 24) * 2))), 16));
                a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xc + j),      a0);
                a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xc + j + 8),  a1);
                a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xc + j + 16), a2);
                a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xc + j + 24), a3);
            }
            p += BLK_SIZE * sizeof(uint16_t);
            continue;
        }
        if (mode == 0x00) {
            __m128i exp_c = _mm_set1_epi8((char)(*p++));
            const uint8_t *sm_p = p; p += BLK_SIZE;
            for (int j = 0; j < BLK_SIZE; j += 32) {
                XENO_FUSED_ACC32(exp_c, exp_c, sm_p + j, xc + j);
            }
            continue;
        }
        if (mode == 0x01 || mode == 0x04) {
            __m128i pal;
            uint16_t n_esc = 0;
            if (mode == 0x01) {
                uint32_t p4; memcpy(&p4, p, 4); pal = _mm_cvtsi32_si128((int)p4); p += 4;
            } else {
                uint32_t p4 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                pal = _mm_cvtsi32_si128((int)p4); p += 3;
                memcpy(&n_esc, p, 2); p += 2;
            }
            const uint8_t *idx_p = p; p += BLK_SIZE / 4;
            const uint8_t *sm_p  = p; p += BLK_SIZE;
            const uint8_t *esc_p = p; p += n_esc;
            for (int j = 0; j < BLK_SIZE; j += 32) {
                uint32_t w0, w1;
                memcpy(&w0, idx_p + (j / 4), 4);
                memcpy(&w1, idx_p + (j / 4) + 4, 4);
                __m128i i0 = _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w0), shifts2), mask03), perm2);
                __m128i i1 = _mm_shuffle_epi8(_mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)w1), shifts2), mask03), perm2);
                __m128i exp_lo = _mm_shuffle_epi8(pal, i0);
                __m128i exp_hi = _mm_shuffle_epi8(pal, i1);
                if (mode == 0x04 && n_esc > 0) {
                    uint32_t eb = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask03)) |
                                  ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask03)) << 16);
                    if (XENO_UNLIKELY(eb != 0)) {
                        uint8_t tmp[32];
                        _mm_storeu_si128((__m128i *)tmp, exp_lo);
                        _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                        while (eb) { int lane = xeno_ctz32(eb); tmp[lane] = *esc_p++; eb &= eb - 1; }
                        exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                        exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                    }
                }
                XENO_FUSED_ACC32(exp_lo, exp_hi, sm_p + j, xc + j);
            }
            continue;
        }
        /* mode == 0x02 */
        __m128i pal = _mm_loadu_si128((const __m128i *)p); p += 16;
        uint16_t n_esc; memcpy(&n_esc, p, 2); p += 2;
        const uint8_t *idx_p = p; p += BLK_SIZE / 2;
        const uint8_t *sm_p  = p; p += BLK_SIZE;
        const uint8_t *esc_p = p; p += n_esc;
        for (int j = 0; j < BLK_SIZE; j += 32) {
            __m128i pk  = _mm_loadu_si128((const __m128i *)(idx_p + j / 2));
            __m128i ilo = _mm_and_si128(pk, mask0f);
            __m128i ihi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);
            __m128i i0  = _mm_unpacklo_epi8(ilo, ihi);
            __m128i i1  = _mm_unpackhi_epi8(ilo, ihi);
            __m128i exp_lo = _mm_shuffle_epi8(pal, i0);
            __m128i exp_hi = _mm_shuffle_epi8(pal, i1);
            if (n_esc > 0) {
                uint32_t eb = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i0, mask0f)) |
                              ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(i1, mask0f)) << 16);
                if (XENO_UNLIKELY(eb != 0)) {
                    uint8_t tmp[32];
                    _mm_storeu_si128((__m128i *)tmp, exp_lo);
                    _mm_storeu_si128((__m128i *)(tmp + 16), exp_hi);
                    while (eb) { int lane = xeno_ctz32(eb); tmp[lane] = *esc_p++; eb &= eb - 1; }
                    exp_lo = _mm_loadu_si128((const __m128i *)tmp);
                    exp_hi = _mm_loadu_si128((const __m128i *)(tmp + 16));
                }
            }
            XENO_FUSED_ACC32(exp_lo, exp_hi, sm_p + j, xc + j);
        }
    }
    #undef XENO_FUSED_ACC32

    size_t rem_c = full_cols;
    while (rem_c + 64u <= cols) {
        uint16_t sub_bf16[64];
        p += decode_subblk64_to_bf16(p, sub_bf16);
        const float *xr = x + rem_c;
        for (size_t j = 0; j < 64u; j += 32u) {
            __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(sub_bf16 + j))), 16));
            __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(sub_bf16 + j + 8))), 16));
            __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(sub_bf16 + j + 16))), 16));
            __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(sub_bf16 + j + 24))), 16));
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xr + j),      a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xr + j + 8),  a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xr + j + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xr + j + 24), a3);
        }
        rem_c += 64u;
    }
    if (cols > rem_c) {
        const uint16_t *tail = (const uint16_t *)p;
        for (size_t c = rem_c; c < cols; c++) scalar_acc += bf16_to_fp32_scalar(tail[c - rem_c]) * x[c];
    }

    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3))) + scalar_acc;
}

XENO_API void xeno_v3_unpack_bf16(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
) {
    /* Engage non-temporal vmovntdq RFO bypass automatically when output exceeds 4 MiB */
    const int use_nt = (rows * cols * sizeof(uint16_t) >= (4u << 20)) ? 1 : 0;
    ptrdiff_t r;
    #pragma omp parallel for schedule(static) if(rows >= 8)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        decode_row_v3_to_bf16_impl(src + row_offsets[r], cols, out + (size_t)r * cols, use_nt);
    }
    if (use_nt) _mm_sfence();
}

XENO_API void xeno_v3_unpack_bf16_nt(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
) {
    ptrdiff_t r;
    #pragma omp parallel for schedule(static) if(rows >= 8)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        decode_row_v3_to_bf16_impl(src + row_offsets[r], cols, out + (size_t)r * cols, 1);
    }
    _mm_sfence();
}

/* =========================================================================
 * 2. L1-TILED AVX2 6x16 MICRO-KERNEL GEMM (1 UNPACK PER WEIGHT STRIP!)
 *    Sature 12 accumulateurs YMM + 2 X + 2 W = 16 registres YMM (zéro spill)
 * ========================================================================= */

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static void __attribute__((noinline, target("avx512f,avx512bw"))) microkernel_6x16_f32_avx512(
    const float *a0, const float *a1, const float *a2,
    const float *a3, const float *a4, const float *a5,
    const float *bp, size_t K, float c_out[6][16]
) {
    __m512 c0 = _mm512_setzero_ps();
    __m512 c1 = _mm512_setzero_ps();
    __m512 c2 = _mm512_setzero_ps();
    __m512 c3 = _mm512_setzero_ps();
    __m512 c4 = _mm512_setzero_ps();
    __m512 c5 = _mm512_setzero_ps();

    for (size_t k = 0; k < K; k++) {
        __m512 b = _mm512_loadu_ps(bp + k * 16);
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), b, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), b, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), b, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), b, c3);
        c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]), b, c4);
        c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]), b, c5);
    }

    _mm512_storeu_ps(c_out[0], c0);
    _mm512_storeu_ps(c_out[1], c1);
    _mm512_storeu_ps(c_out[2], c2);
    _mm512_storeu_ps(c_out[3], c3);
    _mm512_storeu_ps(c_out[4], c4);
    _mm512_storeu_ps(c_out[5], c5);
}
#endif

/* Micro-kernel 6x16 : C[6, 16] += A[6, K] * B_packed[K, 16] (B_packed contigu en N=16) */
static inline void microkernel_6x16_f32(
    const float *a0, const float *a1, const float *a2,
    const float *a3, const float *a4, const float *a5,
    const float *bp, size_t K, float c_out[6][16]
) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    for (size_t k = 0; k < K; k++) {
        __m256 b0 = _mm256_loadu_ps(bp + k * 16);
        __m256 b1 = _mm256_loadu_ps(bp + k * 16 + 8);
        __m256 va;
        va = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
        va = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
        va = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
        va = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
        va = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
        va = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
    }

    _mm256_storeu_ps(c_out[0], c00); _mm256_storeu_ps(c_out[0] + 8, c01);
    _mm256_storeu_ps(c_out[1], c10); _mm256_storeu_ps(c_out[1] + 8, c11);
    _mm256_storeu_ps(c_out[2], c20); _mm256_storeu_ps(c_out[2] + 8, c21);
    _mm256_storeu_ps(c_out[3], c30); _mm256_storeu_ps(c_out[3] + 8, c31);
    _mm256_storeu_ps(c_out[4], c40); _mm256_storeu_ps(c_out[4] + 8, c41);
    _mm256_storeu_ps(c_out[5], c50); _mm256_storeu_ps(c_out[5] + 8, c51);
}

/* Y[B, M] = X[B, K] * W_xeno[M, K]^T : 1 seul unpack par bande de 6 lignes + 6x16 FMA! */
XENO_API void xeno_v3_linear_fwd(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *x, float *y, size_t batch, size_t rows, size_t cols
) {
    /* Fast path batch == 1 (decode) : fused in-register decode->FMA (ZERO w_buf!) */
    if (batch == 1) {
        ptrdiff_t r;
        #pragma omp parallel for schedule(static) if(rows >= 8)
        for (r = 0; r < (ptrdiff_t)rows; r++) {
            y[r] = dot_row_v3_fused_f32(w_cmp + row_off[r], cols, x);
        }
        return;
    }

    const int use_avx512 = (xeno_detect_isa() == XENO_ISA_AVX512);
    (void)use_avx512;

    /* Pré-packing de X[B, K] en panneaux contigus X_pack[b_blk][K][16] (1 seule passe) */
    size_t n_b16 = (batch + 15) / 16;
    float *x_pack = (float *)malloc(n_b16 * cols * 16 * sizeof(float));

    ptrdiff_t bi;
    #pragma omp parallel for schedule(static)
    for (bi = 0; bi < (ptrdiff_t)n_b16; bi++) {
        size_t b0 = (size_t)bi * 16;
        size_t nb = (b0 + 16 <= batch) ? 16 : (batch - b0);
        float *dst = x_pack + (size_t)bi * cols * 16;
        if (nb == 16) {
            for (size_t k = 0; k < cols; k++) {
                float *dk = dst + k * 16;
                for (size_t t = 0; t < 16; t++) dk[t] = x[(b0 + t) * cols + k];
            }
        } else {
            for (size_t k = 0; k < cols; k++) {
                float *dk = dst + k * 16;
                for (size_t t = 0; t < nb; t++) dk[t] = x[(b0 + t) * cols + k];
                for (size_t t = nb; t < 16; t++) dk[t] = 0.0f;
            }
        }
    }

    /* Décompression 1x par bande de 6 lignes dans L1 + micro-kernel 6x16 sur tout le batch */
    #pragma omp parallel
    {
        float *w_strip = (float *)malloc(6 * cols * sizeof(float));
        ptrdiff_t r;
        #pragma omp for schedule(static)
        for (r = 0; r < (ptrdiff_t)rows; r += 6) {
            size_t nr = ((size_t)r + 6 <= rows) ? 6 : (rows - (size_t)r);
            for (size_t ri = 0; ri < nr; ri++) {
                decode_row_v3_to_fp32(w_cmp + row_off[(size_t)r + ri], cols, w_strip + ri * cols);
            }
            for (size_t ri = nr; ri < 6; ri++) memset(w_strip + ri * cols, 0, cols * sizeof(float));

            const float *a0 = w_strip + 0 * cols;
            const float *a1 = w_strip + 1 * cols;
            const float *a2 = w_strip + 2 * cols;
            const float *a3 = w_strip + 3 * cols;
            const float *a4 = w_strip + 4 * cols;
            const float *a5 = w_strip + 5 * cols;

            for (size_t b_idx = 0; b_idx < n_b16; b_idx++) {
                float c_tile[6][16];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (use_avx512) {
                    microkernel_6x16_f32_avx512(a0, a1, a2, a3, a4, a5, x_pack + b_idx * cols * 16, cols, c_tile);
                } else
#endif
                {
                    microkernel_6x16_f32(a0, a1, a2, a3, a4, a5, x_pack + b_idx * cols * 16, cols, c_tile);
                }
                size_t b0 = b_idx * 16;
                size_t nb = (b0 + 16 <= batch) ? 16 : (batch - b0);
                for (size_t t = 0; t < nb; t++) {
                    float *yt = y + (b0 + t) * rows + (size_t)r;
                    for (size_t ri = 0; ri < nr; ri++) yt[ri] = c_tile[ri][t];
                }
            }
        }
        free(w_strip);
    }
    free(x_pack);
}

/* Single-threaded row-range forward for external threadpools (e.g. llama.cpp ggml-cpu) */
XENO_API void xeno_v3_linear_fwd_rows(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *x, float *y,
    size_t batch, size_t rows, size_t cols,
    size_t r_start, size_t r_end
) {
    if (r_end > rows) r_end = rows;
    if (r_start >= r_end) return;

    if (batch == 1) {
        for (size_t r = r_start; r < r_end; r++) {
            y[r] = dot_row_v3_fused_f32(w_cmp + row_off[r], cols, x);
        }
        return;
    }

    const int use_avx512 = (xeno_detect_isa() == XENO_ISA_AVX512);
    (void)use_avx512;

    size_t n_b16 = (batch + 15u) / 16u;
    float *x_pack  = (float *)malloc(n_b16 * cols * 16u * sizeof(float));
    float *w_strip = (float *)malloc(6u * cols * sizeof(float));
    for (size_t bi = 0; bi < n_b16; bi++) {
        size_t b0 = bi * 16u;
        size_t nb = (b0 + 16u <= batch) ? 16u : (batch - b0);
        float *dst = x_pack + bi * cols * 16u;
        if (nb == 16u) {
            for (size_t k = 0; k < cols; k++) {
                float *dk = dst + k * 16u;
                for (size_t t = 0; t < 16u; t++) dk[t] = x[(b0 + t) * cols + k];
            }
        } else {
            for (size_t k = 0; k < cols; k++) {
                float *dk = dst + k * 16u;
                for (size_t t = 0; t < nb; t++) dk[t] = x[(b0 + t) * cols + k];
                for (size_t t = nb; t < 16u; t++) dk[t] = 0.0f;
            }
        }
    }

    for (size_t r = r_start; r < r_end; r += 6u) {
        size_t nr = (r + 6u <= r_end) ? 6u : (r_end - r);
        for (size_t ri = 0; ri < nr; ri++) {
            decode_row_v3_to_fp32(w_cmp + row_off[r + ri], cols, w_strip + ri * cols);
        }
        for (size_t ri = nr; ri < 6u; ri++) memset(w_strip + ri * cols, 0, cols * sizeof(float));

        const float *a0 = w_strip + 0 * cols;
        const float *a1 = w_strip + 1 * cols;
        const float *a2 = w_strip + 2 * cols;
        const float *a3 = w_strip + 3 * cols;
        const float *a4 = w_strip + 4 * cols;
        const float *a5 = w_strip + 5 * cols;

        for (size_t b_idx = 0; b_idx < n_b16; b_idx++) {
            float c_tile[6][16];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx512) {
                microkernel_6x16_f32_avx512(a0, a1, a2, a3, a4, a5, x_pack + b_idx * cols * 16u, cols, c_tile);
            } else
#endif
            {
                microkernel_6x16_f32(a0, a1, a2, a3, a4, a5, x_pack + b_idx * cols * 16u, cols, c_tile);
            }
            size_t b0 = b_idx * 16u;
            size_t nb = (b0 + 16u <= batch) ? 16u : (batch - b0);
            for (size_t t = 0; t < nb; t++) {
                float *yt = y + (b0 + t) * rows + r;
                for (size_t ri = 0; ri < nr; ri++) yt[ri] = c_tile[ri][t];
            }
        }
    }
    free(w_strip);
    free(x_pack);
}

/* dX[B, K] = dY[B, M] * W_xeno[M, K] : 1 seul unpack de W en L2/L1 par bloc de lignes + 6x16! */
XENO_API void xeno_v3_linear_bwd_dx(
    const uint8_t *w_cmp, const size_t *row_off,
    const float *dy, float *dx, size_t batch, size_t rows, size_t cols, int accumulate
) {
    /* On décompresse W_xeno par bandes de M_BLK=64 lignes (partagé par tous les batchs en L2!) */
    const size_t M_BLK = 64;
    if (!accumulate) memset(dx, 0, batch * cols * sizeof(float));

    float *w_panel = (float *)malloc(M_BLK * cols * sizeof(float));
    size_t n_b6 = (batch + 5) / 6;

    #pragma omp parallel
    {
        for (size_t r0 = 0; r0 < rows; r0 += M_BLK) {
            size_t nr = (r0 + M_BLK <= rows) ? M_BLK : (rows - r0);

            /* 1. Unpack parallèle du panneau [nr, cols] UNE SEULE FOIS */
            ptrdiff_t ri;
            #pragma omp for schedule(static)
            for (ri = 0; ri < (ptrdiff_t)nr; ri++) {
                decode_row_v3_to_fp32(w_cmp + row_off[r0 + (size_t)ri], cols, w_panel + (size_t)ri * cols);
            }

            /* 2. GEMM 6x16 bloqué sur (batch, cols) avec 12 accumulateurs YMM */
            ptrdiff_t bj;
            #pragma omp for schedule(static)
            for (bj = 0; bj < (ptrdiff_t)n_b6; bj++) {
            size_t b0 = (size_t)bj * 6;
            size_t nb = (b0 + 6 <= batch) ? 6 : (batch - b0);
            size_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                if (nb == 6) {
                    __m256 c00 = _mm256_loadu_ps(dx + (b0 + 0) * cols + c), c01 = _mm256_loadu_ps(dx + (b0 + 0) * cols + c + 8);
                    __m256 c10 = _mm256_loadu_ps(dx + (b0 + 1) * cols + c), c11 = _mm256_loadu_ps(dx + (b0 + 1) * cols + c + 8);
                    __m256 c20 = _mm256_loadu_ps(dx + (b0 + 2) * cols + c), c21 = _mm256_loadu_ps(dx + (b0 + 2) * cols + c + 8);
                    __m256 c30 = _mm256_loadu_ps(dx + (b0 + 3) * cols + c), c31 = _mm256_loadu_ps(dx + (b0 + 3) * cols + c + 8);
                    __m256 c40 = _mm256_loadu_ps(dx + (b0 + 4) * cols + c), c41 = _mm256_loadu_ps(dx + (b0 + 4) * cols + c + 8);
                    __m256 c50 = _mm256_loadu_ps(dx + (b0 + 5) * cols + c), c51 = _mm256_loadu_ps(dx + (b0 + 5) * cols + c + 8);

                    for (size_t k = 0; k < nr; k++) {
                        __m256 w0 = _mm256_loadu_ps(w_panel + k * cols + c);
                        __m256 w1 = _mm256_loadu_ps(w_panel + k * cols + c + 8);
                        __m256 g;
                        size_t rk = r0 + k;
                        g = _mm256_broadcast_ss(dy + (b0 + 0) * rows + rk); c00 = _mm256_fmadd_ps(g, w0, c00); c01 = _mm256_fmadd_ps(g, w1, c01);
                        g = _mm256_broadcast_ss(dy + (b0 + 1) * rows + rk); c10 = _mm256_fmadd_ps(g, w0, c10); c11 = _mm256_fmadd_ps(g, w1, c11);
                        g = _mm256_broadcast_ss(dy + (b0 + 2) * rows + rk); c20 = _mm256_fmadd_ps(g, w0, c20); c21 = _mm256_fmadd_ps(g, w1, c21);
                        g = _mm256_broadcast_ss(dy + (b0 + 3) * rows + rk); c30 = _mm256_fmadd_ps(g, w0, c30); c31 = _mm256_fmadd_ps(g, w1, c31);
                        g = _mm256_broadcast_ss(dy + (b0 + 4) * rows + rk); c40 = _mm256_fmadd_ps(g, w0, c40); c41 = _mm256_fmadd_ps(g, w1, c41);
                        g = _mm256_broadcast_ss(dy + (b0 + 5) * rows + rk); c50 = _mm256_fmadd_ps(g, w0, c50); c51 = _mm256_fmadd_ps(g, w1, c51);
                    }
                    _mm256_storeu_ps(dx + (b0 + 0) * cols + c, c00); _mm256_storeu_ps(dx + (b0 + 0) * cols + c + 8, c01);
                    _mm256_storeu_ps(dx + (b0 + 1) * cols + c, c10); _mm256_storeu_ps(dx + (b0 + 1) * cols + c + 8, c11);
                    _mm256_storeu_ps(dx + (b0 + 2) * cols + c, c20); _mm256_storeu_ps(dx + (b0 + 2) * cols + c + 8, c21);
                    _mm256_storeu_ps(dx + (b0 + 3) * cols + c, c30); _mm256_storeu_ps(dx + (b0 + 3) * cols + c + 8, c31);
                    _mm256_storeu_ps(dx + (b0 + 4) * cols + c, c40); _mm256_storeu_ps(dx + (b0 + 4) * cols + c + 8, c41);
                    _mm256_storeu_ps(dx + (b0 + 5) * cols + c, c50); _mm256_storeu_ps(dx + (b0 + 5) * cols + c + 8, c51);
                } else {
                    for (size_t t = 0; t < nb; t++) {
                        __m256 a0 = _mm256_loadu_ps(dx + (b0 + t) * cols + c);
                        __m256 a1 = _mm256_loadu_ps(dx + (b0 + t) * cols + c + 8);
                        for (size_t k = 0; k < nr; k++) {
                            __m256 g = _mm256_broadcast_ss(dy + (b0 + t) * rows + r0 + k);
                            a0 = _mm256_fmadd_ps(g, _mm256_loadu_ps(w_panel + k * cols + c), a0);
                            a1 = _mm256_fmadd_ps(g, _mm256_loadu_ps(w_panel + k * cols + c + 8), a1);
                        }
                        _mm256_storeu_ps(dx + (b0 + t) * cols + c, a0);
                        _mm256_storeu_ps(dx + (b0 + t) * cols + c + 8, a1);
                    }
                }
            }
            for (; c < cols; c++) {
                for (size_t t = 0; t < nb; t++) {
                    float s = dx[(b0 + t) * cols + c];
                    for (size_t k = 0; k < nr; k++) s += dy[(b0 + t) * rows + r0 + k] * w_panel[k * cols + c];
                    dx[(b0 + t) * cols + c] = s;
                }
            }
        }
        }
    }
    free(w_panel);
}

/* dW[M, K] = dY[B, M]^T * X[B, K] : micro-kernel 6x16 sur (M, K) */
XENO_API void xeno_v3_linear_bwd_dw(
    const float *dy, const float *x, float *dw, size_t batch, size_t rows, size_t cols
) {
    size_t n_r6 = (rows + 5) / 6;
    ptrdiff_t rj;
    #pragma omp parallel for schedule(static)
    for (rj = 0; rj < (ptrdiff_t)n_r6; rj++) {
        size_t r0 = (size_t)rj * 6;
        size_t nr = (r0 + 6 <= rows) ? 6 : (rows - r0);
        size_t c = 0;

        for (; c + 16 <= cols; c += 16) {
            if (nr == 6) {
                __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

                for (size_t b = 0; b < batch; b++) {
                    __m256 x0 = _mm256_loadu_ps(x + b * cols + c);
                    __m256 x1 = _mm256_loadu_ps(x + b * cols + c + 8);
                    const float *dy_b = dy + b * rows + r0;
                    __m256 g;
                    g = _mm256_broadcast_ss(dy_b + 0); c00 = _mm256_fmadd_ps(g, x0, c00); c01 = _mm256_fmadd_ps(g, x1, c01);
                    g = _mm256_broadcast_ss(dy_b + 1); c10 = _mm256_fmadd_ps(g, x0, c10); c11 = _mm256_fmadd_ps(g, x1, c11);
                    g = _mm256_broadcast_ss(dy_b + 2); c20 = _mm256_fmadd_ps(g, x0, c20); c21 = _mm256_fmadd_ps(g, x1, c21);
                    g = _mm256_broadcast_ss(dy_b + 3); c30 = _mm256_fmadd_ps(g, x0, c30); c31 = _mm256_fmadd_ps(g, x1, c31);
                    g = _mm256_broadcast_ss(dy_b + 4); c40 = _mm256_fmadd_ps(g, x0, c40); c41 = _mm256_fmadd_ps(g, x1, c41);
                    g = _mm256_broadcast_ss(dy_b + 5); c50 = _mm256_fmadd_ps(g, x0, c50); c51 = _mm256_fmadd_ps(g, x1, c51);
                }

                _mm256_storeu_ps(dw + (r0 + 0) * cols + c, c00); _mm256_storeu_ps(dw + (r0 + 0) * cols + c + 8, c01);
                _mm256_storeu_ps(dw + (r0 + 1) * cols + c, c10); _mm256_storeu_ps(dw + (r0 + 1) * cols + c + 8, c11);
                _mm256_storeu_ps(dw + (r0 + 2) * cols + c, c20); _mm256_storeu_ps(dw + (r0 + 2) * cols + c + 8, c21);
                _mm256_storeu_ps(dw + (r0 + 3) * cols + c, c30); _mm256_storeu_ps(dw + (r0 + 3) * cols + c + 8, c31);
                _mm256_storeu_ps(dw + (r0 + 4) * cols + c, c40); _mm256_storeu_ps(dw + (r0 + 4) * cols + c + 8, c41);
                _mm256_storeu_ps(dw + (r0 + 5) * cols + c, c50); _mm256_storeu_ps(dw + (r0 + 5) * cols + c + 8, c51);
            } else {
                for (size_t ri = 0; ri < nr; ri++) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    for (size_t b = 0; b < batch; b++) {
                        __m256 g = _mm256_broadcast_ss(dy + b * rows + r0 + ri);
                        a0 = _mm256_fmadd_ps(g, _mm256_loadu_ps(x + b * cols + c), a0);
                        a1 = _mm256_fmadd_ps(g, _mm256_loadu_ps(x + b * cols + c + 8), a1);
                    }
                    _mm256_storeu_ps(dw + (r0 + ri) * cols + c, a0);
                    _mm256_storeu_ps(dw + (r0 + ri) * cols + c + 8, a1);
                }
            }
        }
        for (; c < cols; c++) {
            for (size_t ri = 0; ri < nr; ri++) {
                float s = 0.0f;
                for (size_t b = 0; b < batch; b++) s += dy[b * rows + r0 + ri] * x[b * cols + c];
                dw[(r0 + ri) * cols + c] = s;
            }
        }
    }
}

/* =========================================================================
 * 3. KERNELS SPEAR v3 (SWIGLU + GELU + ROPE — EXP2 MINIMAX-5 + RCP-NR)
 * ========================================================================= */

static inline __m256 spear_sigmoid_avx2(__m256 x) {
    const __m256 neg_log2e = _mm256_set1_ps(-1.4426950408889634f);
    const __m256 zmin = _mm256_set1_ps(-126.0f), zmax = _mm256_set1_ps(126.0f);
    const __m256 c0 = _mm256_set1_ps(1.00000000f), c1 = _mm256_set1_ps(0.69314718f);
    const __m256 c2 = _mm256_set1_ps(0.24022651f), c3 = _mm256_set1_ps(0.05550411f);
    const __m256 c4 = _mm256_set1_ps(0.00961813f), c5 = _mm256_set1_ps(0.00133336f);
    const __m256i bias127 = _mm256_set1_epi32(127);
    const __m256 two = _mm256_set1_ps(2.0f);

    __m256 z = _mm256_max_ps(zmin, _mm256_min_ps(zmax, _mm256_mul_ps(x, neg_log2e)));
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(z, n);
    __m256 p = _mm256_fmadd_ps(c5, f, c4);
    p = _mm256_fmadd_ps(p, f, c3); p = _mm256_fmadd_ps(p, f, c2);
    p = _mm256_fmadd_ps(p, f, c1); p = _mm256_fmadd_ps(p, f, c0);
    __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), bias127);
    __m256 e   = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23)));
    __m256 den = _mm256_add_ps(c0, e);
    __m256 r0  = _mm256_rcp_ps(den);
    return _mm256_mul_ps(r0, _mm256_fnmadd_ps(den, r0, two));
}

XENO_API void spear_swiglu_fwd(const float *g, const float *u, float *h, size_t n) {
    const size_t vec_n = (n / 8) * 8;
    ptrdiff_t i;
    #pragma omp parallel for schedule(static) if(vec_n >= 4096)
    for (i = 0; i < (ptrdiff_t)vec_n; i += 8) {
        __m256 vg = _mm256_loadu_ps(g + i), vu = _mm256_loadu_ps(u + i);
        _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_mul_ps(vg, spear_sigmoid_avx2(vg)), vu));
    }
    for (size_t k = vec_n; k < n; k++) h[k] = (g[k] / (1.0f + expf(-g[k]))) * u[k];
}

XENO_API void spear_swiglu_bwd(
    const float *g, const float *u, const float *dh, float *dg, float *du, size_t n
) {
    const size_t vec_n = (n / 8) * 8;
    ptrdiff_t i;
    #pragma omp parallel for schedule(static) if(vec_n >= 4096)
    for (i = 0; i < (ptrdiff_t)vec_n; i += 8) {
        const __m256 v_one = _mm256_set1_ps(1.0f);
        __m256 vg = _mm256_loadu_ps(g + i), vu = _mm256_loadu_ps(u + i), vdh = _mm256_loadu_ps(dh + i);
        __m256 sig = spear_sigmoid_avx2(vg), silu = _mm256_mul_ps(vg, sig);
        __m256 dsilu = _mm256_mul_ps(sig, _mm256_fmadd_ps(vg, _mm256_sub_ps(v_one, sig), v_one));
        _mm256_storeu_ps(du + i, _mm256_mul_ps(vdh, silu));
        _mm256_storeu_ps(dg + i, _mm256_mul_ps(_mm256_mul_ps(vdh, vu), dsilu));
    }
    for (size_t k = vec_n; k < n; k++) {
        float gv = g[k], sig = 1.0f / (1.0f + expf(-gv));
        du[k] = dh[k] * gv * sig;
        dg[k] = dh[k] * u[k] * (sig * (1.0f + gv * (1.0f - sig)));
    }
}

/* =========================================================================
 * 4. SPEAR AVX2 RMSNORM & SOFTMAX (v5 — ZERO libm TRANSCENDENTALS)
 * ========================================================================= */

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static inline __m256 spear_exp_avx2(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 z = _mm256_max_ps(_mm256_set1_ps(-126.0f), _mm256_min_ps(_mm256_set1_ps(126.0f), _mm256_mul_ps(x, log2e)));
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

XENO_API void spear_rmsnorm_avx2(
    const float *x, const float *gamma, float *y,
    size_t rows, size_t dim, float eps
) {
    if (dim == 0) return;
    const float inv_d = 1.0f / (float)dim;
    const size_t vec16 = (dim / 16) * 16;
    const size_t vec8  = (dim / 8) * 8;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * dim;
        float *yr = y + r * dim;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        size_t c = 0;
        for (; c < vec16; c += 16) {
            __m256 v0 = _mm256_loadu_ps(xr + c);
            __m256 v1 = _mm256_loadu_ps(xr + c + 8);
            s0 = _mm256_fmadd_ps(v0, v0, s0);
            s1 = _mm256_fmadd_ps(v1, v1, s1);
        }
        for (; c < vec8; c += 8) {
            __m256 v0 = _mm256_loadu_ps(xr + c);
            s0 = _mm256_fmadd_ps(v0, v0, s0);
        }
        float ss = hsum256_ps(_mm256_add_ps(s0, s1));
        for (; c < dim; c++) ss += xr[c] * xr[c];

        float ms = ss * inv_d + eps;
        __m128 vms = _mm_set_ss(ms);
        __m128 r0  = _mm_rsqrt_ss(vms);
        __m128 r1  = _mm_mul_ss(r0, _mm_sub_ss(_mm_set_ss(1.5f), _mm_mul_ss(_mm_set_ss(0.5f * ms), _mm_mul_ss(r0, r0))));
        float inv  = _mm_cvtss_f32(r1);
        __m256 vinv = _mm256_set1_ps(inv);

        c = 0;
        for (; c < vec16; c += 16) {
            _mm256_storeu_ps(yr + c,     _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + c), vinv), _mm256_loadu_ps(gamma + c)));
            _mm256_storeu_ps(yr + c + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + c + 8), vinv), _mm256_loadu_ps(gamma + c + 8)));
        }
        for (; c < vec8; c += 8) {
            _mm256_storeu_ps(yr + c, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + c), vinv), _mm256_loadu_ps(gamma + c)));
        }
        for (; c < dim; c++) yr[c] = xr[c] * inv * gamma[c];
    }
}

XENO_API void spear_softmax_avx2(const float *x, float *y, size_t rows, size_t dim) {
    if (dim == 0) return;
    const size_t vec8 = (dim / 8) * 8;
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * dim;
        float *yr = y + r * dim;
        float mx = xr[0];
        if (vec8 >= 8) {
            __m256 vm = _mm256_loadu_ps(xr);
            for (size_t c = 8; c < vec8; c += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(xr + c));
            mx = hmax256_ps(vm);
        }
        for (size_t c = vec8; c < dim; c++) if (xr[c] > mx) mx = xr[c];

        __m256 vmx = _mm256_set1_ps(mx);
        __m256 vsum = _mm256_setzero_ps();
        for (size_t c = 0; c < vec8; c += 8) {
            __m256 e = spear_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(xr + c), vmx));
            _mm256_storeu_ps(yr + c, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum = hsum256_ps(vsum);
        for (size_t c = vec8; c < dim; c++) {
            float e = expf(xr[c] - mx);
            yr[c] = e;
            sum += e;
        }

        float inv = 1.0f / sum;
        __m256 vinv = _mm256_set1_ps(inv);
        for (size_t c = 0; c < vec8; c += 8) {
            _mm256_storeu_ps(yr + c, _mm256_mul_ps(_mm256_loadu_ps(yr + c), vinv));
        }
        for (size_t c = vec8; c < dim; c++) yr[c] *= inv;
    }
}

/* =========================================================================
 * 5. FUSED AVX2 ADAMW + IN-L1 BF16 QUANT + XENO-BF16 v3 REPACK (v4)
 * ========================================================================= */

static inline uint16_t fp32_to_bf16_rne_scalar(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline __m128i avx2_fp32x8_to_bf16_rne(__m256 x) {
    __m256i u    = _mm256_castps_si256(x);
    __m256i lsb  = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    __m256i r    = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    __m128i lo   = _mm256_castsi256_si128(r);
    __m128i hi   = _mm256_extracti128_si256(r, 1);
    return _mm_packus_epi32(lo, hi);
}

XENO_API size_t xeno_v3_adamw_repack_fused(
    float *w, float *m, float *v, const float *g,
    uint8_t *dst, size_t *row_offsets,
    size_t rows, size_t cols,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2
) {
    const __m256 vb1     = _mm256_set1_ps(beta1);
    const __m256 v1mb1   = _mm256_set1_ps(1.0f - beta1);
    const __m256 vb2     = _mm256_set1_ps(beta2);
    const __m256 v1mb2   = _mm256_set1_ps(1.0f - beta2);
    const __m256 vdecay  = _mm256_set1_ps(1.0f - lr * weight_decay);
    const __m256 vstep   = _mm256_set1_ps(lr / bc1);
    const __m256 vinvbc2 = _mm256_set1_ps(1.0f / bc2);
    const __m256 veps    = _mm256_set1_ps(eps);

    const size_t full_cols = (cols / BLK_SIZE) * BLK_SIZE;
    const size_t max_row   = (cols / BLK_SIZE) * 513 + (cols % BLK_SIZE) * 2 + 32;
    size_t total_cmp = 0;
    ptrdiff_t r;

    #pragma omp parallel for reduction(+:total_cmp) schedule(static)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        size_t base = (size_t)r * cols;
        uint8_t *row_dst = dst + (size_t)r * max_row;
        row_offsets[r] = (size_t)r * max_row;
        size_t pos = 0;
        uint16_t blk_bf16[BLK_SIZE]; /* 512 B — 100% resident in L1d */

        for (size_t c = 0; c < full_cols; c += BLK_SIZE) {
            float *wp = w + base + c;
            float *mp = m + base + c;
            float *vp = v + base + c;
            const float *gp = g + base + c;

            for (int j = 0; j < BLK_SIZE; j += 8) {
                __m256 vg = _mm256_loadu_ps(gp + j);
                __m256 vm = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(mp + j), _mm256_mul_ps(v1mb1, vg));
                __m256 vv = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(vp + j), _mm256_mul_ps(v1mb2, _mm256_mul_ps(vg, vg)));
                _mm256_storeu_ps(mp + j, vm);
                _mm256_storeu_ps(vp + j, vv);

                __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vv, vinvbc2)), veps);
                __m256 vw = _mm256_fnmadd_ps(vstep, _mm256_div_ps(vm, denom), _mm256_mul_ps(_mm256_loadu_ps(wp + j), vdecay));
                _mm256_storeu_ps(wp + j, vw);

                _mm_storeu_si128((__m128i *)(blk_bf16 + j), avx2_fp32x8_to_bf16_rne(vw));
            }
            pos += encode_block_v3(blk_bf16, row_dst + pos);
        }

        size_t rem_c = full_cols;
        while (rem_c + 64u <= cols) {
            uint16_t sub_bf16[64];
            for (size_t j = 0; j < 64u; j++) {
                size_t idx = base + rem_c + j;
                float gv = g[idx];
                float mv = beta1 * m[idx] + (1.0f - beta1) * gv;
                float vv = beta2 * v[idx] + (1.0f - beta2) * gv * gv;
                m[idx] = mv;
                v[idx] = vv;
                float wv = w[idx] * (1.0f - lr * weight_decay) - (lr / bc1) * mv / (sqrtf(vv / bc2) + eps);
                w[idx] = wv;
                sub_bf16[j] = fp32_to_bf16_rne_scalar(wv);
            }
            pos += encode_subblk64(sub_bf16, row_dst + pos);
            rem_c += 64u;
        }
        for (size_t c = rem_c; c < cols; c++) {
            size_t idx = base + c;
            float gv = g[idx];
            float mv = beta1 * m[idx] + (1.0f - beta1) * gv;
            float vv = beta2 * v[idx] + (1.0f - beta2) * gv * gv;
            m[idx] = mv;
            v[idx] = vv;
            float wv = w[idx] * (1.0f - lr * weight_decay) - (lr / bc1) * mv / (sqrtf(vv / bc2) + eps);
            w[idx] = wv;
            uint16_t bf = fp32_to_bf16_rne_scalar(wv);
            memcpy(row_dst + pos, &bf, sizeof(bf));
            pos += sizeof(bf);
        }
        total_cmp += pos;
    }
    row_offsets[rows] = rows * max_row;
    return total_cmp;
}

/* =========================================================================
 * 6. RUNTIME MULTI-ISA CPUID DISPATCH (v5) & CRC32
 * ========================================================================= */

XENO_API const char *xeno_isa_name(xeno_isa_t isa) {
    switch (isa) {
        case XENO_ISA_AVX512: return "AVX-512";
        case XENO_ISA_AVX2:   return "AVX2+FMA";
        case XENO_ISA_NEON:   return "ARM-NEON";
        default:              return "SCALAR-C99";
    }
}

XENO_API xeno_isa_t xeno_detect_isa(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
        return XENO_ISA_AVX512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return XENO_ISA_AVX2;
#elif defined(_MSC_VER) && defined(_M_X64)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, 7, 0);
    if ((info[1] & (1 << 16)) && (info[1] & (1 << 30))) return XENO_ISA_AVX512;
    if (info[1] & (1 << 5)) return XENO_ISA_AVX2;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return XENO_ISA_NEON;
#endif
    return XENO_ISA_SCALAR;
}

XENO_API void xeno_bf16_gemv_scalar(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
) {
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *wr = w + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            acc += bf16_to_fp32_scalar(wr[c]) * x[c];
        }
        y[r] = acc;
    }
}

XENO_API void xeno_bf16_gemv_avx2(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
) {
    const __m256i zero = _mm256_setzero_si256();
    const size_t vec8 = (cols / 8) * 8;
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *wr = w + r * cols;
        __m256 acc = _mm256_setzero_ps();
        for (size_t c = 0; c < vec8; c += 8) {
            __m128i b16 = _mm_loadu_si128((const __m128i *)(wr + c));
            __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            __m256  wf  = _mm256_castsi256_ps(_mm256_or_si256(u32, zero));
            acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + c), acc);
        }
        float sum = hsum256_ps(acc);
        for (size_t c = vec8; c < cols; c++) sum += bf16_to_fp32_scalar(wr[c]) * x[c];
        y[r] = sum;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static void __attribute__((noinline, target("avx512f,avx512bw"))) xeno_bf16_gemv_avx512_impl(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
) {
    const size_t vec64 = (cols / 64u) * 64u;
    const size_t vec16 = (cols / 16u) * 16u;
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *wr = w + r * cols;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        size_t c = 0;
        for (; c < vec64; c += 64u) {
            __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + c))),      16));
            __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + c + 16))), 16));
            __m512 f2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + c + 32))), 16));
            __m512 f3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + c + 48))), 16));
            a0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(x + c),      a0);
            a1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x + c + 16), a1);
            a2 = _mm512_fmadd_ps(f2, _mm512_loadu_ps(x + c + 32), a2);
            a3 = _mm512_fmadd_ps(f3, _mm512_loadu_ps(x + c + 48), a3);
        }
        __m512 acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        for (; c < vec16; c += 16u) {
            __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr + c))), 16));
            acc = _mm512_fmadd_ps(f, _mm512_loadu_ps(x + c), acc);
        }
        float sum = _mm512_reduce_add_ps(acc);
        for (; c < cols; c++) sum += bf16_to_fp32_scalar(wr[c]) * x[c];
        y[r] = sum;
    }
}
#endif

XENO_API void xeno_bf16_gemv_avx512(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (xeno_detect_isa() == XENO_ISA_AVX512) {
        xeno_bf16_gemv_avx512_impl(w, x, y, rows, cols);
        return;
    }
#endif
    xeno_bf16_gemv_avx2(w, x, y, rows, cols);
}

XENO_API void xeno_bf16_gemv_dispatch(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
) {
    xeno_isa_t isa = xeno_detect_isa();
    if (isa == XENO_ISA_AVX512) {
        xeno_bf16_gemv_avx512(w, x, y, rows, cols);
    } else if (isa == XENO_ISA_AVX2) {
        xeno_bf16_gemv_avx2(w, x, y, rows, cols);
    } else {
        xeno_bf16_gemv_scalar(w, x, y, rows, cols);
    }
}

XENO_API uint32_t xeno_v3_crc32(const uint8_t *data, size_t len) {
    return xeno_crc32_compute(data, len);
}

/* =========================================================================
 * 7. v0.7 FRONTIER APIs: DEEPSEEK mHC SINKHORN (#33) & LOOPKV / SSA (#34)
 * ========================================================================= */

static inline __m256 spear_rcp_nr_avx2(__m256 x) {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

XENO_API void spear_mhc_sinkhorn_4x4_avx2(
    const float *h_in, float *h_out, size_t n_mats, int iters
) {
    if (n_mats == 0) return;
    if (iters < 1) iters = 1;
    const __m256 veps = _mm256_set1_ps(1e-12f);

    for (size_t b = 0; b < n_mats; b += 8) {
        size_t active = (b + 8 <= n_mats) ? 8 : (n_mats - b);
        float tmp[16][8];
        for (size_t lane = 0; lane < active; lane++) {
            const float *src = h_in + (b + lane) * 16;
            for (int k = 0; k < 16; k++) tmp[k][lane] = src[k];
        }
        for (size_t lane = active; lane < 8; lane++) {
            for (int k = 0; k < 16; k++) tmp[k][lane] = 0.0f;
        }

        __m256 m[16];
        __m256 vmx = _mm256_loadu_ps(tmp[0]);
        for (int k = 0; k < 16; k++) {
            m[k] = _mm256_loadu_ps(tmp[k]);
            vmx = _mm256_max_ps(vmx, m[k]);
        }
        for (int k = 0; k < 16; k++) {
            m[k] = spear_exp_avx2(_mm256_sub_ps(m[k], vmx));
        }

        for (int it = 0; it < iters; it++) {
            for (int r = 0; r < 4; r++) {
                __m256 s = _mm256_add_ps(_mm256_add_ps(m[r * 4], m[r * 4 + 1]),
                                         _mm256_add_ps(m[r * 4 + 2], m[r * 4 + 3]));
                __m256 inv = spear_rcp_nr_avx2(_mm256_add_ps(s, veps));
                for (int c = 0; c < 4; c++) m[r * 4 + c] = _mm256_mul_ps(m[r * 4 + c], inv);
            }
            for (int c = 0; c < 4; c++) {
                __m256 s = _mm256_add_ps(_mm256_add_ps(m[c], m[4 + c]),
                                         _mm256_add_ps(m[8 + c], m[12 + c]));
                __m256 inv = spear_rcp_nr_avx2(_mm256_add_ps(s, veps));
                for (int r = 0; r < 4; r++) m[r * 4 + c] = _mm256_mul_ps(m[r * 4 + c], inv);
            }
        }

        for (int k = 0; k < 16; k++) _mm256_storeu_ps(tmp[k], m[k]);
        for (size_t lane = 0; lane < active; lane++) {
            float *dst = h_out + (b + lane) * 16;
            for (int k = 0; k < 16; k++) dst[k] = tmp[k][lane];
        }
    }
}

XENO_API void xeno_v3_unpack_pages_bf16(
    const uint8_t *src, const size_t *page_offsets,
    const size_t *page_indices, size_t n_selected, size_t page_cols,
    uint16_t *out
) {
    ptrdiff_t i;
    #pragma omp parallel for schedule(static) if(n_selected >= 64)
    for (i = 0; i < (ptrdiff_t)n_selected; i++) {
        size_t p = page_indices[i];
        decode_row_v3_to_bf16(src + page_offsets[p], page_cols, out + (size_t)i * page_cols);
    }
}

XENO_API size_t xeno_v3_pack_xor_delta_bf16(
    const uint16_t *curr, const uint16_t *prev,
    size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
) {
    const size_t n = rows * cols;
    uint16_t *delta = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!delta) return 0;

    const size_t vec16 = (n / 16) * 16;
    for (size_t i = 0; i < vec16; i += 16) {
        __m256i vc = _mm256_loadu_si256((const __m256i *)(curr + i));
        __m256i vp = _mm256_loadu_si256((const __m256i *)(prev + i));
        _mm256_storeu_si256((__m256i *)(delta + i), _mm256_xor_si256(vc, vp));
    }
    for (size_t i = vec16; i < n; i++) delta[i] = (uint16_t)(curr[i] ^ prev[i]);

    size_t total = xeno_v3_pack_bf16(delta, rows, cols, dst, row_offsets, row_sizes);
    free(delta);
    return total;
}

XENO_API void xeno_v3_unpack_xor_delta_bf16(
    const uint8_t *src, const size_t *row_offsets,
    const uint16_t *prev, size_t rows, size_t cols,
    uint16_t *curr_out
) {
    xeno_v3_unpack_bf16(src, row_offsets, rows, cols, curr_out);
    const size_t n = rows * cols;
    const size_t vec16 = (n / 16) * 16;
    for (size_t i = 0; i < vec16; i += 16) {
        __m256i vd = _mm256_loadu_si256((const __m256i *)(curr_out + i));
        __m256i vp = _mm256_loadu_si256((const __m256i *)(prev + i));
        _mm256_storeu_si256((__m256i *)(curr_out + i), _mm256_xor_si256(vd, vp));
    }
    for (size_t i = vec16; i < n; i++) curr_out[i] = (uint16_t)(curr_out[i] ^ prev[i]);
}

/* =========================================================================
 * 8. v0.9 WAVE 2B: DUAL-SLOT ASYMMETRIC-PARETO exp(x) & CUMULANT-2 (Joyau IV)
 *    Fast-Slot : (1 - 0.24103*x + 0.04144*x^2)^(-4) >= exp(x) on [-28, 0]
 *    Prec-Slot : (1 + t + t^2/2 + t^3/6)^(-8), t = -x/8 (monotone -> 0, 0 OOD)
 * ========================================================================= */

static inline __m256 spear_exp_pareto_fast_avx2(__m256 x) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 vc1   = _mm256_set1_ps(-0.24103f);
    const __m256 vc2   = _mm256_set1_ps(0.04144f);
    x = _mm256_min_ps(x, vzero);
    __m256 q  = _mm256_fmadd_ps(_mm256_fmadd_ps(vc2, x, vc1), x, vone);
    __m256 r  = _mm256_div_ps(vone, q);
    __m256 r2 = _mm256_mul_ps(r, r);
    return _mm256_mul_ps(r2, r2);
}

static inline __m256 spear_exp_pareto_prec_avx2(__m256 x) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    const __m256 vm8   = _mm256_set1_ps(-0.125f);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vsix  = _mm256_set1_ps(0.1666666716337204f);
    x = _mm256_min_ps(x, vzero);
    __m256 t  = _mm256_mul_ps(x, vm8);
    __m256 p  = _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, vsix, vhalf), vone), vone);
    __m256 r  = _mm256_div_ps(vone, p);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 r4 = _mm256_mul_ps(r2, r2);
    return _mm256_mul_ps(r4, r4);
}

XENO_API void spear_exp_pareto_fast_f32(const float *x, float *y, size_t n) {
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(y + i, spear_exp_pareto_fast_avx2(_mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) {
        float v = (x[i] > 0.0f) ? 0.0f : x[i];
        float q = 1.0f + v * (-0.24103f + 0.04144f * v);
        float r = 1.0f / q;
        float r2 = r * r;
        y[i] = r2 * r2;
    }
}

XENO_API void spear_exp_pareto_prec_f32(const float *x, float *y, size_t n) {
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(y + i, spear_exp_pareto_prec_avx2(_mm256_loadu_ps(x + i)));
    }
    for (; i < n; i++) {
        float v = (x[i] > 0.0f) ? 0.0f : x[i];
        float t = -0.125f * v;
        float p = 1.0f + t * (1.0f + t * (0.5f + t * 0.1666666716337204f));
        float r = 1.0f / p;
        float r2 = r * r;
        float r4 = r2 * r2;
        y[i] = r4 * r4;
    }
}

XENO_API void xeno_cumulant2_page_bounds(
    double mean_s, double var_s, double ub_s, size_t page_size,
    double *lb_z, double *ub_z, double *cum2_z
) {
    const double n  = (double)page_size;
    const double lb = n * exp(mean_s);
    const double ub = n * exp(ub_s);
    double est      = n * exp(mean_s + 0.5 * (var_s > 0.0 ? var_s : 0.0));
    if (est < lb) est = lb;
    if (est > ub) est = ub;
    if (lb_z)   *lb_z   = lb;
    if (ub_z)   *ub_z   = ub;
    if (cum2_z) *cum2_z = est;
}


