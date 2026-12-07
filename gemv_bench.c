// Compressed-domain GEMV bench: raw BF16 vs XENO v7 (xeno_v7_gemv_blk), same weights.
// Build: gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp gemv_bench.c -I core -o gemv_bench.exe
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xeno_core.h"

static void *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)s);
    if (fread(b, 1, (size_t)s, f) != (size_t)s) { perror(p); exit(1); }
    fclose(f); *n = (size_t)s; return b;
}

// Raw BF16 GEMV, same loop shape as xeno_v7_gemv_blk so FMA order matches.
// Two-row v7 GEMV: the x loads are shared across two output rows. Eight rows
// are impossible on AVX2 (8 rows x 4 accumulators = 32 YMM > 16 registers).
static void v7_gemv_blk2(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr) {
    const XenoV7Hdr *hdr = (const XenoV7Hdr *)in; const uint8_t *nib = in + sizeof(XenoV7Hdr), *sm = nib + (XENO_V7_BLK / 2);
    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)hdr->lut16));
    const __m128i m0f = _mm_set1_epi8(0x0F); const __m256i m80 = _mm256_set1_epi16(0x0080), m7f = _mm256_set1_epi16(0x007F);
    uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r + 2 <= rows; r += 2) {
        uint32_t base0 = r * cols;
        __m256 a0[2], a1[2], a2[2], a3[2];
        for (int k = 0; k < 2; k++) { a0[k] = a1[k] = a2[k] = a3[k] = _mm256_setzero_ps(); }
        for (uint32_t c = 0; c < cols; c += 32) {
            __m256 x0 = _mm256_loadu_ps(x + c), x1 = _mm256_loadu_ps(x + c + 8);
            __m256 x2 = _mm256_loadu_ps(x + c + 16), x3 = _mm256_loadu_ps(x + c + 24);
            #pragma GCC unroll 2
            for (int k = 0; k < 2; k++) {
                uint32_t i = base0 + (uint32_t)k * cols + c;
                __m128i nb = _mm_loadu_si128((const __m128i *)(nib + (i >> 1)));
                __m256i exp32 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb, 4), m0f), _mm_and_si128(nb, m0f)));
                __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm + i));
                __m256i el = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32, 1));
                __m256i sl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
                __m256i wl = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl, m80), 8), _mm256_or_si256(_mm256_slli_epi16(el, 7), _mm256_and_si256(sl, m7f)));
                __m256i wh = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh, m80), 8), _mm256_or_si256(_mm256_slli_epi16(eh, 7), _mm256_and_si256(sh, m7f)));
                a0[k] = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)), 16)), x0, a0[k]);
                a1[k] = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl, 1)), 16)), x1, a1[k]);
                a2[k] = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)), 16)), x2, a2[k]);
                a3[k] = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh, 1)), 16)), x3, a3[k]);
            }
        }
        for (int k = 0; k < 2; k++) yr[r + k] = xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0[k], a1[k]), _mm256_add_ps(a2[k], a3[k])));
    }
    if (rows & 1) xeno_v7_gemv_blk(in, x, cols, yr + rows - 1);
    if (__builtin_expect(hdr->n_exc > 0, 0)) { const XenoV7Exc *exc = (const XenoV7Exc *)(in + hdr->exc_off); for (uint32_t k = 0; k < hdr->n_exc; k++) { uint16_t id = exc[k].idx, s = sm[id]; uint32_t r = id / cols, c = id % cols; uint16_t wd = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)hdr->lut16[15] << 7) | (s & 0x7F)), wt = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)exc[k].exp_val << 7) | (s & 0x7F)); yr[r] += (xeno_bf16_to_f32(wt) - xeno_bf16_to_f32(wd)) * x[c]; } }
}

static void raw_gemv_blk(const uint16_t *restrict w, const float *restrict x, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t *base = w + (size_t)r * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t c = 0; c < cols; c += 32) {
            __m256i w0 = _mm256_loadu_si256((const __m256i *)(base + c));
            __m256i w1 = _mm256_loadu_si256((const __m256i *)(base + c + 16));
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w0)), 16)), _mm256_loadu_ps(x + c), a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w0, 1)), 16)), _mm256_loadu_ps(x + c + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w1)), 16)), _mm256_loadu_ps(x + c + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w1, 1)), 16)), _mm256_loadu_ps(x + c + 24), a3);
        }
        yr[r] = xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    }
}

// Diagnostic only (NOT exact): same loop without the sparse-exception correction.
static void v7_gemv_noexc(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr) {
    const XenoV7Hdr *hdr = (const XenoV7Hdr *)in; const uint8_t *nib = in + sizeof(XenoV7Hdr), *sm = nib + (XENO_V7_BLK / 2);
    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)hdr->lut16));
    const __m128i m0f = _mm_set1_epi8(0x0F); const __m256i m80 = _mm256_set1_epi16(0x0080), m7f = _mm256_set1_epi16(0x007F);
    uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t base = r * cols; __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t c = 0; c < cols; c += 32) {
            uint32_t i = base + c; __m128i nb = _mm_loadu_si128((const __m128i *)(nib + (i >> 1)));
            __m256i exp32 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb, 4), m0f), _mm_and_si128(nb, m0f)));
            __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm + i));
            __m256i el = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32, 1));
            __m256i sl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
            __m256i wl = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl, m80), 8), _mm256_or_si256(_mm256_slli_epi16(el, 7), _mm256_and_si256(sl, m7f)));
            __m256i wh = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh, m80), 8), _mm256_or_si256(_mm256_slli_epi16(eh, 7), _mm256_and_si256(sh, m7f)));
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)), 16)), _mm256_loadu_ps(x + c), a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl, 1)), 16)), _mm256_loadu_ps(x + c + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)), 16)), _mm256_loadu_ps(x + c + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh, 1)), 16)), _mm256_loadu_ps(x + c + 24), a3);
        }
        yr[r] = xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    }
}

// --- XENO-Top7-3Bit (paper §4.2): 3-bit exponent codes + sign/mantissa plane + CSR escapes ---
typedef struct { uint8_t lut8[8]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) XenoT7Hdr;
typedef struct { uint16_t idx; uint8_t exp_val; } __attribute__((packed)) XenoT7Exc;
#define T7_CODES (XENO_V7_BLK * 3 / 8)

static size_t t7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out) {
    XenoT7Hdr *hdr = (XenoT7Hdr *)out;
    uint8_t *codes = out + sizeof(XenoT7Hdr), *sm = codes + T7_CODES;
    XenoT7Exc *exc = (XenoT7Exc *)(sm + XENO_V7_BLK);
    uint32_t hist[256] = {0};
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) hist[(w[i] >> 7) & 0xFF]++;
    int top[7];
    for (int k = 0; k < 7; k++) {
        int best = -1;
        for (int e = 0; e < 256; e++) {
            int used = 0;
            for (int q = 0; q < k; q++) if (top[q] == e) used = 1;
            if (!used && (best < 0 || hist[e] > hist[best])) best = e;
        }
        top[k] = best; hdr->lut8[k] = (uint8_t)best;
    }
    hdr->lut8[7] = 0;
    int8_t map[256];
    for (int e = 0; e < 256; e++) map[e] = 7;
    for (int k = 0; k < 7; k++) map[top[k]] = (int8_t)k;
    memset(codes, 0, T7_CODES);
    uint32_t ne = 0;
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
        uint16_t wi = w[i]; uint8_t e = (uint8_t)(wi >> 7);
        sm[i] = (uint8_t)(((wi >> 8) & 0x80) | (wi & 0x7F));
        uint8_t code = (uint8_t)map[e];
        uint32_t bit = 3 * i, by = bit >> 3, sh = bit & 7, v = (uint32_t)code << sh;
        codes[by] |= (uint8_t)(v & 0xFF); if (sh > 5) codes[by + 1] |= (uint8_t)(v >> 8);
        if (code == 7) { exc[ne].idx = (uint16_t)i; exc[ne].exp_val = e; ne++; }
    }
    hdr->n_exc = ne; hdr->exc_off = (uint32_t)(sizeof(XenoT7Hdr) + T7_CODES + XENO_V7_BLK);
    hdr->total_bytes = hdr->exc_off + ne * (uint32_t)sizeof(XenoT7Exc);
    return hdr->total_bytes;
}

static void t7_gemv_blk(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr) {
    const XenoT7Hdr *hdr = (const XenoT7Hdr *)in;
    const uint8_t *codes = in + sizeof(XenoT7Hdr), *sm = codes + T7_CODES;
    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *)hdr->lut8));
    const __m128i mul = _mm_setr_epi16(128, 16, 2, 64, 8, 1, 32, 4);                 // 2^(7-s_j)
    // group g window: byte base 3g, lane j -> 16-bit word at floor(3j/8)
    const __m128i sh0 = _mm_setr_epi8(0,1,0,1,0,1,1,2,1,2,1,2,2,3,2,3);
    const __m128i sh1 = _mm_setr_epi8(3,4,3,4,3,4,4,5,4,5,4,5,5,6,5,6);
    const __m128i sh2 = _mm_setr_epi8(6,7,6,7,6,7,7,8,7,8,7,8,8,9,8,9);
    const __m128i sh3 = _mm_setr_epi8(9,10,9,10,9,10,10,11,10,11,10,11,11,12,11,12);
    const __m128i m7 = _mm_set1_epi16(7);
    const __m256i m80 = _mm256_set1_epi16(0x0080), m7f = _mm256_set1_epi16(0x007F),
                  mhi = _mm256_set1_epi16(0x8000), c7 = _mm256_set1_epi16(7);
    uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t base = r * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (uint32_t c = 0; c < cols; c += 32) {
            uint32_t i = base + c;
            __m128i b = _mm_loadu_si128((const __m128i *)(codes + (i * 3 >> 3)));
            __m128i g0 = _mm_shuffle_epi8(b, sh0), g1 = _mm_shuffle_epi8(b, sh1),
                    g2 = _mm_shuffle_epi8(b, sh2), g3 = _mm_shuffle_epi8(b, sh3);
            g0 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g0, mul), 7), m7);       // vpmullw, vpsrlw, vpand
            g1 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g1, mul), 7), m7);
            g2 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g2, mul), 7), m7);
            g3 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g3, mul), 7), m7);
            __m256i cl = _mm256_set_m128i(g1, g0), ch = _mm256_set_m128i(g3, g2);
            __m256i el = _mm256_shuffle_epi8(lut, _mm256_or_si256(cl, mhi));         // 8-byte exponent LUT
            __m256i eh = _mm256_shuffle_epi8(lut, _mm256_or_si256(ch, mhi));
            __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm + i));
            __m256i sl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)),
                    sh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
            __m256i wl = _mm256_or_si256(_mm256_slli_epi16(el, 7),
                        _mm256_or_si256(_mm256_and_si256(sl, m7f), _mm256_slli_epi16(_mm256_and_si256(sl, m80), 8)));
            __m256i wh = _mm256_or_si256(_mm256_slli_epi16(eh, 7),
                        _mm256_or_si256(_mm256_and_si256(sh, m7f), _mm256_slli_epi16(_mm256_and_si256(sh, m80), 8)));
            wl = _mm256_andnot_si256(_mm256_cmpeq_epi16(cl, c7), wl);                 // mandatory escape masking
            wh = _mm256_andnot_si256(_mm256_cmpeq_epi16(ch, c7), wh);
            a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)), 16)), _mm256_loadu_ps(x + c), a0);
            a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl, 1)), 16)), _mm256_loadu_ps(x + c + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)), 16)), _mm256_loadu_ps(x + c + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh, 1)), 16)), _mm256_loadu_ps(x + c + 24), a3);
        }
        yr[r] = xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    }
    if (__builtin_expect(hdr->n_exc > 0, 0)) {
        const XenoT7Exc *exc = (const XenoT7Exc *)(in + hdr->exc_off);
        for (uint32_t k = 0; k < hdr->n_exc; k++) {
            uint16_t id = exc[k].idx, s = sm[id]; uint32_t r = id / cols, c = id % cols;
            uint16_t wd = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)hdr->lut8[7] << 7) | (s & 0x7F));
            uint16_t wt = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)exc[k].exp_val << 7) | (s & 0x7F));
            yr[r] += (xeno_bf16_to_f32(wt) - xeno_bf16_to_f32(wd)) * x[c];
        }
    }
}

// --- Decode path: the paper's RFO-bypass target (cached stores vs vmovntdq) ---
static void v7_dec_nt(const uint8_t *restrict in, uint16_t *restrict wo) {
    const XenoV7Hdr *hdr = (const XenoV7Hdr *)in; const uint8_t *nib = in + sizeof(XenoV7Hdr), *sm = nib + (XENO_V7_BLK / 2);
    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)hdr->lut16));
    const __m128i m0f = _mm_set1_epi8(0x0F); const __m256i m80 = _mm256_set1_epi16(0x0080), m7f = _mm256_set1_epi16(0x007F);
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32) {
        __m128i nb = _mm_loadu_si128((const __m128i *)(nib + (i >> 1)));
        __m256i exp32 = _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb, 4), m0f), _mm_and_si128(nb, m0f)));
        __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm + i));
        __m256i el = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32, 1));
        __m256i sl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
        _mm256_stream_si256((__m256i *)(wo + i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl, m80), 8), _mm256_or_si256(_mm256_slli_epi16(el, 7), _mm256_and_si256(sl, m7f))));
        _mm256_stream_si256((__m256i *)(wo + i + 16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh, m80), 8), _mm256_or_si256(_mm256_slli_epi16(eh, 7), _mm256_and_si256(sh, m7f))));
    }
    _mm_sfence();
    if (__builtin_expect(hdr->n_exc > 0, 0)) { const XenoV7Exc *exc = (const XenoV7Exc *)(in + hdr->exc_off); for (uint32_t k = 0; k < hdr->n_exc; k++) { uint16_t id = exc[k].idx, s = sm[id]; wo[id] = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)exc[k].exp_val << 7) | (s & 0x7F)); } }
}

// Top7 decode, instantiated twice: cached store vs non-temporal (vmovntdq).
#define T7_DEC(name, STORE) \
static void name(const uint8_t *restrict in, uint16_t *restrict wo) { \
    const XenoT7Hdr *hdr = (const XenoT7Hdr *)in; \
    const uint8_t *codes = in + sizeof(XenoT7Hdr), *sm = codes + T7_CODES; \
    __m256i lut = _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *)hdr->lut8)); \
    const __m128i mul = _mm_setr_epi16(128, 16, 2, 64, 8, 1, 32, 4); \
    const __m128i sh0 = _mm_setr_epi8(0,1,0,1,0,1,1,2,1,2,1,2,2,3,2,3); \
    const __m128i sh1 = _mm_setr_epi8(3,4,3,4,3,4,4,5,4,5,4,5,5,6,5,6); \
    const __m128i sh2 = _mm_setr_epi8(6,7,6,7,6,7,7,8,7,8,7,8,8,9,8,9); \
    const __m128i sh3 = _mm_setr_epi8(9,10,9,10,9,10,10,11,10,11,10,11,11,12,11,12); \
    const __m128i m7 = _mm_set1_epi16(7); \
    const __m256i m80 = _mm256_set1_epi16(0x0080), m7f = _mm256_set1_epi16(0x007F), mhi = _mm256_set1_epi16(0x8000); \
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32) { \
        __m128i b = _mm_loadu_si128((const __m128i *)(codes + (i * 3 >> 3))); \
        __m128i g0 = _mm_shuffle_epi8(b, sh0), g1 = _mm_shuffle_epi8(b, sh1), g2 = _mm_shuffle_epi8(b, sh2), g3 = _mm_shuffle_epi8(b, sh3); \
        g0 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g0, mul), 7), m7); \
        g1 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g1, mul), 7), m7); \
        g2 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g2, mul), 7), m7); \
        g3 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(g3, mul), 7), m7); \
        __m256i cl = _mm256_set_m128i(g1, g0), ch = _mm256_set_m128i(g3, g2); \
        __m256i el = _mm256_shuffle_epi8(lut, _mm256_or_si256(cl, mhi)); \
        __m256i eh = _mm256_shuffle_epi8(lut, _mm256_or_si256(ch, mhi)); \
        __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm + i)); \
        __m256i sl = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1)); \
        __m256i wl = _mm256_or_si256(_mm256_slli_epi16(el, 7), _mm256_or_si256(_mm256_and_si256(sl, m7f), _mm256_slli_epi16(_mm256_and_si256(sl, m80), 8))); \
        __m256i wh = _mm256_or_si256(_mm256_slli_epi16(eh, 7), _mm256_or_si256(_mm256_and_si256(sh, m7f), _mm256_slli_epi16(_mm256_and_si256(sh, m80), 8))); \
        STORE((__m256i *)(wo + i), wl); \
        STORE((__m256i *)(wo + i + 16), wh); \
    } \
    _mm_sfence(); \
    if (hdr->n_exc > 0) { const XenoT7Exc *exc = (const XenoT7Exc *)(in + hdr->exc_off); \
        for (uint32_t k = 0; k < hdr->n_exc; k++) { uint16_t id = exc[k].idx, s = sm[id]; \
            wo[id] = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)exc[k].exp_val << 7) | (s & 0x7F)); } } \
}
T7_DEC(t7_dec_c, _mm256_storeu_si256)
T7_DEC(t7_dec_nt, _mm256_stream_si256)


// --- Bucket-factored integer GEMV (paper §3): exact 9-bit signed mantissas, int64 buckets ---
static int16_t *bf_mw; static uint8_t *bf_aw; static uint8_t *bf_lutE;   // per block
static int16_t bf_mx[512]; static uint8_t bf_bx[512], bf_lutF[8];
static uint16_t bf_xb[512]; static float bf_xf[512];

static void top7(const uint32_t *hist, uint8_t lut[8], int8_t map[256]) {
    int top[7];
    for (int k = 0; k < 7; k++) {
        int best = -1;
        for (int e = 0; e < 256; e++) {
            int used = 0;
            for (int q = 0; q < k; q++) if (top[q] == e) used = 1;
            if (!used && (best < 0 || hist[e] > hist[best])) best = e;
        }
        top[k] = best; lut[k] = (uint8_t)best;
    }
    lut[7] = 0;
    for (int e = 0; e < 256; e++) map[e] = 7;
    for (int k = 0; k < 7; k++) map[top[k]] = (int8_t)k;
}

static void bf_enc_blk(uint32_t b, const uint16_t *w) {
    uint32_t hist[256] = {0};
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) hist[(w[i] >> 7) & 0xFF]++;
    int8_t map[256]; top7(hist, bf_lutE + b * 8, map);
    int16_t *mw = bf_mw + (size_t)b * XENO_V7_BLK; uint8_t *aw = bf_aw + (size_t)b * XENO_V7_BLK;
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
        uint16_t wi = w[i]; uint8_t e = (uint8_t)(wi >> 7);
        int16_t m = (int16_t)((wi & 0x7F) | (e ? 0x80 : 0));   // implicit leading 1 only if normal
        if (wi & 0x8000) m = (int16_t)-m;
        mw[i] = m; aw[i] = (uint8_t)map[e];
    }
}

static void bf_enc_x(const float *x, uint32_t cols) {
    uint32_t hist[256] = {0};
    for (uint32_t i = 0; i < cols; i++) {
        uint32_t u; memcpy(&u, x + i, 4);
        uint16_t h = (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);   // BF16 round-to-nearest-even
        bf_xb[i] = h; bf_xf[i] = xeno_bf16_to_f32(h); hist[(h >> 7) & 0xFF]++;
    }
    int8_t map[256]; top7(hist, bf_lutF, map);
    for (uint32_t i = 0; i < cols; i++) {
        uint16_t h = bf_xb[i]; uint8_t e = (uint8_t)(h >> 7);
        int16_t m = (int16_t)((h & 0x7F) | (e ? 0x80 : 0));
        if (h & 0x8000) m = (int16_t)-m;
        bf_mx[i] = m; bf_bx[i] = (uint8_t)map[e];
    }
}

static inline int64_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return (int64_t)_mm_cvtsi128_si32(s);
}

static void bf_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    const int16_t *mw = bf_mw + (size_t)b * XENO_V7_BLK; const uint8_t *aw = bf_aw + (size_t)b * XENO_V7_BLK;
    const uint8_t *lutE = bf_lutE + b * 8; uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t base = r * cols; int64_t B[49];
        for (int a = 0; a < 7; a++) {
            __m256i ma = _mm256_set1_epi16((short)a);
            __m256i acc[7];
            for (int t = 0; t < 7; t++) acc[t] = _mm256_setzero_si256();
            for (uint32_t c = 0; c < cols; c += 16) {
                uint32_t i = base + c;
                __m256i w = _mm256_loadu_si256((const __m256i *)(mw + i));
                __m256i a16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(aw + i)));
                __m256i wm = _mm256_and_si256(w, _mm256_cmpeq_epi16(a16, ma));
                __m256i xv = _mm256_loadu_si256((const __m256i *)(bf_mx + c));
                __m256i b16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(bf_bx + c)));
                #pragma GCC unroll 7
                for (int bb = 0; bb < 7; bb++) {
                    __m256i xm = _mm256_and_si256(xv, _mm256_cmpeq_epi16(b16, _mm256_set1_epi16((short)bb)));
                    acc[bb] = _mm256_add_epi32(acc[bb], _mm256_madd_epi16(wm, xm));
                }
            }
            for (int bb = 0; bb < 7; bb++) B[a * 7 + bb] = hsum_i32(acc[bb]);
        }
        double y = 0;
        for (int a = 0; a < 7; a++)
            for (int bb = 0; bb < 7; bb++)
                if (B[a * 7 + bb]) y += (double)B[a * 7 + bb] * ldexp(1.0, (int)lutE[a] + (int)bf_lutF[bb] - 268);
        yr[r] = (float)y;
    }
}

// float64 reference over the elements covered by the Top-7 buckets (exceptions excluded).
static void bf_ref_blk(uint32_t b, const uint16_t *w, uint32_t cols, double *restrict yr64, size_t *cover, size_t *total) {
    const uint8_t *aw = bf_aw + (size_t)b * XENO_V7_BLK;
    uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t *base = w + (size_t)r * cols; double s = 0;
        for (uint32_t c = 0; c < cols; c++) {
            if (aw[r * cols + c] < 7 && bf_bx[c] < 7) { s += (double)xeno_bf16_to_f32(base[c]) * (double)bf_xf[c]; (*cover)++; }
            (*total)++;
        }
        yr64[r] = s;
    }
}

// --- int8 dot-product GEMV (LOSSY): per-row weight scale, 7-bit signed activations ---
// 7-bit activations keep every _mm256_maddubs_epi16 pair <= 255*64*2 = 32640 < 32767, so the
// int16 result never saturates; the +128 weight offset is corrected by 128*sum(x).
static uint8_t *i8w; static float *i8ws; static int8_t *i8x; static float i8xs; static int32_t i8xsum;
static int8_t *i8xf; static float i8xfs; static int32_t i8xfsum;   // full 8-bit activations (sign-trick path)
static int8_t *i8xe, *i8xo, *i8xq[4];
static uint8_t *i8rw; static float *i8rws;   // int8 residual plane (two-level int8)
static uint16_t *i8r_ids; static uint8_t *i8r_n; static int32_t *i8xcs;   // sparse residual: non-zero chunk ids
static int i8_xmax = 64;   // activation magnitude bound; 64 => no maddubs saturation, 127 => full 8-bit

static void i8_enc(const uint16_t *raw, uint32_t nb, uint32_t cols, const float *x) {
    uint32_t rows = XENO_V7_BLK / cols;
    i8w = malloc((size_t)nb * XENO_V7_BLK); i8ws = malloc((size_t)nb * rows * sizeof(float));
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t r = 0; r < rows; r++) {
            const uint16_t *base = raw + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            float mx = 0;
            for (uint32_t c = 0; c < cols; c++) { float a = fabsf(xeno_bf16_to_f32(base[c])); if (a > mx) mx = a; }
            float sc = mx / 127.0f; if (sc == 0) sc = 1;
            i8ws[(size_t)b * rows + r] = sc;
            uint8_t *dst = i8w + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) {
                int q = (int)lrintf(xeno_bf16_to_f32(base[c]) / sc);
                if (q > 127) q = 127; if (q < -127) q = -127;
                dst[c] = (uint8_t)(q + 128);
            }
        }
    i8x = malloc(cols); float mx = 0;
    for (uint32_t c = 0; c < cols; c++) { float a = fabsf(x[c]); if (a > mx) mx = a; }
    i8xs = mx / (float)i8_xmax; if (i8xs == 0) i8xs = 1; i8xsum = 0;
    for (uint32_t c = 0; c < cols; c++) {
        int q = (int)lrintf(x[c] / i8xs); if (q > i8_xmax - 1) q = i8_xmax - 1; if (q < -i8_xmax) q = -i8_xmax;
        i8x[c] = (int8_t)q; i8xsum += q;
    }
    // full 8-bit activations, independent of i8_xmax: used by the sign-trick kernel
    i8xf = malloc(cols); i8xfs = mx / 127.0f; if (i8xfs == 0) i8xfs = 1; i8xfsum = 0;
    for (uint32_t c = 0; c < cols; c++) {
        int q = (int)lrintf(x[c] / i8xfs); if (q > 127) q = 127; if (q < -127) q = -127;
        i8xf[c] = (int8_t)q; i8xfsum += q;
    }
    // deinterleaved copies for the packed nibble/2-bit layouts
    i8xe = malloc(cols / 2); i8xo = malloc(cols / 2);
    for (uint32_t c = 0; c + 1 < cols; c += 2) { i8xe[c / 2] = i8x[c]; i8xo[c / 2] = i8x[c + 1]; }
    for (int k = 0; k < 4; k++) { i8xq[k] = malloc(cols / 4); for (uint32_t c = 0; c < cols; c++) if ((int)(c & 3) == k) i8xq[k][c / 4] = i8x[c]; }

    // second level: int8 residual of the int8 approximation, per-row scale
    i8rw = malloc((size_t)nb * XENO_V7_BLK); i8rws = malloc((size_t)nb * rows * sizeof(float));
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t r = 0; r < rows; r++) {
            const uint16_t *base = raw + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            const uint8_t *q = i8w + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            float sc = i8ws[(size_t)b * rows + r], mx = 0;
            for (uint32_t c = 0; c < cols; c++) {
                float res = xeno_bf16_to_f32(base[c]) - ((int)q[c] - 128) * sc;
                float a = fabsf(res); if (a > mx) mx = a;
            }
            float rs = mx / 127.0f; if (rs == 0) rs = 1;
            i8rws[(size_t)b * rows + r] = rs;
            uint8_t *d = i8rw + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) {
                float res = xeno_bf16_to_f32(base[c]) - ((int)q[c] - 128) * sc;
                int rq = (int)lrintf(res / rs); if (rq > 127) rq = 127; if (rq < -127) rq = -127;
                d[c] = (uint8_t)(rq + 128);
            }
        }

    // sparse-residual index: per row, the 32-weight chunks whose residual is not all zero
    uint32_t nch = cols / 32;
    i8r_ids = malloc((size_t)nb * rows * nch * sizeof(uint16_t));
    i8r_n = malloc((size_t)nb * rows);
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t *d = i8rw + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            uint8_t m = 0;
            for (uint32_t k = 0; k < nch; k++) {
                int nz = 0;
                for (uint32_t j = 0; j < 32; j++) if (d[k * 32 + j] != 128) { nz = 1; break; }
                if (nz) i8r_ids[((size_t)b * rows + r) * nch + m++] = (uint16_t)k;
            }
            i8r_n[(size_t)b * rows + r] = m;
        }
    i8xcs = malloc(nch * sizeof(int32_t));
    for (uint32_t k = 0; k < nch; k++) { int32_t s = 0; for (uint32_t j = 0; j < 32; j++) s += i8x[k * 32 + j]; i8xcs[k] = s; }
}

static void i8_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    const uint8_t *w = i8w + (size_t)b * XENO_V7_BLK;
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols;
        __m256i a0 = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i wu = _mm256_loadu_si256((const __m256i *)(base + c));
            __m256i xs = _mm256_loadu_si256((const __m256i *)(i8x + c));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xs), ones));
        }
        int32_t s = (int32_t)hsum_i32(a0) - 128 * i8xsum;
        for (; c < cols; c++) s += ((int)base[c] - 128) * (int)i8x[c];
        yr[r] = (float)((double)s * i8ws[(size_t)b * rows + r] * i8xs);
    }
}

// --- int8 with FULL 8-bit activations, no maddubs saturation (sign trick) ---
// maddubs(|w|, x*sign(w)) = sum w*x ; |w| <= 127 and |x| <= 127 so a pair is <= 32512.
static void i8s_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    const uint8_t *w = i8w + (size_t)b * XENO_V7_BLK;
    const __m256i ones = _mm256_set1_epi16(1), flip = _mm256_set1_epi8((char)0x80);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols;
        __m256i acc = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i ws = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(base + c)), flip);   // q+128 -> q
            __m256i xs = _mm256_loadu_si256((const __m256i *)(i8xf + c));
            __m256i xa = _mm256_sign_epi8(xs, ws);   // x * sign(w)
            __m256i wa = _mm256_sign_epi8(ws, ws);   // |w|
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, xa), ones));
        }
        int32_t s = (int32_t)hsum_i32(acc);
        for (; c < cols; c++) s += ((int)base[c] - 128) * (int)i8xf[c];
        yr[r] = (float)((double)s * i8ws[(size_t)b * rows + r] * i8xfs);
    }
}

// --- two-level int8: coarse int8 plane + int8 residual plane, per-row scales ---
static void i8r_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    const uint8_t *w = i8w + (size_t)b * XENO_V7_BLK, *wr = i8rw + (size_t)b * XENO_V7_BLK;
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols, *baser = wr + (size_t)r * cols;
        __m256i ac = _mm256_setzero_si256(), ar = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i xs = _mm256_loadu_si256((const __m256i *)(i8x + c));
            ac = _mm256_add_epi32(ac, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(base + c)), xs), ones));
            ar = _mm256_add_epi32(ar, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(baser + c)), xs), ones));
        }
        int32_t sc_ = (int32_t)hsum_i32(ac) - 128 * i8xsum;
        int32_t sr_ = (int32_t)hsum_i32(ar) - 128 * i8xsum;
        for (; c < cols; c++) { sc_ += ((int)base[c] - 128) * (int)i8x[c]; sr_ += ((int)baser[c] - 128) * (int)i8x[c]; }
        float sc = i8ws[(size_t)b * rows + r], rs = i8rws[(size_t)b * rows + r];
        yr[r] = (float)((double)(sc_ * sc + sr_ * rs) * i8xs);
    }
}

// --- sparse two-level int8: same result as dense two-level (skipped chunks are exactly 0) ---
static void i8rs_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols, nch = cols / 32;
    const uint8_t *w = i8w + (size_t)b * XENO_V7_BLK, *wr = i8rw + (size_t)b * XENO_V7_BLK;
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols, *baser = wr + (size_t)r * cols;
        __m256i ac = _mm256_setzero_si256(), ar = _mm256_setzero_si256();
        for (uint32_t c = 0; c < cols; c += 32) {
            __m256i xs = _mm256_loadu_si256((const __m256i *)(i8x + c));
            ac = _mm256_add_epi32(ac, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(base + c)), xs), ones));
        }
        int32_t sc_ = (int32_t)hsum_i32(ac) - 128 * i8xsum;
        int32_t sr_ = 0;
        const uint16_t *ids = i8r_ids + ((size_t)b * rows + r) * nch;
        for (uint8_t k = 0; k < i8r_n[(size_t)b * rows + r]; k++) {
            uint32_t c = (uint32_t)ids[k] * 32;
            __m256i xs = _mm256_loadu_si256((const __m256i *)(i8x + c));
            __m256i a = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(baser + c)), xs), ones);
            sr_ += (int32_t)hsum_i32(a) - 128 * i8xcs[ids[k]];
        }
        float sc = i8ws[(size_t)b * rows + r], rs = i8rws[(size_t)b * rows + r];
        yr[r] = (float)((double)(sc_ * sc + sr_ * rs) * i8xs);
    }
}

// --- low-bit weight GEMV (LOSSY): int4 / int2 / binary, same 7-bit activation x ---
// Weight fields are stored offset-unsigned so maddubs' first operand is unsigned:
// int4 u=q+8, int2 u=q+2, binary u=bit. Corrections: 8*sum(x), 2*sum(x), 2*sum(bit*x)-sum(x).
static uint8_t *i4w, *i2w, *ibw; static float *i4ws, *i2ws, *ibws;

static void lowbit_enc(const uint16_t *raw, uint32_t nb, uint32_t cols) {
    uint32_t rows = XENO_V7_BLK / cols;
    i4w = malloc((size_t)nb * XENO_V7_BLK / 2); i2w = malloc((size_t)nb * XENO_V7_BLK / 4);
    ibw = malloc((size_t)nb * XENO_V7_BLK / 8);
    i4ws = malloc((size_t)nb * rows * sizeof(float)); i2ws = malloc((size_t)nb * rows * sizeof(float));
    ibws = malloc((size_t)nb * rows * sizeof(float));
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t r = 0; r < rows; r++) {
            const uint16_t *base = raw + (size_t)b * XENO_V7_BLK + (size_t)r * cols;
            float mx = 0, mabs = 0;
            for (uint32_t c = 0; c < cols; c++) {
                float a = fabsf(xeno_bf16_to_f32(base[c]));
                if (a > mx) mx = a; mabs += a;
            }
            mabs /= cols;
            float s4 = mx / 7.0f, s2 = mx / 2.0f; if (!s4) s4 = 1; if (!s2) s2 = 1; if (!mabs) mabs = 1;
            i4ws[(size_t)b * rows + r] = s4; i2ws[(size_t)b * rows + r] = s2; ibws[(size_t)b * rows + r] = mabs;
            uint8_t *d4 = i4w + (size_t)b * XENO_V7_BLK / 2 + (size_t)r * cols / 2;
            uint8_t *d2 = i2w + (size_t)b * XENO_V7_BLK / 4 + (size_t)r * cols / 4;
            uint8_t *db = ibw + (size_t)b * XENO_V7_BLK / 8 + (size_t)r * cols / 8;
            for (uint32_t c = 0; c < cols; c++) {
                float v = xeno_bf16_to_f32(base[c]);
                int q4 = (int)lrintf(v / s4); if (q4 > 7) q4 = 7; if (q4 < -8) q4 = -8;
                int q2 = (int)lrintf(v / s2); if (q2 > 1) q2 = 1; if (q2 < -2) q2 = -2;
                d4[c >> 1] |= (uint8_t)((q4 + 8) << (4 * (c & 1)));
                d2[c >> 2] |= (uint8_t)((q2 + 2) << (2 * (c & 3)));
                if (v > 0) db[c >> 3] |= (uint8_t)(1u << (c & 7));
            }
        }
}

static void i4_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    const uint8_t *w = i4w + (size_t)b * (XENO_V7_BLK / 2);
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols / 2;
        __m256i acc = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 64 <= cols; c += 64) {   // 32 packed bytes = 64 weights per iteration
            __m256i v = _mm256_loadu_si256((const __m256i *)(base + (c >> 1)));
            __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            __m256i xl = _mm256_loadu_si256((const __m256i *)(i8xe + (c >> 1)));
            __m256i xh = _mm256_loadu_si256((const __m256i *)(i8xo + (c >> 1)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xl), ones));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xh), ones));
        }
        int32_t s = (int32_t)hsum_i32(acc) - 8 * i8xsum;
        for (; c < cols; c++) {
            int u = (base[c >> 1] >> (4 * (c & 1))) & 0xF;
            s += (u - 8) * (int)i8x[c];
        }
        yr[r] = (float)((double)s * i4ws[(size_t)b * rows + r] * i8xs);
    }
}

static void i2_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    const uint8_t *w = i2w + (size_t)b * (XENO_V7_BLK / 4);
    const __m256i m2 = _mm256_set1_epi8(0x03), ones = _mm256_set1_epi16(1);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols / 4;
        __m256i acc = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 128 <= cols; c += 128) {   // 32 packed bytes = 128 weights per iteration
            __m256i v = _mm256_loadu_si256((const __m256i *)(base + (c >> 2)));
            #pragma GCC unroll 4
            for (int k = 0; k < 4; k++) {
                __m256i q = _mm256_and_si256(_mm256_srli_epi16(v, 2 * k), m2);
                __m256i xq = _mm256_loadu_si256((const __m256i *)(i8xq[k] + (c >> 2)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q, xq), ones));
            }
        }
        int32_t s = (int32_t)hsum_i32(acc) - 2 * i8xsum;
        for (; c < cols; c++) {
            int u = (base[c >> 2] >> (2 * (c & 3))) & 0x3;
            s += (u - 2) * (int)i8x[c];
        }
        yr[r] = (float)((double)s * i2ws[(size_t)b * rows + r] * i8xs);
    }
}

static void ib_gemv_blk(uint32_t b, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    const uint8_t *w = ibw + (size_t)b * (XENO_V7_BLK / 8);
    const __m256i bm = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128,
                                       1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
    const __m256i ones = _mm256_set1_epi16(1), zero = _mm256_setzero_si256();
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *base = w + (size_t)r * cols / 8;
        __m256i acc = _mm256_setzero_si256();
        uint32_t c = 0;
        for (; c + 32 <= cols; c += 32) {
            int32_t word; memcpy(&word, base + (c >> 3), 4);
            __m256i t = _mm256_and_si256(_mm256_set1_epi32(word), bm);
            __m256i u = _mm256_andnot_si256(_mm256_cmpeq_epi8(t, zero), _mm256_set1_epi8(1));
            __m256i xs = _mm256_loadu_si256((const __m256i *)(i8x + c));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, xs), ones));
        }
        int32_t s = (int32_t)hsum_i32(acc);
        for (; c < cols; c++) if ((base[c >> 3] >> (c & 7)) & 1) s += i8x[c];
        yr[r] = (float)((double)(2 * s - i8xsum) * ibws[(size_t)b * rows + r] * i8xs);
    }
}

static void stream_blk(const uint16_t *restrict w, uint32_t cols, float *restrict yr) {
    uint32_t rows = XENO_V7_BLK / cols;
    for (uint32_t r = 0; r < rows; r++) {
        const uint16_t *base = w + (size_t)r * cols;
        __m256i acc = _mm256_setzero_si256();
        for (uint32_t c = 0; c < cols; c += 32) {
            acc = _mm256_add_epi16(acc, _mm256_loadu_si256((const __m256i *)(base + c)));
            acc = _mm256_add_epi16(acc, _mm256_loadu_si256((const __m256i *)(base + c + 16)));
        }
        __m128i s = _mm_add_epi16(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_add_epi16(s, _mm_srli_si128(s, 8)); s = _mm_add_epi16(s, _mm_srli_si128(s, 4));
        s = _mm_add_epi16(s, _mm_srli_si128(s, 2));
        yr[r] = (float)_mm_extract_epi16(s, 0);
    }
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s raw.bin payload.bin offs.bin cols iters\n", argv[0]); return 1; }
    size_t rn, pn, on;
    uint16_t *raw = slurp(argv[1], &rn);
    uint8_t *pay = slurp(argv[2], &pn);
    uint64_t *off = slurp(argv[3], &on);
    uint32_t cols = (uint32_t)atoi(argv[4]);
    int iters = atoi(argv[5]);
    uint32_t nb = (uint32_t)(on / sizeof(uint64_t)), rows = XENO_V7_BLK / cols;
    if ((size_t)nb * XENO_V7_BLK * 2 != rn) { fprintf(stderr, "size mismatch\n"); return 1; }

    float *x = aligned_alloc(32, cols * sizeof(float));
    for (uint32_t c = 0; c < cols; c++) x[c] = (float)((int)(c * 2654435761u % 1000) - 500) / 500.0f;
    float *yr = malloc((size_t)nb * rows * sizeof(float));
    float *yv = malloc((size_t)nb * rows * sizeof(float));
    float *yv2 = malloc((size_t)nb * rows * sizeof(float));
    float *yn = malloc((size_t)nb * rows * sizeof(float));
    float *yt = malloc((size_t)nb * rows * sizeof(float));
    // 134 MB output buffer for the decode path; 64-byte aligned so vmovntdq is legal.
#if defined(_WIN32)
    uint16_t *out = _aligned_malloc((size_t)nb * XENO_V7_BLK * 2, 64);
#else
    uint16_t *out = aligned_alloc(64, (size_t)nb * XENO_V7_BLK * 2);
#endif

    // Top7-3Bit payload, encoded once from the same raw weights.
    size_t t7cap = (size_t)nb * (sizeof(XenoT7Hdr) + T7_CODES + XENO_V7_BLK + XENO_V7_BLK * sizeof(XenoT7Exc)) + 64;
    uint8_t *t7 = malloc(t7cap);
    size_t *t7off = malloc(nb * sizeof(size_t));
    size_t t7pos = 0; uint64_t t7exc = 0;
    for (uint32_t b = 0; b < nb; b++) { t7off[b] = t7pos; t7pos += t7_enc_blk(raw + (size_t)b * XENO_V7_BLK, t7 + t7pos); }
    for (uint32_t b = 0; b < nb; b++) t7exc += ((const XenoT7Hdr *)(t7 + t7off[b]))->n_exc;

    // bucket-factored representation: int16 mantissa plane + uint8 bucket ids (encoded once)
    bf_mw = malloc((size_t)nb * XENO_V7_BLK * sizeof(int16_t));
    bf_aw = malloc((size_t)nb * XENO_V7_BLK);
    bf_lutE = malloc((size_t)nb * 8);
    for (uint32_t b = 0; b < nb; b++) bf_enc_blk(b, raw + (size_t)b * XENO_V7_BLK);
    bf_enc_x(x, cols);
    float *ybf = malloc((size_t)nb * rows * sizeof(float));
    float *yrt = malloc((size_t)nb * rows * sizeof(float));

    // Unified-4K-style router: keep a block compressed only when its ratio pays for the unpack.
    double thresh = argc > 6 ? atof(argv[6]) : 0.80;
    uint8_t *route = malloc(nb);
    uint32_t nrouted = 0;
    for (uint32_t b = 0; b < nb; b++) {
        size_t sz = (size_t)((b + 1 < nb ? off[b + 1] : pn) - off[b]);
        route[b] = (sz / (XENO_V7_BLK * 2.0)) < thresh;
        nrouted += route[b];
    }

    if (argc > 7) i8_xmax = atoi(argv[7]);
    i8_enc(raw, nb, cols, x);
    float *yi8 = malloc((size_t)nb * rows * sizeof(float));
    float *yi8r = malloc((size_t)nb * rows * sizeof(float));
    float *yi8s = malloc((size_t)nb * rows * sizeof(float));
    float *yi8rs = malloc((size_t)nb * rows * sizeof(float));
    lowbit_enc(raw, nb, cols);
    float *yi4 = malloc((size_t)nb * rows * sizeof(float));
    float *yi2 = malloc((size_t)nb * rows * sizeof(float));
    float *yib = malloc((size_t)nb * rows * sizeof(float));
    double best_i8 = 1e9, best_i4 = 1e9, best_i2 = 1e9, best_ib = 1e9, best_i8r = 1e9, best_i8s = 1e9, best_i8rs = 1e9;

    double best_r = 1e9, best_v = 1e9, best_v2 = 1e9, best_n = 1e9, best_t = 1e9, best_s = 1e9;
    double best_dvc = 1e9, best_dvn = 1e9, best_dtc = 1e9, best_dtn = 1e9, best_b = 1e9, best_rt = 1e9;
    for (int it = 0; it < iters + 1; it++) {           // iteration 0 = warmup
        double t0 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) raw_gemv_blk(raw + (size_t)b * XENO_V7_BLK, x, cols, yr + (size_t)b * rows);
        double t1 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) xeno_v7_gemv_blk(pay + off[b], x, cols, yv + (size_t)b * rows);
        double t2 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) v7_gemv_blk2(pay + off[b], x, cols, yv2 + (size_t)b * rows);
        double t2b = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) v7_gemv_noexc(pay + off[b], x, cols, yn + (size_t)b * rows);
        double t3 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) t7_gemv_blk(t7 + t7off[b], x, cols, yt + (size_t)b * rows);
        double t4 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) stream_blk(raw + (size_t)b * XENO_V7_BLK, cols, yn + (size_t)b * rows);
        double t5 = xeno_now_sec();
        // decode path: cached stores vs non-temporal (vmovntdq) into the 134 MB buffer
        double td0 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) xeno_v7_dec_blk(pay + off[b], out + (size_t)b * XENO_V7_BLK);
        double td1 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) v7_dec_nt(pay + off[b], out + (size_t)b * XENO_V7_BLK);
        double td2 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) t7_dec_c(t7 + t7off[b], out + (size_t)b * XENO_V7_BLK);
        double td3 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) t7_dec_nt(t7 + t7off[b], out + (size_t)b * XENO_V7_BLK);
        double td4 = xeno_now_sec();
        double tb0 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) bf_gemv_blk(b, cols, ybf + (size_t)b * rows);
        double tb1 = xeno_now_sec();
        double tr0 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) {
            if (route[b]) xeno_v7_gemv_blk(pay + off[b], x, cols, yrt + (size_t)b * rows);
            else raw_gemv_blk(raw + (size_t)b * XENO_V7_BLK, x, cols, yrt + (size_t)b * rows);
        }
        double tr1 = xeno_now_sec();
        double ti0 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) i8_gemv_blk(b, cols, yi8 + (size_t)b * rows);
        double ti1 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) i4_gemv_blk(b, cols, yi4 + (size_t)b * rows);
        double ti2 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) i2_gemv_blk(b, cols, yi2 + (size_t)b * rows);
        double ti3 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) ib_gemv_blk(b, cols, yib + (size_t)b * rows);
        double ti4 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) i8r_gemv_blk(b, cols, yi8r + (size_t)b * rows);
        double ti5 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) i8s_gemv_blk(b, cols, yi8s + (size_t)b * rows);
        double ti6 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < nb; b++) i8rs_gemv_blk(b, cols, yi8rs + (size_t)b * rows);
        double ti7 = xeno_now_sec();
        if (it) {
            if (t1 - t0 < best_r) best_r = t1 - t0; if (t2 - t1 < best_v) best_v = t2 - t1; if (t2b - t2 < best_v2) best_v2 = t2b - t2; if (t3 - t2b < best_n) best_n = t3 - t2b; if (t4 - t3 < best_t) best_t = t4 - t3; if (t5 - t4 < best_s) best_s = t5 - t4;
            if (td1 - td0 < best_dvc) best_dvc = td1 - td0; if (td2 - td1 < best_dvn) best_dvn = td2 - td1;
            if (td3 - td2 < best_dtc) best_dtc = td3 - td2; if (td4 - td3 < best_dtn) best_dtn = td4 - td3;
            if (tb1 - tb0 < best_b) best_b = tb1 - tb0;
            if (tr1 - tr0 < best_rt) best_rt = tr1 - tr0;
            if (ti1 - ti0 < best_i8) best_i8 = ti1 - ti0;
            if (ti2 - ti1 < best_i4) best_i4 = ti2 - ti1;
            if (ti3 - ti2 < best_i2) best_i2 = ti3 - ti2;
            if (ti4 - ti3 < best_ib) best_ib = ti4 - ti3;
            if (ti5 - ti4 < best_i8r) best_i8r = ti5 - ti4;
            if (ti6 - ti5 < best_i8s) best_i8s = ti6 - ti5;
            if (ti7 - ti6 < best_i8rs) best_i8rs = ti7 - ti6;
        }
    }

    // bit-exact verification of every decode path against the raw weights
    int okv, okvn, oktc, oktn;
    #pragma omp parallel for schedule(static)
    for (uint32_t b = 0; b < nb; b++) xeno_v7_dec_blk(pay + off[b], out + (size_t)b * XENO_V7_BLK);
    okv = memcmp(out, raw, rn) == 0;
    #pragma omp parallel for schedule(static)
    for (uint32_t b = 0; b < nb; b++) v7_dec_nt(pay + off[b], out + (size_t)b * XENO_V7_BLK);
    okvn = memcmp(out, raw, rn) == 0;
    #pragma omp parallel for schedule(static)
    for (uint32_t b = 0; b < nb; b++) t7_dec_c(t7 + t7off[b], out + (size_t)b * XENO_V7_BLK);
    oktc = memcmp(out, raw, rn) == 0;
    #pragma omp parallel for schedule(static)
    for (uint32_t b = 0; b < nb; b++) t7_dec_nt(t7 + t7off[b], out + (size_t)b * XENO_V7_BLK);
    oktn = memcmp(out, raw, rn) == 0;

    double maxe = 0, maxy = 0, maxet = 0, maxe2 = 0;
    for (size_t i = 0; i < (size_t)nb * rows; i++) {
        double e = fabs((double)yr[i] - yv[i]);
        if (e > maxe) maxe = e;
        if (fabs((double)yr[i]) > maxy) maxy = fabs((double)yr[i]);
        double e2 = fabs((double)yr[i] - yv2[i]);
        if (e2 > maxe2) maxe2 = e2;
        double et = fabs((double)yr[i] - yt[i]);
        if (et > maxet) maxet = et;
    }
    printf("matrix      : %u blocks x %u rows x %u cols = %.1f M weights (%.1f MB BF16, %.1f MB v7)\n",
           nb, rows, cols, nb * (double)XENO_V7_BLK / 1e6, rn / 1e6, pn / 1e6);
    printf("raw  BF16   : %7.3f ms  %6.2f GB/s\n", best_r * 1e3, rn / 1e9 / best_r);
    printf("v7  GEMV    : %7.3f ms  %6.2f GB/s (on compressed bytes)\n", best_v * 1e3, pn / 1e9 / best_v);
    printf("v7  2-row   : %7.3f ms  %6.2f GB/s  (x loads shared across 2 rows; max|dy|=%.3e)\n", best_v2 * 1e3, pn / 1e9 / best_v2, maxe2);
    printf("v7  no-exc   : %7.3f ms  (diagnostic, NOT exact: exception correction removed)\n", best_n * 1e3);
    printf("t7  GEMV    : %7.3f ms  %6.2f GB/s  ratio %5.2f%%  exc %.2f%% of weights\n",
           best_t * 1e3, t7pos / 1e9 / best_t, 100.0 * t7pos / rn, 100.0 * t7exc / (nb * (double)XENO_V7_BLK));
    printf("speedup v7  : %7.3fx   speedup t7 : %7.3fx\n", best_r / best_v, best_r / best_t);
    printf("stream read : %7.3f ms  %6.2f GB/s  (pure read ceiling, same threads)\n", best_s * 1e3, rn / 1e9 / best_s);
    printf("exactness   : v7 max|dy|=%.3e  t7 max|dy|=%.3e  (same BF16 weights, FMA order)\n", maxe, maxet);
    double og = (double)nb * XENO_V7_BLK * 2 / 1e9;   // output GB written per decode pass
    printf("decode v7   : cached %6.2f GB/s   NT %6.2f GB/s   RFO gain %5.2fx   verify %s/%s\n",
           og / best_dvc, og / best_dvn, best_dvc / best_dvn, okv ? "OK" : "FAIL", okvn ? "OK" : "FAIL");
    printf("decode t7   : cached %6.2f GB/s   NT %6.2f GB/s   RFO gain %5.2fx   verify %s/%s\n",
           og / best_dtc, og / best_dtn, best_dtc / best_dtn, oktc ? "OK" : "FAIL", oktn ? "OK" : "FAIL");

    // bucket exactness vs float64 reference on the same BF16 weights/activations
    double *ref = malloc(rows * sizeof(double));
    double maxabs = 0, ymax = 0; size_t nbit = 0, ntot = 0, amax = 0, ablocks = 0, cover = 0, cover_total = 0;
    for (uint32_t b = 0; b < nb; b++) {
        bf_ref_blk(b, raw + (size_t)b * XENO_V7_BLK, cols, ref, &cover, &cover_total);
        size_t ai = 0, ao = 0; double m0 = -1e300, m1 = -1e300;
        for (uint32_t r = 0; r < rows; r++) {
            double yr64 = ref[r]; float yb = ybf[(size_t)b * rows + r];
            double e = fabs((double)yb - yr64);
            if (e > maxabs) maxabs = e;
            if (fabs(yr64) > ymax) ymax = fabs(yr64);
            if ((float)yr64 == yb) nbit++;
            ntot++;
            if (yr64 > m0) { m0 = yr64; ai = r; }
            if ((double)yb > m1) { m1 = yb; ao = r; }
        }
        if (ai == ao) amax++;
        ablocks++;
    }
    printf("bf  GEMV    : %7.3f ms  footprint %.1f MB (%.1f B/weight)  speedup vs raw %6.3fx\n",
           best_b * 1e3, nb * (double)XENO_V7_BLK * 3 / 1e6, 3.0, best_r / best_b);
    printf("bf  exactness: max|err|=%.3e rel=%.3e  bit-identical rows %zu/%zu  argmax %zu/%zu blocks  cover %.2f%%\n",
           maxabs, maxabs / (ymax + 1e-30), nbit, ntot, amax, ablocks, 100.0 * cover / cover_total);
    printf("routed      : %7.3f ms  %u/%u blocks compressed (thresh %.2f)  speedup vs raw %6.3fx  vs v7 %6.3fx\n",
           best_rt * 1e3, nrouted, nb, thresh, best_r / best_rt, best_v / best_rt);

    // low-bit error vs a float64 reference on the ORIGINAL BF16 weights and fp32 x
    {
        float *outs[7] = {yi8, yi8r, yi8s, yi8rs, yi4, yi2, yib};
        const char *nm[7] = {"i8", "i8+", "i8s", "i8sp", "i4", "i2", "ib"};
        const double bpp[7] = {1.0, 2.0, 1.0, 2.0, 0.5, 0.25, 0.125};
        const double ms[7] = {best_i8, best_i8r, best_i8s, best_i8rs, best_i4, best_i2, best_ib};
        double se[7] = {0}, me[7] = {0}, ym = 0;
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t r = 0; r < rows; r++) {
                const uint16_t *base = raw + (size_t)b * XENO_V7_BLK + (size_t)r * cols; double ref = 0;
                for (uint32_t c = 0; c < cols; c++) ref += (double)xeno_bf16_to_f32(base[c]) * (double)x[c];
                if (fabs(ref) > ym) ym = fabs(ref);
                for (int k = 0; k < 7; k++) {
                    double e = fabs((double)outs[k][(size_t)b * rows + r] - ref);
                    se[k] += e; if (e > me[k]) me[k] = e;
                }
            }
        double nrows = (double)nb * rows;
        for (int k = 0; k < 7; k++)
            printf("%s  GEMV    : %7.3f ms  %6.2f GB/s  speedup vs raw %6.3fx  (LOSSY, %.3f B/weight)\n",
                   nm[k], ms[k] * 1e3, nb * (double)XENO_V7_BLK / 1e9 / ms[k], best_r / ms[k], bpp[k]);
        uint64_t nz = 0, tot_ch = 0;
        for (uint32_t b = 0; b < nb; b++) for (uint32_t r = 0; r < rows; r++) { nz += i8r_n[(size_t)b * rows + r]; tot_ch += cols / 32; }
        printf("sparse residual   : %llu/%llu chunks non-zero (%.2f%%)\n", (unsigned long long)nz, (unsigned long long)tot_ch, 100.0 * nz / tot_ch);
        for (int k = 0; k < 7; k++)
            printf("%s  error   : mean|dy|=%.3e  max|dy|=%.3e rel=%.3e\n", nm[k], se[k] / nrows, me[k], me[k] / (ym + 1e-30));
    }
    free(ref);
    return 0;
}
