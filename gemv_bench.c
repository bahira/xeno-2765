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
    float *yn = malloc((size_t)nb * rows * sizeof(float));

    double best_r = 1e9, best_v = 1e9, best_n = 1e9;
    for (int it = 0; it < iters + 1; it++) {           // iteration 0 = warmup
        double t0 = xeno_now_sec();
        for (uint32_t b = 0; b < nb; b++) raw_gemv_blk(raw + (size_t)b * XENO_V7_BLK, x, cols, yr + (size_t)b * rows);
        double t1 = xeno_now_sec();
        for (uint32_t b = 0; b < nb; b++) xeno_v7_gemv_blk(pay + off[b], x, cols, yv + (size_t)b * rows);
        double t2 = xeno_now_sec();
        for (uint32_t b = 0; b < nb; b++) v7_gemv_noexc(pay + off[b], x, cols, yn + (size_t)b * rows);
        double t3 = xeno_now_sec();
        if (it) { if (t1 - t0 < best_r) best_r = t1 - t0; if (t2 - t1 < best_v) best_v = t2 - t1; if (t3 - t2 < best_n) best_n = t3 - t2; }
    }

    double maxe = 0, maxy = 0;
    for (size_t i = 0; i < (size_t)nb * rows; i++) {
        double e = fabs((double)yr[i] - yv[i]);
        if (e > maxe) maxe = e;
        if (fabs((double)yr[i]) > maxy) maxy = fabs((double)yr[i]);
    }
    printf("matrix      : %u blocks x %u rows x %u cols = %.1f M weights (%.1f MB BF16, %.1f MB v7)\n",
           nb, rows, cols, nb * (double)XENO_V7_BLK / 1e6, rn / 1e6, pn / 1e6);
    printf("raw  BF16   : %7.3f ms  %6.2f GB/s\n", best_r * 1e3, rn / 1e9 / best_r);
    printf("v7  GEMV    : %7.3f ms  %6.2f GB/s (on compressed bytes)\n", best_v * 1e3, pn / 1e9 / best_v);
    printf("v7  no-exc   : %7.3f ms  (diagnostic, NOT exact: exception correction removed)\n", best_n * 1e3);
    printf("speedup     : %7.3fx\n", best_r / best_v);
    printf("exactness   : max|dy|=%.3e  rel=%.3e  (same BF16 weights, FMA order)\n", maxe, maxe / (maxy + 1e-30));
    return 0;
}
