// Exported int8 GEMV for the Python A/B: the same kernel measured in gemv_bench
// (_mm256_maddubs_epi16 + madd, per-row weight scales, 7-bit x -> no saturation).
// Build: gcc -O3 -mavx2 -shared xeno_int8_gemv.c -o xeno_int8_gemv.dll
#include <stdint.h>
#include <immintrin.h>

static inline int32_t hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

void xeno_int8_linear(const uint8_t *wq, const float *wsc, const int8_t *xq,
                      float xsc, int32_t xsum, int rows, int cols, float *y) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < rows; r++) {
        const uint8_t *base = wq + (size_t)r * cols;
        __m256i acc = _mm256_setzero_si256();
        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(base + c));
            __m256i x = _mm256_loadu_si256((const __m256i *)(xq + c));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones));
        }
        int32_t s = hsum256_i32(acc) - 128 * xsum;
        for (; c < cols; c++) s += ((int)base[c] - 128) * xq[c];
        y[r] = (float)((double)s * wsc[r] * xsc);
    }
}

// Batch version: quantizes each activation row in C (7-bit, no saturation) and
// runs the GEMV, so the caller pays one call per Linear instead of one per row.
void xeno_int8_linear_m(const uint8_t *wq, const float *wsc, const float *x,
                        int M, int K, int rows, float *y) {
    int8_t *xq = (int8_t *)_mm_malloc((size_t)K, 32);
    for (int m = 0; m < M; m++) {
        const float *xr = x + (size_t)m * K;
        float mx = 0;
        for (int c = 0; c < K; c++) { float a = xr[c] < 0 ? -xr[c] : xr[c]; if (a > mx) mx = a; }
        float xsc = mx / 64.0f; if (xsc == 0) xsc = 1;
        int32_t xsum = 0;
        for (int c = 0; c < K; c++) {
            int q = (int)(xr[c] / xsc + (xr[c] < 0 ? -0.5f : 0.5f));
            if (q > 63) q = 63; if (q < -64) q = -64;
            xq[c] = (int8_t)q; xsum += q;
        }
        xeno_int8_linear(wq, wsc, xq, xsc, xsum, rows, K, y + (size_t)m * rows);
    }
    _mm_free(xq);
}
