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

// Register-blocked over 4 output rows: one x load feeds four maddubs chains.
static void gemv_blocked4(const uint8_t *wq, const float *wsc, const int8_t *xq,
                          float xsc, int32_t xsum, int rows, int cols, float *y) {
    const __m256i ones = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t *b0 = wq + (size_t)r * cols;
        const uint8_t *b1 = b0 + cols, *b2 = b1 + cols, *b3 = b2 + cols;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int c = 0; c + 32 <= cols; c += 32) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(xq + c));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(b0 + c)), x), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(b1 + c)), x), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(b2 + c)), x), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(b3 + c)), x), ones));
        }
        int32_t c0 = hsum256_i32(a0) - 128 * xsum, c1 = hsum256_i32(a1) - 128 * xsum;
        int32_t c2 = hsum256_i32(a2) - 128 * xsum, c3 = hsum256_i32(a3) - 128 * xsum;
        y[r]   = (float)((double)c0 * wsc[r]   * xsc);
        y[r+1] = (float)((double)c1 * wsc[r+1] * xsc);
        y[r+2] = (float)((double)c2 * wsc[r+2] * xsc);
        y[r+3] = (float)((double)c3 * wsc[r+3] * xsc);
    }
    if (r < rows) xeno_int8_linear(wq + (size_t)r * cols, wsc + r, xq, xsc, xsum, rows - r, cols, y + r);
}

static void quant7(const float *xr, int K, int8_t *xq, float *xsc, int32_t *xsum) {
    float mx = 0;
    for (int c = 0; c < K; c++) { float a = xr[c] < 0 ? -xr[c] : xr[c]; if (a > mx) mx = a; }
    float sc = mx / 64.0f; if (sc == 0) sc = 1;
    int32_t sm = 0;
    for (int c = 0; c < K; c++) {
        int q = (int)(xr[c] / sc + (xr[c] < 0 ? -0.5f : 0.5f));
        if (q > 63) q = 63; if (q < -64) q = -64;
        xq[c] = (int8_t)q; sm += q;
    }
    *xsc = sc; *xsum = sm;
}

// Batch version: quantizes each activation row in C and runs the blocked GEMV,
// so the caller pays one call per Linear instead of one per row.
void xeno_int8_linear_m(const uint8_t *wq, const float *wsc, const float *x,
                        int M, int K, int rows, float *y) {
    int8_t *xq = (int8_t *)_mm_malloc((size_t)K, 32);
    for (int m = 0; m < M; m++) {
        float xsc; int32_t xsum;
        quant7(x + (size_t)m * K, K, xq, &xsc, &xsum);
        gemv_blocked4(wq, wsc, xq, xsc, xsum, rows, K, y + (size_t)m * rows);
    }
    _mm_free(xq);
}

// --- full 8-bit activations, no maddubs saturation (sign trick) ---
static void gemv_sign1(const uint8_t *wq, const float *wsc, const int8_t *xq,
                      float xsc, int rows, int cols, float *y) {
    const __m256i ones = _mm256_set1_epi16(1), flip = _mm256_set1_epi8((char)0x80);
    for (int r = 0; r < rows; r++) {
        const uint8_t *base = wq + (size_t)r * cols;
        __m256i acc = _mm256_setzero_si256();
        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            __m256i ws = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(base + c)), flip);
            __m256i xs = _mm256_loadu_si256((const __m256i *)(xq + c));
            __m256i xa = _mm256_sign_epi8(xs, ws), wa = _mm256_sign_epi8(ws, ws);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wa, xa), ones));
        }
        int32_t s = hsum256_i32(acc);
        for (; c < cols; c++) s += ((int)base[c] - 128) * xq[c];
        y[r] = (float)((double)s * wsc[r] * xsc);
    }
}

// Same sign trick, register-blocked over 4 output rows: the x load is shared.
static void gemv_sign4(const uint8_t *wq, const float *wsc, const int8_t *xq,
                       float xsc, int rows, int cols, float *y) {
    const __m256i ones = _mm256_set1_epi16(1), flip = _mm256_set1_epi8((char)0x80);
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t *b0 = wq + (size_t)r * cols;
        const uint8_t *b1 = b0 + cols, *b2 = b1 + cols, *b3 = b2 + cols;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int c = 0; c + 32 <= cols; c += 32) {
            __m256i xs = _mm256_loadu_si256((const __m256i *)(xq + c));
            __m256i w0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b0 + c)), flip);
            __m256i w1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b1 + c)), flip);
            __m256i w2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b2 + c)), flip);
            __m256i w3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b3 + c)), flip);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xs, w0)), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xs, w1)), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w2, w2), _mm256_sign_epi8(xs, w2)), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w3, w3), _mm256_sign_epi8(xs, w3)), ones));
        }
        y[r]   = (float)((double)hsum256_i32(a0) * wsc[r]   * xsc);
        y[r+1] = (float)((double)hsum256_i32(a1) * wsc[r+1] * xsc);
        y[r+2] = (float)((double)hsum256_i32(a2) * wsc[r+2] * xsc);
        y[r+3] = (float)((double)hsum256_i32(a3) * wsc[r+3] * xsc);
    }
    if (r < rows) gemv_sign1(wq + (size_t)r * cols, wsc + r, xq, xsc, rows - r, cols, y + r);
}

void xeno_int8_linear_m8(const uint8_t *wq, const float *wsc, const float *x,
                         int M, int K, int rows, float *y) {
    int8_t *xq = (int8_t *)_mm_malloc((size_t)K, 32);
    for (int m = 0; m < M; m++) {
        const float *xr = x + (size_t)m * K;
        float mx = 0;
        for (int c = 0; c < K; c++) { float a = xr[c] < 0 ? -xr[c] : xr[c]; if (a > mx) mx = a; }
        float sc = mx / 127.0f; if (sc == 0) sc = 1;
        for (int c = 0; c < K; c++) {
            int q = (int)(xr[c] / sc + (xr[c] < 0 ? -0.5f : 0.5f));
            if (q > 127) q = 127; if (q < -127) q = -127;
            xq[c] = (int8_t)q;
        }
        gemv_sign4(wq, wsc, xq, sc, rows, K, y + (size_t)m * rows);
    }
    _mm_free(xq);
}
