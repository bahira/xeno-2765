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

// Unsigned-w x signed-x dot accumulated in int32. VNNI does it in one
// instruction; the AVX2 fallback (maddubs+madd) is bit-identical here because
// 7-bit x keeps every maddubs pair below the int16 saturation bound. The VNNI
// branch compiles only where the CPU/compiler has it; the fallback is what this
// machine runs and tests.
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define DOT_U8S8(acc, w, x) ((acc) = _mm256_dpbusd_epi32((acc), (w), (x)))
#else
#define DOT_U8S8(acc, w, x) ((acc) = _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((w), (x)), ones)))
#endif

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
            DOT_U8S8(acc, w, x);
        }
        int32_t s = hsum256_i32(acc) - 128 * xsum;
        for (; c < cols; c++) s += (int)base[c] * xq[c];  // xsum already covers the tail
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

// 8-row register blocking: one x load feeds eight maddubs chains.
static void gemv_blocked8(const uint8_t *wq, const float *wsc, const int8_t *xq,
                          float xsc, int32_t xsum, int rows, int cols, float *y) {
    const __m256i ones = _mm256_set1_epi16(1);
    int r = 0;
    for (; r + 8 <= rows; r += 8) {
        const uint8_t *b = wq + (size_t)r * cols;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int c = 0; c + 32 <= cols; c += 32) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(xq + c));
            #define STEP(k) DOT_U8S8(a##k, _mm256_loadu_si256((const __m256i *)(b + (size_t)(k) * cols + c)), x)
            STEP(0); STEP(1); STEP(2); STEP(3); STEP(4); STEP(5); STEP(6); STEP(7);
            #undef STEP
        }
        #define STORE(k) y[r + k] = (float)((double)(hsum256_i32(a##k) - 128 * xsum) * wsc[r + k] * xsc)
        STORE(0); STORE(1); STORE(2); STORE(3); STORE(4); STORE(5); STORE(6); STORE(7);
        #undef STORE
    }
    if (r < rows) xeno_int8_linear(wq + (size_t)r * cols, wsc + r, xq, xsc, xsum, rows - r, cols, y + r);
}

void xeno_int8_linear_m8row(const uint8_t *wq, const float *wsc, const float *x,
                            int M, int K, int rows, float *y) {
    int8_t *xq = (int8_t *)_mm_malloc((size_t)K, 32);
    for (int m = 0; m < M; m++) {
        float xsc; int32_t xsum;
        quant7(x + (size_t)m * K, K, xq, &xsc, &xsum);
        gemv_blocked8(wq, wsc, xq, xsc, xsum, rows, K, y + (size_t)m * rows);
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

// --- 8-bit x, 8-row register blocking ---
static void gemv_sign8(const uint8_t *wq, const float *wsc, const int8_t *xq,
                       float xsc, int rows, int cols, float *y) {
    const __m256i ones = _mm256_set1_epi16(1), flip = _mm256_set1_epi8((char)0x80);
    int r = 0;
    for (; r + 8 <= rows; r += 8) {
        const uint8_t *b = wq + (size_t)r * cols;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int c = 0; c + 32 <= cols; c += 32) {
            __m256i xs = _mm256_loadu_si256((const __m256i *)(xq + c));
            #define SSTEP(k) do { \
                __m256i w_ = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b + (size_t)(k) * cols + c)), flip); \
                a##k = _mm256_add_epi32(a##k, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w_, w_), _mm256_sign_epi8(xs, w_)), ones)); \
            } while (0)
            SSTEP(0); SSTEP(1); SSTEP(2); SSTEP(3); SSTEP(4); SSTEP(5); SSTEP(6); SSTEP(7);
            #undef SSTEP
        }
        #define SSTORE(k) y[r + k] = (float)((double)hsum256_i32(a##k) * wsc[r + k] * xsc)
        SSTORE(0); SSTORE(1); SSTORE(2); SSTORE(3); SSTORE(4); SSTORE(5); SSTORE(6); SSTORE(7);
        #undef SSTORE
    }
    if (r < rows) gemv_sign1(wq + (size_t)r * cols, wsc + r, xq, xsc, rows - r, cols, y + r);
}

void xeno_int8_linear_m8b(const uint8_t *wq, const float *wsc, const float *x,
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
        gemv_sign8(wq, wsc, xq, sc, rows, K, y + (size_t)m * rows);
    }
    _mm_free(xq);
}

// --- 8-bit x + residual weight plane (two-level weights), 4-row blocked ---
#define SIGN_ROW(wq_, b_, a_) do { \
    __m256i w_ = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)((b_) + c)), flip); \
    a_ = _mm256_add_epi32(a_, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w_, w_), _mm256_sign_epi8(xs, w_)), ones)); \
} while (0)

void xeno_int8_linear_m8r(const uint8_t *wq, const float *wsc, const uint8_t *wqr, const float *wrsc,
                         const float *x, int M, int K, int rows, float *y) {
    int8_t *xq = (int8_t *)_mm_malloc((size_t)K, 32);
    const __m256i ones = _mm256_set1_epi16(1), flip = _mm256_set1_epi8((char)0x80);
    for (int m = 0; m < M; m++) {
        const float *xr = x + (size_t)m * K;
        float mx = 0;
        for (int c = 0; c < K; c++) { float a = xr[c] < 0 ? -xr[c] : xr[c]; if (a > mx) mx = a; }
        float xsc = mx / 127.0f; if (xsc == 0) xsc = 1;
        for (int c = 0; c < K; c++) {
            int q = (int)(xr[c] / xsc + (xr[c] < 0 ? -0.5f : 0.5f));
            if (q > 127) q = 127; if (q < -127) q = -127;
            xq[c] = (int8_t)q;
        }
        float *ym = y + (size_t)m * rows;
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            const uint8_t *b0 = wq + (size_t)r * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K;
            const uint8_t *e0 = wqr + (size_t)r * K, *e1 = e0 + K, *e2 = e1 + K, *e3 = e2 + K;
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            __m256i d0 = a0, d1 = a0, d2 = a0, d3 = a0;
            for (int c = 0; c + 32 <= K; c += 32) {
                __m256i xs = _mm256_loadu_si256((const __m256i *)(xq + c));
                SIGN_ROW(wq, b0, a0); SIGN_ROW(wq, b1, a1); SIGN_ROW(wq, b2, a2); SIGN_ROW(wq, b3, a3);
                SIGN_ROW(wqr, e0, d0); SIGN_ROW(wqr, e1, d1); SIGN_ROW(wqr, e2, d2); SIGN_ROW(wqr, e3, d3);
            }
            #define OUT(k) ym[r + k] = (float)(((double)hsum256_i32(a##k) * wsc[r + k] + (double)hsum256_i32(d##k) * wrsc[r + k]) * xsc)
            OUT(0); OUT(1); OUT(2); OUT(3);
            #undef OUT
        }
        for (; r < rows; r++) {
            const uint8_t *bb = wq + (size_t)r * K, *ee = wqr + (size_t)r * K;
            __m256i a = _mm256_setzero_si256(), d = a;
            for (int c = 0; c + 32 <= K; c += 32) {
                __m256i xs = _mm256_loadu_si256((const __m256i *)(xq + c));
                SIGN_ROW(wq, bb, a); SIGN_ROW(wqr, ee, d);
            }
            ym[r] = (float)(((double)hsum256_i32(a) * wsc[r] + (double)hsum256_i32(d) * wrsc[r]) * xsc);
        }
    }
    _mm_free(xq);
}
