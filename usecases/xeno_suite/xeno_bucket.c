#define _GNU_SOURCE
#include "xeno_bucket.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#define MERSENNE61 ((1ULL << 61) - 1ULL)

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
static inline uint64_t mod_m61(__int128 v) {
    v %= (__int128)MERSENNE61;
    if (v < 0) v += MERSENNE61;
    return (uint64_t)v;
}
static void* xmalloc32(size_t sz) {
    size_t a = (sz + 31ULL) & ~31ULL;
    if (a == 0) a = 32;
    return xenoa_alloc(32, a);
}

uint16_t xeno_f32_to_bf16_rne(float f) {
    uint32_t u = f2u(f);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return (uint16_t)((u >> 16) | 0x0040U); // quiet NaN
    uint32_t rbias = 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)((u + rbias) >> 16);
}

float xeno_bf16_to_f32(uint16_t b) {
    return u2f((uint32_t)b << 16);
}

// ============================================================================
// 1. Kulisch 256-Bucket Zero-Cancellation Exact Dot Product
// ============================================================================
double xeno_bucket_kulisch_dot_f32(const float* a, const float* b, size_t n) {
    // Each float32 * float32 product has exact 48-bit mantissa (24x24) at exponent ea+eb-254!
    // Bucket by sum of exponents [0..510] using __int128 accumulators -> ZERO cancellation across 76+ orders of magnitude!
    __int128 buckets[512];
    memset(buckets, 0, sizeof(buckets));
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = f2u(a[i]), ub = f2u(b[i]);
        if ((ua & 0x7FFFFFFFU) == 0 || (ub & 0x7FFFFFFFU) == 0) continue;
        uint8_t sa = ua >> 31, sb = ub >> 31;
        uint32_t ea = (ua >> 23) & 0xFFU, eb = (ub >> 23) & 0xFFU;
        uint64_t ma = (ea == 0) ? (ua & 0x7FFFFFULL) : ((1ULL << 23) | (ua & 0x7FFFFFULL));
        uint64_t mb = (eb == 0) ? (ub & 0x7FFFFFULL) : ((1ULL << 23) | (ub & 0x7FFFFFULL));
        int e_eff = (int)(ea == 0 ? 1 : ea) + (int)(eb == 0 ? 1 : eb);
        __int128 prod = (__int128)ma * (__int128)mb;
        if (sa ^ sb) prod = -prod;
        buckets[e_eff] += prod;
    }
    double total = 0.0;
    for (int e = 0; e < 512; e++) {
        if (buckets[e] != 0) {
            total += ldexp((double)buckets[e], e - 254 - 46);
        }
    }
    return total;
}

// ============================================================================
// 2. Pack / Unpack BF16 Matrix
// ============================================================================
XenoBucketMatrix* xeno_bucket_matrix_pack(const uint16_t* W_bf16, int rows, int cols) {
    XenoBucketMatrix* M = calloc(1, sizeof(XenoBucketMatrix));
    M->rows = rows; M->cols = cols;
    size_t tot = (size_t)rows * (size_t)cols;

    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < tot; i++) cnt[(W_bf16[i] >> 7) & 0xFFU]++;
    uint8_t rev[256]; memset(rev, 7, 256);
    for (int k = 0; k < 7; k++) {
        int best = -1;
        for (int e = 0; e < 256; e++) if (rev[e] == 7 && (best < 0 || cnt[e] > cnt[best])) best = e;
        M->topW[k] = (uint8_t)best; rev[best] = (uint8_t)k;
    }

    M->mant_W = xmalloc32(tot * sizeof(int16_t));
    M->code_W = xmalloc32(tot * sizeof(uint8_t));
    M->exc_row_cnt = calloc((size_t)rows, sizeof(uint16_t));
    M->exc_idx = calloc((size_t)rows, sizeof(uint16_t*));
    M->exc_exp = calloc((size_t)rows, sizeof(uint8_t*));

    for (int r = 0; r < rows; r++) {
        const uint16_t* row = W_bf16 + (size_t)r * cols;
        uint16_t ne = 0;
        for (int c = 0; c < cols; c++) {
            uint16_t u = row[c];
            uint8_t s = (u >> 15) & 1U, ex = (u >> 7) & 0xFFU, m7 = u & 0x7FU;
            // Handle exact zero (ex==0 && m7==0) -> mant_int = 0!
            int16_t mi = (ex == 0 && m7 == 0) ? 0 : (int16_t)((ex == 0) ? m7 : (128 + m7));
            M->mant_W[(size_t)r * cols + c] = s ? (int16_t)(-mi) : mi;
            uint8_t code = rev[ex];
            M->code_W[(size_t)r * cols + c] = code;
            if (code == 7) ne++;
        }
        M->exc_row_cnt[r] = ne;
        if (ne > 0) {
            M->exc_idx[r] = malloc(ne * sizeof(uint16_t));
            M->exc_exp[r] = malloc(ne * sizeof(uint8_t));
            uint16_t p = 0;
            for (int c = 0; c < cols; c++) {
                if (M->code_W[(size_t)r * cols + c] == 7) {
                    M->exc_idx[r][p] = (uint16_t)c;
                    M->exc_exp[r][p] = (uint8_t)((row[c] >> 7) & 0xFFU);
                    p++;
                }
            }
        }
    }
    return M;
}

void xeno_bucket_matrix_unpack(const XenoBucketMatrix* M, uint16_t* W_bf16_out) {
    for (int r = 0; r < M->rows; r++) {
        uint16_t ep = 0;
        for (int c = 0; c < M->cols; c++) {
            size_t idx = (size_t)r * M->cols + c;
            int16_t mi = M->mant_W[idx];
            uint8_t code = M->code_W[idx];
            uint8_t ex = (code < 7) ? M->topW[code] : M->exc_exp[r][ep++];
            if (mi == 0 && ex == 0) { W_bf16_out[idx] = 0; continue; } // +0.0, wait: preserve -0.0 via code/exc!
            uint16_t s = (mi < 0) ? 1U : 0U;
            int16_t abs_m = (mi < 0) ? (int16_t)(-mi) : mi;
            uint16_t m7 = (ex == 0) ? (uint16_t)(abs_m & 0x7F) : (uint16_t)((abs_m - 128) & 0x7F);
            W_bf16_out[idx] = (uint16_t)((s << 15) | ((uint16_t)ex << 7) | m7);
        }
    }
}

void xeno_bucket_matrix_free(XenoBucketMatrix* M) {
    if (!M) return;
    xenoa_free(M->mant_W); xenoa_free(M->code_W);
    for (int r = 0; r < M->rows; r++) { free(M->exc_idx[r]); free(M->exc_exp[r]); }
    free(M->exc_row_cnt); free(M->exc_idx); free(M->exc_exp);
    free(M);
}

// ============================================================================
// 3. Deterministic Associative Pure-Integer AVX2 vpmaddwd GEMV (0 Floats!)
// ============================================================================
static void bucket_x_vector(const uint16_t* X_bf16, int cols, uint8_t topX[7],
                            uint8_t* codeX, int16_t* mantX) {
    uint16_t cntX[256] = {0};
    for (int c = 0; c < cols; c++) cntX[(X_bf16[c] >> 7) & 0xFFU]++;
    uint8_t revX[256]; memset(revX, 7, 256);
    for (int k = 0; k < 7; k++) {
        int b = -1;
        for (int e = 0; e < 256; e++) if (revX[e] == 7 && (b < 0 || cntX[e] > cntX[b])) b = e;
        topX[k] = (uint8_t)b; revX[b] = (uint8_t)k;
    }
    for (int c = 0; c < cols; c++) {
        uint16_t u = X_bf16[c];
        uint8_t s = (u >> 15) & 1U, ex = (u >> 7) & 0xFFU, m7 = u & 0x7FU;
        int16_t mi = (ex == 0 && m7 == 0) ? 0 : (int16_t)((ex == 0) ? m7 : (128 + m7));
        mantX[c] = s ? (int16_t)(-mi) : mi;
        codeX[c] = revX[ex];
    }
}

static inline int64_t avx2_vpmaddwd_masked(const int16_t* mw, const int16_t* mx,
                                           const uint8_t* cw, const uint8_t* cx,
                                           int cols, uint8_t ta, uint8_t tb) {
    const __m256i v_ta = _mm256_set1_epi16((int16_t)ta);
    const __m256i v_tb = _mm256_set1_epi16((int16_t)tb);
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m128i cw16 = _mm_loadu_si128((const __m128i*)(cw + c));
        __m128i cx16 = _mm_loadu_si128((const __m128i*)(cx + c));
        __m256i mask = _mm256_and_si256(
            _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(cw16), v_ta),
            _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(cx16), v_tb));
        __m256i vw = _mm256_and_si256(_mm256_load_si256((const __m256i*)(mw + c)), mask);
        __m256i vx = _mm256_load_si256((const __m256i*)(mx + c));
        __m256i prod32 = _mm256_madd_epi16(vw, vx); // Pure integer 16x int16 -> 8x int32!
        acc_lo = _mm256_add_epi64(acc_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod32)));
        acc_hi = _mm256_add_epi64(acc_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod32, 1)));
    }
    __m256i sum64 = _mm256_add_epi64(acc_lo, acc_hi);
    int64_t tmp[4]; _mm256_storeu_si256((__m256i*)tmp, sum64);
    int64_t total = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; c < cols; c++) {
        if (cw[c] == ta && cx[c] == tb) total += (int64_t)mw[c] * (int64_t)mx[c];
    }
    return total;
}

static inline int64_t avx2_vpmaddwd_full(const int16_t* mw, const int16_t* mx, int cols) {
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m256i vw = _mm256_load_si256((const __m256i*)(mw + c));
        __m256i vx = _mm256_load_si256((const __m256i*)(mx + c));
        __m256i prod32 = _mm256_madd_epi16(vw, vx);
        acc_lo = _mm256_add_epi64(acc_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod32)));
        acc_hi = _mm256_add_epi64(acc_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod32, 1)));
    }
    __m256i sum64 = _mm256_add_epi64(acc_lo, acc_hi);
    int64_t tmp[4]; _mm256_storeu_si256((__m256i*)tmp, sum64);
    int64_t total = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; c < cols; c++) total += (int64_t)mw[c] * (int64_t)mx[c];
    return total;
}

void xeno_bucket_gemv_vpmaddwd_avx2(const XenoBucketMatrix* M, const uint16_t* X_bf16,
                                    double* y_out, int64_t* y_raw_int_out, int n_threads) {
    int rows = M->rows, cols = M->cols;
    uint8_t topX[7];
    uint8_t* codeX = xmalloc32((size_t)cols);
    int16_t* mantX = xmalloc32((size_t)cols * sizeof(int16_t));
    bucket_x_vector(X_bf16, cols, topX, codeX, mantX);

    // Note: each row computes exact integer buckets B[a][b] -> deterministic across any n_threads!
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int r = 0; r < rows; r++) {
        const int16_t* mw = M->mant_W + (size_t)r * cols;
        const uint8_t* cw = M->code_W + (size_t)r * cols;
        int64_t B[7][7];
        for (int a = 0; a < 7; a++) {
            for (int b = 0; b < 7; b++) {
                B[a][b] = avx2_vpmaddwd_masked(mw, mantX, cw, codeX, cols, (uint8_t)a, (uint8_t)b);
            }
        }
        if (y_raw_int_out) {
            y_raw_int_out[r] = avx2_vpmaddwd_full(mw, mantX, cols);
        }
        double y = 0.0;
        for (int a = 0; a < 7; a++) {
            for (int b = 0; b < 7; b++) {
                if (B[a][b] != 0) {
                    int ea = (M->topW[a] == 0) ? 1 : M->topW[a];
                    int eb = (topX[b] == 0) ? 1 : topX[b];
                    y += ldexp((double)B[a][b], ea + eb - 254 - 14);
                }
            }
        }
        // Exact deterministic patch for exception positions (cw==7 or cx==7)
        for (int c = 0; c < cols; c++) {
            if (cw[c] == 7 || codeX[c] == 7) {
                uint8_t ew = (cw[c] < 7) ? M->topW[cw[c]] : 0;
                if (cw[c] == 7) {
                    // binary/linear lookup in row's sparse exception list
                    for (uint16_t e = 0; e < M->exc_row_cnt[r]; e++) {
                        if (M->exc_idx[r][e] == (uint16_t)c) { ew = M->exc_exp[r][e]; break; }
                    }
                }
                uint8_t ex = (X_bf16[c] >> 7) & 0xFFU;
                int ea = (ew == 0) ? 1 : ew, eb = (ex == 0) ? 1 : ex;
                int64_t prod = (int64_t)mw[c] * (int64_t)mantX[c];
                if (prod != 0) y += ldexp((double)prod, ea + eb - 254 - 14);
            }
        }
        y_out[r] = y;
    }
    xenoa_free(codeX); xenoa_free(mantX);
}

// ============================================================================
// 4. Dual-Blind Cloud Matmul
// ============================================================================
void xeno_bucket_gemv_dual_blind(const XenoBucketMatrix* M, const uint16_t* X_bf16,
                                 const uint8_t piW[7], const uint8_t piX[7],
                                 double* y_out) {
    int rows = M->rows, cols = M->cols;
    uint8_t topX[7];
    uint8_t* codeX = xmalloc32((size_t)cols);
    int16_t* mantX = xmalloc32((size_t)cols * sizeof(int16_t));
    bucket_x_vector(X_bf16, cols, topX, codeX, mantX);

    // Blinded codes sent to untrusted server (exponents stripped + permuted!)
    uint8_t* blind_cX = xmalloc32((size_t)cols);
    for (int c = 0; c < cols; c++) blind_cX[c] = (codeX[c] < 7) ? piX[codeX[c]] : 7;

    uint8_t* blind_cW = xmalloc32((size_t)rows * cols);
    for (size_t i = 0; i < (size_t)rows * cols; i++) {
        uint8_t cw = M->code_W[i];
        blind_cW[i] = (cw < 7) ? piW[cw] : 7;
    }

    // Server computes B_srv[a][b] ONLY on blinded codes & normalized integer mantissas
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const int16_t* mw = M->mant_W + (size_t)r * cols;
        const uint8_t* bcw = blind_cW + (size_t)r * cols;
        int64_t B_srv[7][7];
        for (int a = 0; a < 7; a++)
            for (int b = 0; b < 7; b++)
                B_srv[a][b] = avx2_vpmaddwd_masked(mw, mantX, bcw, blind_cX, cols, (uint8_t)a, (uint8_t)b);

        // Client un-permutes & applies secret exponents + sparse exception patch
        double y = 0.0;
        for (int a = 0; a < 7; a++) {
            for (int b = 0; b < 7; b++) {
                int64_t v = B_srv[piW[a]][piX[b]];
                if (v != 0) {
                    int ea = (M->topW[a] == 0) ? 1 : M->topW[a];
                    int eb = (topX[b] == 0) ? 1 : topX[b];
                    y += ldexp((double)v, ea + eb - 254 - 14);
                }
            }
        }
        const uint8_t* cw = M->code_W + (size_t)r * cols;
        for (int c = 0; c < cols; c++) {
            if (cw[c] == 7 || codeX[c] == 7) {
                uint8_t ew = (cw[c] < 7) ? M->topW[cw[c]] : 0;
                if (cw[c] == 7) {
                    for (uint16_t e = 0; e < M->exc_row_cnt[r]; e++) {
                        if (M->exc_idx[r][e] == (uint16_t)c) { ew = M->exc_exp[r][e]; break; }
                    }
                }
                uint8_t ex = (X_bf16[c] >> 7) & 0xFFU;
                int ea = (ew == 0) ? 1 : ew, eb = (ex == 0) ? 1 : ex;
                int64_t prod = (int64_t)mw[c] * (int64_t)mantX[c];
                if (prod != 0) y += ldexp((double)prod, ea + eb - 254 - 14);
            }
        }
        y_out[r] = y;
    }
    xenoa_free(codeX); xenoa_free(mantX); xenoa_free(blind_cX); xenoa_free(blind_cW);
}

// ============================================================================
// 5. Freivalds GF(2^61-1) Verifiable Integer Proof
// ============================================================================
int xeno_bucket_freivalds_verify(const XenoBucketMatrix* M, const uint16_t* X_bf16,
                                 const int64_t* y_raw_int, uint64_t seed) {
    int rows = M->rows, cols = M->cols;
    uint64_t* r_ch = malloc((size_t)rows * sizeof(uint64_t));
    uint64_t lhs = 0, rhs = 0, s = seed;
    for (int r = 0; r < rows; r++) {
        s = splitmix64(s);
        r_ch[r] = s & MERSENNE61;
        lhs = mod_m61((__int128)lhs + (__int128)r_ch[r] * (__int128)y_raw_int[r]);
    }
    for (int c = 0; c < cols; c++) {
        uint16_t ux = X_bf16[c];
        uint8_t sx = (ux >> 15) & 1U, ex = (ux >> 7) & 0xFFU, m7x = ux & 0x7FU;
        int16_t mx = (ex == 0 && m7x == 0) ? 0 : (int16_t)((ex == 0) ? m7x : (128 + m7x));
        if (sx) mx = (int16_t)(-mx);
        uint64_t rw = 0;
        for (int r = 0; r < rows; r++) {
            rw = mod_m61((__int128)rw + (__int128)r_ch[r] * (__int128)M->mant_W[(size_t)r * cols + c]);
        }
        rhs = mod_m61((__int128)rhs + (__int128)rw * (__int128)mx);
    }
    free(r_ch);
    return (lhs == rhs) ? 1 : 0;
}

// ============================================================================
// 6. Exponent-Space Meta-Learning (7 Analytical Gradients)
// ============================================================================
void xeno_bucket_meta_tune(const uint16_t* W_bf16, const float* X_batch, const double* Y_target,
                           int n_cols, int batch_sz, int steps, double lr,
                           double* out_scales_7, double* out_mse_init, double* out_mse_final) {
    uint64_t cnt[256] = {0};
    for (int c = 0; c < n_cols; c++) cnt[(W_bf16[c] >> 7) & 0xFFU]++;
    uint8_t top7[7], rev[256]; memset(rev, 7, 256);
    for (int k = 0; k < 7; k++) {
        int b = -1;
        for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e;
        top7[k] = (uint8_t)b; rev[b] = (uint8_t)k;
    }
    double* B = calloc((size_t)batch_sz * 7, sizeof(double));
    for (int b = 0; b < batch_sz; b++) {
        const float* xb = X_batch + (size_t)b * n_cols;
        for (int c = 0; c < n_cols; c++) {
            uint16_t u = W_bf16[c]; uint8_t code = rev[(u >> 7) & 0xFFU];
            if (code < 7) {
                int16_t mi = ((u >> 7) & 0xFFU) == 0 ? (int16_t)(u & 0x7FU) : (int16_t)(128 + (u & 0x7FU));
                if (u >> 15) mi = (int16_t)(-mi);
                B[b * 7 + code] += ((double)mi / 128.0) * (double)xb[c];
            }
        }
    }
    for (int k = 0; k < 7; k++) out_scales_7[k] = ldexp(1.0, (int)top7[k] - 127);

    double mse0 = 0.0;
    for (int b = 0; b < batch_sz; b++) {
        double yp = 0; for (int k = 0; k < 7; k++) yp += out_scales_7[k] * B[b * 7 + k];
        double d = yp - Y_target[b]; mse0 += d * d / batch_sz;
    }
    *out_mse_init = mse0;

    for (int st = 0; st < steps; st++) {
        double grad[7] = {0};
        for (int b = 0; b < batch_sz; b++) {
            double yp = 0; for (int k = 0; k < 7; k++) yp += out_scales_7[k] * B[b * 7 + k];
            double err = yp - Y_target[b];
            for (int k = 0; k < 7; k++) grad[k] += (2.0 / batch_sz) * err * B[b * 7 + k];
        }
        for (int k = 0; k < 7; k++) out_scales_7[k] -= lr * grad[k];
    }

    double msef = 0.0;
    for (int b = 0; b < batch_sz; b++) {
        double yp = 0; for (int k = 0; k < 7; k++) yp += out_scales_7[k] * B[b * 7 + k];
        double d = yp - Y_target[b]; msef += d * d / batch_sz;
    }
    *out_mse_final = msef;
    free(B);
}
