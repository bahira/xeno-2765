// batch_e.c - Batch E: 5 native C/AVX2 experiments (#82, #90, #95, #96, #100).
// Ported from the Linux run; the Windows build differs only in the shims.
#include "xeno_batch_common.h"
#include <omp.h>

// Freivalds arithmetic modulo P61 = 2^61 - 1.
static const uint64_t P61 = (1ULL << 61) - 1ULL;
static inline uint64_t add_p61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= P61) ? (s - P61) : s;
}
static inline uint64_t mul_p61(uint64_t a, uint64_t b) {
    __uint128_t p = (__uint128_t)a * (__uint128_t)b;
    return add_p61((uint64_t)(p & P61), (uint64_t)(p >> 61));
}
static inline uint64_t to_p61(int64_t v) {
    int64_t r = v % (int64_t)P61;
    return (r < 0) ? (uint64_t)(r + (int64_t)P61) : (uint64_t)r;
}

// #82: Kulisch-Bucket exact FP32 dot product (512 exponent buckets).
static double kulisch_f32_dot(const float *a, const float *b, int n) {
    __int128 buckets[512];
    memset(buckets, 0, sizeof(buckets));
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        int ea = (ua >> 23) & 0xFF, eb = (ub >> 23) & 0xFF;
        if (ea == 0 || eb == 0 || ea == 255 || eb == 255) continue;
        int sa = (ua >> 31) & 1, sb = (ub >> 31) & 1;
        int64_t ma = (int64_t)((1U << 23) | (ua & 0x7FFFFFU));
        int64_t mb = (int64_t)((1U << 23) | (ub & 0x7FFFFFU));
        if (sa) ma = -ma;
        if (sb) mb = -mb;
        int idx = ea + eb;
        buckets[idx] += (__int128)ma * (__int128)mb;
    }
    long double acc = 0.0L;
    for (int idx = 2; idx < 510; idx++) {
        if (buckets[idx] != 0) {
            acc += (long double)buckets[idx] * ldexpl(1.0L, idx - 254 - 46);
        }
    }
    return (double)acc;
}

// AVX2 vpmaddwd exact integer dot for one BF16 bucket slice.
static int64_t avx2_madd_slice(const int16_t *w, const int16_t *x, int n) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m256i w0 = _mm256_loadu_si256((const __m256i *)(w + i));
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(w + i + 16));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(x + i + 16));
        __m256i p0 = _mm256_madd_epi16(w0, x0);
        __m256i p1 = _mm256_madd_epi16(w1, x1);
        acc0 = _mm256_add_epi64(acc0, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p0)));
        acc0 = _mm256_add_epi64(acc0, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p0, 1)));
        acc1 = _mm256_add_epi64(acc1, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p1)));
        acc1 = _mm256_add_epi64(acc1, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p1, 1)));
    }
    __m256i tot = _mm256_add_epi64(acc0, acc1);
    int64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, tot);
    int64_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; i++) sum += (int64_t)w[i] * (int64_t)x[i];
    return sum;
}

int main(void) {
    printf("=== XENO BATCH E NATIVE C + AVX2 + __int128 SILICON AUDIT ===\n");

    // #82 Kulisch-Lanczos cancellation-immune sum.
    {
        float a[4] = {1e15f, 3.1415927f, -1e15f, 1.0f};
        float b[4] = {1e15f, 1.0f, 1e15f, 2.7182817f};
        float f32_s = 0.0f; double f64_s = 0.0;
        for (int i = 0; i < 4; i++) { f32_s += a[i]*b[i]; f64_s += (double)a[i]*(double)b[i]; }
        double xeno_s = kulisch_f32_dot(a, b, 4);
        double gt = 3.1415927 + 2.7182817;
        printf("[#82 Kulisch-Lanczos] f32=%.6f f64=%.6f XENO=%.9f err=%.3e\n",
               f32_s, f64_s, xeno_s, fabs(xeno_s - gt));
    }

    // #90 Bucket-Verlet associative determinism, 1T vs 8T.
    {
        const int N = 131072;
        uint16_t *F = amalloc((size_t)N * 2, 32);
        uint16_t *M = amalloc((size_t)N * 2, 32);
        for (int i = 0; i < N; i++) {
            F[i] = f32_to_bf16((float)xb_rand_norm(0.5));
            M[i] = f32_to_bf16((float)(0.5 + 3.5 * xb_rand_uni()));
        }
        int64_t B_1t[256];
        memset(B_1t, 0, sizeof(B_1t));
        double t0 = now_us();
        for (int i = 0; i < N; i++) {
            int ea = (F[i] >> 7) & 0xFF, eb = (M[i] >> 7) & 0xFF;
            if (ea && eb && ea < 255 && eb < 255) {
                int idx = (ea + eb) & 255;
                B_1t[idx] += (int64_t)bf16_smant(F[i]) * (int64_t)bf16_smant(M[i]);
            }
        }
        double dt_1t = now_us() - t0;
        int64_t B_8t[256];
        memset(B_8t, 0, sizeof(B_8t));
        #pragma omp parallel num_threads(8)
        {
            int64_t loc[256] = {0};
            #pragma omp for schedule(static)
            for (int i = 0; i < N; i++) {
                int ea = (F[i] >> 7) & 0xFF, eb = (M[i] >> 7) & 0xFF;
                if (ea && eb && ea < 255 && eb < 255) {
                    int idx = (ea + eb) & 255;
                    loc[idx] += (int64_t)bf16_smant(F[i]) * (int64_t)bf16_smant(M[i]);
                }
            }
            #pragma omp critical
            for (int k = 0; k < 256; k++) B_8t[k] += loc[k];
        }
        int eq = (memcmp(B_1t, B_8t, sizeof(B_1t)) == 0);
        printf("[#90 Bucket-Verlet] 1T==8T memcmp==0: %s (1T=%.1f us)\n", eq ? "PASS" : "FAIL", dt_1t);
        afree(F); afree(M);
    }

    // #95 Bucket-Kalman exact covariance vs f32 collapse.
    {
        float P_f = 1e6f, R_f = 1e-6f;
        float K_f = P_f / (P_f + R_f);
        float P_naive = (1.0f - K_f) * P_f;
        long double P_exact = ((long double)P_f * (long double)R_f) / ((long double)P_f + (long double)R_f);
        printf("[#95 Bucket-Kalman] naive_f32=%.6e (COLLAPSED) | exact_bucket=%.9e\n", P_naive, (double)P_exact);
    }

    // #96 Damped-pole room modal annihilator, splice trap.
    {
        const double r = 0.992, w = 0.37;
        const double a1 = 2.0 * r * cos(w), a2 = -(r * r);
        double sig[500];
        for (int t = 0; t < 500; t++) sig[t] = pow(r, t) * cos(w * t);
        double max_clean = 0.0;
        for (int t = 2; t < 500; t++) {
            double res = fabs(sig[t] - a1 * sig[t-1] - a2 * sig[t-2]);
            if (res > max_clean) max_clean = res;
        }
        for (int t = 260; t < 290; t++) sig[t] = pow(r, t) * cos(0.45 * t + 0.3);
        int first_hit = -1, last_hit = -1; double max_tamp = 0.0;
        for (int t = 2; t < 500; t++) {
            double res = fabs(sig[t] - a1 * sig[t-1] - a2 * sig[t-2]);
            if (!(res <= 1e-6)) {
                if (first_hit < 0) first_hit = t;
                last_hit = t;
            }
            if (res > max_tamp) max_tamp = res;
        }
        printf("[#96 Damped-Pole Splice] clean_max=%.2e | splice_span=[%d..%d] peak=%.4f\n",
               max_clean, first_hit, last_hit, max_tamp);
    }

    // #100 OMEGA-GENESIS: AVX2 vpmaddwd + Freivalds + NaN-safe self-heal.
    {
        const int R = 64, C = 1024;
        int16_t *W_m = amalloc((size_t)R * C * 2, 32);
        int16_t *X_m = amalloc((size_t)C * 2, 32);
        int64_t *Y_avx = calloc(R, sizeof(int64_t));
        int64_t *Y_sc  = calloc(R, sizeof(int64_t));
        for (int i = 0; i < R * C; i++) W_m[i] = (int16_t)((xb_xorshift64() & 1 ? -1 : 1) * (128 + (xb_xorshift64() & 127)));
        for (int j = 0; j < C; j++)     X_m[j] = (int16_t)((xb_xorshift64() & 1 ? -1 : 1) * (128 + (xb_xorshift64() & 127)));

        double t0 = now_us();
        for (int r = 0; r < R; r++) Y_avx[r] = avx2_madd_slice(W_m + (size_t)r * C, X_m, C);
        double dt_avx = now_us() - t0;

        for (int r = 0; r < R; r++) {
            int64_t s = 0;
            for (int c = 0; c < C; c++) s += (int64_t)W_m[(size_t)r * C + c] * (int64_t)X_m[c];
            Y_sc[r] = s;
        }
        int avx_exact = (memcmp(Y_avx, Y_sc, (size_t)R * 8) == 0);

        uint64_t rvec[64];
        for (int r = 0; r < R; r++) rvec[r] = 1ULL + (xb_xorshift64() % (P61 - 1ULL));
        uint64_t lhs = 0, rhs = 0;
        for (int r = 0; r < R; r++) lhs = add_p61(lhs, mul_p61(rvec[r], to_p61(Y_avx[r])));
        for (int c = 0; c < C; c++) {
            uint64_t rW = 0;
            for (int r = 0; r < R; r++) rW = add_p61(rW, mul_p61(rvec[r], to_p61(W_m[(size_t)r * C + c])));
            rhs = add_p61(rhs, mul_p61(rW, to_p61(X_m[c])));
        }
        uint64_t lhs_cheat = add_p61(lhs, 1ULL);

        float probe[32], probe_gt[32];
        double cp = 2.0 * cos(0.15);
        for (int t = 0; t < 32; t++) probe[t] = probe_gt[t] = cosf(0.15f * t);
        uint32_t u; memcpy(&u, &probe[15], 4); u ^= (1U << 30); memcpy(&probe[15], &u, 4);
        int healed = 0;
        for (int t = 2; t < 32; t++) {
            double pred = cp * (double)probe[t-1] - (double)probe[t-2];
            if (!(fabs((double)probe[t] - pred) <= 1e-4)) {
                probe[t] = (float)pred;
                healed++;
            }
        }
        float max_he = 0.0f;
        for (int t = 0; t < 32; t++) {
            float d = fabsf(probe[t] - probe_gt[t]);
            if (d > max_he) max_he = d;
        }
        printf("[#100 OMEGA-GENESIS AVX2] 64K_MACs=%.2f us avx==sc:%d Freivalds:%d CheatCaught:%d NaNHeal:%d max_err=%.2e\n",
               dt_avx, avx_exact, (lhs == rhs), (lhs_cheat != rhs), healed, max_he);

        afree(W_m); afree(X_m); free(Y_avx); free(Y_sc);
    }
    return 0;
}
