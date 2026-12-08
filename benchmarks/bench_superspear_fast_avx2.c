// Fused AVX2+FMA benchmark for 8 superspear .fast kernels + branchless pw-linear K=8 SiLU.
//
// Formulas copied verbatim from superspear/packages/spear-kernels/index.cjs (.fast slots)
// and benchmarked against scalar libm references on N = 4M (16 MiB, > L3) samples ~ N(0, 1.5).
//
// Build: gcc -O3 -mavx2 -mfma -Wall -Wextra benchmarks/bench_superspear_fast_avx2.c -o benchmarks/bench_superspear_fast_avx2.exe -lm

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define N (1 << 22)
#define REPS 5

static double now_sec(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

/* ---------- 1. SiLU ---------- */
static void silu_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}
static void silu_fast_avx2(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.016356f), b = _mm256_set1_ps(0.1584897965f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        _mm256_store_ps(y + i, _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 1.016356f * (x[i] > 0.0f ? x[i] : 0.0f) - 0.1584897965f;
}

/* ---------- 1b. SiLU pw-linear K=8 (knots -4..+4, step 1, linear tail x>4) ---------- */
static float g_pw_w[9];
static void silu_pw8_init(void) {
    for (int k = 0; k < 9; k++) {
        float xk = (float)(k - 4);
        g_pw_w[k] = xk / (1.0f + expf(-xk));
    }
}
static void silu_pw8_avx2(const float *x, float *y, int n) {
    const __m256 z = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 four = _mm256_set1_ps(4.0f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    __m256 w[9], kn[9];
    for (int k = 0; k < 9; k++) {
        w[k] = _mm256_set1_ps(g_pw_w[k]);
        kn[k] = _mm256_set1_ps((float)(k - 4));
    }
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        __m256 vc = _mm256_min_ps(four, _mm256_max_ps(_mm256_set1_ps(-4.0f), v));
        __m256 acc = _mm256_max_ps(z, _mm256_sub_ps(v, four)); /* slope=1 tail for x>4 */
        for (int k = 0; k < 9; k++) {
            __m256 d = _mm256_andnot_ps(signmask, _mm256_sub_ps(vc, kn[k]));
            __m256 hat = _mm256_max_ps(z, _mm256_sub_ps(one, d));
            acc = _mm256_fmadd_ps(w[k], hat, acc);
        }
        _mm256_store_ps(y + i, acc);
    }
    for (; i < n; i++) {
        float v = x[i];
        float vc = v < -4.0f ? -4.0f : (v > 4.0f ? 4.0f : v);
        float acc = v > 4.0f ? (v - 4.0f) : 0.0f;
        for (int k = 0; k < 9; k++) {
            float hat = 1.0f - fabsf(vc - (float)(k - 4));
            if (hat > 0.0f) acc += g_pw_w[k] * hat;
        }
        y[i] = acc;
    }
}

/* ---------- 2. GELU ---------- */
static void gelu_exact(const float *x, float *y, int n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int i = 0; i < n; i++) y[i] = 0.5f * x[i] * (1.0f + erff(x[i] * inv_sqrt2));
}
static void gelu_fast_avx2(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.010719f), b = _mm256_set1_ps(0.057684f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        _mm256_store_ps(y + i, _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 1.010719f * (x[i] > 0.0f ? x[i] : 0.0f) - 0.057684f;
}

/* ---------- 3. Sigmoid ---------- */
static void sigmoid_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 1.0f / (1.0f + expf(-x[i]));
}
static void sigmoid_fast_avx2(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(0.605014f);
    const __m256 c = _mm256_set1_ps(1.24384f);
    const __m256 h = _mm256_set1_ps(0.5f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        __m256 ax = _mm256_andnot_ps(signmask, v);
        __m256 q = _mm256_div_ps(v, _mm256_add_ps(c, ax));
        _mm256_store_ps(y + i, _mm256_fmadd_ps(a, q, h));
    }
    for (; i < n; i++) y[i] = 0.605014f * (x[i] / (1.24384f + fabsf(x[i]))) + 0.5f;
}

/* ---------- 4. Softplus ---------- */
static void softplus_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = logf(1.0f + expf(x[i]));
}
static void softplus_fast_avx2(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(0.940496f), b = _mm256_set1_ps(0.259938f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        _mm256_store_ps(y + i, _mm256_fmadd_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 0.940496f * (x[i] > 0.0f ? x[i] : 0.0f) + 0.259938f;
}

/* ---------- 5. Mish ---------- */
static void mish_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] * tanhf(logf(1.0f + expf(x[i])));
}
static void mish_fast_avx2(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.030038f), b = _mm256_set1_ps(0.137209f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        _mm256_store_ps(y + i, _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 1.030038f * (x[i] > 0.0f ? x[i] : 0.0f) - 0.137209f;
}

/* ---------- 6. Tanh_sat ---------- */
static void tanh_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = tanhf(x[i]);
}
static void tanh_fast_avx2(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.007047f), b = _mm256_set1_ps(0.067587f);
    const __m256 lo = _mm256_set1_ps(-0.808092f), hi = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        __m256 cl = _mm256_max_ps(lo, _mm256_min_ps(v, hi));
        _mm256_store_ps(y + i, _mm256_fmsub_ps(a, cl, b));
    }
    for (; i < n; i++) {
        float cl = x[i] < -0.808092f ? -0.808092f : (x[i] > 1.0f ? 1.0f : x[i]);
        y[i] = 1.007047f * cl - 0.067587f;
    }
}

/* ---------- 7. Temperature Softmax ---------- */
static void tsoftmax_exact(const float *da, const float *t_arr, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = 1.0f / (1.0f + expf(-da[i] / t_arr[i]));
}
static void tsoftmax_fast_avx2(const float *da, const float *t_arr, float *y, int n) {
    const __m256 a = _mm256_set1_ps(0.556217f), b = _mm256_set1_ps(0.499371f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_load_ps(da + i);
        __m256 t = _mm256_load_ps(t_arr + i);
        __m256 av = _mm256_andnot_ps(signmask, v);
        __m256 q = _mm256_div_ps(v, _mm256_add_ps(t, av));
        _mm256_store_ps(y + i, _mm256_fmadd_ps(a, q, b));
    }
    for (; i < n; i++) y[i] = 0.556217f * (da[i] / (t_arr[i] + fabsf(da[i]))) + 0.499371f;
}

/* ---------- 8. LogSumExp2 ---------- */
static void lse2_exact(const float *a, const float *b, float *y, int n) {
    for (int i = 0; i < n; i++) {
        float m = a[i] > b[i] ? a[i] : b[i];
        y[i] = m + logf(expf(a[i] - m) + expf(b[i] - m));
    }
}
static void lse2_fast_avx2(const float *a, const float *b, float *y, int n) {
    const __m256 k = _mm256_set1_ps(0.968206f), c = _mm256_set1_ps(0.199848f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_load_ps(a + i);
        __m256 vb = _mm256_load_ps(b + i);
        __m256 m = _mm256_max_ps(va, vb);
        _mm256_store_ps(y + i, _mm256_fmadd_ps(k, m, c));
    }
    for (; i < n; i++) {
        float m = a[i] > b[i] ? a[i] : b[i];
        y[i] = 0.968206f * m + 0.199848f;
    }
}

typedef void (*fn1_t)(const float *, float *, int);
typedef void (*fn2_t)(const float *, const float *, float *, int);

static void run1(const char *name, fn1_t exact, fn1_t fast, const float *x, float *ye, float *yf) {
    double best_e = 1e9, best_f = 1e9;
    exact(x, ye, N);
    fast(x, yf, N);
    for (int r = 0; r < REPS; r++) {
        double t0 = now_sec(); exact(x, ye, N); double dt = now_sec() - t0;
        if (dt < best_e) best_e = dt;
        t0 = now_sec(); fast(x, yf, N); dt = now_sec() - t0;
        if (dt < best_f) best_f = dt;
    }
    double sq = 0.0; float maxe = 0.0f;
    for (int i = 0; i < N; i++) {
        float d = fabsf(yf[i] - ye[i]);
        sq += (double)d * (double)d;
        if (d > maxe) maxe = d;
    }
    printf("%-20s | exact %6.2f ns/el | fast %5.2f ns/el | speedup %6.2fx | RMSE %.3e | maxErr %.3e\n",
           name, best_e * 1e9 / N, best_f * 1e9 / N, best_e / best_f, sqrt(sq / N), maxe);
    fflush(stdout);
}

static void run2(const char *name, fn2_t exact, fn2_t fast, const float *a, const float *b, float *ye, float *yf) {
    double best_e = 1e9, best_f = 1e9;
    exact(a, b, ye, N);
    fast(a, b, yf, N);
    for (int r = 0; r < REPS; r++) {
        double t0 = now_sec(); exact(a, b, ye, N); double dt = now_sec() - t0;
        if (dt < best_e) best_e = dt;
        t0 = now_sec(); fast(a, b, yf, N); dt = now_sec() - t0;
        if (dt < best_f) best_f = dt;
    }
    double sq = 0.0; float maxe = 0.0f;
    for (int i = 0; i < N; i++) {
        float d = fabsf(yf[i] - ye[i]);
        sq += (double)d * (double)d;
        if (d > maxe) maxe = d;
    }
    printf("%-20s | exact %6.2f ns/el | fast %5.2f ns/el | speedup %6.2fx | RMSE %.3e | maxErr %.3e\n",
           name, best_e * 1e9 / N, best_f * 1e9 / N, best_e / best_f, sqrt(sq / N), maxe);
    fflush(stdout);
}

int main(void) {
    silu_pw8_init();
    float *x  = (float *)_mm_malloc((size_t)N * 4, 64);
    float *b  = (float *)_mm_malloc((size_t)N * 4, 64);
    float *t  = (float *)_mm_malloc((size_t)N * 4, 64);
    float *ye = (float *)_mm_malloc((size_t)N * 4, 64);
    float *yf = (float *)_mm_malloc((size_t)N * 4, 64);
    unsigned s = 12345;
    for (int i = 0; i < N; i++) {
        s = s * 1103515245u + 12345u;
        float u1 = ((s >> 8) + 0.5f) / 16777216.0f;
        s = s * 1103515245u + 12345u;
        float u2 = ((s >> 8) + 0.5f) / 16777216.0f;
        x[i] = 1.5f * sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
        b[i] = 1.5f * sqrtf(-2.0f * logf(u1)) * sinf(6.2831853f * u2);
        t[i] = 1.0f + 0.5f * u1;
    }
    printf("N = %d floats (16 MiB), N(0, 1.5), REPS = %d, AVX2+FMA\n", N, REPS);
    fflush(stdout);
    run1("silu.fast", silu_exact, silu_fast_avx2, x, ye, yf);
    run1("silu.pw8 (hat)", silu_exact, silu_pw8_avx2, x, ye, yf);
    run1("gelu.fast", gelu_exact, gelu_fast_avx2, x, ye, yf);
    run1("sigmoid.fast", sigmoid_exact, sigmoid_fast_avx2, x, ye, yf);
    run1("softplus.fast", softplus_exact, softplus_fast_avx2, x, ye, yf);
    run1("mish.fast", mish_exact, mish_fast_avx2, x, ye, yf);
    run1("tanh_sat.fast", tanh_exact, tanh_fast_avx2, x, ye, yf);
    run2("temp_softmax.fast", tsoftmax_exact, tsoftmax_fast_avx2, x, t, ye, yf);
    run2("logsumexp2.fast", lse2_exact, lse2_fast_avx2, x, b, ye, yf);
    _mm_free(x); _mm_free(b); _mm_free(t); _mm_free(ye); _mm_free(yf);
    return 0;
}
