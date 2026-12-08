// Fused AVX2+FMA activation DLL for PyTorch ctypes integration (XENO x superspear).
// Exposes:
//   - spear_silu_fast(const float *x, float *y, int n)  : 2-param superspear .fast slot
//   - spear_silu_pw8(const float *x, float *y, int n)   : branchless 9-knot hat on [-4, 4] + linear tail
//   - spear_silu_pw16(const float *x, float *y, int n)  : branchless 17-knot hat on [-4, 4] + linear tail
//
// Build (MinGW Windows):
//   gcc -O3 -mavx2 -mfma -shared -Wall -Wextra benchmarks/xeno_spear_act.c -o benchmarks/xeno_spear_act.dll -lm

#include <immintrin.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static int g_init = 0;
static float g_w8[9];
static float g_w16[17];

static void ensure_init(void) {
    if (g_init) return;
    for (int k = 0; k < 9; k++) {
        float xk = -4.0f + (float)k; /* step = 1.0 */
        g_w8[k] = xk / (1.0f + expf(-xk));
    }
    for (int k = 0; k < 17; k++) {
        float xk = -4.0f + 0.5f * (float)k; /* step = 0.5 */
        g_w16[k] = xk / (1.0f + expf(-xk));
    }
    g_init = 1;
}

EXPORT void spear_silu_fast(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.016356f);
    const __m256 b = _mm256_set1_ps(0.1584897965f);
    const __m256 z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 1.016356f * (x[i] > 0.0f ? x[i] : 0.0f) - 0.1584897965f;
}

EXPORT void spear_silu_pw8(const float *x, float *y, int n) {
    ensure_init();
    const __m256 z = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 lo = _mm256_set1_ps(-4.0f);
    const __m256 hi = _mm256_set1_ps(4.0f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    __m256 w[9], kn[9];
    for (int k = 0; k < 9; k++) {
        w[k] = _mm256_set1_ps(g_w8[k]);
        kn[k] = _mm256_set1_ps(-4.0f + (float)k);
    }
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 vc = _mm256_min_ps(hi, _mm256_max_ps(lo, v));
        __m256 acc = _mm256_max_ps(z, _mm256_sub_ps(v, hi));
        for (int k = 0; k < 9; k++) {
            __m256 d = _mm256_andnot_ps(signmask, _mm256_sub_ps(vc, kn[k]));
            __m256 hat = _mm256_max_ps(z, _mm256_sub_ps(one, d));
            acc = _mm256_fmadd_ps(w[k], hat, acc);
        }
        _mm256_storeu_ps(y + i, acc);
    }
    for (; i < n; i++) {
        float v = x[i];
        float vc = v < -4.0f ? -4.0f : (v > 4.0f ? 4.0f : v);
        float acc = v > 4.0f ? (v - 4.0f) : 0.0f;
        for (int k = 0; k < 9; k++) {
            float hat = 1.0f - fabsf(vc - (-4.0f + (float)k));
            if (hat > 0.0f) acc += g_w8[k] * hat;
        }
        y[i] = acc;
    }
}

EXPORT void spear_silu_pw16(const float *x, float *y, int n) {
    ensure_init();
    const __m256 z = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f); /* 1 / step = 1 / 0.5 */
    const __m256 lo = _mm256_set1_ps(-4.0f);
    const __m256 hi = _mm256_set1_ps(4.0f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    __m256 w[17], kn[17];
    for (int k = 0; k < 17; k++) {
        w[k] = _mm256_set1_ps(g_w16[k]);
        kn[k] = _mm256_set1_ps(-4.0f + 0.5f * (float)k);
    }
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 vc = _mm256_min_ps(hi, _mm256_max_ps(lo, v));
        __m256 acc = _mm256_max_ps(z, _mm256_sub_ps(v, hi));
        for (int k = 0; k < 17; k++) {
            __m256 d = _mm256_andnot_ps(signmask, _mm256_sub_ps(vc, kn[k]));
            __m256 hat = _mm256_max_ps(z, _mm256_fnmadd_ps(two, d, one));
            acc = _mm256_fmadd_ps(w[k], hat, acc);
        }
        _mm256_storeu_ps(y + i, acc);
    }
    for (; i < n; i++) {
        float v = x[i];
        float vc = v < -4.0f ? -4.0f : (v > 4.0f ? 4.0f : v);
        float acc = v > 4.0f ? (v - 4.0f) : 0.0f;
        for (int k = 0; k < 17; k++) {
            float hat = 1.0f - 2.0f * fabsf(vc - (-4.0f + 0.5f * (float)k));
            if (hat > 0.0f) acc += g_w16[k] * hat;
        }
        y[i] = acc;
    }
}
