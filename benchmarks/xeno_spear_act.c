// Fused AVX2+FMA operator DLL for low-end CPU LLM inference (XENO x superspear).
// Exposes:
//   - spear_silu_fast(const float *x, float *y, int n)
//   - spear_silu_pw8(const float *x, float *y, int n)
//   - spear_silu_pw16(const float *x, float *y, int n)
//   - spear_swiglu_fast(const float *gate, const float *up, float *out, int n)
//   - spear_swiglu_pw8(const float *gate, const float *up, float *out, int n)
//   - spear_rmsnorm_avx2(const float *x, const float *w, float *y, int rows, int d, float eps)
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

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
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
    const __m256 two = _mm256_set1_ps(2.0f);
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

/* Fused SwiGLU: out = silu_fast(gate) * up (single pass, no intermediate buffer) */
EXPORT void spear_swiglu_fast(const float *gate, const float *up, float *out, int n) {
    const __m256 a = _mm256_set1_ps(1.016356f);
    const __m256 b = _mm256_set1_ps(0.1584897965f);
    const __m256 z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 s = _mm256_fmsub_ps(a, _mm256_max_ps(g, z), b);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, u));
    }
    for (; i < n; i++) {
        float s = 1.016356f * (gate[i] > 0.0f ? gate[i] : 0.0f) - 0.1584897965f;
        out[i] = s * up[i];
    }
}

/* Fused SwiGLU: out = silu_pw8(gate) * up (single pass, no intermediate buffer) */
EXPORT void spear_swiglu_pw8(const float *gate, const float *up, float *out, int n) {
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
        __m256 v = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 vc = _mm256_min_ps(hi, _mm256_max_ps(lo, v));
        __m256 acc = _mm256_max_ps(z, _mm256_sub_ps(v, hi));
        for (int k = 0; k < 9; k++) {
            __m256 d = _mm256_andnot_ps(signmask, _mm256_sub_ps(vc, kn[k]));
            __m256 hat = _mm256_max_ps(z, _mm256_sub_ps(one, d));
            acc = _mm256_fmadd_ps(w[k], hat, acc);
        }
        _mm256_storeu_ps(out + i, _mm256_mul_ps(acc, u));
    }
    for (; i < n; i++) {
        float v = gate[i];
        float vc = v < -4.0f ? -4.0f : (v > 4.0f ? 4.0f : v);
        float acc = v > 4.0f ? (v - 4.0f) : 0.0f;
        for (int k = 0; k < 9; k++) {
            float hat = 1.0f - fabsf(vc - (-4.0f + (float)k));
            if (hat > 0.0f) acc += g_w8[k] * hat;
        }
        out[i] = acc * up[i];
    }
}

/* Fused AVX2 RMSNorm: y[r, j] = x[r, j] * rsqrt(mean(x[r]^2) + eps) * w[j] */
EXPORT void spear_rmsnorm_avx2(const float *x, const float *w, float *y, int rows, int d, float eps) {
    const float inv_d = 1.0f / (float)d;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)d;
        float *yr = y + (size_t)r * (size_t)d;
        __m256 acc = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= d; j += 8) {
            __m256 v = _mm256_loadu_ps(xr + j);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        float ss = hsum256_ps(acc);
        for (; j < d; j++) ss += xr[j] * xr[j];
        float mean_sq = ss * inv_d + eps;
        /* Fast rsqrt + 1 Newton-Raphson step (~1e-6 accuracy) */
        __m128 m = _mm_set_ss(mean_sq);
        __m128 r0 = _mm_rsqrt_ss(m);
        __m128 half = _mm_set_ss(0.5f);
        __m128 three = _mm_set_ss(3.0f);
        __m128 r1 = _mm_mul_ss(_mm_mul_ss(half, r0),
                               _mm_sub_ss(three, _mm_mul_ss(m, _mm_mul_ss(r0, r0))));
        float inv_rms = _mm_cvtss_f32(r1);
        __m256 scale = _mm256_set1_ps(inv_rms);
        j = 0;
        for (; j + 8 <= d; j += 8) {
            __m256 v = _mm256_loadu_ps(xr + j);
            __m256 wv = _mm256_loadu_ps(w + j);
            _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_mul_ps(v, scale), wv));
        }
        for (; j < d; j++) yr[j] = xr[j] * inv_rms * w[j];
    }
}
