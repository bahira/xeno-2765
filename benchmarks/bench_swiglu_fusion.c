// Fused SwiGLU kernel: SiLU-approx(x) * y in one AVX2 pass vs unfused and exact.
//
// SwiGLU FFN pattern (see usecases/part3/external/unified4k_selfspec.c:509):
//   G[i] = SiLU(G[i]) * U[i]
//
//   exact   : silu_exact(x[i]) * y[i]     - libm expf per element, then multiply
//   unfused : silu_fast(x, tmp); tmp*y    - the .fast slot, then a 2nd pass
//   fused   : (1.016356*max(x,0) - 0.15849) * y - one pass, AVX2 FMA
//
// The SiLU approximation is the SPEAR .fast slot from bench_silu_kernel.c
// (2-param affine on relu(x)); it is an approximation, max abs err ~1.6e-1
// standalone. Fusing changes nothing about the approximation: the error of the
// fused kernel is |dSiLU(x)| * |y|, so it scales with |y|.
//
// Deterministic checks (primary evidence):
//   - fused and unfused outputs must be bitwise identical (same arithmetic)
//   - max abs err of fused vs exact SwiGLU on the fixed-seed sample
//   - analytic bound: max err <= max|dSiLU(x)| * max|y| over the sample
// Timings are bands (best-of-9), machine-state dependent.
//
// Build: gcc -O3 -mavx2 -mfma bench_swiglu_fusion.c -o bench_swiglu_fusion.exe -lm

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N (1 << 24)

static double now(void) { return (double)clock() / CLOCKS_PER_SEC; }

static void silu_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

static void silu_fast(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.016356f), b = _mm256_set1_ps(0.15848979f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 1.016356f * (x[i] > 0 ? x[i] : 0) - 0.15848979f;
}

// exact SwiGLU: silu_exact(x) * y
static void swiglu_exact(const float *x, const float *y, float *o, int n) {
    for (int i = 0; i < n; i++) o[i] = (x[i] / (1.0f + expf(-x[i]))) * y[i];
}

// unfused: .fast SiLU into tmp, then a separate multiply pass
static void swiglu_unfused(const float *x, const float *y, float *o, float *tmp, int n) {
    silu_fast(x, tmp, n);
    for (int i = 0; i < n; i++) o[i] = tmp[i] * y[i];
}

// fused: one pass, SiLU-approx(x) * y
static void swiglu_fused(const float *x, const float *y, float *o, int n) {
    const __m256 a = _mm256_set1_ps(1.016356f), b = _mm256_set1_ps(0.15848979f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 s = _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b);
        _mm256_storeu_ps(o + i, _mm256_mul_ps(s, _mm256_loadu_ps(y + i)));
    }
    for (; i < n; i++) {
        float sx = 1.016356f * (x[i] > 0 ? x[i] : 0) - 0.15848979f;
        o[i] = sx * y[i];
    }
}

int main(void) {
    float *x = _mm_malloc(N * 4, 64), *y = _mm_malloc(N * 4, 64);
    float *tmp = _mm_malloc(N * 4, 64), *oe = _mm_malloc(N * 4, 64);
    float *ou = _mm_malloc(N * 4, 64), *of = _mm_malloc(N * 4, 64);
    unsigned s = 12345;
    for (int i = 0; i < N; i++) {  // x: activation-like N(0, 1.5); y: up-proj-like N(0, 1)
        s = s * 1103515245u + 12345u;
        float u1 = ((s >> 8) + 0.5f) / 16777216.0f;
        s = s * 1103515245u + 12345u;
        float u2 = ((s >> 8) + 0.5f) / 16777216.0f;
        x[i] = 1.5f * sqrtf(-2 * logf(u1)) * cosf(6.2831853f * u2);
        s = s * 1103515245u + 12345u;
        float v1 = ((s >> 8) + 0.5f) / 16777216.0f;
        s = s * 1103515245u + 12345u;
        float v2 = ((s >> 8) + 0.5f) / 16777216.0f;
        y[i] = sqrtf(-2 * logf(v1)) * cosf(6.2831853f * v2);
    }
    double be = 1e9, bu = 1e9, bf = 1e9;
    for (int r = 0; r < 9; r++) {
        double t0 = now(); swiglu_exact(x, y, oe, N); double te = now() - t0;
        if (te < be) be = te;
        t0 = now(); swiglu_unfused(x, y, ou, tmp, N); double tu = now() - t0;
        if (tu < bu) bu = tu;
        t0 = now(); swiglu_fused(x, y, of, N); double tf = now() - t0;
        if (tf < bf) bf = tf;
    }
    // deterministic checks
    int bitwise = 1;
    for (int i = 0; i < N; i++) if (of[i] != ou[i]) { bitwise = 0; break; }
    float maxe = 0, maxds = 0, maxy = 0;
    for (int i = 0; i < N; i++) {
        float d = fabsf(of[i] - oe[i]); if (d > maxe) maxe = d;
        float ds = fabsf(1.016356f * (x[i] > 0 ? x[i] : 0) - 0.15848979f
                         - x[i] / (1.0f + expf(-x[i]))); if (ds > maxds) maxds = ds;
        float ay = fabsf(y[i]); if (ay > maxy) maxy = ay;
    }
    printf("exact   %6.2f ns/el | unfused %6.2f ns/el | fused %6.2f ns/el\n",
           be * 1e9 / N, bu * 1e9 / N, bf * 1e9 / N);
    printf("fused vs unfused: %.2fx | fused vs exact: %.2fx\n", bu / bf, be / bf);
    printf("bitwise fused==unfused: %s | max abs err vs exact SwiGLU: %.3e\n",
           bitwise ? "YES" : "NO", maxe);
    printf("bound: max|dSiLU| %.3e * max|y| %.3e = %.3e >= measured %.3e: %s\n",
           maxds, maxy, maxds * maxy, maxe, (maxe <= maxds * maxy) ? "OK" : "FAIL");
    return bitwise ? 0 : 1;
}
