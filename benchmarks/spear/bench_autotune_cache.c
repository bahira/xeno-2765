#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif
#include "xeno_platform.h"

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

int main(int argc, char **argv) {
    int ci = (argc > 1 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 'c');
    const size_t K = 4096;
    float *x = (float *)xeno_aligned_alloc(32, K * sizeof(float));
    if (!x) return 1;
    for (size_t i = 0; i < K; i++) x[i] = (float)(i % 17) * 0.1f;

    const size_t row_sweeps[5] = { 16, 64, 256, 1024, 4096 };
    printf("=== V6.2 : XENO AUTO-TUNE CACHE WORKING-SET SWEEP (K=4096) ===\n");
    double best_bw = 0.0;
    size_t best_m = 0;

    for (int s = 0; s < 5; s++) {
        size_t M = row_sweeps[s];
        size_t n_el = M * K;
        float *A = (float *)xeno_aligned_alloc(32, n_el * sizeof(float));
        if (!A) { xeno_aligned_free(x); return 1; }
        for (size_t i = 0; i < n_el; i++) A[i] = 0.01f;
        volatile float sink = 0.0f;
        int iters = ci ? ((M <= 256) ? 20 : 5) : ((M <= 256) ? 200 : 30);
        double t0 = xeno_now_sec();
        for (int it = 0; it < iters; it++) {
            float acc_tot = 0.0f;
            for (size_t r = 0; r < M; r++) {
                const float *ar = A + r * K;
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                for (size_t c = 0; c < K; c += 16) {
                    v0 = _mm256_fmadd_ps(_mm256_load_ps(ar + c),     _mm256_load_ps(x + c),     v0);
                    v1 = _mm256_fmadd_ps(_mm256_load_ps(ar + c + 8), _mm256_load_ps(x + c + 8), v1);
                }
                acc_tot += hsum256_ps(_mm256_add_ps(v0, v1));
            }
            sink += acc_tot;
        }
        double dt = (xeno_now_sec() - t0) / (double)iters;
        double mib = (double)(n_el * sizeof(float)) / 1048576.0;
        double bw = ((double)(n_el * sizeof(float)) / 1e9) / (dt > 0.0 ? dt : 1e-9);
        if (bw > best_bw) { best_bw = bw; best_m = M; }
        printf("  M=%4zu (%6.2f MiB) : %.3f ms | %.2f GB/s | sink=%.2f\n", M, mib, dt * 1e3, bw, (double)sink);
        xeno_aligned_free(A);
    }
    printf("  Recommended M_tile : %zu rows (peak measured %.2f GB/s)\n", best_m, best_bw);
    xeno_aligned_free(x);
    return (best_m > 0 && best_bw > 0.0) ? 0 : 1;
}
