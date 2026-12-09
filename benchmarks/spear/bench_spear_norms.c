#include "xeno_bf16_v3.h"
#include "xeno_platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rmsnorm_base(const float *x, const float *g, float *y, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * dim;
        float *yr = y + r * dim;
        float ss = 0.0f;
        for (size_t c = 0; c < dim; c++) ss += xr[c] * xr[c];
        float inv = 1.0f / sqrtf(ss / (float)dim + 1e-6f);
        for (size_t c = 0; c < dim; c++) yr[c] = xr[c] * inv * g[c];
    }
}

static void softmax_base(const float *x, float *y, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * dim;
        float *yr = y + r * dim;
        float mx = xr[0];
        for (size_t c = 1; c < dim; c++) if (xr[c] > mx) mx = xr[c];
        float sum = 0.0f;
        for (size_t c = 0; c < dim; c++) {
            float e = expf(xr[c] - mx);
            yr[c] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (size_t c = 0; c < dim; c++) yr[c] *= inv;
    }
}

int main(int argc, char **argv) {
    int ci = (argc > 1 && strcmp(argv[1], "--ci") == 0);
    const size_t n_rows = ci ? 256 : 1024;
    const size_t dim    = ci ? 1024 : 4096;
    const int    n_it   = ci ? 5 : 30;
    const size_t n      = n_rows * dim;

    float *x  = (float *)malloc(n * sizeof(float));
    float *g  = (float *)malloc(dim * sizeof(float));
    float *y1 = (float *)malloc(n * sizeof(float));
    float *y2 = (float *)malloc(n * sizeof(float));

    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((float)(rng >> 16) / 65536.0f) * 4.0f - 2.0f;
    }
    for (size_t i = 0; i < dim; i++) g[i] = 1.0f;

    double t0 = xeno_now_sec();
    for (int it = 0; it < n_it; it++) rmsnorm_base(x, g, y1, n_rows, dim);
    double dt_rb = (xeno_now_sec() - t0) / (double)n_it;

    t0 = xeno_now_sec();
    for (int it = 0; it < n_it; it++) spear_rmsnorm_avx2(x, g, y2, n_rows, dim, 1e-6f);
    double dt_rs = (xeno_now_sec() - t0) / (double)n_it;

    double err_r = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)y1[i] - (double)y2[i]);
        if (e > err_r) err_r = e;
    }

    t0 = xeno_now_sec();
    for (int it = 0; it < n_it; it++) softmax_base(x, y1, n_rows, dim);
    double dt_sb = (xeno_now_sec() - t0) / (double)n_it;

    t0 = xeno_now_sec();
    for (int it = 0; it < n_it; it++) spear_softmax_avx2(x, y2, n_rows, dim);
    double dt_ss = (xeno_now_sec() - t0) / (double)n_it;

    double err_s = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)y1[i] - (double)y2[i]);
        if (e > err_s) err_s = e;
    }

    printf("=== V5.3 : SPEAR AVX2 RMSNORM + SOFTMAX (%zu x %zu, ZERO libm) ===\n", n_rows, dim);
    printf("  RMSNorm : Base=%.3f ms -> SPEAR=%.3f ms (%.2fx) | max_abs_err=%.3e\n",
           dt_rb * 1e3, dt_rs * 1e3, dt_rb / (dt_rs > 0.0 ? dt_rs : 1e-9), err_r);
    printf("  Softmax : Base=%.3f ms -> SPEAR=%.3f ms (%.2fx) | max_abs_err=%.3e\n",
           dt_sb * 1e3, dt_ss * 1e3, dt_sb / (dt_ss > 0.0 ? dt_ss : 1e-9), err_s);

    free(x); free(g); free(y1); free(y2);
    return (err_r < 1e-5 && err_s < 1e-6) ? 0 : 1;
}
