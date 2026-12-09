#include "xeno_bf16_v3.h"
#include "xeno_platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_s = x;
}

static float rand_normal(float std) {
    double u1 = ((double)(xorshift64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xorshift64() >> 11) + 1.0) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2) * (double)std);
}

static inline uint16_t fp32_to_bf16_scalar(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static size_t adamw_plus_repack_unfused(
    float *w, float *m, float *v, const float *g,
    uint16_t *w_bf16, uint8_t *dst, size_t *row_off, size_t *row_sz,
    size_t rows, size_t cols,
    float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    const size_t n = rows * cols;
    ptrdiff_t i;
    #pragma omp parallel for schedule(static)
    for (i = 0; i < (ptrdiff_t)n; i++) {
        float gv = g[i];
        float mv = b1 * m[i] + (1.0f - b1) * gv;
        float vv = b2 * v[i] + (1.0f - b2) * gv * gv;
        m[i] = mv;
        v[i] = vv;
        float wv = w[i] * (1.0f - lr * wd) - (lr / bc1) * mv / (sqrtf(vv / bc2) + eps);
        w[i] = wv;
        w_bf16[i] = fp32_to_bf16_scalar(wv);
    }
    return xeno_v3_pack_bf16(w_bf16, rows, cols, dst, row_off, row_sz);
}

int main(int argc, char **argv) {
    int ci = (argc > 1 && strcmp(argv[1], "--ci") == 0);
    const size_t rows    = ci ? 512 : 3072;
    const size_t cols    = ci ? 512 : 1024;
    const int    n_steps = ci ? 3 : 15;
    const size_t n       = rows * cols;
    const size_t max_row = (cols / 256) * 513 + (cols % 256) * 2 + 32;

    float    *w1     = (float *)malloc(n * sizeof(float));
    float    *m1     = (float *)calloc(n, sizeof(float));
    float    *v1     = (float *)calloc(n, sizeof(float));
    float    *w2     = (float *)malloc(n * sizeof(float));
    float    *m2     = (float *)calloc(n, sizeof(float));
    float    *v2     = (float *)calloc(n, sizeof(float));
    float    *g      = (float *)malloc(n * sizeof(float));
    uint16_t *w_bf16 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *w_dec  = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t  *dst1   = (uint8_t *)malloc(rows * max_row);
    uint8_t  *dst2   = (uint8_t *)malloc(rows * max_row);
    size_t   *off1   = (size_t *)malloc((rows + 1) * sizeof(size_t));
    size_t   *off2   = (size_t *)malloc((rows + 1) * sizeof(size_t));
    size_t   *sz1    = (size_t *)malloc(rows * sizeof(size_t));

    for (size_t i = 0; i < n; i++) {
        w1[i] = w2[i] = rand_normal(0.02f);
        g[i]  = rand_normal(0.001f);
    }

    const float lr = 3e-4f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f;
    size_t cmp1 = 0, cmp2 = 0;

    double t0 = xeno_now_sec();
    for (int s = 1; s <= n_steps; s++) {
        cmp1 = adamw_plus_repack_unfused(
            w1, m1, v1, g, w_bf16, dst1, off1, sz1, rows, cols,
            lr, b1, b2, eps, wd, 1.0f - powf(b1, (float)s), 1.0f - powf(b2, (float)s)
        );
    }
    double dt_unfused = (xeno_now_sec() - t0) / (double)n_steps;

    t0 = xeno_now_sec();
    for (int s = 1; s <= n_steps; s++) {
        cmp2 = xeno_v3_adamw_repack_fused(
            w2, m2, v2, g, dst2, off2, rows, cols,
            lr, b1, b2, eps, wd, 1.0f - powf(b1, (float)s), 1.0f - powf(b2, (float)s)
        );
    }
    double dt_fused = (xeno_now_sec() - t0) / (double)n_steps;

    double max_w_diff = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)w1[i] - (double)w2[i]);
        if (d > max_w_diff) max_w_diff = d;
    }

    /* Verify bit-exact unpack of fused compressed output against w2 quantized to BF16 */
    uint16_t *w2_bf16 = (uint16_t *)malloc(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) w2_bf16[i] = fp32_to_bf16_scalar(w2[i]);
    xeno_v3_unpack_bf16(dst2, off2, rows, cols, w_dec);
    int bit_exact = (memcmp(w2_bf16, w_dec, n * sizeof(uint16_t)) == 0);
    int exact_bytes = (cmp1 == cmp2);

    printf("=== BREAKTHROUGH #1 : FUSED AVX2 ADAMW + XENO-BF16 v3 REPACK (%zu x %zu) ===\n", rows, cols);
    printf("Ratio XENO v3        : %.2f%% (unfused=%zu B, fused=%zu B)\n",
           100.0 * (double)cmp2 / (double)(n * 2), cmp1, cmp2);
    printf("Unfused AdamW+Repack : %.3f ms/step\n", dt_unfused * 1e3);
    printf("FUSED AVX2 AdamW+Pack: %.3f ms/step (%.2fx speedup)\n",
           dt_fused * 1e3, dt_unfused / (dt_fused > 0.0 ? dt_fused : 1e-9));
    printf("Parity FP32 weights  : max_abs_err = %.3e | exact_cmp_bytes = %s | memcmp==0 = %s\n",
           max_w_diff, exact_bytes ? "PASS" : "FAIL", bit_exact ? "PASS" : "FAIL");

    free(w2_bf16); free(w1); free(m1); free(v1); free(w2); free(m2); free(v2);
    free(g); free(w_bf16); free(w_dec); free(dst1); free(dst2); free(off1); free(off2); free(sz1);
    return (max_w_diff < 1e-6 && bit_exact) ? 0 : 1;
}
