#include "xeno_bf16_v3.h"
#include "xeno_platform.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    int ci = (argc > 1 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 'c');
    const size_t R = ci ? 512 : 2048;
    const size_t C = ci ? 1024 : 2048;
    const int iters = ci ? 3 : 10;

    uint16_t *W    = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    float    *x    = (float *)malloc(C * sizeof(float));
    float    *y_sc = (float *)malloc(R * sizeof(float));
    float    *y_dp = (float *)malloc(R * sizeof(float));

    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < R * C; i++) {
        rng = rng * 1664525u + 1013904223u;
        W[i] = (uint16_t)(0x3C00u | (rng >> 22));
    }
    for (size_t i = 0; i < C; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((float)(rng >> 16) / 65536.0f) - 0.5f;
    }

    xeno_isa_t detected = xeno_detect_isa();

    double t0 = xeno_now_sec();
    for (int it = 0; it < iters; it++) xeno_bf16_gemv_scalar(W, x, y_sc, R, C);
    double dt_sc = (xeno_now_sec() - t0) / (double)iters;

    t0 = xeno_now_sec();
    for (int it = 0; it < iters; it++) xeno_bf16_gemv_dispatch(W, x, y_dp, R, C);
    double dt_dp = (xeno_now_sec() - t0) / (double)iters;

    double max_err = 0.0;
    for (size_t i = 0; i < R; i++) {
        double e = fabs((double)y_sc[i] - (double)y_dp[i]);
        if (e > max_err) max_err = e;
    }

    printf("=== V5.1 : RUNTIME MULTI-ISA DISPATCH (CPUID) ===\n");
    printf("Detected ISA         : %s\n", xeno_isa_name(detected));
    printf("Scalar C99 Fallback  : %.3f ms\n", dt_sc * 1e3);
    printf("Dispatched (%s) : %.3f ms (%.2fx speedup)\n",
           xeno_isa_name(detected), dt_dp * 1e3, dt_sc / (dt_dp > 0.0 ? dt_dp : 1e-9));
    printf("Cross-ISA Parity     : max_abs_err = %.3e -> %s\n",
           max_err, (max_err < 1e-4) ? "PASS" : "FAIL");

    free(W); free(x); free(y_sc); free(y_dp);
    return (max_err < 1e-4) ? 0 : 1;
}
