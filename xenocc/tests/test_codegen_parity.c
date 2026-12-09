#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include "generated_spear_epilogues.h"

static double ref_gelu(double x) { return 0.5 * x * (1.0 + erf(x * 0.7071067811865475244)); }
static double ref_silu(double x) { return x / (1.0 + exp(-x)); }

int main(void) {
    double err_silu = 0, err_gelu = 0, err_cos = 0, err_sin = 0;
    for (int i = -10000; i <= 10000; i += 8) {
        float xs[8], os[8], og[8], oc[8], osi[8];
        for (int k = 0; k < 8; k++) xs[k] = (float)(i + k) * 0.001f;
        __m256 vx = _mm256_loadu_ps(xs);
        _mm256_storeu_ps(os,  spear_silu_f32_v3(vx));
        _mm256_storeu_ps(og,  spear_gelu_f32_v3(vx));
        _mm256_storeu_ps(oc,  spear_rope_cos_f32_v3(vx));
        _mm256_storeu_ps(osi, spear_rope_sin_f32_v3(vx));
        for (int k = 0; k < 8; k++) {
            double x = (double)xs[k];
            double es = fabs((double)os[k] - ref_silu(x));
            double eg = fabs((double)og[k] - ref_gelu(x));
            double ec = fabs((double)oc[k] - cos(x));
            double en = fabs((double)osi[k] - sin(x));
            if (es > err_silu) err_silu = es;
            if (eg > err_gelu) err_gelu = eg;
            if (ec > err_cos)  err_cos  = ec;
            if (en > err_sin)  err_sin  = en;
        }
    }
    int pass = (err_silu < 2e-6) && (err_gelu < 5e-4) && (err_cos < 2e-6) && (err_sin < 2e-6);
    printf("=== XENO-CC <-> SUPERSPEAR CODEGEN CI PARITY SUITE ([-10, 10]) ===\n");
    printf("  spear_silu_f32_v3     : max_abs_err = %.3e (bound 2.0e-06) -> %s\n", err_silu, err_silu < 2e-6 ? "PASS" : "FAIL");
    printf("  spear_gelu_f32_v3     : max_abs_err = %.3e (bound 5.0e-04) -> %s\n", err_gelu, err_gelu < 5e-4 ? "PASS" : "FAIL");
    printf("  spear_rope_cos_f32_v3 : max_abs_err = %.3e (bound 2.0e-06) -> %s\n", err_cos,  err_cos  < 2e-6 ? "PASS" : "FAIL");
    printf("  spear_rope_sin_f32_v3 : max_abs_err = %.3e (bound 2.0e-06) -> %s\n", err_sin,  err_sin  < 2e-6 ? "PASS" : "FAIL");
    printf("  CI VERDICT            : %s\n", pass ? "ALL 4 KERNELS PASS" : "FAIL");
    return pass ? 0 : 1;
}
