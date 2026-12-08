// xeno_rope_predict.c - RoPE-KV predictor: AR(2) vs rotation-form, with an
// exact (lossless) skip guarantee. Issue #16.
//
// Same synthetic KV generator and tANS11 coder as usecases/part3/xeno_rope_kv.c,
// so the AR(2) ratio is directly comparable to the reported 56.28%.
//
// Predictors, per coordinate (AR) or per rotation pair (rotation):
//   AR(2)      : pred[t] = a*KV[t-1] + b*KV[t-2], a,b least-squares on t in [2,256).
//   rotation   : pred[t] = PaethRot(dtheta_j) * KV[t-1], dtheta_j = 1/10000^(2j/D),
//                i.e. the exact per-step RoPE angle. Integer Q16.16, 0-FPU,
//                bijective on Z^2 (so a zero residual is exactly reversible).
//
// Residual is coded in the bf16 ordered-integer domain: zz = zigzag(phi(actual) - phi(pred)).
// Decoding is lossless by construction: KV = inv_phi(phi(pred) + unzigzag(zz)),
// whatever the predictor. A coordinate with zz == 0 needs no coded symbol; a page
// (512 coordinates) whose residuals are all zero can be skipped with a 1-bit flag
// and rebuilt from the predictor alone -> lossless skip. This bench counts both.
//
// Build (MinGW):
//   gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Iusecases/part3 \
//       benchmarks/xeno_rope_predict.c -o benchmarks/xeno_rope_predict.exe -lm

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "xeno_common.h"

#define H 8
#define T 1024
#define D 128
#define PAGE 512

static uint64_t g_rng = 2026;

static int32_t shear(int32_t w, int32_t k) {
    return (int32_t)(((int64_t)k * (int64_t)w + 32768) >> 16);
}
static void paeth_fwd(int32_t *x, int32_t *y, int32_t a, int32_t b) {
    *x -= shear(*y, a);
    *y += shear(*x, b);
    *x -= shear(*y, a);
}

// counts: zero-residual coordinates, skipped pages (all-zero), total pages.
typedef struct { size_t zeros, coords, skip_pages, pages; } skip_t;

static void tally(skip_t *s, const uint8_t *lo, const uint8_t *hi, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t zz = (uint16_t)lo[i] | ((uint16_t)hi[i] << 8);
        s->coords++;
        if (zz == 0) s->zeros++;
    }
    size_t page = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t zz = (uint16_t)lo[i] | ((uint16_t)hi[i] << 8);
        if (zz != 0) page = 1;
        if ((i + 1) % PAGE == 0 || i + 1 == n) {
            s->pages++;
            if (!page) s->skip_pages++;
            page = 0;
        }
    }
}

int main(int argc, char **argv) {
    int outliers = argc > 1 && strcmp(argv[1], "outliers") == 0;
    int frozen = argc > 1 && strcmp(argv[1], "const") == 0;
    const size_t TOT = (size_t)H * T * D;
    uint16_t *K16 = malloc(TOT * 2), *K16_rec = malloc(TOT * 2);

    // ---- generate K16 exactly like xeno_rope_kv.c -------------------------
    for (size_t h = 0; h < H; h++) {
        float hk[D];
        for (size_t d = 0; d < D; d++) {
            g_rng = g_rng * 6364136223846793005ULL + 1;
            hk[d] = 0.5f * (((int64_t)(g_rng >> 52) - 2048) / 2048.0f);
        }
        for (size_t t = 0; t < T; t++) {
            int frozen_run = frozen && t >= 512 && t < 576; // repeated token: hk constant
            if (!frozen_run) for (size_t d = 0; d < D; d++) {
                g_rng = g_rng * 6364136223846793005ULL + 1;
                hk[d] = 0.985f * hk[d] + 0.03f * (((int64_t)(g_rng >> 52) - 2048) / 2048.0f);
            }
            // outlier pages (issue #16): attention-sink tokens with a huge
            // magnitude, and a run of zero (unused/padding) tokens.
            if (outliers) {
                if (t % 16 == 0) for (size_t d = 0; d < D; d++) hk[d] *= 60.0f;
                if (t >= 512 && t < 576) for (size_t d = 0; d < D; d++) hk[d] = 0.0f;
            }
            for (size_t j = 0; j < D / 2; j++) {
                double ang = (double)t / pow(10000.0, 2.0 * j / D);
                float ca = (float)cos(ang), sa = (float)sin(ang), ke = hk[2 * j], ko = hk[2 * j + 1];
                size_t id = (h * T + t) * D + 2 * j;
                K16[id] = xeno_f32_bf16(ke * ca - ko * sa);
                K16[id + 1] = xeno_f32_bf16(ke * sa + ko * ca);
            }
        }
    }

    const size_t pn = (size_t)(T - 2) * D;
    uint8_t *lo = malloc(pn), *hi = malloc(pn), *sc = malloc(pn * 2);
    uint8_t *co = malloc(pn * 2), *co2 = malloc(pn * 2);
    uint8_t *lo2 = malloc(pn), *hi2 = malloc(pn);
    size_t tot_ar = 0, tot_rot = 0;
    skip_t sk_ar = {0}, sk_rot = {0};
    int ok_ar = 1, ok_rot = 1;
    double enc_ar = 0, enc_rot = 0;

    for (size_t h = 0; h < H; h++) {
        // ---- AR(2) baseline (mirrors xeno_rope_kv.c) -----------------------
        double t0 = xeno_now_sec();
        float coeffs[2 * D];
        uint16_t kinit[2 * D];
        for (size_t d = 0; d < D; d++) {
            double s00 = 0, s01 = 0, s11 = 0, r0 = 0, r1 = 0;
            for (size_t t = 2; t < 256; t++) {
                float x1 = xeno_bf16_f32(K16[(h * T + t - 1) * D + d]);
                float x2 = xeno_bf16_f32(K16[(h * T + t - 2) * D + d]);
                float y = xeno_bf16_f32(K16[(h * T + t) * D + d]);
                s00 += x1 * x1; s01 += x1 * x2; s11 += x2 * x2; r0 += x1 * y; r1 += x2 * y;
            }
            double det = (s00 + 1e-6) * (s11 + 1e-6) - s01 * s01;
            coeffs[2 * d]     = (float)((r0 * (s11 + 1e-6) - r1 * s01) / det);
            coeffs[2 * d + 1] = (float)((r1 * (s00 + 1e-6) - r0 * s01) / det);
            kinit[d] = K16[(h * T + 0) * D + d];
            kinit[D + d] = K16[(h * T + 1) * D + d];
            for (size_t t = 2; t < T; t++) {
                uint16_t pb = xeno_f32_bf16(fmaf(coeffs[2 * d], xeno_bf16_f32(K16[(h * T + t - 1) * D + d]),
                                                coeffs[2 * d + 1] * xeno_bf16_f32(K16[(h * T + t - 2) * D + d])));
                uint16_t zz = xeno_zz16((int16_t)((uint16_t)xeno_phi_bf16(K16[(h * T + t) * D + d]) -
                                                 (uint16_t)xeno_phi_bf16(pb)));
                size_t id = (t - 2) * D + d;
                lo[id] = zz & 0xFF; hi[id] = zz >> 8;
            }
        }
        size_t he_ar = D * 8 + D * 4 + 8;
        size_t s1 = xeno_tans11_comp(lo, pn, co, sc), s2 = xeno_tans11_comp(hi, pn, co2, sc);
        // decode back (lossless check)
        xeno_tans11_decomp(co, pn, lo2); xeno_tans11_decomp(co2, pn, hi2);
        for (size_t d = 0; d < D; d++) {
            K16_rec[(h * T + 0) * D + d] = kinit[d];
            K16_rec[(h * T + 1) * D + d] = kinit[D + d];
        }
        for (size_t t = 2; t < T; t++) for (size_t d = 0; d < D; d++) {
            uint16_t pb = xeno_f32_bf16(fmaf(coeffs[2 * d], xeno_bf16_f32(K16_rec[(h * T + t - 1) * D + d]),
                                            coeffs[2 * d + 1] * xeno_bf16_f32(K16_rec[(h * T + t - 2) * D + d])));
            size_t id = (t - 2) * D + d; uint16_t zz = (uint16_t)lo2[id] | ((uint16_t)hi2[id] << 8);
            K16_rec[(h * T + t) * D + d] = xeno_inv_phi_bf16((int16_t)((uint16_t)xeno_phi_bf16(pb) +
                                                                     (uint16_t)xeno_unzz16(zz)));
        }
        if (memcmp(K16 + h * T * D, K16_rec + h * T * D, T * D * 2) != 0) ok_ar = 0;
        tot_ar += he_ar + s1 + s2;
        tally(&sk_ar, lo, hi, pn);
        enc_ar += xeno_now_sec() - t0;

        // ---- rotation-form predictor (Paeth integer, exact per-step angle) --
        t0 = xeno_now_sec();
        for (size_t j = 0; j < D / 2; j++) {
            double dth = 1.0 / pow(10000.0, 2.0 * j / D);
            int32_t a = (int32_t)llround(tan(dth / 2.0) * 65536.0);
            int32_t b = (int32_t)llround(sin(dth) * 65536.0);
            for (size_t t = 2; t < T; t++) {
                // predict the pair from the previous decoded pair
                int32_t x = (int32_t)llround(xeno_bf16_f32(K16[(h * T + t - 1) * D + 2 * j])     * 65536.0);
                int32_t y = (int32_t)llround(xeno_bf16_f32(K16[(h * T + t - 1) * D + 2 * j + 1]) * 65536.0);
                paeth_fwd(&x, &y, a, b);
                uint16_t p0 = xeno_f32_bf16((float)x / 65536.0f);
                uint16_t p1 = xeno_f32_bf16((float)y / 65536.0f);
                size_t id = (t - 2) * D + 2 * j;
                uint16_t z0 = xeno_zz16((int16_t)((uint16_t)xeno_phi_bf16(K16[(h * T + t) * D + 2 * j])     - (uint16_t)xeno_phi_bf16(p0)));
                uint16_t z1 = xeno_zz16((int16_t)((uint16_t)xeno_phi_bf16(K16[(h * T + t) * D + 2 * j + 1]) - (uint16_t)xeno_phi_bf16(p1)));
                lo[id] = z0 & 0xFF; hi[id] = z0 >> 8;
                lo[id + 1] = z1 & 0xFF; hi[id + 1] = z1 >> 8;
            }
        }
        size_t he_rot = D * 4 + 8; // 2 initial rows + size fields; a,b are recomputed from j
        s1 = xeno_tans11_comp(lo, pn, co, sc); s2 = xeno_tans11_comp(hi, pn, co2, sc);
        xeno_tans11_decomp(co, pn, lo2); xeno_tans11_decomp(co2, pn, hi2);
        for (size_t d = 0; d < D; d++) {
            K16_rec[(h * T + 0) * D + d] = K16[(h * T + 0) * D + d];
            K16_rec[(h * T + 1) * D + d] = K16[(h * T + 1) * D + d];
        }
        for (size_t j = 0; j < D / 2; j++) {
            double dth = 1.0 / pow(10000.0, 2.0 * j / D);
            int32_t a = (int32_t)llround(tan(dth / 2.0) * 65536.0);
            int32_t b = (int32_t)llround(sin(dth) * 65536.0);
            for (size_t t = 2; t < T; t++) {
                int32_t x = (int32_t)llround(xeno_bf16_f32(K16_rec[(h * T + t - 1) * D + 2 * j])     * 65536.0);
                int32_t y = (int32_t)llround(xeno_bf16_f32(K16_rec[(h * T + t - 1) * D + 2 * j + 1]) * 65536.0);
                paeth_fwd(&x, &y, a, b);
                uint16_t p0 = xeno_f32_bf16((float)x / 65536.0f);
                uint16_t p1 = xeno_f32_bf16((float)y / 65536.0f);
                size_t id = (t - 2) * D + 2 * j;
                uint16_t z0 = (uint16_t)lo2[id] | ((uint16_t)hi2[id] << 8);
                uint16_t z1 = (uint16_t)lo2[id + 1] | ((uint16_t)hi2[id + 1] << 8);
                K16_rec[(h * T + t) * D + 2 * j]     = xeno_inv_phi_bf16((int16_t)((uint16_t)xeno_phi_bf16(p0) + (uint16_t)xeno_unzz16(z0)));
                K16_rec[(h * T + t) * D + 2 * j + 1] = xeno_inv_phi_bf16((int16_t)((uint16_t)xeno_phi_bf16(p1) + (uint16_t)xeno_unzz16(z1)));
            }
        }
        if (memcmp(K16 + h * T * D, K16_rec + h * T * D, T * D * 2) != 0) ok_rot = 0;
        tot_rot += he_rot + s1 + s2;
        tally(&sk_rot, lo, hi, pn);
        enc_rot += xeno_now_sec() - t0;
    }

    printf("KV %ux%ux%u bf16, pn=%zu residuals/head\n", H, T, D, pn);
    printf("  AR(2)      : memcmp=%s  %.2f%%  zeros=%.2f%%  pages skipped=%.1f%% (%zu/%zu)  enc=%.1f MiB/s\n",
           ok_ar ? "OK" : "FAIL", 100.0 * tot_ar / (TOT * 2),
           100.0 * sk_ar.zeros / sk_ar.coords, 100.0 * sk_ar.skip_pages / sk_ar.pages,
           sk_ar.skip_pages, sk_ar.pages, (TOT * 2 / 1048576.0) / enc_ar);
    printf("  rotation   : memcmp=%s  %.2f%%  zeros=%.2f%%  pages skipped=%.1f%% (%zu/%zu)  enc=%.1f MiB/s\n",
           ok_rot ? "OK" : "FAIL", 100.0 * tot_rot / (TOT * 2),
           100.0 * sk_rot.zeros / sk_rot.coords, 100.0 * sk_rot.skip_pages / sk_rot.pages,
           sk_rot.skip_pages, sk_rot.pages, (TOT * 2 / 1048576.0) / enc_rot);
    return (ok_ar && ok_rot) ? 0 : 1;
}
