#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include "xeno_platform.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_sec(void) { return xeno_now_sec(); }

#define R_MAT 1024
#define C_MAT 1024
#define N_EL  (R_MAT * C_MAT)

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xs64(void) { uint64_t x = rng_s; x ^= x<<13; x ^= x>>7; x ^= x<<17; return rng_s = x; }
static float rand_n(float s) {
    double u1 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xs64() >> 11)) / 9007199254740992.0;
    return (float)(s * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/*
 * 1 seul fichier progressif -> 3 niveaux de précision sans re-stocker le modèle :
 * - Tier 1 (8-bit coarse : sign + exp7, 50.0% du raw)  : draft / speculative decoding ultra-rapide
 * - Tier 2 (12-bit mid   : + 4 MSBs de mantisse, 75.0%) : inférence haute qualité quasi-lossless
 * - Tier 3 (16-bit exact : + 4 LSBs restants, 100% exact memcmp == 0)
 */
typedef struct {
    uint8_t *tier1_hi;    /* N bytes  : bits [15:8] */
    uint8_t *tier2_mid4;  /* N/2 bytes: bits [7:4] packed 2 per byte */
    uint8_t *tier3_lo4;   /* N/2 bytes: bits [3:0] packed 2 per byte */
} XenoProgressiveTensor;

static void pack_progressive(const uint16_t *w, size_t n, XenoProgressiveTensor *pt) {
    for (size_t i = 0; i < n; i += 2) {
        uint16_t v0 = w[i], v1 = w[i + 1];
        pt->tier1_hi[i]     = (uint8_t)(v0 >> 8);
        pt->tier1_hi[i + 1] = (uint8_t)(v1 >> 8);
        pt->tier2_mid4[i / 2] = (uint8_t)(((v0 >> 4) & 0x0Fu) | (((v1 >> 4) & 0x0Fu) << 4));
        pt->tier3_lo4[i / 2]  = (uint8_t)((v0 & 0x0Fu) | ((v1 & 0x0Fu) << 4));
    }
}

static void unpack_tier(const XenoProgressiveTensor *pt, size_t n, int tier, uint16_t *out) {
    if (tier == 1) {
        for (size_t i = 0; i < n; i++) out[i] = (uint16_t)((uint16_t)pt->tier1_hi[i] << 8);
    } else if (tier == 2) {
        for (size_t i = 0; i < n; i += 2) {
            uint8_t m = pt->tier2_mid4[i / 2];
            out[i]     = (uint16_t)(((uint16_t)pt->tier1_hi[i] << 8)     | ((uint16_t)(m & 0x0Fu) << 4));
            out[i + 1] = (uint16_t)(((uint16_t)pt->tier1_hi[i + 1] << 8) | ((uint16_t)((m >> 4) & 0x0Fu) << 4));
        }
    } else {
        for (size_t i = 0; i < n; i += 2) {
            uint8_t m = pt->tier2_mid4[i / 2];
            uint8_t l = pt->tier3_lo4[i / 2];
            out[i]     = (uint16_t)(((uint16_t)pt->tier1_hi[i] << 8)     | ((uint16_t)(m & 0x0Fu) << 4) | (l & 0x0Fu));
            out[i + 1] = (uint16_t)(((uint16_t)pt->tier1_hi[i + 1] << 8) | ((uint16_t)((m >> 4) & 0x0Fu) << 4) | ((l >> 4) & 0x0Fu));
        }
    }
}

static double cosine_sim_gemv(const uint16_t *W_ref, const uint16_t *W_test, const float *x) {
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t r = 0; r < R_MAT; r++) {
        double y1 = 0.0, y2 = 0.0;
        for (size_t c = 0; c < C_MAT; c++) {
            y1 += (double)bf16_to_fp32(W_ref[r * C_MAT + c]) * (double)x[c];
            y2 += (double)bf16_to_fp32(W_test[r * C_MAT + c]) * (double)x[c];
        }
        dot += y1 * y2; n1 += y1 * y1; n2 += y2 * y2;
    }
    return dot / (sqrt(n1) * sqrt(n2));
}

int main(void) {
    uint16_t *W = (uint16_t *)malloc(N_EL * 2);
    uint16_t *W_t = (uint16_t *)malloc(N_EL * 2);
    float *x = (float *)malloc(C_MAT * 4);
    XenoProgressiveTensor pt = {
        (uint8_t *)malloc(N_EL),
        (uint8_t *)malloc(N_EL / 2),
        (uint8_t *)malloc(N_EL / 2)
    };

    for (size_t i = 0; i < N_EL; i++) W[i] = fp32_to_bf16(rand_n(0.02f));
    for (size_t i = 0; i < C_MAT; i++) x[i] = rand_n(1.0f);

    pack_progressive(W, N_EL, &pt);

    printf("=== V5.2 : PROGRESSIVE INFERENCE 3-TIER (1 FICHIER -> 8b / 12b / 16b EXACT) ===\n");
    for (int tier = 1; tier <= 3; tier++) {
        double t0 = now_sec();
        for (int it = 0; it < 20; it++) unpack_tier(&pt, N_EL, tier, W_t);
        double dt = (now_sec() - t0) / 20.0;
        double cos_s = cosine_sim_gemv(W, W_t, x);
        int exact = (memcmp(W, W_t, N_EL * 2) == 0);
        const char *sz = (tier == 1) ? "50.0% (8-bit)" : (tier == 2) ? "75.0% (12-bit)" : "100% (16-bit)";
        printf("  Tier %d [%-14s] : decode=%.2f GB/s | GEMV cos_sim=%.7f | memcmp==0: %s\n",
               tier, sz, (N_EL * 2.0 / 1e9) / dt, cos_s, exact ? "PASS" : "lossy-draft");
    }

    free(W); free(W_t); free(x);
    free(pt.tier1_hi); free(pt.tier2_mid4); free(pt.tier3_lo4);
    return 0;
}
