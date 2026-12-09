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

#define N_WEIGHTS 1048576  /* 1M poids BF16 = 2.00 MiB */
#define BLK_SIZE  256
#define N_GRID    512      /* Grille heightmap / terrain 512 x 512 FP32 = 1.00 MiB */

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; memcpy(&f, &u, 4); return f;
}
static inline uint32_t f32_to_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float bits_to_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static inline int32_t f32_to_ord(float x) {
    uint32_t u = f32_to_bits(x);
    return (u & 0x80000000u) ? (int32_t)(0x80000000u - u) : (int32_t)(u | 0x80000000u);
}
static inline float ord_to_f32(int32_t o) {
    uint32_t u = (uint32_t)o;
    uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (0x80000000u - u);
    return bits_to_f32(raw);
}

static uint64_t rng = 0x243F6A8885A308D3ULL;
static inline uint64_t xs64(void) { uint64_t x = rng; x ^= x<<13; x ^= x>>7; x ^= x<<17; return rng = x; }
static float rand_n(float s) {
    double u1 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xs64() >> 11)) / 9007199254740992.0;
    return (float)(s * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/* Neural-Git delta encoder: XOR bit-exact + sparse zero-run compression (memcmp == 0) */
static size_t encode_neural_git_delta(const uint16_t *w_base, const uint16_t *w_new, size_t n, uint8_t *dst) {
    size_t pos = 0;
    for (size_t off = 0; off < n; off += BLK_SIZE) {
        uint16_t xor_blk[BLK_SIZE];
        uint16_t nz = 0;
        for (int i = 0; i < BLK_SIZE; i++) {
            uint16_t xr = w_new[off + (size_t)i] ^ w_base[off + (size_t)i];
            xor_blk[i] = xr;
            if (xr != 0) nz++;
        }
        size_t sz_sparse = 1 + (BLK_SIZE / 8) + 2 + (size_t)nz * 2;
        if (sz_sparse < 1 + BLK_SIZE * 2) {
            dst[pos++] = 0x01;
            uint8_t *mp = dst + pos; pos += BLK_SIZE / 8;
            memset(mp, 0, BLK_SIZE / 8);
            memcpy(dst + pos, &nz, 2); pos += 2;
            uint16_t *nd = (uint16_t *)(dst + pos);
            size_t k = 0;
            for (int i = 0; i < BLK_SIZE; i++) {
                if (xor_blk[i] != 0) { mp[i >> 3] |= (uint8_t)(1u << (i & 7)); nd[k++] = xor_blk[i]; }
            }
            pos += k * 2;
        } else {
            dst[pos++] = 0x00;
            memcpy(dst + pos, xor_blk, BLK_SIZE * 2);
            pos += BLK_SIZE * 2;
        }
    }
    return pos;
}

static void decode_neural_git_delta(const uint16_t *w_base, const uint8_t *src, size_t n, uint16_t *w_out) {
    size_t pos = 0;
    for (size_t off = 0; off < n; off += BLK_SIZE) {
        uint8_t mode = src[pos++];
        uint16_t *ob = w_out + off;
        const uint16_t *bb = w_base + off;
        if (mode == 0x00) {
            for (int i = 0; i < BLK_SIZE; i++) {
                uint16_t xr; memcpy(&xr, src + pos + (size_t)i * 2, 2);
                ob[i] = bb[i] ^ xr;
            }
            pos += BLK_SIZE * 2;
        } else {
            const uint8_t *mp = src + pos; pos += BLK_SIZE / 8;
            uint16_t nz; memcpy(&nz, src + pos, 2); pos += 2;
            const uint16_t *ns = (const uint16_t *)(src + pos);
            pos += (size_t)nz * 2;
            memcpy(ob, bb, BLK_SIZE * 2);
            size_t k = 0;
            for (int bi = 0; bi < BLK_SIZE / 8; bi++) {
                uint32_t m = mp[bi];
                while (m) {
                    int bit = __builtin_ctz(m);
                    ob[bi * 8 + bit] ^= ns[k++];
                    m &= m - 1;
                }
            }
        }
    }
}

/* Symbolic surface predictor (SPEAR style) for heightmap / 3DGS depth surface */
static inline float spear_surface_pred(float u, float v) {
    /* Quadratic + sinusoidal ridge surface without libm sin/cos */
    float x = u * 2.0f - 1.0f;
    float y = v * 2.0f - 1.0f;
    float q = 0.45f * x * x - 0.30f * y * y + 0.15f * x * y;
    /* Minimax sin(3*pi*x) approximated on [-1, 1] by folded polynomial */
    float s = 3.1415927f * 3.0f * x;
    /* Wrap roughly into [-pi, pi] */
    while (s > 3.1415927f) s -= 6.2831853f;
    while (s < -3.1415927f) s += 6.2831853f;
    float s2 = s * s;
    float sin_s = s * (1.0f + s2 * (-0.16666667f + s2 * (0.0083333338f - s2 * 0.00019841270f)));
    return 10.0f + q + 0.25f * sin_s;
}

static size_t encode_zigzag_i32(const int32_t *d, size_t n, uint8_t *dst) {
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t zz = ((uint32_t)d[i] << 1) ^ (uint32_t)(d[i] >> 31);
        if (zz < 254u) dst[pos++] = (uint8_t)zz;
        else if (zz < 65536u) { dst[pos++] = 254u; uint16_t v = (uint16_t)zz; memcpy(dst + pos, &v, 2); pos += 2; }
        else { dst[pos++] = 255u; memcpy(dst + pos, &zz, 4); pos += 4; }
    }
    return pos;
}

static void decode_zigzag_i32(const uint8_t *src, size_t n, int32_t *d) {
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t tag = src[pos++];
        uint32_t zz;
        if (tag < 254u) zz = tag;
        else if (tag == 254u) { uint16_t v; memcpy(&v, src + pos, 2); pos += 2; zz = v; }
        else { memcpy(&zz, src + pos, 4); pos += 4; }
        d[i] = (int32_t)((zz >> 1) ^ (uint32_t)(-(int32_t)(zz & 1u)));
    }
}

int main(void) {
    /* 1. Neural-Git LoRA / Checkpoint fine-tuning delta (15% weights updated) */
    uint16_t *w_base = (uint16_t *)malloc(N_WEIGHTS * 2);
    uint16_t *w_new  = (uint16_t *)malloc(N_WEIGHTS * 2);
    uint16_t *w_rec  = (uint16_t *)malloc(N_WEIGHTS * 2);
    uint8_t  *d_buf  = (uint8_t *)malloc(N_WEIGHTS * 3);

    for (size_t i = 0; i < N_WEIGHTS; i++) {
        w_base[i] = fp32_to_bf16(rand_n(0.02f));
        float dw = ((xs64() % 100ULL) < 15ULL) ? rand_n(0.002f) : 0.0f;
        w_new[i]  = fp32_to_bf16(bf16_to_fp32(w_base[i]) + dw);
    }

    double t0 = now_sec();
    size_t d_sz = encode_neural_git_delta(w_base, w_new, N_WEIGHTS, d_buf);
    double t1 = now_sec();
    decode_neural_git_delta(w_base, d_buf, N_WEIGHTS, w_rec);
    double t2 = now_sec();
    int git_ok = (memcmp(w_new, w_rec, N_WEIGHTS * 2) == 0);

    printf("=== V6.1A : NEURAL-GIT BIT-EXACT DELTA (1M BF16 = 2.00 MiB, 15%% UPDATED) ===\n");
    printf("  Delta Size : %.2f KiB (ratio %.2f%% of full checkpoint) | enc=%.2f GB/s | dec=%.2f GB/s\n",
           (double)d_sz / 1024.0, 100.0 * (double)d_sz / (double)(N_WEIGHTS * 2),
           (N_WEIGHTS * 2.0 / 1e9) / (t1 - t0), (N_WEIGHTS * 2.0 / 1e9) / (t2 - t1));
    printf("  Bit-exact  : %s (memcmp == 0)\n\n", git_ok ? "PASS" : "FAIL");

    /* 2. SPEAR Symbolic Terrain/3DGS Surface Predictor + ULP Residuals */
    const size_t gn = N_GRID * N_GRID;
    float *hm = (float *)malloc(gn * 4), *hm_dec = (float *)malloc(gn * 4);
    int32_t *res = (int32_t *)malloc(gn * 4);
    uint8_t *c_raw_delta = (uint8_t *)malloc(gn * 5);
    uint8_t *c_spear     = (uint8_t *)malloc(gn * 5);

    for (size_t y = 0; y < N_GRID; y++) {
        for (size_t x = 0; x < N_GRID; x++) {
            float u = (float)x / (float)(N_GRID - 1);
            float v = (float)y / (float)(N_GRID - 1);
            float exact = spear_surface_pred(u, v);
            int32_t noise = (int32_t)(xs64() % 5ULL) - 2;
            hm[y * N_GRID + x] = ord_to_f32(f32_to_ord(exact) + noise);
        }
    }

    int32_t prev = 0;
    for (size_t i = 0; i < gn; i++) { int32_t o = f32_to_ord(hm[i]); res[i] = o - prev; prev = o; }
    size_t sz_plain = encode_zigzag_i32(res, gn, c_raw_delta);

    for (size_t y = 0; y < N_GRID; y++) {
        for (size_t x = 0; x < N_GRID; x++) {
            float u = (float)x / (float)(N_GRID - 1);
            float v = (float)y / (float)(N_GRID - 1);
            size_t idx = y * N_GRID + x;
            res[idx] = f32_to_ord(hm[idx]) - f32_to_ord(spear_surface_pred(u, v));
        }
    }
    size_t sz_pred = encode_zigzag_i32(res, gn, c_spear);
    decode_zigzag_i32(c_spear, gn, res);
    for (size_t y = 0; y < N_GRID; y++) {
        for (size_t x = 0; x < N_GRID; x++) {
            float u = (float)x / (float)(N_GRID - 1);
            float v = (float)y / (float)(N_GRID - 1);
            size_t idx = y * N_GRID + x;
            hm_dec[idx] = ord_to_f32(f32_to_ord(spear_surface_pred(u, v)) + res[idx]);
        }
    }
    int surf_ok = (memcmp(hm, hm_dec, gn * 4) == 0);

    printf("=== V6.1B : SPEAR SYMBOLIC SURFACE + ULP RESIDUALS (512x512 FP32 = 1.00 MiB) ===\n");
    printf("  Plain Delta-ULP : %.2f KiB (%.2f%%) -> SPEAR+ULP: %.2f KiB (%.2f%% | %.2fx smaller)\n",
           (double)sz_plain / 1024.0, 100.0 * (double)sz_plain / (double)(gn * 4),
           (double)sz_pred / 1024.0,  100.0 * (double)sz_pred / (double)(gn * 4),
           (double)sz_plain / (double)sz_pred);
    printf("  Bit-exact       : %s (memcmp == 0)\n", surf_ok ? "PASS" : "FAIL");

    free(w_base); free(w_new); free(w_rec); free(d_buf);
    free(hm); free(hm_dec); free(res); free(c_raw_delta); free(c_spear);
    return (git_ok && surf_ok) ? 0 : 1;
}
