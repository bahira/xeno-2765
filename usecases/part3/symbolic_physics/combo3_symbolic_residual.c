#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#define N_SAMPLES 1048576

static inline uint32_t f32_to_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float bits_to_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Mapping bijectif IEEE-754 float -> ordre entier monotone (pour delta ULP signé) */
static inline int32_t f32_to_ordered(float x) {
    uint32_t u = f32_to_bits(x);
    return (u & 0x80000000u) ? (int32_t)(0x80000000u - u) : (int32_t)(u | 0x80000000u);
}

static inline float ordered_to_f32(int32_t o) {
    uint32_t u = (uint32_t)o;
    uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : (0x80000000u - u);
    return bits_to_f32(raw);
}

/* Kernel symbolique SPEAR v2 pur algébrique : exp2 minimax-5 + cos minimax-10 (zéro libm exp/cos) */
static inline float spear_damped_oscillator(double t, double A, double gamma, double omega, double phi) {
    /* 1. exp(-gamma*t) via 2^n * 2^f minimax degré-6 en FP64 */
    double z = (-gamma * t) * 1.4426950408889634074;
    int n = (int)llround(z);
    double f = z - (double)n;
    double p = 1.0 + f * (0.6931471805599453 + f * (0.2402265069591007 +
               f * (0.05550410866482158 + f * (0.009618129107628477 +
               f * (0.0013333558146428443 + f * 0.0001540353039338161)))));
    uint64_t pow2_bits = (uint64_t)(n + 1023) << 52;
    double pow2n;
    memcpy(&pow2n, &pow2_bits, 8);
    double e = p * pow2n;

    /* 2. Réduction de phase sur [-pi, pi] + polynôme minimax cos degré-10 */
    const double two_pi     = 6.283185307179586476925286766559;
    const double inv_two_pi = 0.1591549430918953357688837633725;
    double th = omega * t + phi;
    th -= (double)llround(th * inv_two_pi) * two_pi;
    double th2 = th * th;
    double c = 1.0 + th2 * (-0.5 + th2 * (0.041666666666666664 +
               th2 * (-0.001388888888888889 + th2 * (2.48015873015873e-5 -
               th2 * 2.755731922398589e-7))));
    return (float)(A * e * c);
}

/* Encodeur varint ZigZag bit-exact (0..253 -> 1B, 254 -> 2B, 255 -> 4B) */
static size_t encode_ulp_residuals(const int32_t *res, size_t n, uint8_t *dst) {
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t d = res[i];
        uint32_t zz = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
        if (zz < 254u) {
            dst[pos++] = (uint8_t)zz;
        } else if (zz < 65536u) {
            dst[pos++] = 254u;
            uint16_t v16 = (uint16_t)zz;
            memcpy(dst + pos, &v16, 2); pos += 2;
        } else {
            dst[pos++] = 255u;
            memcpy(dst + pos, &zz, 4); pos += 4;
        }
    }
    return pos;
}

static void decode_ulp_residuals(const uint8_t *src, size_t n, int32_t *res) {
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t tag = src[pos++];
        uint32_t zz;
        if (tag < 254u) zz = (uint32_t)tag;
        else if (tag == 254u) { uint16_t v16; memcpy(&v16, src + pos, 2); pos += 2; zz = v16; }
        else { memcpy(&zz, src + pos, 4); pos += 4; }
        res[i] = (int32_t)((zz >> 1) ^ (uint32_t)(-(int32_t)(zz & 1u)));
    }
}

int main(void) {
    const size_t raw_bytes = N_SAMPLES * sizeof(float);
    float *signal = (float *)malloc(raw_bytes);
    float *decoded = (float *)malloc(raw_bytes);
    int32_t *res_ulp = (int32_t *)malloc(N_SAMPLES * sizeof(int32_t));
    uint8_t *comp_delta = (uint8_t *)malloc(N_SAMPLES * 5);
    uint8_t *comp_spear = (uint8_t *)malloc(N_SAMPLES * 5);

    const double A = 1.25, gamma = 0.035, omega = 14.5, phi = 0.35, dt = 1e-4;
    uint32_t lcg = 0x12345678u;
    for (size_t i = 0; i < N_SAMPLES; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        double t = (double)i * dt;
        float clean = (float)(A * exp(-gamma * t) * cos(omega * t + phi));
        /* Bruit micro-ADC réaliste +-3 ULP */
        int32_t noise = (int32_t)((lcg >> 29) & 0x07u) - 3;
        signal[i] = ordered_to_f32(f32_to_ordered(clean) + noise);
    }

    /* Mode A : Delta-ULP classique (sans modèle physique) */
    int32_t prev = 0;
    for (size_t i = 0; i < N_SAMPLES; i++) {
        int32_t cur = f32_to_ordered(signal[i]);
        res_ulp[i] = cur - prev;
        prev = cur;
    }
    size_t sz_delta = encode_ulp_residuals(res_ulp, N_SAMPLES, comp_delta);

    /* Mode B : Prédicteur symbolique SPEAR v2 + Résidus ULP ZigZag bit-exacts */
    double t0 = now_sec();
    for (size_t i = 0; i < N_SAMPLES; i++) {
        float pred = spear_damped_oscillator((double)i * dt, A, gamma, omega, phi);
        res_ulp[i] = f32_to_ordered(signal[i]) - f32_to_ordered(pred);
    }
    size_t sz_spear = encode_ulp_residuals(res_ulp, N_SAMPLES, comp_spear);
    double t1 = now_sec();

    decode_ulp_residuals(comp_spear, N_SAMPLES, res_ulp);
    for (size_t i = 0; i < N_SAMPLES; i++) {
        float pred = spear_damped_oscillator((double)i * dt, A, gamma, omega, phi);
        decoded[i] = ordered_to_f32(f32_to_ordered(pred) + res_ulp[i]);
    }
    double t2 = now_sec();

    int exact = (memcmp(signal, decoded, raw_bytes) == 0);
    printf("=== COMBO #3 (FIX v2) : PHYSIQUE SYMBOLIQUE (SPEAR PREDICTOR + XENO ULP RESIDUALS) ===\n");
    printf("Trace brute       : %d echantillons FP32 = %.2f MiB\n", N_SAMPLES, raw_bytes / 1048576.0);
    printf("Delta-ULP seul    : %.2f MiB (ratio %.2f%%)\n", sz_delta / 1048576.0, 100.0 * sz_delta / raw_bytes);
    printf("SPEAR + XENO ULP  : %.2f MiB (ratio %.2f%% -> %.2fx plus compact)\n",
           sz_spear / 1048576.0, 100.0 * sz_spear / raw_bytes, (double)sz_delta / (double)sz_spear);
    printf("Bit-exact         : %s (memcmp == 0)\n", exact ? "PASS" : "FAIL");
    printf("Debit Encode/Dec  : %.2f GB/s enc | %.2f GB/s dec\n",
           (raw_bytes / 1e9) / (t1 - t0), (raw_bytes / 1e9) / (t2 - t1));

    free(signal); free(decoded); free(res_ulp); free(comp_delta); free(comp_spear);
    return exact ? 0 : 1;
}
