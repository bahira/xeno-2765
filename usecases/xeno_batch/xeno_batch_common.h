// xeno_batch_common.h - platform shims for the Batch E/F experiments.
// Same source builds on Linux and Windows; only the OS primitives differ.
#ifndef XENO_BATCH_COMMON_H
#define XENO_BATCH_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <immintrin.h>

// 32-byte aligned allocation; the matching free must be afree().
#ifdef _WIN32
static void* amalloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static void  afree(void* p) { _aligned_free(p); }
#define explicit_bzero(p, n) SecureZeroMemory((p), (n))
#else
static void* amalloc(size_t n, size_t a) { void* p; if (posix_memalign(&p, a, n)) return NULL; return p; }
static void  afree(void* p) { free(p); }
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// clock_gettime is available on MinGW-w64 and on Linux.
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline int16_t bf16_smant(uint16_t h) {
    int e = (h >> 7) & 0xFF;
    if (e == 0 || e == 255) return 0;
    int s = (h >> 15) & 1;
    int m = 128 + (h & 0x7F);
    return (int16_t)(s ? -m : m);
}

static uint64_t xb_rng = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xb_xorshift64(void) {
    uint64_t x = xb_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return xb_rng = x;
}
static inline double xb_rand_uni(void) {
    return (xb_xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}
static inline double xb_rand_norm(double sd) {
    double u1 = xb_rand_uni() + 1e-12, u2 = xb_rand_uni();
    return sd * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

// UB-safe IEEE-754 <-> signed-magnitude bijection (Z/2^32).
static inline int32_t phi32(uint32_t u) {
    uint32_t m = u & 0x7FFFFFFFU;
    return (u >> 31) ? (int32_t)(0U - m - 1U) : (int32_t)m;
}
static inline uint32_t inv_phi32(int32_t v) {
    if (v >= 0) return (uint32_t)v;
    return 0x80000000U | (~(uint32_t)v);
}

#endif
