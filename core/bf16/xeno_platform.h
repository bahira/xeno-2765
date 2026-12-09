#ifndef XENO_PLATFORM_H
#define XENO_PLATFORM_H

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef _WIN32
#ifdef XENO_BUILDING_DLL
#define XENO_API __declspec(dllexport)
#else
#define XENO_API
#endif
#else
#define XENO_API __attribute__((visibility("default")))
#endif

static inline double xeno_now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static inline uint64_t xeno_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (uint64_t)(((double)cnt.QuadPart * 1e9) / (double)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

/* Pure ISO C99 aligned allocator (portable across GCC/Clang/MinGW/MSVC, -std=c99) */
static inline void *xeno_aligned_alloc(size_t alignment, size_t size) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (size == 0) size = alignment;
    void *raw = malloc(size + alignment + sizeof(void *));
    if (!raw) return NULL;
    uintptr_t addr = (uintptr_t)raw + sizeof(void *);
    uintptr_t aligned = (addr + (alignment - 1u)) & ~(uintptr_t)(alignment - 1u);
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}

static inline void xeno_aligned_free(void *ptr) {
    if (!ptr) return;
    free(((void **)ptr)[-1]);
}

#endif /* XENO_PLATFORM_H */
