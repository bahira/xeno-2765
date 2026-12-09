/*
 * core/xeno_xpv4_dll.c — Native C ABI DLL/SO wrapper for core/xeno_xpv4.h
 *
 * Compile on Windows (MinGW-w64 GCC):
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_xpv4_dll.c -o core/xeno_xpv4.dll -lm
 *
 * Compile on Linux:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -fPIC -Icore core/xeno_xpv4_dll.c -o core/libxeno_xpv4.so -lm
 */

#include <stdint.h>
#include <stdlib.h>

#include "xeno_xpv4.h"

#if defined(_WIN32)
#define XPV4_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define XPV4_API __attribute__((visibility("default")))
#else
#define XPV4_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

XPV4_API XenoXPv4Index *xpv4_create(
    const float *keys,
    uint32_t n,
    uint32_t d)
{
    if (!keys || n == 0u || d == 0u || d > XENO_XPV4_MAX_D) {
        return NULL;
    }
    XenoXPv4Index *idx = (XenoXPv4Index *)calloc(1u, sizeof(XenoXPv4Index));
    if (!idx) {
        return NULL;
    }
    if (xeno_xpv4_build(idx, keys, n, d) != 0) {
        free(idx);
        return NULL;
    }
    return idx;
}

XPV4_API void xpv4_free(XenoXPv4Index *idx)
{
    if (!idx) {
        return;
    }
    xeno_xpv4_free(idx);
    free(idx);
}

XPV4_API int xpv4_topk(
    const XenoXPv4Index *idx,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    uint32_t *out_indices,
    float *out_scores,
    XenoXPv4Stats *stats)
{
    if (!idx || !query || !out_indices || !out_scores || k <= 0) {
        return -1;
    }
    if ((uint32_t)k > idx->n) {
        k = (int)idx->n;
    }

    XenoXPv4Hit stack_hits[256];
    XenoXPv4Hit *hits = stack_hits;
    int heap_alloc = 0;
    if (k > 256) {
        hits = (XenoXPv4Hit *)malloc((size_t)k * sizeof(XenoXPv4Hit));
        if (!hits) {
            return -2;
        }
        heap_alloc = 1;
    }

    int got = xeno_xpv4_topk(idx, query, k, gamma, score_scale, hits, stats);
    if (got > 0) {
        for (int i = 0; i < got; i++) {
            out_indices[i] = hits[i].idx;
            out_scores[i]  = hits[i].score;
        }
    }

    if (heap_alloc) {
        free(hits);
    }
    return got;
}

XPV4_API int xpv4_softmax_o2(
    const XenoXPv4Index *idx,
    const float *query,
    const float *values,
    uint32_t dv,
    double beta,
    double delta_cut,
    int gamma,
    float score_scale,
    float *ev_out,
    XenoXPv4SoftmaxResult *res,
    XenoXPv4Stats *stats)
{
    return xeno_xpv4_softmax_o2(
        idx, query, values, dv, beta, delta_cut, gamma, score_scale, ev_out, res, stats);
}

XPV4_API int xpv4_dinkelbach(
    const XenoXPv4Index *idx,
    const float *q_a,
    const float *q_b,
    double c_offset,
    int max_iters,
    XenoXPv4DinkelbachResult *res,
    XenoXPv4Stats *stats)
{
    return xeno_xpv4_dinkelbach(
        idx, q_a, q_b, c_offset, max_iters, res, stats);
}

XPV4_API int xpv4_masked_topk(
    const XenoXPv4Index *idx,
    const float *query,
    const uint64_t *active_mask,
    int k,
    int gamma,
    float score_scale,
    uint32_t *out_indices,
    float *out_scores,
    XenoXPv4Stats *stats)
{
    if (!idx || !query || !active_mask || !out_indices || !out_scores || k <= 0) {
        return -1;
    }
    if ((uint32_t)k > idx->n) {
        k = (int)idx->n;
    }

    XenoXPv4Hit stack_hits[256];
    XenoXPv4Hit *hits = stack_hits;
    int heap_alloc = 0;
    if (k > 256) {
        hits = (XenoXPv4Hit *)malloc((size_t)k * sizeof(XenoXPv4Hit));
        if (!hits) {
            return -2;
        }
        heap_alloc = 1;
    }

    int got = xeno_xpv4_masked_topk(
        idx, query, active_mask, k, gamma, score_scale, hits, stats);
    if (got > 0) {
        for (int i = 0; i < got; i++) {
            out_indices[i] = hits[i].idx;
            out_scores[i]  = hits[i].score;
        }
    }

    if (heap_alloc) {
        free(hits);
    }
    return got;
}

#ifdef __cplusplus
}
#endif
