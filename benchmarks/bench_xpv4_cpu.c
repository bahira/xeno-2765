/*
 * benchmarks/bench_xpv4_cpu.c — Standalone Verification & CPU Benchmark Driver for core/xeno_xpv4.h
 *
 * Compile (MinGW GCC / Linux GCC):
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -std=c99 \
 *       -Icore benchmarks/bench_xpv4_cpu.c -o bin/bench_xpv4_cpu.exe -lm
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#include "xeno_xpv4.h"

/* ============================================================================
 * High-Resolution Timer & Deterministic PRNG (xoshiro128** / SplitMix64)
 * ============================================================================ */

static double now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static void rng_seed(uint64_t s) {
    rng_state = s ? s : 0x9E3779B97F4A7C15ULL;
}

static uint64_t rng_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rng_f32(void) {
    /* uniform in [-1, 1] */
    return (float)((double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void normalize_vec(float *v, uint32_t d) {
    double s = 0.0;
    for (uint32_t i = 0; i < d; i++) s += (double)v[i] * (double)v[i];
    double inv = 1.0 / (sqrt(s) + 1e-12);
    for (uint32_t i = 0; i < d; i++) v[i] = (float)((double)v[i] * inv);
}

/* ============================================================================
 * Fair Multi-Threaded AVX2 Brute-Force Baselines & FP64 Oracles
 * ============================================================================ */

static void brute_simd_topk(
    const XenoXPv4Index *idx,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits)
{
    double scale_d = (score_scale > 0.0f) ? (double)score_scale : (1.0 / sqrt((double)idx->d));
    float  scale_f = (float)scale_d;
    float q_pad[XENO_XPV4_MAX_D];
    for (uint32_t i = 0; i < idx->d; i++) q_pad[i] = query[i];
    for (uint32_t i = idx->d; i < idx->d_pad; i++) q_pad[i] = 0.0f;

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif
    XenoXPv4Hit *t_heaps = (XenoXPv4Hit *)malloc((size_t)max_threads * (size_t)k * sizeof(XenoXPv4Hit));
    int *t_hn = (int *)calloc((size_t)max_threads, sizeof(int));

    #pragma omp parallel
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoXPv4Hit *my_heap = t_heaps + (size_t)tid * (size_t)k;
        int my_hn = 0;
        float scores[XENO_XPV4_CHUNK];

        #pragma omp for schedule(dynamic, 16)
        for (int64_t c = 0; c < (int64_t)idx->n_chunks; c++) {
            uint32_t cs = (uint32_t)c * XENO_XPV4_CHUNK;
            uint32_t cl = (cs + XENO_XPV4_CHUNK <= idx->n) ? XENO_XPV4_CHUNK : (idx->n - cs);
            xeno_xpv4_eval_chunk(idx, cs, cl, q_pad, gamma, scale_f, scores);
            for (uint32_t j = 0; j < cl; j++) {
                xeno_xpv4_heap_push(my_heap, &my_hn, k, scores[j], cs + j);
            }
        }
        t_hn[tid] = my_hn;
    }

    int out_n = 0;
    for (int t = 0; t < max_threads; t++) {
        const XenoXPv4Hit *th = t_heaps + (size_t)t * (size_t)k;
        for (int i = 0; i < t_hn[t]; i++) {
            xeno_xpv4_heap_push(out_hits, &out_n, k, th[i].score, th[i].idx);
        }
    }
    xeno_xpv4_sort_hits_desc(out_hits, out_n);
    free(t_heaps);
    free(t_hn);
}

static void brute_oracle_softmax_fp64(
    const XenoXPv4Index *idx,
    const float *query,
    const float *values,
    uint32_t dv,
    double beta,
    int gamma,
    float score_scale,
    float *ev_out,
    XenoXPv4SoftmaxResult *res)
{
    uint32_t n = idx->n;
    uint32_t d = idx->d;
    uint32_t d_pad = idx->d_pad;
    uint32_t eff_dv = values ? dv : d;
    uint32_t v_stride = values ? dv : d_pad;
    const float *v_base = values ? values : idx->keys;
    double scale_d = (score_scale > 0.0f) ? (double)score_scale : (1.0 / sqrt((double)d));

    double *all_scores = (double *)malloc((size_t)n * sizeof(double));
    double m_star = -DBL_MAX;
    uint32_t best_idx = 0u;

    #pragma omp parallel
    {
        double loc_m = -DBL_MAX;
        uint32_t loc_i = 0u;
        #pragma omp for schedule(static)
        for (int64_t t = 0; t < (int64_t)n; t++) {
            const float *kt = idx->keys + (size_t)t * d_pad;
            double dot = 0.0;
            double n2 = 0.0;
            for (uint32_t i = 0; i < d; i++) {
                double kv = (double)kt[i];
                dot += (double)query[i] * kv;
                if (gamma) n2 += kv * kv;
            }
            double sc = (gamma ? (dot - 0.5 * n2) : dot) * scale_d;
            all_scores[t] = sc;
            if (sc > loc_m || (sc == loc_m && (uint32_t)t < loc_i)) {
                loc_m = sc;
                loc_i = (uint32_t)t;
            }
        }
        #pragma omp critical
        {
            if (loc_m > m_star || (loc_m == m_star && loc_i < best_idx)) {
                m_star = loc_m;
                best_idx = loc_i;
            }
        }
    }

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif
    double *t_ev = ev_out ? (double *)calloc((size_t)max_threads * (size_t)eff_dv, sizeof(double)) : NULL;
    double sum_z = 0.0;
    double sum_wdiff = 0.0;

    #pragma omp parallel reduction(+:sum_z,sum_wdiff)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        double *my_ev = t_ev ? (t_ev + (size_t)tid * (size_t)eff_dv) : NULL;
        #pragma omp for schedule(static)
        for (int64_t t = 0; t < (int64_t)n; t++) {
            double diff = beta * (all_scores[t] - m_star);
            double w = exp(diff);
            sum_z += w;
            sum_wdiff += w * diff;
            if (my_ev) {
                const float *vt = v_base + (size_t)t * v_stride;
                for (uint32_t i = 0; i < eff_dv; i++) my_ev[i] += w * (double)vt[i];
            }
        }
    }

    double inv_z = 1.0 / sum_z;
    if (ev_out && t_ev) {
        for (uint32_t i = 0; i < eff_dv; i++) {
            double acc = 0.0;
            for (int t = 0; t < max_threads; t++) acc += t_ev[(size_t)t * (size_t)eff_dv + i];
            ev_out[i] = (float)(acc * inv_z);
        }
    }
    free(t_ev);
    free(all_scores);

    double ln_z_sh = log(sum_z);
    double ent = ln_z_sh - sum_wdiff * inv_z;
    if (ent < 0.0) ent = 0.0;
    res->m_star   = (float)m_star;
    res->best_idx = best_idx;
    res->ln_z     = beta * m_star + ln_z_sh;
    res->entropy  = ent;
    res->n_eff    = exp(ent);
    res->surviving_vecs = n;
}

static void brute_oracle_dinkelbach(
    const XenoXPv4Index *idx,
    const float *q_a,
    const float *q_b,
    double c_offset,
    XenoXPv4DinkelbachResult *res)
{
    uint32_t n = idx->n;
    uint32_t d = idx->d;
    uint32_t d_pad = idx->d_pad;
    double best_r = -DBL_MAX;
    uint32_t best_i = 0u;

    #pragma omp parallel
    {
        double loc_r = -DBL_MAX;
        uint32_t loc_i = 0u;
        #pragma omp for schedule(static)
        for (int64_t t = 0; t < (int64_t)n; t++) {
            const float *kt = idx->keys + (size_t)t * d_pad;
            double num = 0.0, den = c_offset;
            for (uint32_t i = 0; i < d; i++) {
                double kv = (double)kt[i];
                num += (double)q_a[i] * kv;
                den += (double)q_b[i] * kv;
            }
            double r = num / den;
            if (r > loc_r) { loc_r = r; loc_i = (uint32_t)t; }
        }
        #pragma omp critical
        {
            if (loc_r > best_r) { best_r = loc_r; best_i = loc_i; }
        }
    }
    res->best_idx   = best_i;
    res->best_ratio = best_r;
    res->iterations = 1;
}

static void brute_simd_masked_topk(
    const XenoXPv4Index *idx,
    const float *query,
    const uint64_t *active_mask,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits)
{
    uint32_t d = idx->d;
    uint32_t d_pad = idx->d_pad;
    double scale_d = (score_scale > 0.0f) ? (double)score_scale : (1.0 / sqrt((double)d));
    float  scale_f = (float)scale_d;

    float q_pad[XENO_XPV4_MAX_D];
    uint32_t mask_u32[XENO_XPV4_MAX_D];
    for (uint32_t i = 0; i < d; i++) {
        int on = (int)((active_mask[i >> 6] >> (i & 63u)) & 1ULL);
        q_pad[i] = on ? query[i] : 0.0f;
        mask_u32[i] = on ? 0xFFFFFFFFu : 0u;
    }
    for (uint32_t i = d; i < d_pad; i++) { q_pad[i] = 0.0f; mask_u32[i] = 0u; }

    if (gamma == 0) {
        brute_simd_topk(idx, q_pad, k, 0, score_scale, out_hits);
        return;
    }

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif
    XenoXPv4Hit *t_heaps = (XenoXPv4Hit *)malloc((size_t)max_threads * (size_t)k * sizeof(XenoXPv4Hit));
    int *t_hn = (int *)calloc((size_t)max_threads, sizeof(int));

    #pragma omp parallel
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoXPv4Hit *my_heap = t_heaps + (size_t)tid * (size_t)k;
        int my_hn = 0;
        float scores[XENO_XPV4_CHUNK];

        #pragma omp for schedule(dynamic, 16)
        for (int64_t c = 0; c < (int64_t)idx->n_chunks; c++) {
            uint32_t cs = (uint32_t)c * XENO_XPV4_CHUNK;
            uint32_t cl = (cs + XENO_XPV4_CHUNK <= idx->n) ? XENO_XPV4_CHUNK : (idx->n - cs);
            xeno_xpv4_eval_masked_l2_chunk(idx, cs, cl, q_pad, mask_u32, scale_f, scores);
            for (uint32_t j = 0; j < cl; j++) {
                xeno_xpv4_heap_push(my_heap, &my_hn, k, scores[j], cs + j);
            }
        }
        t_hn[tid] = my_hn;
    }

    int out_n = 0;
    for (int t = 0; t < max_threads; t++) {
        const XenoXPv4Hit *th = t_heaps + (size_t)t * (size_t)k;
        for (int i = 0; i < t_hn[t]; i++) {
            xeno_xpv4_heap_push(out_hits, &out_n, k, th[i].score, th[i].idx);
        }
    }
    xeno_xpv4_sort_hits_desc(out_hits, out_n);
    free(t_heaps);
    free(t_hn);
}

/* ============================================================================
 * Dataset Generators
 * ============================================================================ */

/* Clustered manifold: K_c contiguous clusters (tight spatial locality) + planted query needle */
static void gen_clustered(float *keys, uint32_t n, uint32_t d, uint32_t n_clusters, float sigma,
                          float *query_out, uint32_t *needle_idx_out)
{
    float *centers = (float *)malloc((size_t)n_clusters * d * sizeof(float));
    for (uint32_t c = 0; c < n_clusters; c++) {
        for (uint32_t i = 0; i < d; i++) centers[(size_t)c * d + i] = rng_f32();
        normalize_vec(centers + (size_t)c * d, d);
    }
    for (uint32_t t = 0; t < n; t++) {
        uint32_t c = (uint32_t)((uint64_t)t * n_clusters / n);
        float *dst = keys + (size_t)t * d;
        const float *cen = centers + (size_t)c * d;
        for (uint32_t i = 0; i < d; i++) dst[i] = cen[i] + sigma * rng_f32();
        normalize_vec(dst, d);
    }
    uint32_t needle = (n * 7u) / 13u + 17u;
    if (needle >= n) needle = n - 1u;
    /* Plant a salient needle aligned with query */
    for (uint32_t i = 0; i < d; i++) query_out[i] = keys[(size_t)needle * d + i] + 0.01f * rng_f32();
    normalize_vec(query_out, d);
    /* Boost needle slightly (scale 1.6) to represent a high-salience token */
    for (uint32_t i = 0; i < d; i++) keys[(size_t)needle * d + i] = 1.6f * query_out[i];
    if (needle_idx_out) *needle_idx_out = needle;
    free(centers);
}

/* Isotropic random unit-sphere vectors */
static void gen_isotropic(float *keys, uint32_t n, uint32_t d, float *query_out) {
    for (uint32_t t = 0; t < n; t++) {
        float *dst = keys + (size_t)t * d;
        for (uint32_t i = 0; i < d; i++) dst[i] = rng_f32();
        normalize_vec(dst, d);
    }
    uint32_t pick = (n / 3u) + 5u;
    if (pick >= n) pick = n - 1u;
    for (uint32_t i = 0; i < d; i++) query_out[i] = keys[(size_t)pick * d + i] + 0.02f * rng_f32();
    normalize_vec(query_out, d);
}

/* ============================================================================
 * Correctness Verification Suite
 * ============================================================================ */

static int verify_hits_exact(const XenoXPv4Hit *a, const XenoXPv4Hit *b, int k) {
    for (int i = 0; i < k; i++) {
        float diff = fabsf(a[i].score - b[i].score);
        if (diff > 1e-5f * (1.0f + fabsf(b[i].score))) return 0;
        if (a[i].idx != b[i].idx && diff > 1e-6f) return 0;
    }
    return 1;
}

static int run_correctness_suite(void) {
    printf("=== [1] CORRECTNESS VERIFICATION SUITE ===\n");
    rng_seed(20261208ULL);

    /* Use non-power-of-two N=65537 to stress tail chunks & tail Super-Pages */
    const uint32_t N_TEST = 65537u;
    const uint32_t D_TEST = 64u;
    float *keys = (float *)malloc((size_t)N_TEST * D_TEST * sizeof(float));
    float *vals = (float *)malloc((size_t)N_TEST * D_TEST * sizeof(float));
    float query[64];
    uint32_t needle = 0;
    gen_clustered(keys, N_TEST, D_TEST, 256u, 0.05f, query, &needle);
    /* Vary norms on 10% of vectors to stress isometric L2 bound */
    for (uint32_t t = 0; t < N_TEST; t += 10u) {
        float scale = 0.5f + 1.5f * fabsf(rng_f32());
        for (uint32_t i = 0; i < D_TEST; i++) keys[(size_t)t * D_TEST + i] *= scale;
    }
    for (size_t i = 0; i < (size_t)N_TEST * D_TEST; i++) vals[i] = rng_f32();

    XenoXPv4Index idx;
    int rc = xeno_xpv4_build(&idx, keys, N_TEST, D_TEST);
    if (rc != 0) { printf("FAIL: build rc=%d\n", rc); return 1; }

    /* 1A. Bound Admissibility (0 violations across all chunks, gamma=0 and gamma=1) */
    {
        XenoXPv4PreparedQuery pq;
        xeno_xpv4_prepare_query(&pq, query, D_TEST, idx.d_pad);
        double scale_d = 1.0 / sqrt((double)D_TEST);
        float  scale_f = (float)scale_d;
        uint64_t viol_ip = 0, viol_l2 = 0;
        float scores[XENO_XPV4_CHUNK];
        for (uint32_t c = 0; c < idx.n_chunks; c++) {
            const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(idx.chunk_slab, idx.block_stride, c);
            float ub0 = xeno_xpv4_block_ub(idx.chunk_slab, idx.block_stride, c, &pq, 0, scale_d);
            xeno_xpv4_eval_chunk(&idx, cm->start, cm->len, pq.q_pad, 0, scale_f, scores);
            for (uint32_t j = 0; j < cm->len; j++) if (scores[j] > ub0) viol_ip++;

            float ub1 = xeno_xpv4_block_ub(idx.chunk_slab, idx.block_stride, c, &pq, 1, scale_d);
            xeno_xpv4_eval_chunk(&idx, cm->start, cm->len, pq.q_pad, 1, scale_f, scores);
            for (uint32_t j = 0; j < cm->len; j++) if (scores[j] > ub1) viol_l2++;
        }
        printf("  [1A] Bound admissibility (N=%u, %u chunks): viol_IP=%llu viol_L2=%llu -> %s\n",
               N_TEST, idx.n_chunks, (unsigned long long)viol_ip, (unsigned long long)viol_l2,
               (viol_ip == 0 && viol_l2 == 0) ? "PASS" : "FAIL");
        if (viol_ip != 0 || viol_l2 != 0) return 1;
    }

    /* 1B. Exact Top-K (K=1, 8, 16; gamma=0 & gamma=1; 0 misses) */
    {
        int ks[3] = {1, 8, 16};
        for (int g = 0; g <= 1; g++) {
            for (int ki = 0; ki < 3; ki++) {
                int k = ks[ki];
                XenoXPv4Hit ref[16], got[16];
                XenoXPv4Stats st;
                brute_simd_topk(&idx, query, k, g, 0.0f, ref);
                int n_got = xeno_xpv4_topk(&idx, query, k, g, 0.0f, got, &st);
                int ok = (n_got == k) && verify_hits_exact(got, ref, k);
                double pruned = 100.0 * (1.0 - (double)st.chunks_opened / (double)st.chunks_total);
                printf("  [1B] Top-%-2d (gamma=%d): top1=#%u (%.6f) pruned=%.2f%% -> %s\n",
                       k, g, got[0].idx, got[0].score, pruned, ok ? "PASS" : "FAIL");
                if (!ok) return 1;
            }
        }
    }

    /* 1C. Non-32-aligned dimension test (D=48, N=8195) */
    {
        const uint32_t N48 = 8195u, D48 = 48u;
        float *k48 = (float *)malloc((size_t)N48 * D48 * sizeof(float));
        float q48[48];
        gen_clustered(k48, N48, D48, 64u, 0.05f, q48, NULL);
        XenoXPv4Index idx48;
        if (xeno_xpv4_build(&idx48, k48, N48, D48) != 0) return 1;
        XenoXPv4Hit ref[8], got[8];
        brute_simd_topk(&idx48, q48, 8, 1, 0.0f, ref);
        xeno_xpv4_topk(&idx48, q48, 8, 1, 0.0f, got, NULL);
        int ok = verify_hits_exact(got, ref, 8);
        printf("  [1C] Non-aligned D=48 (d_pad=%u, N=%u, gamma=1): -> %s\n",
               idx48.d_pad, N48, ok ? "PASS" : "FAIL");
        xeno_xpv4_free(&idx48);
        free(k48);
        if (!ok) return 1;
    }

    /* 1D. Exact Two-Pass Thermal Window O2 Softmax vs FP64 Oracle
     * Test both diffuse (beta=24) and sharp thermal-window pruning (beta=160, dcut=28) regimes. */
    {
        double betas[2] = {24.0, 160.0};
        for (int bi = 0; bi < 2; bi++) {
            for (int g = 0; g <= 1; g++) {
                double beta = betas[bi];
                double dcut = 28.0;
                float ev_ref[64], ev_got[64];
                XenoXPv4SoftmaxResult r_ref, r_got;
                memset(&r_ref, 0, sizeof(r_ref));
                memset(&r_got, 0, sizeof(r_got));
                XenoXPv4Stats st;
                memset(&st, 0, sizeof(st));
                brute_oracle_softmax_fp64(&idx, query, vals, D_TEST, beta, g, 0.0f, ev_ref, &r_ref);
                int s_rc = xeno_xpv4_softmax_o2(&idx, query, vals, D_TEST, beta, dcut, g, 0.0f, ev_got, &r_got, &st);
                double max_ev_err = 0.0;
                for (uint32_t i = 0; i < D_TEST; i++) {
                    double e = fabs((double)ev_got[i] - (double)ev_ref[i]);
                    if (e > max_ev_err) max_ev_err = e;
                }
                double lnz_err  = fabs(r_got.ln_z - r_ref.ln_z);
                double ent_err  = fabs(r_got.entropy - r_ref.entropy);
                double neff_rel = fabs(r_got.n_eff - r_ref.n_eff) / (1.0 + fabs(r_ref.n_eff));
                int ok = (s_rc == 0) && (r_got.best_idx == r_ref.best_idx)
                      && (max_ev_err < 1e-5) && (lnz_err < 1e-5)
                      && (ent_err < 1e-5) && (neff_rel < 1e-5);
                printf("  [1D] O2 Softmax (gamma=%d, beta=%.0f, dcut=%.0f): "
                       "max|dEV|=%.2e |dlnZ|=%.2e |dS|=%.2e rel|dNeff|=%.2e (Neff=%.2f, surv=%llu) -> %s\n",
                       g, beta, dcut, max_ev_err, lnz_err, ent_err, neff_rel,
                       r_got.n_eff, (unsigned long long)r_got.surviving_vecs, ok ? "PASS" : "FAIL");
                if (!ok) return 1;
            }
        }
    }

    /* 1E. Parametric Dinkelbach Fractional Lifting vs FP64 Oracle */
    {
        float q_a[64], q_b[64];
        for (uint32_t i = 0; i < D_TEST; i++) {
            q_a[i] = query[i];
            q_b[i] = 0.3f * rng_f32();
        }
        normalize_vec(q_b, D_TEST);
        double c_off = 5.0; /* guarantees <Q_B, K_t> + c > 0 strictly */

        XenoXPv4DinkelbachResult d_ref, d_got;
        memset(&d_ref, 0, sizeof(d_ref));
        memset(&d_got, 0, sizeof(d_got));
        XenoXPv4Stats st;
        memset(&st, 0, sizeof(st));
        brute_oracle_dinkelbach(&idx, q_a, q_b, c_off, &d_ref);
        int d_rc = xeno_xpv4_dinkelbach(&idx, q_a, q_b, c_off, 16, &d_got, &st);
        double r_err = fabs(d_got.best_ratio - d_ref.best_ratio);
        int ok = (d_rc == 0) && (d_got.best_idx == d_ref.best_idx) && (r_err < 1e-6);
        printf("  [1E] Dinkelbach fractional: idx=#%u (ref #%u) ratio=%.6f err=%.2e iters=%d -> %s\n",
               d_got.best_idx, d_ref.best_idx, d_got.best_ratio, r_err, d_got.iterations,
               ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }

    /* 1F. Active-Mask Sub-Query Marginalization (zero rebuild) */
    {
        uint64_t masks[3] = {
            0xAAAAAAAAAAAAAAAAULL, /* 32/64 alternating dims */
            0x0000FFFF0000FFFFULL, /* 32/64 block dims */
            0x0101010101010101ULL  /* 8/64 sparse dims */
        };
        for (int g = 0; g <= 1; g++) {
            for (int mi = 0; mi < 3; mi++) {
                XenoXPv4Hit ref[8], got[8];
                XenoXPv4Stats st;
                brute_simd_masked_topk(&idx, query, &masks[mi], 8, g, 0.0f, ref);
                int n_got = xeno_xpv4_masked_topk(&idx, query, &masks[mi], 8, g, 0.0f, got, &st);
                int ok = (n_got == 8) && verify_hits_exact(got, ref, 8);
                double pruned = 100.0 * (1.0 - (double)st.chunks_opened / (double)st.chunks_total);
                printf("  [1F] Active-Mask (gamma=%d, mask#%d): top1=#%u pruned=%.2f%% -> %s\n",
                       g, mi, got[0].idx, pruned, ok ? "PASS" : "FAIL");
                if (!ok) return 1;
            }
        }
    }

    xeno_xpv4_free(&idx);
    free(keys);
    free(vals);
    printf("ALL CORRECTNESS TESTS PASSED (0 MISSES).\n\n");
    return 0;
}

/* ============================================================================
 * Multi-Scale Benchmark Suite (64k, 256k, 1M x 64D)
 * ============================================================================ */

static void bench_dataset(const char *label, uint32_t n, uint32_t d, int is_clustered) {
    rng_seed(is_clustered ? (1000ULL + n) : (2000ULL + n));
    float *keys = (float *)malloc((size_t)n * d * sizeof(float));
    float query[64];
    if (!keys) { printf("OOM for N=%u\n", n); return; }

    if (is_clustered) {
        uint32_t nc = (n >= 262144u) ? 1024u : 256u;
        gen_clustered(keys, n, d, nc, 0.04f, query, NULL);
    } else {
        gen_isotropic(keys, n, d, query);
    }

    double t0 = now_ms();
    XenoXPv4Index idx;
    if (xeno_xpv4_build(&idx, keys, n, d) != 0) { free(keys); return; }
    double t_build = now_ms() - t0;
    free(keys);

    double mem_mib = ((double)idx.n * idx.d_pad * sizeof(float)
                    + (double)idx.n * sizeof(float)
                    + (double)idx.n_pages * idx.block_stride
                    + (double)idx.n_chunks * idx.block_stride) / (1024.0 * 1024.0);
    double pg_mib  = ((double)idx.n_pages * idx.block_stride) / (1024.0 * 1024.0);

    int reps = (n >= 1048576u) ? 5 : ((n >= 262144u) ? 10 : 20);
    XenoXPv4Hit ref[8], got[8];
    XenoXPv4Stats st;

    printf("--- [%s | N=%u, D=%u | build=%.1f ms | total=%.1f MiB, L3-pages=%.2f MiB] ---\n",
           label, n, d, t_build, mem_mib, pg_mib);

    /* Warmup */
    xeno_xpv4_topk(&idx, query, 8, 0, 0.0f, got, &st);
    brute_simd_topk(&idx, query, 8, 0, 0.0f, ref);

    /* Top-8 gamma=0 (IP) and gamma=1 (Isometric L2) */
    for (int g = 0; g <= 1; g++) {
        t0 = now_ms();
        for (int r = 0; r < reps; r++) brute_simd_topk(&idx, query, 8, g, 0.0f, ref);
        double t_bf = (now_ms() - t0) / reps;

        t0 = now_ms();
        for (int r = 0; r < reps; r++) xeno_xpv4_topk(&idx, query, 8, g, 0.0f, got, &st);
        double t_xp = (now_ms() - t0) / reps;

        int exact = verify_hits_exact(got, ref, 8);
        double pruned = 100.0 * (1.0 - (double)st.chunks_opened / (double)st.chunks_total);
        printf("  Top-8 %-4s: XPv4=%7.3f ms | BruteSIMD=%7.3f ms | Speedup=%6.2fx | Pruned=%6.2f%% | %s\n",
               g ? "(L2)" : "(IP)", t_xp, t_bf, t_bf / (t_xp > 1e-6 ? t_xp : 1e-6),
               pruned, exact ? "EXACT" : "MISMATCH");
    }

    /* O2 Softmax (gamma=0 attention, beta=160 [eff beta=20], delta_cut=28) */
    {
        float ev_ref[64], ev_got[64];
        XenoXPv4SoftmaxResult r_ref, r_got;
        memset(&r_ref, 0, sizeof(r_ref));
        memset(&r_got, 0, sizeof(r_got));
        int s_reps = (n >= 1048576u) ? 3 : 5;

        t0 = now_ms();
        for (int r = 0; r < s_reps; r++)
            brute_oracle_softmax_fp64(&idx, query, NULL, d, 160.0, 0, 0.0f, ev_ref, &r_ref);
        double t_bf = (now_ms() - t0) / s_reps;

        t0 = now_ms();
        for (int r = 0; r < s_reps; r++)
            xeno_xpv4_softmax_o2(&idx, query, NULL, d, 160.0, 28.0, 0, 0.0f, ev_got, &r_got, &st);
        double t_xp = (now_ms() - t0) / s_reps;

        double max_err = fabs(r_got.ln_z - r_ref.ln_z);
        for (uint32_t i = 0; i < d; i++) {
            double e = fabs((double)ev_got[i] - (double)ev_ref[i]);
            if (e > max_err) max_err = e;
        }
        double pruned = 100.0 * (1.0 - (double)st.chunks_opened / (2.0 * (double)st.chunks_total));
        printf("  O2 Softmax: XPv4=%7.3f ms | BruteFP64=%7.3f ms | Speedup=%6.2fx | Pruned=%6.2f%% | err=%.1e\n",
               t_xp, t_bf, t_bf / (t_xp > 1e-6 ? t_xp : 1e-6), pruned, max_err);
    }

    /* Dinkelbach Fractional Lifting */
    {
        float q_b[64];
        for (uint32_t i = 0; i < d; i++) q_b[i] = 0.25f * rng_f32();
        normalize_vec(q_b, d);
        XenoXPv4DinkelbachResult d_ref, d_got;
        memset(&d_ref, 0, sizeof(d_ref));
        memset(&d_got, 0, sizeof(d_got));
        int d_reps = (n >= 1048576u) ? 3 : 5;

        t0 = now_ms();
        for (int r = 0; r < d_reps; r++) brute_oracle_dinkelbach(&idx, query, q_b, 5.0, &d_ref);
        double t_bf = (now_ms() - t0) / d_reps;

        t0 = now_ms();
        for (int r = 0; r < d_reps; r++) xeno_xpv4_dinkelbach(&idx, query, q_b, 5.0, 16, &d_got, &st);
        double t_xp = (now_ms() - t0) / d_reps;

        double pruned = 100.0 * (1.0 - (double)st.chunks_opened / ((double)d_got.iterations * (double)st.chunks_total));
        printf("  Dinkelbach: XPv4=%7.3f ms | BruteFP64=%7.3f ms | Speedup=%6.2fx | Pruned=%6.2f%% | iters=%d %s\n",
               t_xp, t_bf, t_bf / (t_xp > 1e-6 ? t_xp : 1e-6), pruned, d_got.iterations,
               (d_got.best_idx == d_ref.best_idx) ? "EXACT" : "MISMATCH");
    }

    /* Active-Mask Top-8 (32/64 active dims, gamma=1 L2) */
    {
        uint64_t mask = 0x0000FFFF0000FFFFULL;
        t0 = now_ms();
        for (int r = 0; r < reps; r++) brute_simd_masked_topk(&idx, query, &mask, 8, 1, 0.0f, ref);
        double t_bf = (now_ms() - t0) / reps;

        t0 = now_ms();
        for (int r = 0; r < reps; r++) xeno_xpv4_masked_topk(&idx, query, &mask, 8, 1, 0.0f, got, &st);
        double t_xp = (now_ms() - t0) / reps;

        int exact = verify_hits_exact(got, ref, 8);
        double pruned = 100.0 * (1.0 - (double)st.chunks_opened / (double)st.chunks_total);
        printf("  Mask-32 L2: XPv4=%7.3f ms | BruteSIMD=%7.3f ms | Speedup=%6.2fx | Pruned=%6.2f%% | %s\n\n",
               t_xp, t_bf, t_bf / (t_xp > 1e-6 ? t_xp : 1e-6), pruned, exact ? "EXACT" : "MISMATCH");
    }

    xeno_xpv4_free(&idx);
}

int main(void) {
    int n_threads = 1;
#if defined(_OPENMP)
    n_threads = omp_get_max_threads();
#endif
    printf("XENO XPv4 CPU-Optimal Engine & Benchmark\n");
    printf("  SIMD: %s | BMI: %s | OpenMP threads: %d | CHUNK=%u, SUPERPAGE=%u\n\n",
#if defined(__AVX2__)
           "AVX2",
#else
           "SCALAR",
#endif
#if defined(__BMI2__)
           "BMI2",
#elif defined(__BMI__)
           "BMI1",
#else
           "NONE",
#endif
           n_threads, XENO_XPV4_CHUNK, XENO_XPV4_SUPERPAGE);

    if (run_correctness_suite() != 0) {
        fprintf(stderr, "CORRECTNESS SUITE FAILED!\n");
        return 1;
    }

    printf("=== [2] MULTI-SCALE PERFORMANCE BENCHMARK (64D) ===\n");
    bench_dataset("Clustered-64K",  65536u,   64u, 1);
    bench_dataset("Isotropic-64K",  65536u,   64u, 0);
    bench_dataset("Clustered-256K", 262144u,  64u, 1);
    bench_dataset("Isotropic-256K", 262144u,  64u, 0);
    bench_dataset("Clustered-1M",   1048576u, 64u, 1);
    bench_dataset("Isotropic-1M",   1048576u, 64u, 0);

    return 0;
}
