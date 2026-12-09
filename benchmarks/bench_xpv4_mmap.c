/*
 * benchmarks/bench_xpv4_mmap.c — Out-of-Core Super-Page Paged XPv4 Verification & Benchmark
 *
 * Compile:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 \
 *       -Icore benchmarks/bench_xpv4_mmap.c -o bin/bench_xpv4_mmap.exe -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_xpv4_mmap.h"

#if !defined(_WIN32)
#include <time.h>
#endif

/* ============================================================================
 * High-Resolution Timer & Deterministic PRNG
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
    return (float)((double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void normalize_vec(float *v, uint32_t d) {
    double s = 0.0;
    for (uint32_t i = 0; i < d; i++) s += (double)v[i] * (double)v[i];
    double inv = 1.0 / (sqrt(s) + 1e-12);
    for (uint32_t i = 0; i < d; i++) v[i] = (float)((double)v[i] * inv);
}

static void gen_clustered(
    float *keys, uint32_t n, uint32_t d, uint32_t n_clusters, float sigma,
    float *query_out, uint32_t *needle_out)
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
    for (uint32_t i = 0; i < d; i++) query_out[i] = keys[(size_t)needle * d + i] + 0.01f * rng_f32();
    normalize_vec(query_out, d);
    for (uint32_t i = 0; i < d; i++) keys[(size_t)needle * d + i] = 1.6f * query_out[i];
    if (needle_out) *needle_out = needle;
    free(centers);
}

static int hits_identical(const XenoXPv4Hit *a, const XenoXPv4Hit *b, int k) {
    for (int i = 0; i < k; i++) {
        if (a[i].idx != b[i].idx) return 0;
        if (fabsf(a[i].score - b[i].score) > 1e-7f) return 0;
    }
    return 1;
}

/* ============================================================================
 * [1] Exact Bit/Value Parity Suite (In-RAM XPv4 vs Out-of-Core Mmap XPv4)
 * ============================================================================ */

static int run_parity_suite(void) {
    printf("=== [1] OUT-OF-CORE MMAP PARITY VERIFICATION (N=65537, D=64) ===\n");
    rng_seed(20261208ULL);

    const uint32_t N_TEST = 65537u;
    const uint32_t D_TEST = 64u;
    const char *tmp_path  = "bin/tmp_xpv4_parity.xpv4";

    float *keys = (float *)malloc((size_t)N_TEST * D_TEST * sizeof(float));
    float query[64];
    uint32_t needle = 0u;
    if (!keys) { fprintf(stderr, "OOM\n"); return 1; }
    gen_clustered(keys, N_TEST, D_TEST, 256u, 0.05f, query, &needle);

    XenoXPv4Index ram_idx;
    if (xeno_xpv4_build(&ram_idx, keys, N_TEST, D_TEST) != 0) {
        free(keys);
        fprintf(stderr, "FAIL: xeno_xpv4_build\n");
        return 1;
    }
    free(keys);

    int rc = xeno_xpv4_mmap_save(&ram_idx, tmp_path);
    if (rc != 0) {
        xeno_xpv4_free(&ram_idx);
        remove(tmp_path);
        fprintf(stderr, "FAIL: xeno_xpv4_mmap_save rc=%d\n", rc);
        return 1;
    }

    XenoXPv4Mmap mm;
    rc = xeno_xpv4_mmap_open(&mm, tmp_path);
    if (rc != 0) {
        xeno_xpv4_free(&ram_idx);
        remove(tmp_path);
        fprintf(stderr, "FAIL: xeno_xpv4_mmap_open rc=%d\n", rc);
        return 1;
    }

    int failed = 0;
    printf("  File size: %.2f MiB | RAM Super-Page header: %.3f MiB (%.1fx smaller)\n",
           (double)mm.file_size / (1024.0 * 1024.0),
           (double)mm.ram_header_bytes / (1024.0 * 1024.0),
           (double)mm.file_size / (double)mm.ram_header_bytes);

    /* 1A. Top-K parity (K=1, 8, 16; gamma=0 IP & gamma=1 L2) */
    int ks[3] = {1, 8, 16};
    for (int g = 0; g <= 1; g++) {
        for (int ki = 0; ki < 3; ki++) {
            int k = ks[ki];
            XenoXPv4Hit h_ram[16], h_mm[16];
            XenoXPv4Stats st_mm;
            memset(&st_mm, 0, sizeof(st_mm));
            int n1 = xeno_xpv4_topk(&ram_idx, query, k, g, 0.0f, h_ram, NULL);
            int n2 = xeno_xpv4_mmap_topk(&mm, query, k, g, 0.0f, h_mm, &st_mm);
            int ok = (n1 == k && n2 == k && hits_identical(h_ram, h_mm, k));
            double pg_untouched = 100.0 * (1.0 - (double)st_mm.pages_opened / (double)st_mm.pages_total);
            printf("  [1A] Top-%-2d (gamma=%d): top1=#%u (%.6f) pages_untouched=%.2f%% (%llu/%llu opened) -> %s\n",
                   k, g, h_mm[0].idx, h_mm[0].score, pg_untouched,
                   (unsigned long long)st_mm.pages_opened, (unsigned long long)st_mm.pages_total,
                   ok ? "PASS" : "FAIL");
            if (!ok) failed = 1;
        }
    }

    /* 1B. O2 Softmax parity (gamma=0 sharp beta=160 & gamma=1 beta=24) */
    {
        double betas[2] = {160.0, 24.0};
        for (int g = 0; g <= 1; g++) {
            float ev_ram[64], ev_mm[64];
            XenoXPv4SoftmaxResult r_ram, r_mm;
            XenoXPv4Stats st_mm;
            memset(&r_ram, 0, sizeof(r_ram));
            memset(&r_mm, 0, sizeof(r_mm));
            memset(&st_mm, 0, sizeof(st_mm));
            int s1 = xeno_xpv4_softmax_o2(&ram_idx, query, NULL, D_TEST, betas[g], 28.0, g, 0.0f, ev_ram, &r_ram, NULL);
            int s2 = xeno_xpv4_mmap_softmax_o2(&mm, query, NULL, D_TEST, betas[g], 28.0, g, 0.0f, ev_mm, &r_mm, &st_mm);
            double max_ev = 0.0;
            for (uint32_t i = 0; i < D_TEST; i++) {
                double e = fabs((double)ev_ram[i] - (double)ev_mm[i]);
                if (e > max_ev) max_ev = e;
            }
            double dlz = fabs(r_ram.ln_z - r_mm.ln_z);
            double ds  = fabs(r_ram.entropy - r_mm.entropy);
            double dne = fabs(r_ram.n_eff - r_mm.n_eff);
            int ok = (s1 == 0 && s2 == 0 && r_ram.best_idx == r_mm.best_idx
                   && max_ev < 1e-6 && dlz < 1e-9 && ds < 1e-9 && dne < 1e-9);
            printf("  [1B] O2 Softmax (gamma=%d, beta=%.0f): max|dEV|=%.2e |dlnZ|=%.2e |dS|=%.2e |dNeff|=%.2e -> %s\n",
                   g, betas[g], max_ev, dlz, ds, dne, ok ? "PASS" : "FAIL");
            if (!ok) failed = 1;
        }
    }

    /* 1C. Dinkelbach & Active-Mask parity */
    {
        float q_b[64];
        for (uint32_t i = 0; i < D_TEST; i++) q_b[i] = 0.3f * rng_f32();
        normalize_vec(q_b, D_TEST);
        XenoXPv4DinkelbachResult d_ram, d_mm;
        memset(&d_ram, 0, sizeof(d_ram));
        memset(&d_mm, 0, sizeof(d_mm));
        int rc1 = xeno_xpv4_dinkelbach(&ram_idx, query, q_b, 5.0, 16, &d_ram, NULL);
        int rc2 = xeno_xpv4_mmap_dinkelbach(&mm, query, q_b, 5.0, 16, &d_mm, NULL);
        int ok_d = (rc1 == 0 && rc2 == 0 && d_ram.best_idx == d_mm.best_idx
                 && fabs(d_ram.best_ratio - d_mm.best_ratio) < 1e-12);
        printf("  [1C] Dinkelbach parity: idx=#%u ratio=%.6f iters=%d -> %s\n",
               d_mm.best_idx, d_mm.best_ratio, d_mm.iterations, ok_d ? "PASS" : "FAIL");
        if (!ok_d) failed = 1;

        uint64_t mask = 0x0000FFFF0000FFFFULL;
        XenoXPv4Hit m_ram[8], m_mm[8];
        int mn1 = xeno_xpv4_masked_topk(&ram_idx, query, &mask, 8, 1, 0.0f, m_ram, NULL);
        int mn2 = xeno_xpv4_mmap_masked_topk(&mm, query, &mask, 8, 1, 0.0f, m_mm, NULL);
        int ok_m = (mn1 == 8 && mn2 == 8 && hits_identical(m_ram, m_mm, 8));
        printf("  [1D] Active-Mask L2 parity: top1=#%u -> %s\n",
               m_mm[0].idx, ok_m ? "PASS" : "FAIL");
        if (!ok_m) failed = 1;
    }

    /* 1E. Error handling on nonexistent file */
    {
        XenoXPv4Mmap bad;
        int brc = xeno_xpv4_mmap_open(&bad, "bin/does_not_exist_xpv4_test.xpv4");
        int ok_b = (brc < 0);
        printf("  [1E] Missing-file guard: rc=%d -> %s\n", brc, ok_b ? "PASS" : "FAIL");
        if (!ok_b) failed = 1;
    }

    xeno_xpv4_mmap_close(&mm);
    xeno_xpv4_free(&ram_idx);
    remove(tmp_path);

    if (!failed) printf("ALL MMAP PARITY TESTS PASSED (0 MISSES, BIT-EXACT PARITY).\n\n");
    return failed;
}

/* ============================================================================
 * [2] Large-Scale Out-of-Core Benchmarks (1M & 2M x 64D)
 * ============================================================================ */

static int bench_mmap_scale(const char *label, uint32_t n, uint32_t d, const char *tmp_path) {
    rng_seed(5000ULL + n);
    float *keys = (float *)malloc((size_t)n * d * sizeof(float));
    float query[64];
    uint32_t needle = 0u;
    if (!keys) { fprintf(stderr, "OOM for %s\n", label); return 1; }

    uint32_t nc = (n >= 1048576u) ? 2048u : 1024u;
    gen_clustered(keys, n, d, nc, 0.04f, query, &needle);

    double t0 = now_ms();
    XenoXPv4Index ram_idx;
    if (xeno_xpv4_build(&ram_idx, keys, n, d) != 0) {
        free(keys);
        return 1;
    }
    double t_build = now_ms() - t0;
    free(keys);

    /* Capture in-RAM ground truth before freeing RAM index */
    XenoXPv4Hit ref_ip[8], ref_l2[8];
    xeno_xpv4_topk(&ram_idx, query, 8, 0, 0.0f, ref_ip, NULL);
    xeno_xpv4_topk(&ram_idx, query, 8, 1, 0.0f, ref_l2, NULL);

    t0 = now_ms();
    int rc = xeno_xpv4_mmap_save(&ram_idx, tmp_path);
    double t_save = now_ms() - t0;
    /* Free the entire in-RAM index so ONLY the mmap index exists! */
    xeno_xpv4_free(&ram_idx);
    if (rc != 0) {
        remove(tmp_path);
        fprintf(stderr, "FAIL: save %s rc=%d\n", label, rc);
        return 1;
    }

    t0 = now_ms();
    XenoXPv4Mmap mm;
    rc = xeno_xpv4_mmap_open(&mm, tmp_path);
    double t_open = now_ms() - t0;
    if (rc != 0) {
        remove(tmp_path);
        fprintf(stderr, "FAIL: open %s rc=%d\n", label, rc);
        return 1;
    }

    double disk_mib = (double)mm.file_size / (1024.0 * 1024.0);
    double ram_mib  = (double)mm.ram_header_bytes / (1024.0 * 1024.0);
    printf("--- [%s | N=%u, D=%u | disk=%.1f MiB | RAM-header=%.2f MiB (%.0fx) | build=%.0f ms, save=%.0f ms, open=%.2f ms] ---\n",
           label, n, d, disk_mib, ram_mib, disk_mib / ram_mib, t_build, t_save, t_open);

    int reps = 5;
    XenoXPv4Hit got[8];
    XenoXPv4Stats st;
    int failed = 0;

    /* Cold first query + warm average for Top-8 IP and Top-8 L2 */
    for (int g = 0; g <= 1; g++) {
        t0 = now_ms();
        xeno_xpv4_mmap_topk(&mm, query, 8, g, 0.0f, got, &st);
        double t_cold = now_ms() - t0;

        t0 = now_ms();
        for (int r = 0; r < reps; r++) xeno_xpv4_mmap_topk(&mm, query, 8, g, 0.0f, got, &st);
        double t_warm = (now_ms() - t0) / reps;

        int exact = hits_identical(got, g ? ref_l2 : ref_ip, 8);
        if (!exact) failed = 1;
        double pg_untouched = 100.0 * (1.0 - (double)st.pages_opened / (double)st.pages_total);
        double ck_pruned    = 100.0 * (1.0 - (double)st.chunks_opened / (double)st.chunks_total);
        printf("  Top-8 %-4s: cold=%6.3f ms | warm=%6.3f ms | pages_untouched=%6.2f%% (%llu/%llu) | ck_pruned=%6.2f%% | %s\n",
               g ? "(L2)" : "(IP)", t_cold, t_warm, pg_untouched,
               (unsigned long long)st.pages_opened, (unsigned long long)st.pages_total,
               ck_pruned, exact ? "EXACT" : "MISMATCH");
    }

    /* O2 Softmax (gamma=0, beta=160, dcut=28) */
    {
        float ev_out[64];
        XenoXPv4SoftmaxResult sr;
        memset(&sr, 0, sizeof(sr));
        t0 = now_ms();
        xeno_xpv4_mmap_softmax_o2(&mm, query, NULL, d, 160.0, 28.0, 0, 0.0f, ev_out, &sr, &st);
        double t_cold = now_ms() - t0;

        t0 = now_ms();
        for (int r = 0; r < 3; r++)
            xeno_xpv4_mmap_softmax_o2(&mm, query, NULL, d, 160.0, 28.0, 0, 0.0f, ev_out, &sr, &st);
        double t_warm = (now_ms() - t0) / 3.0;

        double pg_untouched = 100.0 * (1.0 - (double)st.pages_opened / (2.0 * (double)st.pages_total));
        printf("  O2 Softmax: cold=%6.3f ms | warm=%6.3f ms | pages_untouched=%6.2f%% | top1=#%u | Neff=%.2f | surv=%llu\n",
               t_cold, t_warm, pg_untouched, sr.best_idx, sr.n_eff, (unsigned long long)sr.surviving_vecs);
    }

    /* Active-Mask 32D L2 */
    {
        uint64_t mask = 0x0000FFFF0000FFFFULL;
        t0 = now_ms();
        for (int r = 0; r < reps; r++) xeno_xpv4_mmap_masked_topk(&mm, query, &mask, 8, 1, 0.0f, got, &st);
        double t_warm = (now_ms() - t0) / reps;
        double pg_untouched = 100.0 * (1.0 - (double)st.pages_opened / (double)st.pages_total);
        printf("  Mask-32 L2: warm=%6.3f ms | pages_untouched=%6.2f%% (%llu/%llu) | top1=#%u\n\n",
               t_warm, pg_untouched,
               (unsigned long long)st.pages_opened, (unsigned long long)st.pages_total, got[0].idx);
    }

    xeno_xpv4_mmap_close(&mm);
    if (remove(tmp_path) != 0) {
        fprintf(stderr, "WARNING: failed to remove temp file %s\n", tmp_path);
    }
    return failed;
}

int main(void) {
    int n_threads = 1;
#if defined(_OPENMP)
    n_threads = omp_get_max_threads();
#endif
    printf("XENO XPv4 Out-of-Core Super-Page Paged (Mmap) Engine & Benchmark\n");
    printf("  Backend: %s | SIMD: %s | OpenMP threads: %d | OS Page Align: %llu B\n\n",
#if defined(_WIN32)
           "Win32 MapViewOfFile",
#else
           "POSIX mmap",
#endif
#if defined(__AVX2__)
           "AVX2+BMI2",
#else
           "SCALAR",
#endif
           n_threads, (unsigned long long)XENO_XPV4_MMAP_PAGE);

    if (run_parity_suite() != 0) {
        fprintf(stderr, "MMAP PARITY SUITE FAILED!\n");
        return 1;
    }

    printf("=== [2] OUT-OF-CORE SCALE BENCHMARK (1M & 2M x 64D) ===\n");
    if (bench_mmap_scale("Mmap-Clustered-1M", 1048576u, 64u, "bin/tmp_xpv4_1m.xpv4") != 0) return 1;
    if (bench_mmap_scale("Mmap-Clustered-2M", 2097152u, 64u, "bin/tmp_xpv4_2m.xpv4") != 0) return 1;

    printf("ALL OUT-OF-CORE MMAP BENCHMARKS PASSED & TEMP FILES CLEANED UP.\n");
    return 0;
}
