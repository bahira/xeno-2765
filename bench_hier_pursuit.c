// Hierarchical residual pursuit in C: bounded matching pursuit over an
// XPv4-style page/chunk hierarchy (roadmap jewel #1).
//
// Dictionary: N unit atoms in D=64, chunks of 16 (the XPv4 layout).
// Signal: a sparse sum of 3 atoms with decreasing coefficients.
// Each pursuit step matches the residual against every chunk's dual bound
// (<r,center> + ||r||*radius) and opens only chunks whose bound beats the best
// exact score - the page -> chunk -> atom descent of XPv4.
//
// Two dictionaries: random atoms, then clustered (4096 centers + noise, like
// real embeddings). Prints chunks opened and checks the pruned support is
// IDENTICAL to full OMP (pruning must be exact).
//
// Build: gcc -O3 -mavx2 -mfma bench_hier_pursuit.c -o bench_hier_pursuit.exe -lm

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N (1 << 20)
#define D 64
#define CH 16
#define P (N / CH)
#define KMAX 3

static uint64_t rng_state = 12345;
static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rand_uniform(void) { return (float)((splitmix64() >> 40) * (1.0 / 16777216.0)); }
static float rand_normal(void) {
    float u1 = rand_uniform(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * rand_uniform());
}

static inline float dot64(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 64; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_load_ps(a + i + 8), _mm256_load_ps(b + i + 8), s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static float *A, *center, *radius, *y;
static float basis[KMAX][D];
static int nbasis, support[KMAX];

static void basis_add(int t) {
    float v[D];
    memcpy(v, A + (size_t)t * D, sizeof v);
    for (int k = 0; k < nbasis; k++) {
        float p = dot64(v, basis[k]);
        for (int d = 0; d < D; d++) v[d] -= p * basis[k][d];
    }
    float n = sqrtf(dot64(v, v));
    if (n < 1e-12f) n = 1e-12f;
    for (int d = 0; d < D; d++) basis[nbasis][d] = v[d] / n;
    support[nbasis] = t;
    nbasis++;
}

static void residual(float *R) {
    memcpy(R, y, D * sizeof(float));
    for (int k = 0; k < nbasis; k++) {
        float p = dot64(y, basis[k]);
        for (int d = 0; d < D; d++) R[d] -= p * basis[k][d];
    }
}

static int argmax_full(const float *R) {
    float best = -1e30f; int bt = 0;
    for (int t = 0; t < N; t++) {
        float s = dot64(A + (size_t)t * D, R);
        if (s > best) { best = s; bt = t; }
    }
    return bt;
}

static int cmp_desc_idx(const void *x, const void *y2) {
    int a = *(const int *)x, b = *(const int *)y2;
    return 0;
}

// per-thread ub array is global here (single thread)
static float ub[P];
static int order[P];

static int argmax_bounded(const float *R, int *opened) {
    float rn = sqrtf(dot64(R, R));
    for (int p = 0; p < P; p++) {
        ub[p] = dot64(center + (size_t)p * D, R) + rn * radius[p];
        order[p] = p;
    }
    // insertion-free sort: qsort with a global tie-break on ub
    for (int i = 0; i < P; i++) order[i] = i;
    // simple sort by ub descending using qsort_r-free approach: sort a struct
    typedef struct { float u; int p; } UP;
    static UP tmp[P];
    for (int p = 0; p < P; p++) { tmp[p].u = ub[p]; tmp[p].p = p; }
    int cmp(const void *x, const void *y2) {
        const UP *a = x, *b = y2;
        return (a->u < b->u) - (a->u > b->u);
    }
    qsort(tmp, P, sizeof(UP), cmp);
    float best = -1e30f; int bt = -1, k = 0;
    for (; k < P; k++) {
        if (tmp[k].u < best) break;
        int p = tmp[k].p;
        for (int i = 0; i < CH; i++) {
            int t = p * CH + i;
            float s = dot64(A + (size_t)t * D, R);
            if (s > best) { best = s; bt = t; }
        }
    }
    *opened = k;
    return bt;
}

static void run(const char *label) {
    for (int p = 0; p < P; p++) {
        float *c = center + (size_t)p * D;
        for (int d = 0; d < D; d++) c[d] = 0;
        for (int i = 0; i < CH; i++)
            for (int d = 0; d < D; d++) c[d] += A[(size_t)(p * CH + i) * D + d] / CH;
        float rm = 0;
        for (int i = 0; i < CH; i++) {
            float v[D]; float acc = 0;
            for (int d = 0; d < D; d++) { v[d] = A[(size_t)(p * CH + i) * D + d] - c[d]; acc += v[d] * v[d]; }
            float r = sqrtf(acc); if (r > rm) rm = r;
        }
        radius[p] = rm;
    }
    int truth[3] = { 219985, 279290, 632055 };
    float coef[3] = { 1.0f, 0.8f, 0.6f };
    for (int d = 0; d < D; d++) {
        y[d] = 0;
        for (int k = 0; k < 3; k++) y[d] += coef[k] * A[(size_t)truth[k] * D + d];
    }

    float R[D]; int full[KMAX], open[KMAX];
    nbasis = 0;
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    for (int k = 0; k < KMAX; k++) { residual(R); full[k] = argmax_full(R); basis_add(full[k]); }
    double tf = (double)clock() / CLOCKS_PER_SEC - t0;
    nbasis = 0;
    t0 = (double)clock() / CLOCKS_PER_SEC;
    for (int k = 0; k < KMAX; k++) { residual(R); int op; int t = argmax_bounded(R, &op); open[k] = op; basis_add(t); }
    double tb = (double)clock() / CLOCKS_PER_SEC - t0;
    nbasis = 0;

    int same = 1;
    for (int k = 0; k < KMAX; k++) {
        int found = 0;
        for (int j = 0; j < KMAX; j++) if (full[j] == support[k]) found = 1;
        if (!found) same = 0;
    }
    float rmax = 0;
    for (int p = 0; p < P; p++) if (radius[p] > rmax) rmax = radius[p];
    printf("[%s] radius max %.3f\n", label, rmax);
    printf("  truth      : %d %d %d\n", truth[0], truth[1], truth[2]);
    printf("  full OMP   : %d %d %d  (%.1f ms)\n", full[0], full[1], full[2], tf * 1e3);
    printf("  bounded OMP: %d %d %d  (%.1f ms)  chunks opened", support[0], support[1], support[2], tb * 1e3);
    for (int k = 0; k < KMAX; k++) printf(" %d", open[k]);
    printf(" / %d\n  identical support: %s\n", P, same ? "YES" : "NO");
}

int main(void) {
    A = _mm_malloc((size_t)N * D * 4, 64);
    center = _mm_malloc((size_t)P * D * 4, 64);
    radius = _mm_malloc((size_t)P * 4, 64);
    y = _mm_malloc(D * 4, 64);

    for (int t = 0; t < N; t++) {
        float *a = A + (size_t)t * D; float n = 0;
        for (int d = 0; d < D; d++) { a[d] = rand_normal(); n += a[d] * a[d]; }
        n = sqrtf(n);
        for (int d = 0; d < D; d++) a[d] /= n;
    }
    run("random atoms");

    float *cen = malloc((size_t)4096 * D * 4);
    for (int i = 0; i < 4096 * D; i++) cen[i] = rand_normal();
    for (int t = 0; t < N; t++) {
        int c = (int)(splitmix64() % 4096);
        float *a = A + (size_t)t * D; float n = 0;
        for (int d = 0; d < D; d++) { a[d] = cen[c * D + d] + 0.02f * rand_normal(); n += a[d] * a[d]; }
        n = sqrtf(n);
        for (int d = 0; d < D; d++) a[d] /= n;
    }
    free(cen);
    run("clustered atoms (4096 centers, sigma 0.02)");
    return 0;
}
