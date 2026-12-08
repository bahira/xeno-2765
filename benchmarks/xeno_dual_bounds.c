// xeno_dual_bounds_v2.c
// Dual AABB ∩ isometric L2 ball pruning, improved:
//   - chunk bounds pre-indexed once (O(D) per chunk per query)
//   - incremental (non-oracle) threshold from the best distance seen so far
//   - tail chunk covered (the original ignored the last N % CHUNK points)
//   - real rotation-invariance test
//   - timing: brute force vs pruned query, raw vs pre-indexed bounds
// Compile: gcc -O3 -o xeno_dual_v2 xeno_dual_bounds_v2.c -lm

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 64
#define N 100000
#define CHUNK 256
#define NC 100       // clusters for the structured dataset
#define REPS 20      // timing repetitions

typedef float vec[D];

typedef struct {
    vec mn, mx, cen;
    float rad;
    int len;
} ChunkBound;

static float randf(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

static void normalize(vec v) {
    float n = 0;
    for (int i = 0; i < D; i++) n += v[i] * v[i];
    n = sqrtf(n) + 1e-8f;
    for (int i = 0; i < D; i++) v[i] /= n;
}

static float dist(const vec a, const vec b) {
    float s = 0;
    for (int i = 0; i < D; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return sqrtf(s);
}

static float relerr(float a, float b) {
    float m = fmaxf(fabsf(a), fabsf(b));
    return m > 0 ? fabsf(a - b) / m : 0.0f;
}

static double now_ms(void) { return 1000.0 * (double)clock() / CLOCKS_PER_SEC; }

// ---------------------------------------------------------------- bounds

static float box_lb(const vec *chunk, int len, const vec q) {
    vec mn, mx;
    for (int i = 0; i < D; i++) { mn[i] = 1e30f; mx[i] = -1e30f; }
    for (int j = 0; j < len; j++)
        for (int i = 0; i < D; i++) {
            if (chunk[j][i] < mn[i]) mn[i] = chunk[j][i];
            if (chunk[j][i] > mx[i]) mx[i] = chunk[j][i];
        }
    float s = 0;
    for (int i = 0; i < D; i++) {
        float d = 0;
        if (q[i] < mn[i]) d = mn[i] - q[i];
        else if (q[i] > mx[i]) d = q[i] - mx[i];
        s += d * d;
    }
    return sqrtf(s);
}

static float ball_lb(const vec *chunk, int len, const vec q) {
    vec cen = {0};
    for (int j = 0; j < len; j++)
        for (int i = 0; i < D; i++) cen[i] += chunk[j][i];
    for (int i = 0; i < D; i++) cen[i] /= len;
    float r = 0;
    for (int j = 0; j < len; j++) {
        float dd = dist(chunk[j], cen);
        if (dd > r) r = dd;
    }
    float dc = dist(q, cen);
    return fmaxf(0.0f, dc - r);
}

// ---------------------------------------------------------------- index

static void build_index(const vec *lib, int nchunks, ChunkBound *cb) {
    for (int c = 0; c < nchunks; c++) {
        int len = (c == nchunks - 1) ? N - c * CHUNK : CHUNK;
        cb[c].len = len;
        const vec *base = &lib[c * CHUNK];
        for (int i = 0; i < D; i++) {
            cb[c].mn[i] = 1e30f;
            cb[c].mx[i] = -1e30f;
            cb[c].cen[i] = 0;
        }
        for (int j = 0; j < len; j++)
            for (int i = 0; i < D; i++) {
                float v = base[j][i];
                if (v < cb[c].mn[i]) cb[c].mn[i] = v;
                if (v > cb[c].mx[i]) cb[c].mx[i] = v;
                cb[c].cen[i] += v;
            }
        for (int i = 0; i < D; i++) cb[c].cen[i] /= (float)len;
        cb[c].rad = 0;
        for (int j = 0; j < len; j++) {
            float dd = dist(base[j], cb[c].cen);
            if (dd > cb[c].rad) cb[c].rad = dd;
        }
    }
}

static float chunk_lb(const ChunkBound *b, const vec q) {
    float s = 0;
    for (int i = 0; i < D; i++) {
        float d = 0;
        if (q[i] < b->mn[i]) d = b->mn[i] - q[i];
        else if (q[i] > b->mx[i]) d = q[i] - b->mx[i];
        s += d * d;
    }
    float bb = fmaxf(0.0f, dist(q, b->cen) - b->rad);
    return fmaxf(sqrtf(s), bb);
}

// ---------------------------------------------------------------- search

static float brute_best(const vec *lib, int n, const vec q) {
    float best = 1e30f;
    for (int i = 0; i < n; i++) {
        float d = dist(lib[i], q);
        if (d < best) best = d;
    }
    return best;
}

// 1e-6 margin: skip only when the bound clearly exceeds the best, so float
// rounding in the bound can never prune a chunk that holds a closer point.
static float prune_best(const vec *lib, const ChunkBound *cb, int nchunks,
                        const vec q, int *opened, long *scanned) {
    float best = 1e30f;
    *opened = 0;
    *scanned = 0;
    for (int c = 0; c < nchunks; c++) {
        if (chunk_lb(&cb[c], q) >= best * 1.000001f) continue;
        (*opened)++;
        const vec *base = &lib[c * CHUNK];
        for (int j = 0; j < cb[c].len; j++) {
            float d = dist(base[j], q);
            (*scanned)++;
            if (d < best) best = d;
        }
    }
    return best;
}

static double time_raw_bounds(const vec *lib, int nchunks, const vec q) {
    volatile float sink = 0;
    double t0 = now_ms();
    for (int c = 0; c < nchunks; c++) {
        int len = (c == nchunks - 1) ? N - c * CHUNK : CHUNK;
        sink = sink + fmaxf(box_lb(&lib[c * CHUNK], len, q),
                            ball_lb(&lib[c * CHUNK], len, q));
    }
    (void)sink;
    return now_ms() - t0;
}

static double time_index_bounds(const ChunkBound *cb, int nchunks, const vec q) {
    volatile float sink = 0;
    int reps = 1000;   // per-pass cost is below clock resolution
    double t0 = now_ms();
    for (int r = 0; r < reps; r++)
        for (int c = 0; c < nchunks; c++) sink = sink + chunk_lb(&cb[c], q);
    (void)sink;
    return (now_ms() - t0) / reps;
}

// ---------------------------------------------------------------- top-k

typedef struct { float d; int idx; } Hit;

static void heap_up(Hit *h, int i) {
    while (i > 0) {
        int p = (i - 1) / 2;
        if (h[p].d >= h[i].d) break;
        Hit t = h[p]; h[p] = h[i]; h[i] = t;
        i = p;
    }
}

static void heap_down(Hit *h, int n, int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && h[l].d > h[m].d) m = l;
        if (r < n && h[r].d > h[m].d) m = r;
        if (m == i) break;
        Hit t = h[m]; h[m] = h[i]; h[i] = t;
        i = m;
    }
}

static void heap_push(Hit *h, int *n, int k, float d, int idx) {
    if (*n < k) {
        h[*n].d = d;
        h[*n].idx = idx;
        heap_up(h, (*n)++);
    } else if (d < h[0].d) {
        h[0].d = d;
        h[0].idx = idx;
        heap_down(h, k, 0);
    }
}

static void brute_topk(const vec *lib, int n, const vec q, int k, Hit *h) {
    int hn = 0;
    for (int i = 0; i < n; i++) heap_push(h, &hn, k, dist(lib[i], q), i);
}

static void prune_topk(const vec *lib, const ChunkBound *cb, int nchunks,
                       const vec q, int k, Hit *h, int *opened, long *scanned) {
    int hn = 0;
    *opened = 0;
    *scanned = 0;
    for (int c = 0; c < nchunks; c++) {
        float thr = (hn < k) ? 1e30f : h[0].d;   // k-th best so far
        if (chunk_lb(&cb[c], q) >= thr * 1.000001f) continue;
        (*opened)++;
        const vec *base = &lib[c * CHUNK];
        for (int j = 0; j < cb[c].len; j++) {
            (*scanned)++;
            heap_push(h, &hn, k, dist(base[j], q), c * CHUNK + j);
        }
    }
}

static int cmp_hit(const void *a, const void *b) {
    float x = ((const Hit *)a)->d, y = ((const Hit *)b)->d;
    return (x > y) - (x < y);
}

static int same_topk(Hit *a, Hit *b, int k) {
    qsort(a, k, sizeof(Hit), cmp_hit);
    qsort(b, k, sizeof(Hit), cmp_hit);
    for (int i = 0; i < k; i++)
        if (fabsf(a[i].d - b[i].d) > 1e-5f * (1.0f + a[i].d)) return 0;
    return 1;
}

// ---------------------------------------------------------------- report

static void run_dataset(const char *name, const vec *lib, const vec q) {
    int nchunks = (N + CHUNK - 1) / CHUNK;
    ChunkBound *cb = malloc((size_t)nchunks * sizeof(ChunkBound));

    double t0 = now_ms();
    build_index(lib, nchunks, cb);
    double t_index = now_ms() - t0;

    float best = brute_best(lib, N, q);
    int oracle = 0;
    for (int c = 0; c < nchunks; c++)
        if (chunk_lb(&cb[c], q) < best * 1.01f) oracle++;

    int opened = 0;
    long scanned = 0;
    float bp = prune_best(lib, cb, nchunks, q, &opened, &scanned);
    int exact = fabsf(bp - best) <= 1e-5f * (1.0f + best);

    volatile float sink = 0;
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) sink = sink + brute_best(lib, N, q);
    double t_brute = (now_ms() - t0) / REPS;
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) {
        int op;
        long sc;
        sink = sink + prune_best(lib, cb, nchunks, q, &op, &sc);
    }
    double t_prune = (now_ms() - t0) / REPS;
    (void)sink;

    // exact top-8 with the k-th best as threshold
    enum { K = 8 };
    Hit hb[K], hp[K];
    int kop;
    long ksc;
    brute_topk(lib, N, q, K, hb);
    prune_topk(lib, cb, nchunks, q, K, hp, &kop, &ksc);
    int kexact = same_topk(hb, hp, K);
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) brute_topk(lib, N, q, K, hb);
    double t_kbrute = (now_ms() - t0) / REPS;
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) {
        int op;
        long sc;
        prune_topk(lib, cb, nchunks, q, K, hp, &op, &sc);
    }
    double t_kprune = (now_ms() - t0) / REPS;
    sink = sink + hb[0].d + hp[0].d;
    (void)sink;

    double t_raw = time_raw_bounds(lib, nchunks, q);
    double t_idx = time_index_bounds(cb, nchunks, q);

    printf("[%s]\n", name);
    printf("  best distance                %.6f\n", best);
    printf("  chunks opened (oracle thr)   %d / %d\n", oracle, nchunks);
    printf("  chunks opened (incremental)  %d / %d\n", opened, nchunks);
    printf("  points scanned               %ld / %d\n", scanned, N);
    printf("  exact vs brute force         %s\n", exact ? "PASS" : "FAIL");
    printf("  index build                  %.2f ms\n", t_index);
    printf("  brute scan                   %.2f ms\n", t_brute);
    printf("  pruned query                 %.2f ms  (%.2fx brute)\n",
           t_prune, t_prune / t_brute);
    printf("  bounds raw / pre-indexed     %.2f / %.4f ms  (%.0fx)\n",
           t_raw, t_idx, t_raw / t_idx);
    printf("  top-8 opened / scanned       %d / %d chunks, %ld points\n",
           kop, nchunks, ksc);
    printf("  top-8 exact vs brute force   %s\n", kexact ? "PASS" : "FAIL");
    printf("  top-8 brute / pruned         %.2f / %.2f ms  (%.2fx)\n\n",
           t_kbrute, t_kprune, t_kprune / t_kbrute);
    assert(exact);
    assert(kexact);
    free(cb);
}

// ---------------------------------------------------------------- rotation

static void rand_orthogonal(float Qm[D][D]) {
    double a[D][D];
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) a[i][j] = randf();
    for (int i = 0; i < D; i++) {   // Gram-Schmidt rows
        for (int k = 0; k < i; k++) {
            double dot = 0;
            for (int j = 0; j < D; j++) dot += a[i][j] * a[k][j];
            for (int j = 0; j < D; j++) a[i][j] -= dot * a[k][j];
        }
        double nrm = 0;
        for (int j = 0; j < D; j++) nrm += a[i][j] * a[i][j];
        nrm = sqrt(nrm);
        for (int j = 0; j < D; j++) a[i][j] /= nrm;
    }
    for (int i = 0; i < D; i++)
        for (int j = 0; j < D; j++) Qm[i][j] = (float)a[i][j];
}

static void rotate_vec(float Qm[D][D], const vec in, vec out) {
    for (int i = 0; i < D; i++) {
        double s = 0;
        for (int j = 0; j < D; j++) s += (double)Qm[i][j] * in[j];
        out[i] = (float)s;
    }
}

static void rotation_test(const vec *lib, const vec q) {
    float Qm[D][D];
    rand_orthogonal(Qm);
    vec qf;
    for (int i = 0; i < D; i++) qf[i] = q[i] + 3.0f;   // far query: nonzero bounds
    vec qfr, ar, rot[CHUNK];
    rotate_vec(Qm, qf, qfr);
    rotate_vec(Qm, lib[0], ar);
    for (int j = 0; j < CHUNK; j++) rotate_vec(Qm, lib[j], rot[j]);

    float d0 = dist(lib[0], qf), d1 = dist(ar, qfr);
    float b0 = ball_lb(lib, CHUNK, qf), b1 = ball_lb(rot, CHUNK, qfr);
    float x0 = box_lb(lib, CHUNK, qf), x1 = box_lb(rot, CHUNK, qfr);

    printf("[rotation] same orthogonal Q applied to data and query\n");
    printf("  distance          %.6f -> %.6f   relerr %.2e\n", d0, d1, relerr(d0, d1));
    printf("  ball lower bound  %.6f -> %.6f   relerr %.2e\n", b0, b1, relerr(b0, b1));
    printf("  AABB lower bound  %.6f -> %.6f   relerr %.2e (not invariant)\n\n",
           x0, x1, relerr(x0, x1));
    assert(relerr(d0, d1) < 1e-4f);
    assert(relerr(b0, b1) < 1e-4f);
}

// ---------------------------------------------------------------- datasets

static void residual_pursuit(const vec *lib) {
    int a = 500, b = 80000;
    vec true_sig, obs, res;
    for (int i = 0; i < D; i++) true_sig[i] = 1.1f * lib[a][i] + 0.7f * lib[b][i];
    for (int i = 0; i < D; i++) obs[i] = true_sig[i] + 0.08f * randf();

    int best1 = 0;
    float d1min = 1e30f;
    for (int i = 0; i < N; i++) {
        float d = dist(lib[i], obs);
        if (d < d1min) { d1min = d; best1 = i; }
    }
    for (int i = 0; i < D; i++) res[i] = obs[i] - lib[best1][i];
    int best2 = 0;
    float d2min = 1e30f;
    for (int i = 0; i < N; i++) {
        if (i == best1) continue;
        float d = dist(lib[i], res);
        if (d < d2min) { d2min = d; best2 = i; }
    }
    printf("[residual pursuit]\n");
    printf("  true       %d + %d\n", a, b);
    printf("  recovered  %d + %d\n", best1, best2);
    printf("  exact      %s\n\n", (best1 == a && best2 == b) ? "YES" : "NO");
}

static void clustered_test(void) {
    vec *lib = malloc((size_t)N * sizeof(vec));
    vec cen[NC];
    for (int c = 0; c < NC; c++) {
        for (int j = 0; j < D; j++) cen[c][j] = randf();
        normalize(cen[c]);
    }
    for (int i = 0; i < N; i++) {
        int c = (int)((long)i * NC / N);
        for (int j = 0; j < D; j++) lib[i][j] = cen[c][j] + 0.15f * randf();
        normalize(lib[i]);
    }
    vec q;
    memcpy(q, lib[7 * (N / NC) + 123], sizeof(vec));
    for (int j = 0; j < D; j++) q[j] += 0.03f * randf();
    normalize(q);
    run_dataset("clustered", lib, q);
    free(lib);
}

int main(void) {
    srand(42);
    printf("XENO Dual-Bound Pruning v2 (C)   N=%d  D=%d  CHUNK=%d\n\n", N, D, CHUNK);

    vec *lib = malloc((size_t)N * sizeof(vec));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < D; j++) lib[i][j] = randf();
        normalize(lib[i]);
    }
    vec q;
    memcpy(q, lib[1234], sizeof(vec));
    for (int i = 0; i < D; i++) q[i] += 0.03f * randf();
    normalize(q);

    run_dataset("isotropic", lib, q);
    residual_pursuit(lib);   // keeps the original rand() sequence
    rotation_test(lib, q);
    clustered_test();

    free(lib);
    return 0;
}
