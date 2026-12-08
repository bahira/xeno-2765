// xeno_softmax_dinkelbach.c
// Issue #21: exact softmax via Dinkelbach-style parametric iteration + dual bounds.
//
// Question (TOP10 aspect 1, item 8): can Z = sum_t exp(beta*<Q,K_t>) be computed
// without materializing the distribution?
//
// Method (same standalone style as benchmarks/xeno_dual_bounds.c, commit d528df7):
//   * Keys are chunked (CHUNK=256). Each chunk carries an AABB (mn/mx) plus a
//     centroid + radius ball, both built once in fp64.
//   * Certified score upper bound per chunk (dual bound, min of two valid UBs):
//       box_ub  = sum_i max(Q_i*mx_i, Q_i*mn_i)   (vertex max of a linear fn)
//       ball_ub = <Q,cen> + ||Q||*rad             (Cauchy-Schwarz)
//     A chunk with UB < threshold cannot hold a score above the threshold.
//   * m* = max_t <Q,K_t> via a bounded chunked search: open a chunk iff
//     UB >= best - margin. Exact by the bound argument (fp64 scores).
//   * Dinkelbach-style parametric iteration on the normalization constant.
//     Let Zs = Z * exp(-beta*m*) (m*-shifted partition sum) and gamma an
//     estimate of ln Zs. Window threshold: score_cut = m* + (gamma - Delta)/beta.
//     Accumulate Zs over chunks with UB >= score_cut - margin, and per term
//     only when beta*(s - m*) >= -Delta - SLACK. Every term NOT accumulated
//     has s < score_cut, so contributes < exp(gamma - Delta) to Zs. Hence the
//     certified sandwich (exact mode, fp64 scores):
//         ln Zs  in  [ ln Zs_k ,  ln( Zs_k + N_dropped * exp(gamma - Delta) ) ]
//     Update: gamma <- max(gamma, ln Zs_k). Monotone, gamma <= ln Zs_true, and
//     it converges to the self-consistent window (fixed point of the parametric
//     linearization), typically in 1-3 iterations. This is the Dinkelbach step:
//     each iteration is a bounded search + a windowed accumulation.
//   * Reference: naive fp64 softmax, full materialization (max shift, exp, sum).
//
// Exactness evidence: the certified sandwich must contain the fp64 reference
// (asserted), and the measured |ln Z - ln Z_ref| must be <= the sandwich width.
// Speed evidence: timing bands vs the naive pass, plus deterministic chunk /
// vector counts.
//
// Compile: gcc -O3 -o xeno_softmax_dinkelbach xeno_softmax_dinkelbach.c -lm

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 64
#define CHUNK 256
#define NC 100          // clusters for the structured dataset
#define REPS 20         // timing repetitions
#define MAX_ITERS 8     // Dinkelbach iteration cap
#define SLACK 1e-3      // nats of slack on the per-term cutoff (fp safety)
#define MARGIN_REL 1e-6 // relative margin on bound comparisons (fp safety)

typedef float vec[D];

typedef struct {
    vec mn, mx;         // AABB of the chunk keys (exact float values)
    double cen[D];      // centroid, fp64
    double rad;         // max distance to centroid, fp64
    int len;
} ChunkBound;

static float randf(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

static void normalize(vec v) {
    float n = 0;
    for (int i = 0; i < D; i++) n += v[i] * v[i];
    n = sqrtf(n) + 1e-8f;
    for (int i = 0; i < D; i++) v[i] /= n;
}

static double now_ms(void) { return 1000.0 * (double)clock() / CLOCKS_PER_SEC; }

static double dot64(const float *a, const float *b) {
    double s = 0;
    for (int i = 0; i < D; i++) s += (double)a[i] * (double)b[i];
    return s;
}

// ---------------------------------------------------------------- bounds

static double score_box_ub(const ChunkBound *b, const vec q) {
    double s = 0;
    for (int i = 0; i < D; i++) {
        double hi = (double)q[i] * b->mx[i];
        double lo = (double)q[i] * b->mn[i];
        s += hi > lo ? hi : lo;
    }
    return s;
}

static double score_ball_ub(const ChunkBound *b, const vec q) {
    double dot = 0, qn = 0;
    for (int i = 0; i < D; i++) {
        dot += (double)q[i] * b->cen[i];
        qn += (double)q[i] * q[i];
    }
    return dot + sqrt(qn) * b->rad;
}

// Dual bound: min of two valid upper bounds is valid and tighter.
static double score_ub(const ChunkBound *b, const vec q) {
    double x = score_box_ub(b, q), y = score_ball_ub(b, q);
    return x < y ? x : y;
}

static void build_index(const vec *lib, int n, int nchunks, ChunkBound *cb) {
    for (int c = 0; c < nchunks; c++) {
        int len = (c == nchunks - 1) ? n - c * CHUNK : CHUNK;
        cb[c].len = len;
        const vec *base = &lib[(size_t)c * CHUNK];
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
        for (int i = 0; i < D; i++) cb[c].cen[i] /= (double)len;
        cb[c].rad = 0;
        for (int j = 0; j < len; j++) {
            double dd = 0;
            for (int i = 0; i < D; i++) {
                double d = (double)base[j][i] - cb[c].cen[i];
                dd += d * d;
            }
            dd = sqrt(dd);
            if (dd > cb[c].rad) cb[c].rad = dd;
        }
    }
}

// ---------------------------------------------------------------- search

// Exact fp64 max score via bounded chunked search. The running best is seeded
// from a strided sample of keys so far chunks are pruned from the start; the
// seed only raises the initial threshold, exactness is unaffected (a chunk is
// skipped only when its certified UB is below the best seen so far).
static double bounded_max(const vec *lib, int n, const ChunkBound *cb, int nchunks,
                          const vec q, long *opened, long *scanned) {
    double best = -1e300;
    *opened = 0;
    *scanned = 0;
    int stride = n > 512 ? n / 512 : 1;
    for (int i = 0; i < n; i += stride) {
        double s = dot64(lib[i], q);
        if (s > best) best = s;
    }
    for (int c = 0; c < nchunks; c++) {
        double ub = score_ub(&cb[c], q);
        if (ub < best - MARGIN_REL * (1.0 + fabs(best))) continue;
        (*opened)++;
        const vec *base = &lib[(size_t)c * CHUNK];
        for (int j = 0; j < cb[c].len; j++) {
            (*scanned)++;
            double s = dot64(base[j], q);
            if (s > best) best = s;
        }
    }
    return best;
}

// ---------------------------------------------------------------- softmax

typedef struct {
    double zs;           // m*-shifted windowed partition sum
    long ndropped;       // terms never accumulated (chunk-skipped + per-term cut)
    long chunks_opened;
    long vecs_eval;
} WindowAcc;

static WindowAcc window_accumulate(const vec *lib, const ChunkBound *cb, int nchunks,
                                   const vec q, double m_star, double beta,
                                   double delta, double gamma) {
    WindowAcc w;
    w.zs = 0; w.ndropped = 0; w.chunks_opened = 0; w.vecs_eval = 0;
    double score_cut = m_star + (gamma - delta) / beta;
    for (int c = 0; c < nchunks; c++) {
        double ub = score_ub(&cb[c], q);
        if (ub < score_cut - MARGIN_REL * (1.0 + fabs(score_cut))) {
            w.ndropped += cb[c].len;
            continue;
        }
        w.chunks_opened++;
        const vec *base = &lib[(size_t)c * CHUNK];
        for (int j = 0; j < cb[c].len; j++) {
            double s = dot64(base[j], q);
            w.vecs_eval++;
            double diff = beta * (s - m_star);
            if (diff >= -(delta + SLACK)) {
                w.zs += exp(diff);
            } else {
                w.ndropped++;
            }
        }
    }
    return w;
}

typedef struct {
    double m_star;       // exact fp64 max score
    double ln_z_lo;      // certified lower bound on ln Z
    double ln_z_hi;      // certified upper bound on ln Z
    double width;        // ln_z_hi - ln_z_lo (certified rel. bound on Z, in nats)
    int iters;
    long chunks_opened;  // bounded search + all window passes
    long vecs_eval;
} DinkelbachResult;

static DinkelbachResult dinkelbach_softmax(const vec *lib, int n,
                                           const ChunkBound *cb, int nchunks,
                                           const vec q, double beta, double delta) {
    DinkelbachResult out;
    long op, sc;
    double m_star = bounded_max(lib, n, cb, nchunks, q, &op, &sc);
    out.m_star = m_star;
    out.chunks_opened = op;
    out.vecs_eval = sc;

    double gamma = 0.0;            // lower bound on ln Zs (m*-shifted)
    double best_lo = -1e300, best_hi = 1e300, best_width = 1e300;
    int iters = 0;

    for (int it = 0; it < MAX_ITERS; it++) {
        iters = it + 1;
        WindowAcc w = window_accumulate(lib, cb, nchunks, q, m_star, beta, delta, gamma);
        out.chunks_opened += w.chunks_opened;
        out.vecs_eval += w.vecs_eval;
        assert(w.zs > 0.0);        // the argmax term always survives the window

        double lo = log(w.zs);
        double hi = log(w.zs + (double)w.ndropped * exp(gamma - delta));
        double width = hi - lo;
        if (width < best_width) { best_width = width; best_lo = lo; best_hi = hi; }

        if (w.ndropped == 0) break;   // window already exact: nothing was dropped

        double gamma_next = gamma > lo ? gamma : lo;   // monotone guard
        if (gamma_next - gamma <= 1e-12 * (1.0 + fabs(gamma))) break;  // fixed point
        gamma = gamma_next;
    }

    out.ln_z_lo = beta * m_star + best_lo;
    out.ln_z_hi = beta * m_star + best_hi;
    out.width = best_width;
    out.iters = iters;
    return out;
}

// Naive fp64 reference: full materialization. Computes every score once into a
// cached array (the "materialized distribution"), then max-shift, exp, sum.
static double naive_softmax_lnz(const vec *lib, int n, const vec q, double beta,
                                int *argmax, double *m_out, double *score_buf) {
    double m = -1e300;
    for (int i = 0; i < n; i++) {
        double s = dot64(lib[i], q);
        score_buf[i] = s;
        if (s > m) { m = s; *argmax = i; }
    }
    double zs = 0;
    for (int i = 0; i < n; i++) zs += exp(beta * (score_buf[i] - m));
    if (m_out) *m_out = m;
    return beta * m + log(zs);
}

// ---------------------------------------------------------------- report

static int g_debug = 0;

static void run_dataset(const char *name, const vec *lib, int n, const vec q,
                        double beta, double delta) {
    int nchunks = (n + CHUNK - 1) / CHUNK;
    ChunkBound *cb = malloc((size_t)nchunks * sizeof(ChunkBound));

    double t0 = now_ms();
    build_index(lib, n, nchunks, cb);
    double t_index = now_ms() - t0;

    if (g_debug) {
        double ub_min = 1e300, ub_max = -1e300, ub_sum = 0;
        long c_lo = 0, c_mid = 0, c_hi = 0;
        double rad_min = 1e300, rad_max = -1e300;
        for (int c = 0; c < nchunks; c++) {
            double ub = score_ub(&cb[c], q);
            ub_min = fmin(ub_min, ub); ub_max = fmax(ub_max, ub); ub_sum += ub;
            if (ub < 0.71) c_lo++; else if (ub < 0.99) c_mid++; else c_hi++;
            rad_min = fmin(rad_min, cb[c].rad); rad_max = fmax(rad_max, cb[c].rad);
        }
        printf("[debug %s] nchunks=%d  rad in [%.3f, %.3f]\n", name, nchunks, rad_min, rad_max);
        printf("[debug %s] score_ub: min=%.3f mean=%.3f max=%.3f\n", name, ub_min, ub_sum / nchunks, ub_max);
        printf("[debug %s] chunks UB<0.71: %ld   [0.71,0.99): %ld   >=0.99: %ld\n\n",
               name, c_lo, c_mid, c_hi);
    }

    // Reference
    int ref_argmax = -1;
    double ref_m = 0;
    double *score_buf = malloc((size_t)n * sizeof(double));
    double ref_lnz = naive_softmax_lnz(lib, n, q, beta, &ref_argmax, &ref_m, score_buf);
    free(score_buf);

    // Dinkelbach + dual bounds
    DinkelbachResult d = dinkelbach_softmax(lib, n, cb, nchunks, q, beta, delta);

    // Deterministic exactness checks
    int sandwich_holds = (d.ln_z_lo <= ref_lnz && ref_lnz <= d.ln_z_hi);
    double measured_err = fabs((d.ln_z_lo + d.ln_z_hi) * 0.5 - ref_lnz);
    int bound_holds = (measured_err <= d.width + 1e-15);
    int mstar_exact = (d.m_star == ref_m);   // both fp64, same keys/query

    // Timing bands
    volatile double sink = 0;
    double *tbuf = malloc((size_t)n * sizeof(double));
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) {
        int am;
        sink += naive_softmax_lnz(lib, n, q, beta, &am, NULL, tbuf);
    }
    double t_naive = (now_ms() - t0) / REPS;
    free(tbuf);
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) {
        DinkelbachResult dd = dinkelbach_softmax(lib, n, cb, nchunks, q, beta, delta);
        sink += dd.ln_z_lo;
    }
    double t_dink = (now_ms() - t0) / REPS;
    (void)sink;

    printf("[%s]  N=%d  beta=%.1f  Delta=%.1f\n", name, n, beta, delta);
    printf("  m* (fp64)                    %.9f\n", d.m_star);
    printf("  ln Z  reference (fp64)       %.9f\n", ref_lnz);
    printf("  ln Z  dinkelbach sandwich    [%.9f, %.9f]\n", d.ln_z_lo, d.ln_z_hi);
    printf("  sandwich contains reference  %s\n", sandwich_holds ? "PASS" : "FAIL");
    printf("  measured |err| (midpoint)    %.3e   certified width %.3e   %s\n",
           measured_err, d.width, bound_holds ? "PASS" : "FAIL");
    printf("  dinkelbach iterations        %d\n", d.iters);
    printf("  m* exact vs fp64 reference   %s\n", mstar_exact ? "PASS" : "FAIL");
    printf("  chunks opened (search+win)   %ld / %d\n", d.chunks_opened, nchunks);
    printf("  vectors evaluated            %ld / %d\n", d.vecs_eval, n);
    printf("  index build                  %.2f ms\n", t_index);
    printf("  naive softmax                %.2f ms\n", t_naive);
    printf("  dinkelbach softmax           %.2f ms  (%.2fx naive)\n\n",
           t_dink, t_dink / t_naive);

    assert(sandwich_holds);
    assert(bound_holds);
    assert(mstar_exact);
    free(cb);
}

// ---------------------------------------------------------------- datasets

static void clustered_dataset(vec *lib, int n, vec q_out, float perturb) {
    vec cen[NC];
    for (int c = 0; c < NC; c++) {
        for (int j = 0; j < D; j++) cen[c][j] = randf();
        normalize(cen[c]);
    }
    for (int i = 0; i < n; i++) {
        int c = (int)((long)i * NC / n);
        for (int j = 0; j < D; j++) lib[i][j] = cen[c][j] + perturb * randf();
        normalize(lib[i]);
    }
    memcpy(q_out, lib[7 * (n / NC) + 123], sizeof(vec));
    for (int j = 0; j < D; j++) q_out[j] += 0.03f * randf();
    normalize(q_out);
}

int main(int argc, char **argv) {
    srand(42);
    int n = (argc > 1) ? atoi(argv[1]) : 100000;
    g_debug = (argc > 2 && strcmp(argv[2], "debug") == 0);
    printf("XENO exact softmax: Dinkelbach + dual bounds (C)   N=%d  D=%d  CHUNK=%d\n\n",
           n, D, CHUNK);

    // Isotropic: random unit vectors. beta=1 -> thermal window covers everything
    // (score spread << Delta), so no pruning is expected: honest negative on speed.
    {
        vec *lib = malloc((size_t)n * sizeof(vec));
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < D; j++) lib[i][j] = randf();
            normalize(lib[i]);
        }
        vec q;
        memcpy(q, lib[1234 % n], sizeof(vec));
        for (int i = 0; i < D; i++) q[i] += 0.03f * randf();
        normalize(q);
        run_dataset("isotropic", lib, n, q, 1.0, 28.0);
        free(lib);
    }

    // Clustered: 100 clusters, perturbation 0.15 (loose bounds). beta=100 ->
    // tight thermal window, but float ball UB is loose at D=64, so pruning is weak.
    {
        vec *lib = malloc((size_t)n * sizeof(vec));
        vec q;
        clustered_dataset(lib, n, q, 0.15f);
        run_dataset("clustered-0.15", lib, n, q, 100.0, 28.0);
        free(lib);
    }

    // Tight clustered: perturbation 0.05 -> small radius -> tight ball UB.
    // This is the regime where dual bounds should actually prune and win.
    {
        vec *lib = malloc((size_t)n * sizeof(vec));
        vec q;
        clustered_dataset(lib, n, q, 0.05f);
        run_dataset("clustered-tight", lib, n, q, 100.0, 28.0);
        free(lib);
    }

    return 0;
}