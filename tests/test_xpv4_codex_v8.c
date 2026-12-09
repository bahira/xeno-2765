/* ============================================================================
 * test_xpv4_codex_v8.c — Comprehensive Verification of XENO-PHOTON CODEX v8.0
 *
 * Audits & verifies all 13 mathematical theorems, silicon primitives, and
 * algebraic solvers from XENO-PHOTON Master Codex v8.0 (XENO-SINGULARITY):
 *   1.  Theorems 1-3: Adversarial soundness of min(UB_box, UB_ball) (100k tests, 0 viol)
 *   2.  §2.2 Silicon: Exhaustive 15-bit __dp4a split [-16256,16256] + phi(f) bijection
 *   3.  Theorem 4: 4-level XPv4 (D=64 INT8/INT4, D=128 INT8) + Thermodynamic Oracle vs FP64
 *   4.  Theorem 3: Multi-query B=8 orthogonal needles (anti-ball-collapse proof)
 *   5.  §3.1 Veronese-Plucker 10D Ray-Tracing exact algebraic distance + splat retrieval
 *   6.  §3.1 Fast Gauss Transform (FGT 63D) exact ln KDE(q) vs FP64 brute force
 *   7.  §3.1 CRISPR-Cas9 16-mers One-Hot (0-error exact mismatch retrieval)
 *   8.  §3.1 XENO-SORT (20-bit Rademacher SimHash + Gray code + 2-pass Radix Sort)
 *   9.  §3.2 Exact Meet-in-the-Middle QUBO (14+4=18Q vs brute force; 20+4=24Q in --full-1m)
 *  10.  §3.3 Dinkelbach XENO-ROCS (63D Tanimoto) & XENO-SHARPE (63-factor) vs brute force
 *  11.  §3.4 XENO-OMP (8-sparse 64D Gabor dictionary recovery)
 *  12.  §4.4 Hestenes Jacobi SVD + Adjoint Plato's Key (A->B->C, 0 KV rebuild, rect D)
 *  13.  §4.3 XENO-LOOP-CG (31D Mesa-Optimization beats NW, 0 NaN) + §3.5 FMM M=15 audit
 *
 * Usage:
 *   ./test_xpv4_codex_v8           (fast CI verification, <3s)
 *   ./test_xpv4_codex_v8 --full-1m (also runs N=1,048,576 & 24Q benchmarks)
 * ============================================================================ */

#include "xeno_xpv4.h"
#include "../core/bf16/xeno_platform.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t lcg_next(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static inline float lcg_u01(uint32_t *s) {
    return (float)(lcg_next(s) >> 8) * (1.0f / 16777216.0f);
}

/* Codex §5.1: sum of 6 centered uniforms * sqrt(2) -> zero-mean unit-variance */
static inline float randn_codex(uint32_t *s) {
    float acc = 0.0f;
    for (int i = 0; i < 6; i++) acc += lcg_u01(s) - 0.5f;
    return acc * 1.41421356237f;
}

static double vec_cosine(const float *a, const float *b, int dim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int d = 0; d < dim; d++) {
        dot += (double)a[d] * (double)b[d];
        na  += (double)a[d] * (double)a[d];
        nb  += (double)b[d] * (double)b[d];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

static int g_failures = 0;
#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

/* ============================================================================
 * Test 1: Adversarial Soundness of min(UB_box, UB_ball) (100,000 checks)
 * ============================================================================ */
static void test_1_adversarial_bounds(void) {
    printf("[1/13] Theorems 1-3: Adversarial Soundness of UB_box & UB_ball (100,000 checks)...\n");
    const int N = 4096, D = 64;
    float *K = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    uint32_t s = 0xDEADBEEFu;

    for (int t = 0; t < N; t++) {
        float scale = (t % 17 == 0) ? 100.0f : ((t % 13 == 0) ? 1e-3f : 1.0f);
        for (int d = 0; d < D; d++) {
            float v = randn_codex(&s) * scale;
            if ((t % 97 == 0) && (d == (t % D))) v = -127.0f * scale; /* -127 clamp edge case */
            K[(size_t)t * (size_t)D + (size_t)d] = v;
        }
    }
    xpv4_index_t *idx = xpv4_create(K, NULL, N, D, 0);
    CHECK(idx != NULL, "xpv4_create failed");

    int viol_box = 0, viol_ball = 0;
    int total_checks = 0;
    int n_chunks = N / XPV4_CHUNK_SIZE;
    float Q[64];

    for (int qi = 0; qi < 400; qi++) {
        float qscale = (qi % 7 == 0) ? 50.0f : ((qi % 11 == 0) ? 1e-2f : 1.0f);
        for (int d = 0; d < D; d++) Q[d] = randn_codex(&s) * qscale;
        int scale_flag = qi & 1;
        double inv_sd = scale_flag ? (1.0 / sqrt((double)D)) : 1.0;

        for (int c = 0; c < n_chunks; c++) {
            float ub_box = 0.0f, ub_ball = 0.0f;
            xpv4_chunk_bounds(idx, c, Q, scale_flag, &ub_box, &ub_ball);
            double true_max = -1e300;
            for (int t = c * 16; t < (c + 1) * 16; t++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += (double)Q[d] * (double)K[(size_t)t * (size_t)D + (size_t)d];
                double sc = dot * inv_sd;
                if (sc > true_max) true_max = sc;
            }
            if ((double)ub_box  < true_max - 1e-6 * fabs(true_max)) viol_box++;
            if ((double)ub_ball < true_max - 1e-6 * fabs(true_max)) viol_ball++;
            total_checks++;
        }
    }
    xpv4_destroy(idx);
    free(K);
    printf("       %d chunk checks -> UB_box violations=%d, UB_ball violations=%d\n",
           total_checks, viol_box, viol_ball);
    CHECK(viol_box == 0 && viol_ball == 0, "Bound violation detected!");
}

/* ============================================================================
 * Test 2: §2.2 Silicon Primitives (15-bit __dp4a + Ordered Float Bijection)
 * ============================================================================ */
static void test_2_silicon_primitives(void) {
    printf("[2/13] Codex §2.2: Exhaustive 15-bit __dp4a split + phi(f) bijection...\n");
    int dp4a_err = 0;
    for (int q = -16256; q <= 16256; q++) {
        int16_t q15[1] = { (int16_t)q };
        int8_t  k8[1]  = { (int8_t)((q % 255) - 127) };
        int32_t got = xpv4_dp4a_15bit_dot(q15, k8, 1);
        int32_t ref = (int32_t)q * (int32_t)k8[0];
        if (got != ref) dp4a_err++;
    }
    /* Multi-element dot test D=128 */
    int16_t qvec[128];
    int8_t  kvec[128];
    uint32_t s = 0xCAFEBABEu;
    int32_t ref128 = 0;
    for (int d = 0; d < 128; d++) {
        qvec[d] = (int16_t)((int)(lcg_next(&s) % 32513u) - 16256);
        kvec[d] = (int8_t)((int)(lcg_next(&s) % 255u) - 127);
        ref128 += (int32_t)qvec[d] * (int32_t)kvec[d];
    }
    int32_t got128 = xpv4_dp4a_15bit_dot(qvec, kvec, 128);
    CHECK(dp4a_err == 0 && got128 == ref128, "15-bit __dp4a mismatch (err=%d, got=%d, ref=%d)", dp4a_err, got128, ref128);

    /* Monotone bijection phi(f) */
    int phi_err = 0;
    float special[8] = { -FLT_MAX, -100.5f, -1e-20f, -0.0f, 0.0f, 1e-20f, 100.5f, FLT_MAX };
    for (int i = 0; i < 8; i++) {
        uint32_t u = xpv4_float_to_ordered_u32(special[i]);
        float rt = xpv4_ordered_u32_to_float(u);
        if (memcmp(&special[i], &rt, sizeof(float)) != 0) phi_err++;
        if (i > 0) {
            uint32_t up = xpv4_float_to_ordered_u32(special[i - 1]);
            if (up >= u) phi_err++;
        }
    }
    for (int i = 0; i < 10000; i++) {
        float a = randn_codex(&s) * 1000.0f;
        float b = randn_codex(&s) * 1000.0f;
        uint32_t ua = xpv4_float_to_ordered_u32(a);
        uint32_t ub = xpv4_float_to_ordered_u32(b);
        if ((a < b && !(ua < ub)) || (a > b && !(ua > ub))) phi_err++;
    }
    printf("       32,513 exhaustive q15 values + D=128 exact (err=%d); phi(f) order+roundtrip err=%d\n",
           dp4a_err, phi_err);
    CHECK(phi_err == 0, "phi(f) bijection failed");
}

/* ============================================================================
 * Test 3 & 4: XPv4 D=64 (INT8/INT4), D=128 (INT8), Thermo Oracle & B=8 Batch
 * ============================================================================ */
static void test_3_4_core_and_batch(int full_1m) {
    const int N = full_1m ? (1 << 20) : (1 << 16);
    printf("[3/13] Theorem 4: XPv4 D=64 (INT8 & INT4) & D=128 (INT8) + Thermo Oracle (N=%d)...\n", N);

    /* D=64 AR(1) correlated KV with planted needle (Codex §5.1 seed 0xDEADBEEF) */
    const int D64 = 64;
    float *K64 = (float *)malloc((size_t)N * (size_t)D64 * sizeof(float));
    float *V64 = (float *)malloc((size_t)N * (size_t)D64 * sizeof(float));
    uint32_t s = 0xDEADBEEFu;
    float prev[64];
    for (int d = 0; d < D64; d++) prev[d] = randn_codex(&s);
    for (int t = 0; t < N; t++) {
        float *kt = K64 + (size_t)t * (size_t)D64;
        float *vt = V64 + (size_t)t * (size_t)D64;
        for (int d = 0; d < D64; d++) {
            prev[d] = 0.97f * prev[d] + 0.12f * randn_codex(&s);
            kt[d] = prev[d];
            vt[d] = randn_codex(&s);
        }
    }

    /* Plant 8 orthogonal needles (Theorem 3 multi-query anti-collapse test) */
    const int B = 8;
    float Q_batch[8 * 64];
    int needles[8];
    for (int b = 0; b < B; b++) {
        /* Gram-Schmidt orthogonal queries with ||Q||_2 = sqrt(64) */
        float *qb = Q_batch + b * D64;
        for (int d = 0; d < D64; d++) qb[d] = randn_codex(&s);
        for (int j = 0; j < b; j++) {
            const float *qj = Q_batch + j * D64;
            double dot = 0.0, nj = 0.0;
            for (int d = 0; d < D64; d++) { dot += qb[d] * qj[d]; nj += qj[d] * qj[d]; }
            for (int d = 0; d < D64; d++) qb[d] -= (float)(dot / nj) * qj[d];
        }
        double n2 = 0.0;
        for (int d = 0; d < D64; d++) n2 += qb[d] * qb[d];
        float sc = sqrtf((float)D64 / (float)n2);
        for (int d = 0; d < D64; d++) qb[d] *= sc;

        int pos = 1000 + b * (N / 10);
        needles[b] = pos;
        float *kn = K64 + (size_t)pos * (size_t)D64;
        for (int d = 0; d < D64; d++) kn[d] = qb[d] * (14.70f / sqrtf((float)D64));
    }

    /* Build INT8 & INT4 indexes */
    double t0 = xeno_now_sec();
    xpv4_index_t *idx_i8 = xpv4_init(K64, V64, N, 0);
    double t_build_i8 = (xeno_now_sec() - t0) * 1e3;
    xpv4_index_t *idx_i4 = xpv4_init(K64, V64, N, 1);

    /* FP64 brute force reference for Query 0 */
    const float beta = 5.5f;
    double bf_t0 = xeno_now_sec();
    double bf_max = -1e300;
    int bf_arg = 0;
    double *scores = (double *)malloc((size_t)N * sizeof(double));
    double inv_sd = 1.0 / sqrt((double)D64);
    for (int t = 0; t < N; t++) {
        double dot = 0.0;
        const float *kt = K64 + (size_t)t * (size_t)D64;
        for (int d = 0; d < D64; d++) dot += (double)Q_batch[d] * (double)kt[d];
        double sc = (double)beta * dot * inv_sd;
        scores[t] = sc;
        if (sc > bf_max) { bf_max = sc; bf_arg = t; }
    }
    double bf_z = 0.0, bf_e = 0.0;
    double bf_v[64] = {0};
    for (int t = 0; t < N; t++) {
        double w = exp(scores[t] - bf_max);
        bf_z += w;
        bf_e += w * (-scores[t] / (double)beta);
        const float *vt = V64 + (size_t)t * (size_t)D64;
        for (int d = 0; d < D64; d++) bf_v[d] += w * (double)vt[d];
    }
    float bf_vf[64];
    for (int d = 0; d < D64; d++) bf_vf[d] = (float)(bf_v[d] / bf_z);
    double bf_ms = (xeno_now_sec() - bf_t0) * 1e3;
    double bf_logz = bf_max + log(bf_z);
    double bf_F    = -bf_logz / (double)beta;
    double bf_S    = (double)beta * ((bf_e / bf_z) - bf_F);
    free(scores);

    /* XPv4 INT8 single query */
    float out_v8[64], out_v4[64];
    xpv4_thermo_t th8, th4;
    double q0 = xeno_now_sec();
    xpv4_query_thermo(idx_i8, Q_batch, beta, 1, 5.0f, NULL, NULL, out_v8, &th8);
    double q8_ms = (xeno_now_sec() - q0) * 1e3;

    double q1 = xeno_now_sec();
    xpv4_query_thermo(idx_i4, Q_batch, beta, 1, 5.0f, NULL, NULL, out_v4, &th4);
    double q4_ms = (xeno_now_sec() - q1) * 1e3;

    double cos8 = vec_cosine(out_v8, bf_vf, D64);
    double cos4 = vec_cosine(out_v4, bf_vf, D64);
    double F_err = fabs(th8.free_energy - bf_F);
    double S_err = fabs(th8.entropy - bf_S);

    printf("       D=64 INT8 (%.2f MiB, build %.1f ms): %.3f ms vs BF %.2f ms (%.1fx) | arg=%d (ref %d) | ck=%d/%d | cos=%.6f | |dF|=%.4f |dS|=%.4f\n",
           (double)xpv4_memory_bytes(idx_i8) / (1024.0 * 1024.0), t_build_i8,
           q8_ms, bf_ms, bf_ms / (q8_ms + 1e-9), th8.argmax, bf_arg, th8.chunks_opened, N / 16, cos8, F_err, S_err);
    printf("       D=64 INT4 (%.2f MiB): %.3f ms | arg=%d | ck=%d/%d | cos=%.5f\n",
           (double)xpv4_memory_bytes(idx_i4) / (1024.0 * 1024.0), q4_ms, th4.argmax, th4.chunks_opened, N / 16, cos4);

    CHECK(th8.argmax == bf_arg && th8.argmax == needles[0], "D64 INT8 argmax mismatch");
    CHECK(th4.argmax == bf_arg, "D64 INT4 argmax mismatch");
    CHECK(cos8 > 0.9995, "D64 INT8 cosine too low: %.6f", cos8);
    CHECK(cos4 > 0.990,  "D64 INT4 cosine too low: %.6f", cos4);
    CHECK(th8.chunks_opened <= 4, "D64 INT8 opened too many chunks: %d", th8.chunks_opened);
    CHECK(F_err < 0.05 && S_err < 0.05, "Thermo oracle error too large: dF=%.4f dS=%.4f", F_err, S_err);

    /* Test 4: B=8 Orthogonal Needles Batch (Theorem 3 anti-collapse) */
    printf("[4/13] Theorem 3: Multi-Query B=8 Orthogonal Needles (Anti-Ball-Collapse)...\n");
    float out_vb[8 * 64];
    xpv4_thermo_t thb[8];
    double qb0 = xeno_now_sec();
    xpv4_query_batch_thermo(idx_i8, Q_batch, B, beta, 1, 5.0f, NULL, NULL, out_vb, thb);
    double qb_ms = (xeno_now_sec() - qb0) * 1e3;
    int b_hits = 0, b_ck_tot = 0;
    for (int b = 0; b < B; b++) {
        if (thb[b].argmax == needles[b]) b_hits++;
        b_ck_tot += thb[b].chunks_opened;
    }
    printf("       B=8 hits=%d/8 | total_chunks=%d/%d (avg %.1f/query) | %.3f ms\n",
           b_hits, b_ck_tot, B * (N / 16), (double)b_ck_tot / B, qb_ms);
    CHECK(b_hits == 8 && b_ck_tot <= 32, "B=8 orthogonal needles failed (hits=%d, ck=%d)", b_hits, b_ck_tot);

    xpv4_destroy(idx_i8);
    xpv4_destroy(idx_i4);
    free(K64);
    free(V64);

    /* D=128 INT8 test */
    const int D128 = 128;
    const int N128 = full_1m ? (1 << 20) : (1 << 15);
    float *K128 = (float *)malloc((size_t)N128 * (size_t)D128 * sizeof(float));
    float *V128 = (float *)malloc((size_t)N128 * (size_t)D128 * sizeof(float));
    float prev128[128];
    for (int d = 0; d < D128; d++) prev128[d] = randn_codex(&s);
    for (int t = 0; t < N128; t++) {
        float *kt = K128 + (size_t)t * (size_t)D128;
        float *vt = V128 + (size_t)t * (size_t)D128;
        for (int d = 0; d < D128; d++) {
            prev128[d] = 0.97f * prev128[d] + 0.12f * randn_codex(&s);
            kt[d] = prev128[d];
            vt[d] = randn_codex(&s);
        }
    }
    float Q128[128];
    double qn2 = 0.0;
    for (int d = 0; d < D128; d++) { Q128[d] = randn_codex(&s); qn2 += Q128[d] * Q128[d]; }
    float qsc = sqrtf((float)D128 / (float)qn2);
    for (int d = 0; d < D128; d++) Q128[d] *= qsc;
    int pos128 = 1000 + (N128 / 3);
    for (int d = 0; d < D128; d++) K128[(size_t)pos128 * (size_t)D128 + (size_t)d] = Q128[d] * (14.70f / sqrtf((float)D128));

    xpv4_index_t *idx128 = xpv4_create(K128, V128, N128, D128, 0);
    float out128[128];
    xpv4_thermo_t th128;
    double q128_0 = xeno_now_sec();
    xpv4_query_thermo(idx128, Q128, 5.5f, 1, 5.0f, NULL, NULL, out128, &th128);
    double q128_ms = (xeno_now_sec() - q128_0) * 1e3;
    printf("       D=128 INT8 (N=%d, %.2f MiB): %.3f ms | arg=%d (ref %d) | ck=%d/%d\n",
           N128, (double)xpv4_memory_bytes(idx128) / (1024.0 * 1024.0), q128_ms,
           th128.argmax, pos128, th128.chunks_opened, N128 / 16);
    CHECK(th128.argmax == pos128 && th128.chunks_opened <= 8, "D128 failed");
    xpv4_destroy(idx128);
    free(K128);
    free(V128);
}

/* ============================================================================
 * Test 5: §3.1 Veronese-Plucker 10D Volumetric Ray-Tracing
 * ============================================================================ */
static void test_5_veronese_ray(void) {
    printf("[5/13] Codex §3.1: Veronese-Plucker 10D Ray-Tracing exact distance & splat query...\n");
    const int N = 16384;
    float *P = (float *)malloc((size_t)N * 3u * sizeof(float));
    float *K10 = (float *)malloc((size_t)N * 10u * sizeof(float));
    uint32_t s = 0x51501234u;
    /* Spatially clustered 3D splats (64 clusters of 256 splats, as in Morton/XENO-SORT 3DGS) */
    float sc_c[64 * 3];
    for (int i = 0; i < 64 * 3; i++) sc_c[i] = (lcg_u01(&s) - 0.5f) * 20.0f;
    for (int t = 0; t < N; t++) {
        int c = t / 256;
        float x = sc_c[3 * c]     + (lcg_u01(&s) - 0.5f) * 0.6f;
        float y = sc_c[3 * c + 1] + (lcg_u01(&s) - 0.5f) * 0.6f;
        float z = sc_c[3 * c + 2] + (lcg_u01(&s) - 0.5f) * 0.6f;
        P[3 * t] = x; P[3 * t + 1] = y; P[3 * t + 2] = z;
        xpv4_veronese_key(x, y, z, K10 + (size_t)t * 10u);
    }
    float o[3] = { 1.2f, -0.8f, 0.5f };
    float d[3] = { 0.26726124f, 0.53452248f, 0.80178373f }; /* unit vector (1,2,3)/sqrt(14) */
    float beta = 2.0f, gamma = 0.05f;
    float Q10[10];
    xpv4_veronese_query(o, d, beta, gamma, Q10);

    /* Algebraic identity check over all N splats */
    double od = o[0] * d[0] + o[1] * d[1] + o[2] * d[2];
    double op[3] = { o[0] - od * d[0], o[1] - od * d[1], o[2] - od * d[2] };
    double op2 = op[0] * op[0] + op[1] * op[1] + op[2] * op[2];

    double max_alg_err = 0.0;
    double bf_best = -1e300;
    int bf_idx = 0;
    for (int t = 0; t < N; t++) {
        double x = P[3 * t], y = P[3 * t + 1], z = P[3 * t + 2];
        double pd = x * d[0] + y * d[1] + z * d[2];
        double dx = (x - o[0]) - (pd - od) * d[0];
        double dy = (y - o[1]) - (pd - od) * d[1];
        double dz = (z - o[2]) - (pd - od) * d[2];
        double dist2 = dx * dx + dy * dy + dz * dz;
        double ref = (double)beta * op2 - (double)beta * dist2 - (double)gamma * pd;

        double got = 0.0;
        for (int j = 0; j < 10; j++) got += (double)Q10[j] * (double)K10[(size_t)t * 10u + (size_t)j];
        double err = fabs(got - ref);
        if (err > max_alg_err) max_alg_err = err;
        if (ref > bf_best) { bf_best = ref; bf_idx = t; }
    }

    xpv4_index_t *idx = xpv4_create(K10, NULL, N, 10, 0);
    int got_idx = -1, ck = 0;
    float got_sc = 0.0f;
    xpv4_argmax_exact(idx, Q10, 0, -FLT_MAX, K10, &got_idx, &got_sc, &ck);
    printf("       max_algebraic_err=%.3e | exact hit=%d (ref %d) | chunks=%d/%d\n",
           max_alg_err, got_idx, bf_idx, ck, N / 16);
    CHECK(max_alg_err < 1e-4 && got_idx == bf_idx, "Veronese 10D failed");
    xpv4_destroy(idx);
    free(K10);
    free(P);
}

/* ============================================================================
 * Test 6: §3.1 Fast Gauss Transform (FGT 63D -> 64D)
 * ============================================================================ */
static void test_6_fgt_63d(void) {
    printf("[6/13] Codex §3.1: Fast Gauss Transform (FGT 63D -> 64D) exact ln KDE(q)...\n");
    const int N = 16384, D_IN = 63, N_CLUST = 64;
    float *X = (float *)malloc((size_t)N * (size_t)D_IN * sizeof(float));
    float *K64 = (float *)malloc((size_t)N * 64u * sizeof(float));
    float centers[64 * 63];
    uint32_t s = 0xF00DCAFEu;
    for (int i = 0; i < N_CLUST * D_IN; i++) centers[i] = randn_codex(&s) * 1.2f;
    for (int t = 0; t < N; t++) {
        int c = t / (N / N_CLUST);
        for (int d = 0; d < D_IN; d++) {
            X[(size_t)t * (size_t)D_IN + (size_t)d] = centers[c * D_IN + d] + randn_codex(&s) * 0.15f;
        }
    }
    xpv4_fgt_lift_keys(X, N, D_IN, K64);
    xpv4_index_t *idx = xpv4_create(K64, NULL, N, 64, 0);

    float q[63];
    for (int d = 0; d < D_IN; d++) q[d] = centers[7 * D_IN + d] + randn_codex(&s) * 0.05f;
    const float beta = 3.0f;

    /* FP64 brute-force ln KDE */
    double max_ex = -1e300;
    double *ex = (double *)malloc((size_t)N * sizeof(double));
    for (int t = 0; t < N; t++) {
        double d2 = 0.0;
        for (int d = 0; d < D_IN; d++) {
            double diff = (double)q[d] - (double)X[(size_t)t * (size_t)D_IN + (size_t)d];
            d2 += diff * diff;
        }
        ex[t] = -0.5 * (double)beta * d2;
        if (ex[t] > max_ex) max_ex = ex[t];
    }
    double sum_e = 0.0;
    for (int t = 0; t < N; t++) sum_e += exp(ex[t] - max_ex);
    double ref_logkde = max_ex + log(sum_e);
    free(ex);

    int ck = 0;
    double got_logkde = xpv4_fgt_query_logkde(idx, K64, q, D_IN, beta, 12.0f, &ck);
    double err = fabs(got_logkde - ref_logkde);
    printf("       ln KDE(q): got=%.6f ref=%.6f | abs_err=%.3e | chunks=%d/%d\n",
           got_logkde, ref_logkde, err, ck, N / 16);
    CHECK(err < 1e-4, "FGT 63D error too high: %.3e", err);

    xpv4_destroy(idx);
    free(K64);
    free(X);
}

/* ============================================================================
 * Test 7 & 8: §3.1 CRISPR 16-mers One-Hot & XENO-SORT (SimHash+Gray+Radix)
 * ============================================================================ */
static void test_7_8_crispr_and_sort(void) {
    printf("[7/13] Codex §3.1: CRISPR-Cas9 16-mers One-Hot (0-error mismatch retrieval)...\n");
    const int N = 16384;
    float *K = (float *)calloc((size_t)N * 64u, sizeof(float));
    uint32_t s = 0xC0FFEE16u;
    for (int t = 0; t < N; t++) {
        for (int pos = 0; pos < 16; pos++) {
            int base = (int)((lcg_next(&s) >> 24) & 3u);
            K[(size_t)t * 64u + (size_t)(pos * 4 + base)] = 1.0f;
        }
    }
    /* Query = token 7777 with 1 deliberate mismatch */
    float Q[64];
    memcpy(Q, K + (size_t)7777u * 64u, 64u * sizeof(float));
    for (int b = 0; b < 4; b++) {
        if (Q[b] == 1.0f) { Q[b] = 0.0f; Q[(b + 1) & 3] = 1.0f; break; }
    }
    xpv4_index_t *idx = xpv4_create(K, NULL, N, 64, 0);
    int arg = -1, ck = 0;
    float mx = 0.0f;
    xpv4_argmax_exact(idx, Q, 0, -FLT_MAX, K, &arg, &mx, &ck);
    int mismatches = (int)lrintf(16.0f - mx);
    printf("       hit=%d (expected 7777) | score=%.1f -> mismatches=%d (exact=1) | chunks=%d/%d\n",
           arg, mx, mismatches, ck, N / 16);
    CHECK(arg == 7777 && mismatches == 1, "CRISPR 16-mer retrieval failed");
    xpv4_destroy(idx);

    printf("[8/13] Codex §3.1: XENO-SORT (20-bit Rademacher SimHash + Gray + Radix O(N))...\n");
    int *perm = (int *)malloc((size_t)N * sizeof(int));
    uint8_t *seen = (uint8_t *)calloc((size_t)N, 1);
    xpv4_simhash_gray_sort(K, N, 64, 0xDEADBEEFu, perm);
    int valid_perm = 1;
    for (int i = 0; i < N; i++) {
        if (perm[i] < 0 || perm[i] >= N || seen[perm[i]]) { valid_perm = 0; break; }
        seen[perm[i]] = 1;
    }
    printf("       N=%d valid bijection=%s\n", N, valid_perm ? "YES" : "NO");
    CHECK(valid_perm == 1, "XENO-SORT permutation invalid");
    free(seen);
    free(perm);
    free(K);
}

/* ============================================================================
 * Test 9: §3.2 Exact Meet-in-the-Middle QUBO (14+4=18Q vs BF; 20+4=24Q --full-1m)
 * ============================================================================ */
static void test_9_qubo(int full_1m) {
    printf("[9/13] Codex §3.2: Exact Meet-in-the-Middle QUBO (14+4=18Q vs brute force)...\n");
    /* 18-qubit verification against exact 2^18 brute force */
    {
        const int n_in = 14, n_out = 4, n_tot = 18;
        uint32_t s = 0x1337C0DEu;
        float h[18];
        for (int i = 0; i < n_tot; i++) h[i] = (lcg_u01(&s) - 0.5f) * 3.0f;

        int eu[80], ev[80];
        float eJ[80];
        int ne = 0;
        for (int e = 0; e < 24; e++) {
            int u = e % n_in, v = (e * 5 + 3) % n_in;
            if (u != v) { eu[ne] = u; ev[ne] = v; eJ[ne] = (lcg_u01(&s) - 0.5f) * 1.6f; ne++; }
        }
        for (int e = 0; e < 16; e++) {
            eu[ne] = (e * 3) % n_in; ev[ne] = n_in + (e % n_out); eJ[ne] = (lcg_u01(&s) - 0.5f) * 1.0f; ne++;
        }
        for (int e = 0; e < 6; e++) {
            int u = n_in + (e % n_out), v = n_in + ((e + 1) % n_out);
            if (u != v) { eu[ne] = u; ev[ne] = v; eJ[ne] = (lcg_u01(&s) - 0.5f) * 1.8f; ne++; }
        }

        /* Brute force 2^18 = 262,144 states */
        double bf_E = 1e300;
        uint64_t bf_mask = 0;
        for (uint32_t m = 0; m < (1u << n_tot); m++) {
            double E = 0.0;
            for (int i = 0; i < n_tot; i++) E += (double)h[i] * (((m >> i) & 1u) ? 1.0 : -1.0);
            for (int e = 0; e < ne; e++) {
                double su = ((m >> eu[e]) & 1u) ? 1.0 : -1.0;
                double sv = ((m >> ev[e]) & 1u) ? 1.0 : -1.0;
                E += (double)eJ[e] * su * sv;
            }
            if (E < bf_E) { bf_E = E; bf_mask = m; }
        }

        xpv4_qubo_result_t res;
        double t0 = xeno_now_sec();
        int rc = xpv4_qubo_solve(n_in, n_out, h, ne, eu, ev, eJ, &res);
        double ms = (xeno_now_sec() - t0) * 1e3;
        printf("       18Q (262,144 states): E_got=%.6f vs E_bf=%.6f (diff=%.2e) | ck=%lld | pruned_out=%lld/16 | %.2f ms\n",
               res.best_energy, bf_E, fabs(res.best_energy - bf_E),
               (long long)res.chunks_opened, (long long)res.outer_pruned, ms);
        CHECK(rc == 0 && fabs(res.best_energy - bf_E) < 1e-5, "18Q QUBO mismatch!");
        (void)bf_mask;
    }

    if (full_1m) {
        /* Codex §5.1 exact 24Q (20+4 = 16,777,216 states, seed 0x1337C0DE) */
        const int n_in = 20, n_out = 4;
        uint32_t s = 0x1337C0DEu;
        float h[32];
        for (int i = 0; i < 32; i++) h[i] = (lcg_u01(&s) - 0.5f) * 3.0f;
        int eu[128], ev[128];
        float eJ[128];
        int ne = 0;
        for (int e = 0; e < 40; e++) {
            int u = e % 20, v = (e * 7 + 3) % 20;
            if (u != v) { eu[ne] = u; ev[ne] = v; eJ[ne] = (lcg_u01(&s) - 0.5f) * 1.6f; ne++; }
        }
        for (int e = 0; e < 32; e++) {
            eu[ne] = (e * 5) % 20; ev[ne] = 20 + (e % n_out); eJ[ne] = (lcg_u01(&s) - 0.5f) * 1.0f; ne++;
        }
        for (int e = 0; e < 8; e++) {
            int u = 20 + (e % n_out), v = 20 + ((e * 5 + 1) % n_out);
            if (u != v) { eu[ne] = u; ev[ne] = v; eJ[ne] = (lcg_u01(&s) - 0.5f) * 1.8f; ne++; }
        }
        xpv4_qubo_result_t res24;
        double t0 = xeno_now_sec();
        int rc = xpv4_qubo_solve(n_in, n_out, h, ne, eu, ev, eJ, &res24);
        double ms = (xeno_now_sec() - t0) * 1e3;
        printf("       24Q FULL (16,777,216 states, seed 0x1337C0DE): E_best=%.6f | ck=%lld/%lld (%.4f%%) | %.2f ms\n",
               res24.best_energy, (long long)res24.chunks_opened, (long long)(16LL * 65536LL),
               100.0 * (double)res24.chunks_opened / (16.0 * 65536.0), ms);
        CHECK(rc == 0 && res24.best_energy < -10.0, "24Q QUBO failed");
    }
}

/* ============================================================================
 * Test 10: §3.3 Dinkelbach XENO-ROCS & XENO-SHARPE
 * ============================================================================ */
static void test_10_dinkelbach(int full_1m) {
    const int N = full_1m ? (1 << 20) : (1 << 15);
    const int D_IN = 63;
    printf("[10/13] Codex §3.3: Dinkelbach XENO-ROCS & XENO-SHARPE (N=%d)...\n", N);

    /* XENO-ROCS (seed 0x5150ABCD) */
    {
        float *K_lift = (float *)malloc((size_t)N * 64u * sizeof(float));
        int n_scaf = full_1m ? 4096 : 256;
        float *scafs = (float *)malloc((size_t)n_scaf * (size_t)D_IN * sizeof(float));
        uint32_t s = 0x5150ABCDu;
        for (int i = 0; i < n_scaf * D_IN; i++) {
            float u = lcg_u01(&s);
            scafs[i] = (u > 0.65f) ? (1.5f * u) : (0.15f * u);
        }
        for (int t = 0; t < N; t++) {
            int sc = t / (N / n_scaf);
            if (sc >= n_scaf) sc = n_scaf - 1;
            float *dst = K_lift + (size_t)t * 64u;
            double n2 = 0.0;
            for (int d = 0; d < D_IN; d++) {
                float v = scafs[(size_t)sc * (size_t)D_IN + (size_t)d] + (lcg_u01(&s) - 0.5f) * 0.08f;
                if (v < 0.0f) v = 0.0f;
                dst[d] = v;
                n2 += (double)v * (double)v;
            }
            dst[D_IN] = (float)(-n2);
        }
        xpv4_index_t *idx = xpv4_create(K_lift, NULL, N, 64, 0);

        float q[63];
        int tgt = 5000 % N;
        double qn2 = 0.0;
        for (int d = 0; d < D_IN; d++) {
            q[d] = K_lift[(size_t)tgt * 64u + (size_t)d] + (lcg_u01(&s) - 0.5f) * 0.03f;
            if (q[d] < 0.0f) q[d] = 0.0f;
            qn2 += (double)q[d] * (double)q[d];
        }
        /* Brute force exact ROCS */
        double bf_rocs = -1.0;
        int bf_idx = 0;
        for (int t = 0; t < N; t++) {
            const float *kt = K_lift + (size_t)t * 64u;
            double dot = 0.0;
            for (int d = 0; d < D_IN; d++) dot += (double)q[d] * (double)kt[d];
            double kn2 = -(double)kt[D_IN];
            double r = dot / (qn2 + kn2 - dot);
            if (r > bf_rocs) { bf_rocs = r; bf_idx = t; }
        }
        int got_idx = -1, iters = 0, ck = 0;
        float got_rocs = 0.0f;
        double t0 = xeno_now_sec();
        xpv4_rocs_query(idx, K_lift, q, D_IN, 8, &got_idx, &got_rocs, &iters, &ck);
        double ms = (xeno_now_sec() - t0) * 1e3;
        printf("        ROCS: got_idx=%d (ref %d) | Tanimoto=%.6f (ref %.6f) | iters=%d | ck=%d/%d | %.3f ms\n",
               got_idx, bf_idx, got_rocs, bf_rocs, iters, ck, N / 16, ms);
        CHECK(fabs((double)got_rocs - bf_rocs) < 1e-5, "ROCS optimum mismatch!");
        xpv4_destroy(idx);
        free(scafs);
        free(K_lift);
    }

    /* XENO-SHARPE (seed 0x20261205) */
    {
        float *K_lift = (float *)malloc((size_t)N * 64u * sizeof(float));
        int n_strat = full_1m ? 4096 : 256;
        float *strats = (float *)malloc((size_t)n_strat * (size_t)D_IN * sizeof(float));
        uint32_t s = 0x20261205u;
        for (int p = 0; p < n_strat; p++) {
            double n2 = 0.0;
            for (int d = 0; d < D_IN; d++) {
                float v = randn_codex(&s);
                strats[(size_t)p * (size_t)D_IN + (size_t)d] = v;
                n2 += (double)v * (double)v;
            }
            float inv = 1.0f / (float)sqrt(n2);
            for (int d = 0; d < D_IN; d++) strats[(size_t)p * (size_t)D_IN + (size_t)d] *= inv;
        }
        for (int t = 0; t < N; t++) {
            int p = t / (N / n_strat);
            if (p >= n_strat) p = n_strat - 1;
            float *dst = K_lift + (size_t)t * 64u;
            for (int d = 0; d < D_IN; d++) {
                dst[d] = strats[(size_t)p * (size_t)D_IN + (size_t)d] + randn_codex(&s) * 0.05f;
            }
            float sigma = 0.08f + lcg_u01(&s) * 0.12f;
            dst[D_IN] = -sigma;
        }
        xpv4_index_t *idx = xpv4_create(K_lift, NULL, N, 64, 0);

        float mu[63];
        int tgt_p = 77 % n_strat;
        for (int d = 0; d < D_IN; d++) mu[d] = strats[(size_t)tgt_p * (size_t)D_IN + (size_t)d] * 0.35f;
        const float rf = 0.02f;

        double bf_sh = -1e300;
        int bf_idx = 0;
        for (int t = 0; t < N; t++) {
            const float *kt = K_lift + (size_t)t * 64u;
            double ret = 0.0;
            for (int d = 0; d < D_IN; d++) ret += (double)mu[d] * (double)kt[d];
            double sh = (ret - (double)rf) / (-(double)kt[D_IN]);
            if (sh > bf_sh) { bf_sh = sh; bf_idx = t; }
        }
        int got_idx = -1, iters = 0, ck = 0;
        float got_sh = 0.0f;
        double t0 = xeno_now_sec();
        xpv4_sharpe_query(idx, K_lift, mu, D_IN, rf, 8, &got_idx, &got_sh, &iters, &ck);
        double ms = (xeno_now_sec() - t0) * 1e3;
        printf("        SHARPE: got_idx=%d (ref %d) | Sharpe=%.6f (ref %.6f) | iters=%d | ck=%d/%d | %.3f ms\n",
               got_idx, bf_idx, got_sh, bf_sh, iters, ck, N / 16, ms);
        CHECK(fabs((double)got_sh - bf_sh) < 1e-4, "SHARPE optimum mismatch!");
        xpv4_destroy(idx);
        free(strats);
        free(K_lift);
    }
}

/* ============================================================================
 * Test 11: §3.4 XENO-OMP (8-sparse 64D Gabor dictionary)
 * ============================================================================ */
static void test_11_omp(void) {
    printf("[11/13] Codex §3.4: XENO-OMP (Dual UB_{|.|} + MGS, 8-sparse Gabor)...\n");
    const int N = 16384, D = 64;
    float *Dict = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    /* Codex §3.4/§5.1 Gabor dictionary (scaled to N=16384: 256 centers x 64 freq/phase) */
    for (int t = 0; t < N; t++) {
        float center = (float)(t >> 6) * (64.0f / 256.0f);
        float freq   = 0.15f + (float)((t >> 2) & 15) * 0.18f;
        float width  = 1.6f  + (float)(t & 3) * 0.35f;
        float phase  = (float)(t & 3) * 0.7854f;
        float *row = Dict + (size_t)t * (size_t)D;
        double n2 = 0.0;
        for (int d = 0; d < D; d++) {
            float x = (float)d - center;
            float v = expf(-(x * x) / (2.0f * width * width)) * cosf(freq * x + phase);
            row[d] = v;
            n2 += (double)v * (double)v;
        }
        float inv = 1.0f / (float)sqrt(n2 + 1e-12);
        for (int d = 0; d < D; d++) row[d] *= inv;
    }

    int true_idx[8]    = { 512, 2345, 4800, 7123, 9456, 11890, 13777, 15600 };
    float true_coef[8] = { 3.5f, -2.8f, 4.1f, -1.9f, 2.6f, -3.3f, 2.2f, -2.4f };
    float sig[64] = {0};
    for (int k = 0; k < 8; k++) {
        const float *atom = Dict + (size_t)true_idx[k] * (size_t)D;
        for (int d = 0; d < D; d++) sig[d] += true_coef[k] * atom[d];
    }

    xpv4_index_t *idx = xpv4_create(Dict, NULL, N, D, 0);
    int rec_idx[8];
    float rec_coef[8];
    float res_norm = 0.0f;
    int total_ck = 0;
    xpv4_omp_solve(idx, Dict, sig, 8, rec_idx, rec_coef, &res_norm, &total_ck);

    int matched = 0;
    for (int k = 0; k < 8; k++) {
        for (int j = 0; j < 8; j++) {
            if (rec_idx[k] == true_idx[j] && fabsf(rec_coef[k] - true_coef[j]) < 1e-3f) {
                matched++;
                break;
            }
        }
    }
    printf("        OMP 8-sparse recovery: %d/8 atoms+coefs exact | residual=%.3e | total_ck=%d\n",
           matched, res_norm, total_ck);
    CHECK(matched == 8 && res_norm < 1e-4f, "XENO-OMP failed (matched=%d, res=%.3e)", matched, res_norm);
    xpv4_destroy(idx);
    free(Dict);
}

/* ============================================================================
 * Test 12: §4.4 Hestenes Jacobi SVD + Adjoint Plato's Key (A->B->C, 0 rebuild)
 * ============================================================================ */
static void test_12_plato_svd(void) {
    printf("[12/13] Codex §4.4: Hestenes Jacobi SVD + Adjoint Plato's Key (A->B->C, 0 rebuild)...\n");
    const int D = 64, M = 512, N_BANK = 8192;
    uint32_t s = 0x20261205u;

    /* 1. Verify Hestenes Jacobi SVD on random 64x64 matrix (14 sweeps) */
    double A[64 * 64], U[64 * 64], S[64], V[64 * 64];
    for (int i = 0; i < D * D; i++) A[i] = (double)randn_codex(&s);
    double t0 = xeno_now_sec();
    int rc = xpv4_jacobi_svd_f64(A, D, D, 14, U, S, V);
    double svd_ms = (xeno_now_sec() - t0) * 1e3;

    double max_rec = 0.0, max_orth = 0.0;
    for (int i = 0; i < D; i++) {
        for (int j = 0; j < D; j++) {
            double rec = 0.0, uut = 0.0;
            for (int k = 0; k < D; k++) {
                rec += U[i * D + k] * S[k] * V[j * D + k];
                uut += U[k * D + i] * U[k * D + j];
            }
            double er = fabs(rec - A[i * D + j]);
            double eo = fabs(uut - (i == j ? 1.0 : 0.0));
            if (er > max_rec)  max_rec  = er;
            if (eo > max_orth) max_orth = eo;
        }
    }
    printf("        Jacobi SVD 64x64 (14 sweeps, %.2f ms): rec_err=%.3e | orth_err=%.3e\n",
           svd_ms, max_rec, max_orth);
    CHECK(rc == 0 && max_rec < 1e-10 && max_orth < 1e-11, "Jacobi SVD precision failed");

    /* 2. Adjoint Plato's Key A(64D) -> B(96D rectangular!) with 0 KV rebuild */
    const int dA = 64, dB = 96;
    /* Construct ground-truth orthonormal R_true[dB x dA] from QR of random matrix */
    double R_true[96 * 64];
    for (int j = 0; j < dA; j++) {
        for (int i = 0; i < dB; i++) R_true[i * dA + j] = (double)randn_codex(&s);
        for (int k = 0; k < j; k++) {
            double dot = 0.0;
            for (int i = 0; i < dB; i++) dot += R_true[i * dA + k] * R_true[i * dA + j];
            for (int i = 0; i < dB; i++) R_true[i * dA + j] -= dot * R_true[i * dA + k];
        }
        double n2 = 0.0;
        for (int i = 0; i < dB; i++) n2 += R_true[i * dA + j] * R_true[i * dA + j];
        double inv = 1.0 / sqrt(n2);
        for (int i = 0; i < dB; i++) R_true[i * dA + j] *= inv;
    }
    float s_true = 1.85f;
    float *XA = (float *)malloc((size_t)M * (size_t)dA * sizeof(float));
    float *YB = (float *)malloc((size_t)M * (size_t)dB * sizeof(float));
    for (int m = 0; m < M; m++) {
        for (int j = 0; j < dA; j++) XA[m * dA + j] = randn_codex(&s);
        for (int i = 0; i < dB; i++) {
            double acc = 0.0;
            for (int j = 0; j < dA; j++) acc += R_true[i * dA + j] * (double)XA[m * dA + j];
            YB[m * dB + i] = (float)(s_true * acc) + randn_codex(&s) * 0.04f;
        }
    }
    float muA[64], muB[96], R_fit[96 * 64], s_fit = 0.0f;
    xpv4_procrustes_fit(XA, YB, M, dA, dB, muA, muB, R_fit, &s_fit);

    /* Freeze KV bank in Model A (64D), query from Model B (96D) via Adjoint R_fit^T * Q_B */
    float *KA = (float *)malloc((size_t)N_BANK * (size_t)dA * sizeof(float));
    for (int t = 0; t < N_BANK * dA; t++) KA[t] = randn_codex(&s) * 0.5f;
    int tgt = 3456;
    float needle_A[64];
    for (int j = 0; j < dA; j++) { needle_A[j] = randn_codex(&s); KA[tgt * dA + j] = needle_A[j] * 2.5f; }
    xpv4_index_t *idxA = xpv4_create(KA, KA, N_BANK, dA, 0);

    /* Model B query corresponding to needle_A: Q_B = s_true * R_true * needle_A */
    float Q_B[96], Q_A_adj[64];
    for (int i = 0; i < dB; i++) {
        double acc = 0.0;
        for (int j = 0; j < dA; j++) acc += R_true[i * dA + j] * (double)needle_A[j];
        Q_B[i] = (float)(s_true * acc);
    }
    xpv4_plato_query_adjoint(R_fit, dB, dA, Q_B, Q_A_adj);

    float out_v[64];
    xpv4_thermo_t th;
    xpv4_query_thermo(idxA, Q_A_adj, 5.5f, 1, 5.0f, NULL, NULL, out_v, &th);
    double cos_rec = vec_cosine(out_v, KA + (size_t)tgt * (size_t)dA, dA);
    printf("        Rect Procrustes 64D->96D: s_fit=%.3f (true %.2f) | 0-rebuild hit=%d (ref %d) | cos=%.6f\n",
           s_fit, s_true, th.argmax, tgt, cos_rec);
    CHECK(th.argmax == tgt && cos_rec > 0.995 && fabsf(s_fit - s_true) < 0.08f, "Adjoint Plato's Key failed");

    xpv4_destroy(idxA);
    free(KA); free(XA); free(YB);
}

/* ============================================================================
 * Test 13: §4.3 XENO-LOOP-CG (31D Mesa-Opt) & §3.5 XENO-FMM M=15 Constants
 * ============================================================================ */
static void test_13_loop_cg_and_fmm(void) {
    printf("[13/13] Codex §4.3 XENO-LOOP-CG (31D Mesa-Opt) & §3.5 FMM M=15 NNLS Audit...\n");

    /* 1. XENO-LOOP-CG (Codex §5.1 seed 0x31415926) */
    const int N = 16384, D_IN = 31, N_CLUST = 64;
    float *X = (float *)malloc((size_t)N * (size_t)D_IN * sizeof(float));
    float *K32 = (float *)malloc((size_t)N * 32u * sizeof(float));
    float *Y = (float *)malloc((size_t)N * sizeof(float));
    float centers[64 * 31];
    uint32_t s = 0x31415926u;
    for (int i = 0; i < N_CLUST * D_IN; i++) centers[i] = (lcg_u01(&s) - 0.5f) * 3.0f;

    for (int t = 0; t < N; t++) {
        int c = t / (N / N_CLUST);
        float *xt = X + (size_t)t * (size_t)D_IN;
        for (int d = 0; d < D_IN; d++) {
            xt[d] = centers[c * D_IN + d] + (lcg_u01(&s) - 0.5f) * 0.36f;
        }
        double s1 = 0.0, s2 = 0.0;
        for (int d = 0; d < 15; d++) s1 += 0.25 * (double)(d + 1) * (double)xt[d];
        for (int d = 15; d < 31; d++) s2 += (double)xt[d] * (double)xt[d];
        Y[t] = (float)(2.5 * sin(0.8 * s1) + 0.6 * s2 + 1.2 * ((double)xt[0] - (double)xt[1]));
    }
    xpv4_fgt_lift_keys(X, N, D_IN, K32);
    xpv4_index_t *idx = xpv4_create(K32, NULL, N, 32, 0);

    double se_nw = 0.0, se_cg = 0.0;
    int n_eval = 16, tot_ck = 0, nan_cnt = 0;
    for (int q = 0; q < n_eval; q++) {
        int c = (q * 3 + 5) % N_CLUST;
        float xq[31];
        for (int d = 0; d < D_IN; d++) xq[d] = centers[c * D_IN + d] + (lcg_u01(&s) - 0.5f) * 0.25f;
        double s1 = 0.0, s2 = 0.0;
        for (int d = 0; d < 15; d++) s1 += 0.25 * (double)(d + 1) * (double)xq[d];
        for (int d = 15; d < 31; d++) s2 += (double)xq[d] * (double)xq[d];
        double y_true = 2.5 * sin(0.8 * s1) + 0.6 * s2 + 1.2 * ((double)xq[0] - (double)xq[1]);

        float nw = 0.0f, cg = 0.0f;
        int ck = 0;
        xpv4_loop_cg_solve(idx, K32, Y, xq, D_IN, 3.0f, 10.0f, 1e-4f, 16, &nw, &cg, &ck);
        if (isnan(cg) || isinf(cg)) nan_cnt++;
        se_nw += ((double)nw - y_true) * ((double)nw - y_true);
        se_cg += ((double)cg - y_true) * ((double)cg - y_true);
        tot_ck += ck;
    }
    double rmse_nw = sqrt(se_nw / n_eval);
    double rmse_cg = sqrt(se_cg / n_eval);
    printf("        LOOP-CG 31D (16 queries): RMSE NW=%.4f -> CG=%.4f (%.2fx better, 0 NaN=%s, avg_ck=%.1f/%d)\n",
           rmse_nw, rmse_cg, rmse_nw / (rmse_cg + 1e-9), nan_cnt == 0 ? "YES" : "NO",
           (double)tot_ck / n_eval, N / 16);
    CHECK(nan_cnt == 0 && rmse_cg < rmse_nw, "XENO-LOOP-CG failed to beat NW cleanly");
    xpv4_destroy(idx);
    free(X); free(K32); free(Y);

    /* 2. Audit Codex §3.5 FMM M=15 NNLS constants on r in [0.05, 15.0] */
    static const double ALPHAS[15] = {
        1e-3, 6.9205e-3, 1.8206e-2, 4.7893e-2, 1.2599e-1,
        3.3145e-1, 8.7193e-1, 2.2938, 6.0342, 15.874,
        41.760, 109.86, 289.00, 760.26, 2000.0
    };
    static const double WEIGHTS[15] = {
        6.9007e-2, 4.8867e-2, 7.4729e-2, 0.11842, 0.19447,
        0.31350, 0.51022, 0.82581, 1.3413, 2.1732,
        3.5283, 5.7157, 9.2887, 14.997, 24.787
    };
    double max_rel_err = 0.0, worst_r = 0.0;
    for (int i = 0; i <= 10000; i++) {
        /* Log-spaced grid on [0.05, 15.0] */
        double r = 0.05 * pow(15.0 / 0.05, (double)i / 10000.0);
        double approx = 0.0;
        for (int m = 0; m < 15; m++) approx += WEIGHTS[m] * exp(-ALPHAS[m] * r * r);
        double exact = 1.0 / r;
        double rel = fabs(approx - exact) / exact;
        if (rel > max_rel_err) { max_rel_err = rel; worst_r = r; }
    }
    printf("        FMM M=15 NNLS constants on r in [0.05, 15.0]: max_rel_err=%.3e (at r=%.4f) [Codex claims 2.80e-4]\n",
           max_rel_err, worst_r);
    CHECK(max_rel_err < 1e-3, "FMM M=15 constants exceeded 1e-3 relative error!");
}

/* ============================================================================
 * Test 14: TOP10-REPORT E1 Blocker Fix — Causal Query (t <= max_tok) + lnZ Merge
 * ============================================================================ */
static void test_14_causal_lnz_merge(void) {
    printf("[14/17] TOP10 E1 Fix: Causal XPv4 prefix/window online lnZ merge vs FP64 oracle...\n");
    const int N = 4096, D = 64;
    float *K = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *V = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    uint32_t s = 0xCA05A164u;
    for (int t = 0; t < N * D; t++) {
        K[t] = randn_codex(&s) * 0.4f;
        V[t] = randn_codex(&s);
    }
    /* Plant a decoy future needle AFTER causal horizon (must NOT leak!) */
    float Q[64];
    for (int d = 0; d < D; d++) Q[d] = randn_codex(&s);
    for (int d = 0; d < D; d++) {
        K[(size_t)1500 * D + d] = Q[d] * 1.8f;  /* valid causal hit */
        K[(size_t)3000 * D + d] = Q[d] * 8.0f;  /* future decoy (must be masked!) */
    }

    xpv4_index_t *idx = xpv4_create(K, V, N, D, 0);
    const float beta = 3.0f;
    const int split_pos = 1800; /* prefix [0..1800] */
    const int query_pos = 2000; /* local window (1800..2000] */

    /* FP64 exact causal oracle over t in [0..2000] */
    double inv_sd = 1.0 / sqrt((double)D);
    double scores[2001];
    double mx = -1e300;
    int bf_arg = 0;
    for (int t = 0; t <= query_pos; t++) {
        double dot = 0.0;
        for (int d = 0; d < D; d++) dot += (double)Q[d] * (double)K[(size_t)t * D + d];
        scores[t] = (double)beta * dot * inv_sd;
        if (scores[t] > mx) { mx = scores[t]; bf_arg = t; }
    }
    double z_ref = 0.0, v_ref[64] = {0};
    for (int t = 0; t <= query_pos; t++) {
        double w = exp(scores[t] - mx);
        z_ref += w;
        for (int d = 0; d < D; d++) v_ref[d] += w * (double)V[(size_t)t * D + d];
    }
    float v_reff[64];
    for (int d = 0; d < D; d++) v_reff[d] = (float)(v_ref[d] / z_ref);
    double logz_ref = mx + log(z_ref);

    /* XPv4 prefix [0..1800] (uses delta_cut=14, passes K_raw/V_raw for exact L0) */
    float v_pref[64];
    xpv4_thermo_t th_pref;
    xpv4_query_causal(idx, Q, split_pos, beta, 1, 14.0f, K, V, v_pref, &th_pref);

    /* Local causal window (1800..2000] */
    double mx_loc = -1e300;
    for (int t = split_pos + 1; t <= query_pos; t++) if (scores[t] > mx_loc) mx_loc = scores[t];
    double z_loc = 0.0, v_locd[64] = {0};
    for (int t = split_pos + 1; t <= query_pos; t++) {
        double w = exp(scores[t] - mx_loc);
        z_loc += w;
        for (int d = 0; d < D; d++) v_locd[d] += w * (double)V[(size_t)t * D + d];
    }
    float v_loc[64];
    for (int d = 0; d < D; d++) v_loc[d] = (float)(v_locd[d] / z_loc);
    double logz_loc = mx_loc + log(z_loc);

    float v_merged[64];
    double logz_merged = 0.0;
    xpv4_softmax_merge(D, v_pref, th_pref.log_z, v_loc, logz_loc, v_merged, &logz_merged);

    double cos_c = vec_cosine(v_merged, v_reff, D);
    double dlz   = fabs(logz_merged - logz_ref);
    printf("        causal arg=%d (ref %d, future decoy 3000 ignored) | |dlnZ|=%.2e | cos=%.6f\n",
           th_pref.argmax, bf_arg, dlz, cos_c);
    CHECK(th_pref.argmax == 1500 && cos_c > 0.9999 && dlz < 1e-3, "Causal lnZ merge failed");

    xpv4_destroy(idx);
    free(K); free(V);
}

/* ============================================================================
 * Test 15: XENO-HESTON-COV — Single-Pass Covariance Sensitivity (Greeks)
 * ============================================================================ */
static void test_15_heston_cov_grad(void) {
    printf("[15/17] XENO-HESTON-COV: Single-pass exact grad_Q E_beta[V] = beta*Cov(K,V)...\n");
    const int N = 4096, D = 64;
    float *K = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *V = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    uint32_t s = 0x4E5709C0u;
    for (int t = 0; t < N; t++) {
        for (int d = 0; d < D; d++) K[(size_t)t * D + d] = randn_codex(&s) * 0.35f;
        /* Nonlinear barrier-like payoff correlated with K[0], K[1] */
        float k0 = K[(size_t)t * D], k1 = K[(size_t)t * D + 1];
        V[(size_t)t * D] = sinf(k0 * 2.0f) + 0.5f * k1 * k1;
        for (int d = 1; d < D; d++) V[(size_t)t * D + d] = 0.0f;
    }
    xpv4_index_t *idx = xpv4_create(K, V, N, D, 0);
    float Q[64];
    for (int d = 0; d < D; d++) Q[d] = randn_codex(&s) * 0.5f;

    const float beta = 2.0f;
    double ev = 0.0, grad[64];
    int ck = 0;
    int rc = xpv4_cov_grad_f64(idx, Q, beta, 0, 20.0f, K, V, 0, &ev, grad, &ck);

    /* Centered finite difference oracle on Q[0] and Q[1] */
    double eps_fd = 1e-4;
    double fd[2];
    for (int axis = 0; axis < 2; axis++) {
        double vals[2];
        for (int dir = -1; dir <= 1; dir += 2) {
            float Qp[64];
            memcpy(Qp, Q, sizeof(Qp));
            Qp[axis] += (float)(dir * eps_fd);
            double mx = -1e300;
            double *sc = (double *)malloc((size_t)N * sizeof(double));
            for (int t = 0; t < N; t++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += (double)Qp[d] * (double)K[(size_t)t * D + d];
                sc[t] = (double)beta * dot;
                if (sc[t] > mx) mx = sc[t];
            }
            double ws = 0.0, wvs = 0.0;
            for (int t = 0; t < N; t++) {
                double w = exp(sc[t] - mx);
                ws  += w;
                wvs += w * (double)V[(size_t)t * D];
            }
            free(sc);
            vals[(dir + 1) >> 1] = wvs / ws;
        }
        fd[axis] = (vals[1] - vals[0]) / (2.0 * eps_fd);
    }

    double err0 = fabs(grad[0] - fd[0]);
    double err1 = fabs(grad[1] - fd[1]);
    printf("        ev=%.5f | grad[0]=%.6f (FD %.6f, err=%.2e) | grad[1]=%.6f (FD %.6f, err=%.2e) | ck=%d/%d\n",
           ev, grad[0], fd[0], err0, grad[1], fd[1], err1, ck, N / 16);
    CHECK(rc == 0 && err0 < 1e-4 && err1 < 1e-4, "Heston single-pass Cov grad mismatch");

    xpv4_destroy(idx);
    free(K); free(V);
}

/* ============================================================================
 * Test 16: XENO-RICCI-DIMENSION — Dual-Scale LID & OOD Void Detector
 * ============================================================================ */
static void test_16_ricci_lid(void) {
    printf("[16/17] XENO-RICCI-DIMENSION: Dual-scale LID (d=2 & d=4) + OOD Void Probe...\n");
    const int N = 16384, D_IN = 63;
    float *X = (float *)calloc((size_t)N * (size_t)D_IN, sizeof(float));
    float *K64 = (float *)malloc((size_t)N * 64u * sizeof(float));
    uint32_t s = 0x41CC12D0u;

    /* Half 0 (0..8191): uniform box on 2D submanifold centered at c0 = +3.0 along coord 10 */
    /* Half 1 (8192..16383): uniform box on 4D submanifold centered at c1 = -3.0 along coord 10 */
    for (int t = 0; t < N; t++) {
        float *row = X + (size_t)t * (size_t)D_IN;
        if (t < N / 2) {
            row[0]  = (lcg_u01(&s) - 0.5f) * 2.0f;
            row[1]  = (lcg_u01(&s) - 0.5f) * 2.0f;
            row[10] = 3.0f;
        } else {
            for (int d = 0; d < 4; d++) row[d] = (lcg_u01(&s) - 0.5f) * 2.0f;
            row[10] = -3.0f;
        }
    }
    xpv4_fgt_lift_keys(X, N, D_IN, K64);
    xpv4_index_t *idx = xpv4_create(K64, NULL, N, 64, 0);

    float x_d2[63]  = {0}; x_d2[10]  = 3.0f;
    float x_d4[63]  = {0}; x_d4[10]  = -3.0f;
    float x_ood[63] = {0}; x_ood[10] = 0.0f; x_ood[20] = 6.0f;

    double lid2 = 0.0, lid4 = 0.0, lz_d2_1 = 0.0, lz_d2_2 = 0.0, lz_d4_1 = 0.0, lz_d4_2 = 0.0;
    double lid_ood = 0.0, lz_ood1 = 0.0, lz_ood2 = 0.0;
    xpv4_ricci_lid_f64(idx, K64, x_d2,  D_IN, 0.14, 0.24, &lid2,    &lz_d2_1, &lz_d2_2);
    xpv4_ricci_lid_f64(idx, K64, x_d4,  D_IN, 0.24, 0.34, &lid4,    &lz_d4_1, &lz_d4_2);
    xpv4_ricci_lid_f64(idx, K64, x_ood, D_IN, 0.14, 0.24, &lid_ood, &lz_ood1, &lz_ood2);

    printf("        Manifold d=2 -> d_hat=%.3f (lnZ1=%.2f) | Manifold d=4 -> d_hat=%.3f (lnZ1=%.2f) | OOD void lnZ1=%.2f\n",
           lid2, lz_d2_1, lid4, lz_d4_1, lz_ood1);
    CHECK(fabs(lid2 - 2.0) < 0.25 && fabs(lid4 - 4.0) < 0.35 && lz_ood1 < lz_d2_1 - 50.0,
          "Ricci LID or OOD void detection failed");

    xpv4_destroy(idx);
    free(K64); free(X);
}

/* ============================================================================
 * Test 17: XENO-DP-ORACLE — Adaptive-Cutoff Differential Privacy Sampler
 * ============================================================================ */
static void test_17_dp_oracle(void) {
    printf("[17/17] XENO-DP-ORACLE: Calibrated delta_cut = eps + ln(N/delta) Exponential Mechanism...\n");
    const int N = 256, D = 64;
    float *K = (float *)calloc((size_t)N * (size_t)D, sizeof(float));
    float Q[64] = {0};
    Q[0] = 1.0f;
    /* Two clusters of utilities: 128 items at u=4.0, 128 items at u=2.0 */
    for (int t = 0; t < N; t++) {
        K[(size_t)t * D] = (t < 128) ? 4.0f : 2.0f;
    }
    xpv4_index_t *idx = xpv4_create(K, NULL, N, D, 0);

    const double eps = 2.0, delta = 1e-6, delta_u = 1.0;
    /* beta = eps/(2*delta_u) = 1.0; utility gap = 4.0 - 2.0 = 2.0 -> P(top) = 1/(1 + exp(-2.0)) = 0.880797 */
    double p_expected = 1.0 / (1.0 + exp(-2.0));
    int top_hits = 0, ck_last = 0;
    double dcut_used = 0.0;
    const int DRAWS = 2000;
    for (int i = 0; i < DRAWS; i++) {
        int picked = -1;
        int rc = xpv4_dp_sample(idx, Q, 0, eps, delta, delta_u, (uint64_t)(i + 1), K, &picked, &dcut_used, &ck_last);
        if (rc == 0 && picked >= 0 && picked < 128) top_hits++;
    }
    double emp_p = (double)top_hits / (double)DRAWS;
    double dcut_ref = eps + log((double)N / delta);
    printf("        delta_cut=%.3f (ref %.3f) | empirical P(top)=%.4f vs exact DP=%.4f (diff=%.4f)\n",
           dcut_used, dcut_ref, emp_p, p_expected, fabs(emp_p - p_expected));
    CHECK(fabs(dcut_used - dcut_ref) < 1e-6 && fabs(emp_p - p_expected) < 0.035,
          "DP Exponential Mechanism distribution mismatch");

    xpv4_destroy(idx);
    free(K);
}

int main(int argc, char **argv) {
    int full_1m = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--full-1m") == 0) full_1m = 1;
    }

    printf("=== XENO-PHOTON MASTER CODEX v8.0 + PDF JEWELS — VERIFICATION (%s) ===\n",
           full_1m ? "FULL 1M + 24Q BENCH" : "FAST CI SUITE");
    double t_all = xeno_now_sec();

    test_1_adversarial_bounds();
    test_2_silicon_primitives();
    test_3_4_core_and_batch(full_1m);
    test_5_veronese_ray();
    test_6_fgt_63d();
    test_7_8_crispr_and_sort();
    test_9_qubo(full_1m);
    test_10_dinkelbach(full_1m);
    test_11_omp();
    test_12_plato_svd();
    test_13_loop_cg_and_fmm();
    test_14_causal_lnz_merge();
    test_15_heston_cov_grad();
    test_16_ricci_lid();
    test_17_dp_oracle();

    printf("=== DONE in %.2f s | failures=%d ===\n", xeno_now_sec() - t_all, g_failures);
    return g_failures == 0 ? 0 : 1;
}
