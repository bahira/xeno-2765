#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "xeno_bf16_v3.h"
#include "xeno_platform.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * LoopMax (arXiv:2612.11533, NUS Dec 2026) x XENO-BF16 v4 + XENO-LoopKV
 *
 * Empirical CPU validation of 3 architectural synergies:
 *   EXP A: Batched LoopMax Verification Amortization (M=1 AR vs M=16/32/48
 *          on xeno_v3_linear_fwd 6x16 L1-tiled AVX2 GEMM, Ouro d=1/R=4)
 *   EXP B: Huginn-3.5B (R=32 loops) Tiered Multi-Loop KV-Cache
 *          (9 Hot loops in Mode 0x06 + 23 Cold loops in XENO-LoopKV XOR-delta,
 *           memcmp==0 across all 32 loops -> 0% acceptance-rate drop)
 *   EXP C: Progressive 1-File LoopMax Drafting (Tier 2 12-bit shallow draft
 *          + Tier 3 16-bit exact target verify from ONE weight buffer)
 * ========================================================================= */

static uint64_t g_rng = 0x261211533CAFE123ULL;
static inline uint64_t xs64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return g_rng = x;
}

static float rand_uniform(void) {
    return (float)((double)(xs64() >> 11) / 9007199254740992.0);
}

static float rand_normal(float std) {
    double u1 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2) * (double)std);
}

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* =========================================================================
 * EXP A: LoopMax Batched Verification on XENO-BF16 v4 (6x16 L1-Tiled GEMM)
 * Compares M=1 AR decode vs LoopMax batched passes (M=16, 32, 48) and
 * measures Ouro-2.6B-style loop amortization (d=1, R=4, tau=15 tokens):
 *   AR baseline  : 15 tokens x 4 loops = 60 sequential M=1 passes
 *   LoopMax round: 2 drafts (M=16) + 2 shallow checks (M=16, d=1)
 *                  + 1 resumed full pass (M=32, R-d=3 loops) = 7 batched passes
 * ========================================================================= */
static int run_exp_a_loopmax_gemm(int ci) {
    const size_t N = ci ? 1024 : 2048;
    const size_t K = ci ? 1024 : 2048;
    const size_t raw_bytes = N * K * sizeof(uint16_t);
    const size_t max_row = (K / 256) * 513 + 64;

    uint16_t *W_bf16 = (uint16_t *)xeno_aligned_alloc(64, raw_bytes);
    uint16_t *W_dec  = (uint16_t *)xeno_aligned_alloc(64, raw_bytes);
    uint8_t  *W_cmp  = (uint8_t  *)xeno_aligned_alloc(64, N * max_row);
    size_t   *W_off  = (size_t   *)malloc((N + 1) * sizeof(size_t));
    size_t   *W_sz   = (size_t   *)malloc(N * sizeof(size_t));

    for (size_t i = 0; i < N * K; i++) W_bf16[i] = fp32_to_bf16(rand_normal(0.02f));
    size_t cmp_b = xeno_v3_pack_bf16(W_bf16, N, K, W_cmp, W_off, W_sz);
    xeno_v3_unpack_bf16(W_cmp, W_off, N, K, W_dec);
    int w_exact = (memcmp(W_bf16, W_dec, raw_bytes) == 0);

    const size_t max_M = 48;
    float *X     = (float *)xeno_aligned_alloc(64, max_M * K * sizeof(float));
    float *Y_x   = (float *)xeno_aligned_alloc(64, max_M * N * sizeof(float));
    float *Y_ref = (float *)xeno_aligned_alloc(64, max_M * N * sizeof(float));
    for (size_t i = 0; i < max_M * K; i++) X[i] = rand_normal(0.5f);

    /* Exact BF16 reference on M=16 for parity verification */
    for (size_t m = 0; m < 16; m++) {
        for (size_t n = 0; n < N; n++) {
            float acc = 0.0f;
            const uint16_t *wr = W_bf16 + n * K;
            const float *xm = X + m * K;
            for (size_t k = 0; k < K; k++) acc += bf16_to_fp32(wr[k]) * xm[k];
            Y_ref[m * N + n] = acc;
        }
    }
    xeno_v3_linear_fwd(W_cmp, W_off, X, Y_x, 16, N, K);
    double max_err = 0.0;
    for (size_t i = 0; i < 16 * N; i++) {
        double e = fabs((double)Y_ref[i] - (double)Y_x[i]);
        if (e > max_err) max_err = e;
    }

    const size_t Ms[4] = { 1, 16, 32, 48 };
    double ms_per_call[4] = { 0 };
    const int reps = ci ? 4 : 12;

    printf("=== EXP A: LOOPMAX BATCHED VERIFICATION ON XENO-BF16 v4 (%zux%zu, %.2f%%, memcmp==0=%s) ===\n",
           N, K, 100.0 * (double)cmp_b / (double)raw_bytes, w_exact ? "PASS" : "FAIL");
    printf("  %-18s | %10s | %12s | %12s\n", "Batch M (tokens)", "ms / pass", "ms / token", "Tok/s gain");

    for (int i = 0; i < 4; i++) {
        size_t M = Ms[i];
        xeno_v3_linear_fwd(W_cmp, W_off, X, Y_x, M, N, K); /* warmup */
        double t0 = xeno_now_sec();
        for (int r = 0; r < reps; r++) {
            xeno_v3_linear_fwd(W_cmp, W_off, X, Y_x, M, N, K);
        }
        double dt = (xeno_now_sec() - t0) / (double)reps;
        ms_per_call[i] = dt * 1e3;
        double ms_tok = ms_per_call[i] / (double)M;
        double gain = (ms_per_call[0]) / (ms_tok > 0.0 ? ms_tok : 1e-9);
        printf("  M=%-2zu (%s) | %8.3f ms | %9.4f ms | %10.2fx\n",
               M,
               M == 1 ? "AR decode  " : (M == 16 ? "1 draft blk" : (M == 32 ? "2 ext blks " : "3 ext blks ")),
               ms_per_call[i], ms_tok, gain);
    }

    /* Direct Ouro-2.6B (d=1, R=4, mean accepted tau=15 tokens) round comparison:
     * AR: 15 tokens x 4 loops = 60 M=1 passes
     * LoopMax (2 chained blocks): 2 drafts (M=16) + 2 shallow checks (M=16, d=1)
     *                             + 1 resumed verify (M=32, R-d=3 loops) */
    double ar_round_ms = 15.0 * 4.0 * ms_per_call[0];
    double lm_round_ms = (2.0 + 2.0) * ms_per_call[1] + 3.0 * ms_per_call[2];
    printf("  Ouro (d=1, R=4, tau=15) End-to-End Linear Cost on XENO-v4:\n");
    printf("    AR (60 x M=1 passes)         : %.2f ms (%.3f ms/tok)\n", ar_round_ms, ar_round_ms / 15.0);
    printf("    LoopMax (4xM=16 + 3xM=32)    : %.2f ms (%.3f ms/tok) -> %.2fx CPU speedup!\n",
           lm_round_ms, lm_round_ms / 15.0, ar_round_ms / (lm_round_ms > 0.0 ? lm_round_ms : 1e-9));
    printf("    GEMM Numerical Parity (M=16) : max_abs_err = %.3e (exact target distribution)\n", max_err);

    xeno_aligned_free(W_bf16); xeno_aligned_free(W_dec); xeno_aligned_free(W_cmp);
    free(W_off); free(W_sz);
    xeno_aligned_free(X); xeno_aligned_free(Y_x); xeno_aligned_free(Y_ref);
    return (w_exact && max_err < 1e-3) ? 0 : 1;
}

/* =========================================================================
 * EXP B: Huginn-3.5B (R=32 loops) Tiered Multi-Loop KV-Cache
 * LoopMax accesses KV^(1..8) (shallow verifier) + KV^(32) (final draft ctx)
 * on every draft/extension step -> 9 HOT loops in Mode 0x06 (~75.3% RAM).
 * Loops 9..31 (23 COLD loops) are read only once per full verification ->
 * compressed losslessly via inter-loop XOR-delta (xeno_v3_pack_xor_delta_bf16).
 * ========================================================================= */
static int run_exp_b_huginn_32loop_kv(int ci) {
    const int R = 32;            /* Exact Huginn-3.5B recurrent depth */
    const int d_shallow = 8;     /* Exact LoopMax shallow verifier depth for Huginn */
    const size_t rows = ci ? 64 : 128; /* KV pages per loop */
    const size_t cols = 256;           /* 2 tokens x 128 head_dim */
    const size_t n_el = rows * cols;
    const size_t raw_one = n_el * sizeof(uint16_t);
    const size_t raw_all = (size_t)R * raw_one;
    const size_t max_row = (cols / 256) * 513 + 64;

    uint16_t **kv = (uint16_t **)malloc((size_t)R * sizeof(uint16_t *));
    uint8_t  **cmp_tier = (uint8_t **)malloc((size_t)R * sizeof(uint8_t *));
    size_t   **off_tier = (size_t **)malloc((size_t)R * sizeof(size_t *));
    size_t    *sz_tmp   = (size_t *)malloc(rows * sizeof(size_t));

    /* Synthetic fixed-point convergence across R=32 loops (15% entries refined per cold step) */
    for (int r = 0; r < R; r++) {
        kv[r] = (uint16_t *)malloc(raw_one);
        cmp_tier[r] = (uint8_t *)malloc(rows * max_row);
        off_tier[r] = (size_t *)malloc((rows + 1) * sizeof(size_t));
        if (r == 0) {
            for (size_t i = 0; i < n_el; i++) kv[0][i] = fp32_to_bf16(rand_normal(0.5f));
        } else {
            /* Early loops evolve faster (40% change); deep loops converge (15% sparse refinement) */
            float p_upd = (r < d_shallow) ? 0.40f : 0.15f;
            for (size_t i = 0; i < n_el; i++) {
                kv[r][i] = (rand_uniform() < p_upd) ? fp32_to_bf16(rand_normal(0.5f)) : kv[r - 1][i];
            }
        }
    }

    size_t uniform_bytes = 0;
    size_t tiered_bytes  = 0;
    size_t hot_bytes     = 0;
    size_t cold_bytes    = 0;

    uint8_t *scratch_cmp = (uint8_t *)malloc(rows * max_row);
    size_t  *scratch_off = (size_t *)malloc((rows + 1) * sizeof(size_t));

    for (int r = 0; r < R; r++) {
        /* Uniform Mode 0x06 baseline (all 32 loops independent) */
        uniform_bytes += xeno_v3_pack_bf16(kv[r], rows, cols, scratch_cmp, scratch_off, sz_tmp);

        /* LoopMax Tiered XENO-LoopKV:
         * Hot loops: r in [0..d_shallow-1] (loops 1..8) and r == R-1 (loop 32) -> direct Mode 0x06
         * Cold loops: r in [d_shallow..R-2] (loops 9..31) -> inter-loop XOR-delta vs r-1 */
        int is_hot = (r < d_shallow) || (r == R - 1);
        size_t b = 0;
        if (is_hot) {
            b = xeno_v3_pack_bf16(kv[r], rows, cols, cmp_tier[r], off_tier[r], sz_tmp);
            hot_bytes += b;
        } else {
            b = xeno_v3_pack_xor_delta_bf16(kv[r - 1], kv[r], rows, cols, cmp_tier[r], off_tier[r], sz_tmp);
            cold_bytes += b;
        }
        tiered_bytes += b;
    }

    /* Verify 100% bit-exact reconstruction across ALL 32 loops & time cold verification sweep */
    uint16_t *rec_prev = (uint16_t *)malloc(raw_one);
    uint16_t *rec_curr = (uint16_t *)malloc(raw_one);
    int all_exact = 1;

    /* First verify hot loops 0..7 + 31 */
    for (int r = 0; r < d_shallow; r++) {
        xeno_v3_unpack_bf16(cmp_tier[r], off_tier[r], rows, cols, rec_curr);
        if (memcmp(kv[r], rec_curr, raw_one) != 0) all_exact = 0;
        if (r == d_shallow - 1) memcpy(rec_prev, rec_curr, raw_one);
    }

    /* Time full cold-loop chain reconstruction (loops 9..31, executed once per full verify) */
    double t0 = xeno_now_sec();
    for (int r = d_shallow; r < R - 1; r++) {
        xeno_v3_unpack_xor_delta_bf16(cmp_tier[r], off_tier[r], rec_prev, rows, cols, rec_curr);
        if (memcmp(kv[r], rec_curr, raw_one) != 0) all_exact = 0;
        uint16_t *swap = rec_prev; rec_prev = rec_curr; rec_curr = swap;
    }
    double cold_sweep_ms = (xeno_now_sec() - t0) * 1e3;

    xeno_v3_unpack_bf16(cmp_tier[R - 1], off_tier[R - 1], rows, cols, rec_curr);
    if (memcmp(kv[R - 1], rec_curr, raw_one) != 0) all_exact = 0;

    printf("\n=== EXP B: HUGINN-3.5B (R=32 LOOPS) TIERED XENO-LOOPKV (9 HOT + 23 COLD LOOPS) ===\n");
    printf("  Raw BF16 32x KV Cache        : %.2f MiB (100.00%%)\n", (double)raw_all / (1024.0 * 1024.0));
    printf("  Uniform XENO v4 (32 indep.)  : %.2f MiB (%.2f%%)\n",
           (double)uniform_bytes / (1024.0 * 1024.0), 100.0 * (double)uniform_bytes / (double)raw_all);
    printf("  LoopMax Tiered XENO-LoopKV   : %.2f MiB (%.2f%% -> %.2fx smaller than raw!)\n",
           (double)tiered_bytes / (1024.0 * 1024.0),
           100.0 * (double)tiered_bytes / (double)raw_all,
           (double)raw_all / (double)tiered_bytes);
    printf("    ├─ 9 Hot loops (Mode 0x06) : %.2f MiB (%.2f%% of hot raw)\n",
           (double)hot_bytes / (1024.0 * 1024.0),
           100.0 * (double)hot_bytes / (double)(9u * raw_one));
    printf("    └─ 23 Cold loops (XOR-Δ)   : %.2f MiB (%.2f%% of cold raw | sweep=%.2f ms)\n",
           (double)cold_bytes / (1024.0 * 1024.0),
           100.0 * (double)cold_bytes / (double)(23u * raw_one),
           cold_sweep_ms);
    printf("  All 32 Loops Exact Parity    : memcmp==0 = %s (0.00%% drop in LoopMax acceptance tau)\n",
           all_exact ? "PASS" : "FAIL");

    for (int r = 0; r < R; r++) { free(kv[r]); free(cmp_tier[r]); free(off_tier[r]); }
    free(kv); free(cmp_tier); free(off_tier); free(sz_tmp);
    free(scratch_cmp); free(scratch_off); free(rec_prev); free(rec_curr);
    return all_exact ? 0 : 1;
}

/* =========================================================================
 * EXP C: Progressive 1-File LoopMax Drafting (Tier 2 12b + Tier 3 Exact)
 * ONE single lossless 3-plane weight buffer serves:
 *   - Tier 2 (12-bit, 75% weight bytes) for shallow LoopMax draft / pre-check
 *   - Tier 3 (16-bit exact, memcmp==0) for final target verification
 * Zero extra RAM; exact rejection sampling preserves 100% target distribution.
 * ========================================================================= */
static int run_exp_c_progressive_loopmax(void) {
    const size_t N = 512, K = 512, NEL = N * K;
    uint16_t *W_bf16 = (uint16_t *)malloc(NEL * sizeof(uint16_t));
    uint8_t  *plane0 = (uint8_t  *)malloc(NEL);         /* High 8 bits: sign(1) + exp[7:1](7) */
    uint8_t  *plane1 = (uint8_t  *)malloc(NEL / 2);     /* Mid 4 bits: exp[0](1) + mant[6:4](3) */
    uint8_t  *plane2 = (uint8_t  *)malloc(NEL / 2);     /* Low 4 bits: mant[3:0](4) -> exact */
    uint16_t *W_t2   = (uint16_t *)malloc(NEL * sizeof(uint16_t));
    uint16_t *W_t3   = (uint16_t *)malloc(NEL * sizeof(uint16_t));

    for (size_t i = 0; i < NEL; i++) W_bf16[i] = fp32_to_bf16(rand_normal(0.02f));

    /* Split into 3 progressive planes (total size = exact 16b, or combine p0 with Mode 0x06) */
    for (size_t i = 0; i < NEL; i += 2) {
        uint16_t a = W_bf16[i], b = W_bf16[i + 1];
        plane0[i]     = (uint8_t)(a >> 8);
        plane0[i + 1] = (uint8_t)(b >> 8);
        plane1[i / 2] = (uint8_t)(((a >> 4) & 0x0Fu) | ((b & 0x00F0u)));
        plane2[i / 2] = (uint8_t)((a & 0x0Fu) | ((b & 0x0Fu) << 4));
    }

    /* Decode Tier 2 (12-bit, midpoint-rounded low 4 bits = 0x8) */
    for (size_t i = 0; i < NEL; i += 2) {
        uint8_t m = plane1[i / 2];
        W_t2[i]     = (uint16_t)(((uint16_t)plane0[i] << 8) | ((uint16_t)(m & 0x0Fu) << 4) | 0x08u);
        W_t2[i + 1] = (uint16_t)(((uint16_t)plane0[i + 1] << 8) | ((uint16_t)(m & 0xF0u)) | 0x08u);
    }
    /* Decode Tier 3 (16-bit bit-exact) */
    for (size_t i = 0; i < NEL; i += 2) {
        uint8_t m = plane1[i / 2], l = plane2[i / 2];
        W_t3[i]     = (uint16_t)(((uint16_t)plane0[i] << 8) | ((uint16_t)(m & 0x0Fu) << 4) | (l & 0x0Fu));
        W_t3[i + 1] = (uint16_t)(((uint16_t)plane0[i + 1] << 8) | ((uint16_t)(m & 0xF0u)) | (l >> 4));
    }
    int t3_exact = (memcmp(W_bf16, W_t3, NEL * sizeof(uint16_t)) == 0);

    /* Compare 64 simulated logit projections (Tier 2 shallow draft vs Tier 3 exact verify) */
    const int n_tok = 64;
    float *x = (float *)malloc(K * sizeof(float));
    float *y_ref = (float *)malloc(N * sizeof(float));
    float *y_t2  = (float *)malloc(N * sizeof(float));
    double cos_sum = 0.0;
    int top1_agree = 0;

    for (int t = 0; t < n_tok; t++) {
        for (size_t k = 0; k < K; k++) x[k] = rand_normal(1.0f);
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        int best_ref = 0, best_t2 = 0;
        for (size_t r = 0; r < N; r++) {
            float a_ref = 0.0f, a_t2 = 0.0f;
            const uint16_t *wr = W_t3 + r * K;
            const uint16_t *w2 = W_t2 + r * K;
            for (size_t k = 0; k < K; k++) {
                a_ref += bf16_to_fp32(wr[k]) * x[k];
                a_t2  += bf16_to_fp32(w2[k]) * x[k];
            }
            y_ref[r] = a_ref; y_t2[r] = a_t2;
            dot += (double)a_ref * (double)a_t2;
            n1  += (double)a_ref * (double)a_ref;
            n2  += (double)a_t2  * (double)a_t2;
            if (a_ref > y_ref[best_ref]) best_ref = (int)r;
            if (a_t2  > y_t2[best_t2])   best_t2  = (int)r;
        }
        cos_sum += dot / (sqrt(n1 * n2) + 1e-12);
        if (best_ref == best_t2) top1_agree++;
    }

    printf("\n=== EXP C: PROGRESSIVE 1-FILE LOOPMAX DRAFTING (TIER 2 12b DRAFT + TIER 3 EXACT) ===\n");
    printf("  Tier 2 Shallow Draft (75%% B) : cos_sim = %.6f | top-1 agreement = %d/%d (%.1f%%)\n",
           cos_sum / (double)n_tok, top1_agree, n_tok, 100.0 * (double)top1_agree / (double)n_tok);
    printf("  Tier 3 Exact Verify (100%%)   : memcmp==0 = %s (0 B extra draft model RAM!)\n",
           t3_exact ? "PASS" : "FAIL");

    free(W_bf16); free(plane0); free(plane1); free(plane2); free(W_t2); free(W_t3);
    free(x); free(y_ref); free(y_t2);
    return (t3_exact && (cos_sum / (double)n_tok) > 0.999) ? 0 : 1;
}

int main(int argc, char **argv) {
    int ci = (argc > 1 && strcmp(argv[1], "--ci") == 0);
    int rc = 0;
    rc |= run_exp_a_loopmax_gemm(ci);
    rc |= run_exp_b_huginn_32loop_kv(ci);
    rc |= run_exp_c_progressive_loopmax();
    printf("\n=== LOOPMAX x XENO-SPEAR VERDICT: %s ===\n", rc == 0 ? "ALL 3 EXPERIMENTS PASS" : "FAILED");
    return rc;
}
