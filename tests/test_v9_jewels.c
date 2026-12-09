#include "xeno_bf16_v3.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x58454E4F3039ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double next_u01(void) {
    return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
}
static float next_gauss(float std) {
    double u1 = next_u01() + 1e-12;
    double u2 = next_u01();
    return (float)(std * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int test_wave1_mode07_and_fused_gemv(void) {
    const size_t rows = 128, cols = 896; /* Qwen2.5-0.5B hidden dim (3*256 + 2*64) */
    const size_t n = rows * cols;
    uint16_t *w   = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *rec = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *rec_nt = NULL;
    float    *x   = (float *)malloc(cols * sizeof(float));
    float    *y_fused = (float *)malloc(rows * sizeof(float));
    float    *y_rows  = (float *)malloc(rows * sizeof(float));
    float    *y_ref   = (float *)malloc(rows * sizeof(float));

    /* 32-byte aligned buffer for NT test */
    void *raw_nt = malloc(n * sizeof(uint16_t) + 64u);
    rec_nt = (uint16_t *)(((uintptr_t)raw_nt + 31u) & ~(uintptr_t)31u);

    for (size_t i = 0; i < n; i++) w[i] = f32_to_bf16(next_gauss(0.02f));
    /* Mix diverse row regimes to hit ALL 8 modes (0x00..0x07) */
    for (size_t c = 0; c < cols; c++) {
        w[0 * cols + c] = f32_to_bf16(1.0f + 0.001f * (float)(c & 63)); /* const exp -> 0x00 */
        w[1 * cols + c] = (c % 5 == 0) ? f32_to_bf16(next_gauss(0.05f)) : 0u; /* sparse -> 0x05 */
        uint16_t rnd_e = (uint16_t)(100u + (next_u64() % 51u));
        w[2 * cols + c] = (uint16_t)(((next_u64() & 1u) << 15) | (rnd_e << 7) | (next_u64() & 0x7Fu)); /* random -> 0x03/0x02 */
        w[3 * cols + c] = f32_to_bf16(next_gauss(1.5f)); /* wider exp -> 0x06/0x07 */
    }
    for (size_t c = 0; c < cols; c++) x[c] = next_gauss(1.0f);

    size_t max_row = (cols / 256u) * 513u + (cols % 256u) * 2u + 64u;
    uint8_t *cmp = (uint8_t *)malloc(rows * max_row);
    size_t  *off = (size_t *)malloc((rows + 1u) * sizeof(size_t));
    size_t  *rsz = (size_t *)malloc(rows * sizeof(size_t));

    size_t packed = xeno_v3_pack_bf16(w, rows, cols, cmp, off, rsz);
    double ratio = 100.0 * (double)packed / (double)(n * sizeof(uint16_t));

    xeno_v3_unpack_bf16(cmp, off, rows, cols, rec);
    if (memcmp(w, rec, n * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: Wave1 Mode 0x07 standard unpack memcmp != 0\n");
        return 1;
    }

    xeno_v3_unpack_bf16_nt(cmp, off, rows, cols, rec_nt);
    if (memcmp(w, rec_nt, n * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: Wave1 NT unpack memcmp != 0\n");
        return 1;
    }

    /* Check Gaussian compression ratio improvement (< 73.5% thanks to Mode 0x07 Top7-3Bit!) */
    uint16_t *wg = (uint16_t *)malloc(64u * 1024u * sizeof(uint16_t));
    uint8_t  *cg = (uint8_t *)malloc(64u * (4u * 513u + 64u));
    size_t   *og = (size_t *)malloc(65u * sizeof(size_t));
    size_t   *sg = (size_t *)malloc(64u * sizeof(size_t));
    for (size_t i = 0; i < 64u * 1024u; i++) wg[i] = f32_to_bf16(next_gauss(0.02f));
    size_t pg = xeno_v3_pack_bf16(wg, 64u, 1024u, cg, og, sg);
    double ratio_g = 100.0 * (double)pg / (double)(64u * 1024u * sizeof(uint16_t));
    uint16_t *wg_rec = (uint16_t *)malloc(64u * 1024u * sizeof(uint16_t));
    xeno_v3_unpack_bf16(cg, og, 64u, 1024u, wg_rec);
    if (memcmp(wg, wg_rec, 64u * 1024u * sizeof(uint16_t)) != 0 || ratio_g >= 73.5) {
        fprintf(stderr, "FAIL: Mode 0x07 Gaussian ratio=%.2f%% (expected <73.5%%)\n", ratio_g);
        return 1;
    }
    free(wg); free(cg); free(og); free(sg); free(wg_rec);

    /* Fused batch==1 GEMV parity check */
    xeno_v3_linear_fwd(cmp, off, x, y_fused, 1u, rows, cols);
    xeno_v3_linear_fwd_rows(cmp, off, x, y_rows, 1u, rows, cols, 0u, rows / 2u);
    xeno_v3_linear_fwd_rows(cmp, off, x, y_rows, 1u, rows, cols, rows / 2u, rows);
    xeno_bf16_gemv_scalar(w, x, y_ref, rows, cols);

    double max_err = 0.0;
    for (size_t r = 0; r < rows; r++) {
        double ref_d = 0.0;
        for (size_t c = 0; c < cols; c++) ref_d += (double)bf16_to_f32(w[r * cols + c]) * (double)x[c];
        double e1 = fabs((double)y_fused[r] - ref_d);
        double e2 = fabs((double)y_rows[r] - ref_d);
        double tol = 1e-4 * (fabs(ref_d) + 1.0);
        if (e1 > tol || e2 > tol) {
            fprintf(stderr, "FAIL: Fused GEMV row %zu err=%.3e / %.3e (ref=%.6g)\n", r, e1, e2, ref_d);
            return 1;
        }
        if (e1 > max_err) max_err = e1;
    }

    /* Check AVX-512 dispatch symbol safely executes */
    float *y_512 = (float *)malloc(rows * sizeof(float));
    xeno_bf16_gemv_avx512(w, x, y_512, rows, cols);
    for (size_t r = 0; r < rows; r++) {
        double e = fabs((double)y_512[r] - (double)y_ref[r]);
        if (e > 1e-4 * (fabs((double)y_ref[r]) + 1.0)) {
            fprintf(stderr, "FAIL: xeno_bf16_gemv_avx512 parity row %zu err=%.3e\n", r, e);
            return 1;
        }
    }

    printf("[PASS] Wave 1: Mode 0x07 Gauss=%.2f%% (128x896 mixed=%.2f%%) | NT memcmp=0 | Fused GEMV max_err=%.2e | AVX512 dispatch OK\n",
           ratio_g, ratio, max_err);

    free(y_512); free(cmp); free(off); free(rsz);
    free(w); free(rec); free(raw_nt); free(x); free(y_fused); free(y_rows); free(y_ref);
    return 0;
}

static int test_wave2a_tans11_storage(void) {
    /* Edge sizes including all mod-5 residues */
    const size_t edge_ns[] = { 0, 1, 2, 3, 4, 5, 6, 7, 17, 255, 256, 257, 4099 };
    for (size_t ti = 0; ti < sizeof(edge_ns) / sizeof(edge_ns[0]); ti++) {
        size_t n = edge_ns[ti];
        uint16_t *w   = (uint16_t *)malloc((n + 1u) * sizeof(uint16_t));
        uint16_t *rec = (uint16_t *)malloc((n + 1u) * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++) w[i] = f32_to_bf16(next_gauss(0.02f));
        size_t cap = xeno_v3_storage_bound(n);
        uint8_t *buf = (uint8_t *)malloc(cap);
        size_t clen = xeno_v3_pack_bf16_storage(w, n, buf, cap);
        if (clen == 0) { fprintf(stderr, "FAIL: storage pack failed n=%zu\n", n); return 1; }
        int rc = xeno_v3_unpack_bf16_storage(buf, clen, rec, n);
        if (rc != 0 || (n > 0 && memcmp(w, rec, n * sizeof(uint16_t)) != 0)) {
            fprintf(stderr, "FAIL: storage roundtrip failed n=%zu rc=%d\n", n, rc);
            return 1;
        }
        free(w); free(rec); free(buf);
    }

    /* Near-constant Layernorm regression test (norm[s] > L/2 -> nb == 0 in tANS-11!) */
    {
        const size_t n = 896u;
        uint16_t w_ln[896], rec_ln[896];
        for (size_t i = 0; i < n; i++) w_ln[i] = f32_to_bf16(1.0f + 0.001f * (float)(i & 15));
        w_ln[42] = f32_to_bf16(8.0f); /* single outlier exponent -> dominant symbol gets norm=2047 */
        size_t cap = xeno_v3_storage_bound(n);
        uint8_t *buf = (uint8_t *)malloc(cap);
        size_t clen = xeno_v3_pack_bf16_storage(w_ln, n, buf, cap);
        int rc = xeno_v3_unpack_bf16_storage(buf, clen, rec_ln, n);
        if (clen == 0 || rc != 0 || memcmp(w_ln, rec_ln, n * sizeof(uint16_t)) != 0) {
            fprintf(stderr, "FAIL: storage near-constant Layernorm (nb==0) failed rc=%d\n", rc);
            return 1;
        }
        free(buf);
    }

    /* Large Gaussian BF16 tensor: verify < 67.0% ratio + CRC tamper detection */
    const size_t N = 262144u;
    uint16_t *w   = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *rec = (uint16_t *)malloc(N * sizeof(uint16_t));
    for (size_t i = 0; i < N; i++) w[i] = f32_to_bf16(next_gauss(0.02f));
    size_t cap = xeno_v3_storage_bound(N);
    uint8_t *buf = (uint8_t *)malloc(cap);
    size_t clen = xeno_v3_pack_bf16_storage(w, N, buf, cap);
    double ratio = 100.0 * (double)clen / (double)(N * sizeof(uint16_t));
    int rc = xeno_v3_unpack_bf16_storage(buf, clen, rec, N);
    if (rc != 0 || memcmp(w, rec, N * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: storage 262k roundtrip rc=%d\n", rc);
        return 1;
    }
    if (ratio >= 67.0) {
        fprintf(stderr, "FAIL: storage ratio %.2f%% >= 67.0%%\n", ratio);
        return 1;
    }

    /* Flip 1 bit in sm_plane -> must be caught by CRC32! */
    buf[clen - 1u] ^= 0x01u;
    int rc_corrupt = xeno_v3_unpack_bf16_storage(buf, clen, rec, N);
    if (rc_corrupt == 0) {
        fprintf(stderr, "FAIL: storage CRC failed to catch 1-bit corruption!\n");
        return 1;
    }

    printf("[PASS] Wave 2A: Zero-Aware tANS-11 5-Lane GPR Storage = %.2f%% (262k BF16, memcmp=0, CRC tamper caught)\n", ratio);
    free(w); free(rec); free(buf);
    return 0;
}

static int test_wave2b_pareto_exp_cumulant2(void) {
    const size_t N = 10001u;
    float *x = (float *)malloc(N * sizeof(float));
    float *yf = (float *)malloc(N * sizeof(float));
    float *yp = (float *)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; i++) x[i] = -28.0f * (float)i / (float)(N - 1u);

    spear_exp_pareto_fast_f32(x, yf, N);
    spear_exp_pareto_prec_f32(x, yp, N);

    size_t viol = 0;
    double max_prec_err = 0.0;
    for (size_t i = 0; i < N; i++) {
        double exact = exp((double)x[i]);
        if ((double)yf[i] + 1e-7 < exact) viol++;
        double ep = fabs((double)yp[i] - exact);
        if (ep > max_prec_err) max_prec_err = ep;
    }
    if (viol > 0 || max_prec_err > 3e-4) {
        fprintf(stderr, "FAIL: Pareto exp viol=%zu max_prec_err=%.3e\n", viol, max_prec_err);
        return 1;
    }

    /* OOD causal mask stress: x = -1e9 -> finite, near 0, no NaN/Inf */
    float ood_x[8] = { -1e9f, -1e4f, -100.0f, -28.0f, -1.0f, 0.0f, 5.0f, -1e12f };
    float ood_f[8], ood_p[8];
    spear_exp_pareto_fast_f32(ood_x, ood_f, 8u);
    spear_exp_pareto_prec_f32(ood_x, ood_p, 8u);
    for (int i = 0; i < 8; i++) {
        if (!isfinite(ood_f[i]) || !isfinite(ood_p[i]) || ood_f[i] < 0.0f || ood_p[i] < 0.0f) {
            fprintf(stderr, "FAIL: Pareto exp OOD failed at i=%d\n", i);
            return 1;
        }
    }

    /* Cumulant-2 page bound check on Gaussian page scores */
    double scores[256], sum_s = 0.0, true_z = 0.0, max_s = -1e30;
    for (int i = 0; i < 256; i++) {
        scores[i] = -5.0 + 0.4 * (double)next_gauss(1.0f);
        sum_s += scores[i];
        true_z += exp(scores[i]);
        if (scores[i] > max_s) max_s = scores[i];
    }
    double mean_s = sum_s / 256.0, var_s = 0.0;
    for (int i = 0; i < 256; i++) { double d = scores[i] - mean_s; var_s += d * d; }
    var_s /= 256.0;
    double lb_z = 0.0, ub_z = 0.0, cum2_z = 0.0;
    xeno_cumulant2_page_bounds(mean_s, var_s, max_s, 256u, &lb_z, &ub_z, &cum2_z);
    if (!(lb_z <= true_z + 1e-12 && true_z <= ub_z + 1e-12)) {
        fprintf(stderr, "FAIL: Cumulant-2 sandwich violated: %.6g <= %.6g <= %.6g\n", lb_z, true_z, ub_z);
        return 1;
    }
    double err_jensen = fabs(lb_z - true_z);
    double err_cum2   = fabs(cum2_z - true_z);
    if (err_cum2 >= err_jensen) {
        fprintf(stderr, "FAIL: Cumulant-2 did not beat Jensen (%.3e vs %.3e)\n", err_cum2, err_jensen);
        return 1;
    }

    printf("[PASS] Wave 2B: Pareto exp (0/%zu viol, prec_err=%.2e, OOD safe) | Cumulant-2 %.1fx tighter than Jensen\n",
           N, max_prec_err, err_jensen / (err_cum2 + 1e-18));
    free(x); free(yf); free(yp);
    return 0;
}

static int test_wave2c_loopkv_v2(void) {
    /* 1. SPEAR 4.5S+A+R eviction check */
    const size_t seq = 256, keep = 32;
    float attn_sum[256], attn_rec[256], scores[256];
    size_t topk[32];
    for (size_t t = 0; t < seq; t++) {
        attn_sum[t] = (float)next_u01();
        attn_rec[t] = (t >= seq - 8u) ? 0.5f : 0.05f;
    }
    xeno_loopkv_evict_scores_f32(attn_sum, attn_rec, seq, 4u, 8u, scores);
    size_t got = xeno_loopkv_select_topk(scores, seq, keep, topk);
    if (got != keep || topk[0] != 0 || topk[1] != 1 || topk[2] != 2 || topk[3] != 3) {
        fprintf(stderr, "FAIL: LoopKV 4.5S+A+R did not preserve sink tokens!\n");
        return 1;
    }
    for (size_t i = 1; i < got; i++) {
        if (topk[i] <= topk[i - 1u]) { fprintf(stderr, "FAIL: topk not strictly temporal\n"); return 1; }
    }

    /* 2. Temporal Isometric L2 + 1-Spike Peel + 1-Pass Thermodynamics */
    const size_t n_pages = 64u, page_sz = 16u, n_keys = n_pages * page_sz, dim = 64u;
    float *keys = (float *)malloc(n_keys * dim * sizeof(float));
    float *cent = (float *)malloc(n_pages * dim * sizeof(float));
    xeno_kv_page_meta_t *meta = (xeno_kv_page_meta_t *)malloc(n_pages * sizeof(xeno_kv_page_meta_t));

    /* Each page sits on a distinct well-separated cluster + 1 huge outlier spike! */
    for (size_t p = 0; p < n_pages; p++) {
        float center[64];
        for (size_t d = 0; d < dim; d++) center[d] = (d == (p % dim)) ? (4.0f + 0.5f * (float)(p / dim)) : 0.0f;
        for (size_t i = 0; i < page_sz; i++) {
            float *k = keys + (p * page_sz + i) * dim;
            for (size_t d = 0; d < dim; d++) k[d] = center[d] + next_gauss(0.02f);
        }
        /* Inject 1-spike outlier in lane 0 of every page */
        keys[(p * page_sz + 0u) * dim + ((p + 17u) % dim)] += 3.0f;
    }

    xeno_loopkv_build_l2_pages(keys, n_keys, dim, page_sz, cent, meta);
    double avg_ratio = 0.0;
    for (size_t p = 0; p < n_pages; p++) avg_ratio += (double)meta[p].r_full / (double)(meta[p].r_peeled + 1e-9f);
    avg_ratio /= (double)n_pages;
    if (avg_ratio < 3.0) {
        fprintf(stderr, "FAIL: 1-Spike Peel radius shrinkage too weak (%.2fx)\n", avg_ratio);
        return 1;
    }

    /* Query near page 13, lane 5 */
    const size_t target_page = 13u, target_key = target_page * page_sz + 5u;
    float query[64];
    for (size_t d = 0; d < dim; d++) query[d] = keys[target_key * dim + d] + next_gauss(0.005f);

    size_t sel_pages[64];
    xeno_thermo_audit_t thermo_sharp, thermo_flat;
    size_t n_sel = xeno_loopkv_prune_l2_pages(query, keys, n_keys, dim, page_sz, cent, meta, 0.15f, 28.0f, sel_pages, &thermo_sharp);

    int found_target = 0;
    for (size_t i = 0; i < n_sel; i++) if (sel_pages[i] == target_page) found_target = 1;
    if (!found_target || n_sel > 6u || thermo_sharp.is_flat_attention != 0) {
        fprintf(stderr, "FAIL: LoopKV L2 sharp pruning n_sel=%zu found=%d flat=%d n_eff=%.2f\n",
                n_sel, found_target, thermo_sharp.is_flat_attention, thermo_sharp.n_eff);
        return 1;
    }

    /* High-temperature flat attention test: thermo detector must trigger is_flat_attention == 1 */
    xeno_loopkv_prune_l2_pages(query, keys, n_keys, dim, page_sz, cent, meta, 10.0f, 28.0f, sel_pages, &thermo_flat);
    if (thermo_flat.is_flat_attention != 1) {
        fprintf(stderr, "FAIL: Thermo detector missed flat attention (n_eff=%.2f)\n", thermo_flat.n_eff);
        return 1;
    }

    printf("[PASS] Wave 2C: LoopKV v2 (4.5S+A+R OK | 1-Spike Peel %.2fx radius cut | %zu/%zu pages opened | N_eff sharp=%.1f vs flat=%.1f)\n",
           avg_ratio, n_sel, n_pages, thermo_sharp.n_eff, thermo_flat.n_eff);

    free(keys); free(cent); free(meta);
    return 0;
}

int main(void) {
    if (test_wave1_mode07_and_fused_gemv() != 0) return 1;
    if (test_wave2a_tans11_storage() != 0) return 1;
    if (test_wave2b_pareto_exp_cumulant2() != 0) return 1;
    if (test_wave2c_loopkv_v2() != 0) return 1;
    printf("=== ALL v0.9 WAVE 1 & WAVE 2 MATHEMATICAL JEWEL TESTS PASSED ===\n");
    return 0;
}
