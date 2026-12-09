#include "xeno_bf16_v3.h"
#include "xeno_platform.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x70707070CAFEBABEULL;
static inline uint64_t xs64(void) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return g_rng = x;
}
static float rand_u(void) { return (float)((double)(xs64() >> 11) / 9007199254740992.0); }
static float rand_n(float std) {
    double u1 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(xs64() >> 11) + 1.0) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2) * (double)std);
}
static inline uint16_t f2bf(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void sinkhorn_ref(const float *in, float *out, size_t n_mats, int iters) {
    for (size_t b = 0; b < n_mats; b++) {
        const float *s = in + b * 16;
        float m[16];
        float mx = s[0];
        for (int i = 1; i < 16; i++) if (s[i] > mx) mx = s[i];
        for (int i = 0; i < 16; i++) m[i] = expf(s[i] - mx);
        for (int it = 0; it < iters; it++) {
            for (int r = 0; r < 4; r++) {
                float sum = m[r * 4] + m[r * 4 + 1] + m[r * 4 + 2] + m[r * 4 + 3] + 1e-12f;
                for (int c = 0; c < 4; c++) m[r * 4 + c] /= sum;
            }
            for (int c = 0; c < 4; c++) {
                float sum = m[c] + m[4 + c] + m[8 + c] + m[12 + c] + 1e-12f;
                for (int r = 0; r < 4; r++) m[r * 4 + c] /= sum;
            }
        }
        memcpy(out + b * 16, m, 16 * sizeof(float));
    }
}

int main(void) {
    int ok = 1;

    /* 1. Issue #32: XENO-BF16 v4 Mode 0x06 (NF12 Shift-Nibble) + AVX2 unpack */
    {
        const size_t rows = 512, cols = 1024, n = rows * cols;
        uint16_t *w   = (uint16_t *)malloc(n * sizeof(uint16_t));
        uint16_t *dec = (uint16_t *)malloc(n * sizeof(uint16_t));
        uint8_t  *cmp = (uint8_t *)malloc(rows * ((cols / 256) * 513 + 32));
        size_t   *off = (size_t *)malloc((rows + 1) * sizeof(size_t));
        size_t   *sz  = (size_t *)malloc(rows * sizeof(size_t));

        for (size_t i = 0; i < n; i++) w[i] = f2bf(rand_n(0.02f));
        size_t cb = xeno_v3_pack_bf16(w, rows, cols, cmp, off, sz);

        double t0 = xeno_now_sec();
        for (int it = 0; it < 10; it++) xeno_v3_unpack_bf16(cmp, off, rows, cols, dec);
        double dt = (xeno_now_sec() - t0) / 10.0;

        double ratio = 100.0 * (double)cb / (double)(n * 2);
        double gbs   = ((double)(n * 2) / 1e9) / (dt > 0.0 ? dt : 1e-9);
        int exact    = (memcmp(w, dec, n * 2) == 0);
        int pass     = exact && (ratio < 76.2);
        printf("[#32 Mode 0x06 NF12-AVX2] Gauss 1 MiB: ratio=%.2f%% (target <76.2%%) | AVX2 dec=%.2f GB/s | memcmp==0=%s\n",
               ratio, gbs, exact ? "PASS" : "FAIL");
        if (!pass) ok = 0;
        free(w); free(dec); free(cmp); free(off); free(sz);
    }

    /* 2. Issue #33: Promoted spear_mhc_sinkhorn_4x4_avx2 (bulk + odd tail 13) */
    {
        const size_t n_mats = 4096 + 13; /* Tests both full AVX2 batches and odd tail! */
        float *hin  = (float *)malloc(n_mats * 16 * sizeof(float));
        float *href = (float *)malloc(n_mats * 16 * sizeof(float));
        float *hopt = (float *)malloc(n_mats * 16 * sizeof(float));
        for (size_t i = 0; i < n_mats * 16; i++) hin[i] = rand_n(1.2f);

        double t0 = xeno_now_sec();
        sinkhorn_ref(hin, href, n_mats, 20);
        double dt_ref = xeno_now_sec() - t0;

        t0 = xeno_now_sec();
        spear_mhc_sinkhorn_4x4_avx2(hin, hopt, n_mats, 20);
        double dt_opt = xeno_now_sec() - t0;

        double max_err = 0.0;
        for (size_t i = 0; i < n_mats * 16; i++) {
            double e = fabs((double)href[i] - (double)hopt[i]);
            if (e > max_err) max_err = e;
        }
        int pass = (max_err < 1e-5);
        printf("[#33 SPEAR mHC Sinkhorn]  %zu x 4x4 (incl. tail=13): %.3f ms -> %.3f ms (%.2fx) | max_err=%.3e -> %s\n",
               n_mats, dt_ref * 1e3, dt_opt * 1e3, dt_ref / (dt_opt > 0.0 ? dt_opt : 1e-9), max_err, pass ? "PASS" : "FAIL");
        if (!pass) ok = 0;
        free(hin); free(href); free(hopt);
    }

    /* 3. Issue #34: XENO-LoopKV sparse paged unpack + inter-loop XOR-delta */
    {
        const size_t n_pages = 2048, page_cols = 256, k_sel = 80;
        const size_t n = n_pages * page_cols;
        uint16_t *kv0 = (uint16_t *)malloc(n * 2);
        uint16_t *kv1 = (uint16_t *)malloc(n * 2);
        uint16_t *rec = (uint16_t *)malloc(n * 2);
        uint8_t  *cmp = (uint8_t *)malloc(n_pages * 560);
        size_t   *off = (size_t *)malloc((n_pages + 1) * sizeof(size_t));
        size_t   *sz  = (size_t *)malloc(n_pages * sizeof(size_t));
        size_t   *idx = (size_t *)malloc(k_sel * sizeof(size_t));
        uint16_t *sel_out = (uint16_t *)malloc(k_sel * page_cols * 2);

        for (size_t i = 0; i < n; i++) {
            kv0[i] = f2bf(rand_n(0.5f));
            kv1[i] = (rand_u() < 0.15f) ? f2bf(rand_n(0.5f)) : kv0[i];
        }
        for (size_t j = 0; j < k_sel; j++) idx[j] = (j * 25u + 3u) % n_pages;

        /* 3a. Sparse random-access paged unpack */
        size_t cb_kv0 = xeno_v3_pack_bf16(kv0, n_pages, page_cols, cmp, off, sz);
        xeno_v3_unpack_pages_bf16(cmp, off, idx, k_sel, page_cols, sel_out);
        int pages_ok = 1;
        for (size_t j = 0; j < k_sel; j++) {
            if (memcmp(sel_out + j * page_cols, kv0 + idx[j] * page_cols, page_cols * 2) != 0) {
                pages_ok = 0; break;
            }
        }

        /* 3b. Inter-loop XOR-delta */
        size_t cb_delta = xeno_v3_pack_xor_delta_bf16(kv1, kv0, n_pages, page_cols, cmp, off, sz);
        xeno_v3_unpack_xor_delta_bf16(cmp, off, kv0, n_pages, page_cols, rec);
        int delta_ok = (memcmp(kv1, rec, n * 2) == 0);
        double delta_ratio = 100.0 * (double)cb_delta / (double)(n * 2);
        int pass = pages_ok && delta_ok && (delta_ratio < 25.0);

        printf("[#34 XENO-LoopKV]         Paged KV=%.2f%% (%zu/%zu pages exact=%s) | XOR-delta=%.2f%% (memcmp==0=%s)\n",
               100.0 * (double)cb_kv0 / (double)(n * 2), k_sel, n_pages, pages_ok ? "PASS" : "FAIL",
               delta_ratio, delta_ok ? "PASS" : "FAIL");
        if (!pass) ok = 0;
        free(kv0); free(kv1); free(rec); free(cmp); free(off); free(sz); free(idx); free(sel_out);
    }

    /* 4. v0.8: 64-element compressed sub-block tails (e.g., Qwen2.5 cols=896 & odd cols=131) */
    {
        const size_t shapes[2][2] = { { 128, 896 }, { 19, 131 } };
        for (int s = 0; s < 2; s++) {
            size_t rows = shapes[s][0], cols = shapes[s][1], n = rows * cols;
            uint16_t *w   = (uint16_t *)malloc(n * sizeof(uint16_t));
            uint16_t *dec = (uint16_t *)malloc(n * sizeof(uint16_t));
            size_t max_row = (cols / 256) * 513 + (cols % 256) * 2 + 32;
            uint8_t  *cmp = (uint8_t *)malloc(rows * max_row);
            size_t   *off = (size_t *)malloc((rows + 1) * sizeof(size_t));
            size_t   *sz  = (size_t *)malloc(rows * sizeof(size_t));
            float    *x   = (float *)malloc(4 * cols * sizeof(float));
            float    *y   = (float *)malloc(4 * rows * sizeof(float));

            for (size_t i = 0; i < n; i++) w[i] = f2bf(rand_n(0.02f));
            for (size_t i = 0; i < 4 * cols; i++) x[i] = rand_n(0.5f);

            size_t cb = xeno_v3_pack_bf16(w, rows, cols, cmp, off, sz);
            xeno_v3_unpack_bf16(cmp, off, rows, cols, dec);
            int exact = (memcmp(w, dec, n * 2) == 0);
            xeno_v3_linear_fwd(cmp, off, x, y, 4, rows, cols);

            double max_err = 0.0;
            for (size_t m = 0; m < 4; m++) {
                for (size_t r = 0; r < rows; r++) {
                    float acc = 0.0f;
                    for (size_t c = 0; c < cols; c++) {
                        uint32_t u = (uint32_t)w[r * cols + c] << 16;
                        float wf; memcpy(&wf, &u, 4);
                        acc += wf * x[m * cols + c];
                    }
                    double e = fabs((double)acc - (double)y[m * rows + r]);
                    if (e > max_err) max_err = e;
                }
            }
            double ratio = 100.0 * (double)cb / (double)(n * 2);
            int pass = exact && (max_err < 1e-4) && (cols != 896 || ratio < 76.5);
            printf("[v0.8 SubBlk64 Tail]      %zux%zu: ratio=%.2f%% | memcmp==0=%s | GEMM max_err=%.3e -> %s\n",
                   rows, cols, ratio, exact ? "PASS" : "FAIL", max_err, pass ? "PASS" : "FAIL");
            if (!pass) ok = 0;
            free(w); free(dec); free(cmp); free(off); free(sz); free(x); free(y);
        }
    }

    printf("v0.7/v0.8 FRONTIER API VERDICT: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
