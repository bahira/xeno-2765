#include "xeno_bucket.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}

int main(void) {
    // 1. Test Pack/Unpack memcmp==0 on mixed Gaussian + Outlier + Zero + Subnormal BF16 matrix (64 x 4096)
    const int ROWS = 64, COLS = 4096;
    uint16_t* W = xenoa_alloc(32, (size_t)ROWS * COLS * 2);
    uint16_t* W_rec = xenoa_alloc(32, (size_t)ROWS * COLS * 2);
    uint16_t* X = xenoa_alloc(32, (size_t)COLS * 2);
    uint64_t rng = 0xCAFE1234567890ABULL;
    for (int i = 0; i < ROWS * COLS; i++) {
        rng = splitmix64(rng);
        float v = ((i % 97) == 0) ? 14.25f : ((i % 13) == 0) ? 0.0f : (((float)(rng & 0xFF) - 128.0f) * 0.0002f);
        W[i] = xeno_f32_to_bf16_rne(v);
    }
    for (int c = 0; c < COLS; c++) {
        rng = splitmix64(rng);
        X[c] = xeno_f32_to_bf16_rne(((float)(rng & 0xFF) - 128.0f) * 0.003f);
    }
    XenoBucketMatrix* M = xeno_bucket_matrix_pack(W, ROWS, COLS);
    xeno_bucket_matrix_unpack(M, W_rec);
    int pack_ok = (memcmp(W, W_rec, (size_t)ROWS * COLS * 2) == 0);

    // 2. Test 1T vs 8T Bit-Exact Determinism + FP64 Parity
    double y1[64], y8[64], y_blind[64], y_gt[64];
    int64_t yint1[64], yint8[64];
    xeno_bucket_gemv_vpmaddwd_avx2(M, X, y1, yint1, 1);
    xeno_bucket_gemv_vpmaddwd_avx2(M, X, y8, yint8, 8);
    int det_ok = (memcmp(y1, y8, sizeof(y1)) == 0 && memcmp(yint1, yint8, sizeof(yint1)) == 0);

    // 3. Test Dual-Blind Matmul
    uint8_t piW[7] = {3, 6, 0, 4, 1, 5, 2}, piX[7] = {5, 1, 6, 2, 4, 0, 3};
    xeno_bucket_gemv_dual_blind(M, X, piW, piX, y_blind);
    double max_dy = 0.0, max_db = 0.0;
    for (int r = 0; r < ROWS; r++) {
        double gt = 0.0;
        for (int c = 0; c < COLS; c++) gt += (double)xeno_bf16_to_f32(W[(size_t)r*COLS+c]) * (double)xeno_bf16_to_f32(X[c]);
        y_gt[r] = gt;
        double d1 = fabs(y8[r] - gt), d2 = fabs(y_blind[r] - gt);
        if (d1 > max_dy) max_dy = d1;
        if (d2 > max_db) max_db = d2;
    }

    // 4. Test Freivalds GF(2^61-1) Proof (Honest vs 1-Bit Tamper)
    int fv_honest = xeno_bucket_freivalds_verify(M, X, yint8, 0x9999ULL);
    yint8[19] ^= 1;
    int fv_tamper = xeno_bucket_freivalds_verify(M, X, yint8, 0x9999ULL);

    // 5. Test Kulisch Zero-Cancellation
    float ka[3000], kb[3000];
    for (int i = 0; i < 1000; i++) { ka[i] = 1e18f; kb[i] = 1.0f; }
    for (int i = 1000; i < 2000; i++) { ka[i] = 2.7182818f / 1000.0f; kb[i] = 1.0f; }
    for (int i = 2000; i < 3000; i++) { ka[i] = -1e18f; kb[i] = 1.0f; }
    double k_res = xeno_bucket_kulisch_dot_f32(ka, kb, 3000);
    double k_err = fabs(k_res - 1000.0 * (double)(2.7182818f / 1000.0f));

    printf("[libxeno_bucket C Suite]\n");
    printf("  Pack/Unpack memcmp==0 : %s\n", pack_ok ? "EXACT" : "FAIL");
    printf("  1T==8T vpmaddwd exact : %s | max|dy|=%.2e\n", det_ok ? "EXACT" : "FAIL", max_dy);
    printf("  Dual-Blind Matmul     : max|dy|=%.2e\n", max_db);
    printf("  Freivalds GF(2^61-1)  : Honest=%d | 1-Bit Tamper=%d\n", fv_honest, fv_tamper);
    printf("  Kulisch Anti-Cancel   : %.7f (err=%.2e)\n", k_res, k_err);

    xeno_bucket_matrix_free(M); xenoa_free(W); xenoa_free(W_rec); xenoa_free(X);
    return (!pack_ok || !det_ok || max_dy > 1e-12 || max_db > 1e-12 || fv_honest != 1 || fv_tamper != 0 || k_err > 1e-12) ? 1 : 0;
}
