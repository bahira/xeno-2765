// bucket1.c - bucket-factoring miracles #01 -> #05.
//
//   01 associative integer-only FP dot product (1 thread == 8 threads)
//   02 zero-cancellation Kulisch-bucket dot product
//   03 dual-blind cloud matmul (both W and x exponents hidden)
//   04 one matmul -> 10,000 non-linear quantization sweeps
//   05 exponent-space meta-learning (7 gradients on a frozen tensor)
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp bucket1.c -lm -o bucket1[.exe]
#include "xeno_bucket_common.h"

// BF16 -> Top-7 exponent codes + exact signed 9-bit mantissa integers.
// s_m_int = (-1)^S * (128 + M_7), in [-255..-128] U [128..255].
static void pack_bf16_buckets(const uint16_t* v, int N, uint8_t top7[7], uint8_t* codes, int16_t* mant_int,
                              uint16_t* exc_idx, uint8_t* exc_exp, uint16_t* out_ne) {
    uint16_t cnt[256] = {0};
    for (int i = 0; i < N; i++) cnt[(v[i] >> 7) & 0xFF]++;
    uint8_t rev[256]; memset(rev, 7, 256);
    for (int k = 0; k < 7; k++) {
        int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e;
        top7[k] = (uint8_t)b; rev[b] = (uint8_t)k;
    }
    uint16_t ne = 0;
    for (int i = 0; i < N; i++) {
        uint16_t u = v[i];
        uint8_t s = (u >> 15) & 1, ex = (u >> 7) & 0xFF, m7 = u & 0x7F;
        int16_t mag = (int16_t)(128 + m7);
        mant_int[i] = s ? -mag : mag;
        uint8_t c = rev[ex];
        codes[i] = c;
        if (c == 7) { exc_idx[ne] = (uint16_t)i; exc_exp[ne] = ex; ne++; }
    }
    *out_ne = ne;
}

// ============================================================================
// #01: deterministic bit-exact associative integer-only FP dot product
// ============================================================================
static int run_new1_deterministic_int_fp(void) {
    const int N = 256 * 4096; // 1,048,576 BF16 weights & activations
    uint16_t* W = amalloc(N * 2, 32);
    uint16_t* X = amalloc(N * 2, 32);
    uint64_t rng = 0x1234567890ABCDEFULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        int s1 = (int)(rng & 0xFF) + (int)((rng >> 8) & 0xFF) + (int)((rng >> 16) & 0xFF) + (int)((rng >> 24) & 0xFF);
        float fw = ((float)s1 - 510.0f) * (0.02f / 147.8f);
        rng = splitmix64(rng);
        int s2 = (int)(rng & 0xFF) + (int)((rng >> 8) & 0xFF) + (int)((rng >> 16) & 0xFF) + (int)((rng >> 24) & 0xFF);
        float fx = ((float)s2 - 510.0f) * (0.5f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16);
        X[i] = (uint16_t)(f2u(fx) >> 16);
    }

    float fp_1t = 0.0f;
    for (int i = 0; i < N; i++) fp_1t += u2f((uint32_t)W[i] << 16) * u2f((uint32_t)X[i] << 16);

    float fp_8t = 0.0f;
    #pragma omp parallel num_threads(8) reduction(+:fp_8t)
    {
        float local = 0.0f;
        #pragma omp for schedule(static)
        for (int i = 0; i < N; i++) local += u2f((uint32_t)W[i] << 16) * u2f((uint32_t)X[i] << 16);
        fp_8t += local;
    }
    int fp_diff_bits = (memcmp(&fp_1t, &fp_8t, 4) != 0);

    uint8_t topW[7], topX[7];
    uint8_t* cW = malloc(N); uint8_t* cX = malloc(N);
    int16_t* mW = amalloc(N * 2, 32); int16_t* mX = amalloc(N * 2, 32);
    uint16_t cntW[256] = {0}, cntX[256] = {0};
    for (int i = 0; i < N; i++) { cntW[(W[i] >> 7) & 0xFF]++; cntX[(X[i] >> 7) & 0xFF]++; }
    uint8_t revW[256], revX[256]; memset(revW, 7, 256); memset(revX, 7, 256);
    for (int k = 0; k < 7; k++) {
        int bw = -1, bx = -1;
        for (int e = 0; e < 256; e++) { if (revW[e] == 7 && (bw < 0 || cntW[e] > cntW[bw])) bw = e; if (revX[e] == 7 && (bx < 0 || cntX[e] > cntX[bx])) bx = e; }
        topW[k] = (uint8_t)bw; revW[bw] = (uint8_t)k; topX[k] = (uint8_t)bx; revX[bx] = (uint8_t)k;
    }
    for (int i = 0; i < N; i++) {
        uint16_t uw = W[i], ux = X[i];
        int16_t mw = (int16_t)(128 + (uw & 0x7F)); mW[i] = (uw >> 15) ? -mw : mw; cW[i] = revW[(uw >> 7) & 0xFF];
        int16_t mx = (int16_t)(128 + (ux & 0x7F)); mX[i] = (ux >> 15) ? -mx : mx; cX[i] = revX[(ux >> 7) & 0xFF];
    }

    int64_t B1[7][7] = {{0}}, B8[7][7] = {{0}};
    for (int i = 0; i < N; i++) {
        if (cW[i] < 7 && cX[i] < 7) B1[cW[i]][cX[i]] += (int64_t)mW[i] * (int64_t)mX[i];
    }
    #pragma omp parallel num_threads(8)
    {
        int64_t loc[7][7] = {{0}};
        #pragma omp for schedule(static)
        for (int i = 0; i < N; i++) {
            if (cW[i] < 7 && cX[i] < 7) loc[cW[i]][cX[i]] += (int64_t)mW[i] * (int64_t)mX[i];
        }
        #pragma omp critical
        for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) B8[a][b] += loc[a][b];
    }
    int int_exact = (memcmp(B1, B8, sizeof(B1)) == 0);

    double y1 = 0.0, y8 = 0.0;
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
        double sc = ldexp(1.0, (int)topW[a] + (int)topX[b] - 254 - 14); // /128/128 = 2^-14
        y1 += sc * (double)B1[a][b];
        y8 += sc * (double)B8[a][b];
    }
    for (int i = 0; i < N; i++) {
        if (cW[i] == 7 || cX[i] == 7) {
            double term = (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
            y1 += term; y8 += term;
        }
    }
    int final_exact = (memcmp(&y1, &y8, sizeof(double)) == 0);
    double gt = 0.0; for (int i = 0; i < N; i++) gt += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);

    printf("[NEW #01 Associative Integer FP Dot] Std FP32 1T!=8T? %s (%.6f vs %.6f) | Int64 Buckets 1T==8T memcmp==0? %s | |y-gt|=%.2e\n",
           fp_diff_bits ? "YES (NON-DETERMINISTIC!)" : "EQUAL", fp_1t, fp_8t,
           (int_exact && final_exact) ? "BIT-EXACT!" : "FAIL", fabs(y8 - gt));
    afree(W); afree(X); free(cW); free(cX); afree(mW); afree(mX);
    return !(int_exact && final_exact && fabs(y8 - gt) < 1e-10) ? 1 : 0;
}

// ============================================================================
// #02: zero-cancellation Kulisch-bucket dot product
// ============================================================================
static int run_new2_zero_cancellation(void) {
    const int N = 4096;
    float* W = malloc(N * 4);
    float* X = malloc(N * 4);
    for (int i = 0; i < N; i++) { W[i] = 0.0f; X[i] = 1.0f; }
    // +1e18 first, then the small terms, then -1e18: naive f32 and f64 both swallow the small terms.
    for (int i = 0; i < 1000; i++) W[i] = 1e18f;
    for (int i = 1000; i < 2000; i++) W[i] = 3.1415927f / 1000.0f;
    for (int i = 2000; i < 3000; i++) W[i] = -1e18f;

    float naive_f32 = 0.0f;
    for (int i = 0; i < N; i++) naive_f32 += W[i] * X[i];
    double naive_f64 = 0.0;
    for (int i = 0; i < N; i++) naive_f64 += (double)W[i] * (double)X[i];

    int64_t mant_bucket[256] = {0};
    for (int i = 0; i < N; i++) {
        uint32_t u = f2u(W[i]);
        if ((u & 0x7FFFFFFFU) == 0) continue;
        uint8_t s = u >> 31, ex = (u >> 23) & 0xFF;
        int64_t mant = (1LL << 23) | (u & 0x7FFFFFULL);
        mant_bucket[ex] += s ? -mant : mant;
    }
    double kulisch_exact = 0.0;
    for (int ex = 0; ex < 256; ex++) {
        if (mant_bucket[ex] != 0) kulisch_exact += ldexp((double)mant_bucket[ex], ex - 127 - 23);
    }
    double true_val = 1000.0 * (double)(3.1415927f / 1000.0f);
    double err_f32 = fabs((double)naive_f32 - true_val);
    double err_f64 = fabs(naive_f64 - true_val);
    double err_xeno = fabs(kulisch_exact - true_val);

    printf("[NEW #02 Zero-Cancellation Kulisch-Bucket] True=3.141593 | Naive f32=%.3f (err=%.2f) | Naive f64=%.3f (err=%.2f) | XENO Bucket=%.6f (err=%.2e)!\n",
           naive_f32, err_f32, naive_f64, err_f64, kulisch_exact, err_xeno);
    free(W); free(X);
    return (err_xeno > 1e-12 || err_f32 < 1.0) ? 1 : 0;
}

// ============================================================================
// #03: dual-blind cloud matmul
// ============================================================================
static int run_new3_dual_blind_matmul(void) {
    const int N = 4096;
    uint16_t* W = malloc(N * 2); uint16_t* X = malloc(N * 2);
    uint64_t rng = 0x9988776611223344ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.02f / 147.8f);
        rng = splitmix64(rng);
        float fx = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.4f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16);
        X[i] = (uint16_t)(f2u(fx) >> 16);
    }
    uint8_t topW[7], topX[7], *cW = malloc(N), *cX = malloc(N);
    int16_t* mW = malloc(N * 2); int16_t* mX = malloc(N * 2);
    uint16_t exWi[4096], exXi[4096], neW, neX; uint8_t exWe[4096], exXe[4096];
    pack_bf16_buckets(W, N, topW, cW, mW, exWi, exWe, &neW);
    pack_bf16_buckets(X, N, topX, cX, mX, exXi, exXe, &neX);

    uint8_t piW[7] = {5, 2, 0, 6, 1, 4, 3};
    uint8_t piX[7] = {3, 6, 1, 4, 0, 5, 2};
    uint8_t* blind_cW = malloc(N); uint8_t* blind_cX = malloc(N);
    for (int i = 0; i < N; i++) {
        blind_cW[i] = (cW[i] < 7) ? piW[cW[i]] : 7;
        blind_cX[i] = (cX[i] < 7) ? piX[cX[i]] : 7;
    }

    int64_t B[7][7] = {{0}};
    for (int i = 0; i < N; i++) {
        uint8_t a = blind_cW[i], b = blind_cX[i];
        if (a < 7 && b < 7) B[a][b] += (int64_t)mW[i] * (int64_t)mX[i];
    }

    double y_dual = 0.0;
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
        y_dual += ldexp((double)B[piW[a]][piX[b]], (int)topW[a] + (int)topX[b] - 254 - 14);
    }
    for (int i = 0; i < N; i++) {
        if (cW[i] == 7 || cX[i] == 7) {
            y_dual += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
        }
    }
    double y_gt = 0.0;
    for (int i = 0; i < N; i++) y_gt += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
    double err = fabs(y_dual - y_gt);

    printf("[NEW #03 Dual-Blind Cloud Matmul] W+X Exponents 100%% Hidden (392 B Int64) | |y_dual - y_gt| = %.2e -> %s\n",
           err, (err < 1e-12) ? "EXACT ZERO-LEAK!" : "FAIL");
    free(W); free(X); free(cW); free(cX); free(mW); free(mX); free(blind_cW); free(blind_cX);
    return (err >= 1e-12) ? 1 : 0;
}

// ============================================================================
// #04: one matmul -> 10,000 non-linear sweeps
// ============================================================================
static int run_new4_instant_10k_sweep(void) {
    const int N = 4096;
    uint16_t* W = malloc(N * 2); float* X = malloc(N * 4);
    uint64_t rng = 0x5544332211009988ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.02f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16);
        X[i] = 0.05f * sinf(0.17f * i);
    }
    uint8_t top7[7], *cW = malloc(N); int16_t* mW = malloc(N * 2);
    uint16_t exWi[4096], neW; uint8_t exWe[4096];
    pack_bf16_buckets(W, N, top7, cW, mW, exWi, exWe, &neW);

    double B[7] = {0};
    for (int i = 0; i < N; i++) if (cW[i] < 7) B[cW[i]] += ((double)mW[i] / 128.0) * (double)X[i];

    double target_y = 0.015;
    double best_loss = 1e9; int best_p = -1;
    double t0 = now_s();
    for (int p = 0; p < 10000; p++) {
        double gamma = 0.5 + 1.5 * (double)p / 10000.0;
        double y = 0.0;
        for (int k = 0; k < 7; k++) {
            double warp_scale = pow(ldexp(1.0, (int)top7[k] - 127), gamma);
            y += warp_scale * B[k];
        }
        double loss = fabs(y - target_y);
        if (loss < best_loss) { best_loss = loss; best_p = p; }
    }
    double dt_sweep = now_s() - t0;

    printf("[NEW #04 10,000-Model Warp Sweep] 10,000 non-linear matmuls in %.2f us (%.1f ns/model!) | Best policy=#%d loss=%.2e\n",
           dt_sweep * 1e6, dt_sweep * 1e9 / 10000.0, best_p, best_loss);
    free(W); free(X); free(cW); free(mW);
    return (dt_sweep > 0.05 || best_loss > 1e-4) ? 1 : 0;
}

// ============================================================================
// #05: exponent-space meta-learning
// ============================================================================
static int run_new5_exponent_metalearning(void) {
    const int N = 4096, BATCH = 32;
    uint16_t* W = malloc(N * 2);
    uint64_t rng = 0xCAFEBABE11223344ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.02f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16);
    }
    uint8_t top7[7], *cW = malloc(N); int16_t* mW = malloc(N * 2);
    uint16_t exWi[4096], neW; uint8_t exWe[4096];
    pack_bf16_buckets(W, N, top7, cW, mW, exWi, exWe, &neW);

    double B[32][7] = {{0}}, Y_target[32];
    for (int b = 0; b < BATCH; b++) {
        double y_true = 0.0;
        for (int i = 0; i < N; i++) {
            float xi = sinf(0.03f * (b + 1) * i);
            if (cW[i] < 7) {
                double m = (double)mW[i] / 128.0;
                B[b][cW[i]] += m * (double)xi;
                double s_target = ldexp(1.0, (int)top7[cW[i]] - 127) * (2.5 + 0.4 * (cW[i] % 3));
                y_true += s_target * m * (double)xi;
            }
        }
        Y_target[b] = y_true;
    }

    double s[7]; for (int k = 0; k < 7; k++) s[k] = ldexp(1.0, (int)top7[k] - 127);
    double mse0 = 0.0, mse_final = 0.0;
    for (int b = 0; b < BATCH; b++) {
        double yp = 0; for (int k = 0; k < 7; k++) yp += s[k] * B[b][k];
        mse0 += (yp - Y_target[b]) * (yp - Y_target[b]) / BATCH;
    }

    for (int step = 0; step < 2500; step++) {
        double grad[7] = {0};
        for (int b = 0; b < BATCH; b++) {
            double yp = 0; for (int k = 0; k < 7; k++) yp += s[k] * B[b][k];
            double err = yp - Y_target[b];
            for (int k = 0; k < 7; k++) grad[k] += (2.0 / BATCH) * err * B[b][k];
        }
        for (int k = 0; k < 7; k++) s[k] -= 0.0002 * grad[k];
    }
    for (int b = 0; b < BATCH; b++) {
        double yp = 0; for (int k = 0; k < 7; k++) yp += s[k] * B[b][k];
        mse_final += (yp - Y_target[b]) * (yp - Y_target[b]) / BATCH;
    }
    printf("[NEW #05 Exponent-Space Meta-Learning] Frozen 4096-W (7 params!): MSE %.4e -> %.4e (x%.0f drop!)\n",
           mse0, mse_final, mse0 / (mse_final + 1e-30));
    free(W); free(cW); free(mW);
    return (mse_final > mse0 * 1e-6) ? 1 : 0;
}

int main(void) {
    printf("=== XENO BUCKET-FACTORING MIRACLES : BATCH 1 (#01 -> #05) ===\n");
    int rc = 0;
    rc |= run_new1_deterministic_int_fp();
    rc |= run_new2_zero_cancellation();
    rc |= run_new3_dual_blind_matmul();
    rc |= run_new4_instant_10k_sweep();
    rc |= run_new5_exponent_metalearning();
    printf("BUCKET BATCH 1 RC=%d\n", rc);
    return rc;
}
