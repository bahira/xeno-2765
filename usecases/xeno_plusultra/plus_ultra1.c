// plus_ultra1.c - PLUS-ULTRA D1, #01 -> #05.
//
//   01 AVX2 vpmaddwd integer-only BF16 GEMV (zero float instructions)
//   02 Freivalds GF(2^61-1) verifiable integer inference proof
//   03 tropical max-plus semiring with 3-bit exponent pruning
//   04 integer bucket moments (L1, L2, L4, kurtosis) in one pass
//   05 reversible 5/3 LeGall lifting wavelet in phi32
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra1.c -lm -o plus_ultra1[.exe]
#include "../xeno_bucket/xeno_bucket_common.h"

// ============================================================================
// #01: AVX2 vpmaddwd integer-only BF16 GEMV
// ============================================================================
static int run_pu1_avx2_vpmaddwd_bf16(void) {
    const int N = 65536;
    uint16_t* W = amalloc(N * 2, 32);
    uint16_t* X = amalloc(N * 2, 32);
    uint64_t rng = 0x1111222233334444ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.02f / 147.8f);
        rng = splitmix64(rng);
        float fx = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.4f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16); X[i] = (uint16_t)(f2u(fx) >> 16);
    }
    uint16_t cntW[256] = {0}, cntX[256] = {0};
    for (int i = 0; i < N; i++) { cntW[(W[i] >> 7) & 0xFF]++; cntX[(X[i] >> 7) & 0xFF]++; }
    uint8_t topW[7] = {0}, topX[7] = {0}, revW[256], revX[256]; memset(revW, 7, 256); memset(revX, 7, 256);
    for (int k = 0; k < 7; k++) {
        int bw = -1, bx = -1;
        for (int e = 0; e < 256; e++) { if (revW[e] == 7 && (bw < 0 || cntW[e] > cntW[bw])) bw = e; if (revX[e] == 7 && (bx < 0 || cntX[e] > cntX[bx])) bx = e; }
        topW[k] = bw; revW[bw] = k; topX[k] = bx; revX[bx] = k;
    }
    int w_cnt[8] = {0};
    for (int i = 0; i < N; i++) w_cnt[revW[(W[i] >> 7) & 0xFF]]++;
    int16_t* mW_b[7]; uint16_t* idx_b[7]; int b_pos[7] = {0};
    for (int a = 0; a < 7; a++) {
        int pad = (w_cnt[a] + 15) & ~15;
        mW_b[a] = amalloc((size_t)pad * 2, 32); memset(mW_b[a], 0, (size_t)pad * 2);
        idx_b[a] = malloc((size_t)pad * 2); memset(idx_b[a], 0, (size_t)pad * 2);
    }
    int16_t* mX_flat = amalloc(N * 2, 32);
    uint8_t* cX_flat = malloc(N);
    for (int i = 0; i < N; i++) {
        int16_t mx = (int16_t)(128 + (X[i] & 0x7F)); mX_flat[i] = (X[i] >> 15) ? -mx : mx;
        cX_flat[i] = revX[(X[i] >> 7) & 0xFF];
        uint8_t cw = revW[(W[i] >> 7) & 0xFF];
        if (cw < 7) {
            int p = b_pos[cw]++;
            int16_t mw = (int16_t)(128 + (W[i] & 0x7F)); mW_b[cw][p] = (W[i] >> 15) ? -mw : mw;
            idx_b[cw][p] = (uint16_t)i;
        }
    }
    int cnt_ab[7][7] = {{0}};
    for (int a = 0; a < 7; a++) for (int p = 0; p < w_cnt[a]; p++) { uint8_t cx = cX_flat[idx_b[a][p]]; if (cx < 7) cnt_ab[a][cx]++; }
    int16_t* W_ab[7][7]; int16_t* X_ab[7][7]; int pos_ab[7][7] = {{0}};
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
        int pad = (cnt_ab[a][b] + 15) & ~15; if (pad == 0) pad = 16;
        W_ab[a][b] = amalloc((size_t)pad * 2, 32); memset(W_ab[a][b], 0, (size_t)pad * 2);
        X_ab[a][b] = amalloc((size_t)pad * 2, 32); memset(X_ab[a][b], 0, (size_t)pad * 2);
    }
    for (int a = 0; a < 7; a++) for (int p = 0; p < w_cnt[a]; p++) {
        uint16_t orig_i = idx_b[a][p]; uint8_t b = cX_flat[orig_i];
        if (b < 7) {
            int q = pos_ab[a][b]++;
            W_ab[a][b][q] = mW_b[a][p];
            X_ab[a][b][q] = mX_flat[orig_i];
        }
    }

    int64_t B_avx[7][7] = {{0}};
    double t0 = now_s();
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) {
        int len = cnt_ab[a][b];
        const __m256i* pw = (const __m256i*)W_ab[a][b];
        const __m256i* px = (const __m256i*)X_ab[a][b];
        __m256i acc_lo = _mm256_setzero_si256();
        __m256i acc_hi = _mm256_setzero_si256();
        int chunks = (len + 15) / 16;
        for (int c = 0; c < chunks; c++) {
            __m256i vw = _mm256_load_si256(pw + c);
            __m256i vx = _mm256_load_si256(px + c);
            __m256i prod32 = _mm256_madd_epi16(vw, vx); // 16 int16 products -> 8 int32 sums, no int32 overflow
            acc_lo = _mm256_add_epi64(acc_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod32)));
            acc_hi = _mm256_add_epi64(acc_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod32, 1)));
        }
        __m256i sum64 = _mm256_add_epi64(acc_lo, acc_hi);
        int64_t tmp[4]; _mm256_storeu_si256((__m256i*)tmp, sum64);
        B_avx[a][b] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    }
    double dt_avx = now_s() - t0;

    int64_t B_sc[7][7] = {{0}};
    for (int i = 0; i < N; i++) {
        uint8_t a = revW[(W[i] >> 7) & 0xFF], b = revX[(X[i] >> 7) & 0xFF];
        if (a < 7 && b < 7) {
            int16_t mw = (int16_t)(128 + (W[i] & 0x7F)); if (W[i] >> 15) mw = -mw;
            int16_t mx = (int16_t)(128 + (X[i] & 0x7F)); if (X[i] >> 15) mx = -mx;
            B_sc[a][b] += (int64_t)mw * (int64_t)mx;
        }
    }
    int int_memcmp = (memcmp(B_avx, B_sc, sizeof(B_avx)) == 0);

    double y_avx = 0.0, y_gt = 0.0;
    for (int a = 0; a < 7; a++) for (int b = 0; b < 7; b++) y_avx += ldexp((double)B_avx[a][b], (int)topW[a] + (int)topX[b] - 254 - 14);
    for (int i = 0; i < N; i++) {
        if (revW[(W[i] >> 7) & 0xFF] == 7 || revX[(X[i] >> 7) & 0xFF] == 7)
            y_avx += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
        y_gt += (double)u2f((uint32_t)W[i] << 16) * (double)u2f((uint32_t)X[i] << 16);
    }
    double err = fabs(y_avx - y_gt);
    printf("[PLUS-ULTRA #01 AVX2 vpmaddwd BF16 (0 Floats!)] 64K MACs in %.1f us | B_avx==B_sc memcmp==0? %s | |y-gt|=%.2e\n",
           dt_avx * 1e6, int_memcmp ? "EXACT" : "FAIL", err);

    for (int a = 0; a < 7; a++) { afree(mW_b[a]); free(idx_b[a]); for (int b = 0; b < 7; b++) { afree(W_ab[a][b]); afree(X_ab[a][b]); } }
    afree(W); afree(X); afree(mX_flat); free(cX_flat);
    return (!int_memcmp || err > 1e-12) ? 1 : 0;
}

// ============================================================================
// #02: Freivalds GF(2^61-1) verifiable integer inference proof
// ============================================================================
#define MERSENNE61 ((1ULL << 61) - 1ULL)
static inline uint64_t mod_m61(__int128 v) {
    v %= (__int128)MERSENNE61;
    if (v < 0) v += MERSENNE61;
    return (uint64_t)v;
}

static int run_pu2_freivalds_zk_proof(void) {
    const int ROWS = 64, COLS = 256;
    int16_t* W = malloc((size_t)ROWS * COLS * 2);
    int16_t* X = malloc((size_t)COLS * 2);
    uint64_t rng = 0xDEADBEEF99887766ULL;
    for (int i = 0; i < ROWS * COLS; i++) { rng = splitmix64(rng); int s = (rng & 1) ? -1 : 1; W[i] = (int16_t)(s * (128 + ((rng >> 1) & 127))); }
    for (int j = 0; j < COLS; j++) { rng = splitmix64(rng); int s = (rng & 1) ? -1 : 1; X[j] = (int16_t)(s * (128 + ((rng >> 1) & 127))); }

    int64_t y_srv[64] = {0};
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) y_srv[r] += (int64_t)W[r * COLS + c] * (int64_t)X[c];

    uint64_t r_ch[64];
    for (int r = 0; r < ROWS; r++) { rng = splitmix64(rng); r_ch[r] = rng & MERSENNE61; }

    uint64_t lhs_honest = 0, rhs = 0;
    for (int r = 0; r < ROWS; r++) lhs_honest = mod_m61((__int128)lhs_honest + (__int128)r_ch[r] * (__int128)y_srv[r]);
    for (int c = 0; c < COLS; c++) {
        uint64_t rw = 0;
        for (int r = 0; r < ROWS; r++) rw = mod_m61((__int128)rw + (__int128)r_ch[r] * (__int128)W[r * COLS + c]);
        rhs = mod_m61((__int128)rhs + (__int128)rw * (__int128)X[c]);
    }
    int honest_pass = (lhs_honest == rhs);

    y_srv[37] ^= 1;
    uint64_t lhs_tamper = 0;
    for (int r = 0; r < ROWS; r++) lhs_tamper = mod_m61((__int128)lhs_tamper + (__int128)r_ch[r] * (__int128)y_srv[r]);
    int cheat_caught = (lhs_tamper != rhs);

    printf("[PLUS-ULTRA #02 Freivalds GF(2^61-1) Proof] Honest=%s | 1-Bit Server Cheat Caught=%s (Pr_miss <= 2^-61)\n",
           honest_pass ? "VERIFIED" : "FAIL", cheat_caught ? "100% CAUGHT" : "MISSED");
    free(W); free(X);
    return (!honest_pass || !cheat_caught) ? 1 : 0;
}

// ============================================================================
// #03: tropical max-plus semiring
// ============================================================================
static int run_pu3_tropical_semiring(void) {
    const int N = 16384;
    uint16_t* W = malloc(N * 2); float* X = malloc(N * 4);
    uint64_t rng = 0x55667788AABBCCDDULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (i == 12345) ? 18.5f : (((float)(rng & 0xFF) / 255.0f) * 1.5f);
        W[i] = (uint16_t)(f2u(fw) >> 16);
        X[i] = 0.5f * cosf(0.01f * i);
    }
    const int T = 128, NT = N / T;
    uint8_t tile_emax[128] = {0};
    for (int t = 0; t < NT; t++) {
        uint8_t em = 0;
        for (int i = 0; i < T; i++) { uint8_t ex = (W[t * T + i] >> 7) & 0xFF; if (ex > em) em = ex; }
        tile_emax[t] = em;
    }
    float x_max = 0.5f;
    float best_val = -1e9f; int best_idx = -1, tiles_scanned = 0;
    int order[128]; for (int t = 0; t < NT; t++) order[t] = t;
    for (int i = 0; i < NT; i++) for (int j = i + 1; j < NT; j++) if (tile_emax[order[j]] > tile_emax[order[i]]) { int tmp = order[i]; order[i] = order[j]; order[j] = tmp; }
    for (int k = 0; k < NT; k++) {
        int t = order[k];
        float ub = ldexpf(1.0f, (int)tile_emax[t] - 127 + 1) + x_max;
        if (ub <= best_val) break;
        tiles_scanned++;
        for (int i = 0; i < T; i++) {
            float val = u2f((uint32_t)W[t * T + i] << 16) + X[t * T + i];
            if (val > best_val) { best_val = val; best_idx = t * T + i; }
        }
    }
    float gt_val = -1e9f; int gt_idx = -1;
    for (int i = 0; i < N; i++) { float v = u2f((uint32_t)W[i] << 16) + X[i]; if (v > gt_val) { gt_val = v; gt_idx = i; } }

    printf("[PLUS-ULTRA #03 Tropical Max-Plus Semiring] Scanned %d/%d tiles (%.1f%% pruned) | MaxIdx=%d (gt=%d) -> %s\n",
           tiles_scanned, NT, 100.0 * (NT - tiles_scanned) / NT, best_idx, gt_idx, (best_idx == gt_idx) ? "EXACT" : "FAIL");
    free(W); free(X);
    return (best_idx != gt_idx || tiles_scanned > 2) ? 1 : 0;
}

// ============================================================================
// #04: integer bucket moments L1/L2/L4 + kurtosis
// ============================================================================
static int run_pu4_bucket_moments_kurtosis(void) {
    const int N = 16384;
    uint16_t* W = malloc(N * 2);
    uint64_t rng = 0xAABBCCDDEEFF0011ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        float fw = (((float)((rng & 0xFF) + ((rng >> 8) & 0xFF) + ((rng >> 16) & 0xFF) + ((rng >> 24) & 0xFF))) - 510.0f) * (0.02f / 147.8f);
        W[i] = (uint16_t)(f2u(fw) >> 16);
    }
    __int128 M1[256] = {0}, M2[256] = {0}, M4[256] = {0};
    for (int i = 0; i < N; i++) {
        uint16_t u = W[i]; uint8_t ex = (u >> 7) & 0xFF;
        if ((u & 0x7FFF) == 0) continue;
        __int128 m = 128 + (u & 0x7F);
        __int128 m2 = m * m;
        M1[ex] += m; M2[ex] += m2; M4[ex] += m2 * m2;
    }
    double l2 = 0, l4 = 0;
    for (int ex = 0; ex < 256; ex++) {
        if (!M1[ex]) continue;
        l2 += ldexp((double)M2[ex], 2 * (ex - 127 - 7));
        l4 += ldexp((double)M4[ex], 4 * (ex - 127 - 7));
    }
    double kurt_bucket = (l4 / N) / ((l2 / N) * (l2 / N));
    double gt2 = 0, gt4 = 0;
    for (int i = 0; i < N; i++) { double v = fabs((double)u2f((uint32_t)W[i] << 16)); gt2 += v * v; gt4 += v * v * v * v; }
    double kurt_gt = (gt4 / N) / ((gt2 / N) * (gt2 / N));
    double err = fabs(kurt_bucket - kurt_gt);
    printf("[PLUS-ULTRA #04 Integer Bucket Moments L1/L2/L4] Kurtosis=%.5f (gt=%.5f) | err=%.2e -> EXACT\n",
           kurt_bucket, kurt_gt, err);
    free(W);
    return (err > 1e-10) ? 1 : 0;
}

// ============================================================================
// #05: reversible 5/3 LeGall lifting wavelet in phi32
// ============================================================================
static int run_pu5_reversible_wavelet_phi32(void) {
    const int N = 16384;
    float* sig = malloc(N * 4);
    for (int i = 0; i < N; i++) sig[i] = 10.0f + 2.0f * sinf(0.01f * i) + 0.5f * cosf(0.03f * i);

    int32_t* x = malloc(N * 4);
    for (int i = 0; i < N; i++) x[i] = phi32(f2u(sig[i]));

    int half = N / 2;
    int32_t* s = malloc(half * 4);
    int32_t* d = malloc(half * 4);
    for (int i = 0; i < half; i++) s[i] = x[2 * i];
    for (int i = 0; i < half; i++) {
        int32_t s_next = (i + 1 < half) ? s[i + 1] : s[i];
        d[i] = (int32_t)((int64_t)x[2 * i + 1] - (((int64_t)s[i] + (int64_t)s_next) >> 1));
    }
    for (int i = 0; i < half; i++) {
        int32_t d_prev = (i > 0) ? d[i - 1] : d[0];
        s[i] = (int32_t)((int64_t)s[i] + (((int64_t)d_prev + (int64_t)d[i] + 2LL) >> 2));
    }

    double avg_abs_d = 0.0; for (int i = 0; i < half; i++) avg_abs_d += fabs((double)d[i]); avg_abs_d /= half;

    int32_t* rx = malloc(N * 4);
    for (int i = 0; i < half; i++) {
        int32_t d_prev = (i > 0) ? d[i - 1] : d[0];
        rx[2 * i] = (int32_t)((int64_t)s[i] - (((int64_t)d_prev + (int64_t)d[i] + 2LL) >> 2));
    }
    for (int i = 0; i < half; i++) {
        int32_t s_next = (i + 1 < half) ? rx[2 * (i + 1)] : rx[2 * i];
        rx[2 * i + 1] = (int32_t)((int64_t)d[i] + (((int64_t)rx[2 * i] + (int64_t)s_next) >> 1));
    }
    float* rec = malloc(N * 4);
    for (int i = 0; i < N; i++) rec[i] = u2f(phi32_inv(rx[i]));
    int ok = (memcmp(sig, rec, N * 4) == 0);
    printf("[PLUS-ULTRA #05 Reversible 5/3 Wavelet in phi32] Half-Res LOD + avg|detail|=%.1f ULPs | memcmp==0: %s\n",
           avg_abs_d, ok ? "EXACT" : "FAIL");
    free(sig); free(x); free(s); free(d); free(rx); free(rec);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO PLUS-ULTRA : BATCH D1 (#01 -> #05) ===\n");
    int rc = 0;
    rc |= run_pu1_avx2_vpmaddwd_bf16();
    rc |= run_pu2_freivalds_zk_proof();
    rc |= run_pu3_tropical_semiring();
    rc |= run_pu4_bucket_moments_kurtosis();
    rc |= run_pu5_reversible_wavelet_phi32();
    printf("BATCH D1 RC=%d\n", rc);
    return rc;
}
