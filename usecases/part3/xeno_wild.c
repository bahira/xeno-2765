// xeno_wild.c - five "wild" prototypes from the XENO research program, verified here:
//   A. Rowhammer/SEU bound: Top7-3bit exponents bound |w| even under bit flips
//   B. Squiggle / deepfake phase guard: AR(4) + phi + tANS-11 + residual Z-score
//   C. Swarm-Sync: BF16 weight delta via phi16 + ZigZag + tANS-11
//   D. Attention pruning: exact per-page upper bound from exponents only
//   E. LUT-ALU: SiLU evaluated from 4-bit codes by vpshufb
// Usage: xeno_wild
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

static inline int16_t phi16(uint16_t u) { uint16_t m=u&0x7FFF; return (u>>15)?(int16_t)(-(int32_t)m-1):(int16_t)m; }
static inline uint16_t inv_phi16(int16_t v) { return (v>=0)?(uint16_t)v:(uint16_t)(0x8000u|(uint16_t)(-(int32_t)v-1)); }
static inline uint64_t xs(uint64_t *s) { uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
static inline float rnorm(uint64_t *s, float sd) {
    double u1=((xs(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(sd*sqrt(-2.0*log(u1))*cos(6.283185307179586*u2));
}
static inline size_t pad5(size_t n) { return ((n + 4) / 5) * 5; }

// ---------- A. Rowhammer / SEU exponent bound ----------
static void test_rowhammer(void) {
    const size_t N = 1u << 20;
    uint16_t *W = malloc(N * 2); uint64_t s = 0xABCDEF0123456789ULL;
    for (size_t i = 0; i < N; i++) W[i] = xeno_f32_bf16(rnorm(&s, 0.02f));
    uint64_t cnt[256] = {0}; for (size_t i = 0; i < N; i++) cnt[(W[i] >> 7) & 0xFF]++;
    uint8_t top7[8] = {0}, e2c[256]; memset(e2c, 7, 256);
    for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (e2c[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e; top7[k] = (uint8_t)b; e2c[b] = (uint8_t)k; }
    uint8_t *code = malloc(N), *sm = malloc(N);
    for (size_t i = 0; i < N; i++) { code[i] = e2c[(W[i] >> 7) & 0xFF]; sm[i] = (uint8_t)(((W[i] >> 8) & 0x80) | (W[i] & 0x7F)); }
    uint16_t *Wr = malloc(N * 2); memcpy(Wr, W, N * 2);
    uint8_t *cr = malloc(N), *sr = malloc(N); memcpy(cr, code, N); memcpy(sr, sm, N);
    int raw_bad = 0, raw_nan = 0, t7_bad = 0, t7_nan = 0; float raw_max = 0, t7_max = 0;
    for (int k = 0; k < 1000; k++) {
        size_t idx = xs(&s) % N; Wr[idx] ^= (uint16_t)(1u << (xs(&s) % 16));
        float f = xeno_bf16_f32(Wr[idx]);
        if (!isfinite(f)) raw_nan++; else { float a = fabsf(f); if (a > raw_max) raw_max = a; if (a > 1.0f) raw_bad++; }
        if (k & 1) cr[xs(&s) % N] ^= (uint8_t)(1u << (xs(&s) % 8));
        else       sr[xs(&s) % N] ^= (uint8_t)(1u << (xs(&s) % 8));
    }
    for (size_t i = 0; i < N; i++) {
        uint8_t c = cr[i], e = (c < 7) ? top7[c] : 0;
        uint16_t rec = (uint16_t)(((sr[i] & 0x80) << 8) | (e << 7) | (sr[i] & 0x7F));
        float f = xeno_bf16_f32(rec);
        if (!isfinite(f)) t7_nan++; else { float a = fabsf(f); if (a > t7_max) t7_max = a; if (a > 1.0f) t7_bad++; }
    }
    uint16_t bmax = 0; for (int k = 0; k < 7; k++) { uint16_t b = (uint16_t)((top7[k] << 7) | 0x7F); if (xeno_bf16_f32(b) > xeno_bf16_f32(bmax)) bmax = b; }
    printf("[WILD A Rowhammer 1000 flips] raw BF16: NaN/Inf=%d |w|>1=%d max|w|=%.2e | Top7-3bit: NaN/Inf=%d |w|>1=%d max|w|=%.4f (structural bound %.4f)\n",
           raw_nan, raw_bad, raw_max, t7_nan, t7_bad, t7_max, xeno_bf16_f32(bmax));
    free(W); free(Wr); free(code); free(sm); free(cr); free(sr);
}

// ---------- B. Squiggle / deepfake phase guard ----------
static void test_squiggle(void) {
    const size_t N = 131072;
    float *sig = malloc(N * 4), *rec = calloc(N, 4);
    double w1 = 0.08, w2 = 0.21;
    int spikes[6] = {12000, 35000, 54000, 78000, 99000, 121000};
    for (size_t i = 0; i < N; i++) sig[i] = (float)(0.7 * sin(w1 * i) + 0.3 * cos(w2 * i));
    for (int k = 0; k < 6; k++) sig[spikes[k]] += 0.04f;
    double a1 = 2*cos(w1) + 2*cos(w2), a2 = -(2 + 4*cos(w1)*cos(w2)), a3 = a1, a4 = -1.0;
    size_t pad = pad5(N);
    uint8_t *p[4]; for (int k = 0; k < 4; k++) p[k] = calloc(pad + 8, 1);
    double *err = malloc(N * sizeof(double));
    for (size_t i = 0; i < N; i++) {
        float pred = i >= 4 ? (float)(a1*sig[i-1] + a2*sig[i-2] + a3*sig[i-3] + a4*sig[i-4]) : 0.0f;
        err[i] = fabs((double)sig[i] - pred);
        uint32_t u = xeno_f32_u32(sig[i]), up = xeno_f32_u32(pred);
        int32_t d = (int32_t)((uint32_t)xeno_phi_f32(u) - (uint32_t)xeno_phi_f32(up));
        uint32_t Z = xeno_zz32(d);
        p[0][i] = Z & 0xFF; p[1][i] = (Z >> 8) & 0xFF; p[2][i] = (Z >> 16) & 0xFF; p[3][i] = (Z >> 24) & 0xFF;
    }
    uint8_t *out = malloc(pad * 8 + 4096), *sc = malloc(pad * 8 + 4096);
    uint32_t sz[4]; size_t tot = 0;
    double t0 = xeno_now_sec();
    for (int k = 0; k < 4; k++) { sz[k] = (uint32_t)xeno_tans11_comp(p[k], pad, out + tot, sc); tot += sz[k]; }
    double t1 = xeno_now_sec();
    uint8_t *dp[4]; for (int k = 0; k < 4; k++) dp[k] = calloc(pad + 8, 1);
    double t2 = xeno_now_sec();
    size_t off = 0; for (int k = 0; k < 4; k++) { xeno_tans11_decomp(out + off, pad, dp[k]); off += sz[k]; }
    double t3 = xeno_now_sec();
    for (size_t i = 0; i < N; i++) {
        float pred = i >= 4 ? (float)(a1*rec[i-1] + a2*rec[i-2] + a3*rec[i-3] + a4*rec[i-4]) : 0.0f;
        uint32_t Z = (uint32_t)dp[0][i] | ((uint32_t)dp[1][i] << 8) | ((uint32_t)dp[2][i] << 16) | ((uint32_t)dp[3][i] << 24);
        int32_t d = xeno_unzz32(Z); uint32_t up = xeno_f32_u32(pred);
        rec[i] = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(up) + (uint32_t)d)));
    }
    int ok = memcmp(sig, rec, N * 4) == 0;
    double sum = 0, sum2 = 0; size_t nc = 0;
    for (size_t i = 10; i < N; i++) { int near = 0; for (int k = 0; k < 6; k++) if (labs((long)i - spikes[k]) <= 4) near = 1; if (!near) { sum += err[i]; sum2 += err[i]*err[i]; nc++; } }
    double mean = sum / nc, sd = sqrt(sum2 / nc - mean * mean);
    int det = 0, fp = 0; for (int k = 0; k < 6; k++) if ((err[spikes[k]] - mean) / (sd + 1e-12) > 10.0) det++;
    for (size_t i = 10; i < N; i++) { int near = 0; for (int k = 0; k < 6; k++) if (labs((long)i - spikes[k]) <= 4) near = 1; if (!near && (err[i] - mean) / (sd + 1e-12) > 10.0) fp++; }
    printf("[WILD B Squiggle/Phase-Guard %zu B] Ratio=%.2f%% | Enc=%.1f Dec=%.1f MiB/s | Anomalies=%d/6 (FP=%d) | memcmp=%s\n",
           N * 4, 100.0 * tot / (N * 4), (N * 4.0 / 1048576.0) / (t1 - t0), (N * 4.0 / 1048576.0) / (t3 - t2), det, fp, ok ? "OK" : "FAIL");
    for (int k = 0; k < 4; k++) { free(p[k]); free(dp[k]); }
    free(sig); free(rec); free(err); free(out); free(sc);
}

// ---------- C. Swarm-Sync BF16 delta ----------
static void test_swarm_sync(void) {
    const size_t N = 8u << 20;  // 8M weights = 16 MiB
    uint16_t *W0 = malloc(N * 2), *W1 = malloc(N * 2), *Wr = malloc(N * 2);
    uint64_t s = 0x3141592653589793ULL;
    for (size_t i = 0; i < N; i++) { float w = rnorm(&s, 0.02f); W0[i] = xeno_f32_bf16(w); W1[i] = xeno_f32_bf16(w + rnorm(&s, 5e-5f)); }
    size_t pad = pad5(N);
    uint8_t *lo = calloc(pad + 8, 1), *hi = calloc(pad + 8, 1);
    for (size_t i = 0; i < N; i++) {
        int16_t d = (int16_t)((uint16_t)phi16(W1[i]) - (uint16_t)phi16(W0[i]));
        uint16_t Z = (uint16_t)(((uint16_t)d << 1) ^ (uint16_t)(d >> 15));
        lo[i] = Z & 0xFF; hi[i] = Z >> 8;
    }
    uint8_t *out = malloc(pad * 4 + 4096), *sc = malloc(pad * 4 + 4096);
    double t0 = xeno_now_sec();
    size_t l0 = xeno_tans11_comp(lo, pad, out, sc);
    size_t l1 = xeno_tans11_comp(hi, pad, out + l0, sc);
    double t1 = xeno_now_sec();
    int ok = 1;
    uint8_t *dlo = calloc(pad + 8, 1), *dhi = calloc(pad + 8, 1);
    xeno_tans11_decomp(out, pad, dlo); xeno_tans11_decomp(out + l0, pad, dhi);
    for (size_t i = 0; i < N; i++) {
        uint16_t Z = (uint16_t)dlo[i] | ((uint16_t)dhi[i] << 8);
        int16_t d = (int16_t)((Z >> 1) ^ (uint16_t)(-(int16_t)(Z & 1)));
        Wr[i] = inv_phi16((int16_t)((uint16_t)phi16(W0[i]) + (uint16_t)d));
    }
    ok = memcmp(W1, Wr, N * 2) == 0;
    size_t comp = l0 + l1 + 64;
    printf("[WILD C Swarm-Sync %zu MiB BF16 delta] Ratio=%.2f%% (%.2fx) | Enc=%.1f MiB/s | memcmp=%s\n",
           N * 2 / 1048576, 100.0 * comp / (N * 2), (double)(N * 2) / comp, (N * 2.0 / 1048576.0) / (t1 - t0), ok ? "OK" : "FAIL");
    free(W0); free(W1); free(Wr); free(lo); free(hi); free(dlo); free(dhi); free(out); free(sc);
}

// ---------- D. Attention pruning ----------
static void test_attention(void) {
    const int T = 4096, D = 128, PAGE = 64, NP = T / PAGE;
    float *Q = malloc(D * 4); uint16_t *K = malloc((size_t)T * D * 2);
    uint8_t *ub = malloc((size_t)NP * D); float *sc = malloc(T * 4);
    uint64_t s = 0x8877665544332211ULL;
    for (int d = 0; d < D; d++) Q[d] = rnorm(&s, 0.5f);
    for (int p = 0; p < NP; p++) {
        int needle = (p == 7 || p == 23 || p == 41 || p == 58);
        for (int d = 0; d < D; d++) ub[p*D+d] = 0;
        for (int t = 0; t < PAGE; t++) for (int d = 0; d < D; d++) {
            float v = needle ? 0.45f * Q[d] + rnorm(&s, 0.03f) : rnorm(&s, 0.015f);
            uint16_t bf = xeno_f32_bf16(v); K[(size_t)(p*PAGE+t)*D+d] = bf;
            uint8_t e = (uint8_t)((bf >> 7) & 0xFF); if (e > ub[p*D+d]) ub[p*D+d] = e;
        }
    }
    float inv = 1.0f / sqrtf((float)D), gmax = -1e9f;
    for (int t = 0; t < T; t++) {
        double v = 0; for (int d = 0; d < D; d++) v += (double)Q[d] * xeno_bf16_f32(K[(size_t)t*D+d]);
        sc[t] = (float)(v * inv); if (sc[t] > gmax) gmax = sc[t];
    }
    float thr = gmax - 0.5f; int pruned = 0, falsep = 0;
    for (int p = 0; p < NP; p++) {
        double u = 0; for (int d = 0; d < D; d++) { uint8_t e = ub[p*D+d]; float ku = e < 254 ? xeno_bf16_f32((uint16_t)(e+1) << 7) : 1e30f; u += fabs((double)Q[d]) * ku; }
        u *= inv;
        if (u < thr) { pruned++; for (int t = 0; t < PAGE; t++) if (sc[p*PAGE+t] >= thr) falsep++; }
    }
    printf("[WILD D Attention-Pruning T=%d D=%d] Pruned=%d/%d pages (%.1f%%) | FalsePruned=%d | metadata=%d B/page (%.2f%%)\n",
           T, D, pruned, NP, 100.0 * pruned / NP, falsep, D, 100.0 * D / (PAGE * 2.0 * D));
    free(Q); free(K); free(ub); free(sc);
}

// ---------- E. LUT-ALU SiLU ----------
static void test_lut_alu(void) {
    const size_t N = 16u << 20;
    uint8_t *codes = aligned_alloc(32, N / 2); float *ol = aligned_alloc(32, N * 4), *orf = aligned_alloc(32, N * 4);
    float vals[16]; uint8_t lo[32], hi[32];
    for (int c = 0; c < 16; c++) { vals[c] = -3.0f + 6.0f * c / 15.0f; uint16_t bf = xeno_f32_bf16(vals[c] / (1.0f + expf(-vals[c]))); lo[c]=lo[c+16]=(uint8_t)(bf&0xFF); hi[c]=hi[c+16]=(uint8_t)(bf>>8); }
    for (size_t i = 0; i < N / 2; i++) codes[i] = (uint8_t)(((i*7) & 0xF) | (((i*13) & 0xF) << 4));
    __m256i vl, vh; memcpy(&vl, lo, 32); memcpy(&vh, hi, 32);
    double r0 = xeno_now_sec();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i += 2) { float x0 = vals[codes[i>>1] & 0xF], x1 = vals[codes[i>>1] >> 4]; orf[i] = x0/(1+expf(-x0)); orf[i+1] = x1/(1+expf(-x1)); }
    double r1 = xeno_now_sec();
    double best = 1e9;
    for (int rep = 0; rep < 6; rep++) {
        double t0 = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i += 32) {
            __m128i c16 = _mm_loadu_si128((const __m128i *)(codes + (i >> 1)));
            __m128i cl = _mm_and_si128(c16, _mm_set1_epi8(0x0F)), ch = _mm_and_si128(_mm_srli_epi16(c16, 4), _mm_set1_epi8(0x0F));
            __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(cl, ch), _mm_unpacklo_epi8(cl, ch));
            __m256i lb = _mm256_shuffle_epi8(vl, idx), hb = _mm256_shuffle_epi8(vh, idx);
            __m256i b0 = _mm256_unpacklo_epi8(lb, hb), b1 = _mm256_unpackhi_epi8(lb, hb);
            _mm256_stream_ps(ol + i,      _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b0)), 16)));
            _mm256_stream_ps(ol + i + 8,  _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b1)), 16)));
            _mm256_stream_ps(ol + i + 16, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b0, 1)), 16)));
            _mm256_stream_ps(ol + i + 24, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b1, 1)), 16)));
        }
        _mm_sfence();
        double t1 = xeno_now_sec(); if (t1 - t0 < best) best = t1 - t0;
    }
    double me = 0; for (size_t i = 0; i < N; i++) { double d = fabs(orf[i] - ol[i]); if (d > me) me = d; }
    printf("[WILD E LUT-ALU SiLU 16M] libm=%.2f ms | vpshufb=%.2f ms (%.2f Gelems/s, %.2fx) | max_bf16_err=%.2e (4-bit input grid)\n",
           (r1-r0)*1e3, best*1e3, (N/1e9)/best, (r1-r0)/best, me);
    free(codes); free(ol); free(orf);
}

int main(void) {
    test_rowhammer();
    test_squiggle();
    test_swarm_sync();
    test_attention();
    test_lut_alu();
    return 0;
}
