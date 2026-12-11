/* Parity driver for xl/xeno_kernels.xl: calls the XL kernels and an FP64 brute-force
   reference on the same deterministic data, prints the max errors. */
#include <stdio.h>
#include <math.h>
#include "xeno_kernels.c"

static unsigned st = 12345u;
static float rnd(void) {
    st = st * 1664525u + 1013904223u;
    return (float)((st >> 8) & 0xFFFF) / 65535.0f - 0.5f;
}

typedef struct { float score; size_t idx; } score_idx_t;
static int cmp_score_desc(const void *pa, const void *pb) {
    const score_idx_t *a = pa, *b = pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}
static int cmp_size_asc(const void *pa, const void *pb) {
    size_t a = *(const size_t *)pa, b = *(const size_t *)pb;
    return (a < b) ? -1 : (a > b ? 1 : 0);
}

/* Value-based round-to-nearest-even to bf16: independent from the bit trick under test. */
static unsigned short ref_bf16(float f) {
    unsigned u;
    memcpy(&u, &f, 4);
    unsigned short hi = (unsigned short)(u >> 16), lo = (unsigned short)(hi + 1);
    float fhi, flo;
    unsigned a = (unsigned)hi << 16, b = (unsigned)lo << 16;
    memcpy(&fhi, &a, 4);
    memcpy(&flo, &b, 4);
    double dh = fabs((double)f - fhi), dl = fabs((double)f - flo);
    if (dh < dl) return hi;
    if (dl < dh) return lo;
    return (hi & 1) ? lo : hi;
}

int main(void) {
    float x[8], K[256 * 8], u[256], Dstar[8], stats[4];
    for (int k = 0; k < 8; k++) x[k] = 2.0f * rnd();
    for (int i = 0; i < 256 * 8; i++) K[i] = 2.0f * rnd();
    for (int i = 0; i < 256; i++) u[i] = 4.0f * rnd();

    float sigma = 0.3f;
    float beta = 1.0f / (sigma * sigma);
    xl_denoise(x, K, Dstar, stats, sigma);

    double m = -1e300;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * beta * d2;
        if (s > m) m = s;
    }
    double W = 0, E = 0, Ds[8] = {0};
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * beta * d2, w = exp(s - m);
        W += w; E += w * (m - s);
        for (int k = 0; k < 8; k++) Ds[k] += w * K[i * 8 + k];
    }
    for (int k = 0; k < 8; k++) Ds[k] /= W;
    double lnZ = m + log(W), S = log(W) + E / W;

    double eD = 0;
    for (int k = 0; k < 8; k++) if (fabs(Dstar[k] - Ds[k]) > eD) eD = fabs(Dstar[k] - Ds[k]);
    printf("denoise: D* err %.3e | lnZ err %.3e | S err %.3e | Neff XL %.4f ref %.4f\n",
           eD, fabs(stats[0] - lnZ), fabs(stats[1] - S), stats[2], exp(S));

    float bb = 180.0f;
    float ux = xl_mppi_control(x, K, u, bb);
    double mm = -1e300;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * bb * d2;
        if (s > mm) mm = s;
    }
    double WW = 0, U = 0;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double w = exp(-0.5 * bb * d2 - mm);
        WW += w; U += w * u[i];
    }
    printf("mppi: u* XL %.6f ref %.6f | err %.3e\n", ux, U / WW, fabs(ux - U / WW));

    // KV attention pruning vs dense attention
    float V[256 * 8], Aout[8], astats[2];
    for (int i = 0; i < 256 * 8; i++) V[i] = rnd();
    xl_kv_attention_pruned(x, K, V, Aout, astats, bb);
    double am = -1e300;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * bb * d2;
        if (s > am) am = s;
    }
    double AW = 0, AO[8] = {0};
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double w = exp(-0.5 * bb * d2 - am);
        AW += w;
        for (int k = 0; k < 8; k++) AO[k] += w * V[i * 8 + k];
    }
    double eA = 0;
    for (int k = 0; k < 8; k++) if (fabs(Aout[k] - AO[k] / AW) > eA) eA = fabs(Aout[k] - AO[k] / AW);
    printf("kv_attn: out err %.3e | lnZ err %.3e | chunks opened %.1f%%\n",
           eA, fabs(astats[0] - (am + log(AW))), 100.0 * astats[1]);

    // peaked keys: chunk 0 sits on the query, the rest is far away -> pruning must trigger
    for (int i = 0; i < 256; i++) {
        for (int k = 0; k < 8; k++)
            K[i * 8 + k] = (i < 16) ? x[k] + 0.01f * rnd() : x[k] + 5.0f + rnd();
    }
    xl_kv_attention_pruned(x, K, V, Aout, astats, bb);
    printf("kv_attn peaked: chunks opened %.1f%%\n", 100.0 * astats[1]);

    // bf16 rounding vs an independent value-based RNE reference
    int eB = 0;
    for (int i = 0; i < 64; i++) {
        float v = 4.0f * rnd();
        if (xl_bf16_round(v) != ref_bf16(v)) eB++;
        if (xl_bf16_unround(xl_bf16_round(v)) != xl_bf16_unround(ref_bf16(v))) eB++;
    }
    printf("bf16: mismatches %d/128\n", eB);

    // eviction score 4.5S + A + R
    float asum[256], arec[256], xsc[256];
    for (int t = 0; t < 256; t++) { asum[t] = fabsf(rnd()); arec[t] = fabsf(rnd()); }
    xl_evict_scores(asum, arec, xsc, 8, 32);
    double ma = 1e-12, mr = 1e-12;
    for (int t = 0; t < 256; t++) { if (asum[t] > ma) ma = asum[t]; if (arec[t] > mr) mr = arec[t]; }
    int rs = 256 > 32 ? 256 - 32 : 0;
    double eE = 0;
    for (int t = 0; t < 256; t++) {
        double s = (t < 8) ? 4.5 : 0.0;
        double a = asum[t] / ma;
        double r = (t >= rs) ? 1.0 + arec[t] / mr : arec[t] / mr;
        double d = fabs(xsc[t] - (s + a + r));
        if (d > eE) eE = d;
    }
    printf("evict: max err %.3e\n", eE);

    // 1-Spike Peel: centroid, r_full, r_peeled, spike index
    float mu[8], meta[3];
    xl_spike_peel(K, mu, meta);
    double mref[8] = {0};
    for (int i = 0; i < 256; i++) for (int k = 0; k < 8; k++) mref[k] += K[i * 8 + k];
    for (int k = 0; k < 8; k++) mref[k] /= 256.0;
    double m1 = -1, m2 = 0;
    int sp = 0;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = K[i * 8 + k] - mref[k]; d2 += t * t; }
        if (d2 > m1) { m2 = m1 > 0 ? m1 : 0; m1 = d2; sp = i; }
        else if (d2 > m2) m2 = d2;
    }
    double eP = 0;
    for (int k = 0; k < 8; k++) if (fabs(mu[k] - mref[k]) > eP) eP = fabs(mu[k] - mref[k]);
    printf("peel: mu err %.3e | r_full err %.3e | r_peeled err %.3e | spike %d vs %d\n",
           eP, fabs(meta[0] - 1.00001 * sqrt(m1 > 0 ? m1 : 0)),
           fabs(meta[1] - 1.00001 * sqrt(m2 > 0 ? m2 : 0)), (int)meta[2], sp);

    // causal top-k vs a qsort reference (score desc, index asc, then temporal order)
    size_t outk[8];
    xl_select_topk(xsc, outk);
    {
        score_idx_t arr[256];
        for (int i = 0; i < 256; i++) { arr[i].score = xsc[i]; arr[i].idx = (size_t)i; }
        qsort(arr, 256, sizeof(score_idx_t), cmp_score_desc);
        size_t ref[8];
        for (int i = 0; i < 8; i++) ref[i] = arr[i].idx;
        qsort(ref, 8, sizeof(size_t), cmp_size_asc);
        int eT = 0;
        for (int i = 0; i < 8; i++) if ((size_t)outk[i] != ref[i]) eT++;
        printf("topk: mismatches %d/8\n", eT);
    }

    float ub = xl_ub_ball(x, K, 1.5f, bb);
    double qn = 0, mn = 0, dot = 0;
    for (int k = 0; k < 8; k++) { qn += x[k] * x[k]; mn += K[k] * K[k]; dot += x[k] * K[k]; }
    double d2 = qn - 2 * dot + mn; if (d2 < 0) d2 = 0;
    double d = sqrt(d2) - 1.5; if (d < 0) d = 0;
    printf("ub_ball: XL %.6f ref %.6f | err %.3e\n", ub, -0.5 * bb * d * d, fabs(ub - (-0.5 * bb * d * d)));
    return 0;
}
