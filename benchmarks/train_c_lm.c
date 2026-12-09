/* XENO pure-C trainer + inference for a char-level MiniLLaMA-style transformer.
 *
 * Zero Python, zero torch: forward, manual backward, and the XENO fused
 * AdamW + BF16 repack (xeno_bf16_v3.c) in the optimizer step.
 *
 * Build: gcc -O3 -march=native -fopenmp -std=c99 -I core/bf16 \
 *          benchmarks/train_c_lm.c core/bf16/xeno_bf16_v3.c -lm -o bin/train_c_lm.exe
 *
 * Modes:
 *   --gradcheck                 finite-difference check of the analytic backward (tiny model)
 *   --data corpus.txt --steps N train, print loss + tok/s
 *   --generate "prompt" --gen N inference, print text + tok/s
 *   --fused 0|1                 plain AdamW vs fused XENO AdamW+repack
 */
#include "xeno_bf16_v3.h"

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXL 4

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void *xmalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "OOM %zu\n", n); exit(1); }
    return p;
}

/* ---------------- parameters ---------------- */
typedef struct {
    float *w, *g, *m, *v;
    uint8_t *dst;
    size_t *off;
    int rows, cols;
    const char *name;
} Param;

static Param *g_params = NULL;
static int g_nparams = 0, g_capparams = 0;

static Param *add_param(int rows, int cols, const char *name) {
    if (g_nparams == g_capparams) {
        g_capparams = g_capparams ? g_capparams * 2 : 64;
        g_params = realloc(g_params, (size_t)g_capparams * sizeof(Param));
    }
    Param *p = &g_params[g_nparams++];
    size_t n = (size_t)rows * (size_t)cols;
    p->w = xmalloc(n * sizeof(float));
    p->g = xmalloc(n * sizeof(float));
    p->m = xmalloc(n * sizeof(float));
    p->v = xmalloc(n * sizeof(float));
    size_t max_row = ((size_t)cols / 256) * 513 + ((size_t)cols % 256) * 2 + 32;
    p->dst = xmalloc((size_t)rows * max_row);
    p->off = xmalloc(((size_t)rows + 1) * sizeof(size_t));
    p->rows = rows;
    p->cols = cols;
    p->name = name;
    float scale = sqrtf(2.0f / (float)(rows + cols));
    uint32_t s = 0x12345678u ^ (uint32_t)n;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        p->w[i] = (((float)(s >> 8) / 16777216.0f) - 0.5f) * 2.0f * scale;
    }
    return p;
}

typedef struct {
    Param *emb, *lg, *nfin;
    Param *Wq[MAXL], *Wk[MAXL], *Wv[MAXL], *Wo[MAXL];
    Param *Wg[MAXL], *Wu[MAXL], *Wd[MAXL], *r1[MAXL], *r2[MAXL];
} Model;

typedef struct { int V, D, H, hd, L, T, B, Df; } Cfg;

static Model g_m;
static Cfg g_cfg;

static void build_model(Cfg c) {
    g_cfg = c;
    g_nparams = 0;
    g_m.emb = add_param(c.V, c.D, "emb");
    for (int l = 0; l < c.L; l++) {
        g_m.Wq[l] = add_param(c.D, c.D, "Wq");
        g_m.Wk[l] = add_param(c.D, c.D, "Wk");
        g_m.Wv[l] = add_param(c.D, c.D, "Wv");
        g_m.Wo[l] = add_param(c.D, c.D, "Wo");
        g_m.r1[l] = add_param(1, c.D, "r1");
        g_m.Wg[l] = add_param(c.D, c.Df, "Wg");
        g_m.Wu[l] = add_param(c.D, c.Df, "Wu");
        g_m.Wd[l] = add_param(c.Df, c.D, "Wd");
        g_m.r2[l] = add_param(1, c.D, "r2");
        for (int d = 0; d < c.D; d++) { g_m.r1[l]->w[d] = 1.0f; g_m.r2[l]->w[d] = 1.0f; }
    }
    g_m.nfin = add_param(1, c.D, "nfin");
    g_m.lg = add_param(c.D, c.V, "lg");
    for (int d = 0; d < c.D; d++) g_m.nfin->w[d] = 1.0f;
}

/* ---------------- generic ops ---------------- */
/* y[r,o] = sum_i x[r,i] * W[i,o] ; W is [in, out] row-major */
static void lin_fwd(const float *x, const Param *W, float *y, int bt, int in, int out) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < bt; r++) {
        const float *xr = x + (size_t)r * in;
        float *yr = y + (size_t)r * out;
        for (int o = 0; o < out; o++) yr[o] = 0.0f;
        for (int i = 0; i < in; i++) {
            float xi = xr[i];
            if (xi == 0.0f) continue;
            const float *wrow = W->w + (size_t)i * out;
            for (int o = 0; o < out; o++) yr[o] += xi * wrow[o];
        }
    }
}

/* dW += x^T dy (accumulated), dx = dy W^T (overwritten) */
static void lin_bwd(const float *x, const Param *W, const float *dy, float *dx, int bt, int in, int out) {
    if (dx) memset(dx, 0, (size_t)bt * in * sizeof(float));
    for (int r = 0; r < bt; r++) {
        const float *xr = x + (size_t)r * in;
        const float *dyr = dy + (size_t)r * out;
        for (int i = 0; i < in; i++) {
            float xi = xr[i];
            const float *wrow = W->w + (size_t)i * out;
            float acc = 0.0f;
            for (int o = 0; o < out; o++) {
                W->g[(size_t)i * out + o] += xi * dyr[o];
                acc += wrow[o] * dyr[o];
            }
            if (dx) dx[(size_t)r * in + i] += acc;
        }
    }
}

static void rms_fwd(const float *x, const Param *W, float *y, float *inv, int bt, int D) {
    for (int r = 0; r < bt; r++) {
        const float *xr = x + (size_t)r * D;
        float *yr = y + (size_t)r * D;
        float ss = 0.0f;
        for (int d = 0; d < D; d++) ss += xr[d] * xr[d];
        float iv = 1.0f / sqrtf(ss / (float)D + 1e-6f);
        inv[r] = iv;
        for (int d = 0; d < D; d++) yr[d] = xr[d] * iv * W->w[d];
    }
}

/* dx += ... (accumulated), dW accumulated */
static void rms_bwd(const float *x, const Param *W, const float *inv, const float *dy, float *dx, int bt, int D) {
    for (int r = 0; r < bt; r++) {
        const float *xr = x + (size_t)r * D;
        const float *dyr = dy + (size_t)r * D;
        float iv = inv[r];
        float mean_dy_xh = 0.0f;
        for (int d = 0; d < D; d++) {
            float xh = xr[d] * iv;
            W->g[d] += xh * dyr[d];
            mean_dy_xh += dyr[d] * W->w[d] * xh;
        }
        mean_dy_xh /= (float)D;
        if (dx) for (int d = 0; d < D; d++) {
            float xh = xr[d] * iv;
            dx[(size_t)r * D + d] += iv * (dyr[d] * W->w[d] - xh * mean_dy_xh);
        }
    }
}

/* ---------------- workspace ---------------- */
typedef struct {
    int B, T, D, H, hd, Df, V, L, BT;
    float *x, *xn1, *q, *k, *v, *probs, *o, *attn, *xn2, *gu, *u, *h, *ff, *xf;
    float *inv1, *inv2, *invf, *logits, *dx;
    float *xin_l[MAXL], *xmid_l[MAXL], *xn1_l[MAXL], *xn2_l[MAXL], *q_l[MAXL], *k_l[MAXL], *v_l[MAXL];
    float *probs_l[MAXL], *sgu_l[MAXL], *u_l[MAXL], *inv1_l[MAXL], *inv2_l[MAXL];
} WS;

static WS ws;

static void ws_alloc(Cfg c) {
    int BT = c.B * c.T;
    size_t S1 = (size_t)BT * c.D, S2 = (size_t)BT * c.Df, S3 = (size_t)c.B * c.H * c.T * c.T;
    memset(&ws, 0, sizeof(ws));
    ws.B = c.B; ws.T = c.T; ws.D = c.D; ws.H = c.H; ws.hd = c.hd; ws.Df = c.Df; ws.V = c.V; ws.L = c.L; ws.BT = BT;
    ws.x = xmalloc(S1 * sizeof(float));
    ws.xn1 = xmalloc(S1 * sizeof(float));
    ws.q = xmalloc(S1 * sizeof(float));
    ws.k = xmalloc(S1 * sizeof(float));
    ws.v = xmalloc(S1 * sizeof(float));
    ws.o = xmalloc(S1 * sizeof(float));
    ws.attn = xmalloc(S1 * sizeof(float));
    ws.xn2 = xmalloc(S1 * sizeof(float));
    ws.u = xmalloc(S2 * sizeof(float));
    ws.gu = xmalloc(S2 * sizeof(float));
    ws.h = xmalloc(S2 * sizeof(float));
    ws.ff = xmalloc(S1 * sizeof(float));
    ws.xf = xmalloc(S1 * sizeof(float));
    ws.probs = xmalloc(S3 * sizeof(float));
    ws.inv1 = xmalloc((size_t)BT * sizeof(float));
    ws.inv2 = xmalloc((size_t)BT * sizeof(float));
    ws.invf = xmalloc((size_t)BT * sizeof(float));
    ws.logits = xmalloc((size_t)BT * c.V * sizeof(float));
    ws.dx = xmalloc(S1 * sizeof(float));
    for (int l = 0; l < c.L; l++) {
        ws.xin_l[l] = xmalloc(S1 * sizeof(float));
        ws.xmid_l[l] = xmalloc(S1 * sizeof(float));
        ws.xn1_l[l] = xmalloc(S1 * sizeof(float));
        ws.xn2_l[l] = xmalloc(S1 * sizeof(float));
        ws.q_l[l] = xmalloc(S1 * sizeof(float));
        ws.k_l[l] = xmalloc(S1 * sizeof(float));
        ws.v_l[l] = xmalloc(S1 * sizeof(float));
        ws.probs_l[l] = xmalloc(S3 * sizeof(float));
        ws.sgu_l[l] = xmalloc(S2 * sizeof(float));
        ws.u_l[l] = xmalloc(S2 * sizeof(float));
        ws.inv1_l[l] = xmalloc((size_t)BT * sizeof(float));
        ws.inv2_l[l] = xmalloc((size_t)BT * sizeof(float));
    }
}

static void copyf(float *dst, const float *src, size_t n) { memcpy(dst, src, n * sizeof(float)); }

static float forward(const int *tokens, int B, int T) {
    Cfg c = g_cfg;
    int BT = B * T, D = c.D, H = c.H, hd = c.hd, V = c.V, Df = c.Df;
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                ws.x[((size_t)b * T + t) * D + d] = g_m.emb->w[(size_t)tokens[b * T + t] * D + d];

    for (int l = 0; l < c.L; l++) {
        copyf(ws.xin_l[l], ws.x, (size_t)BT * D);
        rms_fwd(ws.x, g_m.r1[l], ws.xn1, ws.inv1, BT, D);
        copyf(ws.xn1_l[l], ws.xn1, (size_t)BT * D);
        copyf(ws.inv1_l[l], ws.inv1, (size_t)BT);
        lin_fwd(ws.xn1, g_m.Wq[l], ws.q, BT, D, D);
        lin_fwd(ws.xn1, g_m.Wk[l], ws.k, BT, D, D);
        lin_fwd(ws.xn1, g_m.Wv[l], ws.v, BT, D, D);

        float invsd = 1.0f / sqrtf((float)hd);
        #pragma omp parallel for collapse(2) schedule(static)
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                for (int t = 0; t < T; t++) {
                    float *pr = ws.probs + (((size_t)b * H + h) * T + t) * T;
                    const float *qt = ws.q + ((size_t)b * T + t) * D + h * hd;
                    float mx = -1e30f;
                    for (int s = 0; s <= t; s++) {
                        const float *ks = ws.k + ((size_t)b * T + s) * D + h * hd;
                        float sc = 0.0f;
                        for (int d = 0; d < hd; d++) sc += qt[d] * ks[d];
                        sc *= invsd;
                        pr[s] = sc;
                        if (sc > mx) mx = sc;
                    }
                    float sum = 0.0f;
                    for (int s = 0; s <= t; s++) { pr[s] = expf(pr[s] - mx); sum += pr[s]; }
                    float inv = 1.0f / sum;
                    for (int s = 0; s <= t; s++) pr[s] *= inv;
                    float *ot = ws.o + ((size_t)b * T + t) * D + h * hd;
                    for (int d = 0; d < hd; d++) ot[d] = 0.0f;
                    for (int s = 0; s <= t; s++) {
                        const float *vs = ws.v + ((size_t)b * T + s) * D + h * hd;
                        float p = pr[s];
                        for (int d = 0; d < hd; d++) ot[d] += p * vs[d];
                    }
                }
            }
        }
        copyf(ws.probs_l[l], ws.probs, (size_t)B * H * T * T);
        copyf(ws.q_l[l], ws.q, (size_t)BT * D);
        copyf(ws.k_l[l], ws.k, (size_t)BT * D);
        copyf(ws.v_l[l], ws.v, (size_t)BT * D);
        lin_fwd(ws.o, g_m.Wo[l], ws.attn, BT, D, D);
        for (size_t i = 0; i < (size_t)BT * D; i++) ws.x[i] += ws.attn[i];

        copyf(ws.xmid_l[l], ws.x, (size_t)BT * D);
        rms_fwd(ws.x, g_m.r2[l], ws.xn2, ws.inv2, BT, D);
        copyf(ws.xn2_l[l], ws.xn2, (size_t)BT * D);
        copyf(ws.inv2_l[l], ws.inv2, (size_t)BT);
        lin_fwd(ws.xn2, g_m.Wg[l], ws.gu, BT, D, Df);
        lin_fwd(ws.xn2, g_m.Wu[l], ws.u, BT, D, Df);
        for (int i = 0; i < BT * Df; i++) {
            float g = ws.gu[i];
            float s = 1.0f / (1.0f + expf(-g));
            ws.sgu_l[l][i] = g * s;
        }
        for (int i = 0; i < BT * Df; i++) ws.h[i] = ws.sgu_l[l][i] * ws.u[i];
        copyf(ws.u_l[l], ws.u, (size_t)BT * Df);
        lin_fwd(ws.h, g_m.Wd[l], ws.ff, BT, Df, D);
        for (size_t i = 0; i < (size_t)BT * D; i++) ws.x[i] += ws.ff[i];
    }
    rms_fwd(ws.x, g_m.nfin, ws.xf, ws.invf, BT, D);
    lin_fwd(ws.xf, g_m.lg, ws.logits, BT, D, V);

    double loss = 0.0;
    int n = 0;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T - 1; t++) {
            const float *lg = ws.logits + ((size_t)b * T + t) * V;
            float mx = -1e30f;
            for (int i = 0; i < V; i++) if (lg[i] > mx) mx = lg[i];
            float sum = 0.0f;
            for (int i = 0; i < V; i++) sum += expf(lg[i] - mx);
            int y = tokens[b * T + t + 1];
            loss += (double)(mx + logf(sum) - lg[y]);
            n++;
        }
    }
    return (float)(loss / (double)n);
}

static void backward(const int *tokens, int B, int T, float loss_scale) {
    Cfg c = g_cfg;
    int BT = B * T, D = c.D, H = c.H, hd = c.hd, V = c.V, Df = c.Df;
    for (int i = 0; i < g_nparams; i++) memset(g_params[i].g, 0, (size_t)g_params[i].rows * g_params[i].cols * sizeof(float));

    int n = B * (T - 1);
    float *dlogits = xmalloc((size_t)BT * V * sizeof(float));
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T - 1; t++) {
            float *dl = dlogits + ((size_t)b * T + t) * V;
            const float *lg = ws.logits + ((size_t)b * T + t) * V;
            float mx = -1e30f;
            for (int i = 0; i < V; i++) if (lg[i] > mx) mx = lg[i];
            float sum = 0.0f;
            for (int i = 0; i < V; i++) { dl[i] = expf(lg[i] - mx); sum += dl[i]; }
            for (int i = 0; i < V; i++) dl[i] *= loss_scale / ((float)n * sum);
            dl[tokens[b * T + t + 1]] -= loss_scale / (float)n;
        }
    }

    float *t1 = xmalloc((size_t)BT * D * sizeof(float));
    float *t2 = xmalloc((size_t)BT * D * sizeof(float));
    float *t3 = xmalloc((size_t)BT * D * sizeof(float));
    float *dff = xmalloc((size_t)BT * D * sizeof(float));
    float *dh = xmalloc((size_t)BT * Df * sizeof(float));
    float *dgu = xmalloc((size_t)BT * Df * sizeof(float));
    float *du = xmalloc((size_t)BT * Df * sizeof(float));
    float *do_ = xmalloc((size_t)BT * D * sizeof(float));
    float *dq = xmalloc((size_t)BT * D * sizeof(float));
    float *dk = xmalloc((size_t)BT * D * sizeof(float));
    float *dv = xmalloc((size_t)BT * D * sizeof(float));
    float *dp = xmalloc((size_t)T * sizeof(float));
    float *ds = xmalloc((size_t)T * sizeof(float));

    /* dx = d(final hidden) */
    lin_bwd(ws.xf, g_m.lg, dlogits, ws.dx, BT, D, V);
    {
        float *dxn = xmalloc((size_t)BT * D * sizeof(float));
        memset(dxn, 0, (size_t)BT * D * sizeof(float));
        rms_bwd(ws.x, g_m.nfin, ws.invf, ws.dx, dxn, BT, D);
        memcpy(ws.dx, dxn, (size_t)BT * D * sizeof(float));
        free(dxn);
    }

    for (int l = c.L - 1; l >= 0; l--) {
        /* FFN: x_out = x_mid + f, f = h Wd, h = silu(gu)*u */
        copyf(dff, ws.dx, (size_t)BT * D);
        lin_bwd(ws.h, g_m.Wd[l], dff, dh, BT, Df, D);
        /* silu(g) = sgu stored; g recomputed exactly from Wg (unchanged) */
        {
            float *gu_l = xmalloc((size_t)BT * Df * sizeof(float));
            lin_fwd(ws.xn2_l[l], g_m.Wg[l], gu_l, BT, D, Df);
            for (int i = 0; i < BT * Df; i++) {
                float g = gu_l[i];
                float sig = 1.0f / (1.0f + expf(-g));
                float dsilu = sig * (1.0f + g * (1.0f - sig));
                dgu[i] = dh[i] * ws.u_l[l][i] * dsilu;
                du[i] = dh[i] * ws.sgu_l[l][i];
            }
            free(gu_l);
        }
        lin_bwd(ws.xn2_l[l], g_m.Wg[l], dgu, t1, BT, D, Df);
        lin_bwd(ws.xn2_l[l], g_m.Wu[l], du, t2, BT, D, Df);
        for (int i = 0; i < BT * D; i++) t1[i] += t2[i];
        rms_bwd(ws.xmid_l[l], g_m.r2[l], ws.inv2_l[l], t1, ws.dx, BT, D);
        /* ws.dx now = d(x_mid) */

        /* attention: x_mid = x_in + attn, attn = o Wo */
        copyf(t3, ws.dx, (size_t)BT * D);
        lin_bwd(ws.o, g_m.Wo[l], t3, do_, BT, D, D);
        memset(dq, 0, (size_t)BT * D * sizeof(float));
        memset(dk, 0, (size_t)BT * D * sizeof(float));
        memset(dv, 0, (size_t)BT * D * sizeof(float));
        float invsd = 1.0f / sqrtf((float)hd);
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                for (int t = 0; t < T; t++) {
                    const float *pr = ws.probs_l[l] + (((size_t)b * H + h) * T + t) * T;
                    const float *dot = do_ + ((size_t)b * T + t) * D + h * hd;
                    float *dqt = dq + ((size_t)b * T + t) * D + h * hd;
                    const float *qt = ws.q_l[l] + ((size_t)b * T + t) * D + h * hd;
                    float sum = 0.0f;
                    for (int s = 0; s <= t; s++) {
                        const float *vs = ws.v_l[l] + ((size_t)b * T + s) * D + h * hd;
                        float acc = 0.0f;
                        for (int d = 0; d < hd; d++) acc += dot[d] * vs[d];
                        dp[s] = acc;
                        sum += pr[s] * acc;
                    }
                    for (int s = 0; s <= t; s++) ds[s] = pr[s] * (dp[s] - sum);
                    for (int s = 0; s <= t; s++) {
                        float dsv = ds[s] * invsd;
                        const float *kss = ws.k_l[l] + ((size_t)b * T + s) * D + h * hd;
                        float *dks = dk + ((size_t)b * T + s) * D + h * hd;
                        float *dvs = dv + ((size_t)b * T + s) * D + h * hd;
                        for (int d = 0; d < hd; d++) {
                            dqt[d] += dsv * kss[d];
                            dks[d] += dsv * qt[d];
                            dvs[d] += pr[s] * dot[d];
                        }
                    }
                }
            }
        }
        lin_bwd(ws.xn1_l[l], g_m.Wq[l], dq, t1, BT, D, D);
        lin_bwd(ws.xn1_l[l], g_m.Wk[l], dk, t2, BT, D, D);
        for (int i = 0; i < BT * D; i++) t1[i] += t2[i];
        lin_bwd(ws.xn1_l[l], g_m.Wv[l], dv, t2, BT, D, D);
        for (int i = 0; i < BT * D; i++) t1[i] += t2[i];
        rms_bwd(ws.xin_l[l], g_m.r1[l], ws.inv1_l[l], t1, ws.dx, BT, D);
        /* ws.dx = d(x_in) for the previous layer */
    }
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                g_m.emb->g[(size_t)tokens[b * T + t] * D + d] += ws.dx[((size_t)b * T + t) * D + d];

    free(dlogits); free(t1); free(t2); free(t3); free(dff); free(dh); free(dgu); free(du);
    free(do_); free(dq); free(dk); free(dv); free(dp); free(ds);
}

/* ---------------- optimizer ---------------- */
static void adamw_plain(int step, float lr) {
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f;
    float bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
    for (int i = 0; i < g_nparams; i++) {
        Param *p = &g_params[i];
        size_t n = (size_t)p->rows * p->cols;
        for (size_t j = 0; j < n; j++) {
            float gr = p->g[j];
            p->m[j] = b1 * p->m[j] + (1 - b1) * gr;
            p->v[j] = b2 * p->v[j] + (1 - b2) * gr * gr;
            float mh = p->m[j] / bc1, vh = p->v[j] / bc2;
            p->w[j] -= lr * (mh / (sqrtf(vh) + eps) + wd * p->w[j]);
        }
    }
}

static size_t adamw_fused(int step, float lr) {
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f;
    float bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
    size_t total = 0;
    for (int i = 0; i < g_nparams; i++) {
        Param *p = &g_params[i];
        total += xeno_v3_adamw_repack_fused(p->w, p->m, p->v, p->g, p->dst, p->off,
                                           (size_t)p->rows, (size_t)p->cols,
                                           lr, b1, b2, eps, wd, bc1, bc2);
    }
    return total;
}

/* ---------------- data & training ---------------- */
static uint8_t *g_data = NULL;
static size_t g_ndata = 0;

static void load_data(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    g_data = xmalloc((size_t)n);
    if (fread(g_data, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    g_ndata = (size_t)n;
}

static uint32_t g_rng = 0xC0FFEEu;
static uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static void train(int steps, int fused, float lr, int eval_every) {
    Cfg c = g_cfg;
    int B = c.B, T = c.T;
    int *tokens = xmalloc((size_t)B * T * sizeof(int));
    double t_fwd = 0, t_bwd = 0, t_opt = 0;
    for (int s = 1; s <= steps; s++) {
        uint32_t start = next_u32() % (uint32_t)(g_ndata - (size_t)T - 2);
        for (int i = 0; i < B * T; i++) tokens[i] = g_data[start + (size_t)(i % T)];
        double t0 = now_s();
        float loss = forward(tokens, B, T);
        double t1 = now_s();
        backward(tokens, B, T, 1.0f);
        double t2 = now_s();
        size_t packed = 0;
        if (fused) packed = adamw_fused(s, lr);
        else adamw_plain(s, lr);
        double t3 = now_s();
        t_fwd += t1 - t0; t_bwd += t2 - t1; t_opt += t3 - t2;
        if (s == 1 || s % eval_every == 0 || s == steps)
            printf("step %4d | loss %.4f | opt %s (%zu B packed) | %.1f tok/s\n",
                   s, loss, fused ? "fused" : "plain", packed,
                   (double)(s * B * T) / (t_fwd + t_bwd + t_opt));
    }
    printf("TIMING fwd %.2f s | bwd %.2f s | opt %.2f s | total %.2f s | %.1f tok/s (B=%d T=%d)\n",
           t_fwd, t_bwd, t_opt, t_fwd + t_bwd + t_opt, (double)(steps * B * T) / (t_fwd + t_bwd + t_opt), B, T);
    free(tokens);
}

/* ---------------- inference ---------------- */
static void generate(const char *prompt, int n_gen) {
    Cfg c = g_cfg;
    int L = (int)strlen(prompt);
    int cap = L + n_gen + 1;
    int *tokens = xmalloc((size_t)cap * sizeof(int));
    for (int i = 0; i < L; i++) tokens[i] = (uint8_t)prompt[i];

    double t0 = now_s();
    for (int i = 0; i < n_gen; i++) {
        int len = L + i;
        int T = len < c.T ? len : c.T;
        int start = len - T;
        forward(tokens + start, 1, T);
        const float *lg = ws.logits + (size_t)(T - 1) * c.V;
        int best = 0;
        float bv = lg[0];
        for (int j = 1; j < c.V; j++) if (lg[j] > bv) { bv = lg[j]; best = j; }
        tokens[len] = best;
    }
    double dt = now_s() - t0;
    int total = L + n_gen;
    printf("--- generated ---\n");
    for (int i = 0; i < total; i++) putchar((char)tokens[i]);
    printf("\n--- inference: %d tokens in %.3f s = %.1f tok/s (full recompute) ---\n", n_gen, dt, (double)n_gen / dt);
    free(tokens);
}

/* ---------------- gradient check ---------------- */
static void gradcheck(void) {
    Cfg c = { .V = 16, .D = 8, .H = 2, .hd = 4, .L = 1, .T = 6, .B = 2, .Df = 16 };
    g_nparams = 0;
    build_model(c);
    ws_alloc(c);
    int tokens[2 * 6];
    for (int i = 0; i < 12; i++) tokens[i] = (i * 7 + 3) % c.V;

    forward(tokens, c.B, c.T);
    backward(tokens, c.B, c.T, 1.0f);

    double worst_cos = 1.0;
    const char *worst_name = "";
    double worst_rel = 0.0;
    int checked = 0;
    float *num = NULL;
    for (int pi = 0; pi < g_nparams; pi++) {
        Param *p = &g_params[pi];
        size_t n = (size_t)p->rows * p->cols;
        num = xmalloc(n * sizeof(float));
        for (size_t idx = 0; idx < n; idx++) {
            float orig = p->w[idx];
            float eps = 1e-2f;
            p->w[idx] = orig + eps;
            float lp = forward(tokens, c.B, c.T);
            p->w[idx] = orig - eps;
            float lm = forward(tokens, c.B, c.T);
            p->w[idx] = orig;
            num[idx] = (lp - lm) / (2.0f * eps);
            double denom = fmax(1e-2, fabs((double)num[idx]) + fabs((double)p->g[idx]));
            double rel = fabs((double)num[idx] - (double)p->g[idx]) / denom;
            if (rel > worst_rel) worst_rel = rel;
        }
        double dot = 0, na = 0, nn = 0;
        for (size_t idx = 0; idx < n; idx++) {
            dot += (double)num[idx] * p->g[idx];
            na += (double)p->g[idx] * p->g[idx];
            nn += (double)num[idx] * num[idx];
        }
        double cos = (na > 0 && nn > 0) ? dot / (sqrt(na) * sqrt(nn)) : 0.0;
        if (cos < worst_cos) { worst_cos = cos; worst_name = p->name; }
        checked += (int)n;
        free(num);
    }
    forward(tokens, c.B, c.T);
    printf("GRADCHECK: %d elements, worst cosine %.6f (%s), worst element rel err %.3e -> %s\n",
           checked, worst_cos, worst_name, worst_rel, worst_cos > 0.99 ? "PASS" : "FAIL");
}

int main(int argc, char **argv) {
    Cfg c = { .V = 256, .D = 64, .H = 4, .hd = 16, .L = 2, .T = 64, .B = 8, .Df = 256 };
    int steps = 200, fused = 1, gen = 120, do_gc = 0, do_train = 0, do_gen = 0;
    float lr = 3e-3f;
    const char *data = NULL, *prompt = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gradcheck")) do_gc = 1;
        else if (!strcmp(argv[i], "--data") && i + 1 < argc) { data = argv[++i]; do_train = 1; }
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fused") && i + 1 < argc) fused = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--D") && i + 1 < argc) { c.D = atoi(argv[++i]); c.hd = c.D / c.H; }
        else if (!strcmp(argv[i], "--H") && i + 1 < argc) { c.H = atoi(argv[++i]); c.hd = c.D / c.H; }
        else if (!strcmp(argv[i], "--L") && i + 1 < argc) c.L = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) c.T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--B") && i + 1 < argc) c.B = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--Df") && i + 1 < argc) c.Df = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--generate") && i + 1 < argc) { prompt = argv[++i]; do_gen = 1; }
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
    }
    if (c.L > MAXL) { fprintf(stderr, "L > MAXL\n"); return 1; }
    if (do_gc) { gradcheck(); return 0; }
    if (!do_train && !do_gen) { fprintf(stderr, "nothing to do: pass --gradcheck, --data or --generate\n"); return 1; }
    if (c.D % c.H != 0) { fprintf(stderr, "D %% H != 0\n"); return 1; }
    if (do_train) {
        load_data(data);
        if (g_ndata < (size_t)c.T + 2) { fprintf(stderr, "corpus too small\n"); return 1; }
    }
    g_nparams = 0;
    build_model(c);
    ws_alloc(c);
    if (do_train) train(steps, fused, lr, steps / 10 > 0 ? steps / 10 : 1);
    if (do_gen) generate(prompt, gen);
    return 0;
}
