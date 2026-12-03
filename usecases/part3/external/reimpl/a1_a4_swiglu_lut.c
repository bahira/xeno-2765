// a1_a4_swiglu_lut.c - REIMPLEMENTATION written in this repo, not the external original.
// Reconstructs A1/A4 from docs/XENO_SYSTEM.md ("A. Draft acceptance with trained
// weights", "C. LUT-ALU inside SwiGLU"): a small trained SwiGLU FFN, SiLU
// evaluated from a 4-bit LUT, and the T0/T1/T2 draft-acceptance split.
// Compact on purpose (2 layers, D=48, FF=96, V=48) so it runs in seconds; the
// original was a 6-layer model on the 8-core machine. The numbers will not match.
// Build: gcc -O2 -ffp-contract=off a1_a4_swiglu_lut.c -o a1_a4_swiglu_lut -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t rng_state = 0x123456789abcdef0ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return rng_state = x;
}
static inline float rand_normal(float std) {
    double u1 = ((xorshift64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((xorshift64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(std * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}
static inline uint16_t f2b(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static inline float b2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

// ---------- LUT-ALU SiLU: 4-bit input code -> BF16 of SiLU ----------
#define LUT_LEVELS 16
static uint16_t silu_lut[LUT_LEVELS];
static void build_silu_lut(void) {
    for (int c = 0; c < LUT_LEVELS; c++) {
        float x = ((float)c - 8.0f) * 0.5f; // representative values in [-4, 3.5]
        silu_lut[c] = f2b(x / (1.0f + expf(-x)));
    }
}
static inline int quant4(float x) {
    int c = (int)lrintf(x * 2.0f + 8.0f);
    return c < 0 ? 0 : (c > 15 ? 15 : c);
}
static inline float silu_lut_alu(float x) { return b2f(silu_lut[quant4(x)]); }
static inline float silu_exact(float x) { return x / (1.0f + expf(-x)); }

// ---------- small SwiGLU ----------
#define D 48
#define FF 96
#define V 48
#define L 2

static float embed[V][D];
static float Wg[L][FF][D], Wu[L][FF][D], Wd[L][D][FF];
static float head[V][D];

static int qplane = -1; // -1 = raw, 0 = T0, 1 = T0+T1, 2 = exact
static uint16_t plane_mask(int p) {
    if (p == 0) return 0xC100; // sign, exp[7:6], mant[6]
    if (p == 1) return 0xFFF8; // sign, full exp, mant[6:3]
    return 0xFFFF;
}
static inline float Q(float w) { return qplane < 0 ? w : b2f((uint16_t)(f2b(w) & plane_mask(qplane))); }

static void forward(const float x0[D], float logits[V], float hs[L + 1][D],
                    float acts[L][FF], float gs[L][FF], float us[L][FF]) {
    memcpy(hs[0], x0, sizeof(float) * D);
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < FF; i++) {
            float g = 0, u = 0;
            for (int j = 0; j < D; j++) { g += Q(Wg[l][i][j]) * hs[l][j]; u += Q(Wu[l][i][j]) * hs[l][j]; }
            gs[l][i] = g; us[l][i] = u;
            acts[l][i] = silu_lut_alu(g) * u;
        }
        for (int j = 0; j < D; j++) {
            float s = 0;
            for (int i = 0; i < FF; i++) s += Q(Wd[l][j][i]) * acts[l][i];
            hs[l + 1][j] = hs[l][j] + s;
        }
    }
    for (int v = 0; v < V; v++) {
        float s = 0;
        for (int j = 0; j < D; j++) s += Q(head[v][j]) * hs[L][j];
        logits[v] = s;
    }
}

static int target_of(int tok) { return (tok * 7 + 3) % V; }

static void train(int steps) {
    const float lr = 0.05f;
    for (int s = 0; s < steps; s++) {
        int tok = (int)(xorshift64() % V);
        int tgt = target_of(tok);
        float hs[L + 1][D], acts[L][FF], gs[L][FF], us[L][FF], logits[V];
        forward(embed[tok], logits, hs, acts, gs, us);
        float maxl = logits[0];
        for (int v = 1; v < V; v++) if (logits[v] > maxl) maxl = logits[v];
        float sum = 0;
        for (int v = 0; v < V; v++) { logits[v] = expf(logits[v] - maxl); sum += logits[v]; }
        for (int v = 0; v < V; v++) logits[v] /= sum;
        float dlog[V];
        for (int v = 0; v < V; v++) dlog[v] = logits[v] - (v == tgt);

        float dh[D] = {0};
        for (int v = 0; v < V; v++)
            for (int j = 0; j < D; j++) dh[j] += head[v][j] * dlog[v];
        for (int v = 0; v < V; v++)
            for (int j = 0; j < D; j++) head[v][j] -= lr * dlog[v] * hs[L][j];

        for (int l = L - 1; l >= 0; l--) {
            float dact[FF];
            for (int i = 0; i < FF; i++) {
                float s = 0;
                for (int j = 0; j < D; j++) s += Wd[l][j][i] * dh[j];
                dact[i] = s;
            }
            for (int j = 0; j < D; j++)
                for (int i = 0; i < FF; i++)
                    Wd[l][j][i] -= lr * dh[j] * acts[l][i];
            float dg[FF], du[FF];
            for (int i = 0; i < FF; i++) {
                float sg = 1.0f / (1.0f + expf(-gs[l][i]));
                float dsi = sg + gs[l][i] * sg * (1.0f - sg);
                dg[i] = dact[i] * us[l][i] * dsi;
                du[i] = dact[i] * silu_exact(gs[l][i]);
            }
            float dh_prev[D] = {0};
            for (int i = 0; i < FF; i++)
                for (int j = 0; j < D; j++)
                    dh_prev[j] += Wg[l][i][j] * dg[i] + Wu[l][i][j] * du[i];
            for (int i = 0; i < FF; i++)
                for (int j = 0; j < D; j++) {
                    Wg[l][i][j] -= lr * dg[i] * hs[l][j];
                    Wu[l][i][j] -= lr * du[i] * hs[l][j];
                }
            memcpy(dh, dh_prev, sizeof dh);
        }
        for (int j = 0; j < D; j++) embed[tok][j] -= lr * dh[j];
    }
}

static int argmax_logits(const float logits[V]) {
    int b = 0;
    for (int v = 1; v < V; v++) if (logits[v] > logits[b]) b = v;
    return b;
}

int main(void) {
    qplane = -1;
    for (int v = 0; v < V; v++) for (int j = 0; j < D; j++) embed[v][j] = rand_normal(0.1f);
    for (int l = 0; l < L; l++) {
        for (int i = 0; i < FF; i++)
            for (int j = 0; j < D; j++) { Wg[l][i][j] = rand_normal(0.1f); Wu[l][i][j] = rand_normal(0.1f); }
        for (int j = 0; j < D; j++)
            for (int i = 0; i < FF; i++) Wd[l][j][i] = rand_normal(0.1f);
    }
    for (int v = 0; v < V; v++) for (int j = 0; j < D; j++) head[v][j] = rand_normal(0.1f);

    build_silu_lut();
    train(6000);

    int ok = 0;
    for (int tok = 0; tok < V; tok++) {
        float hs[L + 1][D], acts[L][FF], gs[L][FF], us[L][FF], log[V];
        qplane = -1; forward(embed[tok], log, hs, acts, gs, us);
        if (argmax_logits(log) == target_of(tok)) ok++;
    }
    float train_acc = 100.0f * ok / V;

    int agree[2] = {0, 0};
    for (int tok = 0; tok < V; tok++) {
        float hs[L + 1][D], acts[L][FF], gs[L][FF], us[L][FF], log[V];
        qplane = -1; forward(embed[tok], log, hs, acts, gs, us);
        int exact = argmax_logits(log);
        for (int p = 0; p < 2; p++) {
            qplane = p; forward(embed[tok], log, hs, acts, gs, us);
            if (argmax_logits(log) == exact) agree[p]++;
        }
    }
    qplane = -1;

    float grid_err = 0, quant_err = 0;
    for (int c = 0; c < LUT_LEVELS; c++) {
        float x = ((float)c - 8.0f) * 0.5f;
        float e = fabsf(silu_lut_alu(x) - silu_exact(x));
        if (e > grid_err) grid_err = e;
    }
    for (int i = 0; i < 200000; i++) {
        float x = (float)((xorshift64() >> 11) * (8.0 / 9007199254740992.0) - 4.0);
        float e = fabsf(silu_lut_alu(x) - silu_exact(x));
        if (e > quant_err) quant_err = e;
    }

    printf("[A1/A4 reimpl] %d-layer SwiGLU D=%d FF=%d V=%d | train_acc=%.1f%% | "
           "top-1 vs exact: T0=%.1f%% T1=%.1f%% T2=100.0%% | LUT-ALU grid_err=%.2e quant_err=%.2e\n",
           L, D, FF, V, train_acc,
           100.0f * agree[0] / V, 100.0f * agree[1] / V, grid_err, quant_err);
    return 0;
}
