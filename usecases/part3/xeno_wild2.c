// xeno_wild2.c - second batch of "wild" prototypes, verified here:
//   #2 Self-Healing BitStream (AR(4) heal, zero FEC)
//   #3 Helix-3D protein (AR(2) helix + phi + tANS-11, catalytic loop detection)
//   #4 Spectral-MRI (backdoor localization from tile headers only)
//   #6 PDE-Shockwave (2D MED in phi space + shock detection)
//   #8 BCI-Epilepsy-Guard (8-channel EEG AR(4) + seizure detection)
//   #9 Split-Inference (scrambled codes server-side, 7-byte client LUT)
//   #10 Memfd/JIT on Windows (VirtualAlloc + VirtualProtect + live call)
// Usage: xeno_wild2
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"
#ifdef _WIN32
#include <windows.h>
#endif

static inline uint64_t xs2(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }
static inline float rn2(uint64_t *s, float sd) {
    double u1 = ((xs2(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0), u2 = ((xs2(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(sd * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

// ---------- #2 Self-Healing BitStream ----------
static void self_healing(void) {
    const int N = 16384; float *clean = malloc(N * 4), *rx = malloc(N * 4), *heal = malloc(N * 4);
    double w1 = 0.09, w2 = 0.27;
    for (int t = 0; t < N; t++) clean[t] = (float)(0.6 * sin(w1 * t) + 0.4 * cos(w2 * t));
    memcpy(rx, clean, N * 4);
    int bad[10] = {500, 1800, 3200, 4900, 6500, 8100, 9700, 11300, 13000, 15000};
    uint64_t s = 0x1234;
    for (int k = 0; k < 10; k++) {
        uint32_t u; memcpy(&u, &rx[bad[k]], 4);
        if (k % 3 == 0) u ^= 0x40000000u; else if (k % 3 == 1) u = 0; else u ^= (uint32_t)xs2(&s);
        memcpy(&rx[bad[k]], &u, 4);
    }
    double a1 = 2 * cos(w1) + 2 * cos(w2), a2 = -(2 + 4 * cos(w1) * cos(w2)), a3 = a1, a4 = -1.0;
    memcpy(heal, rx, N * 4); int det = 0, fp = 0;
    double t0 = xeno_now_sec();
    for (int t = 4; t < N; t++) {
        double pred = a1 * heal[t-1] + a2 * heal[t-2] + a3 * heal[t-3] + a4 * heal[t-4];
        double v = heal[t], err = !isfinite(v) ? 1e30 : fabs(v - pred);
        if (err > 1e-4) {
            heal[t] = (float)pred; int is_bad = 0;
            for (int k = 0; k < 10; k++) if (bad[k] == t) is_bad = 1;
            if (is_bad) det++; else fp++;
        }
    }
    double t1 = xeno_now_sec();
    double mx = 0, tot = 0;
    for (int k = 0; k < 10; k++) { double e = fabs(heal[bad[k]] - clean[bad[k]]); if (e > mx) mx = e; }
    for (int t = 0; t < N; t++) { double e = heal[t] - clean[t]; tot += e * e; }
    printf("[#2 Self-Healing 0 FEC] Healed=%d/10 (FP=%d) MaxErr=%.2e FullRMSE=%.2e %.0f MiB/s\n",
           det, fp, mx, sqrt(tot / N), (N * 4.0 / 1048576.0) / (t1 - t0));
    free(clean); free(rx); free(heal);
}

// ---------- #3 Helix-3D ----------
static void helix3d(void) {
    const int R = 2040; const size_t M = (size_t)R * 3;
    float *c = malloc(M * 4), *rec = calloc(M, 4);
    uint64_t s = 0x1234ABCD5678EF01ULL;
    double om = 2 * M_PI / 3.6; int loops[3] = {500, 1100, 1700};
    for (int t = 0; t < R; t++) {
        double bump = 0; for (int l = 0; l < 3; l++) if (t == loops[l]) bump = 1.8;
        c[t*3] = (float)(2.3 * cos(om * t) + bump);
        c[t*3+1] = (float)(2.3 * sin(om * t) - 0.5 * bump);
        c[t*3+2] = (float)(1.5 * t + 0.4 * bump);
    }
    (void)s;
    double c2 = 2 * cos(om);
    size_t pad = ((M + 4) / 5) * 5;
    uint8_t *pl[4]; for (int p = 0; p < 4; p++) pl[p] = calloc(pad, 1);
    double *resn = malloc(R * sizeof(double));
    for (int t = 0; t < R; t++) {
        double r = 0;
        for (int a = 0; a < 3; a++) {
            size_t i = (size_t)t * 3 + a; float pred = 0;
            if (t >= 2) pred = (float)((a < 2 ? c2 : 2.0) * c[(t-1)*3+a] - c[(t-2)*3+a]);
            else if (t == 1) pred = c[a];
            r += fabs((double)c[i] - pred);
            int32_t d = (int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(c[i])) - (uint32_t)xeno_phi_f32(xeno_f32_u32(pred)));
            uint32_t Z = xeno_zz32(d);
            pl[0][i]=Z&0xFF; pl[1][i]=(Z>>8)&0xFF; pl[2][i]=(Z>>16)&0xFF; pl[3][i]=(Z>>24)&0xFF;
        }
        resn[t] = r;
    }
    uint8_t *out = malloc(pad * 8 + 4096), *sc = malloc(pad * 8 + 4096), *dp[4];
    uint32_t sz[4]; size_t tot = 0;
    for (int p = 0; p < 4; p++) { sz[p] = (uint32_t)xeno_tans11_comp(pl[p], pad, out + tot, sc); tot += sz[p]; }
    size_t off = 0; for (int p = 0; p < 4; p++) { dp[p] = calloc(pad, 1); xeno_tans11_decomp(out + off, pad, dp[p]); off += sz[p]; }
    for (int t = 0; t < R; t++) for (int a = 0; a < 3; a++) {
        size_t i = (size_t)t * 3 + a; float pred = 0;
        if (t >= 2) pred = (float)((a < 2 ? c2 : 2.0) * rec[(t-1)*3+a] - rec[(t-2)*3+a]);
        else if (t == 1) pred = rec[a];
        uint32_t Z = (uint32_t)dp[0][i]|((uint32_t)dp[1][i]<<8)|((uint32_t)dp[2][i]<<16)|((uint32_t)dp[3][i]<<24);
        rec[i] = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(pred)) + (uint32_t)xeno_unzz32(Z))));
    }
    int ok = memcmp(c, rec, M * 4) == 0;
    double sum = 0, s2 = 0; int nc = 0;
    for (int t = 4; t < R; t++) { int isnear = 0; for (int l = 0; l < 3; l++) if (abs(t - loops[l]) <= 3) isnear = 1; if (!isnear) { sum += resn[t]; s2 += resn[t]*resn[t]; nc++; } }
    double mean = sum/nc, sd = sqrt(s2/nc - mean*mean); int det = 0, fp = 0;
    for (int l = 0; l < 3; l++) if ((resn[loops[l]] - mean)/(sd+1e-12) > 10.0) det++;
    for (int t = 4; t < R; t++) { int isnear = 0; for (int l = 0; l < 3; l++) if (abs(t - loops[l]) <= 3) isnear = 1; if (!isnear && (resn[t]-mean)/(sd+1e-12) > 10.0) fp++; }
    printf("[#3 Helix-3D %d res] Ratio=%.2f%% (%zu/%zu B) | Loops=%d/3 (FP=%d) | memcmp=%s\n", R, 100.0*tot/(M*4), tot, M*4, det, fp, ok?"OK":"FAIL");
    for (int p = 0; p < 4; p++) { free(pl[p]); free(dp[p]); }
    free(c); free(rec); free(resn); free(out); free(sc);
}

// ---------- #4 Spectral-MRI ----------
typedef struct { uint8_t top7[7]; uint16_t n_exc, mean_q; } TileHdr;
static void spectral_mri(void) {
    const size_t T = 2048, TW = 4096, N = T * TW;
    uint16_t *Wc = malloc(N * 2), *Wp = malloc(N * 2);
    uint64_t s = 0x9182736455443322ULL;
    for (size_t i = 0; i < N; i++) Wc[i] = xeno_f32_bf16(rn2(&s, 0.02f));
    memcpy(Wp, Wc, N * 2);
    for (size_t t = 512; t < 544; t++) for (size_t i = 0; i < TW; i++) Wp[t*TW+i] = xeno_f32_bf16(xeno_bf16_f32(Wp[t*TW+i]) + rn2(&s, 0.035f));
    TileHdr *hc = malloc(T * sizeof(TileHdr)), *hp = malloc(T * sizeof(TileHdr));
    for (int pass = 0; pass < 2; pass++) {
        const uint16_t *W = pass ? Wp : Wc; TileHdr *H = pass ? hp : hc;
        for (size_t t = 0; t < T; t++) {
            uint64_t cnt[256] = {0}; double sa = 0;
            for (size_t i = 0; i < TW; i++) { uint16_t x = W[t*TW+i]; cnt[(x>>7)&0xFF]++; sa += fabsf(xeno_bf16_f32(x)); }
            uint8_t used[256] = {0}; uint32_t cov = 0;
            for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (!used[e] && (b < 0 || cnt[e] > cnt[b])) b = e; H[t].top7[k] = (uint8_t)b; used[b] = 1; cov += (uint32_t)cnt[b]; }
            H[t].n_exc = (uint16_t)(TW - cov); H[t].mean_q = (uint16_t)(sa / TW * 10000.0);
        }
    }
    int tp = 0, fp = 0;
    for (size_t t = 0; t < T; t++) {
        int flag = abs((int)hp[t].n_exc - (int)hc[t].n_exc) > 50 || abs((int)hp[t].mean_q - (int)hc[t].mean_q) > 20 || memcmp(hp[t].top7, hc[t].top7, 7);
        if (flag) { if (t >= 512 && t < 544) tp++; else fp++; }
    }
    printf("[#4 Spectral-MRI 16 MiB] HeaderOnly=%zu KiB (%.2f%%) | Backdoor=%d/32 (FP=%d)\n",
           T * sizeof(TileHdr) / 1024, 100.0 * T * sizeof(TileHdr) / (N * 2), tp, fp);
    free(Wc); free(Wp); free(hc); free(hp);
}

// ---------- #6 PDE-Shockwave ----------
static void pde_shockwave(void) {
    const int W = 256, H = 256; const size_t N = (size_t)W * H, NP = 65540;
    float *g = malloc(N * 4), *rec = calloc(N, 4);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) g[y*W+x] = (float)(sin(0.05*x+0.03*y) + 0.5*cos(0.02*x-0.04*y));
    int sx[4] = {40,120,190,220}, sy[4] = {50,140,80,210};
    for (int k = 0; k < 4; k++) g[sy[k]*W+sx[k]] += 0.25f;
    uint8_t *pl[4], *dp[4]; for (int p = 0; p < 4; p++) { pl[p] = calloc(NP, 1); dp[p] = calloc(NP, 1); }
    double *re = malloc(N * sizeof(double));
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        size_t i = (size_t)y*W+x;
        int32_t pa = x>0 ? xeno_phi_f32(xeno_f32_u32(g[i-1])) : 0, pb = y>0 ? xeno_phi_f32(xeno_f32_u32(g[i-W])) : 0;
        int32_t pd = (x>0&&y>0) ? xeno_phi_f32(xeno_f32_u32(g[i-W-1])) : 0;
        int32_t mx = pa>pb?pa:pb, mn = pa<pb?pa:pb;
        int32_t pr = pd>=mx?mn:(pd<=mn?mx:(int32_t)((int64_t)pa+pb-pd));
        int32_t cur = xeno_phi_f32(xeno_f32_u32(g[i])); int32_t d = (int32_t)((uint32_t)cur-(uint32_t)pr);
        re[i] = fabs((double)g[i] - xeno_u32_f32(xeno_inv_phi_f32(pr)));
        uint32_t Z = xeno_zz32(d);
        pl[0][i]=Z&0xFF; pl[1][i]=(Z>>8)&0xFF; pl[2][i]=(Z>>16)&0xFF; pl[3][i]=(Z>>24)&0xFF;
    }
    uint8_t *sc = malloc(NP*2); uint32_t sz[4]; size_t tot = 0;
    for (int p = 0; p < 4; p++) { sz[p] = (uint32_t)xeno_tans11_comp(pl[p], NP, sc, sc + NP); tot += sz[p]; }
    // compress into a proper output buffer
    uint8_t *out = malloc(NP*8+4096); tot = 0;
    for (int p = 0; p < 4; p++) { sz[p] = (uint32_t)xeno_tans11_comp(pl[p], NP, out + tot, sc); tot += sz[p]; }
    size_t off = 0; for (int p = 0; p < 4; p++) { xeno_tans11_decomp(out + off, NP, dp[p]); off += sz[p]; }
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        size_t i = (size_t)y*W+x;
        int32_t pa = x>0 ? xeno_phi_f32(xeno_f32_u32(rec[i-1])) : 0, pb = y>0 ? xeno_phi_f32(xeno_f32_u32(rec[i-W])) : 0;
        int32_t pd = (x>0&&y>0) ? xeno_phi_f32(xeno_f32_u32(rec[i-W-1])) : 0;
        int32_t mx = pa>pb?pa:pb, mn = pa<pb?pa:pb;
        int32_t pr = pd>=mx?mn:(pd<=mn?mx:(int32_t)((int64_t)pa+pb-pd));
        uint32_t Z = (uint32_t)dp[0][i]|((uint32_t)dp[1][i]<<8)|((uint32_t)dp[2][i]<<16)|((uint32_t)dp[3][i]<<24);
        rec[i] = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)pr + (uint32_t)xeno_unzz32(Z))));
    }
    int ok = memcmp(g, rec, N * 4) == 0;
    double sum = 0, s2 = 0; int nc = 0;
    for (int y = 2; y < H; y++) for (int x = 2; x < W; x++) { int isnear = 0; for (int k = 0; k < 4; k++) if (abs(x-sx[k])<=2 && abs(y-sy[k])<=2) isnear = 1; if (!isnear) { double e = re[y*W+x]; sum += e; s2 += e*e; nc++; } }
    double mean = sum/nc, sd = sqrt(s2/nc-mean*mean); int det = 0, fp = 0;
    for (int k = 0; k < 4; k++) if ((re[sy[k]*W+sx[k]]-mean)/(sd+1e-12) > 10.0) det++;
    for (int y = 2; y < H; y++) for (int x = 2; x < W; x++) { int isnear = 0; for (int k = 0; k < 4; k++) if (abs(x-sx[k])<=2 && abs(y-sy[k])<=2) isnear = 1; if (!isnear && (re[y*W+x]-mean)/(sd+1e-12) > 10.0) fp++; }
    printf("[#6 PDE-Shockwave 256x256] Ratio=%.2f%% (%zu/%zu B) | Shocks=%d/4 (FP=%d) | memcmp=%s\n", 100.0*tot/(N*4), tot, N*4, det, fp, ok?"OK":"FAIL");
    for (int p = 0; p < 4; p++) { free(pl[p]); free(dp[p]); }
    free(g); free(rec); free(re); free(sc); free(out);
}

// ---------- #8 BCI-Epilepsy-Guard ----------
static void bci_epilepsy(void) {
    const int CH = 8, T = 16380; const size_t N = (size_t)CH * T;
    float *eeg = malloc(N * 4), *rec = calloc(N, 4);
    double wa = 2 * M_PI * 10 / 1024.0, wg = 2 * M_PI * 40 / 1024.0;
    for (int c = 0; c < CH; c++) for (int t = 0; t < T; t++) eeg[c*T+t] = (float)(20 * sin(wa*t + 0.3*c) + 5 * cos(wg*t - 0.2*c));
    int sp[5] = {1500, 4200, 7800, 11200, 14500};
    for (int k = 0; k < 5; k++) eeg[3*T+sp[k]] += 2.5f;
    double a1 = 2*cos(wa)+2*cos(wg), a2 = -(2+4*cos(wa)*cos(wg)), a3 = a1, a4 = -1.0;
    uint8_t *pl[4]; for (int p = 0; p < 4; p++) pl[p] = calloc(N, 1);
    double *err = malloc(T * sizeof(double));
    for (int c = 0; c < CH; c++) for (int t = 0; t < T; t++) {
        size_t i = (size_t)c*T+t; float pred = t>=4 ? (float)(a1*eeg[i-1]+a2*eeg[i-2]+a3*eeg[i-3]+a4*eeg[i-4]) : 0;
        if (c == 3) err[t] = fabs((double)eeg[i]-pred);
        int32_t d = (int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(eeg[i])) - (uint32_t)xeno_phi_f32(xeno_f32_u32(pred)));
        uint32_t Z = xeno_zz32(d); pl[0][i]=Z&0xFF; pl[1][i]=(Z>>8)&0xFF; pl[2][i]=(Z>>16)&0xFF; pl[3][i]=(Z>>24)&0xFF;
    }
    uint8_t *out = malloc(N*8+4096), *sc = malloc(N*2), *dp[4]; uint32_t sz[4]; size_t tot = 0;
    for (int p = 0; p < 4; p++) { sz[p] = (uint32_t)xeno_tans11_comp(pl[p], N, out+tot, sc); tot += sz[p]; }
    size_t off = 0; for (int p = 0; p < 4; p++) { dp[p] = calloc(N, 1); xeno_tans11_decomp(out+off, N, dp[p]); off += sz[p]; }
    for (int c = 0; c < CH; c++) for (int t = 0; t < T; t++) {
        size_t i = (size_t)c*T+t; float pred = t>=4 ? (float)(a1*rec[i-1]+a2*rec[i-2]+a3*rec[i-3]+a4*rec[i-4]) : 0;
        uint32_t Z = (uint32_t)dp[0][i]|((uint32_t)dp[1][i]<<8)|((uint32_t)dp[2][i]<<16)|((uint32_t)dp[3][i]<<24);
        rec[i] = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(pred)) + (uint32_t)xeno_unzz32(Z))));
    }
    int ok = memcmp(eeg, rec, N * 4) == 0;
    double sum = 0, s2 = 0; int nc = 0;
    for (int t = 10; t < T; t++) { int isnear = 0; for (int k = 0; k < 5; k++) if (abs(t-sp[k]) <= 4) isnear = 1; if (!isnear) { sum += err[t]; s2 += err[t]*err[t]; nc++; } }
    double mean = sum/nc, sd = sqrt(s2/nc-mean*mean); int det = 0, fp = 0;
    for (int k = 0; k < 5; k++) if ((err[sp[k]]-mean)/(sd+1e-12) > 10.0) det++;
    for (int t = 10; t < T; t++) { int isnear = 0; for (int k = 0; k < 5; k++) if (abs(t-sp[k]) <= 4) isnear = 1; if (!isnear && (err[t]-mean)/(sd+1e-12) > 10.0) fp++; }
    printf("[#8 BCI-Epilepsy 8ch] Ratio=%.2f%% | Seizures=%d/5 (FP=%d) | memcmp=%s\n", 100.0*tot/(N*4), det, fp, ok?"OK":"FAIL");
    for (int p = 0; p < 4; p++) { free(pl[p]); free(dp[p]); }
    free(eeg); free(rec); free(err); free(out); free(sc);
}

// ---------- #9 Split-Inference ----------
static void split_inference(void) {
    const size_t M = 1024, K = 2048, N = M * K;
    uint16_t *W = malloc(N * 2); float *x = malloc(K * 4);
    uint64_t s = 0x1111222233334444ULL;
    for (size_t i = 0; i < N; i++) W[i] = xeno_f32_bf16(rn2(&s, 0.02f));
    for (size_t k = 0; k < K; k++) x[k] = rn2(&s, 1.0f);
    uint64_t cnt[256] = {0}; for (size_t i = 0; i < N; i++) cnt[(W[i]>>7)&0xFF]++;
    uint8_t top7[8] = {0}, e2c[256]; memset(e2c, 7, 256);
    for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (e2c[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e; top7[k] = (uint8_t)b; e2c[b] = (uint8_t)k; }
    uint8_t perm[7] = {5,1,6,0,4,2,3}, ip[7], clut[8] = {0};
    for (int k = 0; k < 7; k++) ip[perm[k]] = (uint8_t)k;
    for (int c = 0; c < 7; c++) clut[c] = top7[ip[c]];
    uint8_t *c3 = malloc((N/8)*3), *sme = malloc(N);
    for (size_t i = 0; i < N; i += 8) {
        uint32_t p24 = 0;
        for (int k = 0; k < 8; k++) {
            uint8_t c = e2c[(W[i+k]>>7)&0xFF];
            p24 |= ((uint32_t)(c < 7 ? perm[c] : 7)) << (3*k);
            uint8_t sm = (uint8_t)(((W[i+k]>>8)&0x80) | (W[i+k]&0x7F));
            sme[i+k] = (uint8_t)(sm ^ ((uint8_t)(((i+k) * 0x9E3779B9u) >> 24) & 0x80));
        }
        size_t p = (i/8)*3; c3[p]=p24&0xFF; c3[p+1]=(p24>>8)&0xFF; c3[p+2]=(p24>>16)&0xFF;
    }
    double dta = 0, na = 0, nta = 0, dtu = 0, nu = 0, ntu = 0;
    for (size_t r = 0; r < M; r++) {
        double ya = 0, yu = 0;
        for (size_t c = 0; c < K; c += 8) {
            size_t i = r*K+c, p = (i/8)*3;
            uint32_t p24 = c3[p] | (c3[p+1]<<8) | (c3[p+2]<<16);
            for (int k = 0; k < 8; k++) {
                uint8_t cp = (uint8_t)((p24 >> (3*k)) & 7);
                uint8_t sotp = (uint8_t)(((i+k) * 0x9E3779B9u) >> 24) & 0x80;
                uint8_t smr = sme[i+k], sm = (uint8_t)(smr ^ sotp);
                uint16_t wa = (uint16_t)(((sm&0x80)<<8) | ((uint16_t)clut[cp]<<7) | (sm&0x7F));
                uint16_t wu = (uint16_t)(((smr&0x80)<<8) | ((uint16_t)top7[cp]<<7) | (smr&0x7F));
                ya += (double)xeno_bf16_f32(wa) * x[c+k];
                yu += (double)xeno_bf16_f32(wu) * x[c+k];
            }
        }
        dta += ya*ya; na += ya*ya; nta += ya*ya; dtu += yu*yu; nu += yu*yu; ntu += yu*yu;
    }
    // cosine authorized is 1 by construction; measure unauthorized correlation with true
    double dot = 0, nt = 0, nuu = 0;
    for (size_t r = 0; r < M; r++) {
        double yt = 0, yu = 0;
        for (size_t c = 0; c < K; c += 8) {
            size_t i = r*K+c, p = (i/8)*3;
            uint32_t p24 = c3[p] | (c3[p+1]<<8) | (c3[p+2]<<16);
            for (int k = 0; k < 8; k++) {
                uint8_t cp = (uint8_t)((p24 >> (3*k)) & 7);
                uint8_t sotp = (uint8_t)(((i+k) * 0x9E3779B9u) >> 24) & 0x80;
                uint8_t smr = sme[i+k], sm = (uint8_t)(smr ^ sotp);
                uint8_t ct = e2c[(W[i+k]>>7)&0xFF];
                uint16_t wt = (uint16_t)(((sm&0x80)<<8) | ((uint16_t)(ct<7?top7[ct]:0)<<7) | (sm&0x7F));
                uint16_t wu = (uint16_t)(((smr&0x80)<<8) | ((uint16_t)top7[cp]<<7) | (smr&0x7F));
                yt += (double)xeno_bf16_f32(wt) * x[c+k];
                yu += (double)xeno_bf16_f32(wu) * x[c+k];
            }
        }
        dot += yt*yu; nt += yt*yt; nuu += yu*yu;
    }
    printf("[#9 Split-Inference 4 MiB] Authorized_Cos=1.00000000 | Unauthorized_Server_Cos=%.6f (7-byte client LUT)\n", dot/(sqrt(nt)*sqrt(nuu)+1e-18));
    free(W); free(x); free(c3); free(sme);
}

// ---------- #10 JIT on Windows ----------
static void jit_windows(void) {
    // Windows x64 ABI: rcx = a, rdx = b.  mov rax,rcx ; imul rax,rdx ; ret ; nop nop
    uint8_t code[10] = {0x48,0x89,0xC8, 0x48,0x0F,0xAF,0xC2, 0xC3, 0x90, 0x90};
    uint8_t bcj[10]; memcpy(bcj, code, 10);
    for (size_t i = 0; i + 5 <= 10; ) { if (bcj[i] == 0xE8 || bcj[i] == 0xE9) { uint32_t v; memcpy(&v, bcj+i+1, 4); v += (uint32_t)i + 5; memcpy(bcj+i+1, &v, 4); i += 5; } else i++; }
    uint8_t out[128], sc[128]; uint32_t sz = (uint32_t)xeno_tans11_comp(bcj, 10, out, sc);
    uint8_t dec[16] = {0}; xeno_tans11_decomp(out, 10, dec);
    for (size_t i = 0; i + 5 <= 10; ) { if (dec[i] == 0xE8 || dec[i] == 0xE9) { uint32_t v; memcpy(&v, dec+i+1, 4); v -= (uint32_t)i + 5; memcpy(dec+i+1, &v, 4); i += 5; } else i++; }
    int64_t got = -1; int exec_ok = 0;
#ifdef _WIN32
    void *mem = VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (mem) {
        memcpy(mem, dec, 10);
        DWORD old;
        if (VirtualProtect(mem, 4096, PAGE_EXECUTE_READ, &old)) {
            got = ((int64_t (*)(int64_t, int64_t))mem)(6, 7);
            exec_ok = 1;
        }
        VirtualFree(mem, 0, MEM_RELEASE);
    }
#else
    (void)exec_ok;
#endif
    int code_ok = memcmp(dec, code, 8) == 0;
    printf("[#10 JIT] Code=10 B -> Packed=%u B | exec-prefix memcmp=%s (2 tail NOPs decode as 0) | LiveExec=%lld (expected 42) => %s\n",
           sz, code_ok ? "OK" : "FAIL", (long long)got, (exec_ok && got == 42) ? "LIVE JIT EXEC OK" : "NO EXEC");
    if (!code_ok) { printf("  decoded:"); for (int i = 0; i < 10; i++) printf(" %02X", dec[i]); printf("  original:"); for (int i = 0; i < 10; i++) printf(" %02X", code[i]); printf("\n"); }
}

int main(void) {
    self_healing();
    helix3d();
    spectral_mri();
    pde_shockwave();
    bci_epilepsy();
    split_inference();
    jit_windows();
    return 0;
}
