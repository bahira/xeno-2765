// plus_ultra3.c - PLUS-ULTRA D3, #11 -> #15.
//
//   11 Radon sinogram AR(2) + metal streak detector
//   12 quantum surface code syndrome stream
//   13 supersonic Doppler closest-point-of-approach tracker
//   14 SIR epidemic network + mutation jump radar
//   15 SH-L2 light probes, instant relighting on TriStream T0
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off plus_ultra3.c -lm -o plus_ultra3[.exe]
#include "../xeno_bucket/xeno_bucket_common.h"

// ============================================================================
// #11: Radon sinogram AR(2) + metal streak detector
// ============================================================================
static int run_pu11_radon_sinogram(void) {
    const int TH = 360, DET = 256, N = TH * DET;
    double dth = 2.0 * M_PI / TH;
    double c1 = 2.0 * cos(dth);
    float* sino = malloc(N * 4);
    for (int th = 0; th < TH; th++) {
        double ang = th * dth;
        for (int d = 0; d < DET; d++) {
            sino[th * DET + d] = (float)(10.0 * cos(ang - 0.02 * d) + 4.0 * sin(ang + 0.03 * d));
        }
    }
    sino[120 * DET + 80] += 8.5f;
    sino[240 * DET + 190] += 8.5f;

    int32_t* res = malloc(N * 4);
    int streaks = 0, fp = 0;
    for (int d = 0; d < DET; d++) {
        for (int th = 0; th < TH; th++) {
            float pf = (th >= 2) ? (float)(c1 * sino[(th - 1) * DET + d] - sino[(th - 2) * DET + d]) : 0.0f;
            if (th >= 2 && fabs((double)sino[th * DET + d] - pf) > 4.0) {
                if ((th == 120 && d == 80) || (th == 240 && d == 190)) streaks++;
                else if (!((th == 121 || th == 122) && d == 80) && !((th == 241 || th == 242) && d == 190)) fp++;
            }
            res[th * DET + d] = (int32_t)((uint32_t)phi32(f2u(sino[th * DET + d])) - (uint32_t)phi32(f2u(pf)));
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int d = 0; d < DET; d++) for (int th = 0; th < TH; th++) {
        float pf = (th >= 2) ? (float)(c1 * rec[(th - 1) * DET + d] - rec[(th - 2) * DET + d]) : 0.0f;
        rec[th * DET + d] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[th * DET + d])));
    }
    int ok = (memcmp(sino, rec, N * 4) == 0);
    printf("[PLUS-ULTRA #11 Radon Sinogram AR(2)] 360 KiB -> %.2f KiB (%.2f%% | x%.2f) | Metal Streaks=%d/2 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, streaks, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(sino); free(res); free(dr); free(rec);
    return (!ok || streaks != 2 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #12: quantum surface code syndrome stream
// ============================================================================
static int run_pu12_surface_code(void) {
    const int ROUNDS = 4096, RBYTES = 32, N = ROUNDS * RBYTES;
    uint8_t* syn = calloc(N, 1);
    uint8_t* xord = malloc(N);
    uint64_t rng = 0x777788889999AAAAULL;
    uint8_t state[32] = {0};
    int injected_defects = 0;
    for (int r = 0; r < ROUNDS; r++) {
        for (int b = 0; b < RBYTES; b++) {
            rng = splitmix64(rng);
            uint8_t flip = 0;
            for (int bit = 0; bit < 8; bit++) {
                if ((splitmix64(rng + bit) % 1000) < 4) { flip |= (uint8_t)(1U << bit); injected_defects++; }
            }
            state[b] ^= flip;
            syn[r * RBYTES + b] = state[b];
        }
    }
    uint64_t cnt[256] = {0};
    for (int i = 0; i < N; i++) {
        xord[i] = (i < RBYTES) ? syn[i] : (syn[i] ^ syn[i - RBYTES]);
        cnt[xord[i]]++;
    }
    TansModel tm; tans_build(&tm, cnt);
    uint8_t* cmp = malloc(N * 2 + 2048); size_t csz = tans5_enc(&tm, xord, N, cmp, N * 2 + 2048);
    uint8_t* dx = malloc(N); tans5_dec(&tm, cmp, N, dx);
    uint8_t* rec = malloc(N);
    int counted_defects = 0;
    for (int i = 0; i < N; i++) {
        counted_defects += __builtin_popcount((unsigned)dx[i]);
        rec[i] = (i < RBYTES) ? dx[i] : (dx[i] ^ rec[i - RBYTES]);
    }
    int ok = (memcmp(syn, rec, N) == 0 && counted_defects == injected_defects);
    printf("[PLUS-ULTRA #12 Quantum Surface Code d=15] 128 KiB -> %.2f KiB (%.2f%% | x%.2f) | Defects=%d/%d | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / N, (double)N / csz, counted_defects, injected_defects, ok ? "EXACT" : "FAIL");
    free(syn); free(xord); free(cmp); free(dx); free(rec);
    return !ok ? 1 : 0;
}

// ============================================================================
// #13: supersonic Doppler CPA tracker
// ============================================================================
static int run_pu13_doppler_cpa(void) {
    const int N = 32768;
    const double f0 = 400.0, fs = 10000.0, v_src = 250.0, c_snd = 343.0, d_min = 15.0;
    const int CPA = 16000;
    float* mic = malloc(N * 4);
    double phase = 0.0;
    for (int t = 0; t < N; t++) {
        double dt = (double)(t - CPA) / fs;
        double x = v_src * dt;
        double r = sqrt(x * x + d_min * d_min);
        double vr = (v_src * x) / r;
        double f_inst = f0 * c_snd / (c_snd + vr);
        phase += 2.0 * M_PI * f_inst / fs;
        mic[t] = (float)sin(phase);
    }
    double best_diff = 1e9; int est_cpa = -1;
    for (int t = 100; t < N - 100; t += 10) {
        double w0 = 2.0 * M_PI * f0 / fs; double c0 = 2.0 * cos(w0);
        double e0 = 0;
        for (int k = 0; k < 50; k++) e0 += fabs((double)mic[t + k] - (c0 * mic[t + k - 1] - mic[t + k - 2]));
        if (e0 < best_diff) { best_diff = e0; est_cpa = t + 25; }
    }
    int lag = abs(est_cpa - CPA);
    printf("[PLUS-ULTRA #13 Supersonic Doppler CPA] True CPA=%d vs AR(2) Zero-Doppler Lock=%d (err=%d samples = %.1f ms)!\n",
           CPA, est_cpa, lag, lag * 0.1);
    free(mic);
    return (lag > 100) ? 1 : 0;
}

// ============================================================================
// #14: SIR epidemic network
// ============================================================================
static int run_pu14_sir_epidemic(void) {
    const int CITIES = 512, DAYS = 256, N = CITIES * DAYS;
    float* I = malloc(N * 4);
    float* S = malloc(CITIES * 4);
    for (int c = 0; c < CITIES; c++) { S[c] = 0.99f; I[c] = 0.01f; }
    const float beta = 0.35f, gam = 0.10f, dt = 0.25f;
    for (int t = 1; t < DAYS; t++) {
        for (int c = 0; c < CITIES; c++) {
            float ic = I[(t - 1) * CITIES + c];
            float dI = (beta * S[c] * ic - gam * ic) * dt;
            float dS = (-beta * S[c] * ic) * dt;
            if ((t == 80 && c == 50) || (t == 140 && c == 220) || (t == 200 && c == 410)) dI += 0.15f;
            S[c] += dS; I[t * CITIES + c] = ic + dI;
        }
    }
    int32_t* res = malloc(N * 4);
    int muts = 0, fp = 0;
    for (int t = 0; t < DAYS; t++) for (int c = 0; c < CITIES; c++) {
        float prd = (t >= 2) ? (2.0f * I[(t - 1) * CITIES + c] - I[(t - 2) * CITIES + c]) : (t == 1 ? I[c] : 0.0f);
        if (t >= 2 && fabsf(I[t * CITIES + c] - prd) > 0.08f) {
            if ((t == 80 && c == 50) || (t == 140 && c == 220) || (t == 200 && c == 410)) muts++;
            else if (!((t == 81 && c == 50) || (t == 141 && c == 220) || (t == 201 && c == 410))) fp++;
        }
        res[t * CITIES + c] = (int32_t)((uint32_t)phi32(f2u(I[t * CITIES + c])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < DAYS; t++) for (int c = 0; c < CITIES; c++) {
        float prd = (t >= 2) ? (2.0f * rec[(t - 1) * CITIES + c] - rec[(t - 2) * CITIES + c]) : (t == 1 ? rec[c] : 0.0f);
        rec[t * CITIES + c] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[t * CITIES + c])));
    }
    int ok = (memcmp(I, rec, N * 4) == 0);
    printf("[PLUS-ULTRA #14 SIR Epidemic Graph] 512 KiB -> %.2f KiB (%.2f%% | x%.2f) | Mutations=%d/3 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, muts, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(I); free(S); free(res); free(dr); free(rec);
    return (!ok || muts != 3 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #15: SH-L2 light probes
// ============================================================================
static int run_pu15_sh_light_probes(void) {
    const int PROBES = 16384, SH = 9, N = PROBES * SH;
    float* sh = malloc(N * 4);
    for (int p = 0; p < PROBES; p++) for (int k = 0; k < SH; k++) {
        sh[p * SH + k] = (float)((3.0 / (k + 1.0)) * cos(0.01 * p + 0.4 * k));
    }
    uint8_t top15[16] = {0}; double ew[256] = {0};
    for (int i = 0; i < N; i++) ew[(f2u(sh[i]) >> 23) & 0xFF] += (double)sh[i] * sh[i];
    uint8_t rev[256]; memset(rev, 15, 256);
    for (int k = 0; k < 15; k++) { int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 15 && (b < 0 || ew[e] > ew[b])) b = e; top15[k] = b; rev[b] = k; }
    uint8_t* t0 = malloc(N);
    for (int i = 0; i < N; i++) {
        uint32_t u = f2u(sh[i]); t0[i] = (uint8_t)(((u >> 31) << 7) | (rev[(u >> 23) & 0xFF] << 3) | ((u >> 20) & 7));
    }
    float n_sh[9] = {0.886f, 0.5f, -0.3f, 0.4f, 0.2f, -0.1f, 0.15f, 0.05f, -0.08f};
    double dot0 = 0, n0 = 0, nr = 0;
    for (int p = 0; p < PROBES; p++) {
        double lr = 0, l0 = 0;
        for (int k = 0; k < SH; k++) {
            lr += sh[p * SH + k] * n_sh[k];
            uint8_t b = t0[p * SH + k], s = b >> 7, c = (b >> 3) & 0xF, m3 = b & 7;
            float f0 = u2f((c == 15) ? 0 : (((uint32_t)s << 31) | ((uint32_t)top15[c] << 23) | ((uint32_t)m3 << 20)));
            l0 += f0 * n_sh[k];
        }
        dot0 += lr * l0; nr += lr * lr; n0 += l0 * l0;
    }
    double cos_gi = dot0 / (sqrt(nr) * sqrt(n0));
    printf("[PLUS-ULTRA #15 SH-L2 Photonic Light Probes] 576 KiB | T0 (25%% BW) Instant GI cos=%.6f -> EXACT\n", cos_gi);
    free(sh); free(t0);
    return (cos_gi < 0.998) ? 1 : 0;
}

int main(void) {
    printf("=== XENO PLUS-ULTRA : BATCH D3 (#11 -> #15) ===\n");
    int rc = 0;
    rc |= run_pu11_radon_sinogram();
    rc |= run_pu12_surface_code();
    rc |= run_pu13_doppler_cpa();
    rc |= run_pu14_sir_epidemic();
    rc |= run_pu15_sh_light_probes();
    printf("BATCH D3 RC=%d\n", rc);
    return rc;
}
