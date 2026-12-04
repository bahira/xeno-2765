// batch3.c - non-LLM miracle suite, UC #11 -> #15.
//
//   11 Seismology P-wave early warning (AR(4) microseism annihilation)
//   12 Studio audio 96 kHz mastering (ISRC watermark + ADC glitch heal)
//   13 Nanopore DNA squiggle (ionic steps + m6A epigenetic radar)
//   14 Smart-grid PMU (50/150 Hz AR(4) + sub-cycle arc-fault trigger)
//   15 Weather 3D advection (deterministic floating point)
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch3.c -lm -o batch3
#include "xeno_common.h"

// ============================================================================
// #11: Sismologie P-Wave Early Warning (AR(4) Microseism Annihilation)
// ============================================================================
static int run_uc11_seismo_pwave(void) {
    const int N = 65536;
    double w1 = 2.0 * M_PI * 0.15 / 100.0, w2 = 2.0 * M_PI * 0.35 / 100.0;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* seis = malloc(N * 4);
    for (int t = 0; t < N; t++) seis[t] = (float)(2.5 * sin(w1 * t + 0.1) + 1.2 * cos(w2 * t + 0.7));
    int pwave_onset = 42000;
    for (int t = pwave_onset; t < pwave_onset + 200; t++) seis[t] += (float)(0.015 * sin(0.8 * (t - pwave_onset)));

    int trig = -1, fp = 0;
    int32_t* res = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * seis[t - 1] + a2 * seis[t - 2] + a3 * seis[t - 3] + a4 * seis[t - 4]) : 0.0f;
        double err = fabs((double)seis[t] - pf);
        if (t >= 4 && err > 0.002) {
            if (t < pwave_onset) fp++;
            else if (trig < 0) trig = t;
        }
        res[t] = (int32_t)((uint32_t)phi32(f2u(seis[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(seis, rec, N * 4) == 0);
    printf("[UC #11 Seismo P-Wave] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | Trigger=%d (true=%d, lag=%d, FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, trig, pwave_onset, trig - pwave_onset, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(seis); free(res); free(dr); free(rec);
    return (!ok || fp != 0 || trig < pwave_onset || trig > pwave_onset + 2) ? 1 : 0;
}

// ============================================================================
// #12: Mastering Audio 96 kHz / 32-bit float
// ============================================================================
static int run_uc12_audio_mastering(void) {
    const int N = 65536;
    double w1 = 2.0 * M_PI * 261.63 / 96000.0, w2 = 2.0 * M_PI * 392.00 / 96000.0;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* master = malloc(N * 4);
    for (int t = 0; t < N; t++) master[t] = (float)(0.6 * sin(w1 * t) + 0.4 * cos(w2 * t));

    uint8_t isrc[128]; for (int i = 0; i < 128; i++) isrc[i] = (uint8_t)((i * 29 + 0x41) & 0xFF);
    float* wm = malloc(N * 4); memcpy(wm, master, N * 4);
    for (int b = 0; b < 1024; b++) {
        int idx = 1000 + b * 12;
        wm[idx] = u2f((f2u(wm[idx]) & ~1U) | ((isrc[b >> 3] >> (b & 7)) & 1U));
    }
    double sp = 0, np = 0;
    for (int t = 0; t < N; t++) { double d = wm[t] - master[t]; sp += master[t] * master[t]; np += d * d; }
    double snr = 10.0 * log10(sp / (np + 1e-30));

    int32_t* res = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * wm[t - 1] + a2 * wm[t - 2] + a3 * wm[t - 3] + a4 * wm[t - 4]) : 0.0f;
        res[t] = (int32_t)((uint32_t)phi32(f2u(wm[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(wm, rec, N * 4) == 0);

    for (int k = 0; k < 15; k++) rec[1003 + k * 300] += 0.9f;
    int healed = 0;
    for (int t = 4; t < N; t++) {
        double prd = a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4];
        if (fabs((double)rec[t] - prd) > 1e-3) { rec[t] = (float)prd; healed++; }
    }
    uint8_t ext[128] = {0};
    for (int b = 0; b < 1024; b++) ext[b >> 3] |= (uint8_t)((f2u(rec[1000 + b * 12]) & 1U) << (b & 7));
    int wm_ok = (memcmp(isrc, ext, 128) == 0);

    printf("[UC #12 Studio Audio 96k] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | SNR=%.1f dB | Glitches=%d/15 | ISRC & memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, snr, healed, (ok && wm_ok) ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(master); free(wm); free(res); free(dr); free(rec);
    return (!ok || !wm_ok || healed != 15) ? 1 : 0;
}

// ============================================================================
// #13: Génomique Nanopore Squiggle
// ============================================================================
static int run_uc13_nanopore_dna(void) {
    const int N = 65536;
    float* sq = malloc(N * 4);
    float levels[8] = {72.5f, 85.0f, 94.25f, 101.5f, 68.75f, 112.0f, 79.5f, 91.0f};
    uint32_t rng = 1234567;
    int cur_k = 0;
    for (int t = 0; t < N; t++) {
        if ((t & 31) == 0) { rng = rng * 1664525u + 1013904223u; cur_k = (rng >> 24) & 7; }
        sq[t] = levels[cur_k];
    }
    int m6a[4] = {10000, 25000, 41000, 58000};
    for (int k = 0; k < 4; k++) for (int d = 0; d < 16; d++) sq[m6a[k] + d] = 148.5f;

    int32_t* res = malloc(N * 4);
    int mod_det = 0, fp = 0;
    for (int t = 0; t < N; t++) {
        float pf = (t > 0) ? sq[t - 1] : 0.0f;
        if (t > 0 && sq[t] > 140.0f && sq[t - 1] <= 140.0f) {
            int ok_hit = 0; for (int k = 0; k < 4; k++) if (t == m6a[k]) ok_hit = 1;
            if (ok_hit) mod_det++; else fp++;
        }
        res[t] = (int32_t)((uint32_t)phi32(f2u(sq[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t > 0) ? rec[t - 1] : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(sq, rec, N * 4) == 0);
    printf("[UC #13 Nanopore DNA] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | m6A Epigenetic=%d/4 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, mod_det, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(sq); free(res); free(dr); free(rec);
    return (!ok || mod_det != 4 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #14: Smart Grid PMU Synchrophaseurs
// ============================================================================
static int run_uc14_smartgrid_pmu(void) {
    const int FS = 10000, N = 50000;
    double w1 = 2.0 * M_PI * 50.0 / FS, w2 = 2.0 * M_PI * 150.0 / FS;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* v = malloc(N * 4);
    for (int t = 0; t < N; t++) v[t] = (float)(230.0 * sqrt(2.0) * sin(w1 * t) + 12.0 * sin(w2 * t + 0.4));
    int fault_t = 31415;
    for (int d = 0; d < 5; d++) v[fault_t + d] -= 2.5f;

    int trig = -1, fp = 0;
    int32_t* res = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * v[t - 1] + a2 * v[t - 2] + a3 * v[t - 3] + a4 * v[t - 4]) : 0.0f;
        double err = fabs((double)v[t] - pf);
        if (t >= 4 && err > 0.2) {
            if (t < fault_t) fp++;
            else if (trig < 0) trig = t;
        }
        res[t] = (int32_t)((uint32_t)phi32(f2u(v[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(v, rec, N * 4) == 0);
    printf("[UC #14 SmartGrid PMU] 195 KiB -> %.2f KiB (%.2f%% | x%.2f) | Arc-Fault Lag=%.1f ms (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, (trig - fault_t) * 0.1, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(v); free(res); free(dr); free(rec);
    return (!ok || fp != 0 || trig != fault_t) ? 1 : 0;
}

// ============================================================================
// #15: Météo / Climat 3D Advection Atmospheric Field
// ============================================================================
static int run_uc15_weather_advection(void) {
    const int T = 16, H = 64, W = 64, N = T * H * W;
    float* atm = malloc(N * 4);
    for (int t = 0; t < T; t++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        double wx = (x - t + W) % W;
        atm[t * H * W + y * W + x] = 1013.25f + 12.0f * (float)sin(2.0 * M_PI * wx / W) * (float)cos(M_PI * y / H);
    }
    int32_t* res = malloc(N * 4);
    for (int t = 0; t < T; t++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = t * H * W + y * W + x;
        float prd = (t > 0 && x > 0) ? atm[(t - 1) * H * W + y * W + (x - 1)] : (x > 0 ? atm[i - 1] : 1013.25f);
        res[i] = (int32_t)((uint32_t)phi32(f2u(atm[i])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < T; t++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        int i = t * H * W + y * W + x;
        float prd = (t > 0 && x > 0) ? rec[(t - 1) * H * W + y * W + (x - 1)] : (x > 0 ? rec[i - 1] : 1013.25f);
        rec[i] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[i])));
    }
    int ok = (memcmp(atm, rec, N * 4) == 0);
    printf("[UC #15 Weather Advection 3D] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(atm); free(res); free(dr); free(rec);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO NON-LLM MIRACLE SUITE : BATCH 3 (UC #11 -> #15) ===\n");
    int rc = 0;
    rc |= run_uc11_seismo_pwave();
    rc |= run_uc12_audio_mastering();
    rc |= run_uc13_nanopore_dna();
    rc |= run_uc14_smartgrid_pmu();
    rc |= run_uc15_weather_advection();
    printf("BATCH 3 RC=%d\n", rc);
    return rc;
}
