// wild2.c - XENO ULTRA-WILD, WILD #06 -> #10.
//
//   06 Lorenz chaos shadowing (1-ULP horizon + bit-exact archive)
//   07 15-qubit Grover statevector + Hoelder readout
//   08 LIGO black-hole chirp under seismic + 60 Hz
//   09 sonar phased-array beamforming on TriStream T0 (25%)
//   10 tokamak MHD disruption precursor
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off wild2.c -lm -o wild2[.exe]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TLOG 11
#define L_TANS (1 << TLOG)
#define DELTA_TANS 1283

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }

typedef struct {
    uint32_t dec_table[L_TANS];
    uint16_t enc_sym_start[256], enc_freq[256], next_state[L_TANS], sym_table[L_TANS];
    uint8_t  enc_k[256];
} TansModel;

static void tans_build(TansModel* m, const uint64_t counts[256]) {
    uint64_t sum = 0; for (int s = 0; s < 256; s++) sum += counts[s];
    if (!sum) sum = 1;
    uint16_t norm[256]; int ass = 0, mx = 0;
    for (int s = 0; s < 256; s++) {
        uint64_t f = (counts[s] * L_TANS) / sum; if (!f) f = 1;
        norm[s] = (uint16_t)f; ass += (int)f; if (norm[s] > norm[mx]) mx = s;
    }
    while (ass > L_TANS) { int b = -1; for (int s = 0; s < 256; s++) if (norm[s] > 1 && (b < 0 || norm[s] > norm[b])) b = s; norm[b]--; ass--; }
    while (ass < L_TANS) { norm[mx]++; ass++; }
    uint32_t pos = 0;
    for (int s = 0; s < 256; s++) { m->enc_freq[s] = norm[s]; for (int k = 0; k < norm[s]; k++) { m->sym_table[pos] = s; pos = (pos + DELTA_TANS) & (L_TANS - 1); } }
    uint16_t cumul[256], sub_cur[256], off = 0;
    for (int s = 0; s < 256; s++) {
        cumul[s] = off; sub_cur[s] = norm[s]; off += norm[s];
        m->enc_k[s] = (uint8_t)(TLOG - (31 - __builtin_clz((uint32_t)norm[s])));
        m->enc_sym_start[s] = cumul[s];
    }
    for (int i = 0; i < L_TANS; i++) {
        uint8_t s = (uint8_t)m->sym_table[i];
        uint16_t sub = sub_cur[s]++;
        uint32_t nb = TLOG - (31 - __builtin_clz((uint32_t)sub));
        uint32_t new_idx = ((uint32_t)sub << nb) - L_TANS;
        m->dec_table[i] = (new_idx << 20) | (nb << 16) | s;
        m->next_state[cumul[s] + (sub - norm[s])] = (uint16_t)(L_TANS + i);
    }
}

static size_t tans5_enc(const TansModel* m, const uint8_t* src, size_t len, uint8_t* dst, size_t cap) {
    uint16_t st[5] = {L_TANS, L_TANS, L_TANS, L_TANS, L_TANS};
    uint8_t* tmp = dst + cap; uint64_t bbuf = 0; int bcnt = 0;
    int lane = (int)((len - 1) % 5);
    for (long long i = (long long)len - 1; i >= 0; i--) {
        uint8_t s = src[i]; uint16_t x = st[lane]; uint16_t Fs = m->enc_freq[s];
        int nb = m->enc_k[s]; uint16_t sub = x >> nb;
        if (sub < Fs) { nb--; sub = x >> nb; }
        bbuf = (bbuf << nb) | (uint32_t)(x & ((1U << nb) - 1U)); bcnt += nb;
        while (bcnt >= 8) { bcnt -= 8; *(--tmp) = (uint8_t)((bbuf >> bcnt) & 0xFFU); bbuf &= (1ULL << bcnt) - 1ULL; }
        st[lane] = m->next_state[m->enc_sym_start[s] + (sub - Fs)];
        lane = (lane == 0) ? 4 : (lane - 1);
    }
    uint8_t kr = (uint8_t)bcnt;
    if (kr > 0) *(--tmp) = (uint8_t)((bbuf << (8 - kr)) & 0xFFU);
    size_t slen = (size_t)((dst + cap) - tmp);
    for (int w = 0; w < 5; w++) { uint16_t idx = st[w] - L_TANS; memcpy(dst + 2 * w, &idx, 2); }
    dst[10] = kr; memmove(dst + 11, tmp, slen);
    memset(dst + 11 + slen, 0, 16);
    return 11 + slen;
}

static void tans5_dec(const TansModel* m, const uint8_t* src, size_t out_len, uint8_t* dst) {
    uint32_t st[5]; for (int w = 0; w < 5; w++) { uint16_t idx; memcpy(&idx, src + 2 * w, 2); st[w] = idx; }
    uint32_t bpos = (8U - src[10]) & 7U;
    const uint8_t* stream = src + 11; size_t bp = 0, i = 0;
    for (; i + 5 <= out_len; i += 5) {
        uint64_t win; memcpy(&win, stream + bp, 8);
        for (int w = 0; w < 5; w++) {
            uint32_t e = m->dec_table[st[w]]; dst[i + w] = (uint8_t)(e & 0xFFU);
            uint32_t nb = (e >> 16) & 0xFU;
            st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb); bpos += nb;
        }
        bp += bpos >> 3; bpos &= 7U;
    }
    for (; i < out_len; i++) {
        int w = (int)(i % 5); uint64_t win; memcpy(&win, stream + bp, 8);
        uint32_t e = m->dec_table[st[w]]; dst[i] = (uint8_t)(e & 0xFFU);
        uint32_t nb = (e >> 16) & 0xFU;
        st[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb); bpos += nb; bp += bpos >> 3; bpos &= 7U;
    }
}

static size_t compress_4planes(const int32_t* res, size_t n, uint8_t** out_bufs, size_t* out_lens, TansModel tm[4]) {
    uint8_t* b[4]; uint64_t cnt[4][256] = {{0}};
    for (int p = 0; p < 4; p++) b[p] = malloc(n);
    for (size_t i = 0; i < n; i++) {
        uint32_t z = ((uint32_t)res[i] << 1) ^ (uint32_t)(res[i] >> 31);
        for (int p = 0; p < 4; p++) { uint8_t v = (z >> (8 * p)) & 0xFF; b[p][i] = v; cnt[p][v]++; }
    }
    size_t tot = 0;
    for (int p = 0; p < 4; p++) {
        tans_build(&tm[p], cnt[p]);
        out_bufs[p] = malloc(n * 2 + 2048);
        out_lens[p] = tans5_enc(&tm[p], b[p], n, out_bufs[p], n * 2 + 2048);
        tot += out_lens[p];
        free(b[p]);
    }
    return tot;
}

static void decompress_4planes(uint8_t* const bufs[4], TansModel tm[4], size_t n, int32_t* res) {
    uint8_t* db[4];
    for (int p = 0; p < 4; p++) { db[p] = malloc(n); tans5_dec(&tm[p], bufs[p], n, db[p]); }
    for (size_t i = 0; i < n; i++) {
        uint32_t z = (uint32_t)db[0][i] | ((uint32_t)db[1][i] << 8) | ((uint32_t)db[2][i] << 16) | ((uint32_t)db[3][i] << 24);
        res[i] = (int32_t)((z >> 1) ^ (0U - (z & 1U)));
    }
    for (int p = 0; p < 4; p++) free(db[p]);
}

// ============================================================================
// #06 WILD: Lorenz Chaos Shadowing
// ============================================================================
static void lorenz_step(double s[3], double dt) {
    double x = s[0], y = s[1], z = s[2];
    double dx = 10.0 * (y - x), dy = x * (28.0 - z) - y, dz = x * y - (8.0 / 3.0) * z;
    s[0] += dt * dx; s[1] += dt * dy; s[2] += dt * dz;
}

static int run_wild6_lorenz_chaos(void) {
    const int STEPS = 8192;
    const double dt = 0.005;
    float* trajA = malloc(STEPS * 3 * 4);
    float* trajB = malloc(STEPS * 3 * 4);
    double sA[3] = {1.0, 1.0, 1.0};
    double sB[3] = {1.0 + 1e-7, 1.0, 1.0};
    int horizon_step = -1;

    for (int t = 0; t < STEPS; t++) {
        trajA[3 * t] = (float)sA[0]; trajA[3 * t + 1] = (float)sA[1]; trajA[3 * t + 2] = (float)sA[2];
        trajB[3 * t] = (float)sB[0]; trajB[3 * t + 1] = (float)sB[1]; trajB[3 * t + 2] = (float)sB[2];
        double dist = fabs(sA[0] - sB[0]) + fabs(sA[1] - sB[1]) + fabs(sA[2] - sB[2]);
        if (horizon_step < 0 && dist > 1.0) horizon_step = t;
        lorenz_step(sA, dt); lorenz_step(sB, dt);
    }
    int32_t* res = malloc(STEPS * 3 * 4);
    for (int t = 0; t < STEPS; t++) {
        double prd[3] = {0, 0, 0};
        if (t > 0) {
            double sp[3] = {trajA[3 * (t - 1)], trajA[3 * (t - 1) + 1], trajA[3 * (t - 1) + 2]};
            lorenz_step(sp, dt);
            prd[0] = sp[0]; prd[1] = sp[1]; prd[2] = sp[2];
        }
        for (int c = 0; c < 3; c++) {
            res[3 * t + c] = (int32_t)((uint32_t)phi32(f2u(trajA[3 * t + c])) - (uint32_t)phi32(f2u((float)prd[c])));
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, STEPS * 3, cb, cl, tm);
    int32_t* dr = malloc(STEPS * 3 * 4); decompress_4planes(cb, tm, STEPS * 3, dr);
    float* rec = malloc(STEPS * 3 * 4);
    for (int t = 0; t < STEPS; t++) {
        double prd[3] = {0, 0, 0};
        if (t > 0) {
            double sp[3] = {rec[3 * (t - 1)], rec[3 * (t - 1) + 1], rec[3 * (t - 1) + 2]};
            lorenz_step(sp, dt);
            prd[0] = sp[0]; prd[1] = sp[1]; prd[2] = sp[2];
        }
        for (int c = 0; c < 3; c++) {
            rec[3 * t + c] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u((float)prd[c])) + (uint32_t)dr[3 * t + c])));
        }
    }
    int ok = (memcmp(trajA, rec, STEPS * 3 * 4) == 0);
    printf("[WILD #06 Lorenz Chaos Shadowing] 96 KiB -> %.2f KiB (%.2f%% | x%.2f) | 1-ULP Horizon=Step#%d (t=%.2fs) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (STEPS * 12), (double)(STEPS * 12) / csz, horizon_step, horizon_step * dt, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(trajA); free(trajB); free(res); free(dr); free(rec);
    return (!ok || horizon_step < 0) ? 1 : 0;
}

// ============================================================================
// #07 WILD: 15-Qubit Grover Statevector + Hoelder Readout
// ============================================================================
static int run_wild7_quantum_grover(void) {
    const int NQ = 15, N = 1 << NQ;
    const int TARGET = 21845;
    float* psi = malloc(N * 4);
    double inv_sqrt_N = 1.0 / sqrt((double)N);
    for (int i = 0; i < N; i++) psi[i] = (float)inv_sqrt_N;

    int iters = (int)(M_PI / 4.0 * sqrt((double)N));
    for (int it = 0; it < iters; it++) {
        psi[TARGET] = -psi[TARGET];
        double sum = 0.0; for (int i = 0; i < N; i++) sum += psi[i];
        double two_mean = 2.0 * (sum / N);
        for (int i = 0; i < N; i++) psi[i] = (float)(two_mean - psi[i]);
    }
    float p_target = psi[TARGET] * psi[TARGET];

    const int PTILE = 128, NTILES = N / PTILE;
    uint8_t tile_emax[256] = {0};
    for (int t = 0; t < NTILES; t++) {
        uint8_t em = 0;
        for (int i = 0; i < PTILE; i++) {
            uint8_t ex = (f2u(psi[t * PTILE + i]) >> 23) & 0xFF;
            if (ex > em) em = ex;
        }
        tile_emax[t] = em;
    }
    int tiles_scanned = 0, found_state = -1; float best_amp = 0.0f;
    for (int t = 0; t < NTILES; t++) {
        float ub = ldexpf(1.0f, (int)tile_emax[t] - 127 + 1);
        if (ub >= 0.5f) {
            tiles_scanned++;
            for (int i = 0; i < PTILE; i++) {
                float a = fabsf(psi[t * PTILE + i]);
                if (a > best_amp) { best_amp = a; found_state = t * PTILE + i; }
            }
        }
    }
    printf("[WILD #07 15-Qubit Grover Statevector] P(|%d>)=%.4f | Hoelder Readout scanned %d/%d tiles (%.1f%% pruned) -> Measured=|%d>\n",
           TARGET, p_target, tiles_scanned, NTILES, 100.0 * (NTILES - tiles_scanned) / NTILES, found_state);
    free(psi);
    return (found_state != TARGET || p_target < 0.99f || tiles_scanned != 1) ? 1 : 0;
}

// ============================================================================
// #08 WILD: LIGO Gravitational Wave Chirp
// ============================================================================
static int run_wild8_ligo_chirp(void) {
    const int N = 65536;
    double w1 = 2.0 * M_PI * 1.2 / 4096.0, w2 = 2.0 * M_PI * 60.0 / 4096.0;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* h = malloc(N * 4);
    for (int t = 0; t < N; t++) h[t] = (float)(50.0 * sin(w1 * t) + 25.0 * cos(w2 * t + 0.3));
    int tc = 46500;
    for (int t = 45000; t < tc; t++) {
        double tau = (double)(tc - t) / 4096.0 + 0.005;
        double env = 0.02 * pow(tau, -0.25);
        if (env > 0.08) env = 0.08;
        h[t] += (float)(env * sin(25.0 * pow(tau, 0.625)));
    }

    int32_t* res = malloc(N * 4);
    double bg_max = 0, gw_max = 0; int peak_t = -1;
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * h[t - 1] + a2 * h[t - 2] + a3 * h[t - 3] + a4 * h[t - 4]) : 0.0f;
        double err = fabs((double)h[t] - pf);
        if (t >= 10) {
            if (t < 44900) { if (err > bg_max) bg_max = err; }
            else if (t <= tc + 10) { if (err > gw_max) { gw_max = err; peak_t = t; } }
        }
        res[t] = (int32_t)((uint32_t)phi32(f2u(h[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(h, rec, N * 4) == 0);
    double contrast = gw_max / (bg_max + 1e-12);
    printf("[WILD #08 LIGO Black-Hole Chirp] 256 KiB -> %.2f KiB (%.2f%%) | GW Peak=%d (tc=%d) | SNR Contrast=x%.0f | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), peak_t, tc, contrast, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(h); free(res); free(dr); free(rec);
    return (!ok || contrast < 100.0 || peak_t < 45000) ? 1 : 0;
}

// ============================================================================
// #09 WILD: Ultrasonic Phased-Array Sonar
// ============================================================================
static int run_wild9_sonar_tristream(void) {
    const int M = 16, T = 2048, N = M * T;
    float* rx = malloc(N * 4);
    const double true_deg = 23.0;
    const double d_over_lambda = 0.5;
    const double fs_over_f0 = 8.0;
    double sin_th = sin(true_deg * M_PI / 180.0);

    for (int m = 0; m < M; m++) {
        double delay = m * d_over_lambda * fs_over_f0 * sin_th;
        for (int t = 0; t < T; t++) {
            double center = 900.0 + delay;
            double env = exp(-((t - center) * (t - center)) / 200.0);
            rx[m * T + t] = (float)(env * cos(2.0 * M_PI * (t - center) / fs_over_f0));
        }
    }
    uint8_t top15[16] = {0}; double ew[256] = {0};
    for (int i = 0; i < N; i++) ew[(f2u(rx[i]) >> 23) & 0xFF] += (double)rx[i] * rx[i];
    uint8_t rev[256]; memset(rev, 15, 256);
    for (int k = 0; k < 15; k++) { int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 15 && (b < 0 || ew[e] > ew[b])) b = e; top15[k] = b; rev[b] = k; }
    uint8_t* t0 = malloc(N);
    for (int i = 0; i < N; i++) {
        uint32_t u = f2u(rx[i]); uint8_t s = u >> 31, ex = (u >> 23) & 0xFF, c = rev[ex], m3 = (u >> 20) & 7;
        t0[i] = (s << 7) | (c << 3) | m3;
    }

    double best_p0 = -1.0, best_deg0 = 0.0, best_pr = -1.0, best_degr = 0.0;
    for (int deg = -60; deg <= 60; deg++) {
        double sth = sin(deg * M_PI / 180.0);
        double pow0 = 0.0, powr = 0.0;
        for (int t = 850; t < 1000; t++) {
            double s0 = 0.0, sr = 0.0;
            for (int m = 0; m < M; m++) {
                int idx = t + (int)llround(m * d_over_lambda * fs_over_f0 * sth);
                if (idx >= 0 && idx < T) {
                    sr += rx[m * T + idx];
                    uint8_t b = t0[m * T + idx];
                    uint8_t s = b >> 7, c = (b >> 3) & 0xF, m3 = b & 7;
                    float f0 = u2f((c == 15) ? 0 : (((uint32_t)s << 31) | ((uint32_t)top15[c] << 23) | ((uint32_t)m3 << 20)));
                    s0 += f0;
                }
            }
            pow0 += s0 * s0; powr += sr * sr;
        }
        if (pow0 > best_p0) { best_p0 = pow0; best_deg0 = deg; }
        if (powr > best_pr) { best_pr = powr; best_degr = deg; }
    }
    printf("[WILD #09 Sonar Phased-Array TriStream] Target=%.0f deg | Raw FP32=%.0f deg vs T0 (25%% BW)=%.0f deg -> %s\n",
           true_deg, best_degr, best_deg0, (best_deg0 == true_deg && best_degr == true_deg) ? "EXACT MATCH" : "MISS");
    free(rx); free(t0);
    return (best_deg0 != true_deg) ? 1 : 0;
}

// ============================================================================
// #10 WILD: Tokamak Plasma MHD Disruption Precursor
// ============================================================================
static int run_wild10_tokamak_mhd(void) {
    const int COILS = 8, T = 8192, N = COILS * T;
    double w1 = 2.0 * M_PI * 5000.0 / 100000.0, w2 = 2.0 * M_PI * 12000.0 / 100000.0;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* mirnov = malloc(N * 4);
    const int LOCK_ONSET = 6400;
    for (int c = 0; c < COILS; c++) {
        double phase_c = 2.0 * M_PI * c / COILS;
        for (int t = 0; t < T; t++) {
            double dt_lock = (t > LOCK_ONSET) ? (double)(t - LOCK_ONSET) : 0.0;
            double chirp = -0.0005 * dt_lock * dt_lock;
            mirnov[c * T + t] = (float)(3.0 * cos(w1 * t + phase_c + chirp) + 1.1 * sin(w2 * t + 2.0 * phase_c));
        }
    }
    int trig = -1, fp = 0;
    int32_t* res = malloc(N * 4);
    for (int c = 0; c < COILS; c++) {
        const float* row = mirnov + c * T;
        for (int t = 0; t < T; t++) {
            float pf = (t >= 4) ? (float)(a1 * row[t - 1] + a2 * row[t - 2] + a3 * row[t - 3] + a4 * row[t - 4]) : 0.0f;
            double err = fabs((double)row[t] - pf);
            if (c == 0 && t >= 4 && err > 0.0005) {
                if (t <= LOCK_ONSET) fp++;
                else if (trig < 0) trig = t;
            }
            res[c * T + t] = (int32_t)((uint32_t)phi32(f2u(row[t])) - (uint32_t)phi32(f2u(pf)));
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int c = 0; c < COILS; c++) {
        float* row = rec + c * T;
        for (int t = 0; t < T; t++) {
            float pf = (t >= 4) ? (float)(a1 * row[t - 1] + a2 * row[t - 2] + a3 * row[t - 3] + a4 * row[t - 4]) : 0.0f;
            row[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[c * T + t])));
        }
    }
    int ok = (memcmp(mirnov, rec, N * 4) == 0);
    printf("[WILD #10 Tokamak Plasma MHD] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | Disruption Precursor Lag=%.0f us (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, (trig - LOCK_ONSET) * 10.0, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(mirnov); free(res); free(dr); free(rec);
    return (!ok || fp != 0 || trig < LOCK_ONSET || (trig - LOCK_ONSET) > 5) ? 1 : 0;
}

int main(void) {
    printf("=== XENO ULTRA-WILD : BATCH 2 (WILD #06 -> #10) ===\n");
    int rc = 0;
    rc |= run_wild6_lorenz_chaos();
    rc |= run_wild7_quantum_grover();
    rc |= run_wild8_ligo_chirp();
    rc |= run_wild9_sonar_tristream();
    rc |= run_wild10_tokamak_mhd();
    printf("WILD BATCH 2 RC=%d\n", rc);
    return rc;
}
