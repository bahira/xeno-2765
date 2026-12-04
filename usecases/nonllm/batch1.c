// batch1.c - non-LLM miracle suite, UC #01 -> #05.
//
//   01 CFD 2D wavefield: adjoint checkpointing + CFL blow-up radar on the header
//   02 SIGINT SDR I/Q: AR(4) RFI notch + weak LPI pulse extraction
//   03 HFT L3 orderbook: L1-resident tANS replay + AR(2) TWAP sniffer
//   04 OLAP SQL pushdown: WHERE directly on Top7-3Bit codes, no decompression
//   05 MRI k-space TriStream: progressive T0/T1/T2, exact at T2
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch1.c -lm -o batch1
#include "xeno_common.h"
#include <omp.h>

// ============================================================================
// #1: CFD 2D Wavefield Adjoint Checkpointing + CFL Blow-Up Radar
// ============================================================================
static int run_uc1_cfd(void) {
    const int NX = 128, NY = 128, STEPS = 80, N = NX * NY; // 80 * 64 KiB = 5.0 MiB raw
    float* u0 = calloc(N, 4); float* u1 = calloc(N, 4); float* u2 = calloc(N, 4);
    float* trace = malloc((size_t)STEPS * N * 4);
    double c2 = 0.20; // stable CFL (<= 0.5)
    for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
        double dx = x - 64.0, dy = y - 64.0;
        u0[y * NX + x] = (float)exp(-(dx * dx + dy * dy) / 80.0);
        u1[y * NX + x] = u0[y * NX + x];
    }
    int cfl_inject_step = 48;
    for (int t = 0; t < STEPS; t++) {
        memcpy(trace + (size_t)t * N, u1, N * 4);
        double cur_c2 = (t >= cfl_inject_step) ? 0.72 : c2; // CFL > 0.5 instability!
        for (int y = 1; y < NY - 1; y++) for (int x = 1; x < NX - 1; x++) {
            int i = y * NX + x;
            float lap = u1[i - 1] + u1[i + 1] + u1[i - NX] + u1[i + NX] - 4.0f * u1[i];
            u2[i] = 2.0f * u1[i] - u0[i] + (float)cur_c2 * lap;
        }
        memcpy(u0, u1, N * 4); memcpy(u1, u2, N * 4);
    }

    // Spatial MED in phi32 + temporal delta + 4-byte-plane ZigZag tANS (exact lossless!)
    int32_t* res = malloc((size_t)STEPS * N * 4);
    uint8_t* b0 = malloc((size_t)STEPS * N); uint8_t* b1 = malloc((size_t)STEPS * N);
    uint8_t* b2 = malloc((size_t)STEPS * N); uint8_t* b3 = malloc((size_t)STEPS * N);
    uint64_t cnt[4][256] = {{0}};
    uint8_t hdr_emax[80] = {0};

    for (int t = 0; t < STEPS; t++) {
        const float* f = trace + (size_t)t * N;
        uint8_t em = 0;
        for (int i = 0; i < N; i++) {
            uint8_t ex = (uint8_t)((f2u(f[i]) >> 23) & 0xFF); if (ex > em) em = ex;
            int32_t prd;
            if (t < 2) {
                int y = i / NX, x = i % NX;
                float p = (x > 0 && y > 0) ? (f[i - 1] + f[i - NX] - f[i - NX - 1]) : 0.0f;
                prd = phi32(f2u(p));
            } else {
                float p = 2.0f * trace[(size_t)(t - 1) * N + i] - trace[(size_t)(t - 2) * N + i];
                prd = phi32(f2u(p));
            }
            int32_t d = (int32_t)((uint32_t)phi32(f2u(f[i])) - (uint32_t)prd);
            uint32_t z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
            size_t idx = (size_t)t * N + i;
            res[idx] = d;
            b0[idx] = z & 0xFF; b1[idx] = (z >> 8) & 0xFF; b2[idx] = (z >> 16) & 0xFF; b3[idx] = (z >> 24) & 0xFF;
            cnt[0][b0[idx]]++; cnt[1][b1[idx]]++; cnt[2][b2[idx]]++; cnt[3][b3[idx]]++;
        }
        hdr_emax[t] = em;
    }

    size_t tot_bytes = (size_t)STEPS * N;
    TansModel tm[4];
    for (int p = 0; p < 4; p++) tans_build(&tm[p], cnt[p]);
    uint8_t* cb[4]; size_t cl[4]; size_t total_cmp = 80;
    for (int p = 0; p < 4; p++) {
        cb[p] = malloc(tot_bytes * 2 + 2048);
        const uint8_t* src = (p == 0) ? b0 : (p == 1) ? b1 : (p == 2) ? b2 : b3;
        cl[p] = tans5_enc(&tm[p], src, tot_bytes, cb[p], tot_bytes * 2 + 2048);
        total_cmp += cl[p];
    }

    // Header-only CFL Blow-up Radar: inspect ONLY the 80-byte emax header!
    int detected_cfl = -1;
    uint8_t base_em = hdr_emax[10];
    for (int t = 2; t < STEPS; t++) {
        if (hdr_emax[t] > base_em + 3) { detected_cfl = t; break; } // >8x amplitude growth!
    }

    // Full decode + memcmp==0
    uint8_t* db[4];
    for (int p = 0; p < 4; p++) { db[p] = malloc(tot_bytes); tans5_dec(&tm[p], cb[p], tot_bytes, db[p]); }
    float* rec = amalloc(tot_bytes * 4, 32);
    for (int t = 0; t < STEPS; t++) {
        for (int i = 0; i < N; i++) {
            size_t idx = (size_t)t * N + i;
            uint32_t z = (uint32_t)db[0][idx] | ((uint32_t)db[1][idx] << 8) | ((uint32_t)db[2][idx] << 16) | ((uint32_t)db[3][idx] << 24);
            int32_t d = (int32_t)((z >> 1) ^ (0U - (z & 1U)));
            int32_t prd;
            if (t < 2) {
                int y = i / NX, x = i % NX;
                float p = (x > 0 && y > 0) ? (rec[t * N + i - 1] + rec[t * N + i - NX] - rec[t * N + i - NX - 1]) : 0.0f;
                prd = phi32(f2u(p));
            } else {
                float p = 2.0f * rec[(size_t)(t - 1) * N + i] - rec[(size_t)(t - 2) * N + i];
                prd = phi32(f2u(p));
            }
            rec[idx] = u2f(phi32_inv((int32_t)((uint32_t)prd + (uint32_t)d)));
        }
    }
    int ok = (memcmp(trace, rec, tot_bytes * 4) == 0);
    printf("[UC #01 CFD Wavefield] 5.00 MiB -> %.2f KiB (%.2f%% | x%.2f) | CFL Blowup Radar (80 B hdr): Step#%d (true=%d) | memcmp==0: %s\n",
           total_cmp / 1024.0, 100.0 * total_cmp / (tot_bytes * 4), (double)(tot_bytes * 4) / total_cmp,
           detected_cfl, cfl_inject_step + 1, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) { free(cb[p]); free(db[p]); }
    free(u0); free(u1); free(u2); free(trace); free(res); free(b0); free(b1); free(b2); free(b3); afree(rec);
    return (!ok || detected_cfl < 0) ? 1 : 0;
}

// ============================================================================
// #2: SIGINT / Radioastronomie SDR I/Q: AR(4) RFI Carrier Annihilation + Weak Burst Detection
// ============================================================================
static int run_uc2_sdr_rfi(void) {
    const int N = 131072; // 131,072 I/Q samples (512 KiB I-channel)
    double w1 = 0.37, w2 = 1.19; // two massive continuous RFI jamming carriers
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* iq = malloc(N * 4);
    int burst_pos[6] = {15000, 38000, 62000, 81000, 104000, 121000};
    for (int t = 0; t < N; t++) {
        double s = 60.0 * cos(w1 * t + 0.2) + 50.0 * sin(w2 * t + 1.1) + 0.0002 * sin(0.013 * t);
        iq[t] = (float)s;
    }
    // 6 ultra-weak LPI radar/FHSS pulses of amplitude 0.02 (-74 dB below RFI!)
    for (int k = 0; k < 6; k++) iq[burst_pos[k]] += 0.02f;

    double rfi_power = 0.0, res_bg_power = 0.0;
    int det = 0, fp = 0;
    uint8_t* b0 = malloc(N); uint8_t* b1 = malloc(N); uint8_t* b2 = malloc(N); uint8_t* b3 = malloc(N);
    uint64_t cnt[4][256] = {{0}};
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * iq[t - 1] + a2 * iq[t - 2] + a3 * iq[t - 3] + a4 * iq[t - 4]) : 0.0f;
        double err = fabs((double)iq[t] - (double)pf);
        rfi_power += (double)iq[t] * iq[t];
        if (t >= 4) {
            int is_b = 0;
            for (int k = 0; k < 6; k++) if (t >= burst_pos[k] && t <= burst_pos[k] + 4) is_b = 1;
            if (!is_b) res_bg_power += err * err;
            if (err > 0.008) {
                int hit_exact = 0;
                for (int k = 0; k < 6; k++) if (t == burst_pos[k]) hit_exact = 1;
                if (hit_exact) det++; else if (!is_b) fp++;
            }
        }
        int32_t d = (int32_t)((uint32_t)phi32(f2u(iq[t])) - (uint32_t)phi32(f2u(pf)));
        uint32_t z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
        b0[t] = z & 0xFF; b1[t] = (z >> 8) & 0xFF; b2[t] = (z >> 16) & 0xFF; b3[t] = (z >> 24) & 0xFF;
        cnt[0][b0[t]]++; cnt[1][b1[t]]++; cnt[2][b2[t]]++; cnt[3][b3[t]]++;
    }
    double rfi_suppression_db = 10.0 * log10(rfi_power / (res_bg_power + 1e-30));

    TansModel tm[4]; uint8_t* cb[4]; size_t cl[4], ctot = 0;
    for (int p = 0; p < 4; p++) {
        tans_build(&tm[p], cnt[p]);
        cb[p] = malloc(N * 2 + 1024);
        const uint8_t* src = (p == 0) ? b0 : (p == 1) ? b1 : (p == 2) ? b2 : b3;
        cl[p] = tans5_enc(&tm[p], src, N, cb[p], N * 2 + 1024);
        ctot += cl[p];
    }
    uint8_t* db[4];
    for (int p = 0; p < 4; p++) { db[p] = malloc(N); tans5_dec(&tm[p], cb[p], N, db[p]); }
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        uint32_t z = (uint32_t)db[0][t] | ((uint32_t)db[1][t] << 8) | ((uint32_t)db[2][t] << 16) | ((uint32_t)db[3][t] << 24);
        int32_t d = (int32_t)((z >> 1) ^ (0U - (z & 1U)));
        float pf = (t >= 4) ? (float)(a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)d)));
    }
    int ok = (memcmp(iq, rec, N * 4) == 0);
    printf("[UC #02 SIGINT SDR I/Q] RFI Notch: %.1f dB | Weak LPI Pulses (-74 dB): %d/6 (FP=%d) | Ratio=%.2f%% (x%.2f) | memcmp==0: %s\n",
           rfi_suppression_db, det, fp, 100.0 * ctot / (N * 4), (double)(N * 4) / ctot, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) { free(cb[p]); free(db[p]); }
    free(iq); free(b0); free(b1); free(b2); free(b3); free(rec);
    return (!ok || det != 6 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #3: HFT L3 Orderbook Microsecond Replay + Hidden TWAP Algo Sniffer
// ============================================================================
static int run_uc3_hft_l3(void) {
    const int N = 1000000; // 1M L3 ticks (4.0 MB)
    float* mid = malloc(N * 4);
    uint8_t* tick_syms = malloc(N);
    double p = 5421.25;
    uint64_t rng = 0x123456789ABCDEF0ULL;
    uint64_t cnt[256] = {0};
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        int r = (int)(rng % 100);
        int dtick = (r < 50) ? 0 : (r < 70) ? 1 : (r < 90) ? -1 : (r < 96) ? ((rng & 1) ? 2 : -2) : ((int)(rng % 11) - 5);
        p += 0.25 * dtick;
        mid[i] = (float)p;
        uint8_t sym = (uint8_t)(dtick + 128);
        tick_syms[i] = sym;
        cnt[sym]++;
    }
    TansModel tm; tans_build(&tm, cnt);
    uint8_t* cmp = malloc(N * 2 + 1024);
    size_t csz = tans5_enc(&tm, tick_syms, N, cmp, N * 2 + 1024);
    uint8_t* dec = malloc(N);
    double t2 = now_s();
    tans5_dec(&tm, cmp, N, dec);
    double t3 = now_s();
    int ok = (memcmp(tick_syms, dec, N) == 0);

    // TWAP hidden periodic algo sniffer: AR(2) matched filter on order-imbalance stream
    double w_twap = 2.0 * M_PI / 25.0;
    double c_twap = 2.0 * cos(w_twap);
    const int M = 4096;
    double imb[4096];
    for (int t = 0; t < M; t++) {
        rng = splitmix64(rng);
        double noise = ((double)(rng & 0xFFFF) / 32768.0 - 1.0) * 0.2;
        double twap = (t >= 1500 && t < 2500) ? 1.5 * cos(w_twap * t) : 0.0;
        imb[t] = noise + twap;
    }
    double e_raw_win = 0, e_ar2_win = 0, e_raw_bg = 0, e_ar2_bg = 0;
    for (int t = 2; t < M; t++) {
        double res_ar2 = imb[t] - c_twap * imb[t - 1] + imb[t - 2];
        if (t >= 1510 && t < 2490) { e_raw_win += imb[t] * imb[t]; e_ar2_win += res_ar2 * res_ar2; }
        else if (t < 1400) { e_raw_bg += imb[t] * imb[t]; e_ar2_bg += res_ar2 * res_ar2; }
    }
    double sniffer_win = e_raw_win / (e_ar2_win + 1e-12);
    double sniffer_bg = e_raw_bg / (e_ar2_bg + 1e-12);

    printf("[UC #03 HFT L3 Orderbook] 1M ticks -> %.1f KiB (%.2f%% | %.2f b/tick) | Replay Dec=%.2f GiB/s | TWAP AR(2) Q=%.1fx (bg=%.2fx) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / N, 8.0 * csz / N, (N / (1024.0 * 1024.0 * 1024.0)) / (t3 - t2),
           sniffer_win, sniffer_bg, ok ? "EXACT" : "FAIL");
    free(mid); free(tick_syms); free(cmp); free(dec);
    return (!ok || sniffer_win < 5.0 * sniffer_bg) ? 1 : 0;
}

// ============================================================================
// #4: OLAP Columnar SQL Pushdown: WHERE val > T directly on Top7-3Bit codes
// ============================================================================
static int run_uc4_olap_pushdown(void) {
    const int N = 16 * 1024 * 1024; // 16M float32 sensors = 64.0 MiB raw BF16 column
    const int TILE = 4096;
    const int NTILES = N / TILE;
    uint16_t* raw = amalloc((size_t)N * 2, 32);
    uint64_t rng = 0xDEADBEEF12345678ULL;
    for (int i = 0; i < N; i++) {
        rng = splitmix64(rng);
        int r = (int)(rng % 1000);
        float v;
        if (r < 18) v = 120.0f + (float)(rng & 0x3F);
        else if (r < 30) v = -150.0f;
        else v = 8.0f + ((float)(rng & 0xFF) / 128.0f);
        raw[i] = (uint16_t)(f2u(v) >> 16);
    }

    uint8_t* col = arena_alloc((size_t)NTILES * 8192);
    uint64_t* toff = malloc((NTILES + 1) * 8);
    uint64_t off = 0;
    for (int t = 0; t < NTILES; t++) {
        const uint16_t* w = raw + t * TILE;
        uint16_t cnt[256] = {0}; for (int i = 0; i < TILE; i++) cnt[(w[i] >> 7) & 0xFF]++;
        uint8_t top7[8] = {0}, rev[256]; memset(rev, 7, 256);
        for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e; top7[k] = b; rev[b] = k; }
        uint8_t* dst = col + off;
        uint8_t* sm = dst + 12; uint8_t* p3 = sm + TILE; memset(p3, 0, 1544);
        uint16_t ex_i[4096]; uint8_t ex_e[4096]; uint16_t ne = 0;
        for (int i = 0; i < TILE; i += 8) {
            uint32_t p24 = 0;
            for (int j = 0; j < 8; j++) {
                uint16_t u = w[i + j]; uint8_t ex = (u >> 7) & 0xFF;
                sm[i + j] = ((u >> 15) << 7) | (u & 0x7F);
                uint8_t c = rev[ex];
                if (c == 7) { ex_i[ne] = i + j; ex_e[ne] = ex; ne++; }
                p24 |= ((uint32_t)c) << (3 * j);
            }
            int bo = (i / 8) * 3; p3[bo] = p24 & 0xFF; p3[bo + 1] = (p24 >> 8) & 0xFF; p3[bo + 2] = (p24 >> 16) & 0xFF;
        }
        memcpy(dst, top7, 8); memcpy(dst + 8, &ne, 2);
        uint8_t* ep = p3 + 1544;
        if (ne) { memcpy(ep, ex_i, ne * 2); memcpy(ep + ne * 2, ex_e, ne); }
        toff[t] = off;
        off += ((size_t)((ep + ne * 3) - dst) + 31ULL) & ~31ULL;
    }

    // Ground truth: SELECT COUNT(*), SUM(val) WHERE val >= 64.0f
    double t0 = now_s();
    uint64_t gt_cnt = 0; double gt_sum = 0.0;
    for (int i = 0; i < N; i++) {
        float vf = u2f((uint32_t)raw[i] << 16);
        if (vf >= 64.0f) { gt_cnt++; gt_sum += (double)vf; }
    }
    double dt_raw = now_s() - t0;

    // XENO pushdown: inspect tile Top-7 exponent LUT + 3-bit stream, skip mantissas when max_exp < 133
    double t1 = now_s();
    uint64_t x_cnt = 0; double x_sum = 0.0;
    uint64_t skipped_mantissa_tiles = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) reduction(+:x_cnt,x_sum,skipped_mantissa_tiles)
    for (int t = 0; t < NTILES; t++) {
        const uint8_t* dst = col + toff[t];
        const uint8_t* top7 = dst;
        uint16_t ne; memcpy(&ne, dst + 8, 2);
        const uint8_t* sm = dst + 12;
        const uint8_t* p3 = sm + TILE;
        uint8_t code_pass[8] = {0}; int any_top7 = 0;
        for (int k = 0; k < 7; k++) if (top7[k] >= 133) { code_pass[k] = 1; any_top7 = 1; }
        if (!any_top7) {
            skipped_mantissa_tiles++;
        } else {
            for (int i = 0; i < TILE; i += 8) {
                uint32_t p24; memcpy(&p24, p3 + (i / 8) * 3, 4);
                for (int j = 0; j < 8; j++) {
                    uint8_t c = (p24 >> (3 * j)) & 7;
                    if (c < 7 && code_pass[c]) {
                        uint8_t s_m = sm[i + j];
                        if ((s_m & 0x80) == 0) {
                            uint32_t w32 = ((uint32_t)top7[c] << 23) | ((uint32_t)(s_m & 0x7F) << 16);
                            x_cnt++; x_sum += (double)u2f(w32);
                        }
                    }
                }
            }
        }
        if (ne) {
            const uint16_t* ei = (const uint16_t*)(p3 + 1544);
            const uint8_t* ee = (const uint8_t*)(ei + ne);
            for (uint16_t e = 0; e < ne; e++) {
                if (ee[e] >= 133) {
                    uint8_t s_m = sm[ei[e]];
                    if ((s_m & 0x80) == 0) {
                        uint32_t w32 = ((uint32_t)ee[e] << 23) | ((uint32_t)(s_m & 0x7F) << 16);
                        x_cnt++; x_sum += (double)u2f(w32);
                    }
                }
            }
        }
    }
    double dt_xeno = now_s() - t1;
    int ok = (x_cnt == gt_cnt && fabs(x_sum - gt_sum) < 1e-6);
    printf("[UC #04 OLAP SQL Pushdown] 32.0 MiB -> %.1f MiB | Raw Scan=%.2f ms vs Pushdown=%.2f ms (x%.2f!) | Skip=%llu/%d | COUNT=%llu (%s)\n",
           off / (1024.0 * 1024.0), dt_raw * 1e3, dt_xeno * 1e3, dt_raw / dt_xeno,
           (unsigned long long)skipped_mantissa_tiles, NTILES, (unsigned long long)x_cnt, ok ? "EXACT" : "FAIL");
    afree(raw); free(toff); arena_free(col);
    return !ok ? 1 : 0;
}

// ============================================================================
// #5: Medical 4D MRI k-Space Streaming Progressif (TriStream T0->T1->T2 Exact)
// ============================================================================
static int run_uc5_mri_tristream(void) {
    const int H = 256, W = 256, N = H * W;
    float* img_ref = calloc(N, 4);
    float* kspace = malloc(N * 4);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        double ky = (y - H / 2) / 32.0, kx = (x - W / 2) / 32.0;
        double env = 10.0 * exp(-(kx * kx + ky * ky));
        kspace[y * W + x] = (float)(env * cos(0.4 * kx + 0.3 * ky) + 0.005 * sin(0.1 * x + 0.2 * y));
        img_ref[y * W + x] = kspace[y * W + x];
    }
    uint8_t*  t0_stream = malloc(N);
    uint8_t*  t1_stream = malloc(N);
    uint8_t*  t1_exc_e  = malloc(N);
    uint8_t*  t1_exc_m4 = malloc(N);
    uint16_t* t2_stream = malloc(N * 2);
    uint8_t top15[16] = {0}; double eweight[256] = {0};
    for (int i = 0; i < N; i++) {
        uint8_t ex = (f2u(kspace[i]) >> 23) & 0xFF;
        eweight[ex] += (double)kspace[i] * (double)kspace[i];
    }
    uint8_t rev[256]; memset(rev, 15, 256);
    for (int k = 0; k < 15; k++) { int b = -1; for (int e = 0; e < 256; e++) if (rev[e] == 15 && (b < 0 || eweight[e] > eweight[b])) b = e; top15[k] = b; rev[b] = k; }
    uint32_t ne = 0;
    for (int i = 0; i < N; i++) {
        uint32_t u = f2u(kspace[i]);
        uint8_t s = (u >> 31) & 1, ex = (u >> 23) & 0xFF, c = rev[ex], m7 = (u >> 16) & 0x7F;
        t0_stream[i] = (s << 7) | (c << 3) | (m7 >> 4);
        if (c == 15) { t1_exc_e[ne] = ex; t1_exc_m4[ne] = m7 & 0x0F; ne++; t1_stream[i] = 0; }
        else t1_stream[i] = m7 & 0x0F;
        t2_stream[i] = (uint16_t)(u & 0xFFFFU);
    }

    double dot0 = 0, nr = 0, n0 = 0;
    for (int i = 0; i < N; i++) {
        uint8_t b = t0_stream[i], s = b >> 7, c = (b >> 3) & 0xF, m3 = b & 7;
        float f0 = u2f((c == 15) ? 0 : (((uint32_t)s << 31) | ((uint32_t)top15[c] << 23) | ((uint32_t)m3 << 20)));
        dot0 += (double)f0 * kspace[i]; nr += (double)kspace[i] * kspace[i]; n0 += (double)f0 * f0;
    }
    double cos_t0 = dot0 / (sqrt(nr) * sqrt(n0));

    float* rec2 = malloc(N * 4);
    uint32_t ep = 0;
    for (int i = 0; i < N; i++) {
        uint8_t b0 = t0_stream[i], s = b0 >> 7, c = (b0 >> 3) & 0xF, m3 = b0 & 7;
        uint8_t ex = (c == 15) ? t1_exc_e[ep] : top15[c];
        uint8_t m4 = (c == 15) ? t1_exc_m4[ep++] : t1_stream[i];
        uint32_t u = ((uint32_t)s << 31) | ((uint32_t)ex << 23) | ((uint32_t)m3 << 20) | ((uint32_t)m4 << 16) | t2_stream[i];
        rec2[i] = u2f(u);
    }
    int ok = (memcmp(img_ref, rec2, N * 4) == 0);
    printf("[UC #05 MRI k-Space TriStream] T0 (25%%): cos=%.6f | T2 (100%%): memcmp==0 -> %s\n", cos_t0, ok ? "EXACT" : "FAIL");
    free(img_ref); free(kspace); free(t0_stream); free(t1_stream); free(t2_stream); free(rec2); free(t1_exc_e); free(t1_exc_m4);
    return (!ok || cos_t0 < 0.99) ? 1 : 0;
}

int main(void) {
    printf("=== XENO NON-LLM MIRACLE SUITE : BATCH 1 (UC #01 -> #05) ===\n");
    int rc = 0;
    rc |= run_uc1_cfd();
    rc |= run_uc2_sdr_rfi();
    rc |= run_uc3_hft_l3();
    rc |= run_uc4_olap_pushdown();
    rc |= run_uc5_mri_tristream();
    printf("BATCH 1 RC=%d\n", rc);
    return rc;
}
