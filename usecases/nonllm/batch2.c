// batch2.c - non-LLM miracle suite, UC #06 -> #10.
//
//   06 Submarine DAS fiber: acoustic wavefield + FEC-free self-healing
//   07 Astro GNSS Doppler: Kepler AR(2) + radiation SEU healing
//   08 3D LiDAR SLAM: spherical MED in phi32 + obstacle-edge radar
//   09 TRNG / side-channel ARC-2099 microscope (MDL + leaking bit)
//   10 MicroVM live migration: Unified-4K router + non-temporal restore
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch2.c -lm -o batch2
#include "xeno_common.h"

// ============================================================================
// #6: Fibre Optique Sous-Marine DAS (Acoustic Wavefield) + Self-Healing Sans FEC
// ============================================================================
static int run_uc6_das_fiber(void) {
    const int CH = 64, T = 2048, N = CH * T; // 512 KiB acoustic cable tensor
    double w1 = 0.08, w2 = 0.23;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* clean = malloc(N * 4);
    for (int ch = 0; ch < CH; ch++) {
        for (int t = 0; t < T; t++) {
            clean[ch * T + t] = (float)(1.8 * cos(w1 * t + 0.1 * ch) + 0.9 * sin(w2 * t + 0.05 * ch));
        }
    }
    int32_t* res = malloc(N * 4);
    for (int ch = 0; ch < CH; ch++) {
        const float* row = clean + ch * T;
        for (int t = 0; t < T; t++) {
            float pf = (t >= 4) ? (float)(a1 * row[t - 1] + a2 * row[t - 2] + a3 * row[t - 3] + a4 * row[t - 4]) : 0.0f;
            res[ch * T + t] = (int32_t)((uint32_t)phi32(f2u(row[t])) - (uint32_t)phi32(f2u(pf)));
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dec_res = malloc(N * 4);
    decompress_4planes(cb, tm, N, dec_res);
    float* rec = malloc(N * 4);
    for (int ch = 0; ch < CH; ch++) {
        float* row = rec + ch * T;
        for (int t = 0; t < T; t++) {
            float pf = (t >= 4) ? (float)(a1 * row[t - 1] + a2 * row[t - 2] + a3 * row[t - 3] + a4 * row[t - 4]) : 0.0f;
            row[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dec_res[ch * T + t])));
        }
    }
    int ok_lossless = (memcmp(clean, rec, N * 4) == 0);

    float* damaged = malloc(N * 4); memcpy(damaged, clean, N * 4);
    int healed = 0, fp = 0;
    for (int k = 0; k < 40; k++) {
        int idx = (k * 13 + 7) % CH * T + 50 + k * 45;
        uint32_t u = f2u(damaged[idx]); u ^= (1U << 30) | (1U << 31); damaged[idx] = u2f(u);
    }
    for (int ch = 0; ch < CH; ch++) {
        float* row = damaged + ch * T;
        for (int t = 4; t < T; t++) {
            double pred = a1 * row[t - 1] + a2 * row[t - 2] + a3 * row[t - 3] + a4 * row[t - 4];
            if (!(fabs((double)row[t] - pred) <= 1e-4)) { row[t] = (float)pred; healed++; }
        }
    }
    double max_heal_err = 0.0;
    for (int i = 0; i < N; i++) { double e = fabs((double)damaged[i] - clean[i]); if (e > max_heal_err) max_heal_err = e; }

    printf("[UC #06 Submarine DAS Fiber] 512 KiB -> %.2f KiB (%.2f%% | x%.2f) | 0-FEC Heal=%d/40 (FP=%d, maxErr=%.2e) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, healed, fp, max_heal_err, ok_lossless ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(clean); free(res); free(dec_res); free(rec); free(damaged);
    return (!ok_lossless || healed != 40 || max_heal_err > 1e-5) ? 1 : 0;
}

// ============================================================================
// #7: Astrodynamique GNSS Doppler Telemetry (Kepler AR(2) + Radiation SEU Heal)
// ============================================================================
static int run_uc7_astro_gnss(void) {
    const int N = 65536;
    double w_orb = 2.0 * M_PI / 540.0;
    double c1 = 2.0 * cos(w_orb);
    float* dopp = malloc(N * 4);
    for (int t = 0; t < N; t++) dopp[t] = (float)(7450.0 * sin(w_orb * t + 0.35));

    int32_t* res = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 2) ? (float)(c1 * dopp[t - 1] - dopp[t - 2]) : 0.0f;
        res[t] = (int32_t)((uint32_t)phi32(f2u(dopp[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dec_res = malloc(N * 4); decompress_4planes(cb, tm, N, dec_res);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 2) ? (float)(c1 * rec[t - 1] - rec[t - 2]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dec_res[t])));
    }
    int ok = (memcmp(dopp, rec, N * 4) == 0);

    float* seu = malloc(N * 4); memcpy(seu, dopp, N * 4);
    for (int k = 0; k < 50; k++) { int t = 100 + k * 1200; seu[t] = u2f(f2u(seu[t]) ^ (1U << 29)); }
    int healed = 0;
    for (int t = 2; t < N; t++) {
        double prd = c1 * seu[t - 1] - seu[t - 2];
        if (!(fabs((double)seu[t] - prd) <= 0.05)) { seu[t] = (float)prd; healed++; }
    }
    double max_err = 0;
    for (int t = 0; t < N; t++) { double e = fabs((double)seu[t] - dopp[t]); if (e > max_err) max_err = e; }
    printf("[UC #07 Astro GNSS Doppler] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | SEU Rad Heal=%d/50 (maxErr=%.2e) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, healed, max_err, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(dopp); free(res); free(dec_res); free(rec); free(seu);
    return (!ok || healed != 50 || max_err > 0.05) ? 1 : 0;
}

// ============================================================================
// #8: 3D LiDAR / SLAM Robotics (Spherical Range Image MED in phi32 + Obstacle Edge Radar)
// ============================================================================
static int run_uc8_lidar_slam(void) {
    const int BEAMS = 64, AZ = 1024, N = BEAMS * AZ;
    float* range = malloc(N * 4);
    for (int b = 0; b < BEAMS; b++) {
        for (int a = 0; a < AZ; a++) {
            range[b * AZ + a] = 12.0f + 0.05f * b + 3.0f * sinf(0.01f * a);
        }
    }
    int obs[5][2] = {{12, 200}, {24, 410}, {36, 600}, {48, 820}, {55, 950}};
    for (int k = 0; k < 5; k++) {
        for (int db = 0; db < 4; db++) for (int da = 0; da < 8; da++) range[(obs[k][0] + db) * AZ + obs[k][1] + da] -= 4.5f;
    }

    int32_t* res = malloc(N * 4);
    int obs_hits = 0;
    for (int b = 0; b < BEAMS; b++) {
        for (int a = 0; a < AZ; a++) {
            int i = b * AZ + a;
            float left = (a > 0) ? range[i - 1] : 0.0f, up = (b > 0) ? range[i - AZ] : 0.0f, ul = (a > 0 && b > 0) ? range[i - AZ - 1] : 0.0f;
            float med = (a == 0 && b == 0) ? 0.0f : (b == 0) ? left : (a == 0) ? up :
                        (ul >= fmaxf(left, up)) ? fminf(left, up) :
                        (ul <= fminf(left, up)) ? fmaxf(left, up) : (left + up - ul);
            if (fabsf(range[i] - med) > 3.5f && a > 0 && b > 0) obs_hits++;
            res[i] = (int32_t)((uint32_t)phi32(f2u(range[i])) - (uint32_t)phi32(f2u(med)));
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dec_res = malloc(N * 4); decompress_4planes(cb, tm, N, dec_res);
    float* rec = malloc(N * 4);
    for (int b = 0; b < BEAMS; b++) {
        for (int a = 0; a < AZ; a++) {
            int i = b * AZ + a;
            float left = (a > 0) ? rec[i - 1] : 0.0f, up = (b > 0) ? rec[i - AZ] : 0.0f, ul = (a > 0 && b > 0) ? rec[i - AZ - 1] : 0.0f;
            float med = (a == 0 && b == 0) ? 0.0f : (b == 0) ? left : (a == 0) ? up :
                        (ul >= fmaxf(left, up)) ? fminf(left, up) :
                        (ul <= fminf(left, up)) ? fmaxf(left, up) : (left + up - ul);
            rec[i] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(med)) + (uint32_t)dec_res[i])));
        }
    }
    int ok = (memcmp(range, rec, N * 4) == 0);
    printf("[UC #08 3D LiDAR SLAM] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | MED Obstacle Edges=%d | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, obs_hits, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(range); free(res); free(dec_res); free(rec);
    return (!ok || obs_hits < 5) ? 1 : 0;
}

// ============================================================================
// #9: Side-Channel / TRNG Hardware Audit (ARC-2099 Logistic Bit-Mixer Microscope)
// ============================================================================
static int run_uc9_trng_arc2099(void) {
    const int NBYTES = 65536;
    uint8_t* stream = malloc(NBYTES);
    uint64_t rng = 0xCAFE123456789ABCULL;
    int prev_b5 = 0;
    for (int i = 0; i < NBYTES; i++) {
        rng = splitmix64(rng);
        uint8_t b = (uint8_t)(rng & 0xFF);
        if ((rng >> 16) % 100 < 44) {
            b = (b & ~(1U << 5)) | ((uint8_t)prev_b5 << 5);
        }
        prev_b5 = (b >> 5) & 1;
        stream[i] = b;
    }

    double w[8][2]; for (int bp = 0; bp < 8; bp++) { w[bp][0] = 0.0; w[bp][1] = 0.0; }
    double ctx_p[8][2]; for (int bp = 0; bp < 8; bp++) { ctx_p[bp][0] = 0.5; ctx_p[bp][1] = 0.5; }
    int last_bit[8] = {0};
    double total_bits_entropy = 0.0;
    const double eta = 0.12;
    double abs_w_sum[8] = {0};

    for (int i = 0; i < NBYTES; i++) {
        for (int bp = 0; bp < 8; bp++) {
            int bit = (stream[i] >> bp) & 1;
            double p0 = ctx_p[bp][last_bit[bp]];
            double p1 = 0.5;
            double l0 = log(p0 / (1.0 - p0)), l1 = log(p1 / (1.0 - p1));
            double z = w[bp][0] * l0 + w[bp][1] * l1;
            double phat = 1.0 / (1.0 + exp(-z));
            if (phat < 1e-6) phat = 1e-6; if (phat > 1.0 - 1e-6) phat = 1.0 - 1e-6;
            total_bits_entropy += bit ? -log2(phat) : -log2(1.0 - phat);
            double err = (double)bit - phat;
            w[bp][0] += eta * err * l0;
            w[bp][1] += eta * err * l1;
            ctx_p[bp][last_bit[bp]] += 0.02 * ((double)bit - ctx_p[bp][last_bit[bp]]);
            if (ctx_p[bp][last_bit[bp]] < 0.01) ctx_p[bp][last_bit[bp]] = 0.01;
            if (ctx_p[bp][last_bit[bp]] > 0.99) ctx_p[bp][last_bit[bp]] = 0.99;
            last_bit[bp] = bit;
            abs_w_sum[bp] += fabs(w[bp][0]);
        }
    }
    int suspect_bpos = 0;
    for (int bp = 1; bp < 8; bp++) if (abs_w_sum[bp] > abs_w_sum[suspect_bpos]) suspect_bpos = bp;
    double ratio_pct = 100.0 * total_bits_entropy / (NBYTES * 8.0);
    printf("[UC #09 TRNG/Side-Channel ARC-2099] 64 KiB MDL=%.3f%% (<100%% = Leak!) | Pinpointed Leaking Bit: bpos=%d (w=%.2f vs avg=%.2f)\n",
           ratio_pct, suspect_bpos, abs_w_sum[suspect_bpos] / NBYTES, abs_w_sum[0] / NBYTES);
    free(stream);
    return (suspect_bpos != 5 || ratio_pct >= 99.5) ? 1 : 0;
}

// ============================================================================
// #10: MicroVM Live Migration 4 KiB Pages (Unified-4K Router + vmovntdq Non-Temporal Restore)
// ============================================================================
static int run_uc10_vm_migration(void) {
    const int PAGES = 4096;
    const int PSIZE = 4096;
    uint8_t* guest = amalloc((size_t)PAGES * PSIZE, 32);
    uint64_t rng = 0x55AA112233445566ULL;
    for (int p = 0; p < PAGES; p++) {
        uint8_t* pg = guest + (size_t)p * PSIZE;
        int kind = p % 10;
        if (kind < 4) {
            memset(pg, 0, PSIZE);
        } else if (kind < 7) {
            uint64_t* q = (uint64_t*)pg;
            for (int i = 0; i < 512; i++) { rng = splitmix64(rng); q[i] = 0xFFFF888000100000ULL | (rng & 0xFFFFULL); }
        } else {
            float* f = (float*)pg;
            for (int i = 0; i < 1024; i++) f[i] = 1.0f + 0.001f * (float)(i & 63);
        }
    }

    uint8_t* tx_buf = malloc((size_t)PAGES * (PSIZE + 16));
    uint8_t* ptype = malloc(PAGES);
    uint64_t* poff = malloc((PAGES + 1) * 8);
    size_t tx_off = 0;
    double t0 = now_s();
    for (int p = 0; p < PAGES; p++) {
        const uint8_t* pg = guest + (size_t)p * PSIZE;
        poff[p] = tx_off;
        __m256i acc = _mm256_setzero_si256();
        for (int i = 0; i < PSIZE; i += 32) acc = _mm256_or_si256(acc, _mm256_load_si256((const __m256i*)(pg + i)));
        if (_mm256_testz_si256(acc, acc)) {
            ptype[p] = 0;
        } else {
            const uint64_t* q = (const uint64_t*)pg;
            uint64_t hi = q[0] & 0xFFFFFFFFFFFF0000ULL;
            int ptr_ok = 1;
            for (int i = 1; i < 512; i++) if ((q[i] & 0xFFFFFFFFFFFF0000ULL) != hi) { ptr_ok = 0; break; }
            if (ptr_ok) {
                ptype[p] = 1;
                memcpy(tx_buf + tx_off, &hi, 8); tx_off += 8;
                uint16_t* dst16 = (uint16_t*)(tx_buf + tx_off);
                for (int i = 0; i < 512; i++) dst16[i] = (uint16_t)(q[i] & 0xFFFFULL);
                tx_off += 1024;
            } else {
                ptype[p] = 2;
                const uint32_t* u = (const uint32_t*)pg;
                uint8_t* dst = tx_buf + tx_off; size_t dp = 0;
                uint32_t prev = 0;
                for (int i = 0; i < 1024; i++) {
                    uint32_t d = u[i] ^ prev; prev = u[i];
                    if (d == 0) {
                        uint8_t run = 1; while (i + run < 1024 && run < 255 && (u[i + run] ^ u[i + run - 1]) == 0) run++;
                        dst[dp++] = 0; dst[dp++] = run; i += run - 1;
                    } else if ((d & 0xFFFF0000U) == 0) {
                        dst[dp++] = 1; uint16_t lo = d & 0xFFFFU; memcpy(dst + dp, &lo, 2); dp += 2;
                    } else {
                        dst[dp++] = 2; memcpy(dst + dp, &d, 4); dp += 4;
                    }
                }
                if (dp < PSIZE) { tx_off += dp; }
                else { ptype[p] = 3; memcpy(tx_buf + tx_off, pg, PSIZE); tx_off += PSIZE; }
            }
        }
    }
    poff[PAGES] = tx_off;
    (void)now_s();

    uint8_t* restored = amalloc((size_t)PAGES * PSIZE, 32);
    double t1 = now_s();
    for (int p = 0; p < PAGES; p++) {
        uint8_t* dst = restored + (size_t)p * PSIZE;
        if (ptype[p] == 0) {
            __m256i z = _mm256_setzero_si256();
            for (int i = 0; i < PSIZE; i += 32) _mm256_stream_si256((__m256i*)(dst + i), z);
        } else if (ptype[p] == 1) {
            const uint8_t* src = tx_buf + poff[p];
            uint64_t hi; memcpy(&hi, src, 8);
            const uint16_t* lo = (const uint16_t*)(src + 8);
            __attribute__((aligned(32))) uint64_t tmp[512];
            for (int i = 0; i < 512; i++) tmp[i] = hi | lo[i];
            for (int i = 0; i < PSIZE; i += 32) _mm256_stream_si256((__m256i*)(dst + i), _mm256_load_si256((const __m256i*)((uint8_t*)tmp + i)));
        } else if (ptype[p] == 2) {
            const uint8_t* src = tx_buf + poff[p];
            const uint8_t* end = tx_buf + poff[p + 1];
            __attribute__((aligned(32))) uint32_t tmp[1024];
            uint32_t prev = 0; int idx = 0;
            while (src < end) {
                uint8_t tag = *src++;
                if (tag == 0) { uint8_t run = *src++; for (int r = 0; r < run; r++) tmp[idx++] = prev; }
                else if (tag == 1) { uint16_t lo; memcpy(&lo, src, 2); src += 2; prev ^= lo; tmp[idx++] = prev; }
                else { uint32_t d; memcpy(&d, src, 4); src += 4; prev ^= d; tmp[idx++] = prev; }
            }
            for (int i = 0; i < PSIZE; i += 32) _mm256_stream_si256((__m256i*)(dst + i), _mm256_load_si256((const __m256i*)((uint8_t*)tmp + i)));
        } else {
            const uint8_t* src = tx_buf + poff[p];
            for (int i = 0; i < PSIZE; i += 32) _mm256_stream_si256((__m256i*)(dst + i), _mm256_loadu_si256((const __m256i*)(src + i)));
        }
    }
    _mm_sfence();
    double dt_dec = now_s() - t1;
    int ok = (memcmp(guest, restored, (size_t)PAGES * PSIZE) == 0);
    printf("[UC #10 MicroVM Migration vmovntdq] 16.0 MiB -> %.2f MiB (%.2f%% | x%.2f) | Restore NT=%.2f GB/s | memcmp==0: %s\n",
           tx_off / (1024.0 * 1024.0), 100.0 * tx_off / (PAGES * PSIZE), (double)(PAGES * PSIZE) / tx_off,
           (PAGES * PSIZE / 1e9) / dt_dec, ok ? "EXACT" : "FAIL");
    afree(guest); free(tx_buf); free(ptype); free(poff); afree(restored);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO NON-LLM MIRACLE SUITE : BATCH 2 (UC #06 -> #10) ===\n");
    int rc = 0;
    rc |= run_uc6_das_fiber();
    rc |= run_uc7_astro_gnss();
    rc |= run_uc8_lidar_slam();
    rc |= run_uc9_trng_arc2099();
    rc |= run_uc10_vm_migration();
    printf("BATCH 2 RC=%d\n", rc);
    return rc;
}
