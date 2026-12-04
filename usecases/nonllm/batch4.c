// batch4.c - non-LLM miracle suite, UC #16 -> #20.
//
//   16 Game physics replay (inertial AR(2) + phi32)
//   17 Hyperspectral 224-band imager (inter-band AR(2) + anomaly detection)
//   18 Turbine bearing spall (-54 dB under 28 g vibration)
//   19 Calcium 2-photon neuroscience (AR(1) decay + spike extraction)
//   20 Real ELF OTA (BCJ x86_64 + coprime-tANS)
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp batch4.c -lm -o batch4
#include "xeno_common.h"

// ============================================================================
// #16: Moteur de Jeu / Physique Rigide Replay e-Sport
// ============================================================================
static int run_uc16_game_physics(void) {
    const int OBJS = 256, TICKS = 512, N = OBJS * TICKS;
    float* pos = malloc(N * 4);
    const float g_dt2 = -9.81f * (1.0f / 60.0f) * (1.0f / 60.0f);
    for (int o = 0; o < OBJS; o++) {
        float x = 10.0f + 0.5f * o, v = 1.2f + 0.01f * o;
        for (int t = 0; t < TICKS; t++) {
            pos[t * OBJS + o] = x;
            v += g_dt2; x += v;
            if (x < 0.0f) { x = 0.0f; v = -0.8f * v; }
        }
    }
    int32_t* res = malloc(N * 4);
    for (int t = 0; t < TICKS; t++) for (int o = 0; o < OBJS; o++) {
        float prd = (t >= 2) ? (2.0f * pos[(t - 1) * OBJS + o] - pos[(t - 2) * OBJS + o] + g_dt2) : (t == 1 ? pos[o] : 0.0f);
        res[t * OBJS + o] = (int32_t)((uint32_t)phi32(f2u(pos[t * OBJS + o])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < TICKS; t++) for (int o = 0; o < OBJS; o++) {
        float prd = (t >= 2) ? (2.0f * rec[(t - 1) * OBJS + o] - rec[(t - 2) * OBJS + o] + g_dt2) : (t == 1 ? rec[o] : 0.0f);
        rec[t * OBJS + o] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[t * OBJS + o])));
    }
    int ok = (memcmp(pos, rec, N * 4) == 0);
    printf("[UC #16 Game Physics Replay] 512 KiB -> %.2f KiB (%.2f%% | x%.2f) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(pos); free(res); free(dr); free(rec);
    return !ok ? 1 : 0;
}

// ============================================================================
// #17: Imagerie Hyperspectrale Satellite
// ============================================================================
static int run_uc17_hyperspectral(void) {
    const int PIX = 512, BANDS = 224, N = PIX * BANDS;
    float* cube = malloc(N * 4);
    for (int p = 0; p < PIX; p++) {
        double alb = 0.2 + 0.5 * ((p % 64) / 64.0);
        for (int b = 0; b < BANDS; b++) cube[p * BANDS + b] = (float)(alb * (1.0 + 0.3 * sin(0.04 * b) + 0.1 * cos(0.09 * b)));
    }
    int anom[3] = {77, 212, 401};
    for (int k = 0; k < 3; k++) cube[anom[k] * BANDS + 180] += 0.45f;

    int32_t* res = malloc(N * 4);
    int hits = 0, fp = 0;
    for (int p = 0; p < PIX; p++) for (int b = 0; b < BANDS; b++) {
        float prd = (b >= 2) ? (2.0f * cube[p * BANDS + b - 1] - cube[p * BANDS + b - 2]) : (b == 1 ? cube[p * BANDS] : 0.0f);
        double err = fabs((double)cube[p * BANDS + b] - prd);
        if (b >= 2 && err > 0.25) {
            if (b == 180 && (p == 77 || p == 212 || p == 401)) hits++;
            else if (b != 181 && b != 182) fp++;
        }
        res[p * BANDS + b] = (int32_t)((uint32_t)phi32(f2u(cube[p * BANDS + b])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int p = 0; p < PIX; p++) for (int b = 0; b < BANDS; b++) {
        float prd = (b >= 2) ? (2.0f * rec[p * BANDS + b - 1] - rec[p * BANDS + b - 2]) : (b == 1 ? rec[p * BANDS] : 0.0f);
        rec[p * BANDS + b] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[p * BANDS + b])));
    }
    int ok = (memcmp(cube, rec, N * 4) == 0);
    printf("[UC #17 Hyperspectral 224B] 448 KiB -> %.2f KiB (%.2f%% | x%.2f) | Thermal Hits=%d/3 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, hits, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(cube); free(res); free(dr); free(rec);
    return (!ok || hits != 3 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #18: Télémétrie Turbine / F1 Gearbox
// ============================================================================
static int run_uc18_turbine_spall(void) {
    const int N = 65536;
    double w1 = 2.0 * M_PI * 180.0 / 10000.0, w2 = 2.0 * M_PI * 1260.0 / 10000.0;
    double c1 = 2.0 * cos(w1), c2 = 2.0 * cos(w2);
    double a1 = c1 + c2, a2 = -(2.0 + c1 * c2), a3 = c1 + c2, a4 = -1.0;

    float* vib = malloc(N * 4);
    for (int t = 0; t < N; t++) vib[t] = (float)(20.0 * sin(w1 * t) + 8.0 * cos(w2 * t + 0.5));
    int spalls[10] = {5000, 11000, 17000, 23000, 29000, 35000, 41000, 47000, 53000, 59000};
    for (int k = 0; k < 10; k++) vib[spalls[k]] += 0.04f;

    int hits = 0, fp = 0;
    int32_t* res = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * vib[t - 1] + a2 * vib[t - 2] + a3 * vib[t - 3] + a4 * vib[t - 4]) : 0.0f;
        double err = fabs((double)vib[t] - pf);
        if (t >= 4 && err > 0.01) {
            int match = 0, nearby = 0;
            for (int k = 0; k < 10; k++) { if (t == spalls[k]) match = 1; if (t >= spalls[k] && t <= spalls[k] + 4) nearby = 1; }
            if (match) hits++; else if (!nearby) fp++;
        }
        res[t] = (int32_t)((uint32_t)phi32(f2u(vib[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t >= 4) ? (float)(a1 * rec[t - 1] + a2 * rec[t - 2] + a3 * rec[t - 3] + a4 * rec[t - 4]) : 0.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(vib, rec, N * 4) == 0);
    printf("[UC #18 Turbine Bearing] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | Spall Impacts (-54 dB)=%d/10 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, hits, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(vib); free(res); free(dr); free(rec);
    return (!ok || hits != 10 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #19: Neurosciences / Calcium 2-Photon Decay AR(1) + Spike Extraction
// ============================================================================
static int run_uc19_calcium_spikes(void) {
    const int N = 65536;
    const double gamma = exp(-1.0 / 30.0);
    float* ca = malloc(N * 4);
    int spikes[12] = {1200, 4800, 9100, 15000, 21000, 26500, 32000, 38400, 44000, 50100, 56000, 61200};
    double val = 100.0;
    for (int t = 0; t < N; t++) {
        double spk = 0.0;
        for (int k = 0; k < 12; k++) if (t == spikes[k]) spk = 45.0;
        val = 100.0 + gamma * (val - 100.0) + spk;
        ca[t] = (float)val;
    }
    int det = 0, fp = 0;
    int32_t* res = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t > 0) ? (float)(100.0 + gamma * ((double)ca[t - 1] - 100.0)) : 100.0f;
        if (t > 0 && ((double)ca[t] - pf) > 10.0) {
            int hit = 0; for (int k = 0; k < 12; k++) if (t == spikes[k]) hit = 1;
            if (hit) det++; else fp++;
        }
        res[t] = (int32_t)((uint32_t)phi32(f2u(ca[t])) - (uint32_t)phi32(f2u(pf)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int t = 0; t < N; t++) {
        float pf = (t > 0) ? (float)(100.0 + gamma * ((double)rec[t - 1] - 100.0)) : 100.0f;
        rec[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[t])));
    }
    int ok = (memcmp(ca, rec, N * 4) == 0);
    printf("[UC #19 Calcium 2-Photon] 256 KiB -> %.2f KiB (%.2f%% | x%.2f) | Spikes=%d/12 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, det, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(ca); free(res); free(dr); free(rec);
    return (!ok || det != 12 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #20: REAL ELF Binary Firmware OTA (BCJ x86_64 + Coprime-tANS)
// ============================================================================
static void bcj_x86_64(uint8_t* buf, size_t len, int encode) {
    if (len < 5) return;
    size_t i = 0;
    while (i + 5 <= len) {
        if (buf[i] == 0xE8 || buf[i] == 0xE9) {
            uint32_t val; memcpy(&val, buf + i + 1, 4);
            uint32_t nv = encode ? (val + (uint32_t)i + 5U) : (val - (uint32_t)i - 5U);
            memcpy(buf + i + 1, &nv, 4);
            i += 5;
        } else {
            i++;
        }
    }
}

static int run_uc20_real_elf_ota(void) {
    char path[1024];
#ifdef _WIN32
    if (!GetModuleFileNameA(NULL, path, sizeof(path))) return 1;
#else
    snprintf(path, sizeof(path), "%s", "/usr/bin/gcc");
    FILE* tf = fopen(path, "rb");
    if (!tf) snprintf(path, sizeof(path), "%s", "/bin/ls"); else fclose(tf);
#endif
    FILE* f = fopen(path, "rb");
    if (!f) { printf("[UC #20] Cannot open binary!\n"); return 1; }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t* raw = malloc(sz);
    if (fread(raw, 1, sz, f) != sz) { fclose(f); free(raw); return 1; }
    fclose(f);

    uint8_t* work = malloc(sz); memcpy(work, raw, sz);
    bcj_x86_64(work, sz, 1);

    const size_t CHUNK = 16384;
    size_t nblocks = (sz + CHUNK - 1) / CHUNK;
    uint8_t** blk_cmp = malloc(nblocks * sizeof(uint8_t*));
    size_t*   blk_len = malloc(nblocks * sizeof(size_t));
    TansModel* models = malloc(nblocks * sizeof(TansModel));
    size_t tot_cmp = 0;
    const uint32_t SECRET_KEY = 1397;

    for (size_t b = 0; b < nblocks; b++) {
        size_t off = b * CHUNK, bl = (off + CHUNK <= sz) ? CHUNK : (sz - off);
        uint64_t cnt[256] = {0};
        for (size_t i = 0; i < bl; i++) cnt[work[off + i]]++;
        tans_build_delta(&models[b], cnt, SECRET_KEY);
        size_t cap = bl * 2 + 2048;
        blk_cmp[b] = malloc(cap);
        blk_len[b] = tans5_enc(&models[b], work + off, bl, blk_cmp[b], cap);
        tot_cmp += blk_len[b];
    }

    // Exact key decrypt + inverse BCJ
    uint8_t* rec = malloc(sz);
    for (size_t b = 0; b < nblocks; b++) {
        size_t off = b * CHUNK, bl = (off + CHUNK <= sz) ? CHUNK : (sz - off);
        tans5_dec(&models[b], blk_cmp[b], bl, rec + off);
    }
    bcj_x86_64(rec, sz, 0);
    int ok = (memcmp(raw, rec, sz) == 0);

    // Wrong-key match percentage on block 0
    TansModel bad_m;
    uint64_t cnt0[256] = {0}; size_t bl0 = (CHUNK <= sz) ? CHUNK : sz;
    for (size_t i = 0; i < bl0; i++) cnt0[work[i]]++;
    tans_build_delta(&bad_m, cnt0, 1399);
    uint8_t* bd = malloc(bl0); tans5_dec(&bad_m, blk_cmp[0], bl0, bd);
    size_t bm = 0; for (size_t i = 0; i < bl0; i++) if (bd[i] == work[i]) bm++;
    double wrong_pct = 100.0 * bm / bl0;
    free(bd);

    const char* base = path;
    for (const char* q = path; *q; q++) if (*q == '/' || *q == '\\') base = q + 1;
    printf("[UC #20 Real ELF OTA (%s)] %.1f KiB -> %.1f KiB (%.2f%% | Key=1397) | WrongKey(1399)=%.1f%% match | memcmp==0: %s\n",
           base, sz / 1024.0, tot_cmp / 1024.0, 100.0 * tot_cmp / sz, wrong_pct, ok ? "EXACT" : "FAIL");
    for (size_t b = 0; b < nblocks; b++) free(blk_cmp[b]);
    free(blk_cmp); free(blk_len); free(models); free(raw); free(work); free(rec);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO NON-LLM MIRACLE SUITE : BATCH 4 (UC #16 -> #20) ===\n");
    int rc = 0;
    rc |= run_uc16_game_physics();
    rc |= run_uc17_hyperspectral();
    rc |= run_uc18_turbine_spall();
    rc |= run_uc19_calcium_spikes();
    rc |= run_uc20_real_elf_ota();
    printf("BATCH 4 RC=%d\n", rc);
    return rc;
}
