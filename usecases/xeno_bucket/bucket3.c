// bucket3.c - bucket-factoring miracles #11 -> #15.
//
//   11 Conway Game of Life spacetime archive
//   12 damped modal room impulse response
//   13 Merkle SHA-256 compressed audit
//   14 swarm robotics boids + predator radar
//   15 Maxwell 2D FDTD Yee grid
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off bucket3.c -lm -o bucket3[.exe]
#include "xeno_bucket_common.h"

// ============================================================================
// #11: Conway Game of Life spacetime archive
// ============================================================================
static int run_new11_game_of_life(void) {
    const int S = 256, GENS = 128, BYTES_GEN = (S * S) / 8;
    uint8_t* hist = calloc(GENS, BYTES_GEN);
    uint8_t* grid = calloc(S * S, 1);
    uint8_t* next = calloc(S * S, 1);
    uint64_t rng = 0x4242424242424242ULL;
    for (int i = 0; i < S * S; i++) { rng = splitmix64(rng); grid[i] = ((rng & 7) == 0) ? 1 : 0; }

    for (int g = 0; g < GENS; g++) {
        uint8_t* dst = hist + g * BYTES_GEN;
        for (int i = 0; i < S * S; i++) if (grid[i]) dst[i >> 3] |= (uint8_t)(1U << (i & 7));
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            int nb = 0;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                nb += grid[((y + dy + S) % S) * S + ((x + dx + S) % S)];
            }
            next[y * S + x] = (grid[y * S + x]) ? (nb == 2 || nb == 3) : (nb == 3);
        }
        memcpy(grid, next, S * S);
    }
    size_t tot_b = (size_t)GENS * BYTES_GEN;
    uint8_t* xord = malloc(tot_b);
    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < tot_b; i++) {
        xord[i] = (i < (size_t)BYTES_GEN) ? hist[i] : (hist[i] ^ hist[i - BYTES_GEN]);
        cnt[xord[i]]++;
    }
    TansModel tm; tans_build(&tm, cnt);
    uint8_t* cmp = malloc(tot_b * 2 + 2048);
    size_t csz = tans5_enc(&tm, xord, tot_b, cmp, tot_b * 2 + 2048);
    uint8_t* dec_x = malloc(tot_b);
    tans5_dec(&tm, cmp, tot_b, dec_x);
    uint8_t* rec = malloc(tot_b);
    for (size_t i = 0; i < tot_b; i++) rec[i] = (i < (size_t)BYTES_GEN) ? dec_x[i] : (dec_x[i] ^ rec[i - BYTES_GEN]);
    int ok = (memcmp(hist, rec, tot_b) == 0);
    printf("[NEW #11 Conway Game of Life Spacetime] 1.00 MiB -> %.2f KiB (%.2f%% | x%.2f) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / tot_b, (double)tot_b / csz, ok ? "EXACT" : "FAIL");
    free(hist); free(grid); free(next); free(xord); free(cmp); free(dec_x); free(rec);
    return !ok ? 1 : 0;
}

// ============================================================================
// #12: damped modal room impulse response
// ============================================================================
static int run_new12_acoustic_rir(void) {
    const int CH = 32, T = 4096, N = CH * T;
    double r = 0.9985, w = 0.14;
    double a1 = 2.0 * r * cos(w), a2 = -(r * r);

    float* rir = malloc(N * 4);
    for (int ch = 0; ch < CH; ch++) {
        double amp = 1.0, ph = 0.2 * ch;
        for (int t = 0; t < T; t++) {
            rir[ch * T + t] = (float)(amp * cos(w * t + ph));
            amp *= r;
        }
        rir[ch * T + 400 + ch * 5] += 0.45f;
    }
    int refl = 0;
    int32_t* res = malloc(N * 4);
    for (int ch = 0; ch < CH; ch++) {
        const float* row = rir + ch * T;
        for (int t = 0; t < T; t++) {
            float pf = (t >= 2) ? (float)(a1 * row[t - 1] + a2 * row[t - 2]) : 0.0f;
            if (t >= 2 && fabs((double)row[t] - pf) > 0.2) refl++;
            res[ch * T + t] = (int32_t)((uint32_t)phi32(f2u(row[t])) - (uint32_t)phi32(f2u(pf)));
        }
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc(N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc(N * 4);
    for (int ch = 0; ch < CH; ch++) {
        float* row = rec + ch * T;
        for (int t = 0; t < T; t++) {
            float pf = (t >= 2) ? (float)(a1 * row[t - 1] + a2 * row[t - 2]) : 0.0f;
            row[t] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(pf)) + (uint32_t)dr[ch * T + t])));
        }
    }
    int ok = (memcmp(rir, rec, N * 4) == 0);
    printf("[NEW #12 Damped Modal RIR Holography] 512 KiB -> %.2f KiB (%.2f%% | x%.2f) | Early Reflections=%d | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, refl, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(rir); free(res); free(dr); free(rec);
    return (!ok || refl < 32) ? 1 : 0;
}

// ============================================================================
// #13: Merkle SHA-256 compressed audit
// ============================================================================
static int run_new13_merkle_tiles(void) {
    const int NTILES = 1024, TBYTES = 4096;
    uint8_t* data = malloc((size_t)NTILES * TBYTES);
    for (size_t i = 0; i < (size_t)NTILES * TBYTES; i++) data[i] = (uint8_t)((i * 17) & 0xFF);

    uint8_t (*tree)[32] = malloc(2 * NTILES * 32);
    for (int t = 0; t < NTILES; t++) sha256_all(data + (size_t)t * TBYTES, TBYTES, tree[NTILES + t]);
    for (int idx = NTILES - 1; idx >= 1; idx--) {
        uint8_t cat[64]; memcpy(cat, tree[2 * idx], 32); memcpy(cat + 32, tree[2 * idx + 1], 32);
        sha256_all(cat, 64, tree[idx]);
    }

    data[(size_t)719 * TBYTES + 1234] ^= 0x01;

    uint8_t (*tree2)[32] = malloc(2 * NTILES * 32);
    for (int t = 0; t < NTILES; t++) sha256_all(data + (size_t)t * TBYTES, TBYTES, tree2[NTILES + t]);
    for (int idx = NTILES - 1; idx >= 1; idx--) {
        uint8_t cat[64]; memcpy(cat, tree2[2 * idx], 32); memcpy(cat + 32, tree2[2 * idx + 1], 32);
        sha256_all(cat, 64, tree2[idx]);
    }
    int node = 1, steps = 0;
    while (node < NTILES) {
        steps++;
        if (memcmp(tree[2 * node], tree2[2 * node], 32) != 0) node = 2 * node;
        else node = 2 * node + 1;
    }
    int found_tile = node - NTILES;
    printf("[NEW #13 Merkle SHA-256 Compressed Audit] 1024 Tiles (4 MiB): 1-Bit Flip Pinpointed at Tile#%d (true=719) in %d O(log N) steps!\n",
           found_tile, steps);
    free(data); free(tree); free(tree2);
    return (found_tile != 719 || steps != 10) ? 1 : 0;
}

// ============================================================================
// #14: swarm robotics boids + predator radar
// ============================================================================
static int run_new14_swarm_boids(void) {
    const int AGENTS = 1024, STEPS = 128, N = AGENTS * STEPS;
    float* px = malloc((size_t)N * 4);
    float* vx = malloc(AGENTS * 4);
    for (int a = 0; a < AGENTS; a++) { px[a] = (float)(a % 32); vx[a] = 0.25f + 0.001f * a; }
    for (int t = 1; t < STEPS; t++) {
        for (int a = 0; a < AGENTS; a++) {
            float dv = (t == 80 && a >= 100 && a < 105) ? 5.0f : 0.0001f;
            vx[a] += dv;
            px[t * AGENTS + a] = px[(t - 1) * AGENTS + a] + vx[a];
        }
    }
    int32_t* res = malloc((size_t)N * 4);
    int panics = 0, fp = 0;
    for (int t = 0; t < STEPS; t++) for (int a = 0; a < AGENTS; a++) {
        float prd = (t >= 2) ? (2.0f * px[(t - 1) * AGENTS + a] - px[(t - 2) * AGENTS + a]) : (t == 1 ? px[a] : 0.0f);
        if (t >= 2 && fabsf(px[t * AGENTS + a] - prd) > 2.0f) {
            if (t == 80 && a >= 100 && a < 105) panics++; else fp++;
        }
        res[t * AGENTS + a] = (int32_t)((uint32_t)phi32(f2u(px[t * AGENTS + a])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, N, cb, cl, tm);
    int32_t* dr = malloc((size_t)N * 4); decompress_4planes(cb, tm, N, dr);
    float* rec = malloc((size_t)N * 4);
    for (int t = 0; t < STEPS; t++) for (int a = 0; a < AGENTS; a++) {
        float prd = (t >= 2) ? (2.0f * rec[(t - 1) * AGENTS + a] - rec[(t - 2) * AGENTS + a]) : (t == 1 ? rec[a] : 0.0f);
        rec[t * AGENTS + a] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[t * AGENTS + a])));
    }
    int ok = (memcmp(px, rec, (size_t)N * 4) == 0);
    printf("[NEW #14 Swarm Robotics Boids] 512 KiB -> %.2f KiB (%.2f%% | x%.2f) | Predator Panics=%d/5 (FP=%d) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (N * 4), (double)(N * 4) / csz, panics, fp, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(px); free(vx); free(res); free(dr); free(rec);
    return (!ok || panics != 5 || fp != 0) ? 1 : 0;
}

// ============================================================================
// #15: Maxwell 2D FDTD Yee grid
// ============================================================================
static int run_new15_maxwell_fdtd(void) {
    const int NX = 64, NY = 64, STEPS = 64, N = NX * NY;
    float* ez = calloc(N, 4); float* hx = calloc(N, 4); float* hy = calloc(N, 4);
    float* trace = malloc((size_t)STEPS * N * 4);
    for (int t = 0; t < STEPS; t++) {
        ez[(NY / 2) * NX + (NX / 2)] += sinf(0.3f * t);
        for (int y = 0; y < NY - 1; y++) for (int x = 0; x < NX - 1; x++) {
            int i = y * NX + x;
            hx[i] -= 0.5f * (ez[i + NX] - ez[i]);
            hy[i] += 0.5f * (ez[i + 1] - ez[i]);
        }
        for (int y = 1; y < NY; y++) for (int x = 1; x < NX; x++) {
            int i = y * NX + x;
            float ce = (t >= 40 && x == 45 && y == 45) ? 0.1f : 0.5f;
            ez[i] += ce * ((hy[i] - hy[i - 1]) - (hx[i] - hx[i - NX]));
        }
        memcpy(trace + (size_t)t * N, ez, N * 4);
    }
    int32_t* res = malloc((size_t)STEPS * N * 4);
    for (int t = 0; t < STEPS; t++) for (int i = 0; i < N; i++) {
        float prd = (t >= 2) ? (2.0f * trace[(size_t)(t - 1) * N + i] - trace[(size_t)(t - 2) * N + i]) : (t == 1 ? trace[i] : 0.0f);
        res[(size_t)t * N + i] = (int32_t)((uint32_t)phi32(f2u(trace[(size_t)t * N + i])) - (uint32_t)phi32(f2u(prd)));
    }
    uint8_t* cb[4]; size_t cl[4]; TansModel tm[4];
    size_t csz = compress_4planes(res, (size_t)STEPS * N, cb, cl, tm);
    int32_t* dr = malloc((size_t)STEPS * N * 4); decompress_4planes(cb, tm, (size_t)STEPS * N, dr);
    float* rec = malloc((size_t)STEPS * N * 4);
    for (int t = 0; t < STEPS; t++) for (int i = 0; i < N; i++) {
        float prd = (t >= 2) ? (2.0f * rec[(size_t)(t - 1) * N + i] - rec[(size_t)(t - 2) * N + i]) : (t == 1 ? rec[i] : 0.0f);
        rec[(size_t)t * N + i] = u2f(phi32_inv((int32_t)((uint32_t)phi32(f2u(prd)) + (uint32_t)dr[(size_t)t * N + i])));
    }
    int ok = (memcmp(trace, rec, (size_t)STEPS * N * 4) == 0);
    printf("[NEW #15 Maxwell 2D FDTD Yee-Grid] 1.00 MiB -> %.2f KiB (%.2f%% | x%.2f) | memcmp==0: %s\n",
           csz / 1024.0, 100.0 * csz / (STEPS * N * 4), (double)(STEPS * N * 4) / csz, ok ? "EXACT" : "FAIL");
    for (int p = 0; p < 4; p++) free(cb[p]);
    free(ez); free(hx); free(hy); free(trace); free(res); free(dr); free(rec);
    return !ok ? 1 : 0;
}

int main(void) {
    printf("=== XENO BUCKET-FACTORING MIRACLES : BATCH 3 (#11 -> #15) ===\n");
    int rc = 0;
    rc |= run_new11_game_of_life();
    rc |= run_new12_acoustic_rir();
    rc |= run_new13_merkle_tiles();
    rc |= run_new14_swarm_boids();
    rc |= run_new15_maxwell_fdtd();
    printf("BUCKET BATCH 3 RC=%d\n", rc);
    return rc;
}
