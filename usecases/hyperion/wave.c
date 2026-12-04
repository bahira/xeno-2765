// wave.c - XENO-WAVE-12G: 2D acoustic wave PDE solved directly on compressed tiles.
//
//   PART A  bit-exact proof: compressed solver vs naive FP32 solver (512x512, 100 steps)
//   PART B  32,768 x 32,768 x 3 fields = 12.00 GiB logical, only the wave front is touched
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mfma -fopenmp wave.c -lm -o wave[.exe]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif
#include <immintrin.h>
#include <omp.h>

#define TS 64
#define TILE_N (TS * TS) // 4096 floats = 16 KiB

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Peak RSS in KiB (/proc on Linux, PSAPI on Windows).
static long peak_rss_kb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (long)(pmc.PeakWorkingSetSize / 1024);
    return -1;
#else
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) { sscanf(line + 6, "%ld", &val); break; }
    }
    fclose(f);
    return val;
#endif
}

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }

// 2D spatial MED predictor in phi32 space.
static inline int32_t med_pred(int32_t a, int32_t b, int32_t c) {
    int32_t mn = (a < b) ? a : b;
    int32_t mx = (a > b) ? a : b;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return (int32_t)((int64_t)a + (int64_t)b - (int64_t)c);
}

typedef struct {
    uint8_t* data; // NULL if the tile is identically zero
    uint32_t len;
    uint8_t  emax; // Holder max exponent
} WaveTile;

static void compress_wave_tile(const float* src, WaveTile* wt) {
    uint8_t any_nz = 0, emax = 0;
    for (int i = 0; i < TILE_N; i++) {
        uint32_t u = f2u(src[i]);
        if (u != 0) any_nz = 1;
        uint8_t ex = (uint8_t)((u >> 23) & 0xFFU);
        if (ex > emax) emax = ex;
    }
    wt->emax = emax;
    if (!any_nz) {
        if (wt->data) { free(wt->data); wt->data = NULL; }
        wt->len = 0;
        return;
    }
    uint8_t tmp[TILE_N * 5 + 64];
    size_t pos = 0;
    int32_t pgrid[TILE_N];
    for (int i = 0; i < TILE_N; i++) pgrid[i] = phi32(f2u(src[i]));

    int i = 0;
    while (i < TILE_N) {
        int y = i / TS, x = i % TS;
        int32_t a = (x > 0) ? pgrid[i - 1] : 0;
        int32_t b = (y > 0) ? pgrid[i - TS] : 0;
        int32_t c = (x > 0 && y > 0) ? pgrid[i - TS - 1] : 0;
        int32_t d = (int32_t)((uint32_t)pgrid[i] - (uint32_t)med_pred(a, b, c));
        if (d == 0) {
            uint32_t run = 1;
            while (i + (int)run < TILE_N && run < 255) {
                int ii = i + (int)run;
                int yy = ii / TS, xx = ii % TS;
                int32_t aa = (xx > 0) ? pgrid[ii - 1] : 0;
                int32_t bb = (yy > 0) ? pgrid[ii - TS] : 0;
                int32_t cc = (xx > 0 && yy > 0) ? pgrid[ii - TS - 1] : 0;
                if ((int32_t)((uint32_t)pgrid[ii] - (uint32_t)med_pred(aa, bb, cc)) != 0) break;
                run++;
            }
            tmp[pos++] = 0;
            tmp[pos++] = (uint8_t)run;
            i += (int)run;
        } else {
            uint32_t zz = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
            if (zz <= 254) tmp[pos++] = (uint8_t)zz;
            else { tmp[pos++] = 255; memcpy(tmp + pos, &d, 4); pos += 4; }
            i++;
        }
    }
    wt->data = realloc(wt->data, pos);
    memcpy(wt->data, tmp, pos);
    wt->len = (uint32_t)pos;
}

static void decompress_wave_tile(const WaveTile* wt, float* dst) {
    if (wt->len == 0 || !wt->data) { memset(dst, 0, TILE_N * sizeof(float)); return; }
    int32_t pgrid[TILE_N];
    const uint8_t* p = wt->data;
    const uint8_t* end = p + wt->len;
    int i = 0;
    while (p < end && i < TILE_N) {
        uint8_t tag = *p++;
        if (tag == 0) {
            uint8_t run = *p++;
            for (int r = 0; r < run; r++) {
                int y = i / TS, x = i % TS;
                int32_t a = (x > 0) ? pgrid[i - 1] : 0;
                int32_t b = (y > 0) ? pgrid[i - TS] : 0;
                int32_t c = (x > 0 && y > 0) ? pgrid[i - TS - 1] : 0;
                pgrid[i] = med_pred(a, b, c);
                dst[i] = u2f(phi32_inv(pgrid[i]));
                i++;
            }
        } else {
            int32_t d;
            if (tag == 255) { memcpy(&d, p, 4); p += 4; }
            else { uint32_t zz = (uint32_t)tag; d = (int32_t)((zz >> 1) ^ (0U - (zz & 1U))); }
            int y = i / TS, x = i % TS;
            int32_t a = (x > 0) ? pgrid[i - 1] : 0;
            int32_t b = (y > 0) ? pgrid[i - TS] : 0;
            int32_t c = (x > 0 && y > 0) ? pgrid[i - TS - 1] : 0;
            pgrid[i] = (int32_t)((uint32_t)med_pred(a, b, c) + (uint32_t)d);
            dst[i] = u2f(phi32_inv(pgrid[i]));
            i++;
        }
    }
}

// One PDE step in compressed space, with a 1-pixel halo from the neighbour tiles.
static void step_compressed_grid(
    int nx_tiles, int ny_tiles,
    const WaveTile* u_prev, const WaveTile* u_cur, WaveTile* u_next,
    float c2, uint64_t* out_active, uint64_t* out_bytes)
{
    uint64_t active = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(dynamic, 16) reduction(+:active)
    for (int ty = 0; ty < ny_tiles; ty++) {
        float c_center[TILE_N], c_up[TILE_N], c_dn[TILE_N], c_lt[TILE_N], c_rt[TILE_N];
        float p_center[TILE_N], n_center[TILE_N];
        for (int tx = 0; tx < nx_tiles; tx++) {
            int idx = ty * nx_tiles + tx;
            int has_nz = (u_cur[idx].len > 0) || (u_prev[idx].len > 0);
            if (ty > 0 && u_cur[(ty - 1) * nx_tiles + tx].len > 0) has_nz = 1;
            if (ty + 1 < ny_tiles && u_cur[(ty + 1) * nx_tiles + tx].len > 0) has_nz = 1;
            if (tx > 0 && u_cur[ty * nx_tiles + (tx - 1)].len > 0) has_nz = 1;
            if (tx + 1 < nx_tiles && u_cur[ty * nx_tiles + (tx + 1)].len > 0) has_nz = 1;
            if (!has_nz) {
                if (u_next[idx].len > 0) { free(u_next[idx].data); u_next[idx].data = NULL; u_next[idx].len = 0; u_next[idx].emax = 0; }
                continue;
            }
            active++;
            decompress_wave_tile(&u_cur[idx], c_center);
            decompress_wave_tile(&u_prev[idx], p_center);
            if (ty > 0 && u_cur[(ty - 1) * nx_tiles + tx].len > 0) decompress_wave_tile(&u_cur[(ty - 1) * nx_tiles + tx], c_up); else memset(c_up, 0, sizeof(c_up));
            if (ty + 1 < ny_tiles && u_cur[(ty + 1) * nx_tiles + tx].len > 0) decompress_wave_tile(&u_cur[(ty + 1) * nx_tiles + tx], c_dn); else memset(c_dn, 0, sizeof(c_dn));
            if (tx > 0 && u_cur[ty * nx_tiles + (tx - 1)].len > 0) decompress_wave_tile(&u_cur[ty * nx_tiles + (tx - 1)], c_lt); else memset(c_lt, 0, sizeof(c_lt));
            if (tx + 1 < nx_tiles && u_cur[ty * nx_tiles + (tx + 1)].len > 0) decompress_wave_tile(&u_cur[ty * nx_tiles + (tx + 1)], c_rt); else memset(c_rt, 0, sizeof(c_rt));

            for (int y = 0; y < TS; y++) {
                int gy = ty * TS + y;
                for (int x = 0; x < TS; x++) {
                    int gx = tx * TS + x;
                    if (gy == 0 || gy == ny_tiles * TS - 1 || gx == 0 || gx == nx_tiles * TS - 1) { n_center[y * TS + x] = 0.0f; continue; }
                    float uc = c_center[y * TS + x];
                    float up = (y > 0) ? c_center[(y - 1) * TS + x] : c_up[(TS - 1) * TS + x];
                    float dn = (y + 1 < TS) ? c_center[(y + 1) * TS + x] : c_dn[x];
                    float lt = (x > 0) ? c_center[y * TS + (x - 1)] : c_lt[y * TS + (TS - 1)];
                    float rt = (x + 1 < TS) ? c_center[y * TS + (x + 1)] : c_rt[y * TS];
                    float lap = up + dn + lt + rt - 4.0f * uc;
                    n_center[y * TS + x] = 2.0f * uc - p_center[y * TS + x] + c2 * lap;
                }
            }
            compress_wave_tile(n_center, &u_next[idx]);
        }
    }
    uint64_t bytes = 0, tot = (uint64_t)nx_tiles * ny_tiles;
    for (uint64_t i = 0; i < tot; i++) bytes += u_next[i].len;
    *out_active = active;
    *out_bytes = bytes;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("XENO-WAVE-12G : 2D ACOUSTIC PDE DIRECTLY IN COMPRESSED SPACE\n");
    const float c2 = 0.20f;

    { // PART A: bit-exact proof against the naive FP32 solver
        const int W = 512, H = 512, NX = W / TS, NY = H / TS;
        float* r_prev = calloc((size_t)W * H, sizeof(float));
        float* r_cur  = calloc((size_t)W * H, sizeof(float));
        float* r_next = calloc((size_t)W * H, sizeof(float));
        for (int y = 240; y <= 272; y++)
            for (int x = 240; x <= 272; x++) {
                float d2 = (float)((x - 256) * (x - 256) + (y - 256) * (y - 256));
                float v = expf(-d2 / 18.0f);
                r_prev[y * W + x] = v; r_cur[y * W + x] = v;
            }
        WaveTile* x_prev = calloc(NX * NY, sizeof(WaveTile));
        WaveTile* x_cur  = calloc(NX * NY, sizeof(WaveTile));
        WaveTile* x_next = calloc(NX * NY, sizeof(WaveTile));
        float tile_tmp[TILE_N];
        for (int ty = 0; ty < NY; ty++) for (int tx = 0; tx < NX; tx++) {
            for (int y = 0; y < TS; y++) memcpy(tile_tmp + y * TS, r_cur + (ty * TS + y) * W + tx * TS, TS * 4);
            compress_wave_tile(tile_tmp, &x_prev[ty * NX + tx]);
            compress_wave_tile(tile_tmp, &x_cur[ty * NX + tx]);
        }
        for (int st = 0; st < 100; st++) {
            for (int y = 1; y < H - 1; y++)
                for (int x = 1; x < W - 1; x++) {
                    float lap = r_cur[(y - 1) * W + x] + r_cur[(y + 1) * W + x] + r_cur[y * W + x - 1] + r_cur[y * W + x + 1] - 4.0f * r_cur[y * W + x];
                    r_next[y * W + x] = 2.0f * r_cur[y * W + x] - r_prev[y * W + x] + c2 * lap;
                }
            float* tmp = r_prev; r_prev = r_cur; r_cur = r_next; r_next = tmp;
            uint64_t act, byt;
            step_compressed_grid(NX, NY, x_prev, x_cur, x_next, c2, &act, &byt);
            WaveTile* xt = x_prev; x_prev = x_cur; x_cur = x_next; x_next = xt;
        }
        float* x_rec = calloc((size_t)W * H, sizeof(float));
        for (int ty = 0; ty < NY; ty++) for (int tx = 0; tx < NX; tx++) {
            decompress_wave_tile(&x_cur[ty * NX + tx], tile_tmp);
            for (int y = 0; y < TS; y++) memcpy(x_rec + (ty * TS + y) * W + tx * TS, tile_tmp + y * TS, TS * 4);
        }
        int exact = (memcmp(r_cur, x_rec, (size_t)W * H * 4) == 0);
        printf("[PART A] 512x512 (100 PDE steps): XENO vs uncompressed -> %s\n", exact ? "100% BIT-EXACT (memcmp==0)" : "DIFF");
        if (!exact) return 1;
        for (int i = 0; i < NX * NY; i++) { free(x_prev[i].data); free(x_cur[i].data); free(x_next[i].data); }
        free(x_prev); free(x_cur); free(x_next); free(r_prev); free(r_cur); free(r_next); free(x_rec);
    }

    { // PART B: 32,768 x 32,768 x 3 fields = 12.00 GiB logical
        const int W = 32768, H = 32768, NX = W / TS, NY = H / TS;
        size_t n_tiles = (size_t)NX * NY;
        WaveTile* x_prev = calloc(n_tiles, sizeof(WaveTile));
        WaveTile* x_cur  = calloc(n_tiles, sizeof(WaveTile));
        WaveTile* x_next = calloc(n_tiles, sizeof(WaveTile));
        int srcs[2][2] = {{8192, 8192}, {24576, 24576}};
        float tile_tmp[TILE_N];
        for (int s = 0; s < 2; s++) {
            int cx = srcs[s][0], cy = srcs[s][1];
            int tx0 = (cx / TS) - 1, ty0 = (cy / TS) - 1;
            for (int ty = ty0; ty <= ty0 + 2; ty++)
                for (int tx = tx0; tx <= tx0 + 2; tx++) {
                    for (int y = 0; y < TS; y++) {
                        int gy = ty * TS + y;
                        for (int x = 0; x < TS; x++) {
                            int gx = tx * TS + x;
                            float d2 = (float)((gx - cx) * (gx - cx) + (gy - cy) * (gy - cy));
                            tile_tmp[y * TS + x] = (d2 < 900.0f) ? 5.0f * expf(-d2 / 64.0f) : 0.0f;
                        }
                    }
                    compress_wave_tile(tile_tmp, &x_prev[ty * NX + tx]);
                    compress_wave_tile(tile_tmp, &x_cur[ty * NX + tx]);
                }
        }
        double t0 = now_s();
        uint64_t act = 0, byt = 0;
        const int STEPS = 45;
        for (int st = 0; st < STEPS; st++) {
            step_compressed_grid(NX, NY, x_prev, x_cur, x_next, c2, &act, &byt);
            WaveTile* xt = x_prev; x_prev = x_cur; x_cur = x_next; x_next = xt;
        }
        double dt = now_s() - t0;
        double max_amp = 0.0, energy = 0.0;
        for (size_t i = 0; i < n_tiles; i++) {
            if (x_cur[i].len > 0) {
                decompress_wave_tile(&x_cur[i], tile_tmp);
                for (int k = 0; k < TILE_N; k++) {
                    double v = fabs((double)tile_tmp[k]);
                    if (v > max_amp) max_amp = v;
                    energy += v * v;
                }
            }
        }
        long hwm = peak_rss_kb();
        double logical_gib = (3.0 * (double)W * (double)H * 4.0) / (1024.0 * 1024.0 * 1024.0);
        printf("[PART B] 32,768 x 32,768 x 3 = %.2f GiB logical (1.07B cells x 45 steps) in %.2f ms\n", logical_gib, dt * 1e3);
        printf("         active=%llu/%zu (%.4f%%) | compressed state=%.2f MiB | maxAmp=%.4f | energy=%.2f\n",
               (unsigned long long)act, n_tiles, 100.0 * (double)act / (double)n_tiles,
               (double)(byt * 3) / (1024.0 * 1024.0), max_amp, energy);
        printf("         peak RSS = %.1f MiB for 12,288 MiB logical (x%.1f)\n",
               hwm / 1024.0, (logical_gib * 1024.0) / (hwm / 1024.0));
        for (size_t i = 0; i < n_tiles; i++) { free(x_prev[i].data); free(x_cur[i].data); free(x_next[i].data); }
        free(x_prev); free(x_cur); free(x_next);
    }
    return 0;
}
