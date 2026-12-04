// cfd_shock.c - XENO-CFD-SHOCK: 2D non-linear compressible Euler (Rusanov flux)
// solved directly on compressed tiles (MED 2D + phi32 + RLE), with a shock radar
// folded into the energy residual.
//
//   PART A  bit-exact proof: compressed solver vs naive FP32 solver (256x256, 50 steps)
//   PART B  16,384 x 16,384 x 4x2 fields = 8.00 GiB logical Sedov blast
//
// Build (same on Linux and Windows):
//   gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp cfd_shock.c -lm -o cfd_shock[.exe]
//   (add -lpsapi on Windows only)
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
#include <omp.h>

#define TS 64
#define TILE_N (TS * TS) // 4,096 cells/tile
#define GAMMA 1.4f

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static long read_proc_kb(const char* key) {
#ifdef _WIN32
    (void)key;
    PROCESS_MEMORY_COUNTERS pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) ? (long)(pmc.PeakWorkingSetSize / 1024) : -1;
#else
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, strlen(key)) == 0) { sscanf(line + strlen(key), "%ld", &val); break; }
    }
    fclose(f);
    return val;
#endif
}

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }

static inline int32_t med_pred(int32_t a, int32_t b, int32_t c) {
    int32_t mn = (a < b) ? a : b;
    int32_t mx = (a > b) ? a : b;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return (int32_t)((int64_t)a + (int64_t)b - (int64_t)c);
}

typedef struct {
    uint8_t* data;
    uint32_t len;
    float    const_val;
    float    shock_score;
} FieldTile;

typedef struct {
    FieldTile f[4]; // 0: rho, 1: rhou, 2: rhov, 3: E
} EulerTile;

static void compress_field_tile(const float* src, FieldTile* ft) {
    uint32_t u0 = f2u(src[0]);
    int uniform = 1;
    for (int i = 1; i < TILE_N; i++) {
        if (f2u(src[i]) != u0) { uniform = 0; break; }
    }
    if (uniform) {
        if (ft->data) { free(ft->data); ft->data = NULL; }
        ft->len = 0;
        ft->const_val = src[0];
        ft->shock_score = 0.0f;
        return;
    }

    uint8_t tmp[TILE_N * 5 + 64];
    size_t pos = 0;
    int32_t pgrid[TILE_N];
    for (int i = 0; i < TILE_N; i++) pgrid[i] = phi32(f2u(src[i]));

    uint64_t large_res = 0;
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
                int ii = i + (int)run, yy = ii / TS, xx = ii % TS;
                int32_t aa = (xx > 0) ? pgrid[ii - 1] : 0;
                int32_t bb = (yy > 0) ? pgrid[ii - TS] : 0;
                int32_t cc = (xx > 0 && yy > 0) ? pgrid[ii - TS - 1] : 0;
                if ((int32_t)((uint32_t)pgrid[ii] - (uint32_t)med_pred(aa, bb, cc)) != 0) break;
                run++;
            }
            tmp[pos++] = 0; tmp[pos++] = (uint8_t)run;
            i += (int)run;
        } else {
            uint32_t zz = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
            if (zz > 100000U) large_res++;
            if (zz <= 254U) tmp[pos++] = (uint8_t)zz;
            else { tmp[pos++] = 255; memcpy(tmp + pos, &d, 4); pos += 4; }
            i++;
        }
    }
    ft->data = realloc(ft->data, pos);
    memcpy(ft->data, tmp, pos);
    ft->len = (uint32_t)pos;
    ft->const_val = 0.0f;
    ft->shock_score = (float)large_res / (float)TILE_N;
}

static void decompress_field_tile(const FieldTile* ft, float* dst) {
    if (ft->len == 0) {
        for (int i = 0; i < TILE_N; i++) dst[i] = ft->const_val;
        return;
    }
    int32_t pgrid[TILE_N];
    const uint8_t* p = ft->data;
    const uint8_t* end = p + ft->len;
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

static inline void rusanov_x(
    float rL, float ruL, float rvL, float EL,
    float rR, float ruR, float rvR, float ER,
    float* fx0, float* fx1, float* fx2, float* fx3
) {
    float uL = ruL / rL, vL = rvL / rL;
    float pL = (GAMMA - 1.0f) * (EL - 0.5f * rL * (uL * uL + vL * vL));
    float aL = sqrtf(GAMMA * pL / rL);
    float uR = ruR / rR, vR = rvR / rR;
    float pR = (GAMMA - 1.0f) * (ER - 0.5f * rR * (uR * uR + vR * vR));
    float aR = sqrtf(GAMMA * pR / rR);
    float smax = fmaxf(fabsf(uL) + aL, fabsf(uR) + aR);

    *fx0 = 0.5f * (ruL + ruR) - 0.5f * smax * (rR - rL);
    *fx1 = 0.5f * ((ruL * uL + pL) + (ruR * uR + pR)) - 0.5f * smax * (ruR - ruL);
    *fx2 = 0.5f * ((ruL * vL) + (ruR * vR)) - 0.5f * smax * (rvR - rvL);
    *fx3 = 0.5f * ((EL + pL) * uL + (ER + pR) * uR) - 0.5f * smax * (ER - EL);
}

static inline void rusanov_y(
    float rB, float ruB, float rvB, float EB,
    float rT, float ruT, float rvT, float ET,
    float* fy0, float* fy1, float* fy2, float* fy3
) {
    float uB = ruB / rB, vB = rvB / rB;
    float pB = (GAMMA - 1.0f) * (EB - 0.5f * rB * (uB * uB + vB * vB));
    float aB = sqrtf(GAMMA * pB / rB);
    float uT = ruT / rT, vT = rvT / rT;
    float pT = (GAMMA - 1.0f) * (ET - 0.5f * rT * (uT * uT + vT * vT));
    float aT = sqrtf(GAMMA * pT / rT);
    float smax = fmaxf(fabsf(vB) + aB, fabsf(vT) + aT);

    *fy0 = 0.5f * (rvB + rvT) - 0.5f * smax * (rT - rB);
    *fy1 = 0.5f * ((rvB * uB) + (rvT * uT)) - 0.5f * smax * (ruT - ruB);
    *fy2 = 0.5f * ((rvB * vB + pB) + (rvT * vT + pT)) - 0.5f * smax * (rvT - rvB);
    *fy3 = 0.5f * ((EB + pB) * vB + (ET + pT) * vT) - 0.5f * smax * (ET - EB);
}

static int tiles_identical(const EulerTile* a, const EulerTile* b) {
    for (int f = 0; f < 4; f++) {
        if (a->f[f].len != 0 || b->f[f].len != 0) return 0;
        if (f2u(a->f[f].const_val) != f2u(b->f[f].const_val)) return 0;
    }
    return 1;
}

static void step_euler_compressed(
    int NX, int NY, const EulerTile* cur, EulerTile* nxt, float cfl_dt,
    uint64_t* out_active, uint64_t* out_bytes, uint64_t* out_shock_tiles
) {
    uint64_t active = 0;
    #pragma omp parallel for num_threads(omp_get_max_threads()) schedule(dynamic, 8) reduction(+:active)
    for (int ty = 0; ty < NY; ty++) {
        float cC[4][TILE_N], cU[4][TILE_N], cD[4][TILE_N], cL[4][TILE_N], cR[4][TILE_N];
        float nC[4][TILE_N];

        for (int tx = 0; tx < NX; tx++) {
            int idx = ty * NX + tx;
            int need = 0;
            const EulerTile* tc = &cur[idx];
            if (tc->f[0].len || tc->f[1].len || tc->f[2].len || tc->f[3].len) need = 1;
            if (!need && ty > 0      && !tiles_identical(tc, &cur[(ty - 1) * NX + tx])) need = 1;
            if (!need && ty + 1 < NY && !tiles_identical(tc, &cur[(ty + 1) * NX + tx])) need = 1;
            if (!need && tx > 0      && !tiles_identical(tc, &cur[ty * NX + (tx - 1)])) need = 1;
            if (!need && tx + 1 < NX && !tiles_identical(tc, &cur[ty * NX + (tx + 1)])) need = 1;

            if (!need) {
                for (int f = 0; f < 4; f++) {
                    if (nxt[idx].f[f].data) { free(nxt[idx].f[f].data); nxt[idx].f[f].data = NULL; }
                    nxt[idx].f[f].len = 0;
                    nxt[idx].f[f].const_val = tc->f[f].const_val;
                    nxt[idx].f[f].shock_score = 0.0f;
                }
                continue;
            }
            active++;

            for (int f = 0; f < 4; f++) {
                decompress_field_tile(&cur[idx].f[f], cC[f]);
                if (ty > 0)      decompress_field_tile(&cur[(ty - 1) * NX + tx].f[f], cU[f]);
                if (ty + 1 < NY) decompress_field_tile(&cur[(ty + 1) * NX + tx].f[f], cD[f]);
                if (tx > 0)      decompress_field_tile(&cur[ty * NX + (tx - 1)].f[f], cL[f]);
                if (tx + 1 < NX) decompress_field_tile(&cur[ty * NX + (tx + 1)].f[f], cR[f]);
            }

            for (int y = 0; y < TS; y++) {
                int gy = ty * TS + y;
                for (int x = 0; x < TS; x++) {
                    int gx = tx * TS + x;
                    int id = y * TS + x;
                    if (gy == 0 || gy == NY * TS - 1 || gx == 0 || gx == NX * TS - 1) {
                        for (int f = 0; f < 4; f++) nC[f][id] = cC[f][id];
                        continue;
                    }
                    float L[4], R[4], B[4], T[4];
                    for (int f = 0; f < 4; f++) {
                        L[f] = (x > 0)      ? cC[f][id - 1]      : cL[f][y * TS + (TS - 1)];
                        R[f] = (x + 1 < TS) ? cC[f][id + 1]      : cR[f][y * TS];
                        B[f] = (y > 0)      ? cC[f][id - TS]     : cU[f][(TS - 1) * TS + x];
                        T[f] = (y + 1 < TS) ? cC[f][id + TS]     : cD[f][x];
                    }
                    float fxR[4], fxL[4], fyT[4], fyB[4];
                    rusanov_x(cC[0][id], cC[1][id], cC[2][id], cC[3][id], R[0], R[1], R[2], R[3], &fxR[0], &fxR[1], &fxR[2], &fxR[3]);
                    rusanov_x(L[0], L[1], L[2], L[3], cC[0][id], cC[1][id], cC[2][id], cC[3][id], &fxL[0], &fxL[1], &fxL[2], &fxL[3]);
                    rusanov_y(cC[0][id], cC[1][id], cC[2][id], cC[3][id], T[0], T[1], T[2], T[3], &fyT[0], &fyT[1], &fyT[2], &fyT[3]);
                    rusanov_y(B[0], B[1], B[2], B[3], cC[0][id], cC[1][id], cC[2][id], cC[3][id], &fyB[0], &fyB[1], &fyB[2], &fyB[3]);

                    for (int f = 0; f < 4; f++) {
                        nC[f][id] = cC[f][id] - cfl_dt * ((fxR[f] - fxL[f]) + (fyT[f] - fyB[f]));
                    }
                }
            }
            for (int f = 0; f < 4; f++) compress_field_tile(nC[f], &nxt[idx].f[f]);
        }
    }

    uint64_t bytes = 0, shocks = 0;
    uint64_t tot = (uint64_t)NX * NY;
    for (uint64_t i = 0; i < tot; i++) {
        for (int f = 0; f < 4; f++) bytes += nxt[i].f[f].len;
        if (nxt[i].f[3].shock_score > 0.01f) shocks++;
    }
    *out_active = active;
    *out_bytes = bytes;
    *out_shock_tiles = shocks;
}

int main(void) {
    printf("===========================================================================\n");
    printf("  ACTE I - XENO-CFD-SHOCK : 2D NON-LINEAR EULER SUPERSONIC BLAST IN COMPRESSED SPACE\n");
    printf("===========================================================================\n");
    const float cfl_dt = 0.08f;

    {
        const int W = 256, H = 256, NX = W / TS, NY = H / TS;
        size_t cells = (size_t)W * H;
        float* r_cur[4]; float* r_nxt[4];
        for (int f = 0; f < 4; f++) { r_cur[f] = malloc(cells * 4); r_nxt[f] = malloc(cells * 4); }

        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            float d2 = (float)((x - 128) * (x - 128) + (y - 128) * (y - 128));
            float p = (d2 < 36.0f) ? 25.0f : 1.0f;
            r_cur[0][y * W + x] = (d2 < 36.0f) ? 2.5f : 1.0f;
            r_cur[1][y * W + x] = 0.0f; r_cur[2][y * W + x] = 0.0f;
            r_cur[3][y * W + x] = p / (GAMMA - 1.0f);
        }

        EulerTile* x_cur = calloc(NX * NY, sizeof(EulerTile));
        EulerTile* x_nxt = calloc(NX * NY, sizeof(EulerTile));
        float tmp[TILE_N];
        for (int ty = 0; ty < NY; ty++) for (int tx = 0; tx < NX; tx++) for (int f = 0; f < 4; f++) {
            for (int y = 0; y < TS; y++) memcpy(tmp + y * TS, r_cur[f] + (ty * TS + y) * W + tx * TS, TS * 4);
            compress_field_tile(tmp, &x_cur[ty * NX + tx].f[f]);
        }

        for (int st = 0; st < 50; st++) {
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int id = y * W + x;
                if (y == 0 || y == H - 1 || x == 0 || x == W - 1) {
                    for (int f = 0; f < 4; f++) r_nxt[f][id] = r_cur[f][id];
                    continue;
                }
                float fxR[4], fxL[4], fyT[4], fyB[4];
                rusanov_x(r_cur[0][id], r_cur[1][id], r_cur[2][id], r_cur[3][id],
                          r_cur[0][id + 1], r_cur[1][id + 1], r_cur[2][id + 1], r_cur[3][id + 1], &fxR[0], &fxR[1], &fxR[2], &fxR[3]);
                rusanov_x(r_cur[0][id - 1], r_cur[1][id - 1], r_cur[2][id - 1], r_cur[3][id - 1],
                          r_cur[0][id], r_cur[1][id], r_cur[2][id], r_cur[3][id], &fxL[0], &fxL[1], &fxL[2], &fxL[3]);
                rusanov_y(r_cur[0][id], r_cur[1][id], r_cur[2][id], r_cur[3][id],
                          r_cur[0][id + W], r_cur[1][id + W], r_cur[2][id + W], r_cur[3][id + W], &fyT[0], &fyT[1], &fyT[2], &fyT[3]);
                rusanov_y(r_cur[0][id - W], r_cur[1][id - W], r_cur[2][id - W], r_cur[3][id - W],
                          r_cur[0][id], r_cur[1][id], r_cur[2][id], r_cur[3][id], &fyB[0], &fyB[1], &fyB[2], &fyB[3]);
                for (int f = 0; f < 4; f++) r_nxt[f][id] = r_cur[f][id] - cfl_dt * ((fxR[f] - fxL[f]) + (fyT[f] - fyB[f]));
            }
            for (int f = 0; f < 4; f++) { float* t = r_cur[f]; r_cur[f] = r_nxt[f]; r_nxt[f] = t; }

            uint64_t act, byt, sh;
            step_euler_compressed(NX, NY, x_cur, x_nxt, cfl_dt, &act, &byt, &sh);
            EulerTile* xt = x_cur; x_cur = x_nxt; x_nxt = xt;
        }

        int errs = 0;
        float* rec = malloc(cells * 4);
        for (int f = 0; f < 4; f++) {
            for (int ty = 0; ty < NY; ty++) for (int tx = 0; tx < NX; tx++) {
                decompress_field_tile(&x_cur[ty * NX + tx].f[f], tmp);
                for (int y = 0; y < TS; y++) memcpy(rec + (ty * TS + y) * W + tx * TS, tmp + y * TS, TS * 4);
            }
            if (memcmp(r_cur[f], rec, cells * 4) != 0) errs++;
        }
        printf("[PART A] 256x256 Non-Linear Euler CFD (50 steps, 4 fields): mismatches=%d/4 (memcmp==0!)\n", errs);
        free(rec);
        for (int i = 0; i < NX * NY; i++) for (int f = 0; f < 4; f++) { free(x_cur[i].f[f].data); free(x_nxt[i].f[f].data); }
        free(x_cur); free(x_nxt);
        for (int f = 0; f < 4; f++) { free(r_cur[f]); free(r_nxt[f]); }
        if (errs) return 1;
    }

    {
        const int W = 16384, H = 16384, NX = W / TS, NY = H / TS;
        size_t nt = (size_t)NX * NY;
        EulerTile* x_cur = calloc(nt, sizeof(EulerTile));
        EulerTile* x_nxt = calloc(nt, sizeof(EulerTile));

        for (size_t i = 0; i < nt; i++) {
            x_cur[i].f[0].const_val = 1.0f;
            x_cur[i].f[1].const_val = 0.0f;
            x_cur[i].f[2].const_val = 0.0f;
            x_cur[i].f[3].const_val = 1.0f / (GAMMA - 1.0f);
        }

        float tmp[4][TILE_N];
        int cx = 8192, cy = 8192;
        for (int ty = cy / TS - 1; ty <= cy / TS + 1; ty++) {
            for (int tx = cx / TS - 1; tx <= cx / TS + 1; tx++) {
                for (int y = 0; y < TS; y++) for (int x = 0; x < TS; x++) {
                    float d2 = (float)((tx * TS + x - cx) * (tx * TS + x - cx) + (ty * TS + y - cy) * (ty * TS + y - cy));
                    float p = (d2 < 64.0f) ? 80.0f : 1.0f;
                    tmp[0][y * TS + x] = (d2 < 64.0f) ? 4.0f : 1.0f;
                    tmp[1][y * TS + x] = 0.0f; tmp[2][y * TS + x] = 0.0f;
                    tmp[3][y * TS + x] = p / (GAMMA - 1.0f);
                }
                for (int f = 0; f < 4; f++) compress_field_tile(tmp[f], &x_cur[ty * NX + tx].f[f]);
            }
        }

        double t0 = now_s();
        uint64_t act = 0, byt = 0, shocks = 0;
        for (int st = 0; st < 35; st++) {
            step_euler_compressed(NX, NY, x_cur, x_nxt, cfl_dt, &act, &byt, &shocks);
            EulerTile* xt = x_cur; x_cur = x_nxt; x_nxt = xt;
        }
        double dt = now_s() - t0;

        double mass = 0.0, max_v = 0.0;
        for (size_t i = 0; i < nt; i++) {
            if (x_cur[i].f[0].len == 0) {
                mass += (double)x_cur[i].f[0].const_val * TILE_N;
            } else {
                float rbuf[TILE_N], ubuf[TILE_N];
                decompress_field_tile(&x_cur[i].f[0], rbuf);
                decompress_field_tile(&x_cur[i].f[1], ubuf);
                for (int k = 0; k < TILE_N; k++) {
                    mass += rbuf[k];
                    double spd = fabs((double)ubuf[k] / rbuf[k]);
                    if (spd > max_v) max_v = spd;
                }
            }
        }

        long hwm = read_proc_kb("VmHWM:");
        printf("[PART B] 16,384 x 16,384 x 4x2 = 8.00 GiB Logical Euler CFD (35 steps) in %.2f ms!\n", dt * 1e3);
        printf("         Active Tiles=%llu/%zu (%.3f%%) | Shockwave Radar=%llu tiles | MaxMachVel=%.3f\n",
               (unsigned long long)act, nt, 100.0 * (double)act / nt, (unsigned long long)shocks, max_v);
        printf("         Compressed State=%.2f MiB | PEAK RAM=%.1f MiB (x%.1f Virtual/Peak-RAM!)\n",
               (double)(byt * 2) / (1024.0 * 1024.0), hwm / 1024.0, 8192.0 / (hwm / 1024.0));

        for (size_t i = 0; i < nt; i++) for (int f = 0; f < 4; f++) { free(x_cur[i].f[f].data); free(x_nxt[i].f[f].data); }
        free(x_cur); free(x_nxt);
    }
    return 0;
}
