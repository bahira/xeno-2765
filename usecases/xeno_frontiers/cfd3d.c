#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "xeno_frontiers_common.h"

#define BS 16
#define BRICK_N (BS * BS * BS) // 4,096 voxels/brick
#define GAMMA 1.4f

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t  phi32(uint32_t u) { uint32_t m = u & 0x7FFFFFFFu; return ((u >> 31) == 0) ? (int32_t)m : (int32_t)(0u - m - 1u); }
static inline uint32_t phi32_inv(int32_t v) { return (v >= 0) ? (uint32_t)v : (0x80000000u | (~(uint32_t)v)); }

static inline int32_t med_pred(int32_t a, int32_t b, int32_t c) {
    int32_t mn = (a < b) ? a : b, mx = (a > b) ? a : b;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return (int32_t)((int64_t)a + (int64_t)b - (int64_t)c);
}

typedef struct {
    uint8_t* data;
    uint32_t len;
    float    const_val;
    float    shock_score;
} BrickField;

typedef struct {
    BrickField f[5]; // 0:rho, 1:rhou, 2:rhov, 3:rhow, 4:E
} Euler3DBrick;

static void compress_brick_field(const float* src, BrickField* bf) {
    uint32_t u0 = f2u(src[0]);
    int uni = 1;
    for (int i = 1; i < BRICK_N; i++) if (f2u(src[i]) != u0) { uni = 0; break; }
    if (uni) {
        if (bf->data) { free(bf->data); bf->data = NULL; }
        bf->len = 0; bf->const_val = src[0]; bf->shock_score = 0.0f;
        return;
    }

    uint8_t tmp[BRICK_N * 5 + 64];
    size_t pos = 0;
    int32_t p[BRICK_N];
    for (int i = 0; i < BRICK_N; i++) p[i] = phi32(f2u(src[i]));

    uint64_t big_res = 0;
    int i = 0;
    while (i < BRICK_N) {
        int z = i / (BS*BS), rem = i % (BS*BS), y = rem / BS, x = rem % BS;
        int32_t a = (x > 0) ? p[i - 1] : ((z > 0) ? p[i - BS*BS] : 0);
        int32_t b = (y > 0) ? p[i - BS] : ((z > 0) ? p[i - BS*BS] : 0);
        int32_t c = (x > 0 && y > 0) ? p[i - BS - 1] : ((z > 0) ? p[i - BS*BS] : 0);
        int32_t d = (int32_t)((uint32_t)p[i] - (uint32_t)med_pred(a, b, c));
        if (d == 0) {
            uint32_t run = 1;
            while (i + (int)run < BRICK_N && run < 255) {
                int ii = i + (int)run, zz = ii / (BS*BS), r2 = ii % (BS*BS), yy = r2 / BS, xx = r2 % BS;
                int32_t aa = (xx > 0) ? p[ii - 1] : ((zz > 0) ? p[ii - BS*BS] : 0);
                int32_t bb = (yy > 0) ? p[ii - BS] : ((zz > 0) ? p[ii - BS*BS] : 0);
                int32_t cc = (xx > 0 && yy > 0) ? p[ii - BS - 1] : ((zz > 0) ? p[ii - BS*BS] : 0);
                if ((int32_t)((uint32_t)p[ii] - (uint32_t)med_pred(aa, bb, cc)) != 0) break;
                run++;
            }
            tmp[pos++] = 0; tmp[pos++] = (uint8_t)run; i += (int)run;
        } else {
            uint32_t zz = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
            if (zz > 100000U) big_res++;
            if (zz <= 254U) tmp[pos++] = (uint8_t)zz;
            else { tmp[pos++] = 255; memcpy(tmp + pos, &d, 4); pos += 4; }
            i++;
        }
    }
    bf->data = realloc(bf->data, pos);
    memcpy(bf->data, tmp, pos);
    bf->len = (uint32_t)pos;
    bf->shock_score = (float)big_res / (float)BRICK_N;
}

static void decompress_brick_field(const BrickField* bf, float* dst) {
    if (bf->len == 0) {
        for (int i = 0; i < BRICK_N; i++) dst[i] = bf->const_val;
        return;
    }
    int32_t p[BRICK_N];
    const uint8_t* ptr = bf->data;
    const uint8_t* end = ptr + bf->len;
    int i = 0;
    while (ptr < end && i < BRICK_N) {
        uint8_t tag = *ptr++;
        if (tag == 0) {
            uint8_t run = *ptr++;
            for (int r = 0; r < run; r++) {
                int z = i / (BS*BS), rem = i % (BS*BS), y = rem / BS, x = rem % BS;
                int32_t a = (x > 0) ? p[i - 1] : ((z > 0) ? p[i - BS*BS] : 0);
                int32_t b = (y > 0) ? p[i - BS] : ((z > 0) ? p[i - BS*BS] : 0);
                int32_t c = (x > 0 && y > 0) ? p[i - BS - 1] : ((z > 0) ? p[i - BS*BS] : 0);
                p[i] = med_pred(a, b, c);
                dst[i] = u2f(phi32_inv(p[i]));
                i++;
            }
        } else {
            int32_t d;
            if (tag == 255) { memcpy(&d, ptr, 4); ptr += 4; }
            else { uint32_t zz = tag; d = (int32_t)((zz >> 1) ^ (0U - (zz & 1U))); }
            int z = i / (BS*BS), rem = i % (BS*BS), y = rem / BS, x = rem % BS;
            int32_t a = (x > 0) ? p[i - 1] : ((z > 0) ? p[i - BS*BS] : 0);
            int32_t b = (y > 0) ? p[i - BS] : ((z > 0) ? p[i - BS*BS] : 0);
            int32_t c = (x > 0 && y > 0) ? p[i - BS - 1] : ((z > 0) ? p[i - BS*BS] : 0);
            p[i] = (int32_t)((uint32_t)med_pred(a, b, c) + (uint32_t)d);
            dst[i] = u2f(phi32_inv(p[i]));
            i++;
        }
    }
}

// 3D Rusanov Euler Flux along axis dir (0:X, 1:Y, 2:Z)
static inline void rusanov_3d(const float L[5], const float R[5], int dir, float F[5]) {
    float rL = L[0], uL = L[1]/rL, vL = L[2]/rL, wL = L[3]/rL, EL = L[4];
    float pL = (GAMMA - 1.0f) * (EL - 0.5f * rL * (uL*uL + vL*vL + wL*wL));
    float aL = sqrtf(GAMMA * pL / rL);

    float rR = R[0], uR = R[1]/rR, vR = R[2]/rR, wR = R[3]/rR, ER = R[4];
    float pR = (GAMMA - 1.0f) * (ER - 0.5f * rR * (uR*uR + vR*vR + wR*wR));
    float aR = sqrtf(GAMMA * pR / rR);

    float vnL = (dir==0) ? uL : ((dir==1) ? vL : wL);
    float vnR = (dir==0) ? uR : ((dir==1) ? vR : wR);
    float smax = fmaxf(fabsf(vnL) + aL, fabsf(vnR) + aR);

    float FL[5], FR[5];
    if (dir == 0) {
        FL[0]=rL*uL; FL[1]=rL*uL*uL+pL; FL[2]=rL*uL*vL; FL[3]=rL*uL*wL; FL[4]=(EL+pL)*uL;
        FR[0]=rR*uR; FR[1]=rR*uR*uR+pR; FR[2]=rR*uR*vR; FR[3]=rR*uR*wR; FR[4]=(ER+pR)*uR;
    } else if (dir == 1) {
        FL[0]=rL*vL; FL[1]=rL*uL*vL; FL[2]=rL*vL*vL+pL; FL[3]=rL*vL*wL; FL[4]=(EL+pL)*vL;
        FR[0]=rR*vR; FR[1]=rR*uR*vR; FR[2]=rR*vR*vR+pR; FR[3]=rR*vR*wR; FR[4]=(ER+pR)*vR;
    } else {
        FL[0]=rL*wL; FL[1]=rL*uL*wL; FL[2]=rL*vL*wL; FL[3]=rL*wL*wL+pL; FL[4]=(EL+pL)*wL;
        FR[0]=rR*wR; FR[1]=rR*uR*wR; FR[2]=rR*vR*wR; FR[3]=rR*wR*wR+pR; FR[4]=(ER+pR)*wR;
    }
    for (int f = 0; f < 5; f++) F[f] = 0.5f * (FL[f] + FR[f]) - 0.5f * smax * (R[f] - L[f]);
}

static int bricks_identical(const Euler3DBrick* a, const Euler3DBrick* b) {
    for (int f = 0; f < 5; f++) {
        if (a->f[f].len != 0 || b->f[f].len != 0) return 0;
        if (f2u(a->f[f].const_val) != f2u(b->f[f].const_val)) return 0;
    }
    return 1;
}

static void step_euler_3d_compressed(
    int NX, int NY, int NZ, const Euler3DBrick* cur, Euler3DBrick* nxt, float dt,
    uint64_t* out_active, uint64_t* out_bytes, uint64_t* out_shocks
) {
    uint64_t active = 0;
    #pragma omp parallel for num_threads(8) schedule(dynamic, 1) reduction(+:active)
    for (int bz = 0; bz < NZ; bz++) {
        float cC[5][BRICK_N], cXm[5][BRICK_N], cXp[5][BRICK_N];
        float cYm[5][BRICK_N], cYp[5][BRICK_N], cZm[5][BRICK_N], cZp[5][BRICK_N];
        float nC[5][BRICK_N];

        for (int by = 0; by < NY; by++) for (int bx = 0; bx < NX; bx++) {
            size_t idx = ((size_t)bz * NY + by) * NX + bx;
            const Euler3DBrick* bc = &cur[idx];
            int need = 0;
            for (int f = 0; f < 5; f++) if (bc->f[f].len != 0) need = 1;
            if (!need && bx > 0    && !bricks_identical(bc, &cur[idx - 1])) need = 1;
            if (!need && bx+1 < NX && !bricks_identical(bc, &cur[idx + 1])) need = 1;
            if (!need && by > 0    && !bricks_identical(bc, &cur[idx - NX])) need = 1;
            if (!need && by+1 < NY && !bricks_identical(bc, &cur[idx + NX])) need = 1;
            if (!need && bz > 0    && !bricks_identical(bc, &cur[idx - (size_t)NX*NY])) need = 1;
            if (!need && bz+1 < NZ && !bricks_identical(bc, &cur[idx + (size_t)NX*NY])) need = 1;

            if (!need) {
                for (int f = 0; f < 5; f++) {
                    if (nxt[idx].f[f].data) { free(nxt[idx].f[f].data); nxt[idx].f[f].data = NULL; }
                    nxt[idx].f[f].len = 0; nxt[idx].f[f].const_val = bc->f[f].const_val; nxt[idx].f[f].shock_score = 0.0f;
                }
                continue;
            }
            active++;

            for (int f = 0; f < 5; f++) {
                decompress_brick_field(&bc->f[f], cC[f]);
                if (bx > 0)    decompress_brick_field(&cur[idx - 1].f[f], cXm[f]);
                if (bx+1 < NX) decompress_brick_field(&cur[idx + 1].f[f], cXp[f]);
                if (by > 0)    decompress_brick_field(&cur[idx - NX].f[f], cYm[f]);
                if (by+1 < NY) decompress_brick_field(&cur[idx + NX].f[f], cYp[f]);
                if (bz > 0)    decompress_brick_field(&cur[idx - (size_t)NX*NY].f[f], cZm[f]);
                if (bz+1 < NZ) decompress_brick_field(&cur[idx + (size_t)NX*NY].f[f], cZp[f]);
            }

            for (int z = 0; z < BS; z++) {
                int gz = bz * BS + z;
                for (int y = 0; y < BS; y++) {
                    int gy = by * BS + y;
                    for (int x = 0; x < BS; x++) {
                        int gx = bx * BS + x;
                        int id = (z * BS + y) * BS + x;
                        if (gx==0 || gx==NX*BS-1 || gy==0 || gy==NY*BS-1 || gz==0 || gz==NZ*BS-1) {
                            for (int f=0;f<5;f++) nC[f][id] = cC[f][id];
                            continue;
                        }
                        float U[5], Xm[5], Xp[5], Ym[5], Yp[5], Zm[5], Zp[5];
                        for (int f = 0; f < 5; f++) {
                            U[f]  = cC[f][id];
                            Xm[f] = (x > 0)      ? cC[f][id - 1]      : cXm[f][(z*BS + y)*BS + (BS - 1)];
                            Xp[f] = (x + 1 < BS) ? cC[f][id + 1]      : cXp[f][(z*BS + y)*BS];
                            Ym[f] = (y > 0)      ? cC[f][id - BS]     : cYm[f][(z*BS + (BS - 1))*BS + x];
                            Yp[f] = (y + 1 < BS) ? cC[f][id + BS]     : cYp[f][z*BS*BS + x];
                            Zm[f] = (z > 0)      ? cC[f][id - BS*BS]  : cZm[f][((BS - 1)*BS + y)*BS + x];
                            Zp[f] = (z + 1 < BS) ? cC[f][id + BS*BS]  : cZp[f][y*BS + x];
                        }
                        float FxR[5], FxL[5], FyR[5], FyL[5], FzR[5], FzL[5];
                        rusanov_3d(U, Xp, 0, FxR); rusanov_3d(Xm, U, 0, FxL);
                        rusanov_3d(U, Yp, 1, FyR); rusanov_3d(Ym, U, 1, FyL);
                        rusanov_3d(U, Zp, 2, FzR); rusanov_3d(Zm, U, 2, FzL);
                        for (int f = 0; f < 5; f++) {
                            nC[f][id] = U[f] - dt * ((FxR[f] - FxL[f]) + (FyR[f] - FyL[f]) + (FzR[f] - FzL[f]));
                        }
                    }
                }
            }
            for (int f = 0; f < 5; f++) compress_brick_field(nC[f], &nxt[idx].f[f]);
        }
    }

    uint64_t bytes = 0, shocks = 0;
    size_t tot = (size_t)NX * NY * NZ;
    for (size_t i = 0; i < tot; i++) {
        for (int f = 0; f < 5; f++) bytes += nxt[i].f[f].len;
        if (nxt[i].f[4].shock_score > 0.005f) shocks++;
    }
    *out_active = active; *out_bytes = bytes; *out_shocks = shocks;
}

int main(void) {
    printf("===========================================================================\n");
    printf("  XENO-CFD-3D : 3D NON-LINEAR COMPRESSIBLE EULER SOLVER IN COMPRESSED SPACE\n");
    printf("===========================================================================\n");
    const float dt = 0.05f;

    // PART A: BIT-EXACT PROOF (64 x 64 x 64 3D, 20 steps, 5 conserved fields) vs Naive Uncompressed FP32!
    {
        const int W = 64, NX = W / BS;
        size_t cells = (size_t)W * W * W;
        float* r_cur[5]; float* r_nxt[5];
        for (int f=0;f<5;f++) { r_cur[f] = malloc(cells*4); r_nxt[f] = malloc(cells*4); }

        for (int z=0;z<W;z++) for (int y=0;y<W;y++) for (int x=0;x<W;x++) {
            float d2 = (float)((x-32)*(x-32) + (y-32)*(y-32) + (z-32)*(z-32));
            size_t id = ((size_t)z*W + y)*W + x;
            float p = (d2 < 20.0f) ? 30.0f : 1.0f;
            r_cur[0][id] = (d2 < 20.0f) ? 3.0f : 1.0f;
            r_cur[1][id] = r_cur[2][id] = r_cur[3][id] = 0.0f;
            r_cur[4][id] = p / (GAMMA - 1.0f);
        }

        Euler3DBrick* x_cur = calloc(NX*NX*NX, sizeof(Euler3DBrick));
        Euler3DBrick* x_nxt = calloc(NX*NX*NX, sizeof(Euler3DBrick));
        float tmp[BRICK_N];
        for (int bz=0;bz<NX;bz++) for (int by=0;by<NX;by++) for (int bx=0;bx<NX;bx++) for (int f=0;f<5;f++) {
            for (int z=0;z<BS;z++) for (int y=0;y<BS;y++)
                memcpy(tmp + (z*BS+y)*BS, r_cur[f] + ((bz*BS+z)*W + (by*BS+y))*W + bx*BS, BS*4);
            compress_brick_field(tmp, &x_cur[(bz*NX+by)*NX+bx].f[f]);
        }

        for (int st = 0; st < 20; st++) {
            for (int z=0;z<W;z++) for (int y=0;y<W;y++) for (int x=0;x<W;x++) {
                size_t id = ((size_t)z*W + y)*W + x;
                if (x==0||x==W-1||y==0||y==W-1||z==0||z==W-1) { for (int f=0;f<5;f++) r_nxt[f][id]=r_cur[f][id]; continue; }
                float U[5], Xm[5], Xp[5], Ym[5], Yp[5], Zm[5], Zp[5];
                for (int f=0;f<5;f++) {
                    U[f]=r_cur[f][id]; Xm[f]=r_cur[f][id-1]; Xp[f]=r_cur[f][id+1];
                    Ym[f]=r_cur[f][id-W]; Yp[f]=r_cur[f][id+W]; Zm[f]=r_cur[f][id-W*W]; Zp[f]=r_cur[f][id+W*W];
                }
                float FxR[5],FxL[5],FyR[5],FyL[5],FzR[5],FzL[5];
                rusanov_3d(U,Xp,0,FxR); rusanov_3d(Xm,U,0,FxL);
                rusanov_3d(U,Yp,1,FyR); rusanov_3d(Ym,U,1,FyL);
                rusanov_3d(U,Zp,2,FzR); rusanov_3d(Zm,U,2,FzL);
                for (int f=0;f<5;f++) r_nxt[f][id] = U[f] - dt*((FxR[f]-FxL[f]) + (FyR[f]-FyL[f]) + (FzR[f]-FzL[f]));
            }
            for (int f=0;f<5;f++) { float* t = r_cur[f]; r_cur[f] = r_nxt[f]; r_nxt[f] = t; }
            uint64_t a, b, s;
            step_euler_3d_compressed(NX, NX, NX, x_cur, x_nxt, dt, &a, &b, &s);
            Euler3DBrick* xt = x_cur; x_cur = x_nxt; x_nxt = xt;
        }

        int errs = 0; float* rec = malloc(cells*4);
        for (int f=0;f<5;f++) {
            for (int bz=0;bz<NX;bz++) for (int by=0;by<NX;by++) for (int bx=0;bx<NX;bx++) {
                decompress_brick_field(&x_cur[(bz*NX+by)*NX+bx].f[f], tmp);
                for (int z=0;z<BS;z++) for (int y=0;y<BS;y++)
                    memcpy(rec + ((bz*BS+z)*W + (by*BS+y))*W + bx*BS, tmp + (z*BS+y)*BS, BS*4);
            }
            if (memcmp(r_cur[f], rec, cells*4) != 0) errs++;
        }
        printf("[PART A] 64x64x64 3D Euler CFD (20 steps, 5 fields): mismatches=%d/5 (memcmp==0!)\n", errs);
        free(rec);
        for (int i=0;i<NX*NX*NX;i++) for (int f=0;f<5;f++) { free(x_cur[i].f[f].data); free(x_nxt[i].f[f].data); }
        free(x_cur); free(x_nxt); for (int f=0;f<5;f++) { free(r_cur[f]); free(r_nxt[f]); }
        if (errs) return 1;
    }

    // PART B: 512 x 512 x 512 x 5 fields x 2 = 5.00 GiB 3D Logical Supersonic Blast on 2.0 GiB RAM!
    {
        const int W = 512, NX = W / BS; // 32 x 32 x 32 = 32,768 3D bricks
        size_t nb = (size_t)NX * NX * NX;
        Euler3DBrick* x_cur = calloc(nb, sizeof(Euler3DBrick));
        Euler3DBrick* x_nxt = calloc(nb, sizeof(Euler3DBrick));
        for (size_t i = 0; i < nb; i++) {
            x_cur[i].f[0].const_val = 1.0f;
            x_cur[i].f[4].const_val = 1.0f / (GAMMA - 1.0f);
        }
        float tmp[5][BRICK_N];
        int c = 256, cb = c / BS;
        for (int bz=cb-1;bz<=cb+1;bz++) for (int by=cb-1;by<=cb+1;by++) for (int bx=cb-1;bx<=cb+1;bx++) {
            for (int z=0;z<BS;z++) for (int y=0;y<BS;y++) for (int x=0;x<BS;x++) {
                float d2 = (float)((bx*BS+x-c)*(bx*BS+x-c) + (by*BS+y-c)*(by*BS+y-c) + (bz*BS+z-c)*(bz*BS+z-c));
                int id = (z*BS+y)*BS+x;
                float p = (d2 < 36.0f) ? 100.0f : 1.0f;
                tmp[0][id] = (d2 < 36.0f) ? 4.0f : 1.0f;
                tmp[1][id] = tmp[2][id] = tmp[3][id] = 0.0f;
                tmp[4][id] = p / (GAMMA - 1.0f);
            }
            size_t idx = ((size_t)bz*NX + by)*NX + bx;
            for (int f=0;f<5;f++) compress_brick_field(tmp[f], &x_cur[idx].f[f]);
        }

        double t0 = now_s();
        uint64_t act=0, byt=0, sh=0;
        for (int st = 0; st < 15; st++) {
            step_euler_3d_compressed(NX, NX, NX, x_cur, x_nxt, dt, &act, &byt, &sh);
            Euler3DBrick* xt = x_cur; x_cur = x_nxt; x_nxt = xt;
        }
        double el = now_s() - t0;

        long hwm = peak_rss_kb();
        printf("[PART B] 512x512x512 x 5 x 2 = 5.00 GiB 3D Euler Blast (15 steps) in %.2f ms!\n", el*1e3);
        printf("         Active Bricks=%llu/%zu (%.2f%%) | 3D Shock Radar=%llu bricks | State=%.2f MiB\n",
               (unsigned long long)act, nb, 100.0*act/nb, (unsigned long long)sh, (double)(byt*2)/1048576.0);
        printf("         PEAK RAM (VmHWM)=%.1f MiB for 5,120 MiB Logical (x%.1f Virtual/Peak-RAM!)\n",
               hwm/1024.0, 5120.0 / (hwm/1024.0));

        for (size_t i=0;i<nb;i++) for (int f=0;f<5;f++) { free(x_cur[i].f[f].data); free(x_nxt[i].f[f].data); }
        free(x_cur); free(x_nxt);
    }
    return 0;
}
