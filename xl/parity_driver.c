/* Parity driver for xl/xeno_kernels.xl: calls the XL kernels and an FP64 brute-force
   reference on the same deterministic data, prints the max errors. */
#include <stdio.h>
#include <math.h>
#include "xeno_kernels.c"

static unsigned st = 12345u;
static float rnd(void) {
    st = st * 1664525u + 1013904223u;
    return (float)((st >> 8) & 0xFFFF) / 65535.0f - 0.5f;
}

int main(void) {
    float x[8], K[256 * 8], u[256], Dstar[8], stats[4];
    for (int k = 0; k < 8; k++) x[k] = 2.0f * rnd();
    for (int i = 0; i < 256 * 8; i++) K[i] = 2.0f * rnd();
    for (int i = 0; i < 256; i++) u[i] = 4.0f * rnd();

    float sigma = 0.3f;
    float beta = 1.0f / (sigma * sigma);
    xl_denoise(x, K, Dstar, stats, sigma);

    double m = -1e300;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * beta * d2;
        if (s > m) m = s;
    }
    double W = 0, E = 0, Ds[8] = {0};
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * beta * d2, w = exp(s - m);
        W += w; E += w * (m - s);
        for (int k = 0; k < 8; k++) Ds[k] += w * K[i * 8 + k];
    }
    for (int k = 0; k < 8; k++) Ds[k] /= W;
    double lnZ = m + log(W), S = log(W) + E / W;

    double eD = 0;
    for (int k = 0; k < 8; k++) if (fabs(Dstar[k] - Ds[k]) > eD) eD = fabs(Dstar[k] - Ds[k]);
    printf("denoise: D* err %.3e | lnZ err %.3e | S err %.3e | Neff XL %.4f ref %.4f\n",
           eD, fabs(stats[0] - lnZ), fabs(stats[1] - S), stats[2], exp(S));

    float bb = 180.0f;
    float ux = xl_mppi_control(x, K, u, bb);
    double mm = -1e300;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double s = -0.5 * bb * d2;
        if (s > mm) mm = s;
    }
    double WW = 0, U = 0;
    for (int i = 0; i < 256; i++) {
        double d2 = 0;
        for (int k = 0; k < 8; k++) { double t = x[k] - K[i * 8 + k]; d2 += t * t; }
        double w = exp(-0.5 * bb * d2 - mm);
        WW += w; U += w * u[i];
    }
    printf("mppi: u* XL %.6f ref %.6f | err %.3e\n", ux, U / WW, fabs(ux - U / WW));

    float ub = xl_ub_ball(x, K, 1.5f, bb);
    double qn = 0, mn = 0, dot = 0;
    for (int k = 0; k < 8; k++) { qn += x[k] * x[k]; mn += K[k] * K[k]; dot += x[k] * K[k]; }
    double d2 = qn - 2 * dot + mn; if (d2 < 0) d2 = 0;
    double d = sqrt(d2) - 1.5; if (d < 0) d = 0;
    printf("ub_ball: XL %.6f ref %.6f | err %.3e\n", ub, -0.5 * bb * d * d, fabs(ub - (-0.5 * bb * d * d)));
    return 0;
}
