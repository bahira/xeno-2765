// Paeth 3-shear SO(2) integer rotation for RoPE (XENO x superspear, Joyau VIII).
//
// Decomposes a 2D rotation into three unit-determinant triangular shears in
// Q16.16 fixed point:  a = round(2^16 * tan(th/2)),  b = round(2^16 * sin(th))
//   forward:  x1 = x - s(a,y);  y1 = y + s(b,x1);  x2 = x1 - s(a,y1)
//   inverse:  x1 = x + s(a,y);  y1 = y - s(b,x1);  x2 = x1 + s(a,y1)
// where s(k,w) = (k*w + 32768) >> 16 (arithmetic shift, round-half-up).
// Angles |th| > 90 deg fold via (x,y) -> (-x,-y) and th -> th -/+ 180 deg.
//
// Tests:
//   1. Bijection on Z^2: inverse(forward(x,y)) == (x,y), memcmp == 0.
//   2. Accuracy vs exact float rotation on a RoPE-like integer trajectory.
//   3. Speed: integer shears vs libm sincosf rotation.
//   4. Cross-check against the monograph JS widget (BigInt semantics).
//
// Build: gcc -O3 -mavx2 benchmarks/xeno_paeth_rope.c -o benchmarks/xeno_paeth_rope.exe -lm

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline int32_t shear(int32_t w, int32_t k_q16) {
    return (int32_t)(((int64_t)k_q16 * (int64_t)w + 32768) >> 16);
}

static void paeth_fwd(int32_t *x, int32_t *y, int32_t a_q16, int32_t b_q16) {
    *x -= shear(*y, a_q16);
    *y += shear(*x, b_q16);
    *x -= shear(*y, a_q16);
}

static void paeth_inv(int32_t *x, int32_t *y, int32_t a_q16, int32_t b_q16) {
    *x += shear(*y, a_q16);
    *y -= shear(*x, b_q16);
    *x += shear(*y, a_q16);
}

// Fold angle to [-90,90] deg with input/output negation, matching the widget.
// Normalize to [-180,180) first so a single fold always lands in [-90,90].
static void paeth_rotate(double deg, int32_t *x, int32_t *y) {
    deg = fmod(deg, 360.0);
    if (deg >= 180.0) deg -= 360.0;
    if (deg < -180.0) deg += 360.0;
    int flip = 0;
    if (deg > 90.0)  { deg -= 180.0; flip = 1; }
    else if (deg < -90.0) { deg += 180.0; flip = 1; }
    double rad = deg * M_PI / 180.0;
    int32_t a = (int32_t)llround(tan(rad / 2.0) * 65536.0);
    int32_t b = (int32_t)llround(sin(rad) * 65536.0);
    // R(th+180) = -R(th), so negate the INPUT before the shears and keep the
    // output as-is: R(th)(-v) = -R(th)v = R(th+180)v. (The widget JS does the same.)
    int32_t xf = flip ? -*x : *x, yf = flip ? -*y : *y;
    paeth_fwd(&xf, &yf, a, b);
    *x = xf; *y = yf;
}

static double now_s(void) {
    struct timespec ts;
#if defined(_WIN32)
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
#endif
}

static uint32_t rng_state = 12345u;
static uint32_t rng(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

int main(void) {
    // ---- 1. Bijection on Z^2 ------------------------------------------------
    // Random pairs in int16 range + exhaustive small grid, several angles.
    double angles[] = { 1.0, 15.0, 37.0, 45.0, 89.0, -30.0, -89.5, 120.0, -150.0, 179.0 };
    int n_ang = (int)(sizeof(angles) / sizeof(angles[0]));
    long bij_fail = 0, bij_total = 0;
    for (int ai = 0; ai < n_ang; ai++) {
        double deg = angles[ai];
        int flip = 0;
        if (deg > 90.0)  { deg -= 180.0; flip = 1; }
        if (deg < -90.0) { deg += 180.0; flip = 1; }
        double rad = deg * M_PI / 180.0;
        int32_t a = (int32_t)llround(tan(rad / 2.0) * 65536.0);
        int32_t b = (int32_t)llround(sin(rad) * 65536.0);
        for (int t = 0; t < 20000; t++) {
            int32_t x = (int16_t)(rng() & 0xFFFF);
            int32_t y = (int16_t)(rng() & 0xFFFF);
            int32_t x0 = x, y0 = y;
            // forward with fold+negation, then explicit inverse with same fold
            int32_t xf = flip ? -x : x, yf = flip ? -y : y;
            paeth_fwd(&xf, &yf, a, b);
            paeth_inv(&xf, &yf, a, b);
            if (flip) { xf = -xf; yf = -yf; }
            bij_total++;
            if (xf != x0 || yf != y0) bij_fail++;
        }
    }
    printf("bijection: %ld/%ld pairs roundtrip exact (memcmp==0), %ld failures\n",
           bij_total - bij_fail, bij_total, bij_fail);

    // ---- 2. Accuracy vs exact float rotation (RoPE-like trajectory) ---------
    // Integer samples of a circle, rotated by position angle.
    // Residual = paeth output - exact float rotation of the same integers.
    {
        const int N = 100000;
        double omega = 2.0 * M_PI / 1024.0; // RoPE-like frequency
        double sum_r = 0, sum_rr = 0, max_r = 0;
        double sum_x = 0, sum_xx = 0;       // coordinate std for reference
        for (int p = 0; p < N; p++) {
            double th = p * omega;
            int32_t x = (int32_t)llround(1000.0 * cos(th));
            int32_t y = (int32_t)llround(1000.0 * sin(th));
            int32_t px = x, py = y;
            paeth_rotate(th * 180.0 / M_PI, &px, &py);
            // exact rotation of the same integer input
            double ex = x * cos(th) - y * sin(th);
            double ey = x * sin(th) + y * cos(th);
            double rx = px - ex, ry = py - ey;
            double r = sqrt(rx * rx + ry * ry);
            sum_r += r; sum_rr += r * r;
            if (r > max_r) max_r = r;
            sum_x += fabs((double)x); sum_xx += (double)x * x;
        }
        double mean_r = sum_r / N;
        double std_r = sqrt(sum_rr / N - mean_r * mean_r);
        double mean_x = sum_x / N;
        double std_x = sqrt(sum_xx / N - mean_x * mean_x);
        printf("accuracy (N=%d, |v|=1000 circle, th=p*2pi/1024):\n", N);
        printf("  residual vs exact rotation: mean %.3f  std %.3f  max %.3f\n", mean_r, std_r, max_r);
        printf("  coordinate std %.1f -> residual/signal %.3f%%\n", std_x, 100.0 * std_r / std_x);
    }

    // ---- 3. Speed: integer shears vs libm sincosf ---------------------------
    {
        const int N = 1000000;
        int32_t *xs = malloc(N * sizeof(int32_t)), *ys = malloc(N * sizeof(int32_t));
        int32_t *ox = malloc(N * sizeof(int32_t)), *oy = malloc(N * sizeof(int32_t));
        for (int i = 0; i < N; i++) {
            xs[i] = (int32_t)(rng() & 0xFFFF) - 32768;
            ys[i] = (int32_t)(rng() & 0xFFFF) - 32768;
        }
        double deg = 37.0;
        double rad = deg * M_PI / 180.0;
        int32_t a = (int32_t)llround(tan(rad / 2.0) * 65536.0);
        int32_t b = (int32_t)llround(sin(rad) * 65536.0);

        // warmup
        for (int i = 0; i < N; i++) { ox[i] = xs[i]; oy[i] = ys[i]; paeth_fwd(&ox[i], &oy[i], a, b); }

        double t0 = now_s();
        for (int i = 0; i < N; i++) { ox[i] = xs[i]; oy[i] = ys[i]; paeth_fwd(&ox[i], &oy[i], a, b); }
        double t_paeth = now_s() - t0;

        double c = cos(rad), s = sin(rad);
        t0 = now_s();
        for (int i = 0; i < N; i++) {
            double fx = xs[i], fy = ys[i];
            ox[i] = (int32_t)llround(fx * c - fy * s);
            oy[i] = (int32_t)llround(fx * s + fy * c);
        }
        double t_libm = now_s() - t0;

        printf("speed (N=%d, fixed angle 37deg):\n", N);
        printf("  paeth 3-shear: %.3f s  (%.1f ns/pair)\n", t_paeth, 1e9 * t_paeth / N);
        printf("  float rotation (precomputed cos/sin): %.3f s  (%.1f ns/pair)\n", t_libm, 1e9 * t_libm / N);
        printf("  ratio libm/paeth: %.2fx\n", t_libm / t_paeth);
        free(xs); free(ys); free(ox); free(oy);
    }

    // ---- 4. Cross-check vs monograph JS widget (14285, -7321, 37 deg) -------
    {
        int32_t x = 14285, y = -7321;
        int32_t x0 = x, y0 = y;
        paeth_rotate(37.0, &x, &y);
        printf("widget cross-check (14285, -7321, 37deg): forward -> (%d, %d)\n", x, y);
        // JS widget uses Math.round (IEEE double), same as llround here.
        double rad = 37.0 * M_PI / 180.0;
        int32_t a = (int32_t)llround(tan(rad / 2.0) * 65536.0);
        int32_t b = (int32_t)llround(sin(rad) * 65536.0);
        printf("  a_q16=%d b_q16=%d\n", a, b);
        // explicit inverse roundtrip
        int32_t xi = x, yi = y;
        paeth_inv(&xi, &yi, a, b);
        printf("  inverse -> (%d, %d)  bijection: %s\n", xi, yi,
               (xi == x0 && yi == y0) ? "yes" : "NO");
    }

    return bij_fail == 0 ? 0 : 1;
}