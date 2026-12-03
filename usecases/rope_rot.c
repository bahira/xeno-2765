// rope_rot.c - RoPE rotation without libm: unitary rational P(i th)/P(-i th) in Q31.
// P(z) = 1 + z/2 + sum c_k z^k, coefficients fitted minimax on [0, pi] (rope_rational.py).
// cos + i sin = ((E^2 - V^2) + 2i E V) / (E^2 + V^2),  V = th O,  u = th^2/pi^2.
// Only int64 (128-bit intermediates), multiplications and two divisions; no sin/cos.
// Build: gcc -O2 -mavx2 usecases/rope_rot.c -o rope_rot -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

typedef int64_t i64;
typedef __int128 i128;
#define Q 31
#define ONE (1LL << Q)

static const double C4[] = {0.10768207938585289, 0.012169296393419345, 0.00064453403822086505};
static const double C6[] = {0.11376879094665995, 0.015217728446675028, 0.0012768558256008688,
                            6.4727901410077486e-05, 1.5856277980479587e-06};

static i64 PI2Q, INV_PI2Q;
static i64 e4[3], o4[2], e6[4], o6[3];

static inline i64 mul(i64 a, i64 b) { return (i64)(((i128)a * b) >> Q); }

static void init(void)
{
    PI2Q = (i64)llround(M_PI * M_PI * ONE);
    INV_PI2Q = (i64)llround((double)ONE / (M_PI * M_PI));
    const double *C = C4; int m = 4;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) { C = C6; m = 6; }
        i64 *e = pass ? e6 : e4, *o = pass ? o6 : o4;
        e[0] = ONE;
        for (int j = 1; j <= m / 2; j++)
            e[j] = (i64)llround(((j & 1) ? -1.0 : 1.0) * C[2 * j - 2] * pow(M_PI, 2 * j) * ONE);
        o[0] = ONE / 2;
        for (int j = 1; j <= (m - 1) / 2; j++)
            o[j] = (i64)llround(((j & 1) ? -1.0 : 1.0) * C[2 * j - 1] * pow(M_PI, 2 * j) * ONE);
    }
}

static inline void rot(const i64 *e, int ne, const i64 *o, int no, i64 thQ, double *cs, double *sn)
{
#ifndef PREREDUCED
    i64 two_pi = (i64)llround(2 * M_PI * ONE);
    thQ %= two_pi;
    if (thQ > two_pi / 2) thQ -= two_pi;
    if (thQ < -two_pi / 2) thQ += two_pi;
#endif
    i64 t2 = (i64)(((i128)thQ * thQ) >> Q);
    i64 u = mul(t2, INV_PI2Q);
    i64 E = e[ne - 1], O = o[no - 1];
    for (int k = ne - 2; k >= 0; k--) E = mul(E, u) + e[k];
    for (int k = no - 2; k >= 0; k--) O = mul(O, u) + o[k];
    i64 V = mul(thQ, O);
    i64 re = mul(E, E) - mul(V, V), im = 2 * mul(E, V), den = mul(E, E) + mul(V, V);
    *cs = (double)re / (double)den;
    *sn = (double)im / (double)den;
}

int main(void)
{
    init();
    const int N = 2000000;
    double *ang = malloc(sizeof(double) * N);
    srand(7);
    for (int i = 0; i < N; i++) ang[i] = ((double)rand() / RAND_MAX) * 8 * M_PI - 4 * M_PI;

    double ec4 = 0, ec6 = 0, elib = 0;
    for (int i = 0; i < N; i++) {
        double cs, sn; i64 thQ = (i64)llround(ang[i] * ONE);
        rot(e4, 3, o4, 2, thQ, &cs, &sn);
        ec4 = fmax(ec4, fmax(fabs(cs - cos(ang[i])), fabs(sn - sin(ang[i]))));
        rot(e6, 4, o6, 3, thQ, &cs, &sn);
        ec6 = fmax(ec6, fmax(fabs(cs - cos(ang[i])), fabs(sn - sin(ang[i]))));
    }
    printf("max err m=4 %.2e  m=6 %.2e\n", ec4, ec6);

    volatile double sink = 0;
    clock_t t0 = clock();
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < N; i++) {
            double cs, sn; rot(e4, 3, o4, 2, (i64)llround(ang[i] * ONE), &cs, &sn); sink += cs + sn;
        }
    double t4 = (double)(clock() - t0) / CLOCKS_PER_SEC / (5.0 * N);
    t0 = clock();
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < N; i++) {
            double cs, sn; rot(e6, 4, o6, 3, (i64)llround(ang[i] * ONE), &cs, &sn); sink += cs + sn;
        }
    double t6 = (double)(clock() - t0) / CLOCKS_PER_SEC / (5.0 * N);
    t0 = clock();
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < N; i++) { sink += cos(ang[i]) + sin(ang[i]); }
    double tl = (double)(clock() - t0) / CLOCKS_PER_SEC / (5.0 * N);
    printf("ns/rot: m=4 %.2f  m=6 %.2f  libm sin+cos %.2f  (sink %f)\n",
           t4 * 1e9, t6 * 1e9, tl * 1e9, sink);
    return 0;
}
