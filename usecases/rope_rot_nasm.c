// rope_rot_nasm.c - verify and time the NASM rotation against libm.
// Build:
//   nasm -f win64 usecases/rope_rot.asm -o rope_rot.obj
//   gcc -O2 -mavx2 usecases/rope_rot_nasm.c rope_rot.obj -o rope_rot_nasm -lm
//   ./rope_rot_nasm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

typedef int64_t i64;

#define Q 31
#define ONE (1LL << Q)

extern void rope_rot_asm(const i64 *e, int ne, const i64 *o, int no,
                         i64 thQ, i64 PI2Q, double *cs, double *sn);

static const double C6[] = {0.11376879094665995, 0.015217728446675028, 0.0012768558256008688,
                            6.4727901410077486e-05, 1.5856277980479587e-06};
static i64 PI2Q, e6[4], o6[3];

static void init(void)
{
    PI2Q = (i64)llround(M_PI * M_PI * ONE);
    int m = 6;
    e6[0] = ONE;
    for (int j = 1; j <= m / 2; j++)
        e6[j] = (i64)llround(((j & 1) ? -1.0 : 1.0) * C6[2 * j - 2] * pow(M_PI, 2 * j) * ONE);
    o6[0] = ONE / 2;
    for (int j = 1; j <= (m - 1) / 2; j++)
        o6[j] = (i64)llround(((j & 1) ? -1.0 : 1.0) * C6[2 * j - 1] * pow(M_PI, 2 * j) * ONE);
}

static inline i64 mulc(i64 a, i64 b) { return (i64)(((__int128)a * b) >> Q); }

static void rot_c(i64 thQ, double *cs, double *sn)
{
    i64 two_pi = (i64)llround(2 * M_PI * ONE);
    thQ %= two_pi;
    if (thQ > two_pi / 2) thQ -= two_pi;
    if (thQ < -two_pi / 2) thQ += two_pi;
    i64 t2 = mulc(thQ, thQ);
    i64 u = (i64)(((__int128)t2 << Q) / PI2Q);
    i64 E = e6[3], O = o6[2];
    for (int k = 2; k >= 0; k--) E = mulc(E, u) + e6[k];
    for (int k = 1; k >= 0; k--) O = mulc(O, u) + o6[k];
    i64 V = mulc(thQ, O);
    i64 re = mulc(E, E) - mulc(V, V), im = 2 * mulc(E, V), den = mulc(E, E) + mulc(V, V);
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
    i64 two_pi = (i64)llround(2 * M_PI * ONE);

    double easm = 0, ec = 0, ediff = 0;
    for (int i = 0; i < N; i++) {
        i64 thQ = (i64)llround(ang[i] * ONE);
        thQ %= two_pi;
        if (thQ > two_pi / 2) thQ -= two_pi;
        if (thQ < -two_pi / 2) thQ += two_pi;
        double as, ac, cs, cc;
        rope_rot_asm(e6, 4, o6, 3, thQ, PI2Q, &as, &ac);
        rot_c(thQ, &cs, &cc);
        easm = fmax(easm, fmax(fabs(as - cos(ang[i])), fabs(ac - sin(ang[i]))));
        ec = fmax(ec, fmax(fabs(cs - cos(ang[i])), fabs(cc - sin(ang[i]))));
        ediff = fmax(ediff, fmax(fabs(as - cs), fabs(ac - cc)));
    }
    printf("max err vs libm: asm %.2e  C %.2e   max asm-vs-C diff %.2e\n", easm, ec, ediff);

    volatile double sink = 0;
    clock_t t0 = clock();
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < N; i++) {
            double cs, sn; rope_rot_asm(e6, 4, o6, 3, (i64)llround(ang[i] * ONE) % two_pi, PI2Q, &cs, &sn);
            sink += cs + sn;
        }
    double ta = (double)(clock() - t0) / CLOCKS_PER_SEC / (5.0 * N);
    t0 = clock();
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < N; i++) {
            double cs, sn; rot_c((i64)llround(ang[i] * ONE), &cs, &sn);
            sink += cs + sn;
        }
    double tc = (double)(clock() - t0) / CLOCKS_PER_SEC / (5.0 * N);
    t0 = clock();
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < N; i++) { sink += cos(ang[i]) + sin(ang[i]); }
    double tl = (double)(clock() - t0) / CLOCKS_PER_SEC / (5.0 * N);
    printf("ns/rot: asm %.2f  C %.2f  libm sin+cos %.2f  (sink %f)\n", ta * 1e9, tc * 1e9, tl * 1e9, sink);
    return 0;
}
