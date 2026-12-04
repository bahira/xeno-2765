// demo.c - self-check and fidelity of the XENO-Q6 / XENO-Q8 weight format.
// Build: gcc -O2 demo.c -lm -o demo
// Run:   ./demo            (synthetic BF16 weights, realistic exponent spread)
//        ./demo w.bf16     (raw little-endian uint16 BF16 tensor)
#include "xeno_q6q8.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xs(void) { uint64_t x = rs; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return rs = x; }
static inline double uni(void) { return (xs() >> 11) * (1.0 / 9007199254740992.0); }
static inline double gauss(void) {
    double u1 = uni() + 1e-12, u2 = uni();
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

int main(int argc, char **argv) {
    size_t n = 1u << 20;
    uint16_t *bf = malloc(n * 2);
    if (!bf) return 1;

    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { perror("open"); return 1; }
        fseek(f, 0, SEEK_END);
        size_t bytes = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        n = (bytes / 2) & ~(size_t)3;   // multiple of 4 for Q6
        bf = realloc(bf, n * 2);
        if (!bf) return 1;
        if (fread(bf, 2, n, f) != n) return 1;
        fclose(f);
    } else {
        n &= ~(size_t)3;
        for (size_t i = 0; i < n; i++) {
            int e = 127 + (int)lround(gauss() * 2.0);
            if (e < 120) e = 120;
            if (e > 134) e = 134;
            uint16_t s = (uint16_t)(xs() & 1);
            uint16_t m = (uint16_t)(xs() & 0x7F);
            bf[i] = (uint16_t)((s << 15) | (e << 7) | m);
        }
    }

    xq_lut L;
    xq_build_lut(&L, bf, n);
    printf("n=%zu  top-15 exponents:", n);
    for (int c = 0; c < 15; c++) printf(" %u", L.exp_lut[c]);
    printf("\n");

    // Q6
    uint8_t *sm2 = malloc(n / 4);
    uint16_t *exp = malloc(n / 4 * 2);
    xq6_pack(bf, n, &L, sm2, exp);
    double d6 = 0.0, n6 = 0.0, r6 = 0.0, m6 = 0.0;
    for (size_t i = 0; i < n; i++) {
        float q = xq6_decode(sm2[i / 4], exp[i / 4], (int)(i % 4), &L);
        double o = xq_bf16_to_f32(bf[i]);
        d6 += (double)q * o; n6 += (double)q * q; r6 += o * o;
        double e = fabs((double)q - o); if (e > m6) m6 = e;
    }
    // determinism: decode is a pure function of the packed bytes
    for (size_t i = 0; i < n; i += 97)
        assert(xq6_decode(sm2[i / 4], exp[i / 4], (int)(i % 4), &L) == xq6_decode(sm2[i / 4], exp[i / 4], (int)(i % 4), &L));
    printf("Q6  bytes=%zu (%.2f b/w)  cos=%.6f  max|err|=%.4e\n",
           n / 4 * 3, 6.0, d6 / sqrt(n6 * r6), m6);

    // Q8
    uint8_t *q8 = malloc(n);
    xq8_pack(bf, n, &L, q8);
    double d8 = 0.0, n8 = 0.0, r8 = 0.0, m8 = 0.0;
    for (size_t i = 0; i < n; i++) {
        float q = xq8_decode(q8[i], &L);
        double o = xq_bf16_to_f32(bf[i]);
        d8 += (double)q * o; n8 += (double)q * q; r8 += o * o;
        double e = fabs((double)q - o); if (e > m8) m8 = e;
    }
    printf("Q8  bytes=%zu (%.2f b/w)  cos=%.6f  max|err|=%.4e\n",
           n, 8.0, d8 / sqrt(n8 * r8), m8);

    free(bf); free(sm2); free(exp); free(q8);
    return 0;
}
