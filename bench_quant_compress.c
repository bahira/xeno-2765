// How well does XENO compress quantized weights? Builds the int8 (per-row scale)
// and int4 (packed nibbles) planes from real Qwen BF16 weights and runs the
// shipped 10-bit tANS on them. The useful number is total storage as a % of the
// original BF16 bytes: quantization ratio x codec ratio.
// Build: gcc -O3 -mavx2 -mbmi2 bench_quant_compress.c -I core -o bench_quant_compress.exe
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "xeno_core.h"

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

static void *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)s);
    if (fread(b, 1, (size_t)s, f) != (size_t)s) { perror(p); exit(1); }
    fclose(f); *n = (size_t)s; return b;
}

static size_t report(const char *name, const uint8_t *plane, size_t n, size_t bf16_bytes) {
    uint8_t *cb = malloc(n * 2 + 4096), *db = malloc(n), *sc = malloc(n * 2);
    double t0 = now_s();
    size_t cl = xeno_tans10_comp(plane, n, cb, sc);
    double te = now_s() - t0;
    t0 = now_s(); xeno_tans10_decomp(cb, n, db); double td = now_s() - t0;
    int ok = memcmp(db, plane, n) == 0;
    printf("%-5s plane %8zu B -> %8zu B  codec %6.2f%%  of BF16 %6.2f%%  enc %6.1f MB/s  dec %6.1f MB/s  roundtrip=%s\n",
           name, n, cl, 100.0 * cl / n, 100.0 * cl / bf16_bytes, n / 1e6 / te, n / 1e6 / td, ok ? "OK" : "FAIL");
    free(cb); free(db); free(sc);
    return cl;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s raw.bin\n", argv[0]); return 1; }
    size_t rn; uint16_t *w = slurp(argv[1], &rn);
    size_t cols = 512, N = rn / 2; if (N > (size_t)16 << 20) N = (size_t)16 << 20;
    N -= N % (cols * 8);   // whole rows, multiple of 8 for the tANS lanes
    size_t rows = N / cols;
    uint8_t *q8 = malloc(N), *q4 = malloc(N / 2);
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *base = w + r * cols;
        float mx = 0;
        for (size_t c = 0; c < cols; c++) { float a = fabsf(xeno_bf16_to_f32(base[c])); if (a > mx) mx = a; }
        float sc = mx / 127.0f; if (sc == 0) sc = 1;
        for (size_t c = 0; c < cols; c++) {
            int q = (int)lrintf(xeno_bf16_to_f32(base[c]) / sc);
            if (q > 127) q = 127; if (q < -127) q = -127;
            q8[r * cols + c] = (uint8_t)(q + 128);
            if (c & 1) q4[(r * cols + c) / 2] |= (uint8_t)(((q + 8) & 0xF) << 4);
            else q4[(r * cols + c) / 2] = (uint8_t)((q + 8) & 0xF);
        }
    }
    printf("real weights %zu (%zu B BF16)\n", N, N * 2);
    size_t raw8 = report("int8", q8, N, N * 2);
    report("int4", q4, N / 2, N * 2);
    // split the int8 byte plane into sign bit and magnitude, coded independently
    uint8_t *ps = malloc(N), *pm = malloc(N);
    for (size_t i = 0; i < N; i++) { ps[i] = q8[i] >> 7; pm[i] = q8[i] & 0x7F; }
    size_t cs = report("sign", ps, N, N * 2);
    size_t cm = report("mag", pm, N, N * 2);
    printf("split : %zu B = %.2f%% of BF16  vs raw byte plane %.2f%%  (%+.2f pt)\n",
           cs + cm, 100.0 * (cs + cm) / (N * 2), 100.0 * raw8 / (N * 2),
           100.0 * ((double)cs + (double)cm - (double)raw8) / (N * 2));

    // contextual: magnitude modelled separately for sign=0 and sign=1 (padded to whole lanes)
    size_t n0 = 0, n1 = 0;
    for (size_t i = 0; i < N; i++) { if (ps[i]) n1++; else n0++; }
    size_t p0 = (n0 + 7) & ~(size_t)7, p1 = (n1 + 7) & ~(size_t)7;
    uint8_t *pm0 = calloc(p0, 1), *pm1 = calloc(p1, 1);
    size_t i0 = 0, i1 = 0;
    for (size_t i = 0; i < N; i++) { if (ps[i]) pm1[i1++] = pm[i]; else pm0[i0++] = pm[i]; }
    size_t c0 = report("m|s0", pm0, p0, N * 2);
    size_t c1 = report("m|s1", pm1, p1, N * 2);
    size_t ctx = cs + c0 + c1 + 8;   // + 2 x uint32 lengths
    printf("contextual: %zu B = %.2f%% of BF16  vs raw %.2f%%  vs split %.2f%%  (%+.2f pt vs raw)\n",
           ctx, 100.0 * ctx / (N * 2), 100.0 * raw8 / (N * 2), 100.0 * (cs + cm) / (N * 2),
           100.0 * ((double)ctx - (double)raw8) / (N * 2));
    return 0;
}
