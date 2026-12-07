// 10-bit tANS from the shipped core (xeno_tans10_comp/decomp, L=1024, 8 lanes)
// on the two BF16 planes of real Qwen weights, against the 11-bit v6 result.
// Build: gcc -O3 -mavx2 -mbmi2 bench_tans10.c -I core -o bench_tans10.exe
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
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

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s raw.bin\n", argv[0]); return 1; }
    size_t rn; uint16_t *w = slurp(argv[1], &rn); size_t n = rn / 2;
    n -= n % 8;
    uint8_t *pe = malloc(n), *ps = malloc(n);
    for (size_t i = 0; i < n; i++) { pe[i] = (uint8_t)(w[i] >> 7); ps[i] = (uint8_t)(((w[i] >> 8) & 0x80) | (w[i] & 0x7F)); }
    uint8_t *plane[2] = {pe, ps}; const char *name[2] = {"exp", "s+m"};
    size_t tot = 0;
    uint8_t *cb = malloc(n * 2 + 4096), *db = malloc(n), *sc = malloc(n * 2);
    for (int p = 0; p < 2; p++) {
        double t0 = now_s();
        size_t cl = xeno_tans10_comp(plane[p], n, cb, sc);
        double te = now_s() - t0;
        double td = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            t0 = now_s(); xeno_tans10_decomp(cb, n, db); double d = now_s() - t0; if (d < td) td = d;
        }
        int ok = memcmp(db, plane[p], n) == 0;
        printf("%-4s %zu -> %zu B  %6.2f%%  enc %7.1f MB/s  dec %7.1f MB/s  roundtrip=%s\n",
               name[p], n, cl, 100.0 * cl / n, n / 1e6 / te, n / 1e6 / td, ok ? "OK" : "FAIL");
        tot += cl + 512;
    }
    printf("total: %zu -> %zu B  %.2f%%  (10-bit tANS, 2 planes, model included; 11-bit v6 zero-aware was 66.39%%)\n",
           rn, tot, 100.0 * tot / rn);
    return 0;
}
