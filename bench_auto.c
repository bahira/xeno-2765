// The shipped auto-mode dispatcher (xeno_compress_auto / xeno_decompress_auto,
// modes 1-5) on a slice of real Qwen BF16 weights. Ratio, chosen mode, roundtrip.
// Build: gcc -O3 -mavx2 -mbmi2 bench_auto.c -I core -o bench_auto.exe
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
    size_t rn; uint8_t *in = slurp(argv[1], &rn);
    size_t N = rn; if (N > (size_t)16 << 20) N = (size_t)16 << 20;
    N -= N % 96;   // divisible by 3, 4 and 8 so every auto mode is legal
    uint8_t *cb = malloc(N * 2 + 4096), *db = malloc(N);
    uint8_t mode = 0;
    double t0 = now_s();
    size_t cl = xeno_compress_auto(in, N, cb, &mode);
    double te = now_s() - t0;
    t0 = now_s();
    size_t dl = xeno_decompress_auto(cb, cl, db);
    double td = now_s() - t0;
    int ok = (dl == N) && memcmp(in, db, N) == 0;
    printf("auto : %zu -> %zu B  %.2f%%  mode=%u  enc %.1f MB/s  dec %.1f MB/s  roundtrip=%s\n",
           N, cl, 100.0 * cl / N, mode, N / 1e6 / te, N / 1e6 / td, ok ? "OK" : "FAIL");
    return 0;
}
