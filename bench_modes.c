// Individual modes of the shipped core (m1, m2, m4, m5) on real Qwen BF16 weight
// bytes, each with roundtrip. m3 is the RGB-image mode and needs W x H x 3, so it
// is skipped. Build: gcc -O3 -mavx2 -mbmi2 bench_modes.c -I core -o bench_modes.exe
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
    size_t N = rn; if (N > (size_t)8 << 20) N = (size_t)8 << 20;
    N -= N % 96;
    uint8_t *cb = malloc(N * 2 + 4096), *db = malloc(N), *wk = malloc(N * 6 + 65536);
    double t0; size_t cl; double t1;

    // m1 is only for K <= 16 (the dispatcher's gate) and crashes on 256-symbol weight bytes.
    t0 = now_s(); printf("m2 running...\n"); fflush(stdout); cl = xeno_enc_m2((const int32_t *)in, N / 4, cb, wk); t1 = now_s() - t0;
    xeno_dec_m2(cb, N / 4, (int32_t *)db, wk);
    printf("m2 : %zu -> %zu B  %6.2f%%  enc %6.1f MB/s  roundtrip=%s\n", N, cl, 100.0 * cl / N, N / 1e6 / t1, memcmp(in, db, N) == 0 ? "OK" : "FAIL");

    t0 = now_s(); printf("m4 running...\n"); fflush(stdout); cl = xeno_enc_m4(in, N, cb); t1 = now_s() - t0;
    xeno_dec_m4(cb, cl, db);
    printf("m4 : %zu -> %zu B  %6.2f%%  enc %6.1f MB/s  roundtrip=%s\n", N, cl, 100.0 * cl / N, N / 1e6 / t1, memcmp(in, db, N) == 0 ? "OK" : "FAIL");

    t0 = now_s(); printf("m5 running...\n"); fflush(stdout); cl = xeno_enc_m5((const float *)in, N / 4, cb, wk); t1 = now_s() - t0;
    xeno_dec_m5(cb, N / 4, (float *)db, wk);
    printf("m5 : %zu -> %zu B  %6.2f%%  enc %6.1f MB/s  roundtrip=%s\n", N, cl, 100.0 * cl / N, N / 1e6 / t1, memcmp(in, db, N) == 0 ? "OK" : "FAIL");
    return 0;
}
