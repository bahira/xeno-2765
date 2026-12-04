// bench_host.c - native Windows timing of xeno_decompress_auto on payload.xn27
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "xeno_core.h"

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "payload.xn27";
    int N = argc > 2 ? atoi(argv[2]) : 20000;
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    static uint8_t in[1 << 20], out[8192];
    size_t clen = fread(in, 1, sizeof in, f);
    fclose(f);

    size_t n = xeno_decompress_auto(in, clen, out);   // warm-up
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < N; i++) n = xeno_decompress_auto(in, clen, out);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double dt = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
    printf("native: %d decodes of %zu bytes -> %.0f ns/decode, %.1f MiB/s (out %zu)\n",
           N, clen, dt / N * 1e9, (double)n * N / dt / 1048576.0, n);
    return 0;
}
