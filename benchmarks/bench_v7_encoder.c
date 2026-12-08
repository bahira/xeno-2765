// Features #1 (AVX2 v7 encoder, scalar vs AVX2) and #2 (DDP gradsync over a
// simulated 10 GbE link) on real Qwen BF16 weights. The engine is the shipped
// xeno.h, included verbatim; only the driver changes.
// Build: gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp bench_v7_encoder.c -o bench_v7_encoder.exe -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>
#include "../usecases/part3/external/xeno.h"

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
    size_t rn; uint16_t *w = slurp(argv[1], &rn);
    size_t N = rn / 2; if (N > (size_t)16 << 20) N = (size_t)16 << 20;   // 32 MiB, as the shipped demo
    uint16_t *w_rec = malloc(N * 2);

    uint8_t top15[16], e2c[256];
    xeno_v7_find_top15(w, N, top15, e2c);
    uint8_t *codes = malloc(N / 2 + 64), *sm = malloc(N + 64);
    size_t cap = N / 50 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);

    // #1 scalar OpenMP encode.
    double best_sc = 1e9;
    for (int r = 0; r < 5; r++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i += 2) {
            uint16_t w0 = w[i], w1 = w[i+1];
            codes[i>>1] = e2c[(w0>>7)&0xFF] | (e2c[(w1>>7)&0xFF] << 4);
            sm[i] = ((w0>>8)&0x80) | (w0&0x7F);
            sm[i+1] = ((w1>>8)&0x80) | (w1&0x7F);
        }
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_sc) best_sc = t1 - t0;
    }

    // #1 AVX2 vectorized encode.
    double best_avx = 1e9; size_t ne = 0;
    for (int r = 0; r < 8; r++) {
        double t0 = omp_get_wtime();
        ne = xeno_v7_encode_avx2(w, N, top15, e2c, codes, sm, ei, ev, cap);
        double t1 = omp_get_wtime();
        if (t1 - t0 < best_avx) best_avx = t1 - t0;
    }
    double td0 = omp_get_wtime();
    xeno_v7_decode_avx2(codes, sm, top15, N, ei, ev, ne, w_rec);
    double t_dec = omp_get_wtime() - td0;
    int ok = (memcmp(w, w_rec, N * 2) == 0);
    double gb = (N * 2.0) / 1e9;
    printf("real weights N=%zu (32 MiB class)\n", N);
    printf("#1 encoder : Scalar=%.2f GB/s vs AVX2=%.2f GB/s (%.2fx) | exc=%zu | memcmp=%s\n",
           gb / best_sc, gb / best_avx, best_sc / best_avx, ne, ok ? "OK (0)" : "FAIL");

    // #2 the same encode as a gradient all-reduce over a simulated 10 GbE link.
    size_t comp_bytes = N / 2 + N + ne * 4 + 32;
    double raw_10g = (N * 2.0) / 1.25e9;
    double xeno_10g = best_avx + (comp_bytes / 1.25e9) + t_dec;
    printf("#2 gradsync: Ratio=%.2f%% (exc=%zu) | Enc=%.2f ms, Dec=%.2f ms | 10GbE AllReduce: Raw=%.2f ms vs XENO=%.2f ms (%.2fx) | memcmp=%s\n",
           100.0 * comp_bytes / (N * 2.0), ne, best_avx * 1000.0, t_dec * 1000.0,
           raw_10g * 1000.0, xeno_10g * 1000.0, raw_10g / xeno_10g, ok ? "OK (0)" : "FAIL");
    return 0;
}
