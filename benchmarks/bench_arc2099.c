// ARC-2099 Q16.16 logistic mixer (paper component) on real Qwen BF16 weights.
// The shipped engine is a scorer, not a coder, so we measure its prediction
// score against the chance baseline (all p=0.5). Engine included verbatim.
// Build: gcc -O3 -mbmi2 bench_arc2099.c -o bench_arc2099.exe -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include "../usecases/xeno_batch/gpr_kern.c"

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
    uint8_t *plane = malloc(n);
    for (size_t i = 0; i < n; i++) plane[i] = (uint8_t)(w[i] >> 7);   // exponent plane
    int32_t lut[257];   // same LUT as batch_g.c #123
    for (int i = 0; i <= 256; i++) {
        double p = 1.0 / (1.0 + exp(-(-8.0 + i * 16.0 / 256.0)));
        lut[i] = (int32_t)llround(p * 65536.0); if (lut[i] < 1) lut[i] = 1; if (lut[i] > 65535) lut[i] = 65535;
    }
    double chance = 1024.0 * n;   // score if every p were 0.5: n*8*32768 >> 8
    // the shipped score is int32 and is meant for 4 KiB calls: chunk and sum in int64
    int64_t s = 0, sr = 0; const size_t CH = 4096;
    uint64_t seed = 0x12345678ULL; uint8_t *rnd = malloc(n);
    for (size_t i = 0; i < n; i++) { seed = seed * 6364136223846793005ULL + 1442695040888963407ULL; rnd[i] = (uint8_t)(seed >> 56); }
    for (size_t off = 0; off + CH <= n; off += CH) {
        s += xeno_gpr_q16_arc_score(plane + off, CH, lut);
        sr += xeno_gpr_q16_arc_score(rnd + off, CH, lut);
    }
    printf("exp plane %zu B\n", n);
    printf("ARC-2099 score : real %.4f x chance   random %.4f x chance\n",
           (double)s / chance, (double)sr / chance);
    return 0;
}
