// bench_block_context.c - block-context model for int8 KV planes (issue #27).
//
// Reads raw int8 planes (produced by real-kv-validation/extract_k_i8.py from the
// real Qwen KV tensors) and codes them with the shipped tANS10 under different
// block contexts, reporting the MEASURED ratio (each context carries its own
// normalized table, so table overhead is included):
//
//   flat      : one model for the whole plane (the ~91.7% baseline)
//   order-1   : context = previous byte (256 models)
//   dim       : context = i % 64 (64 models, one per head dimension)
//   dim x hi4 : context = (i % 64) * 16 + (previous byte >> 4) (1024 models)
//
// Also prints the ideal H0/H1/H2 floors so the measured ratio can be compared
// to what a context model could ever reach.
//
// Build: gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp -I core benchmarks/bench_block_context.c -o benchmarks/bench_block_context.exe -lm
// Run:   bench_block_context.exe <plane.bin> [name]

#include "xeno_core.h"

static int ctx_of(const uint8_t *p, size_t i, int mode) {
    uint8_t prev = i ? p[i - 1] : 0;
    switch (mode) {
    case 0: return 0;
    case 1: return prev;
    case 2: return (int)(i % 64);
    default: return (int)((i % 64) * 16 + (prev >> 4));
    }
}

static size_t ctx_tans(const char *name, const uint8_t *p, size_t n, int mode) {
    int NC = mode == 0 ? 1 : mode == 1 ? 256 : mode == 2 ? 64 : 1024;
    size_t *cnt = calloc(NC, sizeof(size_t));
    for (size_t i = 0; i < n; i++) cnt[ctx_of(p, i, mode)]++;
    size_t *off = malloc(NC * sizeof(size_t)), acc = 0;
    for (int c = 0; c < NC; c++) { off[c] = acc; acc += cnt[c]; }
    size_t *pos = malloc(NC * sizeof(size_t));
    memcpy(pos, off, NC * sizeof(size_t));
    uint8_t *buf = malloc(n);
    for (size_t i = 0; i < n; i++) { int c = ctx_of(p, i, mode); buf[pos[c]++] = p[i]; }

    uint8_t *cb = malloc(n * 2 + 4096), *sc = malloc(n * 2);
    size_t tot = 0; int roundtrip_ok = 1;
    for (int c = 0; c < NC; c++) {
        if (!cnt[c]) continue;
        // tANS10 codes groups of 8 and ignores the tail: pad to a multiple of 8.
        size_t m = cnt[c], mp = (m + 7) & ~(size_t)7;
        const uint8_t *src = buf + off[c];
        uint8_t *pad = NULL;
        if (mp != m) {
            pad = malloc(mp);
            memcpy(pad, src, m);
            memset(pad + m, src[m - 1], mp - m);
            src = pad;
        }
        size_t cl = xeno_tans10_comp(src, mp, cb, sc);
        tot += cl;
        uint8_t *db = malloc(mp);
        xeno_tans10_decomp(cb, mp, db);
        if (memcmp(db, buf + off[c], m) != 0) roundtrip_ok = 0;
        free(db); free(pad);
    }
    const char *mname = mode == 0 ? "flat" : mode == 1 ? "order-1" : mode == 2 ? "dim" : "dim x hi4";
    printf("  %-8s %-9s %4d ctx  %9zu B  ratio %6.2f%%  roundtrip=%s\n",
           name, mname, NC, tot, 100.0 * tot / n, roundtrip_ok ? "OK" : "FAIL");
    free(cnt); free(off); free(pos); free(buf); free(cb); free(sc);
    return tot;
}

// Ideal conditional entropy floors H0 (flat), H1 (previous byte), H2 (two previous bytes).
static void entropy_floor(const char *name, const uint8_t *p, size_t n) {
    static double c1[256][256];
    static uint32_t c2[65536][256];
    double c0[256] = {0};
    memset(c1, 0, sizeof c1); memset(c2, 0, sizeof c2);
    for (size_t i = 0; i < n; i++) {
        uint8_t v = p[i], a = i >= 1 ? p[i - 1] : 0;
        c0[v]++; c1[a][v]++;
        if (i >= 2) c2[(uint16_t)((p[i - 1] << 8) | p[i - 2])][v]++;
    }
    double h0 = 0, h1 = 0, h2 = 0;
    for (int s = 0; s < 256; s++) if (c0[s]) { double q = c0[s] / n; h0 -= q * log2(q); }
    for (int a = 0; a < 256; a++) {
        double na = 0; for (int s = 0; s < 256; s++) na += c1[a][s];
        if (!na) continue;
        for (int s = 0; s < 256; s++) if (c1[a][s]) { double q = c1[a][s] / na; h1 -= (na / n) * q * log2(q); }
    }
    for (int b = 0; b < 65536; b++) {
        double nb = 0; for (int s = 0; s < 256; s++) nb += c2[b][s];
        if (!nb) continue;
        for (int s = 0; s < 256; s++) if (c2[b][s]) { double q = c2[b][s] / nb; h2 -= (nb / n) * q * log2(q); }
    }
    printf("  %-8s ideal H0 %5.3f  H1 %5.3f  H2 %5.3f bits -> floors %5.2f%% %5.2f%% %5.2f%%\n",
           name, h0, h1, h2, 100 * h0 / 8, 100 * h1 / 8, 100 * h2 / 8);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <plane.bin> [name]\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *p = malloc(sz);
    if (fread(p, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    const char *name = argc > 2 ? argv[2] : "plane";
    printf("%s: %ld bytes int8\n", name, sz);
    entropy_floor(name, p, sz);
    for (int m = 0; m < 4; m++) ctx_tans(name, p, sz, m);
    free(p);
    return 0;
}
