// xeno_bcj.c - x86 BCJ filter: E8/E9 rel32 -> abs32, bijective mod 2^32.
// Usage: xeno_bcj <binary>        (also writes <binary>.bcj for an external lzma/zlib comparison)
// This is a pre-filter, not a compressor: relative call targets become absolute addresses,
// which clusters the following byte planes for the entropy coder.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

// shortcut: converts every E8/E9 unconditionally (like the paper's check); xz adds a
// target-range heuristic to skip false positives, upgrade if the gain matters.
static size_t bcj_encode(uint8_t *b, size_t n) {
    size_t conv = 0;
    for (size_t i = 0; i + 5 <= n; ) {
        if (b[i] == 0xE8 || b[i] == 0xE9) {
            uint32_t v; memcpy(&v, b + i + 1, 4);
            v += (uint32_t)i + 5;
            memcpy(b + i + 1, &v, 4);
            conv++; i += 5;
        } else i++;
    }
    return conv;
}
static size_t bcj_decode(uint8_t *b, size_t n) {
    size_t conv = 0;
    for (size_t i = 0; i + 5 <= n; ) {
        if (b[i] == 0xE8 || b[i] == 0xE9) {
            uint32_t v; memcpy(&v, b + i + 1, 4);
            v -= (uint32_t)i + 5;
            memcpy(b + i + 1, &v, 4);
            conv++; i += 5;
        } else i++;
    }
    return conv;
}
static double ent(const uint8_t *b, size_t n) {
    uint64_t c[256] = {0};
    for (size_t i = 0; i < n; i++) c[b[i]]++;
    double H = 0;
    for (int s = 0; s < 256; s++) if (c[s]) { double p = (double)c[s] / (double)n; H -= p * log2(p); }
    return H;
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <binary>\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("cannot open %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t n = (size_t)sz;
    uint8_t *raw = malloc(n), *flt = malloc(n), *back = malloc(n);
    if (fread(raw, 1, n, f) != n) { printf("short read\n"); fclose(f); return 1; }
    fclose(f);

    double h0 = ent(raw, n);
    memcpy(flt, raw, n);
    size_t conv = bcj_encode(flt, n);
    double h1 = ent(flt, n);

    memcpy(back, flt, n);
    size_t conv2 = bcj_decode(back, n);
    int ok = memcmp(raw, back, n) == 0;

    char out[1024]; snprintf(out, sizeof out, "%s.bcj", argv[1]);
    FILE *g = fopen(out, "wb"); if (g) { fwrite(flt, 1, n, g); fclose(g); }

    printf("[BCJ x86_64 %s] %zu B | conversions=%zu (%.2f%%) | H0=%.3f -> %.3f b/B | memcmp=%s | decode_conv=%zu\n",
           argv[1], n, conv, 100.0 * conv / n, h0, h1, ok ? "OK" : "FAIL", conv2);
    free(raw); free(flt); free(back);
    return ok ? 0 : 1;
}
