// Fractal-L1 4-table tANS (paper feature #4) on real Qwen BF16 weights.
// The engine is the shipped one: we include 04_fractal_l1_tans.c verbatim and
// only replace its demo main, so nothing is reimplemented.
// Build: gcc -O3 -mavx2 -mbmi2 -fopenmp bench_tans_fractal.c -o bench_tans_fractal.exe -lm
#define main demo_main
#include "../usecases/part3/external/features/04_fractal_l1_tans.c"
#undef main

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
    n -= n % 20;   // tANS codes in groups of 5; keep each of the 4 quarters a multiple of 5
    uint8_t *plane = malloc(n);
    for (size_t i = 0; i < n; i++) plane[i] = (uint8_t)(w[i] >> 7);   // exponent plane (the compressible one)

    // 1. One global table over the whole plane.
    TANSModel mg; tans_fit_f(&mg, plane, n);
    uint8_t *c = malloc(n * 2), *rev = malloc(n * 2), *rec = malloc(n);
    uint32_t bp = 0;
    size_t sg = tans_enc_f(&mg, plane, n, c, rev, &bp);
    double t0 = omp_get_wtime(); tans_dec_f(&mg, c, bp, rec, n); double td = omp_get_wtime() - t0;
    int okg = memcmp(rec, plane, n) == 0;
    free(c); free(rev); free(rec);

    // 2. Fractal: 4 contiguous quarters, one 8 KiB table each (32 KiB, L1).
    const int NT = 4; size_t qn = n / NT; size_t sf = 0;
    TANSModel m4[NT]; uint8_t *cq[NT], *revq[NT]; uint32_t bpq[NT]; size_t ln[NT];
    for (int t = 0; t < NT; t++) {
        size_t off = (size_t)t * qn, len = (t == NT - 1) ? n - off : qn;
        ln[t] = len; tans_fit_f(&m4[t], plane + off, len);
        cq[t] = malloc(len * 2); revq[t] = malloc(len * 2); bpq[t] = 0;
        sf += tans_enc_f(&m4[t], plane + off, len, cq[t], revq[t], &bpq[t]);
        sf += 512;   // table header, counted honestly
    }
    uint8_t *rec4 = malloc(n);
    double td4 = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < NT; t++) tans_dec_f(&m4[t], cq[t], bpq[t], rec4 + (size_t)t * qn, ln[t]);
        double d = omp_get_wtime() - t0; if (d < td4) td4 = d;
    }
    int okf = memcmp(rec4, plane, n) == 0;

    printf("exp plane %zu B\n", n);
    printf("global 1 table : %zu B  %6.2f%%  dec %7.1f MB/s  roundtrip=%s\n", sg, 100.0 * sg / n, n / 1e6 / td, okg ? "OK" : "FAIL");
    printf("fractal 4 table: %zu B  %6.2f%%  dec %7.1f MB/s  roundtrip=%s  (incl. 4x512 B headers)\n", sf, 100.0 * sf / n, n / 1e6 / td4, okf ? "OK" : "FAIL");
    return 0;
}
