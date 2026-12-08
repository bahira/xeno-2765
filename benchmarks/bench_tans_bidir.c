// Bidirectional segmented tANS (paper feature #5) on real Qwen BF16 weights:
// one corrupted byte, 1-way stream vs 16 CRC16-anchored segments.
// The engine is the shipped one: we include 05_bidirectional_tans.c verbatim.
// Build: gcc -O3 -mavx2 -mbmi2 bench_tans_bidir.c -o bench_tans_bidir.exe -lm
#define main demo_main
#include "../usecases/part3/external/features/05_bidirectional_tans.c"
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
    size_t rn; uint16_t *w = slurp(argv[1], &rn); size_t wn = rn / 2;
    const size_t N = 4000, SEG = 250, NSEGS = N / SEG;
    uint8_t *src = malloc(N);
    for (size_t i = 0; i < N; i++) src[i] = (uint8_t)(w[i] >> 7);   // real exponent plane

    TANSModel m; tans_fit(&m, src, N);
    uint8_t *c1 = malloc(N * 2), *scr = malloc(N * 2), *rec1 = malloc(N); uint32_t bp1 = 0;
    size_t len1 = tans_enc(&m, src, N, c1, scr, &bp1);

    uint8_t *cf[16], *rec2 = malloc(N); uint32_t lf[16], bpf[16]; uint16_t crcf[16];
    for (size_t s = 0; s < NSEGS; s++) {
        cf[s] = malloc(SEG * 2); uint8_t tmp[250];
        if (s < NSEGS / 2) memcpy(tmp, src + s * SEG, SEG);
        else for (size_t k = 0; k < SEG; k++) tmp[k] = src[s * SEG + (SEG - 1 - k)];
        lf[s] = (uint32_t)tans_enc(&m, tmp, SEG, cf[s], scr, &bpf[s]);
        uint16_t crc = 0xFFFF;
        for (size_t k = 0; k < SEG; k++) crc = (uint16_t)((crc * 131) ^ src[s * SEG + k]);
        crcf[s] = crc;
    }

    c1[(len1 * 45) / 100] ^= 0xFF;
    cf[7][lf[7] / 2] ^= 0xFF;

    tans_dec(&m, c1, bp1, rec1, N);
    size_t intact1 = 0;
    for (size_t i = 0; i < N; i++) if (rec1[i] == src[i]) intact1++;

    size_t intact2 = 0, bad = 0;
    for (size_t s = 0; s < NSEGS; s++) {
        uint8_t tmp[250];
        tans_dec(&m, cf[s], bpf[s], tmp, SEG);
        if (s < NSEGS / 2) memcpy(rec2 + s * SEG, tmp, SEG);
        else for (size_t k = 0; k < SEG; k++) rec2[s * SEG + (SEG - 1 - k)] = tmp[k];
        uint16_t crc = 0xFFFF;
        for (size_t k = 0; k < SEG; k++) crc = (uint16_t)((crc * 131) ^ rec2[s * SEG + k]);
        if (crc == crcf[s]) { for (size_t k = 0; k < SEG; k++) if (rec2[s * SEG + k] == src[s * SEG + k]) intact2++; }
        else bad++;
    }
    printf("real exp plane, 1-byte corruption: 1-way recovery %.1f%% (%zu/%zu B) vs BiDir-Segmented %.1f%% (%zu/%zu B, %zu/16 seg bad)\n",
           100.0 * intact1 / N, intact1, N, 100.0 * intact2 / N, intact2, N, bad);
    (void)wn;
    return 0;
}
