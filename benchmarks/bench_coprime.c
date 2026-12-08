// Coprime-Cipher (paper feature #1) on real Qwen BF16 weights: the tANS spread
// delta is the key. Engine included verbatim from the shipped source.
// Build: gcc -O3 -mavx2 -mbmi2 -fopenmp bench_coprime.c -o bench_coprime.exe -lm
#define main demo_main
#include "../usecases/part3/external/coprime_cipher_stego.c"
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
    n -= n % 5;
    uint8_t *plane = malloc(n), *rec_ok = malloc(n), *rec_bad = malloc(n);
    for (size_t i = 0; i < n; i++) plane[i] = (uint8_t)((w[i] >> 7) & 0xFF);
    uint64_t cnt[256] = {0}; for (size_t i = 0; i < n; i++) cnt[plane[i]]++;

    TANSModel m_ok, m_bad;
    tans_build_delta(&m_ok, cnt, n, 1397);   // secret key
    tans_build_delta(&m_bad, cnt, n, 1399);  // wrong key (1-bit off)

    uint8_t *cipher = malloc(n * 2), *scr = malloc(n * 2); uint32_t ibp = 0;
    size_t clen = tans_enc(&m_ok, plane, n, cipher, scr, &ibp);
    tans_dec(&m_ok, cipher, ibp, rec_ok, n);
    tans_dec(&m_bad, cipher, ibp, rec_bad, n);

    size_t match = 0; for (size_t i = 0; i < n; i++) if (plane[i] == rec_bad[i]) match++;
    printf("exp plane %zu B, cipher %zu B (%.2f%%)\n", n, clen, 100.0 * clen / n);
    printf("correct key d=1397 : memcmp=%s  H(cipher)=%.4f b/B\n", memcmp(plane, rec_ok, n) == 0 ? "OK (0)" : "FAIL", shannon_entropy(cipher, clen));
    printf("wrong key   d=1399 : byte_match=%.2f%%  H(dec)=%.2f b/B\n", 100.0 * match / n, shannon_entropy(rec_bad, n));
    return 0;
}
