// Adversarial voice shield (paper feature #3) driven on real data.
// The shipped demo is a harmonic AR(4) scrubber; its loop is copied verbatim
// and applied both to the shipped two-tone signal (control) and to real Qwen
// BF16 weights as a float32 stream (the model does not fit weights, which is
// the point of the test).
// Build: gcc -O2 -ffp-contract=off bench_voice_shield.c -o bench_voice_shield.exe -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)s);
    if (fread(b, 1, (size_t)s, f) != (size_t)s) { perror(p); exit(1); }
    fclose(f); *n = (size_t)s; return b;
}

// the shipped scrubber, verbatim apart from taking clean/attacked as inputs
static void shield(const float *clean, float *attacked, int N, const int *bad, int nbad) {
    float *sanitized = malloc(N * 4);
    double w1 = 2.0 * M_PI * 180.0 / 16000.0, w2 = 2.0 * M_PI * 360.0 / 16000.0;
    double a1 = 2*cos(w1)+2*cos(w2), a2 = -(2+4*cos(w1)*cos(w2)), a3 = a1, a4 = -1.0;
    memcpy(sanitized, attacked, N * 4);
    int det = 0, fp = 0, clean_untouched = 1;
    double sig2 = 0, err2_atk = 0, err2_san = 0;
    for (int t = 4; t < N; t++) {
        double pred = a1*sanitized[t-1] + a2*sanitized[t-2] + a3*sanitized[t-3] + a4*sanitized[t-4];
        if (fabs((double)sanitized[t] - pred) > 1e-4) {
            sanitized[t] = (float)pred;
            int is_b = 0; for (int k=0; k<nbad; k++) if (bad[k] == t) is_b = 1;
            if (is_b) det++; else fp++;
        } else {
            if (memcmp(&sanitized[t], &clean[t], 4) != 0) clean_untouched = 0;
        }
    }
    for (int t = 0; t < N; t++) {
        sig2 += (double)clean[t] * clean[t];
        double ea = attacked[t] - clean[t], es = sanitized[t] - clean[t];
        err2_atk += ea * ea; err2_san += es * es;
    }
    printf("Scrubbed=%d/%d (FP=%d) | CleanBitExact=%s | SNR: Attacked=%.1f dB -> Sanitized=%.1f dB | kept=%.2f%%\n",
           det, nbad, fp, clean_untouched ? "YES" : "NO",
           10.0 * log10(sig2 / (err2_atk + 1e-30)), 10.0 * log10(sig2 / (err2_san + 1e-30)),
           100.0 * (N - det - fp) / N);
    free(sanitized);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s raw.bin\n", argv[0]); return 1; }
    // control: the shipped two-tone signal
    const int N = 32768;
    float *clean = malloc(N * 4), *attacked = malloc(N * 4);
    double w1 = 2.0 * M_PI * 180.0 / 16000.0, w2 = 2.0 * M_PI * 360.0 / 16000.0;
    for (int t = 0; t < N; t++) clean[t] = (float)(0.5 * sin(w1 * t) + 0.3 * cos(w2 * t));
    memcpy(attacked, clean, N * 4);
    int bad[20];
    for (int k = 0; k < 20; k++) { bad[k] = 500 + k * 1500; attacked[bad[k]] += (k % 2 ? 0.08f : -0.08f); }
    printf("control (synthetic two-tone) : "); shield(clean, attacked, N, bad, 20);

    // real data: Qwen BF16 weights as float32
    size_t rn; uint16_t *w = slurp(argv[1], &rn); size_t n = rn / 2;
    if (n > (size_t)N) n = N;
    float *cw = malloc(n * 4), *aw = malloc(n * 4);
    for (size_t i = 0; i < n; i++) { uint32_t u = (uint32_t)w[i] << 16; memcpy(&cw[i], &u, 4); aw[i] = cw[i]; }
    for (int k = 0; k < 20; k++) aw[500 + k * 1500] += (k % 2 ? 0.08f : -0.08f);
    printf("real weights               : "); shield(cw, aw, (int)n, bad, 20);
    return 0;
}
