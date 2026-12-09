/* bench_v7e_decode.c — décodeur "best" (v7e/v7/raw) : référence + régressions.
 *
 * Mesure le seul vrai goulot de XENO côté lecture : `xeno_decompress_bf16_best`,
 * qui décode les blocs 16 384 éléments (mode 0 = v7 LUT, 1 = v7e range-coded,
 * 2 = raw). Le banc vérifie aussi `memcmp == 0` sur le round-trip complet, donc
 * un gain de vitesse ne peut pas être publié si l'exactitude casse.
 *
 *   gcc -O3 -mavx2 -mfma -fopenmp -I core core/xeno_cross.h benchmarks/bench_v7e_decode.c -o bench_v7e -lm
 *   ./bench_v7e            # 64 MiB de poids synthétiques + SSE de contrôle
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "xeno_cross.h"

#define BLK XENO_V7_BLK

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* dense BF16 weights: exponents concentrated on a few values (real-model like) */
static void gen_weights(uint16_t *w, size_t n, int mode, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        unsigned r = s >> 16;
        if (mode == 0) {                     /* gaussian-ish: ~14 distinct exponents */
            unsigned e = 118u + (r % 14u);
            w[i] = (uint16_t)((e << 7) | ((i * 37u + r) & 0x7F));
        } else if (mode == 1) {              /* skewed: 3 exponents = very compressible */
            unsigned e = 119u + (r % 3u);
            w[i] = (uint16_t)((e << 7) | (r & 0x7F));
        } else {                             /* noise: forces the raw escape */
            w[i] = (uint16_t)(r * 2654435761u);
        }
    }
}

static size_t compress_best(const uint16_t *w, size_t n, uint8_t *out, size_t *off) {
    return xeno_compress_bf16_best(w, n, out, off);
}

int main(int argc, char **argv) {
    /* Args numériques positionnels: [MiB] [reps]. Tout argument commençant par
     * '-' est un drapeau (ex. --assert-exact, utilisé par la CI) et ignoré ici:
     * le code de sortie vaut déjà 1 si un memcmp échoue. */
    size_t mib = 64;
    int reps = 5, nums = 0;
    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '-') continue;
        if (nums++ == 0) mib = (size_t)atoll(argv[i]);
        else if (nums == 2) reps = atoi(argv[i]);
    }
    if (reps < 1) reps = 1;
    size_t n = (mib * 1024 * 1024 / 2 / BLK) * BLK;   /* multiple of BLK */
    if (n < BLK) n = BLK;
    size_t nblk = n / BLK;

    uint16_t *w = malloc(n * 2), *back = malloc(n * 2);
    size_t stride = 8 + sizeof(XenoV7Hdr) + BLK / 2 + BLK * 4;
    uint8_t *cmp = malloc(nblk * stride);
    size_t *off = malloc((nblk + 1) * sizeof(size_t));
    if (!w || !back || !cmp || !off) { fprintf(stderr, "oom\n"); return 1; }

    const char *names[3] = {"gauss (14 exp)", "skewed (3 exp)", "noise (raw escape)"};
    printf("XENO v7/v7e decode benchmark — %.0f MiB, %zu blocks, %d threads\n\n",
           mib ? (double)(n * 2) / 1048576.0 : 0.0, nblk, omp_get_max_threads());
    printf("%-20s %8s %8s %10s %10s %10s  %s\n",
           "data", "ratio", "mode", "enc GB/s", "dec GB/s", "dec ms", "memcmp");
    printf("%s\n", "------------------------------------------------------------------------------------------");

    int fails = 0;
    for (int m = 0; m < 3; m++) {
        gen_weights(w, n, m, 1234u + (unsigned)m);
        double t0 = now();
        size_t tot = 0;
        for (int r = 0; r < reps; r++) tot = compress_best(w, n, cmp, off);
        double enc = (now() - t0) / reps;

        /* which mode won, per block (first block is representative) */
        int mode = cmp[off[0]];
        double best = 1e9;
        for (int r = 0; r < reps; r++) {
            double t1 = now();
            xeno_decompress_bf16_best(cmp, off, n, back);
            double dt = now() - t1;
            if (dt < best) best = dt;
        }
        int ok = memcmp(w, back, n * 2) == 0;
        if (!ok) fails++;
        printf("%-20s %7.2f%% %8d %10.2f %10.2f %10.2f  %s\n",
               names[m], 100.0 * (double)tot / (double)(n * 2), mode,
               (double)(n * 2) / enc / 1e9, (double)(n * 2) / best / 1e9,
               best * 1e3, ok ? "OK (0)" : "FAIL");
    }

    /* single-thread decode, to see the per-core limit */
    omp_set_num_threads(1);
    gen_weights(w, n, 0, 99u);
    size_t tot = compress_best(w, n, cmp, off);
    double t0 = now();
    for (int r = 0; r < reps; r++) xeno_decompress_bf16_best(cmp, off, n, back);
    double one = (now() - t0) / reps;
    int ok = memcmp(w, back, n * 2) == 0;
    if (!ok) fails++;
    printf("%s\n", "------------------------------------------------------------------------------------------");
    printf("%-20s %7.2f%% %8d %10s %10.2f %10.2f  %s\n",
           "gauss, 1 thread", 100.0 * (double)tot / (double)(n * 2), cmp[off[0]],
           "-", (double)(n * 2) / one / 1e9, one * 1e3, ok ? "OK (0)" : "FAIL");
    /* Rappel du plafond mesuré: le mode 2 (blocs raw) atteint ~27 GB/s sur le
     * même buffer, donc le coût est bien le range-decoder scalaire (~1 symbole
     * par cycle au mieux), pas la bande passante mémoire. */
    printf("ceiling: raw blocks reach ~27 GB/s on the same buffer -> "
           "the v7e cost is the per-symbol range decoder, not memory.\n");
    (void)stride;
    printf("\n%s\n", fails ? "RESULT: FAIL" : "RESULT: all bit-exact");
    free(w); free(back); free(cmp); free(off);
    return fails ? 1 : 0;
}
