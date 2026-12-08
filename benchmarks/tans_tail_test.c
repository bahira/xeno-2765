// tans_tail_test.c - demonstrates and fixes the xeno_tans10 tail bug (issue #31).
//
// The 8-lane codec only processes N/8 groups: comp ignores the last N%8 symbols
// and decomp writes only 8*(N/8) bytes. This test shows the data loss on the
// shipped codec and verifies minimal tail-safe wrappers (no codec copy):
//
//   comp_fixed  : pad the input to a multiple of 8 (repeat the last byte),
//                 then call xeno_tans10_comp on the padded size.
//   decomp_fixed: decode the padded size into a temp buffer, copy only N bytes.
//
// Build: gcc -O3 -mavx2 -mbmi2 -I core benchmarks/tans_tail_test.c -o benchmarks/tans_tail_test.exe -lm

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xeno_core.h"

static size_t comp_fixed(const uint8_t *in, size_t N, uint8_t *out, uint8_t *sc) {
    size_t Np = (N + 7) & ~(size_t)7;
    if (Np == N) return xeno_tans10_comp(in, N, out, sc);
    uint8_t *p = malloc(Np);
    memcpy(p, in, N);
    memset(p + N, in[N - 1], Np - N);
    size_t r = xeno_tans10_comp(p, Np, out, sc);
    free(p);
    return r;
}

static void decomp_fixed(const uint8_t *in, size_t N, uint8_t *out) {
    size_t Np = (N + 7) & ~(size_t)7;
    if (Np == N) { xeno_tans10_decomp(in, N, out); return; }
    uint8_t *tmp = malloc(Np);
    xeno_tans10_decomp(in, Np, tmp);
    memcpy(out, tmp, N);
    free(tmp);
}

int main(void) {
    uint8_t *in = malloc(4096), *cb = malloc(8192), *sc = malloc(8192), *db = malloc(4096);
    uint64_t rng = 7;
    // mixed distribution: skewed around two symbols + noise, like residuals
    for (int i = 0; i < 4096; i++) {
        rng = rng * 6364136223846793005ULL + 1;
        uint32_t r = (uint32_t)(rng >> 33) % 100;
        in[i] = r < 60 ? 0 : r < 85 ? (uint8_t)((rng >> 8) & 1) : (uint8_t)((rng >> 16) & 0xFF);
    }

    // ---- 1. demonstrate the loss on the shipped codec -----------------------
    int orig_fail = 0;
    for (size_t N = 1; N <= 300; N++) {
        size_t cl = xeno_tans10_comp(in, N, cb, sc);
        memset(db, 0xAA, N);
        xeno_tans10_decomp(cb, N, db);
        if (memcmp(db, in, N) != 0) orig_fail++;
    }
    printf("shipped codec: %d/300 sizes fail roundtrip (all N%%8 != 0 expected ~%d)\n",
           orig_fail, 300 - 300 / 8);

    // ---- 2. verify the fixed wrappers roundtrip for every N -----------------
    int fixed_fail = 0;
    size_t tot0 = 0, tot1 = 0;
    for (size_t N = 1; N <= 300; N++) {
        size_t cl = comp_fixed(in, N, cb, sc);
        memset(db, 0xAA, N);
        decomp_fixed(cb, N, db);
        if (memcmp(db, in, N) != 0) fixed_fail++;
        tot1 += cl;
        tot0 += xeno_tans10_comp(in, N, cb, sc);
    }
    printf("fixed wrappers: %d/300 sizes fail roundtrip\n", fixed_fail);
    printf("size overhead of padding (N=1..300): %zu vs %zu coded bytes (%.2f%%)\n",
           tot1, tot0, 100.0 * (double)(tot1 - tot0) / (double)tot0);
    free(in); free(cb); free(sc); free(db);
    // orig_fail > 0 proves the bug on unfixed codec; on fixed codec it is 0.
    // Pass = all fixed wrappers roundtrip, and wrappers cost nothing beyond padding.
    (void)orig_fail;
    return fixed_fail == 0 ? 0 : 1;
}
