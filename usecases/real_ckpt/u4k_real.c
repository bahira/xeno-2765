// u4k_real.c - run the real XENO-Unified-4K tile router on real BF16 tensors.
//
// It includes the external reference codec unchanged (encode + AVX2 decode + memcmp)
// and adds, per tensor:
//   - global stats: H(E), H(S+M | E), Top7/Top15 exponent coverage, outliers
//   - the honest v6 cost: the reference payload for v6 tiles does not count the two
//     tANS frequency tables; we add, per table, the cheaper of a sparse list (3 B per used
//     symbol) or a dense 256 x 11-bit array (352 B), so the "+tables" ratio is what a
//     per-tile container would store. A per-tensor shared table would cost ~0.
//
// Input: raw little-endian BF16 files (one tensor each), e.g. produced by q35_fetch.py.
// Usage: u4k_real [-m max_weights] name=path.bf16 ...
// Build: gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp usecases/real_ckpt/u4k_real.c -o u4k_real -lm
#define main u4k_reference_selftest_main
#include "../part3/external/unified4k_selfspec.c"
#undef main
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static void tensor_stats(const uint16_t *w, size_t n, const char *name) {
    uint64_t ce[256] = {0}, cse[256][256];
    memset(cse, 0, sizeof cse);
    double s1 = 0, s2 = 0, s4 = 0, amax = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t x = w[i]; uint8_t e = (x >> 7) & 0xFF, sm = ((x >> 8) & 0x80) | (x & 0x7F);
        ce[e]++; cse[e][sm]++;
        double f = bf16_to_float(x); s1 += f; s2 += f * f; if (fabs(f) > amax) amax = fabs(f);
    }
    double mu = s1 / n, var = s2 / n - mu * mu, sd = sqrt(var > 0 ? var : 0);
    size_t o6 = 0, o20 = 0;
    for (size_t i = 0; i < n; i++) {
        double d = bf16_to_float(w[i]) - mu; s4 += d * d * d * d;
        if (fabs(d) > 6 * sd) o6++;
        if (fabs(d) > 20 * sd) o20++;
    }
    double kurt = (s4 / n) / (var * var);
    double He = 0, Hsm_e = 0;
    for (int e = 0; e < 256; e++) if (ce[e]) {
        double pe = (double)ce[e] / n; He -= pe * log2(pe);
        for (int s = 0; s < 256; s++) if (cse[e][s]) { double p = (double)cse[e][s] / ce[e]; Hsm_e -= pe * p * log2(p); }
    }
    uint64_t tmp[256]; memcpy(tmp, ce, sizeof tmp); uint64_t c7 = 0, c15 = 0;
    for (int k = 0; k < 15; k++) { int b = 0; for (int e = 1; e < 256; e++) if (tmp[e] > tmp[b]) b = e; if (k < 7) c7 += tmp[b]; c15 += tmp[b]; tmp[b] = 0; }
    printf("STATS %s n=%zu sd=%.4g absmax=%.4g max/sd=%.1f kurt=%.1f out6sd=%.3g%% out20sd=%zu H_E=%.3f H_SM|E=%.3f Rmin=%.2f%% top7=%.3f%% top15=%.4f%%\n",
           name, n, sd, amax, amax / sd, kurt, 100.0 * o6 / n, o20, He, Hsm_e, 100.0 * (He + Hsm_e) / 16.0,
           100.0 * c7 / n, 100.0 * c15 / n);
}

// Same routing rule as run_unified_4k_test, used only to price the tANS tables of v6 tiles.
static void v6_table_cost(const uint16_t *W, size_t n_tiles, const char *name) {
    size_t v6 = 0, bytes = 0;
    #pragma omp parallel for reduction(+:v6,bytes) schedule(dynamic)
    for (size_t t = 0; t < n_tiles; t++) {
        const uint16_t *tw = W + t * TILE_W; uint64_t ce[256] = {0}, cs[256] = {0};
        for (int i = 0; i < TILE_W; i++) { uint16_t x = tw[i]; ce[(x >> 7) & 0xFF]++; cs[((x >> 8) & 0x80) | (x & 0x7F)]++; }
        uint64_t tmp[256]; memcpy(tmp, ce, sizeof tmp); uint32_t c7 = 0, c15 = 0;
        for (int k = 0; k < 15; k++) { int b = 0; for (int e = 1; e < 256; e++) if (tmp[e] > tmp[b]) b = e; if (k < 7) c7 += (uint32_t)tmp[b]; c15 += (uint32_t)tmp[b]; tmp[b] = 0; }
        size_t ct7 = 1536 + 4096 + (TILE_W - c7) * 4 + 16, cv7 = 2048 + 4096 + (TILE_W - c15) * 4 + 24;
        double He = 0, Hs = 0; int ue = 0, us = 0;
        for (int i = 0; i < 256; i++) {
            if (ce[i]) { double p = (double)ce[i] / TILE_W; He -= p * log2(p); ue++; }
            if (cs[i]) { double p = (double)cs[i] / TILE_W; Hs -= p * log2(p); us++; }
        }
        size_t est = (size_t)((He + Hs) * TILE_W / 8.0) + 128;
        if (est + 256 < (ct7 < cv7 ? ct7 : cv7)) {
            // cheapest of: sparse list (8-bit symbol + 11-bit freq ~ 3 B) or dense 256 x 11-bit (352 B)
            size_t te = 3 * (size_t)ue < 352 ? 3 * (size_t)ue : 352, ts = 3 * (size_t)us < 352 ? 3 * (size_t)us : 352;
            v6++; bytes += te + ts;
        }
    }
    printf("V6TABLES %s v6_tiles=%zu table_bytes=%zu\n", name, v6, bytes);
}

int main(int argc, char **argv) {
    size_t maxw = 0; int a = 1;
    if (a + 1 < argc && !strcmp(argv[a], "-m")) { maxw = strtoull(argv[a + 1], 0, 10); a += 2; }
    for (; a < argc; a++) {
        char *eq = strchr(argv[a], '='); if (!eq) { fprintf(stderr, "bad arg %s\n", argv[a]); return 2; }
        *eq = 0; const char *name = argv[a], *path = eq + 1;
        int fd = open(path, O_RDONLY); struct stat st;
        if (fd < 0 || fstat(fd, &st)) { perror(path); return 1; }
        size_t n = (size_t)st.st_size / 2; if (maxw && n > maxw) n = maxw;
        uint16_t *m = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { perror("mmap"); return 1; }
        size_t nt = n / TILE_W, nw = nt * TILE_W;
        uint16_t *w = aligned_alloc(32, nw * 2 + 64); memcpy(w, m, nw * 2);
        munmap(m, (size_t)st.st_size); close(fd);
        printf("TENSOR %s weights=%zu tiles=%zu tail_raw=%zu\n", name, n, nt, n - nw);
        tensor_stats(w, nw, name);
        v6_table_cost(w, nt, name);
        if (nt) run_unified_4k_test(w, nw, name);
        fflush(stdout);
        free(w);
    }
    return 0;
}
