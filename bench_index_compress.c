// How well does XENO compress the XPv4 retrieval index itself?
// Builds the index with the shipped engine (xp_v4_portable.c, verbatim) on the
// same clustered manifold as the 209.5x retrieval benchmark, then runs the
// shipped 10-bit tANS on the dominant int8 planes (k_i8, v_i8) and the smaller
// chunk-mean/bounds planes. Reports the disk footprint a large index would need.
// Build: gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp bench_index_compress.c -I core -o bench_index_compress.exe -lm
#define main xp_v4_portable_main
#include "xp_v4_portable.c"
#undef main
#include "xeno_core.h"

static uint64_t lcg(uint64_t *s) { *s = *s * 6364136223846793005ULL + 1442695040888963407ULL; return *s >> 33; }

// Conditional entropy of a byte plane: H0, H1 (previous byte), H2 (previous 2
// bytes hashed into 16 bits). Answers whether a context model can beat the
// 91.7% per-symbol floor BEFORE writing an order-1 tANS.
static void entropy_report(const char *name, const uint8_t *p, size_t n) {
    static double c0[256];
    static double c1[256][256];
    static uint32_t c2s[65536][256];
    memset(c0, 0, sizeof c0);
    memset(c1, 0, sizeof c1);
    memset(c2s, 0, sizeof c2s);
    for (size_t i = 0; i < n; i++) {
        uint8_t v = p[i];
        uint8_t a = i >= 1 ? p[i - 1] : 0;
        c0[v]++; c1[a][v]++;
        if (i >= 2) c2s[(uint16_t)((p[i - 1] << 8) | p[i - 2])][v]++;
    }
    double h0 = 0, h1 = 0, h2 = 0;
    for (int s = 0; s < 256; s++) if (c0[s]) { double q = c0[s] / n; h0 -= q * log2(q); }
    for (int a = 0; a < 256; a++) {
        double na = 0; for (int s = 0; s < 256; s++) na += c1[a][s];
        if (!na) continue;
        for (int s = 0; s < 256; s++) if (c1[a][s]) { double q = c1[a][s] / na; h1 -= (na / n) * q * log2(q); }
    }
    for (int b = 0; b < 65536; b++) {
        double nb = 0; for (int s = 0; s < 256; s++) nb += c2s[b][s];
        if (!nb) continue;
        for (int s = 0; s < 256; s++) if (c2s[b][s]) { double q = c2s[b][s] / nb; h2 -= (nb / n) * q * log2(q); }
    }
    printf("  %-6s H0 %5.3f  H1 %5.3f  H2 %5.3f bits  (ratio floor: %5.2f%% %5.2f%% %5.2f%%)\n",
           name, h0, h1, h2, 100 * h0 / 8, 100 * h1 / 8, 100 * h2 / 8);
}

static size_t tans(const char *name, const void *plane, size_t n, double *mbps) {
    uint8_t *cb = malloc(n * 2 + 4096), *db = malloc(n), *sc = malloc(n * 2);
    double t0 = xeno_now_sec();
    size_t cl = xeno_tans10_comp((const uint8_t *)plane, n, cb, sc);
    double te = xeno_now_sec() - t0;
    t0 = xeno_now_sec(); xeno_tans10_decomp(cb, n, db); double td = xeno_now_sec() - t0;
    int ok = memcmp(db, plane, n) == 0;
    if (mbps) *mbps = n / 1e6 / te;
    printf("  %-10s %9zu B -> %9zu B  codec %6.2f%%  enc %5.1f MB/s  roundtrip=%s\n",
           name, n, cl, 100.0 * cl / n, n / 1e6 / te, ok ? "OK" : "FAIL");
    free(cb); free(db); free(sc);
    return cl;
}

int main(int argc, char **argv) {
    int log2N = argc > 1 ? atoi(argv[1]) : 20;          // 1M keys by default (fits RAM)
    int N = 1 << log2N, D = 64, NC = 4096;
    float *K = malloc((size_t)N * D * sizeof(float));
    float *V = malloc((size_t)N * D * sizeof(float));
    float *centers = malloc((size_t)NC * D * sizeof(float));
    uint64_t rng = 12345;
    for (int i = 0; i < NC * D; i++) centers[i] = rand_normal(&rng);
    for (int i = 0; i < N; i++) {
        int c = (int)(lcg(&rng) % (uint64_t)NC);
        for (int d = 0; d < D; d++) {
            K[i * D + d] = centers[c * D + d] + 0.02f * rand_normal(&rng);
            V[i * D + d] = centers[c * D + d] + 0.02f * rand_normal(&rng);
        }
    }
    VanillaKV vk; vk.T = N; vk.K = K; vk.V = V;
    printf("clustered manifold: %d keys x %d dims, %d clusters (retrieval-bench layout)\n", N, D, NC);

    XPv4 xp = build_xpv4(&vk, 0);                        // int8 Tier-0, as the 209.5x bench uses
    size_t T = xp.T, M2 = xp.M2, P = xp.P;
    size_t k_i8 = T * 64, v_i8 = T * 64;                 // dominant planes
    size_t l2 = M2 * 64, cb = M2 * 64;                   // chunk-mean and chunk-bound planes
    size_t pages = P * sizeof(XPv4SuperPage);
    size_t total = k_i8 + v_i8 + 2 * l2 + 2 * cb + pages;
    printf("index planes (int8 mode): k_i8 %zu  v_i8 %zu  k_l2 %zu  v_l2 %zu  C_L %zu  C_U %zu  pages %zu\n",
           k_i8, v_i8, l2, l2, cb, cb, pages);
    printf("index total %zu B = %.1f B/key  (vs %.0f B/key for raw FP32 K+V)\n",
           total, (double)total / T, 2.0 * D * 4);

    double me;
    size_t ck = tans("k_i8", xp.k_i8, k_i8, &me);    size_t cv = tans("v_i8", xp.v_i8, v_i8, &me);
    entropy_report("k_i8", xp.k_i8, k_i8);
    entropy_report("v_i8", xp.v_i8, v_i8);
    size_t cl2 = tans("k_l2", xp.k_l2_i8, l2, &me);
    size_t cv2 = tans("v_l2", xp.v_l2_i8, l2, &me);
    size_t ccl = tans("C_L_q", xp.C_L_q, cb, &me);
    size_t ccu = tans("C_U_q", xp.C_U_q, cb, &me);
    size_t cpg = tans("pages", xp.pages, pages, &me);
    size_t comp = ck + cv + cl2 + cv2 + ccl + ccu + cpg;
    printf("compressed index %zu B = %.2f%% of raw index  (%.1f B/key)\n",
           comp, 100.0 * comp / total, (double)comp / T);
    double bpk = (double)total / T, cpk = (double)comp / T;
    printf("for 8M keys : raw index %.2f GB -> compressed %.2f GB\n", bpk * 8388608 / 1e9, cpk * 8388608 / 1e9);
    printf("for 16M keys: raw index %.2f GB -> compressed %.2f GB\n", bpk * 16777216 / 1e9, cpk * 16777216 / 1e9);

    free_xpv4(&xp);
    return 0;
}
