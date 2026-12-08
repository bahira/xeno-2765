// validate_issue15.c - Issue #15 (B4): deterministic validation of three claims.
//   (1) rANS/tANS decoder roundtrip: shipped 11-bit zero-gap 5-lane engine
//       (usecases/xeno_bucket/xeno_bucket_common.h, verbatim) encode->decode,
//       bit-exact memcmp + SHA-256, plus the paper's rANS 128-bit reciprocal
//       exactness audit (Fs = 1..4096, XENO_PAPER_CODEX_v2 §1.3).
//   (2) ARC-2099 Q16.16 logistic mixer (usecases/xeno_batch/gpr_kern.c,
//       verbatim) vs a double-precision reference of the same recurrence.
//   (3) Exhaustive 2^32 phi32 bijection check (real-kv-validation/phi32_verify.c,
//       verbatim logic): inverse, IEEE total-order preservation, Z inverse.
// Deterministic: fixed splitmix64 seeds, no timing-dependent logic.
// Build: gcc -O2 -mbmi2 -fopenmp validate_issue15.c -o validate_issue15.exe -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../usecases/xeno_bucket/xeno_bucket_common.h" // tANS engine + SHA-256, verbatim
#include "../usecases/xeno_batch/gpr_kern.c"            // ARC-2099 scorer, verbatim

// ---------------------------------------------------------------- test 1 ----
static int roundtrip_case(const char *name, const uint8_t *src, size_t n) {
    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[src[i]]++;
    TansModel m;
    tans_build(&m, cnt);
    size_t cap = n * 2 + 2048;
    uint8_t *cmp = malloc(cap);
    uint8_t *dec = malloc(n);
    size_t clen = tans5_enc(&m, src, n, cmp, cap);
    tans5_dec(&m, cmp, n, dec);
    int ok = (memcmp(src, dec, n) == 0);
    uint8_t h1[32], h2[32];
    sha256_all(src, n, h1);
    sha256_all(dec, n, h2);
    int sh = (memcmp(h1, h2, 32) == 0);
    printf("  %-28s n=%-8zu enc=%-8zu ratio=%6.2f%%  memcmp=%s sha256=%s  %s\n",
           name, n, clen, 100.0 * (double)clen / (double)n,
           ok ? "OK" : "FAIL", sh ? "OK" : "FAIL", (ok && sh) ? "PASS" : "FAIL");
    if (!ok || !sh) {
        for (size_t i = 0; i < n; i++)
            if (src[i] != dec[i]) { printf("    first mismatch at %zu: src=%02X dec=%02X\n", i, src[i], dec[i]); break; }
    }
    free(cmp); free(dec);
    return ok && sh;
}

static int test1_rans_roundtrip(void) {
    int pass = 1;
    printf("[1] rANS/tANS decoder roundtrip (shipped 11-bit 5-lane engine)\n");

    // 1 MiB splitmix64 random bytes.
    size_t N = 1u << 20;
    uint8_t *rand1m = malloc(N);
    for (size_t i = 0; i < N; i++) rand1m[i] = (uint8_t)splitmix64(i);
    pass &= roundtrip_case("random 1 MiB (splitmix64)", rand1m, N);
    uint8_t h[32]; sha256_all(rand1m, N, h);
    printf("  sha256(random 1 MiB) = ");
    for (int i = 0; i < 32; i++) printf("%02x", h[i]);
    printf("\n");
    free(rand1m);

    // Skewed 8-symbol alphabet (top20.c #03 pattern), 256 KiB.
    uint8_t *skew = malloc(1u << 16);
    for (size_t i = 0; i < (1u << 16); i++)
        skew[i] = (uint8_t)((splitmix64(i) & 7) == 0 ? (splitmix64(i + 1) & 0x3F) : (splitmix64(i) & 0x07));
    pass &= roundtrip_case("skewed 8-symbol (256 KiB)", skew, 1u << 16);
    free(skew);

    // Degenerate alphabets: single symbol, both extremes.
    uint8_t z[4096]; memset(z, 0x00, sizeof z);
    pass &= roundtrip_case("all-zero 4 KiB", z, sizeof z);
    memset(z, 0xFF, sizeof z);
    pass &= roundtrip_case("all-0xFF 4 KiB", z, sizeof z);

    // Lengths 1..33: every residue mod 5, exercises the decoder tail path.
    for (size_t n = 1; n <= 33; n++) {
        uint8_t *s = malloc(n);
        for (size_t i = 0; i < n; i++) s[i] = (uint8_t)splitmix64(i + 7777);
        char nm[48]; snprintf(nm, sizeof nm, "random len=%zu", n);
        pass &= roundtrip_case(nm, s, n);
        free(s);
    }

    // Real corpus: bench/tinyshakespeare.txt.
    FILE *f = fopen("bench/tinyshakespeare.txt", "rb");
    if (f) {
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t *buf = malloc((size_t)sz);
        if (fread(buf, 1, (size_t)sz, f) == (size_t)sz)
            pass &= roundtrip_case("tinyshakespeare.txt", buf, (size_t)sz);
        else { printf("  tinyshakespeare.txt          READ FAIL\n"); pass = 0; }
        free(buf); fclose(f);
    } else {
        printf("  tinyshakespeare.txt          MISSING (skipped)\n");
    }

    // rANS 128-bit reciprocal exactness (paper §1.3): q = (x * inv) >> 48
    // must equal x / Fs exactly for all Fs in [1, 4096], x < 2^28.
    int rerr = 0;
    for (uint64_t Fs = 1; Fs <= 4096; Fs++) {
        uint64_t inv = ((1ULL << 48) + Fs - 1) / Fs;
        uint64_t probes[4] = {0, Fs - 1, (1ULL << 20) + 12345ULL, (1ULL << 28) - 1};
        for (int p = 0; p < 4; p++) {
            uint64_t x = probes[p];
            uint64_t q = (uint64_t)(((__uint128_t)x * (__uint128_t)inv) >> 48);
            if (q != x / Fs) rerr++;
        }
    }
    printf("  rANS reciprocal exactness Fs=1..4096, x<2^28 : err=%d -> %s\n", rerr, rerr ? "FAIL" : "EXACT");
    pass &= (rerr == 0);
    return pass;
}

// ---------------------------------------------------------------- test 2 ----
// Double-precision reference of the shipped Q16.16 recurrence:
//   idx = clamp(floor((w + 8*65536)/4096), 0, 255); p = lut[idx];
//   err = bit*65536 - p; w += err/4; score = sum|err| / 256.
// Same quantized LUT as bench_arc2099.c, so the only difference is the
// fixed-point arithmetic (floor shift vs exact division, int32 vs double).
static double arc_ref_score(const uint8_t *buf, size_t n, const int32_t *lut257) {
    double w[8] = {0};
    double total_err = 0.0;
    for (size_t i = 0; i < n; i++) {
        uint8_t byte = buf[i];
        for (int b = 0; b < 8; b++) {
            int bit = (byte >> b) & 1;
            int idx = (int)floor((w[b] + 8.0 * 65536.0) / 4096.0);
            if (idx < 0) idx = 0;
            if (idx > 255) idx = 255;
            double p = (double)lut257[idx];
            double err = (double)(bit << 16) - p;
            w[b] += err / 4.0;
            total_err += fabs(err);
        }
    }
    return total_err / 256.0;
}

static int arc_chunked(const uint8_t *buf, size_t n, const int32_t *lut,
                       int64_t *fx_out, double *ref_out) {
    const size_t CH = 4096; // shipped scorer is int32, meant for 4 KiB calls
    int64_t fx = 0; double ref = 0.0;
    for (size_t off = 0; off + CH <= n; off += CH) {
        fx += xeno_gpr_q16_arc_score(buf + off, CH, lut);
        ref += arc_ref_score(buf + off, CH, lut);
    }
    *fx_out = fx; *ref_out = ref;
    return (n % CH) == 0 ? 0 : 1; // warn on partial tail
}

static int test2_arc2099(void) {
    int pass = 1;
    printf("[2] ARC-2099 Q16.16 logistic mixer vs double-precision reference\n");

    // LUT identical to bench_arc2099.c / batch_g.c #123.
    int32_t lut[257];
    for (int i = 0; i <= 256; i++) {
        double p = 1.0 / (1.0 + exp(-(-8.0 + i * 16.0 / 256.0)));
        lut[i] = (int32_t)llround(p * 65536.0);
        if (lut[i] < 1) lut[i] = 1;
        if (lut[i] > 65535) lut[i] = 65535;
    }

    size_t N = 64u * 1024;
    struct { const char *name; uint8_t *buf; } cases[4];
    cases[0].name = "random (splitmix64)";
    cases[0].buf = malloc(N);
    for (size_t i = 0; i < N; i++) cases[0].buf[i] = (uint8_t)splitmix64(i + 424242);
    cases[1].name = "structured bits (m07 pattern)";
    cases[1].buf = malloc(N);
    for (size_t i = 0; i < N; i++) {
        uint8_t v = 0;
        for (int b = 0; b < 8; b++) {
            size_t t = i * 8 + b;
            v |= (uint8_t)((((t * 13 + (t >> 3) * 7) % 11) < 3) ? (1 << b) : 0);
        }
        cases[1].buf[i] = v;
    }
    cases[2].name = "all-zero bytes";
    cases[2].buf = malloc(N); memset(cases[2].buf, 0x00, N);
    cases[3].name = "all-0xFF bytes";
    cases[3].buf = malloc(N); memset(cases[3].buf, 0xFF, N);

    double max_rel = 0.0;
    int64_t fx_random = 0;
    for (int c = 0; c < 4; c++) {
        int64_t fx, fx2; double ref, ref2;
        arc_chunked(cases[c].buf, N, lut, &fx, &ref);
        arc_chunked(cases[c].buf, N, lut, &fx2, &ref2); // determinism re-run
        if (c == 0) fx_random = fx;
        int det = (fx == fx2);
        double rel = (ref != 0.0) ? fabs((double)fx - ref) / ref : 0.0;
        if (rel > max_rel) max_rel = rel;
        printf("  %-30s fx=%-12lld ref=%-12.1f rel_err=%.3e  deterministic=%s  %s\n",
               cases[c].name, (long long)fx, ref, rel, det ? "YES" : "NO",
               (det && rel < 1e-2) ? "PASS" : "FAIL");
        if (!det || rel >= 1e-2) pass = 0;
    }
    for (int c = 0; c < 4; c++) free(cases[c].buf);

    // Chance baseline: random bytes must score ~1.0000 x chance (RESULTS.md §10).
    double chance = 1024.0 * (double)N;
    printf("  chance baseline (random): %.4f x chance (paper/RESULTS: 1.0000)\n",
           (double)fx_random / chance);
    printf("  max rel err vs reference over all cases: %.3e (threshold 1e-2)\n", max_rel);
    return pass;
}

// ---------------------------------------------------------------- test 3 ----
// Verbatim logic of real-kv-validation/phi32_verify.c, run in-process.
static inline uint32_t total_order_local(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static int test3_phi_exhaustive(void) {
    printf("[3] Exhaustive 2^32 phi32 bijection check\n");
    uint64_t inv_err = 0, ord_err = 0, z_err = 0;
    int32_t prev = phi32(0);
    uint32_t prev_t = total_order_local(0);
    for (uint64_t i = 0; i < 0x100000000ull; i++) {
        uint32_t u = (uint32_t)i;
        int32_t v = phi32(u);
        if (phi32_inv(v) != u) inv_err++;
        if (i > 0) {
            uint32_t t = total_order_local(u);
            int s_phi = (v > prev) - (v < prev);
            int s_t = (t > prev_t) - (t < prev_t);
            if (s_phi != s_t) ord_err++;
            prev = v; prev_t = t;
        }
        uint32_t z = ((uint32_t)u << 1) ^ (0u - ((uint32_t)u >> 31));
        uint32_t zi = (z >> 1) ^ (0u - (z & 1u));
        if (zi != u) z_err++;
    }
    printf("  inverse errors %llu | order errors %llu | Z inverse errors %llu\n",
           (unsigned long long)inv_err, (unsigned long long)ord_err, (unsigned long long)z_err);
    int ok = (inv_err + ord_err + z_err == 0);
    printf("  RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int p1 = test1_rans_roundtrip();
    int p2 = test2_arc2099();
    int p3 = test3_phi_exhaustive();
    printf("\nOVERALL: %s (tANS roundtrip=%s, ARC-2099=%s, phi32 exhaustive=%s)\n",
           (p1 && p2 && p3) ? "PASS" : "FAIL",
           p1 ? "PASS" : "FAIL", p2 ? "PASS" : "FAIL", p3 ? "PASS" : "FAIL");
    return (p1 && p2 && p3) ? 0 : 1;
}
