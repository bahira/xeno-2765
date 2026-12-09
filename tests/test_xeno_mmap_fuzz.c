#include "xeno_bf16_v3.h"
#include "xeno_container.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int test_xeno_mmap_container(void) {
    const size_t rows = 512, cols = 512, n = rows * cols;
    uint16_t *orig = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *dec  = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t  *cmp  = (uint8_t *)malloc(n * 3);
    size_t   *off  = (size_t *)malloc((rows + 1) * sizeof(size_t));
    size_t   *szs  = (size_t *)malloc(rows * sizeof(size_t));
    uint64_t *off64 = (uint64_t *)malloc((rows + 1) * sizeof(uint64_t));
    if (!orig || !dec || !cmp || !off || !szs || !off64) return 0;

    uint32_t s = 0xCAFEBABEu;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        orig[i] = ((s & 3u) == 0u) ? 0u : (uint16_t)(0x3C00u | (s >> 22));
    }

    size_t cmp_bytes = xeno_v3_pack_bf16(orig, rows, cols, cmp, off, szs);
    for (size_t r = 0; r <= rows; r++) off64[r] = (uint64_t)off[r];

    const char *path = "xeno_mmap_roundtrip_test.xeno";
    XenoFileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, XENO_CONTAINER_MAGIC, 4);
    hdr.version       = XENO_CONTAINER_VERSION;
    hdr.rows          = (uint64_t)rows;
    hdr.cols          = (uint64_t)cols;
    hdr.payload_bytes = (uint64_t)cmp_bytes;
    hdr.payload_crc32 = xeno_v3_crc32(cmp, cmp_bytes);

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        free(orig); free(dec); free(cmp); free(off); free(szs); free(off64);
        return 0;
    }
    fwrite(&hdr, sizeof(hdr), 1, fp);
    fwrite(off64, sizeof(uint64_t), rows + 1, fp);
    fwrite(cmp, 1, cmp_bytes, fp);
    fclose(fp);

    XenoMappedFile mf;
    if (!xeno_mmap_open_ro(path, &mf)) {
        remove(path);
        free(orig); free(dec); free(cmp); free(off); free(szs); free(off64);
        return 0;
    }

    const XenoFileHeader *mh = (const XenoFileHeader *)mf.data;
    const uint64_t *m_off64  = (const uint64_t *)(mf.data + sizeof(XenoFileHeader));
    const uint8_t *m_payload = mf.data + sizeof(XenoFileHeader) + (rows + 1) * sizeof(uint64_t);

    size_t *m_off = (size_t *)malloc((rows + 1) * sizeof(size_t));
    for (size_t r = 0; r <= rows; r++) m_off[r] = (size_t)m_off64[r];

    int hdr_ok = (memcmp(mh->magic, XENO_CONTAINER_MAGIC, 4) == 0) &&
                 (mh->version == XENO_CONTAINER_VERSION) &&
                 (xeno_v3_crc32(m_payload, (size_t)mh->payload_bytes) == mh->payload_crc32);
    xeno_v3_unpack_bf16(m_payload, m_off, (size_t)mh->rows, (size_t)mh->cols, dec);
    int bit_ok = (memcmp(orig, dec, n * sizeof(uint16_t)) == 0);
    size_t file_size = mf.size;

    xeno_mmap_close(&mf);
    remove(path);
    free(m_off); free(orig); free(dec); free(cmp); free(off); free(szs); free(off64);

    printf("  [.xeno Container + mmap Zero-Copy] header+CRC32=%s | bit-exact=%s | size=%.2f KiB (%.2f%%)\n",
           hdr_ok ? "PASS" : "FAIL", bit_ok ? "PASS" : "FAIL",
           (double)file_size / 1024.0, 100.0 * (double)cmp_bytes / (double)(n * 2));
    return hdr_ok && bit_ok;
}

static int run_adversarial_fuzz_suite(void) {
    const size_t test_dims[][2] = {
        {1, 1}, {1, 7}, {3, 255}, {4, 256}, {5, 257}, {7, 511}, {8, 512}, {9, 513}, {16, 777}
    };
    int n_cases = 0, n_pass = 0;

    for (size_t d = 0; d < sizeof(test_dims) / sizeof(test_dims[0]); d++) {
        size_t R = test_dims[d][0], C = test_dims[d][1], N = R * C;
        uint16_t *src = (uint16_t *)malloc(N * sizeof(uint16_t));
        uint16_t *dec = (uint16_t *)malloc(N * sizeof(uint16_t));
        uint8_t  *cmp = (uint8_t *)malloc(R * (C * 2 + 64));
        size_t   *off = (size_t *)malloc((R + 1) * sizeof(size_t));
        size_t   *szs = (size_t *)malloc(R * sizeof(size_t));

        uint32_t rng = (uint32_t)(0x9E3779B9u ^ (d * 1337u));
        for (int prof = 0; prof < 6; prof++) {
            for (size_t i = 0; i < N; i++) {
                rng = rng * 1664525u + 1013904223u;
                if (prof == 0)      src[i] = 0x0000u;
                else if (prof == 1) src[i] = 0x8000u;
                else if (prof == 2) {
                    static const uint16_t specials[8] = {
                        0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x7F80u, 0xFF80u, 0x7FC0u, 0xFFFFu
                    };
                    src[i] = specials[(rng >> 24) & 7u];
                } else if (prof == 3) src[i] = (uint16_t)(rng >> 16);
                else if (prof == 4)   src[i] = (uint16_t)(0x3F80u | ((rng >> 16) & 0x807Fu));
                else {
                    uint8_t e = ((rng % 10u) == 0u) ? (uint8_t)(rng >> 24) : (uint8_t)(124u + (rng % 3u));
                    src[i] = (uint16_t)(((rng & 0x80000000u) >> 16) | ((uint16_t)e << 7) | ((rng >> 8) & 0x7Fu));
                }
            }
            xeno_v3_pack_bf16(src, R, C, cmp, off, szs);
            xeno_v3_unpack_bf16(cmp, off, R, C, dec);
            n_cases++;
            if (memcmp(src, dec, N * sizeof(uint16_t)) == 0) n_pass++;
        }
        free(src); free(dec); free(cmp); free(off); free(szs);
    }

    uint16_t src256[256], dec256[256];
    uint8_t  cmp256[600];
    size_t   off1[2], sz1[1];
    uint32_t rng = 0xDEADBEEFu;
    int fuzz_ok = 0;
    for (int t = 0; t < 5000; t++) {
        int n_exp = 1 + (t % 20);
        uint8_t pool[20];
        for (int p = 0; p < n_exp; p++) {
            rng = rng * 1664525u + 1013904223u;
            pool[p] = (uint8_t)(rng >> 24);
        }
        for (int i = 0; i < 256; i++) {
            rng = rng * 1664525u + 1013904223u;
            uint8_t e = pool[(rng >> 16) % (uint32_t)n_exp];
            src256[i] = (uint16_t)(((rng & 1u) << 15) | ((uint16_t)e << 7) | ((rng >> 8) & 0x7Fu));
        }
        xeno_v3_pack_bf16(src256, 1, 256, cmp256, off1, sz1);
        xeno_v3_unpack_bf16(cmp256, off1, 1, 256, dec256);
        if (memcmp(src256, dec256, 512) == 0) fuzz_ok++;
    }

    printf("  [Adversarial Edge-Case Matrix]     %d / %d PASS (NaN/Inf/-0.0/Subnormals/Primes)\n", n_pass, n_cases);
    printf("  [Random Adversarial Fuzzing]       %d / 5000 PASS (memcmp == 0)\n", fuzz_ok);
    return (n_pass == n_cases) && (fuzz_ok == 5000);
}

int main(void) {
    printf("=== BREAKTHROUGH #4 : .xeno MMAP CONTAINER + ADVERSARIAL FUZZING SUITE ===\n");
    int ok1 = test_xeno_mmap_container();
    int ok2 = run_adversarial_fuzz_suite();
    printf("  OVERALL VERDICT : %s\n", (ok1 && ok2) ? "100% PASS" : "FAIL");
    return (ok1 && ok2) ? 0 : 1;
}
