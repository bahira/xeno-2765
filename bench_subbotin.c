// Subbotin 8-way SIMD range coder (paper feature #10) on real Qwen BF16 weights.
// The shipped demo is monolithic; its 1-way and 8-way coder loops are generic
// over freqs/cum/T, so they are copied verbatim and only the model changes:
// 256 symbols from the real exponent-plane histogram, T = 4096.
// Build: gcc -O3 -mavx2 -mbmi2 -fma -fopenmp bench_subbotin.c -o bench_subbotin.exe -lm
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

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
    size_t rn; uint16_t *w = slurp(argv[1], &rn); size_t n0 = rn / 2;
    const size_t N = (n0 / 8) * 8;
    uint8_t *src = malloc(N);
    for (size_t i = 0; i < N; i++) src[i] = (uint8_t)(w[i] >> 7);   // real exponent plane, 256 symbols

    // 256-symbol model normalized to T = 4096 (power of two keeps R/T a shift).
    const uint32_t T = 4096;
    uint64_t cnt[256] = {0}; for (size_t i = 0; i < N; i++) cnt[src[i]]++;
    uint32_t freqs[256], cum[257] = {0};
    uint32_t sum = 0; int maxs = 0;
    for (int s = 0; s < 256; s++) {
        if (cnt[s]) { uint32_t f = (uint32_t)((cnt[s] * T + N / 2) / N); if (!f) f = 1; freqs[s] = f; sum += f; if (cnt[s] > cnt[maxs]) maxs = s; }
        else freqs[s] = 0;
    }
    while (sum > T) { int b = -1; for (int s = 0; s < 256; s++) if (freqs[s] > 1 && (b < 0 || freqs[s] > freqs[b])) b = s; freqs[b]--; sum--; }
    while (sum < T) { freqs[maxs]++; sum++; }
    for (int s = 0; s < 256; s++) cum[s+1] = cum[s] + freqs[s];

    uint8_t *rec1 = malloc(N), *rec8 = malloc(N);

    // 1. Scalar 1-lane Subbotin (copied verbatim from the shipped demo).
    uint8_t *out1 = malloc(N * 2);
    double t1_0 = omp_get_wtime();
    uint32_t L = 0, R = 0xFFFFFFFFu; size_t p1 = 0;
    for (size_t i = 0; i < N; i++) {
        uint8_t s = src[i];
        uint32_t rp = R / T;
        L += cum[s] * rp; R = freqs[s] * rp;
        while (((L ^ (L + R)) < (1u << 24)) || (R < (1u << 16))) {
            if ((L ^ (L + R)) >= (1u << 24)) R = (uint32_t)(-(int32_t)L) & 0xFFFFu;
            out1[p1++] = (uint8_t)(L >> 24); L <<= 8; R <<= 8;
        }
    }
    for (int k = 0; k < 4; k++) { out1[p1++] = (uint8_t)(L >> 24); L <<= 8; }
    double t1_enc = omp_get_wtime() - t1_0;

    // 2. 8-lane interleaved (copied verbatim).
    uint8_t *lane_buf[8]; size_t lane_pos[8] = {0};
    for (int w = 0; w < 8; w++) lane_buf[w] = malloc((N / 8) * 2);
    double t8_0 = omp_get_wtime();
    uint32_t L8[8] = {0}, R8[8]; for (int w = 0; w < 8; w++) R8[w] = 0xFFFFFFFFu;
    for (size_t i = 0; i < N; i += 8) {
        __m256i vL = _mm256_loadu_si256((const __m256i *)L8);
        __m256i vR = _mm256_loadu_si256((const __m256i *)R8);
        __m256i vRp = _mm256_srli_epi32(vR, 12); // R / 4096
        __m256i vc = _mm256_setr_epi32(cum[src[i+0]], cum[src[i+1]], cum[src[i+2]], cum[src[i+3]],
                                       cum[src[i+4]], cum[src[i+5]], cum[src[i+6]], cum[src[i+7]]);
        __m256i vf = _mm256_setr_epi32(freqs[src[i+0]], freqs[src[i+1]], freqs[src[i+2]], freqs[src[i+3]],
                                       freqs[src[i+4]], freqs[src[i+5]], freqs[src[i+6]], freqs[src[i+7]]);
        vL = _mm256_add_epi32(vL, _mm256_mullo_epi32(vc, vRp));
        vR = _mm256_mullo_epi32(vf, vRp);
        _mm256_storeu_si256((__m256i *)L8, vL);
        _mm256_storeu_si256((__m256i *)R8, vR);
        for (int w = 0; w < 8; w++) {
            while (((L8[w] ^ (L8[w] + R8[w])) < (1u << 24)) || (R8[w] < (1u << 16))) {
                if ((L8[w] ^ (L8[w] + R8[w])) >= (1u << 24)) R8[w] = (uint32_t)(-(int32_t)L8[w]) & 0xFFFFu;
                lane_buf[w][lane_pos[w]++] = (uint8_t)(L8[w] >> 24);
                L8[w] <<= 8; R8[w] <<= 8;
            }
        }
    }
    for (int w = 0; w < 8; w++) for (int k = 0; k < 4; k++) { lane_buf[w][lane_pos[w]++] = (uint8_t)(L8[w] >> 24); L8[w] <<= 8; }
    double t8_enc = omp_get_wtime() - t8_0;

    // Decode 1-way (verbatim).
    double td1_0 = omp_get_wtime();
    L = 0; R = 0xFFFFFFFFu; uint32_t code = 0; size_t rp1 = 0;
    for(int k=0;k<4;k++) code = (code << 8) | out1[rp1++];
    for (size_t i = 0; i < N; i++) {
        uint32_t rp = R >> 12;
        uint32_t v = (code - L) / rp; if (v >= T) v = T - 1;
        uint8_t s = 0; while (cum[s+1] <= v) s++;
        rec1[i] = s;
        L += cum[s] * rp; R = freqs[s] * rp;
        while (((L ^ (L + R)) < (1u << 24)) || (R < (1u << 16))) {
            if ((L ^ (L + R)) >= (1u << 24)) R = (uint32_t)(-(int32_t)L) & 0xFFFFu;
            code = (code << 8) | (rp1 < p1 ? out1[rp1++] : 0);
            L <<= 8; R <<= 8;
        }
    }
    double td1 = omp_get_wtime() - td1_0;

    // O(1) value->symbol table for decode.
    uint8_t *v_to_s = malloc(4096);
    for (int s = 0; s < 256; s++) for (uint32_t v = cum[s]; v < cum[s+1]; v++) v_to_s[v] = (uint8_t)s;

    // Decode 8-way (verbatim).
    double td8_0 = omp_get_wtime();
    uint32_t C8[8] = {0}; size_t rpos8[8] = {0};
    for (int w = 0; w < 8; w++) { L8[w]=0; R8[w]=0xFFFFFFFFu; for(int k=0;k<4;k++) C8[w]=(C8[w]<<8)|lane_buf[w][rpos8[w]++]; }
    for (size_t i = 0; i < N; i += 8) {
        __m256i vL = _mm256_loadu_si256((const __m256i *)L8);
        __m256i vR = _mm256_loadu_si256((const __m256i *)R8);
        __m256i vC = _mm256_loadu_si256((const __m256i *)C8);
        __m256i vRp = _mm256_srli_epi32(vR, 12);
        __m256i vDiff = _mm256_sub_epi32(vC, vL);
        uint32_t diff8[8], rp8[8];
        _mm256_storeu_si256((__m256i *)diff8, vDiff);
        _mm256_storeu_si256((__m256i *)rp8, vRp);
        uint8_t s8[8];
        for (int w = 0; w < 8; w++) {
            uint32_t v = diff8[w] / rp8[w]; if (v >= T) v = T - 1;
            s8[w] = v_to_s[v];
            rec8[i + w] = s8[w];
        }
        __m256i vc = _mm256_setr_epi32(cum[s8[0]],cum[s8[1]],cum[s8[2]],cum[s8[3]],cum[s8[4]],cum[s8[5]],cum[s8[6]],cum[s8[7]]);
        __m256i vf = _mm256_setr_epi32(freqs[s8[0]],freqs[s8[1]],freqs[s8[2]],freqs[s8[3]],freqs[s8[4]],freqs[s8[5]],freqs[s8[6]],freqs[s8[7]]);
        _mm256_storeu_si256((__m256i *)L8, _mm256_add_epi32(vL, _mm256_mullo_epi32(vc, vRp)));
        _mm256_storeu_si256((__m256i *)R8, _mm256_mullo_epi32(vf, vRp));
        for (int w = 0; w < 8; w++) {
            while (((L8[w] ^ (L8[w] + R8[w])) < (1u << 24)) || (R8[w] < (1u << 16))) {
                if ((L8[w] ^ (L8[w] + R8[w])) >= (1u << 24)) R8[w] = (uint32_t)(-(int32_t)L8[w]) & 0xFFFFu;
                C8[w] = (C8[w] << 8) | (rpos8[w] < lane_pos[w] ? lane_buf[w][rpos8[w]++] : 0);
                L8[w] <<= 8; R8[w] <<= 8;
            }
        }
    }
    double td8 = omp_get_wtime() - td8_0;
    size_t tot8 = 0; for(int w=0;w<8;w++) tot8 += lane_pos[w];
    printf("real exp plane N=%zu\n", N);
    printf("Subbotin : Ratio=%.2f%% | Enc: 1W=%.1f vs 8W=%.1f MiB/s | Dec: 1W=%.1f vs 8W=%.1f MiB/s (%.2fx) | memcmp=%s\n",
           100.0 * tot8 / N, (N/1048576.0)/t1_enc, (N/1048576.0)/t8_enc,
           (N/1048576.0)/td1, (N/1048576.0)/td8, td1/td8,
           (memcmp(src,rec1,N)==0 && memcmp(src,rec8,N)==0) ? "OK (0)" : "FAIL");
    return 0;
}
