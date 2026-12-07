// 3DGS Top7-3bit packer (paper feature #9) on real Qwen BF16 weights.
// The shipped demo is monolithic, so its packer and AVX2 NT decoder are copied
// verbatim below; only the data source changes (real weights instead of
// synthetic splats). Windows needs _aligned_malloc for the 32-byte NT stores.
// Build: gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp bench_3dgs.c -o bench_3dgs.exe -lm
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
    size_t rn; uint16_t *raw = slurp(argv[1], &rn);
    size_t N = rn / 2; N &= ~(size_t)31;
    if (N > (size_t)1 << 24) N = (size_t)1 << 24;   // 16M weights: same size class as 1M splats x 14
    uint16_t *gs = raw, *gs_rec = _aligned_malloc(N * 2, 32);

    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < N; i++) cnt[(gs[i] >> 7) & 0xFF]++;
    uint8_t top7[8] = {0}, e2c[256]; memset(e2c, 7, 256);
    for (int k=0; k<7; k++) {
        int b=-1; for(int e=0;e<256;e++) if(e2c[e]==7&&(b<0||cnt[e]>cnt[b]))b=e;
        top7[k]=b; e2c[b]=k;
    }
    for(int i=0;i<7;i++) for(int j=i+1;j<7;j++) if(top7[j]<top7[i]){uint8_t t=top7[i];top7[i]=top7[j];top7[j]=t;}
    memset(e2c,7,256); for(int k=0;k<7;k++) e2c[top7[k]]=k;

    uint8_t *c3 = _aligned_malloc((N / 8) * 3 + 64, 32), *sm = _aligned_malloc(N + 64, 32);
    size_t cap = N / 20 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);
    size_t ne = 0;

    double t0 = omp_get_wtime();
    for (size_t i = 0; i < N; i += 8) {
        uint32_t p24 = 0;
        for (int k = 0; k < 8; k++) {
            uint8_t c = e2c[(gs[i+k] >> 7) & 0xFF];
            p24 |= ((uint32_t)c) << (3 * k);
            sm[i+k] = ((gs[i+k] >> 8) & 0x80) | (gs[i+k] & 0x7F);
            if (c == 7 && ne < cap) { ei[ne] = (uint32_t)(i+k); ev[ne++] = gs[i+k]; }
        }
        size_t p = (i / 8) * 3;
        c3[p] = p24 & 0xFF; c3[p+1] = (p24 >> 8) & 0xFF; c3[p+2] = (p24 >> 16) & 0xFF;
    }
    double t_enc = omp_get_wtime() - t0;

    static const uint8_t shuf_a[32] = {0,1,0,1,0,1,1,2,1,2,1,2,2,0x80,2,0x80, 3,4,3,4,3,4,4,5,4,5,4,5,5,0x80,5,0x80};
    static const uint8_t shuf_b[32] = {6,7,6,7,6,7,7,8,7,8,7,8,8,0x80,8,0x80, 9,10,9,10,9,10,10,11,10,11,10,11,11,0x80,11,0x80};
    __m256i vsa, vsb; memcpy(&vsa, shuf_a, 32); memcpy(&vsb, shuf_b, 32);
    __m256i vmul = _mm256_setr_epi16(128,16,2,64,8,1,32,4, 128,16,2,64,8,1,32,4);
    uint8_t lut8[32]; for(int i=0;i<8;i++) lut8[i]=lut8[i+8]=lut8[i+16]=lut8[i+24]=top7[i];
    __m256i vlut; memcpy(&vlut, lut8, 32);

    double best_dec = 1e9;
    for (int rep = 0; rep < 5; rep++) {
        double td0 = omp_get_wtime();
        #pragma omp parallel
        {
            const __m256i m7 = _mm256_set1_epi16(7), vms = _mm256_set1_epi16(0x80), vmm = _mm256_set1_epi16(0x7F);
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            size_t blks = N / 32, b0 = (tid * blks) / nt, b1 = ((tid + 1) * blks) / nt;
            for (size_t b = b0; b < b1; b++) {
                size_t i = b * 32;
                __m256i cb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(c3 + b * 12)));
                __m256i i0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, vsa), vmul), 7), m7);
                __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, vsb), vmul), 7), m7);
                __m256i e0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vlut, i0), _mm256_set1_epi16(0xFF)), 7);
                __m256i e1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vlut, i1), _mm256_set1_epi16(0xFF)), 7);
                __m256i sm32 = _mm256_load_si256((const __m256i *)(sm + i));
                __m256i s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
                __m256i s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
                _mm256_stream_si256((__m256i *)(gs_rec + i),      _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, vms), 8), _mm256_or_si256(e0, _mm256_and_si256(s0, vmm))));
                _mm256_stream_si256((__m256i *)(gs_rec + i + 16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, vms), 8), _mm256_or_si256(e1, _mm256_and_si256(s1, vmm))));
            }
            _mm_sfence();
        }
        for (size_t e = 0; e < ne; e++) gs_rec[ei[e]] = ev[e];
        double td1 = omp_get_wtime();
        if (td1 - td0 < best_dec) best_dec = td1 - td0;
    }

    size_t comp_bytes = (N / 8) * 3 + N + ne * 4 + 32;
    printf("real weights N=%zu\n", N);
    printf("Top7-3bit : Raw=%.2f MB -> %.2f MB (%.2f%%) | Enc=%.2f ms | Dec(vmovntdq)=%.2f ms (%.2f GB/s) | memcmp=%s\n",
           (N*2.0)/1e6, comp_bytes/1e6, 100.0*comp_bytes/(N*2.0), t_enc*1000.0, best_dec*1000.0, (N*2.0)/1e9/best_dec,
           memcmp(gs, gs_rec, N*2)==0 ? "OK (0)" : "FAIL");
    return 0;
}
