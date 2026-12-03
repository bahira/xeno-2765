// xeno_sdc_radar.c - AVX2 scan for out-of-range BF16 exponents (cosmic-ray bit-flip radar).
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

size_t xeno_sdc_radar_scan(const uint16_t *restrict w, size_t n_w, uint8_t min_exp, uint8_t max_exp, uint32_t *out_idx, size_t max_out) {
    const __m256i mff=_mm256_set1_epi16(0x00FF), msb=_mm256_set1_epi8((char)0x80);
    const __m256i vmin=_mm256_set1_epi8((char)min_exp);
    const __m256i vspan=_mm256_set1_epi8((char)((uint8_t)(max_exp-min_exp)^0x80));
    size_t found=0;
    #pragma omp parallel
    {
        uint32_t lbuf[64]; size_t lc=0;
        #pragma omp for schedule(static) nowait
        for(size_t i=0;i<n_w;i+=32){
            __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
            __m256i e32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
            __m256i oob=_mm256_cmpgt_epi8(_mm256_xor_si256(_mm256_sub_epi8(e32,vmin),msb), vspan);
            uint32_t m=(uint32_t)_mm256_movemask_epi8(oob);
            while(m && lc<64){ lbuf[lc++]=(uint32_t)(i+__builtin_ctz(m)); m&=m-1; }
        }
        #pragma omp critical
        for(size_t k=0;k<lc && found<max_out;k++) out_idx[found++]=lbuf[k];
    }
    return found;
}

int main(void) {
    const size_t NW=64ULL*1024*1024; uint16_t *w=aligned_alloc(64,NW*2);
    for(size_t i=0;i<NW;i++) w[i]=(uint16_t)(((100+(i%20))<<7)|(i&0x7F));
    w[1234567]^=0x4000; w[33554431]^=0x4000; w[61000999]^=0x4000;
    uint32_t bad[64]; double best=1e9; size_t nb=0;
    for(int it=0;it<15;it++){ double t0=xeno_now_sec(); nb=xeno_sdc_radar_scan(w,NW,100,119,bad,64); double dt=xeno_now_sec()-t0; if(dt<best)best=dt; }
    printf("[XENO-SDC-Radar 128 MiB] %.2f ms (%.2f GB/s) | Detected=%zu/3 (%u, %u, %u)\n",
           best*1e3, (NW*2.0/1e9)/best, nb, bad[0], bad[1], bad[2]);
    free(w); return 0;
}
