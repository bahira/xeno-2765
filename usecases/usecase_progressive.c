#include "xeno_core.h"

typedef struct { uint16_t idx; uint8_t exp_val; } __attribute__((packed)) XProgExc;

static size_t enc_prog_blk(const uint16_t *restrict w, uint8_t *restrict l0_out, uint8_t *restrict l1_out, const uint8_t lut[16], const __m256i vl[15]) {
    memcpy(l0_out, lut, 16);
    uint8_t *l0b=l0_out+16, *l1n=l1_out+4; XProgExc *exc=(XProgExc*)(l1n+XENO_V7_BLK/2); uint32_t ne=0;
    const __m256i mff=_mm256_set1_epi16(0x00FF), m7f=_mm256_set1_epi16(0x007F), v15=_mm256_set1_epi8(15);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
        __m256i exp32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
        __m256i sm32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),_mm256_set1_epi16(0x80)),_mm256_and_si256(w0,m7f)),_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),_mm256_set1_epi16(0x80)),_mm256_and_si256(w1,m7f))),0xD8);
        __m256i mt=_mm256_setzero_si256(), ac=_mm256_setzero_si256();
        #pragma GCC unroll 15
        for(int k=0;k<15;k++){ __m256i eq=_mm256_cmpeq_epi8(exp32,vl[k]); mt=_mm256_or_si256(mt,eq); ac=_mm256_or_si256(ac,_mm256_and_si256(eq,_mm256_set1_epi8((char)k))); }
        __m256i en=_mm256_or_si256(ac,_mm256_andnot_si256(mt,v15)); uint32_t em=(uint32_t)(~_mm256_movemask_epi8(mt));
        if(__builtin_expect(em!=0,0)){ uint8_t te[32]; _mm256_storeu_si256((__m256i*)te,exp32); while(em){ int b=__builtin_ctz(em); exc[ne].idx=(uint16_t)(i+b); exc[ne].exp_val=te[b]; ne++; em&=em-1; } }
        __m256i l0v=_mm256_or_si256(_mm256_and_si256(sm32,_mm256_set1_epi8((char)0x80)), _mm256_or_si256(_mm256_slli_epi16(en,3), _mm256_and_si256(_mm256_srli_epi16(sm32,4),_mm256_set1_epi8(0x07))));
        _mm256_storeu_si256((__m256i*)(l0b+i), l0v);
        __m256i lo4=_mm256_and_si256(sm32,_mm256_set1_epi8(0x0F));
        _mm_storeu_si128((__m128i*)(l1n+(i>>1)), _mm_or_si128(_mm256_castsi256_si128(lo4), _mm_slli_epi16(_mm256_extracti128_si256(lo4,1),4)));
    }
    memcpy(l1_out, &ne, 4); return 4 + XENO_V7_BLK/2 + ne*sizeof(XProgExc);
}

static inline void dec_prog_exact(const uint8_t *restrict l0_in, const uint8_t *restrict l1_in, uint16_t *restrict wo) {
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)l0_in));
    const uint8_t *l0b=l0_in+16, *l1n=l1_in+4; uint32_t ne=0; memcpy(&ne,l1_in,4);
    const __m256i m0fb=_mm256_set1_epi8(0x0F), m80=_mm256_set1_epi16(0x80), m07=_mm256_set1_epi16(0x07); const __m128i m0f128=_mm_set1_epi8(0x0F);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m256i l0=_mm256_loadu_si256((const __m256i*)(l0b+i)), exp32=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16(l0,3),m0fb));
        __m128i nb=_mm_loadu_si128((const __m128i*)(l1n+(i>>1)));
        __m256i lo4=_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb,4),m0f128),_mm_and_si128(nb,m0f128));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
        __m256i l0l=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(l0)), l0h=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(l0,1));
        __m256i l1l=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo4)), l1h=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo4,1));
        _mm256_storeu_si256((__m256i*)(wo+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0l,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0l,m07),4),l1l))));
        _mm256_storeu_si256((__m256i*)(wo+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0h,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0h,m07),4),l1h))));
    }
    if(__builtin_expect(ne>0,0)){ const XProgExc *exc=(const XProgExc*)(l1n+XENO_V7_BLK/2); for(uint32_t k=0;k<ne;k++){ uint16_t id=exc[k].idx; wo[id]=(uint16_t)((wo[id]&0x807Fu)|((uint16_t)exc[k].exp_val<<7)); } }
}

static inline void gemv_prog_draft_l0(const uint8_t *restrict l0_in, const float *restrict x, uint32_t cols, float *restrict yr) {
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)l0_in)); const uint8_t *l0b=l0_in+16;
    const __m256i m0fb=_mm256_set1_epi8(0x0F), m80=_mm256_set1_epi16(0x80), m07=_mm256_set1_epi16(0x07), mh=_mm256_set1_epi16(0x08);
    uint32_t rows=XENO_V7_BLK/cols;
    for(uint32_t r=0;r<rows;r++){
        uint32_t base=r*cols; __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
        for(uint32_t c=0;c<cols;c+=32){
            __m256i l0=_mm256_loadu_si256((const __m256i*)(l0b+base+c)), exp32=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16(l0,3),m0fb));
            __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
            __m256i l0l=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(l0)), l0h=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(l0,1));
            __m256i wl=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0l,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0l,m07),4),mh)));
            __m256i wh=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0h,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l0h,m07),4),mh)));
            a0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)),16)),_mm256_loadu_ps(x+c),a0);
            a1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl,1)),16)),_mm256_loadu_ps(x+c+8),a1);
            a2=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)),16)),_mm256_loadu_ps(x+c+16),a2);
            a3=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh,1)),16)),_mm256_loadu_ps(x+c+24),a3);
        }
        yr[r]=xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
    }
}

int main(void) {
    const uint32_t R=8192, C=8192; const size_t NW=(size_t)R*C, NB=NW*2, NBLK=NW/XENO_V7_BLK;
    uint16_t *orig=aligned_alloc(64,NB), *rec=aligned_alloc(64,NB);
    uint64_t rng=0x5555AAAA12345678ULL;
    for(size_t i=0;i<NW;i+=2){ rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12; rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0); double r=0.02*sqrt(-2*log(u1)), th=6.283185307179586*u2; orig[i]=xeno_f32_to_bf16((float)(r*cos(th))); if(i+1<NW) orig[i+1]=xeno_f32_to_bf16((float)(r*sin(th))); }
    uint32_t cnt[256]={0}; for(size_t i=0;i<262144;i++) cnt[(orig[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15]; for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }

    size_t l0s=16+XENO_V7_BLK; uint8_t *l0=aligned_alloc(64,NBLK*l0s), *l1t=aligned_alloc(64,NBLK*(XENO_V7_BLK+4096));
    size_t *l1sz=malloc(NBLK*sizeof(size_t)), *l1off=malloc(NBLK*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<NBLK;b++) l1sz[b]=enc_prog_blk(orig+b*XENO_V7_BLK, l0+b*l0s, l1t+b*(XENO_V7_BLK+4096), lut, vl);
    size_t tl1=0; for(size_t b=0;b<NBLK;b++){ l1off[b]=tl1; tl1+=l1sz[b]; }
    uint8_t *l1=aligned_alloc(64,tl1+64); for(size_t b=0;b<NBLK;b++) memcpy(l1+l1off[b], l1t+b*(XENO_V7_BLK+4096), l1sz[b]);

    double bd=1e9; for(int it=0;it<10;it++){ double t0=xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for(size_t b=0;b<NBLK;b++) dec_prog_exact(l0+b*l0s, l1+l1off[b], rec+b*XENO_V7_BLK);
        double dt=xeno_now_sec()-t0; if(dt<bd) bd=dt; }
    float *x=aligned_alloc(64,C*4), *yl0=aligned_alloc(64,R*4); for(uint32_t c=0;c<C;c++) x[c]=(float)sin(0.03*c);
    double bl0=1e9; uint32_t rpb=XENO_V7_BLK/C;
    for(int it=0;it<15;it++){ double t0=xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for(size_t b=0;b<NBLK;b++) gemv_prog_draft_l0(l0+b*l0s, x, C, yl0+b*rpb);
        double dt=xeno_now_sec()-t0; if(dt<bl0) bl0=dt; }
    printf("XENO-PROGRESSIVE: memcmp=%s | Dec=%.2f GB/s | L0-Draft=%.2f ms (%.2f GB/s)\n",
           memcmp(orig,rec,NB)==0?"OK":"FAIL", (NB/1e9)/bd, bl0*1e3, (NB/1e9)/bl0);
    return 0;
}
