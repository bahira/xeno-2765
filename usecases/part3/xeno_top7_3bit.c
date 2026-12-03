// xeno_top7_3bit.c - 7 dominant exponents packed on 3 bits + sparse exceptions, AVX2 unpack.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

#define T7_BLK 16384
typedef struct { uint8_t lut8[8]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) XTop7Hdr;
typedef struct { uint16_t idx; uint8_t ev; } __attribute__((packed)) XTop7Exc;

size_t xeno_top7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut8[8], const uint8_t s2c[256]) {
    XTop7Hdr *h=(XTop7Hdr*)out; memcpy(h->lut8,lut8,8);
    uint8_t *p3=out+sizeof(XTop7Hdr), *sm=p3+(T7_BLK*3)/8; XTop7Exc *ex=(XTop7Exc*)(sm+T7_BLK); uint32_t ne=0;
    for(uint32_t i=0;i<T7_BLK;i+=8){
        uint32_t acc24=0;
        for(uint32_t k=0;k<8;k++){
            uint16_t v=w[i+k]; uint8_t e=(uint8_t)((v>>7)&0xFF);
            sm[i+k]=(uint8_t)(((v>>8)&0x80)|(v&0x7F));
            uint8_t c=s2c[e]; if(__builtin_expect(c==7,0)){ ex[ne].idx=(uint16_t)(i+k); ex[ne].ev=e; ne++; }
            acc24|=((uint32_t)c<<(k*3));
        }
        uint32_t bo=(i>>3)*3; p3[bo]=acc24&0xFF; p3[bo+1]=(acc24>>8)&0xFF; p3[bo+2]=(acc24>>16)&0xFF;
    }
    h->n_exc=ne; h->exc_off=(uint32_t)(sizeof(XTop7Hdr)+(T7_BLK*3)/8+T7_BLK); h->total_bytes=h->exc_off+ne*(uint32_t)sizeof(XTop7Exc);
    return h->total_bytes;
}

void xeno_top7_dec_blk_avx2(const uint8_t *restrict in, uint16_t *restrict wo) {
    const XTop7Hdr *h=(const XTop7Hdr*)in; const uint8_t *p3=in+sizeof(XTop7Hdr), *sm=p3+(T7_BLK*3)/8;
    __m128i lut8_128=_mm_loadl_epi64((const __m128i*)h->lut8);
    const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(uint32_t i=0;i<T7_BLK;i+=16){
        uint32_t bo=(i>>3)*3;
        uint32_t u0=(uint32_t)p3[bo]|((uint32_t)p3[bo+1]<<8)|((uint32_t)p3[bo+2]<<16);
        uint32_t u1=(uint32_t)p3[bo+3]|((uint32_t)p3[bo+4]<<8)|((uint32_t)p3[bo+5]<<16);
        uint64_t id0=((uint64_t)(u0&7))|(((uint64_t)((u0>>3)&7))<<8)|(((uint64_t)((u0>>6)&7))<<16)|(((uint64_t)((u0>>9)&7))<<24)|
                     (((uint64_t)((u0>>12)&7))<<32)|(((uint64_t)((u0>>15)&7))<<40)|(((uint64_t)((u0>>18)&7))<<48)|(((uint64_t)((u0>>21)&7))<<56);
        uint64_t id1=((uint64_t)(u1&7))|(((uint64_t)((u1>>3)&7))<<8)|(((uint64_t)((u1>>6)&7))<<16)|(((uint64_t)((u1>>9)&7))<<24)|
                     (((uint64_t)((u1>>12)&7))<<32)|(((uint64_t)((u1>>15)&7))<<40)|(((uint64_t)((u1>>18)&7))<<48)|(((uint64_t)((u1>>21)&7))<<56);
        __m128i e128=_mm_shuffle_epi8(lut8_128, _mm_set_epi64x((long long)id1,(long long)id0));
        __m256i el=_mm256_cvtepu8_epi16(e128), sl=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sm+i)));
        _mm256_storeu_si256((__m256i*)(wo+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
    }
    if(__builtin_expect(h->n_exc>0,0)){ const XTop7Exc *ex=(const XTop7Exc*)(in+h->exc_off); for(uint32_t k=0;k<h->n_exc;k++){ uint16_t id=ex[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)ex[k].ev<<7)|(s&0x7F)); } }
}

int main(void) {
    const size_t NW=4ULL*1024*1024, NB=NW*2, NBLK=NW/T7_BLK;
    uint16_t *orig=aligned_alloc(64,NB), *rec=aligned_alloc(64,NB); uint64_t rng=12345;
    for(size_t i=0;i<NW;i+=2){ rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12; rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0); double r=0.02*sqrt(-2*log(u1)),th=6.283185307179586*u2; orig[i]=xeno_f32_bf16((float)(r*cos(th))); orig[i+1]=xeno_f32_bf16((float)(r*sin(th))); }
    uint32_t cnt[256]={0}; for(size_t i=0;i<262144;i++) cnt[(orig[i]>>7)&0xFF]++;
    uint8_t lut8[8]={0}, s2c[256]; memset(s2c,7,256);
    for(int k=0;k<7;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut8[k]=(uint8_t)b; s2c[b]=(uint8_t)k; cnt[b]=0; }
    size_t st=T7_BLK*2+4096; uint8_t *tmp=aligned_alloc(64,NBLK*st), *comp=aligned_alloc(64,NBLK*st);
    size_t *sz=malloc(NBLK*sizeof(size_t)), *off=malloc(NBLK*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<NBLK;b++) sz[b]=xeno_top7_enc_blk(orig+b*T7_BLK, tmp+b*st, lut8, s2c);
    size_t tot=0; for(size_t b=0;b<NBLK;b++){ off[b]=tot; memcpy(comp+tot,tmp+b*st,sz[b]); tot+=sz[b]; }
    double bd=1e9;
    for(int it=0;it<40;it++){ double t0=xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for(size_t b=0;b<NBLK;b++) xeno_top7_dec_blk_avx2(comp+off[b], rec+b*T7_BLK);
        double dt=xeno_now_sec()-t0; if(dt<bd) bd=dt; }
    printf("[Top7-3Bit 8 MiB] memcmp=%s | %.2f MiB (%.2f%%) | Dec=%.2f GB/s\n", memcmp(orig,rec,NB)==0?"OK":"FAIL", tot/1048576.0, 100.0*tot/NB, (NB/1e9)/bd);
    return 0;
}
