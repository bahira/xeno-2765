#include "xeno_core.h"

typedef struct { uint16_t local_idx; float delta; } __attribute__((packed)) BlockDelta;

static inline void gemv_v7_patched(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr, const BlockDelta *restrict p, uint32_t np) {
    xeno_v7_gemv_blk(in, x, cols, yr);
    for(uint32_t k=0;k<np;k++){ uint16_t li=p[k].local_idx; yr[li/cols]+=p[k].delta*x[li%cols]; }
}

int main(void) {
    const uint32_t R=4096, C=4096; const size_t NW=(size_t)R*C, NB=NW*2, NBLK=NW/XENO_V7_BLK;
    uint16_t *base=aligned_alloc(64,NB); uint64_t rng=0x1122334455667788ULL;
    for(size_t i=0;i<NW;i+=2){ rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12; rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0); double r=0.02*sqrt(-2*log(u1)),th=6.283185307179586*u2; base[i]=xeno_f32_to_bf16((float)(r*cos(th))); if(i+1<NW) base[i+1]=xeno_f32_to_bf16((float)(r*sin(th))); }
    uint32_t cnt[256]={0}; for(size_t i=0;i<262144;i++) cnt[(base[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15]; for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    size_t st=XENO_V7_BLK*2+4096; uint8_t *tmp=aligned_alloc(64,NBLK*st); size_t *sz=malloc(NBLK*sizeof(size_t)), *off=malloc(NBLK*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<NBLK;b++) sz[b]=xeno_v7_enc_blk(base+b*XENO_V7_BLK, tmp+b*st, lut, vl);
    size_t bcb=0; for(size_t b=0;b<NBLK;b++){ off[b]=bcb; bcb+=sz[b]; }
    uint8_t *bcomp=aligned_alloc(64,bcb+64); for(size_t b=0;b<NBLK;b++) memcpy(bcomp+off[b], tmp+b*st, sz[b]);

    const int NE=16; const uint32_t PPB=XENO_V7_BLK/20; BlockDelta **ep=malloc(NE*sizeof(BlockDelta*));
    for(int e=0;e<NE;e++){ ep[e]=malloc(NBLK*PPB*sizeof(BlockDelta)); uint64_t er=1000+e*7919ULL;
        for(size_t b=0;b<NBLK;b++) for(uint32_t k=0;k<PPB;k++){ uint16_t li=(uint16_t)((k*20+(er%19))%XENO_V7_BLK); er=er*6364136223846793005ULL+1; size_t gi=b*XENO_V7_BLK+li; uint16_t nw=xeno_f32_to_bf16(xeno_bf16_to_f32(base[gi])+0.005f*((e&1)?1:-1)); ep[e][b*PPB+k].local_idx=li; ep[e][b*PPB+k].delta=xeno_bf16_to_f32(nw)-xeno_bf16_to_f32(base[gi]); } }
    size_t sw_sz = bcb + (size_t)NE*NBLK*PPB*sizeof(BlockDelta);

    float *x=aligned_alloc(64,C*4), *ys=aligned_alloc(64,R*4); for(uint32_t c=0;c<C;c++) x[c]=sinf(0.02f*c);
    uint32_t rpb=XENO_V7_BLK/C; double bsw=1e9; int eid=11;
    for(int it=0;it<25;it++){ double t0=xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for(size_t b=0;b<NBLK;b++) gemv_v7_patched(bcomp+off[b], x, C, ys+b*rpb, ep[eid]+b*PPB, PPB);
        double dt=xeno_now_sec()-t0; if(dt<bsw) bsw=dt; }
    printf("XENO-SWARM-16: 512 MiB -> %.2f MiB (%.2fx) | Expert #11: %.2f ms (%.2f GB/s)\n",
           sw_sz/1048576.0, (16.0*NB)/sw_sz, bsw*1e3, (NB/1e9)/bsw);
    return 0;
}
