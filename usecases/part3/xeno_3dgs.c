// xeno_3dgs.c - 3D Gaussian Splatting BF16 (1M splats x 16 fields = 32 MiB) through XENO-SIMD v7.
// Uses the core engine (core/xeno_core.h), like the other usecases/. Writes _3dgs.raw for gzip.
#include "../../core/xeno_core.h"

int main(void) {
    const size_t NS=1ULL<<20, F=16, NW=NS*F, NB=NW*2, NBLK=NW/XENO_V7_BLK;
    uint16_t *raw=aligned_alloc(64,NB), *rec=aligned_alloc(64,NB);
    uint64_t rng=0x9E3779B97F4A7C15ULL;
    for(size_t i=0;i<NW;i+=2){
        rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12;
        rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0);
        double r=0.02*sqrt(-2*log(u1)), th=6.283185307179586*u2;
        raw[i]=xeno_f32_to_bf16((float)(r*cos(th))); if(i+1<NW) raw[i+1]=xeno_f32_to_bf16((float)(r*sin(th)));
    }
    FILE *f=fopen("_3dgs.raw","wb"); if(f){ fwrite(raw,2,NW,f); fclose(f); }

    uint32_t cnt[256]={0}; for(size_t i=0;i<262144;i++) cnt[(raw[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }

    size_t st=XENO_V7_BLK*2+4096; uint8_t *tmp=aligned_alloc(64,NBLK*st), *comp=aligned_alloc(64,NBLK*st);
    size_t *sz=malloc(NBLK*sizeof(size_t)), *off=malloc(NBLK*sizeof(size_t));
    double t0=xeno_now_sec();
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<NBLK;b++) sz[b]=xeno_v7_enc_blk(raw+b*XENO_V7_BLK, tmp+b*st, lut, vl);
    size_t tot=0; for(size_t b=0;b<NBLK;b++){ off[b]=tot; memcpy(comp+tot,tmp+b*st,sz[b]); tot+=sz[b]; }
    double te=xeno_now_sec()-t0;
    t0=xeno_now_sec();
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<NBLK;b++) xeno_v7_dec_blk(comp+off[b], rec+b*XENO_V7_BLK);
    double td=xeno_now_sec()-t0;
    printf("[3DGS 1M splats BF16 32 MiB] memcmp=%s | %zu B (%.2f%%) | Enc=%.2f GB/s Dec=%.2f GB/s\n",
           memcmp(raw,rec,NB)==0?"OK":"FAIL", tot, 100.0*tot/NB, (NB/1e9)/te, (NB/1e9)/td);
    free(raw); free(rec); free(tmp); free(comp); free(sz); free(off);
    return 0;
}
