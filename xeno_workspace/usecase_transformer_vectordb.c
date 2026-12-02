#include "xeno_core.h"

typedef struct { uint32_t R, C, n_blks; uint8_t *comp; size_t *off; size_t comp_bytes; uint16_t *raw; } XMat;

static XMat make_mat(uint32_t R, uint32_t C, uint64_t seed) {
    XMat m = {R, C, ((size_t)R*C)/XENO_V7_BLK, NULL, NULL, 0, NULL};
    m.raw = aligned_alloc(64, (size_t)R*C*2);
    uint64_t rng = seed;
    for(size_t i=0;i<(size_t)R*C;i+=2){
        rng^=rng>>12; rng^=rng<<25; rng^=rng>>27;
        double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12;
        rng^=rng>>12; rng^=rng<<25; rng^=rng>>27;
        double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0);
        double r=0.02*sqrt(-2.0*log(u1)), th=6.283185307179586*u2;
        m.raw[i]=xeno_f32_to_bf16((float)(r*cos(th)));
        if(i+1<(size_t)R*C) m.raw[i+1]=xeno_f32_to_bf16((float)(r*sin(th)));
    }
    uint32_t cnt[256]={0}; size_t sp=(size_t)R*C>262144?262144:(size_t)R*C;
    for(size_t i=0;i<sp;i++) cnt[(m.raw[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    size_t st=XENO_V7_BLK*2+4096; uint8_t *tmp=aligned_alloc(64, m.n_blks*st);
    size_t *sz=malloc(m.n_blks*sizeof(size_t)); m.off=malloc(m.n_blks*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<m.n_blks;b++) sz[b]=xeno_v7_enc_blk(m.raw+b*XENO_V7_BLK, tmp+b*st, lut, vl);
    size_t tot=0; for(size_t b=0;b<m.n_blks;b++){ m.off[b]=tot; tot+=sz[b]; }
    m.comp_bytes=tot; m.comp=aligned_alloc(64, tot+64);
    for(size_t b=0;b<m.n_blks;b++) memcpy(m.comp+m.off[b], tmp+b*st, sz[b]);
    free(tmp); free(sz); return m;
}
static void xeno_gemv(const XMat *m, const float *x, float *y) {
    uint32_t rpb=XENO_V7_BLK/m->C;
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<m->n_blks;b++) xeno_v7_gemv_blk(m->comp+m->off[b], x, m->C, y+b*rpb);
}
static void raw_gemv(const XMat *m, const float *x, float *y) {
    #pragma omp parallel for schedule(static)
    for(uint32_t r=0;r<m->R;r++){
        const uint16_t *wr=m->raw+(size_t)r*m->C; __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps();
        for(uint32_t c=0;c<m->C;c+=16){
            __m256i w16=_mm256_loadu_si256((const __m256i*)(wr+c));
            a0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w16)),16)),_mm256_loadu_ps(x+c),a0);
            a1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w16,1)),16)),_mm256_loadu_ps(x+c+8),a1);
        }
        y[r]=xeno_hsum256_ps(_mm256_add_ps(a0,a1));
    }
}
static void rmsnorm(const float *x, float *o, uint32_t D){ float ss=0; for(uint32_t i=0;i<D;i++) ss+=x[i]*x[i]; float iv=1/sqrtf(ss/D+1e-5f); for(uint32_t i=0;i<D;i++) o[i]=x[i]*iv; }

int main(void) {
    const uint32_t D=2048, FFN=4096;
    XMat Wq=make_mat(D,D,1),Wk=make_mat(D,D,2),Wv=make_mat(D,D,3),Wo=make_mat(D,D,4),Wg=make_mat(FFN,D,5),Wu=make_mat(FFN,D,6),Wd=make_mat(D,FFN,7);
    size_t raw_tot=4ULL*D*D*2+3ULL*FFN*D*2, comp_tot=Wq.comp_bytes+Wk.comp_bytes+Wv.comp_bytes+Wo.comp_bytes+Wg.comp_bytes+Wu.comp_bytes+Wd.comp_bytes;
    float *x=aligned_alloc(64,D*4),*xn=aligned_alloc(64,D*4),*q=aligned_alloc(64,D*4),*k=aligned_alloc(64,D*4),*v=aligned_alloc(64,D*4),*o=aligned_alloc(64,D*4),*g=aligned_alloc(64,FFN*4),*u=aligned_alloc(64,FFN*4),*d=aligned_alloc(64,D*4),*yr=aligned_alloc(64,D*4),*yx=aligned_alloc(64,D*4);
    for(uint32_t i=0;i<D;i++) x[i]=sinf(0.1f*i);

    double braw=1e9, bxeno=1e9;
    for(int it=0;it<20;it++){ double t0=xeno_now_sec(); rmsnorm(x,xn,D); raw_gemv(&Wq,xn,q); raw_gemv(&Wk,xn,k); raw_gemv(&Wv,xn,v); raw_gemv(&Wo,v,o); for(uint32_t i=0;i<D;i++) o[i]+=x[i]; rmsnorm(o,xn,D); raw_gemv(&Wg,xn,g); raw_gemv(&Wu,xn,u); for(uint32_t i=0;i<FFN;i++) g[i]=(g[i]/(1+expf(-g[i])))*u[i]; raw_gemv(&Wd,g,d); for(uint32_t i=0;i<D;i++) yr[i]=o[i]+d[i]; double dt=xeno_now_sec()-t0; if(dt<braw) braw=dt; }
    for(int it=0;it<20;it++){ double t0=xeno_now_sec(); rmsnorm(x,xn,D); xeno_gemv(&Wq,xn,q); xeno_gemv(&Wk,xn,k); xeno_gemv(&Wv,xn,v); xeno_gemv(&Wo,v,o); for(uint32_t i=0;i<D;i++) o[i]+=x[i]; rmsnorm(o,xn,D); xeno_gemv(&Wg,xn,g); xeno_gemv(&Wu,xn,u); for(uint32_t i=0;i<FFN;i++) g[i]=(g[i]/(1+expf(-g[i])))*u[i]; xeno_gemv(&Wd,g,d); for(uint32_t i=0;i<D;i++) yx[i]=o[i]+d[i]; double dt=xeno_now_sec()-t0; if(dt<bxeno) bxeno=dt; }
    double md=0; for(uint32_t i=0;i<D;i++){ double df=fabs(yr[i]-yx[i]); if(df>md) md=df; }
    printf("XENO-Transformer: %.2f->%.2f MiB | Raw=%.2f ms (%.1f GB/s) vs XENO=%.2f ms (%.1f GB/s, %.2fx!) | err=%.2e\n",
           raw_tot/1048576.0, comp_tot/1048576.0, braw*1e3, (raw_tot/1e9)/braw, bxeno*1e3, (raw_tot/1e9)/bxeno, braw/bxeno, md);

    XMat db = make_mat(65536, 1024, 9999);
    float *qy=aligned_alloc(64,1024*4), *sr=aligned_alloc(64,65536*4), *sx=aligned_alloc(64,65536*4);
    for(int c=0;c<1024;c++) qy[c]=cosf(0.03f*c);
    double tr=1e9, tx=1e9;
    for(int it=0;it<10;it++){ double t0=xeno_now_sec(); raw_gemv(&db,qy,sr); double dt=xeno_now_sec()-t0; if(dt<tr) tr=dt; }
    for(int it=0;it<10;it++){ double t0=xeno_now_sec(); xeno_gemv(&db,qy,sx); double dt=xeno_now_sec()-t0; if(dt<tx) tx=dt; }
    printf("XENO-VectorDB (128 MiB -> %.2f MiB): Raw=%.2f ms vs XENO=%.2f ms (%.2fx!)\n", db.comp_bytes/1048576.0, tr*1e3, tx*1e3, tr/tx);
    return 0;
}
