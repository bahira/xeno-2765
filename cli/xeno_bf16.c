// xeno_bf16.c - routeur BF16 par bloc (v7/v7e/raw) de core/xeno_cross.h.
// Unite separee : core/xeno_core.h (le codec XN27 de la CLI) definit aussi les
// types v7, les deux en-tetes ne peuvent pas coexister dans une meme unite.
#include "../core/xeno_cross.h"
#include "xeno_io.h"

#define V7_BLK_MAX (8UL+2UL*XENO_V7_BLK)   // pire cas du routeur : mode raw

static double now(void){ return xeno_now_sec(); }

int xeno_bf16_pack(const char *in, const char *outp){
    uint64_t n; uint16_t *w=(uint16_t*)slurp(in,&n);
    uint64_t nw=n/2, nblk=(nw+XENO_V7_BLK-1)/XENO_V7_BLK;
    uint64_t npad=nblk*XENO_V7_BLK;
    uint16_t *wp=calloc((size_t)npad,2); memcpy(wp,w,n);
    uint8_t *comp=malloc((size_t)nblk*V7_BLK_MAX+64); uint64_t *off=malloc((size_t)nblk*8);
    double t0=now();
    uint64_t tot=xeno_compress_bf16_best(wp,(size_t)npad,comp,off);
    double t1=now();
    FILE *f=fopen(outp,"wb"); if(!f){ fprintf(stderr,"xeno: impossible d'ecrire %s\n",outp); return 1; }
    fwrite("XV7!",1,4,f); uint32_t ver=2; fwrite(&ver,4,1,f); fwrite(&nw,8,1,f); fwrite(&nblk,4,1,f); fwrite(off,8,(size_t)nblk,f);
    fwrite(comp,1,(size_t)tot,f); fclose(f);
    printf("%s : %.2f MiB BF16 -> %.2f MiB (%.2f%%) v7/v7e/raw, enc %.2f GB/s -> %s\n",
           in,nw*2/1048576.0,tot/1048576.0,100.0*tot/(nw*2),(nw*2/1e9)/(t1-t0),outp);
    free(w); free(comp); free(off); return 0;
}

int xeno_bf16_unpack(const char *in, const char *outp){
    uint64_t fsz; uint8_t *b=slurp(in,&fsz);
    if(fsz<20||memcmp(b,"XV7!",4)){ fprintf(stderr,"xeno: %s n'est pas un flux BF16 v7\n",in); return 1; }
    uint32_t ver,nblk; uint64_t nw; memcpy(&ver,b+4,4); memcpy(&nw,b+8,8); memcpy(&nblk,b+16,4);
    if(ver!=1&&ver!=2){ fprintf(stderr,"xeno: version v7 inconnue %u\n",ver); return 1; }
    const uint64_t *off=(const uint64_t*)(b+20); const uint8_t *blocks=b+20+(size_t)nblk*8;
    uint16_t *out=calloc((size_t)((nw+XENO_V7_BLK-1)/XENO_V7_BLK)*XENO_V7_BLK,2);
    double t0=now();
    if(ver==2) xeno_decompress_bf16_best(blocks,off,(size_t)nblk*XENO_V7_BLK,out);
    else if(nblk<256){
        for(long long bl=0;bl<(long long)nblk;bl++) xeno_v7_dec_blk_fast(blocks+off[bl],out+(size_t)bl*XENO_V7_BLK,0); // OMP launch cost > gain on small files
    } else {
        #pragma omp parallel for schedule(static)
        for(long long bl=0;bl<(long long)nblk;bl++) xeno_v7_dec_blk_fast(blocks+off[bl],out+(size_t)bl*XENO_V7_BLK,0);
    }
    double t1=now();
    spit(outp,(uint8_t*)out,nw*2);
    printf("%s : %.2f MiB BF16 v%d -> %.2f MiB, dec %.2f GB/s -> %s\n",in,fsz/1048576.0,ver,nw*2/1048576.0,(nw*2/1e9)/(t1-t0),outp);
    free(b); free(out); return 0;
}
