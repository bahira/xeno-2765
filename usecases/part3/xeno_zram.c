// xeno_zram.c - mixed AI+OS memory pages: route each 32 KiB page to the engine
// that matches its statistics, vs zlib -1 on the whole buffer.
//   page type 0: BF16 weights      -> XENO-SIMD v7 (vpshufb Top-15)
//   page type 1: ReLU BF16         -> XENO-SIMD v7
//   page type 2: float32 signal    -> Mode 5 (AR(2) + phi + tANS)
//   page type 3: JSON log lines   -> Mode 4 (LZP+BWT+MTF+RUNA/RUNB)
// Usage: xeno_zram
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "../../core/xeno_core.h"
#include "../../cli/miniz/miniz.h"

static size_t enc_v7_page(const uint16_t *w, uint8_t *out) {
    uint32_t cnt[256]={0}; for(int i=0;i<XENO_V7_BLK;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    return xeno_v7_enc_blk(w, out, lut, vl);
}

int main(void) {
    const size_t PAGE=32768, NP=256, TOTAL=PAGE*NP;
    uint8_t *buf=malloc(TOTAL);
    uint64_t rng=0xC0FFEE123456789ULL;
    for(size_t p=0;p<NP;p++){
        uint8_t *pg=buf+p*PAGE; int type=(int)(p%4);
        if(type==0){ uint16_t *w=(uint16_t*)pg; for(int i=0;i<XENO_V7_BLK;i++){ rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12; rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0); w[i]=xeno_f32_to_bf16((float)(0.02*sqrt(-2*log(u1))*cos(6.283185307179586*u2))); } }
        else if(type==1){ uint16_t *w=(uint16_t*)pg; for(int i=0;i<XENO_V7_BLK;i++){ rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u1=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12; rng^=rng>>12;rng^=rng<<25;rng^=rng>>27; double u2=((rng*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0); float v=(float)(0.5*sqrt(-2*log(u1))*cos(6.283185307179586*u2)); w[i]=xeno_f32_to_bf16(v>0?v:0); } }
        else if(type==2){ float *f=(float*)pg; for(int i=0;i<8192;i++) f[i]=(float)(0.6*sin(0.045*i)+0.35*cos(0.091*i)+0.05*sin(0.007*i)); }
        else { size_t pos=0; int sq=(int)p*97; while(pos<PAGE-80){ pos+=(size_t)snprintf((char*)pg+pos,PAGE-pos,"{\"t\":%d,\"alt\":%.2f,\"bat\":98.4,\"status\":\"NOMINAL\"}\n",sq,120.5+(sq%10)*0.1); sq++; } while(pos<PAGE) pg[pos++]=' '; }
    }

    mz_ulong zl=mz_compressBound(TOTAL); uint8_t *z=malloc(zl); mz_compress2(z,&zl,buf,(mz_ulong)TOTAL,1);
    printf("[XENO-ZRAM 8 MiB, 256 pages x 32 KiB] zlib -1: %lu B (%.2f%%)\n",(unsigned long)zl,100.0*zl/TOTAL);

    uint8_t *out=malloc(PAGE*3+65536), *wk=malloc(PAGE*6+65536);
    size_t per[4]={0}, raw[4]={0};
    for(size_t p=0;p<NP;p++){
        uint8_t *pg=buf+p*PAGE; int type=(int)(p%4); size_t c=0;
        if(type==0||type==1) c=enc_v7_page((const uint16_t*)pg,out);
        else if(type==2) c=xeno_enc_m5((const float*)pg,8192,out,wk);
        else c=xeno_enc_m4(pg,PAGE,out);
        per[type]+=c; raw[type]+=PAGE;
    }
    const char *nm[4]={"BF16 weights","ReLU BF16","float32 signal","JSON logs"};
    size_t tot=0; for(int t=0;t<4;t++){ printf("  %-15s %zu/%zu = %.2f%%\n",nm[t],per[t],raw[t],100.0*per[t]/raw[t]); tot+=per[t]; }
    printf("  XENO total: %zu B (%.2f%%) | vs zlib -1: %.2fx smaller\n",tot,100.0*tot/TOTAL,(double)zl/tot);
    return 0;
}
