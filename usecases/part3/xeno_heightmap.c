// xeno_heightmap.c - int32 terrain heightmap: 2D MED predictor + ZigZag + tANS-11.
// Writes _heightmap.raw for the gzip comparison.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

int main(void) {
    const int W=512, H=512; const size_t N=(size_t)W*H;
    int32_t *hm=malloc(N*4); uint64_t rng=4242;
    for(int y=0;y<H;y++) for(int x=0;x<W;x++){
        rng=rng*6364136223846793005ULL+1; int nz=(int)(rng>>58)-16;
        hm[(size_t)y*W+x]=(int32_t)(1200*sin(x/37.0)*cos(y/53.0)+700*sin((x+y)/19.0)+300*cos((x-y)/11.0)+nz);
    }
    FILE *raw=fopen("_heightmap.raw","wb"); if(raw){ fwrite(hm,4,N,raw); fclose(raw); }

    size_t rn=(H-1)*(W-1), pn=(rn+7)&~7ULL;
    uint8_t *l0=malloc(pn),*l1=malloc(pn),*l2=malloc(pn),*l3=malloc(pn),*comp=malloc(N*3),*sc=malloc(pn*2);
    size_t id=0;
    for(int y=1;y<H;y++) for(int x=1;x<W;x++){
        int32_t a=hm[(size_t)y*W+x-1], b=hm[(size_t)(y-1)*W+x], d=hm[(size_t)(y-1)*W+x-1];
        int32_t pred = (d >= (a>b?a:b)) ? (a<b?a:b) : ((d <= (a<b?a:b)) ? (a>b?a:b) : a+b-d);
        uint32_t zz=xeno_zz32(hm[(size_t)y*W+x]-pred);
        l0[id]=zz&0xFF; l1[id]=(zz>>8)&0xFF; l2[id]=(zz>>16)&0xFF; l3[id]=(zz>>24)&0xFF; id++;
    }
    for(size_t k=rn;k<pn;k++) l0[k]=l1[k]=l2[k]=l3[k]=0;
    uint32_t psz[4]; size_t pos=16;
    psz[0]=(uint32_t)xeno_tans11_comp(l0,pn,comp+pos,sc); pos+=psz[0];
    psz[1]=(uint32_t)xeno_tans11_comp(l1,pn,comp+pos,sc); pos+=psz[1];
    psz[2]=(uint32_t)xeno_tans11_comp(l2,pn,comp+pos,sc); pos+=psz[2];
    psz[3]=(uint32_t)xeno_tans11_comp(l3,pn,comp+pos,sc); pos+=psz[3];
    printf("[Heightmap 512x512 int32] XENO=%zu B (%.2f%%)\n", pos, 100.0*pos/(N*4));
    free(hm); free(l0); free(l1); free(l2); free(l3); free(comp); free(sc);
    return 0;
}
