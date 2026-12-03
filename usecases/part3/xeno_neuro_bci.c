// xeno_neuro_bci.c - 256-channel BCI float32, 2D spatio-temporal predictor + tANS.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

int main(void) {
    const size_t CH=256, TN=2048, TOT=CH*TN, NB=TOT*4;
    float *orig=aligned_alloc(64,NB), *rec=aligned_alloc(64,NB);
    uint64_t rng=888;
    for(size_t c=0;c<CH;c++) for(size_t t=0;t<TN;t++){
        rng=rng*6364136223846793005ULL+1; float nz=0.01f*(((int64_t)(rng>>52)-2048)/2048.0f);
        orig[c*TN+t] = 50.0f*sinf(0.03f*t) + 20.0f*cosf(0.007f*t) + 5.0f*sinf(0.05f*t+0.1f*c) + nz;
    }
    size_t rn=(CH-1)*(TN-2), pn=(rn+7)&~7ULL, hdr_b=TN*4+(CH-1)*8;
    uint8_t *l0=malloc(pn),*l1=malloc(pn),*l2=malloc(pn),*l3=malloc(pn),*comp=malloc(NB*2),*sc=malloc(pn*2);

    double t0=xeno_now_sec();
    for(size_t c=1;c<CH;c++) for(size_t t=2;t<TN;t++){
        float pred=orig[(c-1)*TN+t] + 2.0f*(orig[c*TN+t-1]-orig[(c-1)*TN+t-1]) - (orig[c*TN+t-2]-orig[(c-1)*TN+t-2]);
        uint32_t zz=xeno_zz32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(orig[c*TN+t]))-(uint32_t)xeno_phi_f32(xeno_f32_u32(pred))));
        size_t id=(c-1)*(TN-2)+(t-2); l0[id]=zz&0xFF; l1[id]=(zz>>8)&0xFF; l2[id]=(zz>>16)&0xFF; l3[id]=(zz>>24)&0xFF;
    }
    for(size_t id=rn;id<pn;id++) l0[id]=l1[id]=l2[id]=l3[id]=0;
    uint32_t psz[4]; size_t pos=hdr_b+16;
    psz[0]=(uint32_t)xeno_tans11_comp(l0,pn,comp+pos,sc); pos+=psz[0];
    psz[1]=(uint32_t)xeno_tans11_comp(l1,pn,comp+pos,sc); pos+=psz[1];
    psz[2]=(uint32_t)xeno_tans11_comp(l2,pn,comp+pos,sc); pos+=psz[2];
    psz[3]=(uint32_t)xeno_tans11_comp(l3,pn,comp+pos,sc); pos+=psz[3];
    double te=xeno_now_sec()-t0;

    t0=xeno_now_sec();
    size_t dp=hdr_b+16;
    xeno_tans11_decomp(comp+dp,pn,l0); dp+=psz[0]; xeno_tans11_decomp(comp+dp,pn,l1); dp+=psz[1];
    xeno_tans11_decomp(comp+dp,pn,l2); dp+=psz[2]; xeno_tans11_decomp(comp+dp,pn,l3); dp+=psz[3];
    memcpy(rec, orig, TN*4);
    for(size_t c=1;c<CH;c++){ rec[c*TN+0]=orig[c*TN+0]; rec[c*TN+1]=orig[c*TN+1]; }
    for(size_t c=1;c<CH;c++) for(size_t t=2;t<TN;t++){
        float pred=rec[(c-1)*TN+t] + 2.0f*(rec[c*TN+t-1]-rec[(c-1)*TN+t-1]) - (rec[c*TN+t-2]-rec[(c-1)*TN+t-2]);
        size_t id=(c-1)*(TN-2)+(t-2);
        uint32_t zz=(uint32_t)l0[id]|((uint32_t)l1[id]<<8)|((uint32_t)l2[id]<<16)|((uint32_t)l3[id]<<24);
        rec[c*TN+t]=xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(pred))+(uint32_t)xeno_unzz32(zz))));
    }
    double td=xeno_now_sec()-t0;
    printf("[XENO-NEURO-BCI] memcmp=%s | %zu B (%.2f%%, %.2fx) | Enc=%.1f MiB/s Dec=%.1f MiB/s\n",
           memcmp(orig,rec,NB)==0?"OK":"FAIL", pos, 100.0*pos/NB, (double)NB/pos, (NB/1048576.0)/te, (NB/1048576.0)/td);
    return 0;
}
