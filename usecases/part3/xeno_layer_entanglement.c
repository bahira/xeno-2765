// xeno_layer_entanglement.c - cross-layer / GQA BF16 residual against a scaled base layer.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

size_t xeno_entangle_encode(const uint16_t *w_base, const uint16_t *w_next, size_t nw, uint8_t *out, uint8_t *wk) {
    double num=0, den=1e-9; size_t sp=nw>16384?16384:nw;
    for(size_t i=0;i<sp;i++){ float b=xeno_bf16_f32(w_base[i]), n=xeno_bf16_f32(w_next[i]); num+=b*n; den+=b*b; }
    float alpha=(float)(num/den); memcpy(out,&alpha,4);
    size_t pn=(nw+7)&~7ULL; uint8_t *lo=wk, *hi=wk+pn, *sc=wk+2*pn;
    for(size_t i=0;i<nw;i++){
        uint16_t pb=xeno_f32_bf16(alpha*xeno_bf16_f32(w_base[i]));
        uint16_t zz=xeno_zz16((int16_t)((uint16_t)xeno_phi_bf16(w_next[i])-(uint16_t)xeno_phi_bf16(pb)));
        lo[i]=zz&0xFF; hi[i]=zz>>8;
    }
    for(size_t i=nw;i<pn;i++) lo[i]=hi[i]=0;
    uint32_t s1=(uint32_t)xeno_tans11_comp(lo,pn,out+12,sc), s2=(uint32_t)xeno_tans11_comp(hi,pn,out+12+s1,sc);
    memcpy(out+4,&s1,4); memcpy(out+8,&s2,4); return 12+s1+s2;
}

void xeno_entangle_decode(const uint16_t *w_base, const uint8_t *in, size_t nw, uint16_t *w_next_out, uint8_t *wk) {
    float alpha; memcpy(&alpha,in,4); uint32_t s1,s2; memcpy(&s1,in+4,4); memcpy(&s2,in+8,4);
    size_t pn=(nw+7)&~7ULL; uint8_t *lo=wk, *hi=wk+pn;
    xeno_tans11_decomp(in+12,pn,lo); xeno_tans11_decomp(in+12+s1,pn,hi);
    for(size_t i=0;i<nw;i++){
        uint16_t pb=xeno_f32_bf16(alpha*xeno_bf16_f32(w_base[i]));
        uint16_t zz=(uint16_t)lo[i]|((uint16_t)hi[i]<<8);
        w_next_out[i]=xeno_inv_phi_bf16((int16_t)((uint16_t)xeno_phi_bf16(pb)+(uint16_t)xeno_unzz16(zz)));
    }
}

int main(void) {
    const size_t NW=1024*1024; uint16_t *w0=malloc(NW*2), *w1=malloc(NW*2), *w1r=malloc(NW*2); uint64_t rng=77;
    for(size_t i=0;i<NW;i++){ rng=rng*6364136223846793005ULL+1; float b=0.02f*(((int64_t)(rng>>52)-2048)/2048.0f); w0[i]=xeno_f32_bf16(b); w1[i]=xeno_f32_bf16(0.95f*b+0.0002f*sinf((float)i)); }
    uint8_t *comp=malloc(NW*3), *wk=malloc(NW*4);
    size_t csz=xeno_entangle_encode(w0,w1,NW,comp,wk);
    xeno_entangle_decode(w0,comp,NW,w1r,wk);
    printf("[Layer-Entanglement 2 MiB] memcmp=%s | %.2f%% (%zu B)\n", memcmp(w1,w1r,NW*2)==0?"OK":"FAIL", 100.0*csz/(NW*2), csz);
    return 0;
}
