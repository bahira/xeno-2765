// xeno_sdr_audio.c - complex I/Q float32 (SDR / audio) with a coupled rotation predictor + tANS.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

size_t xeno_sdr_encode(const float *iq, size_t n_cplx, uint8_t *out, uint8_t *wk) {
    double nr=0, ni=0, den=1e-9; size_t sp=n_cplx>4096?4096:n_cplx;
    for(size_t t=1;t<sp;t++){ double i0=iq[2*(t-1)],q0=iq[2*(t-1)+1],i1=iq[2*t],q1=iq[2*t+1]; nr+=i1*i0+q1*q0; ni+=q1*i0-i1*q0; den+=i0*i0+q0*q0; }
    float ar=(float)(nr/den), ai=(float)(ni/den); memcpy(out,&ar,4); memcpy(out+4,&ai,4); memcpy(out+8,iq,8);
    size_t rn=(n_cplx-1)*2, pn=(rn+7)&~7ULL; uint8_t *l0=wk,*l1=wk+pn,*l2=wk+2*pn,*l3=wk+3*pn,*sc=wk+4*pn;
    for(size_t t=1;t<n_cplx;t++){
        float i0=iq[2*(t-1)], q0=iq[2*(t-1)+1], pi=fmaf(ar,i0,-ai*q0), pq=fmaf(ai,i0,ar*q0);
        uint32_t zzi=xeno_zz32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(iq[2*t]))-(uint32_t)xeno_phi_f32(xeno_f32_u32(pi))));
        uint32_t zzq=xeno_zz32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(iq[2*t+1]))-(uint32_t)xeno_phi_f32(xeno_f32_u32(pq))));
        size_t id0=2*(t-1), id1=id0+1;
        l0[id0]=zzi&0xFF; l1[id0]=(zzi>>8)&0xFF; l2[id0]=(zzi>>16)&0xFF; l3[id0]=(zzi>>24)&0xFF;
        l0[id1]=zzq&0xFF; l1[id1]=(zzq>>8)&0xFF; l2[id1]=(zzq>>16)&0xFF; l3[id1]=(zzq>>24)&0xFF;
    }
    for(size_t i=rn;i<pn;i++) l0[i]=l1[i]=l2[i]=l3[i]=0;
    uint32_t *psz=(uint32_t*)(out+16); size_t pos=32;
    psz[0]=(uint32_t)xeno_tans11_comp(l0,pn,out+pos,sc); pos+=psz[0]; psz[1]=(uint32_t)xeno_tans11_comp(l1,pn,out+pos,sc); pos+=psz[1];
    psz[2]=(uint32_t)xeno_tans11_comp(l2,pn,out+pos,sc); pos+=psz[2]; psz[3]=(uint32_t)xeno_tans11_comp(l3,pn,out+pos,sc); pos+=psz[3];
    return pos;
}

void xeno_sdr_decode(const uint8_t *in, size_t n_cplx, float *iq_out, uint8_t *wk) {
    float ar,ai; memcpy(&ar,in,4); memcpy(&ai,in+4,4); memcpy(iq_out,in+8,8);
    size_t rn=(n_cplx-1)*2, pn=(rn+7)&~7ULL; uint8_t *l0=wk,*l1=wk+pn,*l2=wk+2*pn,*l3=wk+3*pn;
    const uint32_t *psz=(const uint32_t*)(in+16); size_t pos=32;
    xeno_tans11_decomp(in+pos,pn,l0); pos+=psz[0]; xeno_tans11_decomp(in+pos,pn,l1); pos+=psz[1];
    xeno_tans11_decomp(in+pos,pn,l2); pos+=psz[2]; xeno_tans11_decomp(in+pos,pn,l3); pos+=psz[3];
    for(size_t t=1;t<n_cplx;t++){
        float i0=iq_out[2*(t-1)], q0=iq_out[2*(t-1)+1], pi=fmaf(ar,i0,-ai*q0), pq=fmaf(ai,i0,ar*q0);
        size_t id0=2*(t-1), id1=id0+1;
        uint32_t zzi=(uint32_t)l0[id0]|((uint32_t)l1[id0]<<8)|((uint32_t)l2[id0]<<16)|((uint32_t)l3[id0]<<24);
        uint32_t zzq=(uint32_t)l0[id1]|((uint32_t)l1[id1]<<8)|((uint32_t)l2[id1]<<16)|((uint32_t)l3[id1]<<24);
        iq_out[2*t]   = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(pi))+(uint32_t)xeno_unzz32(zzi))));
        iq_out[2*t+1] = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(pq))+(uint32_t)xeno_unzz32(zzq))));
    }
}

int main(void) {
    const size_t NC=262144, NB=NC*8; float *iq=malloc(NB), *rec=malloc(NB); uint64_t rng=99;
    for(size_t t=0;t<NC;t++){ rng=rng*6364136223846793005ULL+1; float nz=1e-4f*(((int64_t)(rng>>52)-2048)/2048.0f); double ang=0.17*(double)t; iq[2*t]=(float)(1.2*cos(ang))+nz; iq[2*t+1]=(float)(1.2*sin(ang))+nz; }
    uint8_t *comp=malloc(NB*2), *wk=malloc(NB*4);
    double t0=xeno_now_sec(); size_t csz=xeno_sdr_encode(iq,NC,comp,wk); double t1=xeno_now_sec();
    xeno_sdr_decode(comp,NC,rec,wk); double t2=xeno_now_sec();
    printf("[SDR-Audio I/Q 2 MiB] memcmp=%s | %.2f%% | Enc=%.1f MiB/s Dec=%.1f MiB/s\n",
           memcmp(iq,rec,NB)==0?"OK":"FAIL", 100.0*csz/NB, (NB/1048576.0)/(t1-t0), (NB/1048576.0)/(t2-t1));
    return 0;
}
