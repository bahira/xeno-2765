// xeno_firewall.c - AR(4) attractor firewall: compresses a float32 stream while flagging spoofed samples.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

int main(void) {
    const size_t N=1000000, NB=N*4; float *sig=aligned_alloc(64,NB), *rec=aligned_alloc(64,NB);
    uint64_t rng=777;
    for(size_t i=0;i<N;i++){ rng=rng*6364136223846793005ULL+1; sig[i]=(float)(10.0*sin(0.08*(double)i)+3.0*cos(0.02*(double)i))+1e-4f*(((int64_t)(rng>>52)-2048)/2048.0f); }
    const size_t inj[5]={104123,250000,511850,777402,912345}; for(int k=0;k<5;k++) sig[inj[k]]+=0.08f;

    double A[6][7]={{0}};
    for(size_t i=4;i<1000;i++){ double v[5]={sig[i-1],sig[i-2],sig[i-3],sig[i-4],1.0}, y=sig[i]; for(int r=0;r<5;r++){ for(int c=0;c<5;c++) A[r][c]+=v[r]*v[c]; A[r][5]+=v[r]*y; } }
    for(int r=0;r<5;r++) A[r][r]+=1e-9; float w[5]; xeno_solve_linear(5,A,w);

    size_t rn=N-4, pn=(rn+7)&~7ULL; uint8_t *l0=malloc(pn),*l1=malloc(pn),*l2=malloc(pn),*l3=malloc(pn),*comp=malloc(NB*2),*sc=malloc(pn*2);
    uint32_t hits[64]; size_t nh=0;
    double t0=xeno_now_sec();
    for(size_t i=4;i<N;i++){
        float pd=fmaf(w[0],sig[i-1],fmaf(w[1],sig[i-2],fmaf(w[2],sig[i-3],fmaf(w[3],sig[i-4],w[4]))));
        if(__builtin_expect(fabsf(sig[i]-pd)>0.02f,0)) if(nh==0||(i-hits[nh-1]>5)) if(nh<64) hits[nh++]=(uint32_t)i;
        uint32_t zz=xeno_zz32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(sig[i]))-(uint32_t)xeno_phi_f32(xeno_f32_u32(pd))));
        size_t id=i-4; l0[id]=zz&0xFF; l1[id]=(zz>>8)&0xFF; l2[id]=(zz>>16)&0xFF; l3[id]=(zz>>24)&0xFF;
    }
    for(size_t id=rn;id<pn;id++) l0[id]=l1[id]=l2[id]=l3[id]=0;
    uint32_t psz[4]; size_t pos=36;
    psz[0]=(uint32_t)xeno_tans11_comp(l0,pn,comp+pos,sc); pos+=psz[0]; psz[1]=(uint32_t)xeno_tans11_comp(l1,pn,comp+pos,sc); pos+=psz[1];
    psz[2]=(uint32_t)xeno_tans11_comp(l2,pn,comp+pos,sc); pos+=psz[2]; psz[3]=(uint32_t)xeno_tans11_comp(l3,pn,comp+pos,sc); pos+=psz[3];
    double te=xeno_now_sec()-t0;

    t0=xeno_now_sec(); size_t dp=36;
    xeno_tans11_decomp(comp+dp,pn,l0); dp+=psz[0]; xeno_tans11_decomp(comp+dp,pn,l1); dp+=psz[1];
    xeno_tans11_decomp(comp+dp,pn,l2); dp+=psz[2]; xeno_tans11_decomp(comp+dp,pn,l3); dp+=psz[3];
    memcpy(rec,sig,16);
    for(size_t i=4;i<N;i++){
        float pd=fmaf(w[0],rec[i-1],fmaf(w[1],rec[i-2],fmaf(w[2],rec[i-3],fmaf(w[3],rec[i-4],w[4]))));
        size_t id=i-4; uint32_t zz=(uint32_t)l0[id]|((uint32_t)l1[id]<<8)|((uint32_t)l2[id]<<16)|((uint32_t)l3[id]<<24);
        rec[i]=xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_u32(pd))+(uint32_t)xeno_unzz32(zz))));
    }
    double td=xeno_now_sec()-t0;
    printf("[XENO-Firewall AR(4)] memcmp=%s | %.2f%% | Enc=%.1f Dec=%.1f MiB/s | Threats=%zu/5\n",
           memcmp(sig,rec,NB)==0?"OK":"FAIL", 100.0*pos/NB, (NB/1048576.0)/te, (NB/1048576.0)/td, nh);
    return 0;
}
