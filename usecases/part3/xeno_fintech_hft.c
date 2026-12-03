// xeno_fintech_hft.c - L3 order book ticks: 2nd-order timestamp delta, tick price, columnar tANS.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

typedef struct __attribute__((packed)) { uint64_t ts_ns; int32_t price_ticks; uint32_t qty; uint8_t side_op; } HftTick;

size_t xeno_hft_encode(const HftTick *ticks, size_t N, uint8_t *out, uint8_t *wk) {
    memcpy(out,&ticks[0],sizeof(HftTick)); memcpy(out+sizeof(HftTick),&ticks[1],sizeof(HftTick));
    size_t rn=N-2, pn=(rn+7)&~7ULL; uint8_t *lanes[13]; for(int k=0;k<13;k++) lanes[k]=wk+k*pn;
    uint8_t *sc=wk+13*pn;
    for(size_t i=2;i<N;i++){
        int64_t dt1=(int64_t)(ticks[i-1].ts_ns-ticks[i-2].ts_ns);
        uint32_t z_ts=xeno_zz32((int32_t)((int64_t)(ticks[i].ts_ns-ticks[i-1].ts_ns)-dt1));
        uint32_t z_pr=xeno_zz32(ticks[i].price_ticks-ticks[i-1].price_ticks), z_qt=ticks[i].qty;
        size_t id=i-2;
        for(int k=0;k<4;k++){ lanes[k][id]=(z_ts>>(8*k))&0xFF; lanes[4+k][id]=(z_pr>>(8*k))&0xFF; lanes[8+k][id]=(z_qt>>(8*k))&0xFF; }
        lanes[12][id]=ticks[i].side_op;
    }
    for(size_t id=rn;id<pn;id++) for(int k=0;k<13;k++) lanes[k][id]=0;
    size_t hdr=sizeof(HftTick)*2; uint32_t *psz=(uint32_t*)(out+hdr); size_t pos=hdr+52;
    for(int k=0;k<13;k++){ psz[k]=(uint32_t)xeno_tans11_comp(lanes[k],pn,out+pos,sc); pos+=psz[k]; }
    return pos;
}

void xeno_hft_decode(const uint8_t *in, size_t N, HftTick *out, uint8_t *wk) {
    memcpy(&out[0],in,sizeof(HftTick)); memcpy(&out[1],in+sizeof(HftTick),sizeof(HftTick));
    size_t rn=N-2, pn=(rn+7)&~7ULL; uint8_t *lanes[13]; for(int k=0;k<13;k++) lanes[k]=wk+k*pn;
    size_t hdr=sizeof(HftTick)*2; const uint32_t *psz=(const uint32_t*)(in+hdr); size_t pos=hdr+52;
    for(int k=0;k<13;k++){ xeno_tans11_decomp(in+pos,pn,lanes[k]); pos+=psz[k]; }
    for(size_t i=2;i<N;i++){
        size_t id=i-2; uint32_t z_ts=0,z_pr=0,z_qt=0;
        for(int k=0;k<4;k++){ z_ts|=((uint32_t)lanes[k][id]<<(8*k)); z_pr|=((uint32_t)lanes[4+k][id]<<(8*k)); z_qt|=((uint32_t)lanes[8+k][id]<<(8*k)); }
        int64_t dt1=(int64_t)(out[i-1].ts_ns-out[i-2].ts_ns);
        out[i].ts_ns=out[i-1].ts_ns+(uint64_t)(dt1+xeno_unzz32(z_ts));
        out[i].price_ticks=out[i-1].price_ticks+xeno_unzz32(z_pr);
        out[i].qty=z_qt; out[i].side_op=lanes[12][id];
    }
}

int main(void) {
    const size_t N=65536; HftTick *tk=malloc(N*sizeof(HftTick)), *rec=malloc(N*sizeof(HftTick));
    uint64_t ts=1796100000000000ULL, rng=333; int32_t pr=450000;
    for(size_t i=0;i<N;i++){ rng=rng*6364136223846793005ULL+1; ts+=1500+(rng&127); if((rng&15)==0) pr+=((rng&16)?1:-1); tk[i].ts_ns=ts; tk[i].price_ticks=pr; tk[i].qty=(uint32_t)(10+((rng>>20)&255)); tk[i].side_op=(uint8_t)((rng>>30)&3); }
    uint8_t *comp=malloc(N*32), *wk=malloc(N*32);
    double t0=xeno_now_sec(); size_t csz=xeno_hft_encode(tk,N,comp,wk); double t1=xeno_now_sec();
    xeno_hft_decode(comp,N,rec,wk); double t2=xeno_now_sec();
    printf("[FinTech-HFT 65K] memcmp=%s | %.2f%% (%.2fx) | Enc=%.1f Dec=%.1f MiB/s\n",
           memcmp(tk,rec,N*sizeof(HftTick))==0?"OK":"FAIL", 100.0*csz/(N*sizeof(HftTick)), (double)(N*sizeof(HftTick))/csz, (N*sizeof(HftTick)/1048576.0)/(t1-t0), (N*sizeof(HftTick)/1048576.0)/(t2-t1));
    return 0;
}
