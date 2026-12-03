// xeno_gpu_cuda_simt.c - CUDA 32-lane warp kernel (compiled only under nvcc) + exact CPU SIMT reference.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
__global__ void xeno_tans32_decode_cuda(
    const uint8_t *stream, const int32_t *lane_offs, const uint16_t *hdrs,
    const uint32_t *dec_luts, const uint8_t *sm_plane, uint16_t *out_bf16,
    int steps_per_lane, int mega_tile_div
) {
    __shared__ uint32_t smem_lut[2048];
    int tile_id=blockIdx.x, tid=threadIdx.x, mega_id=tile_id/mega_tile_div;
    for(int i=tid;i<2048;i+=blockDim.x) smem_lut[i]=dec_luts[mega_id*2048+i];
    __syncthreads();
    uint16_t h=hdrs[tile_id*32+tid]; uint32_t st=h&0x7FFu, bp=(h>>11)&7u; int32_t bo=lane_offs[tile_id*32+tid];
    int base=tile_id*(steps_per_lane*32);
    for(int step=0;step<steps_per_lane;step++){
        uint32_t win=(uint32_t)stream[bo]|((uint32_t)stream[bo+1]<<8)|((uint32_t)stream[bo+2]<<16)|((uint32_t)stream[bo+3]<<24);
        uint32_t e=smem_lut[st]; uint16_t ex=(uint16_t)(e&0xFFu); uint32_t nb=(e>>16)&0xFu;
        uint32_t bits=(win>>bp)&((1u<<nb)-1u); bp+=nb; bo+=(int32_t)(bp>>3); bp&=7u; st=(e>>20)+bits;
        int idx=base+step*32+tid; uint16_t sm=sm_plane[idx];
        out_bf16[idx]=(uint16_t)(((sm&0x80u)<<8)|(ex<<7)|(sm&0x7Fu));
    }
}
#endif

static void xeno_simt32_cpu_ref(
    const uint8_t *stream, const int32_t *lane_offs, const uint16_t *hdrs,
    const uint32_t *smem_lut, const uint8_t *sm_plane, uint16_t *out_bf16, int steps_per_lane
) {
    uint32_t st[32], bp[32]; int32_t bo[32];
    for(int tid=0;tid<32;tid++){ st[tid]=hdrs[tid]&0x7FFu; bp[tid]=(hdrs[tid]>>11)&7u; bo[tid]=lane_offs[tid]; }
    for(int step=0;step<steps_per_lane;step++){
        for(int tid=0;tid<32;tid++){
            uint32_t win=(uint32_t)stream[bo[tid]]|((uint32_t)stream[bo[tid]+1]<<8)|((uint32_t)stream[bo[tid]+2]<<16)|((uint32_t)stream[bo[tid]+3]<<24);
            uint32_t e=smem_lut[st[tid]]; uint16_t ex=(uint16_t)(e&0xFFu); uint32_t nb=(e>>16)&0xFu;
            uint32_t bits=(win>>bp[tid])&((1u<<nb)-1u); bp[tid]+=nb; bo[tid]+=(int32_t)(bp[tid]>>3); bp[tid]&=7u;
            st[tid]=(e>>20)+bits; int idx=step*32+tid; uint16_t sm=sm_plane[idx];
            out_bf16[idx]=(uint16_t)(((sm&0x80u)<<8)|(ex<<7)|(sm&0x7Fu));
        }
    }
}

int main(void) {
    const int STEPS=256, N=STEPS*32; uint16_t orig[8192], rec[8192]; uint8_t exp_p[8192], sm_p[8192];
    for(int i=0;i<N;i++){ orig[i]=(uint16_t)(((118+(i%12))<<7)|(i&0x7F)); exp_p[i]=(orig[i]>>7)&0xFF; sm_p[i]=((orig[i]>>8)&0x80)|(orig[i]&0x7F); }
    uint32_t cnt[256]={0}; for(int i=0;i<N;i++) cnt[exp_p[i]]++;
    uint16_t norm[256]; xeno_norm11(cnt,norm);
    uint8_t ts[XENO_L11]; uint32_t p=0; for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[p]=(uint8_t)s; p=(p+XENO_SP11)&(XENO_L11-1); }
    uint32_t tot=0, ss[256], nsub[256], dec_lut[XENO_L11]; for(int s=0;s<256;s++){ ss[s]=tot; tot+=norm[s]; nsub[s]=norm[s]; }
    uint16_t enc_t[XENO_L11];
    for(uint32_t i=0;i<XENO_L11;i++){ uint8_t s=ts[i]; uint32_t sub=nsub[s]++; enc_t[ss[s]+(sub-norm[s])]=(uint16_t)(XENO_L11+i); uint32_t nb=XENO_TLOG-(xeno_bitlen32(sub)-1); dec_lut[i]=(((sub<<nb)-XENO_L11)<<20)|(nb<<16)|s; }
    int32_t dNb[256]={0}, dFS[256]={0}; for(int s=0;s<256;s++){ uint32_t f=norm[s]; if(!f)continue; int m=XENO_TLOG-(xeno_bitlen32(f)-1); dNb[s]=(m<<16)-(int)(f<<m); dFS[s]=(int)ss[s]-(int)f; }

    uint8_t stream[16384], rev[512]; memset(stream,0,sizeof(stream)); int32_t lane_offs[32]; uint16_t hdrs[32]; int32_t cur=0;
    for(int tid=0;tid<32;tid++){
        uint32_t st=XENO_L11; uint64_t bb=0; int bc=0, rp=0;
        for(int step=STEPS-1;step>=0;step--){
            uint8_t s=exp_p[step*32+tid]; uint32_t nb=(uint32_t)((int32_t)st+dNb[s])>>16;
            bb=(bb<<nb)|(st&((1u<<nb)-1u)); bc+=(int)nb;
            while(bc>=8){ bc-=8; rev[rp++]=(uint8_t)((bb>>bc)&0xFF); bb&=(1ULL<<bc)-1ULL; }
            st=enc_t[dFS[s]+(int32_t)(st>>nb)];
        }
        lane_offs[tid]=cur; uint32_t ibp=0;
        if(bc>0){ stream[cur++]=(uint8_t)((bb<<(8-bc))&0xFF); ibp=(uint32_t)(8-bc); }
        for(int k=rp-1;k>=0;k--) stream[cur++]=rev[k];
        hdrs[tid]=(uint16_t)(((st-XENO_L11)&0x7FF)|((ibp&7u)<<11));
    }
    xeno_simt32_cpu_ref(stream, lane_offs, hdrs, dec_lut, sm_p, rec, STEPS);
    printf("[XENO-GPU-SIMT32] memcmp=%s | exp=%d B + sm=%d B (%.2f%%)\n",
           memcmp(orig,rec,sizeof(orig))==0?"OK":"FAIL", cur, N, 100.0*(cur+N)/sizeof(orig));
    return 0;
}
