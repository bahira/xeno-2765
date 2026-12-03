// xeno_common.h - shared helpers for the Part III frontier modules (usecases/part3).
// Standalone: this tANS-11 engine is distinct from the tANS-10 engine in core/xeno_core.h,
// kept separate so each demo compiles alone: gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp <module>.c -o <module> -lm
#ifndef XENO_COMMON_H
#define XENO_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#if defined(_WIN32) && (__STDC_VERSION__ < 201112L || defined(__MINGW32__))
// shortcut: MinGW/UCRT lacks C11 aligned_alloc; the AVX2 kernels here use unaligned
// loads/stores, so plain malloc alignment is enough (and free() stays valid).
static inline void *xeno_aligned_alloc(size_t align, size_t size) { (void)align; return malloc(size); }
#define aligned_alloc xeno_aligned_alloc
#endif

static inline double xeno_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline int xeno_bitlen32(uint32_t v) { return 32 - __builtin_clz(v); }
static inline uint32_t xeno_f32_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float xeno_u32_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t xeno_f32_bf16(float f) { uint32_t u=xeno_f32_u32(f); u+=0x7FFF+((u>>16)&1); return (uint16_t)(u>>16); }
static inline float xeno_bf16_f32(uint16_t b) { return xeno_u32_f32((uint32_t)b<<16); }

static inline int32_t xeno_phi_f32(uint32_t u) { uint32_t m=u&0x7FFFFFFFu; return (u&0x80000000u)?-(int32_t)m-1:(int32_t)m; }
static inline uint32_t xeno_inv_phi_f32(int32_t v) { return (v<0)?(0x80000000u|(uint32_t)(-(v+1))):(uint32_t)v; }
static inline int16_t xeno_phi_bf16(uint16_t u) { uint16_t m=u&0x7FFFu; return (u&0x8000u)?(int16_t)(-(int32_t)m-1):(int16_t)m; }
static inline uint16_t xeno_inv_phi_bf16(int16_t v) { return (v<0)?(uint16_t)(0x8000u|(uint16_t)(-(v+1))):(uint16_t)v; }

static inline uint32_t xeno_zz32(int32_t x) { return ((uint32_t)x<<1)^(uint32_t)(x>>31); }
static inline int32_t xeno_unzz32(uint32_t z) { return (int32_t)((z>>1)^(uint32_t)(-(int32_t)(z&1u))); }
static inline uint16_t xeno_zz16(int16_t x) { return (uint16_t)(((uint16_t)x<<1)^(uint16_t)(x>>15)); }
static inline int16_t xeno_unzz16(uint16_t z) { return (int16_t)((z>>1)^(uint16_t)(-(int16_t)(z&1u))); }
static inline float xeno_canon_pred(float p) { return (!isfinite(p) || p == 0.0f) ? 0.0f : p; } // deterministic bits for NaN/Inf/-0.0

// --- Shared tANS 11-bit 8-lanes Engine ---
#define XENO_TLOG 11
#define XENO_L11 (1u << XENO_TLOG)
#define XENO_SP11 ((XENO_L11 >> 1) + (XENO_L11 >> 3) + 3)

static inline void xeno_norm11(const uint32_t cnt[256], uint16_t norm[256]) {
    uint64_t tot=0; for(int s=0;s<256;s++) tot+=cnt[s];
    if(!tot){ memset(norm,0,512); norm[0]=XENO_L11; return; }
    int rem=XENO_L11;
    for(int s=0;s<256;s++){ if(!cnt[s]) norm[s]=0; else { uint32_t f=(uint32_t)((cnt[s]*(uint64_t)XENO_L11)/tot); if(!f)f=1; norm[s]=(uint16_t)f; rem-=(int)f; } }
    while(rem>0){ int b=-1; for(int s=0;s<256;s++) if(cnt[s]&&(b<0||cnt[s]*(uint64_t)norm[b]>cnt[b]*(uint64_t)norm[s]))b=s; norm[b]++; rem--; }
    while(rem<0){ int b=-1; for(int s=0;s<256;s++) if(norm[s]>1&&(b<0||norm[s]>norm[b]))b=s; norm[b]--; rem++; }
}

static inline size_t xeno_tans11_comp(const uint8_t *in, size_t N, uint8_t *out, uint8_t *sc) {
    uint32_t cnt[256]={0}; for(size_t i=0;i<N;i++) cnt[in[i]]++;
    uint16_t norm[256]; xeno_norm11(cnt, norm);
    uint16_t ns=0; for(int s=0;s<256;s++) if(norm[s]) ns++;
    if(ns==1){ out[0]=0xFF; out[1]=in[0]; return 2; }
    uint8_t ts[XENO_L11]; uint32_t p=0;
    for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[p]=(uint8_t)s; p=(p+XENO_SP11)&(XENO_L11-1); }
    uint32_t tot=0, ss[256], nsub[256]; for(int s=0;s<256;s++){ ss[s]=tot; tot+=norm[s]; nsub[s]=norm[s]; }
    uint16_t et[XENO_L11]; for(uint32_t i=0;i<XENO_L11;i++){ uint8_t s=ts[i]; et[ss[s]+(nsub[s]++-norm[s])]=(uint16_t)(XENO_L11+i); }
    int32_t dNb[256]={0}, dFS[256]={0};
    for(int s=0;s<256;s++){ uint32_t f=norm[s]; if(!f)continue; int m=XENO_TLOG-(xeno_bitlen32(f)-1); dNb[s]=(m<<16)-(int)(f<<m); dFS[s]=(int)ss[s]-(int)f; }
    out[0]=0x01; out[1]=(uint8_t)(ns-1); size_t hp=2;
    for(int s=0;s<256;s++) if(norm[s]){ out[hp++]=(uint8_t)s; out[hp++]=(uint8_t)(norm[s]&0xFF); out[hp++]=(uint8_t)(norm[s]>>8); }
    uint16_t *hdrs=(uint16_t*)(out+hp); uint32_t *lens=(uint32_t*)(out+hp+16); uint8_t *so=out+hp+48;
    size_t ln=N/8, ts_o=0;
    for(int l=0;l<8;l++){
        uint32_t st=XENO_L11; uint64_t bb=0; int bc=0; uint32_t rp=0;
        for(int64_t step=(int64_t)ln-1;step>=0;step--){
            uint8_t s=in[(size_t)step*8+l]; uint32_t nb=(uint32_t)((int32_t)st+dNb[s])>>16;
            bb=(bb<<nb)|(st&((1u<<nb)-1u)); bc+=(int)nb;
            while(bc>=8){ bc-=8; sc[rp++]=(uint8_t)((bb>>bc)&0xFF); bb&=(1ULL<<bc)-1ULL; }
            st=et[dFS[s]+(int32_t)(st>>nb)];
        }
        uint32_t ibp=0, sl=0; if(bc>0){ so[ts_o+sl++]=(uint8_t)((bb<<(8-bc))&0xFF); ibp=(uint32_t)(8-bc); }
        for(int32_t k=(int32_t)rp-1;k>=0;k--) so[ts_o+sl++]=sc[k];
        hdrs[l]=(uint16_t)(((st-XENO_L11)&0x7FF)|((ibp&7u)<<11)); lens[l]=sl; ts_o+=sl;
    }
    memset(so+ts_o, 0, 16);
    return hp+48+ts_o;
}

static inline void xeno_tans11_decomp(const uint8_t *in, size_t N, uint8_t *out) {
    if(in[0]==0xFF){ memset(out, in[1], N); return; }
    uint16_t norm[256]={0}, ns=(uint16_t)in[1]+1; size_t pos=2;
    for(uint16_t k=0;k<ns;k++){ uint8_t s=in[pos++]; norm[s]=(uint16_t)in[pos]|((uint16_t)in[pos+1]<<8); pos+=2; }
    uint8_t ts[XENO_L11]; uint32_t p=0;
    for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[p]=(uint8_t)s; p=(p+XENO_SP11)&(XENO_L11-1); }
    uint32_t nsub[256], tbl[XENO_L11]; for(int s=0;s<256;s++) nsub[s]=norm[s];
    for(uint32_t i=0;i<XENO_L11;i++){ uint8_t s=ts[i]; uint32_t sub=nsub[s]++; uint32_t nb=XENO_TLOG-(xeno_bitlen32(sub)-1); tbl[i]=(((sub<<nb)-XENO_L11)<<20)|(nb<<16)|s; }
    const uint16_t *hdrs=(const uint16_t*)(in+pos); const uint32_t *lens=(const uint32_t*)(in+pos+16);
    const uint8_t *cur=in+pos+48, *ptrs[8]; uint32_t st[8], bp[8];
    for(int l=0;l<8;l++){ ptrs[l]=cur; cur+=lens[l]; st[l]=hdrs[l]&0x7FF; bp[l]=(hdrs[l]>>11)&7; }
    size_t ln=N/8, step=0;
    while(step+5<=ln){
        uint64_t w0=*(const uint64_t*)ptrs[0],w1=*(const uint64_t*)ptrs[1],w2=*(const uint64_t*)ptrs[2],w3=*(const uint64_t*)ptrs[3];
        uint64_t w4=*(const uint64_t*)ptrs[4],w5=*(const uint64_t*)ptrs[5],w6=*(const uint64_t*)ptrs[6],w7=*(const uint64_t*)ptrs[7];
        for(int k=0;k<5;k++){
            uint32_t e0=tbl[st[0]],e1=tbl[st[1]],e2=tbl[st[2]],e3=tbl[st[3]],e4=tbl[st[4]],e5=tbl[st[5]],e6=tbl[st[6]],e7=tbl[st[7]];
            *(uint64_t*)(out+(step+k)*8)=((uint64_t)(uint8_t)e0)|((uint64_t)(uint8_t)e1<<8)|((uint64_t)(uint8_t)e2<<16)|((uint64_t)(uint8_t)e3<<24)|
                ((uint64_t)(uint8_t)e4<<32)|((uint64_t)(uint8_t)e5<<40)|((uint64_t)(uint8_t)e6<<48)|((uint64_t)(uint8_t)e7<<56);
            uint32_t n0=(e0>>16)&0xF,n1=(e1>>16)&0xF,n2=(e2>>16)&0xF,n3=(e3>>16)&0xF,n4=(e4>>16)&0xF,n5=(e5>>16)&0xF,n6=(e6>>16)&0xF,n7=(e7>>16)&0xF;
            st[0]=(e0>>20)+(uint32_t)_bzhi_u64(w0>>bp[0],n0); bp[0]+=n0; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(w1>>bp[1],n1); bp[1]+=n1;
            st[2]=(e2>>20)+(uint32_t)_bzhi_u64(w2>>bp[2],n2); bp[2]+=n2; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(w3>>bp[3],n3); bp[3]+=n3;
            st[4]=(e4>>20)+(uint32_t)_bzhi_u64(w4>>bp[4],n4); bp[4]+=n4; st[5]=(e5>>20)+(uint32_t)_bzhi_u64(w5>>bp[5],n5); bp[5]+=n5;
            st[6]=(e6>>20)+(uint32_t)_bzhi_u64(w6>>bp[6],n6); bp[6]+=n6; st[7]=(e7>>20)+(uint32_t)_bzhi_u64(w7>>bp[7],n7); bp[7]+=n7;
        }
        for(int l=0;l<8;l++){ ptrs[l]+=(bp[l]>>3); bp[l]&=7; } step+=5;
    }
    if(step<ln){ uint64_t ws[8]; for(int l=0;l<8;l++) ws[l]=*(const uint64_t*)ptrs[l];
        while(step<ln){ uint64_t pk=0; for(int l=0;l<8;l++){ uint32_t e=tbl[st[l]]; pk|=((uint64_t)(uint8_t)e)<<(l*8); uint32_t nb=(e>>16)&0xF; st[l]=(e>>20)+(uint32_t)_bzhi_u64(ws[l]>>bp[l],nb); bp[l]+=nb; } *(uint64_t*)(out+step*8)=pk; step++; }
    }
}

static inline void xeno_solve_linear(int n, double A[6][7], float *w_out) {
    for(int c=0;c<n;c++){
        int pv=c; for(int r=c+1;r<n;r++) if(fabs(A[r][c])>fabs(A[pv][c])) pv=r;
        for(int k=c;k<=n;k++){ double t=A[c][k]; A[c][k]=A[pv][k]; A[pv][k]=t; }
        for(int r=0;r<n;r++) if(r!=c){ double f=A[r][c]/A[c][c]; for(int k=c;k<=n;k++) A[r][k]-=f*A[c][k]; }
    }
    for(int c=0;c<n;c++) w_out[c]=(float)(A[c][n]/A[c][c]);
}

#endif
