// Extracted verbatim from papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb (Cell 11)
// XENO-2765 v0.9 Wave 3B — Auditable standalone CUDA source
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#define D 128
#define TILE 32

__global__ void kv_bf(const float4* __restrict__ K4, const float4* __restrict__ Q4, float* __restrict__ sc, int np) {
    int p=blockIdx.x; if(p>=np) return; int t=threadIdx.x; const float4* tok=K4+((size_t)p*TILE+t)*(D>>2); float a=0;
    #pragma unroll
    for(int i=0;i<(D>>2);i++){ float4 k=tok[i],q=Q4[i]; a+=k.x*q.x+k.y*q.y+k.z*q.z+k.w*q.w; }
    sc[(size_t)p*TILE+t]=a;
}

__global__ void kv_hf(const float4* __restrict__ K4, const float4* __restrict__ Q4, const float4* __restrict__ U4, const float4* __restrict__ Qa4,
                      float tau, float* __restrict__ sc, int* __restrict__ act, int np) {
    int p=blockIdx.x; if(p>=np) return; int t=threadIdx.x;
    float4 u=U4[(size_t)p*(D>>2)+t], q=Qa4[t]; float b=u.x*q.x+u.y*q.y+u.z*q.z+u.w*q.w;
    for(int o=16;o>0;o>>=1) b+=__shfl_down_sync(0xFFFFFFFFu,b,o);
    if(__shfl_sync(0xFFFFFFFFu,b,0)<=tau){ sc[(size_t)p*TILE+t]=-1e9f; return; }
    if(!t) atomicAdd(act,1);
    const float4* tok=K4+((size_t)p*TILE+t)*(D>>2); float a=0;
    #pragma unroll
    for(int i=0;i<(D>>2);i++){ float4 k=tok[i],qv=Q4[i]; a+=k.x*qv.x+k.y*qv.y+k.z*qv.z+k.w*qv.w; }
    sc[(size_t)p*TILE+t]=a;
}

static inline float rsym(uint32_t *r){ *r=(*r)*1664525u+1013904223u; return (float)((int32_t)(*r))/2147483648.0f; }
int main(void) {
    const int NP=16384; const size_t NK=(size_t)NP*TILE*D;
    float *hK=(float*)malloc(NK*4), *hU=(float*)malloc((size_t)NP*D*4), hQ[D], hQa[D]; uint32_t r=777u;
    for(int d=0;d<D;d++){ hQ[d]=rsym(&r); hQa[d]=fabsf(hQ[d]); }
    for(int p=0;p<NP;p++){ float sc=((p%40)==0)?1.25f:0.05f, mx[D]={0};
        for(int t=0;t<TILE;t++) for(int d=0;d<D;d++){ float v=rsym(&r)*sc; hK[((size_t)p*TILE+t)*D+d]=v; if(fabsf(v)>mx[d]) mx[d]=fabsf(v); }
        for(int d=0;d<D;d++){ int e=0; frexpf(mx[d],&e); hU[(size_t)p*D+d]=mx[d]==0?0.0f:ldexpf(1.0f,e); } }
    float4 *dK,*dQ,*dU,*dQa; float *ds1,*ds2; int *da;
    cudaMalloc(&dK,NK*4); cudaMalloc(&dU,(size_t)NP*D*4); cudaMalloc(&dQ,D*4); cudaMalloc(&dQa,D*4); cudaMalloc(&ds1,(size_t)NP*TILE*4); cudaMalloc(&ds2,(size_t)NP*TILE*4); cudaMalloc(&da,4);
    cudaMemcpy(dK,hK,NK*4,cudaMemcpyHostToDevice); cudaMemcpy(dU,hU,(size_t)NP*D*4,cudaMemcpyHostToDevice); cudaMemcpy(dQ,hQ,D*4,cudaMemcpyHostToDevice); cudaMemcpy(dQa,hQa,D*4,cudaMemcpyHostToDevice);
    float tau=4.5f; kv_bf<<<NP,TILE>>>(dK,dQ,ds1,NP); cudaMemset(da,0,4); kv_hf<<<NP,TILE>>>(dK,dQ,dU,dQa,tau,ds2,da,NP); cudaDeviceSynchronize();
    cudaEvent_t st,en; cudaEventCreate(&st); cudaEventCreate(&en);
    cudaEventRecord(st); for(int i=0;i<50;i++) kv_bf<<<NP,TILE>>>(dK,dQ,ds1,NP); cudaEventRecord(en); cudaEventSynchronize(en); float mb=0; cudaEventElapsedTime(&mb,st,en); mb/=50;
    cudaMemset(da,0,4); cudaEventRecord(st); for(int i=0;i<50;i++) kv_hf<<<NP,TILE>>>(dK,dQ,dU,dQa,tau,ds2,da,NP); cudaEventRecord(en); cudaEventSynchronize(en); float mh=0; cudaEventElapsedTime(&mh,st,en); mh/=50;
    int act=0; cudaMemcpy(&act,da,4,cudaMemcpyDeviceToHost); float *hs1=(float*)malloc((size_t)NP*TILE*4), *hs2=(float*)malloc((size_t)NP*TILE*4);
    cudaMemcpy(hs1,ds1,(size_t)NP*TILE*4,cudaMemcpyDeviceToHost); cudaMemcpy(hs2,ds2,(size_t)NP*TILE*4,cudaMemcpyDeviceToHost);
    int hb=0,hh=0; for(size_t i=0;i<(size_t)NP*TILE;i++){ if(hs1[i]>tau) hb++; if(hs2[i]>tau) hh++; }
    printf("🌌 CUDA Hölder Fused (524,288 tokens = 256 MiB hors-L2):\n");
    printf("   Élagués = %.2f%% | Hits BF=%d vs Hölder=%d (Recall 100%% = %s)\n", 100.0*(1.0-(double)act/(50.0*NP)), hb, hh, hb==hh?"TRUE":"FALSE");
    printf("   Bruteforce = %.3f ms (%.1f GB/s) | Hölder Fused = %.3f ms (%.1f GB/s equiv.) -> Speedup ×%.2f\n", mb,(NK*4.0/1e9)/(mb*1e-3), mh,(NK*4.0/1e9)/(mh*1e-3), mb/mh);
    return 0;
}
