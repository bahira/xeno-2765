// Extracted verbatim from papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb (Cell 11)
// XENO-2765 v0.9 Wave 3B — Auditable standalone CUDA source
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define NX 512
#define NY 512
#define NZ 512
#define TX 64
#define TY 64
#define TZ 64
#define N_TILES (TX*TY*TZ)
#define MAX_SLOTS 32768

__global__ void wave3d_raw_step(const float* __restrict__ up, const float* __restrict__ uc, float* __restrict__ un, float u0, float c2) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y, z=blockIdx.z*blockDim.z+threadIdx.z;
    if(x>=NX||y>=NY||z>=NZ) return; size_t i=((size_t)z*NY+y)*NX+x;
    if(!x||x==NX-1||!y||y==NY-1||!z||z==NZ-1){ un[i]=u0; return; }
    float c=uc[i], lap=(uc[i+1]+uc[i-1]+uc[i+NX]+uc[i-NX]+uc[i+(size_t)NX*NY]+uc[i-(size_t)NX*NY])-6.0f*c;
    un[i]=2.0f*c-up[i]+c2*lap;
}
__global__ void xeno_mark(const int* __restrict__ td, int* __restrict__ na, int* __restrict__ al, int* __restrict__ nact, int* __restrict__ ph) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x; if(tid>=N_TILES) return;
    int tx=tid&63, ty=(tid>>6)&63, tz=tid>>12, cur=td[tid], act=(cur>0);
    if(!act){ if((tx>0&&td[tid-1]>0)||(tx<63&&td[tid+1]>0)||(ty>0&&td[tid-64]>0)||(ty<63&&td[tid+64]>0)||(tz>0&&td[tid-4096]>0)||(tz<63&&td[tid+4096]>0)) act=1; }
    if(act){ if(!cur){ int s=atomicAdd(ph,1); na[tid]=(s<MAX_SLOTS)?s:0; } else na[tid]=0; al[atomicAdd(nact,1)]=tid; } else na[tid]=0;
}
__global__ void xeno_init(int* __restrict__ td, const int* __restrict__ na, float* __restrict__ pp, float* __restrict__ pc, float u0) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x; if(tid>=N_TILES) return; int s=na[tid];
    if(s>0){ td[tid]=s; size_t b=(size_t)s*512; for(int i=0;i<512;i++){ pp[b+i]=u0; pc[b+i]=u0; } }
}
__device__ __forceinline__ float rpool(int x,int y,int z,const int* __restrict__ td,const float* __restrict__ pc){
    return __ldg(&pc[(size_t)__ldg(&td[((z>>3)<<12)|((y>>3)<<6)|(x>>3)])*512 + (((z&7)<<6)|((y&7)<<3)|(x&7))]);
}
__global__ void wave3d_xeno_step(const int* __restrict__ al, const int* __restrict__ td, const float* __restrict__ pp, const float* __restrict__ pc, float* __restrict__ pn, float u0, float c2) {
    int tid=al[blockIdx.x], s=td[tid]; if(s<=0) return;
    int tx=tid&63, ty=(tid>>6)&63, tz=tid>>12, loc=threadIdx.x, lx=loc&7, ly=(loc>>3)&7, lz=loc>>6;
    int x=(tx<<3)+lx, y=(ty<<3)+ly, z=(tz<<3)+lz; size_t oi=(size_t)s*512+loc;
    if(!x||x==NX-1||!y||y==NY-1||!z||z==NZ-1){ pn[oi]=u0; return; }
    float c=pc[oi], xp=(lx<7)?pc[oi+1]:rpool(x+1,y,z,td,pc), xm=(lx>0)?pc[oi-1]:rpool(x-1,y,z,td,pc),
          yp=(ly<7)?pc[oi+8]:rpool(x,y+1,z,td,pc), ym=(ly>0)?pc[oi-8]:rpool(x,y-1,z,td,pc),
          zp=(lz<7)?pc[oi+64]:rpool(x,y,z+1,td,pc), zm=(lz>0)?pc[oi-64]:rpool(x,y,z-1,td,pc);
    pn[oi]=2.0f*c-pp[oi]+c2*((xp+xm+yp+ym+zp+zm)-6.0f*c);
}
__global__ void verify_3d(const float* __restrict__ rc, const int* __restrict__ td, const float* __restrict__ pc, unsigned long long* bd) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y, z=blockIdx.z*blockDim.z+threadIdx.z;
    if(x>=NX||y>=NY||z>=NZ) return;
    float rv=rc[((size_t)z*NY+y)*NX+x], xv=pc[(size_t)td[((z>>3)<<12)|((y>>3)<<6)|(x>>3)]*512+(((z&7)<<6)|((y&7)<<3)|(x&7))];
    uint32_t ru,xu; memcpy(&ru,&rv,4); memcpy(&xu,&xv,4); if(ru!=xu) atomicAdd(bd,1ULL);
}
int main(void) {
    const size_t NV=(size_t)NX*NY*NZ; const float u0=1.0f, c2=0.12f; const int STEPS=12;
    float *drp,*drc,*drn,*hi=(float*)malloc(NV*4); cudaMalloc(&drp,NV*4); cudaMalloc(&drc,NV*4); cudaMalloc(&drn,NV*4);
    for(size_t i=0;i<NV;i++) hi[i]=u0;
    for(int z=248;z<264;z++) for(int y=248;y<264;y++) for(int x=248;x<264;x++){
        float dx=x-255.5f,dy=y-255.5f,dz=z-255.5f; hi[((size_t)z*NY+y)*NX+x]+=0.5f*expf(-(dx*dx+dy*dy+dz*dz)/16.0f); }
    cudaMemcpy(drp,hi,NV*4,cudaMemcpyHostToDevice); cudaMemcpy(drc,hi,NV*4,cudaMemcpyHostToDevice);
    int *hd=(int*)calloc(N_TILES,4), ph=1; float *hp=(float*)malloc((size_t)MAX_SLOTS*512*4); for(int i=0;i<512;i++) hp[i]=u0;
    for(int tz=31;tz<=32;tz++) for(int ty=31;ty<=32;ty++) for(int tx=31;tx<=32;tx++){
        int s=ph++; hd[(tz<<12)|(ty<<6)|tx]=s;
        for(int lz=0;lz<8;lz++) for(int ly=0;ly<8;ly++) for(int lx=0;lx<8;lx++)
            hp[(size_t)s*512+(lz*64+ly*8+lx)]=hi[((size_t)(tz*8+lz)*NY+(ty*8+ly))*NX+(tx*8+lx)]; }
    free(hi);
    float *dpp,*dpc,*dpn; int *dd,*dn,*dal,*dna,*dph;
    cudaMalloc(&dpp,(size_t)MAX_SLOTS*512*4); cudaMalloc(&dpc,(size_t)MAX_SLOTS*512*4); cudaMalloc(&dpn,(size_t)MAX_SLOTS*512*4);
    cudaMalloc(&dd,N_TILES*4); cudaMalloc(&dn,N_TILES*4); cudaMalloc(&dal,N_TILES*4); cudaMalloc(&dna,4); cudaMalloc(&dph,4);
    cudaMemcpy(dpp,hp,(size_t)ph*512*4,cudaMemcpyHostToDevice); cudaMemcpy(dpc,hp,(size_t)ph*512*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dpn,hp,512*4,cudaMemcpyHostToDevice); cudaMemcpy(dd,hd,N_TILES*4,cudaMemcpyHostToDevice); cudaMemcpy(dph,&ph,4,cudaMemcpyHostToDevice);
    free(hd); free(hp);

    dim3 blk(8,8,8), grd(64,64,64); cudaEvent_t st,en; cudaEventCreate(&st); cudaEventCreate(&en);
    cudaEventRecord(st); for(int s=0;s<STEPS;s++){ wave3d_raw_step<<<grd,blk>>>(drp,drc,drn,u0,c2); float*t=drp;drp=drc;drc=drn;drn=t; } cudaEventRecord(en); cudaEventSynchronize(en);
    float msr=0; cudaEventElapsedTime(&msr,st,en);
    int hna=0; cudaEventRecord(st);
    for(int s=0;s<STEPS;s++){
        cudaMemset(dna,0,4); xeno_mark<<<(N_TILES+255)/256,256>>>(dd,dn,dal,dna,dph); xeno_init<<<(N_TILES+255)/256,256>>>(dd,dn,dpp,dpc,u0);
        cudaMemcpy(&hna,dna,4,cudaMemcpyDeviceToHost); wave3d_xeno_step<<<hna,512>>>(dal,dd,dpp,dpc,dpn,u0,c2); float*t=dpp;dpp=dpc;dpc=dpn;dpn=t;
    }
    cudaEventRecord(en); cudaEventSynchronize(en); float msx=0; cudaEventElapsedTime(&msx,st,en);
    int fs=0; cudaMemcpy(&fs,dph,4,cudaMemcpyDeviceToHost); unsigned long long *dbd, hbd=0; cudaMalloc(&dbd,8); cudaMemset(dbd,0,8);
    verify_3d<<<grd,blk>>>(drc,dd,dpc,dbd); cudaDeviceSynchronize(); cudaMemcpy(&hbd,dbd,8,cudaMemcpyDeviceToHost);
    double vr=(double)(NV*12)/(1024.0*1024.0), vx=(double)((size_t)fs*512*12+N_TILES*12)/(1024.0*1024.0);
    printf("🌊 XENO-WAVE 3D (512x512x512 = 134.2M voxels, 12 steps):\n");
    printf("   Tuiles actives : %d / %d (%.2f%% élaguées) | VRAM : %.1f -> %.1f MiB (×%.1f)\n", hna, N_TILES, 100.0*(1.0-(double)hna/N_TILES), vr, vx, vr/vx);
    printf("   Temps          : Raw = %.2f ms | XENO = %.2f ms (Speedup ×%.2f) | Diffs = %llu (memcmp == 0 : %s)\n", msr, msx, msr/msx, hbd, hbd==0?"PASS":"FAIL");
    return hbd==0?0:1;
}
