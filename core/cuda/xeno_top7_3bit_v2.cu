// Extracted verbatim from papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb (Cell 7)
// XENO-2765 v0.9 Wave 3B — Auditable standalone CUDA source
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

__device__ __forceinline__ float warp_red(float v) {
    for (int o=16; o>0; o>>=1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return v;
}

__global__ void gemv_bf16_raw_u4(const uint4* __restrict__ W4, const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    int row = blockIdx.x; if (row >= M) return; int K8 = K >> 3; const uint4* wr = W4 + (size_t)row * K8; float sum = 0.0f;
    for (int idx = threadIdx.x; idx < K8; idx += blockDim.x) {
        uint4 v = __ldg(&wr[idx]); int c = idx << 3; const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int j=0; j<8; j++) sum += __uint_as_float(((uint32_t)p[j])<<16) * __ldg(&x[c+j]);
    }
    sum = warp_red(sum); __shared__ float sm[32]; int lane=threadIdx.x&31, wid=threadIdx.x>>5;
    if (!lane) sm[wid]=sum; __syncthreads();
    if (!wid) { float bs=(lane<(blockDim.x>>5))?sm[lane]:0.0f; bs=warp_red(bs); if(!lane) y[row]=bs; }
}

__device__ __forceinline__ float dec_t7(uint8_t sm, uint32_t code, uint64_t lut64) {
    uint32_t e = (uint32_t)((lut64 >> (code << 3)) & 0xFFu);
    return (code < 7u) ? __uint_as_float((((uint32_t)(sm&0x80u))<<24) | (e<<23) | (((uint32_t)(sm&0x7Fu))<<16)) : 0.0f;
}

__global__ void gemv_top7_3bit_v2(const uint4* __restrict__ slo, const uint4* __restrict__ shi,
    const uint32_t* __restrict__ w0a, const uint32_t* __restrict__ w1a, const uint32_t* __restrict__ w2a,
    uint64_t lut64, const float* __restrict__ x, float* __restrict__ y, int M, int K,
    const int* __restrict__ ep, const int* __restrict__ ec, const uint16_t* __restrict__ ev) {
    int row = blockIdx.x; if (row >= M) return;
    int n_sb = K >> 10, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    size_t rbase = (size_t)row * (n_sb << 5); float sum = 0.0f;
    for (int sb = wid; sb < n_sb; sb += nw) {
        size_t idx = rbase + ((size_t)sb << 5) + lane;
        uint4 vlo=__ldg(&slo[idx]), vhi=__ldg(&shi[idx]);
        uint32_t a=__ldg(&w0a[idx]), b=__ldg(&w1a[idx]), c=__ldg(&w2a[idx]);
        const uint8_t *pl=reinterpret_cast<const uint8_t*>(&vlo), *ph=reinterpret_cast<const uint8_t*>(&vhi);
        int cb = (sb << 10) + lane;
        #pragma unroll
        for (int j=0;j<10;j++){ sum += dec_t7(pl[j], a&7u, lut64)*__ldg(&x[cb+(j<<5)]); a>>=3; }
        sum += dec_t7(pl[10], (a&3u)|((b&1u)<<2), lut64)*__ldg(&x[cb+(10<<5)]); b>>=1;
        #pragma unroll
        for (int j=11;j<16;j++){ sum += dec_t7(pl[j], b&7u, lut64)*__ldg(&x[cb+(j<<5)]); b>>=3; }
        #pragma unroll
        for (int j=16;j<21;j++){ sum += dec_t7(ph[j-16], b&7u, lut64)*__ldg(&x[cb+(j<<5)]); b>>=3; }
        sum += dec_t7(ph[5], (b&1u)|((c&3u)<<1), lut64)*__ldg(&x[cb+(21<<5)]); c>>=2;
        #pragma unroll
        for (int j=22;j<32;j++){ sum += dec_t7(ph[j-16], c&7u, lut64)*__ldg(&x[cb+(j<<5)]); c>>=3; }
    }
    for (int idx=ep[row]+threadIdx.x; idx<ep[row+1]; idx+=blockDim.x)
        sum += __uint_as_float(((uint32_t)ev[idx])<<16)*__ldg(&x[ec[idx]]);
    sum = warp_red(sum); __shared__ float sm[32]; if(!lane) sm[wid]=sum; __syncthreads();
    if(!wid){ float bs=(lane<nw)?sm[lane]:0.0f; bs=warp_red(bs); if(!lane) y[row]=bs; }
}

static float bf_f32(uint16_t b){ uint32_t u=((uint32_t)b)<<16; float f; memcpy(&f,&u,4); return f; }
int main(void) {
    const int M=4096, K=8192, n_sb=K/1024; size_t NK=(size_t)M*K, slots=(size_t)M*n_sb*32;
    uint16_t *hW=(uint16_t*)malloc(NK*2); float *hx=(float*)malloc(K*4), *hy=(float*)malloc(M*4);
    uint8_t le[7]={120,121,122,123,124,125,126}; uint64_t l64=0; for(int i=0;i<7;i++) l64|=((uint64_t)le[i])<<(i*8);
    uint8_t *hlo=(uint8_t*)calloc(slots,16), *hhi=(uint8_t*)calloc(slots,16);
    uint32_t *hw0=(uint32_t*)calloc(slots,4),*hw1=(uint32_t*)calloc(slots,4),*hw2=(uint32_t*)calloc(slots,4);
    int *hep=(int*)calloc(M+1,4), *hec=(int*)malloc(NK*4); uint16_t *hev=(uint16_t*)malloc(NK*2); uint32_t rng=42u; int ec=0;
    for(size_t i=0;i<NK;i++){ rng=rng*1664525u+1013904223u; uint8_t e=((rng%1000u)<2u)?131:le[(rng>>8)%7u]; hW[i]=(uint16_t)(((rng>>31)<<15)|(e<<7)|((rng>>16)&0x7Fu)); }
    for(int r=0;r<M;r++){ hep[r]=ec; for(int sb=0;sb<n_sb;sb++) for(int l=0;l<32;l++){
        uint32_t w0=0,w1=0,w2=0; size_t sl=((size_t)r*n_sb+sb)*32+l;
        for(int j=0;j<32;j++){ int c=sb*1024+j*32+l; uint16_t bf=hW[(size_t)r*K+c]; uint8_t e=(bf>>7)&0xFFu, sm=((bf>>8)&0x80u)|(bf&0x7Fu);
            if(j<16) hlo[sl*16+j]=sm; else hhi[sl*16+j-16]=sm; uint32_t cd=7u; for(uint32_t k=0;k<7;k++) if(le[k]==e){cd=k;break;}
            if(cd==7u){ hec[ec]=c; hev[ec]=bf; ec++; } uint32_t bo=j*3u;
            if(bo<=29) w0|=cd<<bo; else if(bo==30){w0|=(cd&3u)<<30; w1|=(cd>>2)&1u;} else if(bo<62) w1|=cd<<(bo-32);
            else if(bo==63){w1|=(cd&1u)<<31; w2|=(cd>>1)&3u;} else w2|=cd<<(bo-64); }
        hw0[sl]=w0; hw1[sl]=w1; hw2[sl]=w2; } }
    hep[M]=ec; for(int c=0;c<K;c++){ rng=rng*1664525u+1013904223u; hx[c]=(float)((int32_t)rng)/2147483648.0f; }

    uint4 *dW4,*dlo,*dhi; uint32_t *dw0,*dw1,*dw2; int *dep,*dec; uint16_t *dev; float *dx,*dyr,*dyt;
    cudaMalloc(&dW4,NK*2); cudaMalloc(&dlo,slots*16); cudaMalloc(&dhi,slots*16); cudaMalloc(&dw0,slots*4); cudaMalloc(&dw1,slots*4); cudaMalloc(&dw2,slots*4);
    cudaMalloc(&dep,(M+1)*4); cudaMalloc(&dec,ec*4); cudaMalloc(&dev,ec*2); cudaMalloc(&dx,K*4); cudaMalloc(&dyr,M*4); cudaMalloc(&dyt,M*4);
    cudaMemcpy(dW4,hW,NK*2,cudaMemcpyHostToDevice); cudaMemcpy(dlo,hlo,slots*16,cudaMemcpyHostToDevice); cudaMemcpy(dhi,hhi,slots*16,cudaMemcpyHostToDevice);
    cudaMemcpy(dw0,hw0,slots*4,cudaMemcpyHostToDevice); cudaMemcpy(dw1,hw1,slots*4,cudaMemcpyHostToDevice); cudaMemcpy(dw2,hw2,slots*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dep,hep,(M+1)*4,cudaMemcpyHostToDevice); cudaMemcpy(dec,hec,ec*4,cudaMemcpyHostToDevice); cudaMemcpy(dev,hev,ec*2,cudaMemcpyHostToDevice); cudaMemcpy(dx,hx,K*4,cudaMemcpyHostToDevice);

    gemv_bf16_raw_u4<<<M,256>>>(dW4,dx,dyr,M,K); gemv_top7_3bit_v2<<<M,256>>>(dlo,dhi,dw0,dw1,dw2,l64,dx,dyt,M,K,dep,dec,dev); cudaDeviceSynchronize();
    cudaEvent_t st,en; cudaEventCreate(&st); cudaEventCreate(&en);
    cudaEventRecord(st); for(int i=0;i<100;i++) gemv_bf16_raw_u4<<<M,256>>>(dW4,dx,dyr,M,K); cudaEventRecord(en); cudaEventSynchronize(en);
    float msr=0; cudaEventElapsedTime(&msr,st,en); msr/=100;
    cudaEventRecord(st); for(int i=0;i<100;i++) gemv_top7_3bit_v2<<<M,256>>>(dlo,dhi,dw0,dw1,dw2,l64,dx,dyt,M,K,dep,dec,dev); cudaEventRecord(en); cudaEventSynchronize(en);
    float mst=0; cudaEventElapsedTime(&mst,st,en); mst/=100;

    cudaMemcpy(hy,dyt,M*4,cudaMemcpyDeviceToHost); double mdy=0;
    for(int r=0;r<M;r++){ double ref=0; for(int c=0;c<K;c++) ref+=(double)bf_f32(hW[(size_t)r*K+c])*hx[c]; double d=fabs((double)hy[r]-ref); if(d>mdy) mdy=d; }
    double gr=(double)(NK*2)/1e9, gt=(double)(slots*44+ec*6)/1e9;
    printf("🚀 GPU CUDA Lossless Top7-3Bit (%dx%d BF16, %.2f%% CSR outliers):\n", M, K, 100.0*ec/NK);
    printf("   Raw BF16 (uint4)       : %.3f ms | VRAM = %.2f GB/s\n", msr, gr/(msr*1e-3));
    printf("   Top7-3Bit (Coalesced)  : %.3f ms | VRAM = %.2f GB/s | Eff. BF16 BW = %.2f GB/s\n", mst, gt/(mst*1e-3), gr/(mst*1e-3));
    printf("   Speedup vs Raw uint4   : ×%.2f | max|dy| vs FP64 = %.3e\n", msr/mst, mdy);
    return 0;
}
