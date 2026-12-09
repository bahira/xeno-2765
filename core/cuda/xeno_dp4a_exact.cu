// Extracted verbatim from papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb (Cell 5)
// XENO-2765 v0.9 Wave 3B — Auditable standalone CUDA source
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
__global__ void bucket_dp4a_kernel(const int8_t* __restrict__ sW, const int8_t* __restrict__ mW, const uint8_t* __restrict__ bW,
    const int8_t* __restrict__ sX, const int8_t* __restrict__ mX, const uint8_t* __restrict__ bX,
    const uint8_t* __restrict__ lutW, const uint8_t* __restrict__ lutX, const float* __restrict__ exc_row_sum, float* __restrict__ y, int M, int K) {
    int row = blockIdx.x; if (row >= M) return;
    __shared__ int8_t sh_sX[4864], sh_mX[4864]; __shared__ uint8_t sh_bX[4864];
    __shared__ int32_t B_ss[49], B_smx[49], B_sxmw[49], B_mm[49];
    for(int k=threadIdx.x; k<K; k+=blockDim.x){ sh_sX[k]=sX[k]; sh_mX[k]=mX[k]; sh_bX[k]=bX[k]; }
    for(int k=threadIdx.x; k<49; k+=blockDim.x){ B_ss[k]=0; B_smx[k]=0; B_sxmw[k]=0; B_mm[k]=0; }
    __syncthreads();
    const int8_t *rs=sW+(size_t)row*K, *rm=mW+(size_t)row*K; const uint8_t *rb=bW+(size_t)row*K;
    for(int c=threadIdx.x*4; c+3<K; c+=blockDim.x*4){
        int32_t ws4=*(const int32_t*)(rs+c), wm4=*(const int32_t*)(rm+c); uint32_t bw4=*(const uint32_t*)(rb+c);
        int32_t xs4=*(const int32_t*)(sh_sX+c), xm4=*(const int32_t*)(sh_mX+c); uint32_t bx4=*(const uint32_t*)(sh_bX+c);
        #pragma unroll
        for(int j=0;j<4;j++){
            uint8_t bw=(bw4>>(j*8))&0xFFu, bx=(bx4>>(j*8))&0xFFu;
            if(bw<7 && bx<7){ int m=(0xFF<<(j*8)), bi=bw*7+bx;
                atomicAdd(&B_ss[bi], __dp4a(ws4&m, xs4&m, 0)); atomicAdd(&B_smx[bi], __dp4a(ws4&m, xm4&m, 0));
                atomicAdd(&B_sxmw[bi], __dp4a(xs4&m, wm4&m, 0)); atomicAdd(&B_mm[bi], __dp4a(wm4&m, xm4&m, 0));
            }
        }
    }
    __syncthreads();
    if(threadIdx.x==0){
        double acc = (double)exc_row_sum[row];
        for(int bw=0;bw<7;bw++) for(int bx=0;bx<7;bx++){
            int k=bw*7+bx; int64_t B=16384LL*B_ss[k]+128LL*((int64_t)B_smx[k]+B_sxmw[k])+B_mm[k];
            if(B!=0) acc += ldexp((double)B, (int)lutW[bw]+(int)lutX[bx]-268);
        }
        y[row]=(float)acc;
    }
}
extern "C" void run_dp4a(const void* sW, const void* mW, const void* bW, const void* sX, const void* mX, const void* bX,
                         const void* lutW, const void* lutX, const void* exc, void* y, int M, int K, cudaStream_t st) {
    bucket_dp4a_kernel<<<M, 128, 0, st>>>((const int8_t*)sW,(const int8_t*)mW,(const uint8_t*)bW,(const int8_t*)sX,(const int8_t*)mX,(const uint8_t*)bX,
                                           (const uint8_t*)lutW,(const uint8_t*)lutX,(const float*)exc,(float*)y,M,K);
}
