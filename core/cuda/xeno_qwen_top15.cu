// Extracted verbatim from papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb (Cell 9)
// XENO-2765 v0.9 Wave 3B — Auditable standalone CUDA source
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ float dec_4b(uint8_t sm, uint32_t code, uint64_t llo, uint64_t lhi) {
    uint64_t src = (code < 8u) ? llo : lhi;
    uint32_t e = (uint32_t)((src >> ((code & 7u) << 3)) & 0xFFu);
    return (code < 15u) ? __uint_as_float((((uint32_t)(sm&0x80u))<<24) | (e<<23) | (((uint32_t)(sm&0x7Fu))<<16)) : 0.0f;
}

__global__ void gemv_t15_1w(const uint32_t* __restrict__ smp, const uint16_t* __restrict__ exp, uint64_t llo, uint64_t lhi,
    const __half* __restrict__ x, const __half* __restrict__ bias, __half* __restrict__ y, int M, int K,
    const int* __restrict__ erp, const int* __restrict__ ec, const uint16_t* __restrict__ ev) {
    int wid=threadIdx.x>>5, lane=threadIdx.x&31, row=blockIdx.x*4+wid; if(row>=M) return;
    int nt=K>>7; size_t rb=(size_t)row*nt*32; float sum=0.0f;
    for(int t=0; t<nt; t++){
        size_t idx=rb+((size_t)t<<5)+lane; uint32_t sm4=__ldg(&smp[idx]); uint16_t ex4=__ldg(&exp[idx]); int cb=(t<<7)+lane;
        #pragma unroll
        for(int j=0;j<4;j++) sum += dec_4b((sm4>>(j<<3))&0xFFu, (ex4>>(j<<2))&0xFu, llo, lhi) * __half2float(__ldg(&x[cb+(j<<5)]));
    }
    for(int i=__ldg(&erp[row])+lane; i<__ldg(&erp[row+1]); i+=32)
        sum += __uint_as_float(((uint32_t)__ldg(&ev[i]))<<16) * __half2float(__ldg(&x[__ldg(&ec[i])]));
    for(int o=16;o>0;o>>=1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
    if(!lane){ if(bias) sum += __half2float(__ldg(&bias[row])); y[row] = __float2half(sum); }
}

__global__ void gemv_t15_sk(const uint32_t* __restrict__ smp, const uint16_t* __restrict__ exp, uint64_t llo, uint64_t lhi,
    const __half* __restrict__ x, const __half* __restrict__ bias, __half* __restrict__ y, int M, int K,
    const int* __restrict__ erp, const int* __restrict__ ec, const uint16_t* __restrict__ ev) {
    int row=blockIdx.x; if(row>=M) return; int wid=threadIdx.x>>5, lane=threadIdx.x&31, nt=K>>7;
    size_t rb=(size_t)row*nt*32; float sum=0.0f;
    for(int t=wid; t<nt; t+=8){
        size_t idx=rb+((size_t)t<<5)+lane; uint32_t sm4=__ldg(&smp[idx]); uint16_t ex4=__ldg(&exp[idx]); int cb=(t<<7)+lane;
        #pragma unroll
        for(int j=0;j<4;j++) sum += dec_4b((sm4>>(j<<3))&0xFFu, (ex4>>(j<<2))&0xFu, llo, lhi) * __half2float(__ldg(&x[cb+(j<<5)]));
    }
    for(int i=__ldg(&erp[row])+threadIdx.x; i<__ldg(&erp[row+1]); i+=256)
        sum += __uint_as_float(((uint32_t)__ldg(&ev[i]))<<16) * __half2float(__ldg(&x[__ldg(&ec[i])]));
    for(int o=16;o>0;o>>=1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
    __shared__ float sm[8]; if(!lane) sm[wid]=sum; __syncthreads();
    if(!wid){ float bs=(lane<8)?sm[lane]:0.0f; for(int o=4;o>0;o>>=1) bs+=__shfl_down_sync(0xFFFFFFFFu,bs,o);
        if(!lane){ if(bias) bs+=__half2float(__ldg(&bias[row])); y[row]=__float2half(bs); } }
}

__global__ void embed_t15(const uint32_t* __restrict__ smp, const uint16_t* __restrict__ exp, uint64_t llo, uint64_t lhi,
    const int64_t* __restrict__ ids, __half* __restrict__ out, int K,
    const int* __restrict__ erp, const int* __restrict__ ec, const uint16_t* __restrict__ ev) {
    int row=(int)ids[blockIdx.x], nt=K>>7, wid=threadIdx.x>>5, lane=threadIdx.x&31, nw=blockDim.x>>5;
    size_t rb=(size_t)row*nt*32; __half* dst=out+(size_t)blockIdx.x*K;
    for(int t=wid; t<nt; t+=nw){
        size_t idx=rb+((size_t)t<<5)+lane; uint32_t sm4=__ldg(&smp[idx]); uint16_t ex4=__ldg(&exp[idx]); int cb=(t<<7)+lane;
        #pragma unroll
        for(int j=0;j<4;j++) dst[cb+(j<<5)] = __float2half(dec_4b((sm4>>(j<<3))&0xFFu, (ex4>>(j<<2))&0xFu, llo, lhi));
    }
    __syncthreads();
    for(int i=__ldg(&erp[row])+threadIdx.x; i<__ldg(&erp[row+1]); i+=blockDim.x)
        dst[__ldg(&ec[i])] = __float2half(__uint_as_float(((uint32_t)__ldg(&ev[i]))<<16));
}

__global__ void unpack_t15(const uint32_t* __restrict__ smp, const uint16_t* __restrict__ exp, uint64_t llo, uint64_t lhi,
    __half* __restrict__ out, int M, int K, const int* __restrict__ erp, const int* __restrict__ ec, const uint16_t* __restrict__ ev) {
    int wid=threadIdx.x>>5, lane=threadIdx.x&31, row=blockIdx.x*4+wid; if(row>=M) return;
    int nt=K>>7; size_t rb=(size_t)row*nt*32; __half* dst=out+(size_t)row*K;
    for(int t=0; t<nt; t++){
        size_t idx=rb+((size_t)t<<5)+lane; uint32_t sm4=__ldg(&smp[idx]); uint16_t ex4=__ldg(&exp[idx]); int cb=(t<<7)+lane;
        #pragma unroll
        for(int j=0;j<4;j++) dst[cb+(j<<5)] = __float2half(dec_4b((sm4>>(j<<3))&0xFFu, (ex4>>(j<<2))&0xFu, llo, lhi));
    }
    __syncwarp();
    for(int i=__ldg(&erp[row])+lane; i<__ldg(&erp[row+1]); i+=32)
        dst[__ldg(&ec[i])] = __float2half(__uint_as_float(((uint32_t)__ldg(&ev[i]))<<16));
}

extern "C" {
void xeno_t15_gemv(const void* sm, const void* ex, uint64_t llo, uint64_t lhi, const void* x, const void* b, void* y,
                   int M, int K, const void* erp, const void* ec, const void* ev, cudaStream_t st) {
    if (K >= 2048) gemv_t15_sk<<<M, 256, 0, st>>>((const uint32_t*)sm,(const uint16_t*)ex,llo,lhi,(const __half*)x,(const __half*)b,(__half*)y,M,K,(const int*)erp,(const int*)ec,(const uint16_t*)ev);
    else gemv_t15_1w<<<(M+3)>>2, 128, 0, st>>>((const uint32_t*)sm,(const uint16_t*)ex,llo,lhi,(const __half*)x,(const __half*)b,(__half*)y,M,K,(const int*)erp,(const int*)ec,(const uint16_t*)ev);
}
void xeno_t15_embed(const void* sm, const void* ex, uint64_t llo, uint64_t lhi, const void* ids, void* out, int nt, int K,
                    const void* erp, const void* ec, const void* ev, cudaStream_t st) {
    embed_t15<<<nt, 256, 0, st>>>((const uint32_t*)sm,(const uint16_t*)ex,llo,lhi,(const int64_t*)ids,(__half*)out,K,(const int*)erp,(const int*)ec,(const uint16_t*)ev);
}
void xeno_t15_unpack(const void* sm, const void* ex, uint64_t llo, uint64_t lhi, void* out, int M, int K,
                     const void* erp, const void* ec, const void* ev, cudaStream_t st) {
    unpack_t15<<<(M+3)>>2, 128, 0, st>>>((const uint32_t*)sm,(const uint16_t*)ex,llo,lhi,(__half*)out,M,K,(const int*)erp,(const int*)ec,(const uint16_t*)ev);
}
}
