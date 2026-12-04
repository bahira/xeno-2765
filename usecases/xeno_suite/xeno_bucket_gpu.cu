// xeno_bucket_gpu.cu - CUDA dp4a / INT8 Tensor Core port BLUEPRINT for the
// bucket-factored BF16 GEMV (target RTX 4090 / H100, sm_89 / sm_90).
// NOT compiled or run: no GPU on the machine that ran this suite, and this
// kernel is a skeleton (the reduction/epilogue is a placeholder, see the
// atomicAdd line). Kept for reference only.
//
// Idea: signed BF16 mantissa (-1)^S*(128+M_7) in [-255..255] splits into
// sign*128 + sign*M_7, so INT8 __dp4a lanes can accumulate the 49 buckets
// exactly; one scale 2^(E_a+F_b-268) is applied once in the epilogue.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void xeno_bucket_dp4a_gemv_kernel(
    const int8_t* __restrict__ W_hi,
    const int8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ codeW,
    const int8_t* __restrict__ X_hi,
    const int8_t* __restrict__ X_lo,
    const uint8_t* __restrict__ codeX,
    const float* __restrict__ scale_49,
    float* __restrict__ y_out,
    int rows, int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int64_t acc_ab[49] = {0};
    for (int c = threadIdx.x * 4; c < cols; c += blockDim.x * 4) {
        for (int k = 0; k < 4; k++) {
            uint8_t a = codeW[r * cols + c + k];
            uint8_t b = codeX[c + k];
            if (a < 7 && b < 7) {
                int16_t mw = (int16_t)W_hi[r * cols + c + k] * 128 + (int16_t)W_lo[r * cols + c + k];
                int16_t mx = (int16_t)X_hi[c + k] * 128 + (int16_t)X_lo[c + k];
                acc_ab[a * 7 + b] += (int64_t)mw * (int64_t)mx;
            }
        }
    }
    // placeholder: real warp reduce + epilogue scaling still to be written
    __shared__ double s_sum[49];
    for (int ab = threadIdx.x; ab < 49; ab += blockDim.x) s_sum[ab] = 0.0;
    __syncthreads();
    for (int ab = 0; ab < 49; ab++) atomicAdd((unsigned long long*)&s_sum[ab], 0ULL);
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int ab = 0; ab < 49; ab++) tot += (double)acc_ab[ab] * scale_49[ab];
        y_out[r] = (float)tot;
    }
}
