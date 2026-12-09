#ifndef XENO_BF16_V3_H
#define XENO_BF16_V3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#ifdef XENO_BUILDING_DLL
#define XENO_V3_EXPORT __declspec(dllexport)
#else
#define XENO_V3_EXPORT
#endif
#else
#define XENO_V3_EXPORT __attribute__((visibility("default")))
#endif

/* =========================================================================
 * 1. XENO-BF16 v3 Adaptive Lossless Codec (6 Modes, Bit-Exact memcmp == 0)
 * ========================================================================= */

XENO_V3_EXPORT size_t xeno_v3_pack_bf16(
    const uint16_t *w, size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
);

XENO_V3_EXPORT void xeno_v3_unpack_bf16(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
);

/* =========================================================================
 * 2. L1-Tiled 6x16 Compressed BF16 GEMM (Forward + Backward)
 * ========================================================================= */

XENO_V3_EXPORT void xeno_v3_linear_fwd(
    const uint8_t *w_cmp, const size_t *row_offsets, const float *x,
    float *y, size_t batch, size_t out_features, size_t in_features
);

XENO_V3_EXPORT void xeno_v3_linear_fwd_rows(
    const uint8_t *w_cmp, const size_t *row_offsets, const float *x,
    float *y, size_t batch, size_t out_features, size_t in_features,
    size_t r_start, size_t r_end
);

XENO_V3_EXPORT void xeno_v3_linear_bwd_dx(
    const uint8_t *w_cmp, const size_t *row_offsets, const float *dy,
    float *dx, size_t batch, size_t out_features, size_t in_features,
    int use_cached_fp32
);

XENO_V3_EXPORT void xeno_v3_linear_bwd_dw(
    const float *dy, const float *x, float *dw,
    size_t batch, size_t in_features, size_t out_features
);

/* =========================================================================
 * 3. SuperSpear AVX2 Algebraic Kernels (Zero libm Transcendentals)
 * ========================================================================= */

XENO_V3_EXPORT void spear_swiglu_fwd(const float *g, const float *u, float *h, size_t n);

XENO_V3_EXPORT void spear_swiglu_bwd(
    const float *g, const float *u, const float *dh,
    float *dg, float *du, size_t n
);

XENO_V3_EXPORT void spear_rmsnorm_avx2(
    const float *x, const float *gamma, float *y,
    size_t rows, size_t dim, float eps
);

XENO_V3_EXPORT void spear_softmax_avx2(
    const float *x, float *y, size_t rows, size_t dim
);

/* =========================================================================
 * 4. Fused AVX2 AdamW + In-L1 BF16 Quant + XENO-BF16 v3 Repack (v4)
 * ========================================================================= */

XENO_V3_EXPORT size_t xeno_v3_adamw_repack_fused(
    float *w, float *m, float *v, const float *g,
    uint8_t *dst, size_t *row_offsets,
    size_t rows, size_t cols,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2
);

/* =========================================================================
 * 5. Runtime Multi-ISA CPUID Dispatch (v5) & Container CRC32
 * ========================================================================= */

typedef enum {
    XENO_ISA_SCALAR = 0,
    XENO_ISA_AVX2   = 1,
    XENO_ISA_AVX512 = 2,
    XENO_ISA_NEON   = 3
} xeno_isa_t;

XENO_V3_EXPORT xeno_isa_t  xeno_detect_isa(void);
XENO_V3_EXPORT const char *xeno_isa_name(xeno_isa_t isa);

XENO_V3_EXPORT void xeno_bf16_gemv_scalar(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);
XENO_V3_EXPORT void xeno_bf16_gemv_avx2(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);
XENO_V3_EXPORT void xeno_bf16_gemv_dispatch(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);

XENO_V3_EXPORT uint32_t xeno_v3_crc32(const uint8_t *data, size_t len);

/* =========================================================================
 * 6. v0.7 Frontier APIs: DeepSeek mHC Sinkhorn (#33) & LoopKV / SSA (#34)
 * ========================================================================= */

XENO_V3_EXPORT void spear_mhc_sinkhorn_4x4_avx2(
    const float *h_in, float *h_out, size_t n_mats, int iters
);

XENO_V3_EXPORT void xeno_v3_unpack_pages_bf16(
    const uint8_t *src, const size_t *page_offsets,
    const size_t *page_indices, size_t n_selected, size_t page_cols,
    uint16_t *out
);

XENO_V3_EXPORT size_t xeno_v3_pack_xor_delta_bf16(
    const uint16_t *curr, const uint16_t *prev,
    size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
);

XENO_V3_EXPORT void xeno_v3_unpack_xor_delta_bf16(
    const uint8_t *src, const size_t *row_offsets,
    const uint16_t *prev, size_t rows, size_t cols,
    uint16_t *curr_out
);

#ifdef __cplusplus
}
#endif

#endif /* XENO_BF16_V3_H */
