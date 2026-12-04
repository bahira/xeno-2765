#ifndef XENO_BUCKET_H
#define XENO_BUCKET_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 32-byte aligned allocation: aligned_alloc on Linux, _aligned_malloc on
   Windows (the MinGW CRT here has no aligned_alloc, and free() on an
   _aligned_malloc pointer corrupts the Windows heap). */
#ifdef _WIN32
#include <malloc.h>
#define xenoa_alloc(align, size) _aligned_malloc((size), (align))
#define xenoa_free(p) _aligned_free(p)
#else
#define xenoa_alloc(align, size) aligned_alloc((align), (size))
#define xenoa_free(p) free(p)
#endif

#define XENO_TILE_W 4096

typedef struct {
    uint8_t  top7[7];          // Top-7 most frequent exponents
    uint8_t  pad;
    uint16_t ne;               // Number of exponent exceptions
    uint16_t pad2;
    int16_t* mant_int;         // (-1)^S * (128 + M_7) in [-255..-128] U [128..255] (4096 int16_t)
    uint8_t* codes;            // Code in [0..6] or 7 (exception) (4096 bytes)
    uint16_t* exc_idx;         // Sparse exception indices (ne)
    uint8_t*  exc_exp;         // Sparse exception exponents (ne)
} XenoBucketTile;

typedef struct {
    int rows;
    int cols;                  // Multiple of XENO_TILE_W (4096) or 16
    uint8_t topW[7];
    int16_t* W_buckets[7][7];  // unused placeholder kept from the original source
    // Packed row-major format for fast AVX2 vpmaddwd:
    int16_t* mant_W;           // [rows * cols] aligned 32
    uint8_t* code_W;           // [rows * cols] in [0..7]
    uint16_t* exc_row_cnt;     // [rows]
    uint16_t** exc_idx;        // [rows][ne]
    uint8_t**  exc_exp;        // [rows][ne]
} XenoBucketMatrix;

uint16_t xeno_f32_to_bf16_rne(float f);
float    xeno_bf16_to_f32(uint16_t b);

// 1. Kulisch 256-bucket zero-cancellation exact float32 dot product
double xeno_bucket_kulisch_dot_f32(const float* a, const float* b, size_t n);

// 2. Pack / Unpack BF16 matrix into Bucket-Factored integer representation
XenoBucketMatrix* xeno_bucket_matrix_pack(const uint16_t* W_bf16, int rows, int cols);
void xeno_bucket_matrix_unpack(const XenoBucketMatrix* M, uint16_t* W_bf16_out);
void xeno_bucket_matrix_free(XenoBucketMatrix* M);

// 3. Deterministic Associative Pure-Integer AVX2 vpmaddwd GEMV (0 float ops in inner loop!)
//    n_threads = 1 or 8 produces BIT-EXACT IDENTICAL int64_t buckets and double outputs!
void xeno_bucket_gemv_vpmaddwd_avx2(const XenoBucketMatrix* M, const uint16_t* X_bf16,
                                    double* y_out, int64_t* y_raw_int_out, int n_threads);

// 4. Dual-Blind Cloud Matmul (both W and X exponents hidden behind secret permutations piW, piX)
void xeno_bucket_gemv_dual_blind(const XenoBucketMatrix* M, const uint16_t* X_bf16,
                                 const uint8_t piW[7], const uint8_t piX[7],
                                 double* y_out);

// 5. Freivalds GF(2^61-1) Verifiable Integer Proof (returns 1 if valid, 0 if tampered!)
int xeno_bucket_freivalds_verify(const XenoBucketMatrix* M, const uint16_t* X_bf16,
                                 const int64_t* y_raw_int, uint64_t seed);

// 6. Exponent-Space Meta-Learning (fine-tune 7 exponent scales on frozen W using B_k = dy/ds_k)
void xeno_bucket_meta_tune(const uint16_t* W_bf16, const float* X_batch, const double* Y_target,
                           int n_cols, int batch_sz, int steps, double lr,
                           double* out_scales_7, double* out_mse_init, double* out_mse_final);

#ifdef __cplusplus
}
#endif
#endif
