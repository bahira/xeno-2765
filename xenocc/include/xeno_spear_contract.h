#ifndef XENO_SPEAR_CONTRACT_H
#define XENO_SPEAR_CONTRACT_H

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    SPEAR_OP_SILU_F32     = 1,
    SPEAR_OP_PMT_PADE_F64 = 2,
    SPEAR_OP_OSC_PRED_F32 = 3
} spear_op_id_t;

typedef struct {
    const char   *kernel_name;
    spear_op_id_t op_id;
    uint32_t      ledger_version;
    uint8_t       ymm_regs_used;
    uint8_t       require_bit_exact;
    double        domain_min;
    double        domain_max;
    double        max_rel_err_bound;
} spear_kernel_desc_t;

#define XENO_AVX2_YMM_TOTAL 16u
#define XENO_GEMV4_YMM_LIVE 13u

static inline int xeno_cc_can_fuse_epilogue(const spear_kernel_desc_t *k) {
    if (!k) return 0;
    return (k->ymm_regs_used <= (XENO_AVX2_YMM_TOTAL - 8u)) ? 1 : 0;
}

typedef __m256 (*spear_epilogue_f32_fn)(__m256 v);

#endif /* XENO_SPEAR_CONTRACT_H */
