// xeno_silicon_hls.c - one synthesizable tANS step (Vitis/Vivado HLS, II=1), with a C testbench.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

void vtans_step_hw_pipeline(
    const uint32_t bram_lut[2048],
    uint16_t *state_reg,
    uint64_t bit_window,
    uint8_t  *bpos_reg,
    uint8_t  *sym_out
) {
    #pragma HLS INLINE
    #pragma HLS PIPELINE II=1
    uint32_t entry = bram_lut[*state_reg];
    *sym_out = (uint8_t)(entry & 0xFFu);
    uint8_t nb = (uint8_t)((entry >> 16) & 0xFu);
    uint32_t mask = (1u << nb) - 1u;
    uint32_t bits = (uint32_t)((bit_window >> (*bpos_reg)) & mask);
    *bpos_reg = (uint8_t)(*bpos_reg + nb);
    *state_reg = (uint16_t)((entry >> 20) + bits);
}

int main(void) {
    uint32_t lut[2048]={0}; lut[0]=(100u<<20)|(3u<<16)|0x7Bu;
    uint16_t st=0; uint8_t bp=2, sym=0; uint64_t win=(5u << 2);
    vtans_step_hw_pipeline(lut, &st, win, &bp, &sym);
    printf("[XENO-Silicon HLS] sym=0x%02x next_state=%u next_bpos=%u (OK)\n", sym, st, bp);
    return (sym==0x7B && st==105 && bp==5) ? 0 : 1;
}
