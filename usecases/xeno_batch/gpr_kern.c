// gpr_kern.c - #123: pure-GPR tANS-11 x5 decoder + Q16.16 ARC mixer.
// Built with -mgeneral-regs-only so GCC cannot emit any XMM/YMM/FPU
// instruction. Verified with objdump on the object: 0 SIMD/FPU lines, 6 bzhi.
// Build: gcc -c gpr_kern.c -o gpr_kern.o -O3 -mbmi2 -mgeneral-regs-only
#include <stdint.h>
#include <stddef.h>
#include <x86intrin.h>

/* Pure GPR 11-bit tANS 5-lane decoder + Q16.16 ARC-2099 mixer: ZERO XMM/YMM/FPU allowed! */
void xeno_gpr_tans_decode5(const uint32_t *dec_table, const uint8_t *stream, int k_rem,
                           const uint16_t st_init[5], uint8_t *dst, size_t n) {
    uint32_t s0 = st_init[0], s1 = st_init[1], s2 = st_init[2], s3 = st_init[3], s4 = st_init[4];
    size_t byte_pos = 0;
    uint32_t bpos = (uint32_t)((8 - k_rem) & 7);
    size_t full5 = (n / 5) * 5;
    size_t i = 0;
    for (; i < full5; i += 5) {
        uint64_t win;
        __builtin_memcpy(&win, stream + byte_pos, 8);
        uint32_t e0 = dec_table[s0]; dst[i]   = (uint8_t)e0; uint32_t nb0 = (e0 >> 16) & 0xF;
        s0 = (e0 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb0); bpos += nb0;
        uint32_t e1 = dec_table[s1]; dst[i+1] = (uint8_t)e1; uint32_t nb1 = (e1 >> 16) & 0xF;
        s1 = (e1 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb1); bpos += nb1;
        uint32_t e2 = dec_table[s2]; dst[i+2] = (uint8_t)e2; uint32_t nb2 = (e2 >> 16) & 0xF;
        s2 = (e2 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb2); bpos += nb2;
        uint32_t e3 = dec_table[s3]; dst[i+3] = (uint8_t)e3; uint32_t nb3 = (e3 >> 16) & 0xF;
        s3 = (e3 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb3); bpos += nb3;
        uint32_t e4 = dec_table[s4]; dst[i+4] = (uint8_t)e4; uint32_t nb4 = (e4 >> 16) & 0xF;
        s4 = (e4 >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb4); bpos += nb4;
        byte_pos += (bpos >> 3);
        bpos &= 7;
    }
    uint32_t st_arr[5] = {s0, s1, s2, s3, s4};
    for (; i < n; i++) {
        int w = (int)(i % 5);
        uint64_t win; __builtin_memcpy(&win, stream + byte_pos, 8);
        uint32_t e = dec_table[st_arr[w]];
        dst[i] = (uint8_t)e;
        uint32_t nb = (e >> 16) & 0xF;
        st_arr[w] = (e >> 20) + (uint32_t)_bzhi_u64(win >> bpos, nb);
        bpos += nb;
        byte_pos += (bpos >> 3);
        bpos &= 7;
    }
}

int32_t xeno_gpr_q16_arc_score(const uint8_t *buf, size_t n, const int32_t *lut257) {
    int32_t w[8] = {0};
    int64_t total_err = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t byte = buf[i];
        for (int b = 0; b < 8; b++) {
            int bit = (byte >> b) & 1;
            int idx = (w[b] + (8 << 16)) >> 12;
            if (idx < 0) { idx = 0; } if (idx > 255) { idx = 255; }
            int32_t p = lut257[idx];
            int32_t err = (bit << 16) - p;
            w[b] += (err >> 2);
            total_err += (err < 0) ? -err : err;
        }
    }
    return (int32_t)(total_err >> 8);
}
