#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include "../../core/xeno_core.h"

__asm__(
".section .rdata,\"dr\"\n"
".globl W_raw\n"
"W_raw:\n"
".incbin \"W.bf16\"\n"
".globl W_raw_end\n"
"W_raw_end:\n"
".text\n");
extern const unsigned char W_raw[], W_raw_end[];

int main(void) {
    const int rows = 12288, cols = 2048;
    const uint16_t *w = (const uint16_t *)W_raw;
    float *x = aligned_alloc(64, cols * 4), *y = aligned_alloc(64, rows * 4);
    for (int c = 0; c < cols; c++) x[c] = sinf(0.01f * c);
    double best = 1e9;
    for (int rep = 0; rep < 10; rep++) {
        double t = xeno_now_sec();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < rows; i++) {
            const uint16_t *wr = w + (size_t)i * cols;
            float acc = 0;
            for (int c = 0; c < cols; c++) acc += xeno_bf16_to_f32(wr[c]) * x[c];
            y[i] = acc;
        }
        double dt = xeno_now_sec() - t;
        if (dt < best) best = dt;
    }
    double s = 0;
    for (int i = 0; i < rows; i++) s += y[i] * (i % 7 + 1);
    printf("NAIVE_O3     : %.3f ms  checksum=%.6f  (%zu B embedded)\n", best * 1e3, s, (size_t)(W_raw_end - W_raw));
    return 0;
}
