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
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int c = 0; c < cols; c += 16) {
                __m256i bf = _mm256_loadu_si256((const __m256i *)(wr + c));
                a0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf)), 16)), _mm256_loadu_ps(x + c), a0);
                a1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf, 1)), 16)), _mm256_loadu_ps(x + c + 8), a1);
            }
            y[i] = xeno_hsum256_ps(_mm256_add_ps(a0, a1));
        }
        double dt = xeno_now_sec() - t;
        if (dt < best) best = dt;
    }
    double s = 0;
    for (int i = 0; i < rows; i++) s += y[i] * (i % 7 + 1);
    printf("HAND_AVX2_RAW: %.3f ms  checksum=%.6f  (%zu B embedded)\n", best * 1e3, s, (size_t)(W_raw_end - W_raw));
    return 0;
}
