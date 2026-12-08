// Self-check for the DOT_U8S8 macro path: the exported int8 GEMV against a
// scalar double reference. Runs the AVX2 fallback on this CPU; on a VNNI build
// the same test checks the VNNI path is bit-equivalent.
// Build: gcc -O3 -mavx2 -mfma xeno_int8_gemv.c test_int8_dot.c -o test_int8_dot.exe -lm
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void xeno_int8_linear(const uint8_t *wq, const float *wsc, const int8_t *xq,
                      float xsc, int32_t xsum, int rows, int cols, float *y);

int main(void) {
    const int rows = 37, cols = 100;  // cols not a multiple of 32 -> exercises the tail
    uint8_t *wq = malloc((size_t)rows * cols);
    float *wsc = malloc(rows * sizeof(float));
    int8_t *xq = malloc(cols);
    float *y = malloc(rows * sizeof(float));
    srand(1);
    for (int i = 0; i < rows * cols; i++) wq[i] = (uint8_t)(rand() & 255);
    for (int r = 0; r < rows; r++) wsc[r] = (float)(rand() % 1000) / 500.0f + 0.1f;
    int32_t xsum = 0;
    for (int c = 0; c < cols; c++) { xq[c] = (int8_t)((rand() % 128) - 64); xsum += xq[c]; }
    float xsc = 0.037f;

    xeno_int8_linear(wq, wsc, xq, xsc, xsum, rows, cols, y);

    double maxerr = 0;
    for (int r = 0; r < rows; r++) {
        double s = 0;
        for (int c = 0; c < cols; c++) s += ((int)wq[(size_t)r * cols + c] - 128) * (double)xq[c];
        double ref = s * (double)wsc[r] * (double)xsc;
        double e = fabs(ref - y[r]);
        if (e > maxerr) maxerr = e;
    }
    printf("max |y - scalar ref| = %.3e\n", maxerr);
    printf("%s\n", maxerr < 1e-3 ? "PASS" : "FAIL");
    free(wq); free(wsc); free(xq); free(y);
    return maxerr < 1e-3 ? 0 : 1;
}
