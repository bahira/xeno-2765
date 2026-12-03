// xeno_top7_gemv_check.c - verifies the WebGPU Top7-3bit GEMV shader logic in C:
// load_24bits (unaligned 24-bit read), decode_bf16_to_f32 (Top7 LUT + sm), and the
// sparse exception delta pass. Same algorithm as web/xeno_top7_gemv.wgsl.
// Usage: xeno_top7_gemv_check
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

static uint32_t top7lut[8];

static inline uint32_t load24(const uint32_t *codes, uint32_t byte_idx) {
    uint32_t wi = byte_idx >> 2, sh = (byte_idx & 3) * 8;
    uint32_t v = codes[wi] >> sh;
    if (sh > 8) v |= codes[wi + 1] << (32 - sh);
    return v & 0xFFFFFFu;
}
static inline float dec(uint32_t code, uint32_t smb) {
    uint32_t exp8 = top7lut[code & 7], bf = ((smb & 0x80) << 8) | (exp8 << 7) | (smb & 0x7F);
    return xeno_bf16_f32((uint16_t)bf);
}

int main(void) {
    const uint32_t M = 64, K = 256; const size_t N = (size_t)M * K;
    uint16_t *W = malloc(N * 2); float *x = malloc(K * 4), *y = malloc(M * 4), *yr = malloc(M * 4);
    uint64_t s = 0x1234ABCD5678EF90ULL;
    for (size_t i = 0; i < N; i++) { s ^= s>>12; s ^= s<<25; s ^= s>>27; double u1=((s*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0)+1e-12; s ^= s>>12; s ^= s<<25; s ^= s>>27; double u2=((s*0x2545F4914F6CDD1DULL)>>11)*(1.0/9007199254740992.0); W[i]=xeno_f32_bf16((float)(0.02*sqrt(-2*log(u1))*cos(6.283185307179586*u2))); }
    for (uint32_t c = 0; c < K; c++) x[c] = sinf(0.01f * c);

    uint32_t cnt[256] = {0}; for (size_t i = 0; i < N; i++) cnt[(W[i] >> 7) & 0xFF]++;
    uint8_t top7[7] = {0}, e2c[256]; memset(e2c, 7, 256);
    for (int k = 0; k < 7; k++) { int b = -1; for (int e = 0; e < 256; e++) if (e2c[e] == 7 && (b < 0 || cnt[e] > cnt[b])) b = e; top7[k] = (uint8_t)b; e2c[b] = (uint8_t)k; }
    for (int k = 0; k < 7; k++) top7lut[k] = top7[k]; top7lut[7] = 0;

    size_t cb = (N / 8) * 3; uint8_t *c3 = calloc(cb + 8, 1), *sm = calloc(N, 1);
    uint32_t *exc_r = malloc(N * 4), *exc_c = malloc(N * 4); float *exc_dw = malloc(N * 4); size_t ne = 0;
    for (uint32_t r = 0; r < M; r++) for (uint32_t c = 0; c < K; c += 8) {
        uint32_t p24 = 0;
        for (uint32_t k = 0; k < 8; k++) {
            uint16_t w = W[r*K+c+k]; uint8_t e = (uint8_t)((w >> 7) & 0xFF), code = e2c[e];
            uint8_t smb = (uint8_t)(((w >> 8) & 0x80) | (w & 0x7F));
            p24 |= (uint32_t)code << (3 * k); sm[r*K+c+k] = smb;
            if (code == 7) { uint16_t ap = (uint16_t)(((smb & 0x80) << 8) | (top7lut[7] << 7) | (smb & 0x7F)); exc_r[ne]=r; exc_c[ne]=c+k; exc_dw[ne]=xeno_bf16_f32(w)-xeno_bf16_f32(ap); ne++; }
        }
        size_t p = ((size_t)r*K+c)/8*3; c3[p]=p24&0xFF; c3[p+1]=(p24>>8)&0xFF; c3[p+2]=(p24>>16)&0xFF;
    }

    for (uint32_t r = 0; r < M; r++) {
        double acc = 0;
        for (uint32_t c = 0; c < K; c += 8) {
            uint32_t elem = r*K+c, byte_idx = (elem >> 3) * 3;
            uint32_t p24 = load24((const uint32_t *)c3, byte_idx);
            for (uint32_t k = 0; k < 8; k++) acc += (double)dec((p24 >> (3*k)) & 7, sm[elem+k]) * x[c+k];
        }
        y[r] = (float)acc;
    }
    for (size_t e = 0; e < ne; e++) y[exc_r[e]] += exc_dw[e] * x[exc_c[e]];
    for (uint32_t r = 0; r < M; r++) { double a = 0; for (uint32_t c = 0; c < K; c++) a += (double)xeno_bf16_f32(W[r*K+c]) * x[c]; yr[r] = (float)a; }
    double md = 0; for (uint32_t r = 0; r < M; r++) { double d = fabs((double)y[r] - yr[r]); if (d > md) md = d; }
    printf("[Top7 GEMV WGSL logic M=%u K=%u] exceptions=%zu/%zu (%.2f%%) | max|dy|=%.3e\n", M, K, ne, N, 100.0*ne/N, md);
    return 0;
}
