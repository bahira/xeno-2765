// Piggyback telemetry (paper feature #6) on real Qwen BF16 weights: 256 B hidden
// in the LSB of the mantissa, then the Mode-5 pipeline (phi + AR(2) + ZigZag +
// 4-plane tANS) must roundtrip bit-exactly and give the payload back.
// Engine included verbatim; only the driver is rewritten for real weights.
// Build: gcc -O3 -mavx2 -mbmi2 bench_piggyback.c -o bench_piggyback.exe -lm
#define main demo_main
#include "../usecases/part3/external/features/06_piggyback_telemetry.c"
#undef main

static inline float b2f_local(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

static void *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)s);
    if (fread(b, 1, (size_t)s, f) != (size_t)s) { perror(p); exit(1); }
    fclose(f); *n = (size_t)s; return b;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s raw.bin\n", argv[0]); return 1; }
    size_t rn; uint16_t *w = slurp(argv[1], &rn);
    size_t N = rn / 2; N -= N % 5;
    float *sensor = malloc(N * 4), *tx = malloc(N * 4), *rx = calloc(N, 4);
    for (size_t i = 0; i < N; i++) sensor[i] = b2f_local(w[i]);   // real BF16 weights as float32
    memcpy(tx, sensor, N * 4);

    uint8_t telem[256], telem_rx[256] = {0};
    for (int i = 0; i < 256; i++) telem[i] = (uint8_t)((i * 37 + 0xA5) & 0xFF);
    for (int b = 0; b < 256 * 8; b++) {
        uint32_t u; memcpy(&u, &tx[100 + b], 4);
        u = (u & ~1u) | ((telem[b >> 3] >> (b & 7)) & 1u);
        memcpy(&tx[100 + b], &u, 4);
    }

    double w1 = 0.05, c2 = 2.0 * cos(w1);   // same predictor as the shipped demo
    uint8_t *pl[4], *dp[4], *cb[4], *scr = malloc(N * 2);
    for (int p = 0; p < 4; p++) { pl[p] = malloc(N); dp[p] = malloc(N + 16); cb[p] = malloc(N * 2); }
    for (size_t t = 0; t < N; t++) {
        float pred = (t >= 2) ? (float)(c2 * tx[t-1] - tx[t-2]) : 0.0f;
        uint32_t u, up; memcpy(&u, &tx[t], 4); memcpy(&up, &pred, 4);
        int32_t d = (int32_t)((uint32_t)phi_u32(u) - (uint32_t)phi_u32(up));
        uint32_t Z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31);
        pl[0][t] = Z & 0xFF; pl[1][t] = (Z >> 8) & 0xFF; pl[2][t] = (Z >> 16) & 0xFF; pl[3][t] = (Z >> 24) & 0xFF;
    }
    TANSModel m[4]; uint32_t bp[4]; size_t comp = 0;
    for (int p = 0; p < 4; p++) { tans_fit(&m[p], pl[p], N); comp += tans_enc(&m[p], pl[p], N, cb[p], scr, &bp[p]); }
    for (int p = 0; p < 4; p++) tans_dec(&m[p], cb[p], bp[p], dp[p], N);
    for (size_t t = 0; t < N; t++) {
        float pred = (t >= 2) ? (float)(c2 * rx[t-1] - rx[t-2]) : 0.0f;
        uint32_t Z = (uint32_t)dp[0][t] | ((uint32_t)dp[1][t] << 8) | ((uint32_t)dp[2][t] << 16) | ((uint32_t)dp[3][t] << 24);
        int32_t d = (int32_t)((Z >> 1) ^ (uint32_t)(-(int32_t)(Z & 1u)));
        uint32_t up; memcpy(&up, &pred, 4);
        uint32_t u = phi_inv((int32_t)((uint32_t)phi_u32(up) + (uint32_t)d));
        memcpy(&rx[t], &u, 4);
    }
    for (int b = 0; b < 256 * 8; b++) {
        uint32_t u; memcpy(&u, &rx[100 + b], 4);
        telem_rx[b >> 3] |= (uint8_t)((u & 1u) << (b & 7));
    }
    double sig2 = 0, err2 = 0;
    for (size_t t = 0; t < N; t++) { sig2 += (double)sensor[t] * sensor[t]; double e = rx[t] - sensor[t]; err2 += e * e; }
    printf("real weights %zu samples\n", N);
    printf("Mode-5 : Comp=%.2f%% | SNR=%.1f dB | TelemetryMatch=%s | Stream_memcmp=%s\n",
           100.0 * comp / (N * 4), 10.0 * log10(sig2 / (err2 + 1e-30)),
           memcmp(telem, telem_rx, 256) == 0 ? "100% EXACT" : "FAIL",
           memcmp(tx, rx, N * 4) == 0 ? "OK (0)" : "FAIL");
    return 0;
}
