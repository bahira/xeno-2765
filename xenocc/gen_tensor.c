// gen_tensor.c - deterministic BF16 N(0, 0.02) tensor for the XENO-CC demo.
// Usage: gen_tensor <rows> <cols> <out.bf16>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc < 4) { printf("usage: %s rows cols out.bf16\n", argv[0]); return 1; }
    long rows = atol(argv[1]), cols = atol(argv[2]);
    FILE *f = fopen(argv[3], "wb"); if (!f) return 1;
    uint64_t s = 0x123456789ABCDEF0ULL;
    for (long i = 0; i < rows * cols; i++) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        double u1 = ((s * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) + 1e-12;
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        double u2 = ((s * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
        float v = (float)(0.02 * sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2));
        uint32_t u; memcpy(&u, &v, 4); u += 0x7FFF + ((u >> 16) & 1);
        uint16_t b = (uint16_t)(u >> 16); fwrite(&b, 2, 1, f);
    }
    fclose(f);
    return 0;
}
