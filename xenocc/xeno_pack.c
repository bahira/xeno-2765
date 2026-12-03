// xeno_pack.c - XENO-CC packer: raw BF16 tensor -> XCC1 container of XENO-SIMD v7 blocks.
// Usage: xeno_pack <in.bf16> <out.xeno> <rows> <cols>
// Container: "XCC1" | u32 rows | u32 cols | u32 n_blocks | u32 off[n_blocks+1] | blocks
#include "../core/xeno_core.h"

int main(int argc, char **argv) {
    if (argc < 5) { printf("usage: %s in.bf16 out.xeno rows cols\n", argv[0]); return 1; }
    uint32_t rows = (uint32_t)atol(argv[3]), cols = (uint32_t)atol(argv[4]);
    FILE *f = fopen(argv[1], "rb"); if (!f) { printf("cannot open %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
    size_t n = (size_t)fsz / 2; uint16_t *w = malloc(n * 2);
    if (fread(w, 2, n, f) != n) { printf("short read\n"); fclose(f); return 1; }
    fclose(f);
    if (n % XENO_V7_BLK) { printf("tensor must be a multiple of %d weights\n", XENO_V7_BLK); return 1; }
    size_t nblk = n / XENO_V7_BLK;

    uint32_t cnt[256] = {0}; size_t sp = n > 262144 ? 262144 : n;
    for (size_t i = 0; i < sp; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t lut[16] = {0}; __m256i vl[15];
    for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; vl[k] = _mm256_set1_epi8((char)b); cnt[b] = 0; }

    size_t st = XENO_V7_BLK * 2 + 4096;
    uint8_t *tmp = malloc(nblk * st), *comp = malloc(nblk * st);
    size_t *sz = malloc(nblk * sizeof(size_t)), *off = malloc((nblk + 1) * sizeof(size_t));
    for (size_t b = 0; b < nblk; b++) sz[b] = xeno_v7_enc_blk(w + b * XENO_V7_BLK, tmp + b * st, lut, vl);
    size_t hdr = 16 + (nblk + 1) * 4, tot = hdr;
    for (size_t b = 0; b < nblk; b++) { off[b] = tot; memcpy(comp + tot, tmp + b * st, sz[b]); tot += sz[b]; }
    off[nblk] = tot;

    FILE *g = fopen(argv[2], "wb"); if (!g) { printf("cannot write %s\n", argv[2]); return 1; }
    fwrite("XCC1", 1, 4, g); fwrite(&rows, 4, 1, g); fwrite(&cols, 4, 1, g);
    uint32_t nb = (uint32_t)nblk; fwrite(&nb, 4, 1, g);
    for (size_t b = 0; b <= nblk; b++) { uint32_t o = (uint32_t)off[b]; fwrite(&o, 4, 1, g); }
    fwrite(comp + hdr, 1, tot - hdr, g); fclose(g);
    printf("[xeno_pack] %zu weights -> %zu B (%.2f%% of %.1f MiB raw), %zu blocks\n",
           n, tot, 100.0 * tot / (n * 2), n * 2.0 / 1048576.0, nblk);
    return 0;
}
