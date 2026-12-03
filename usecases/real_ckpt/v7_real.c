// v7_real.c - baseline: the repo's XENO v7 block codec (core/xeno_core.h, the codec
// behind XNF2 / XENO-OS) on the same real BF16 tensors, with decode + memcmp.
// The LUT (top-15 exponents) is calibrated per tensor, as xenofs_genpack does.
// Usage: v7_real name=path.bf16 ...
// Build: gcc -O3 -mavx2 -mbmi2 -mfma usecases/real_ckpt/v7_real.c -o v7_real -lm
#include "../../core/xeno_core.h"
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

int main(int argc, char **argv) {
    for (int a = 1; a < argc; a++) {
        char *eq = strchr(argv[a], '='); if (!eq) return 2; *eq = 0;
        int fd = open(eq + 1, O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) { perror(eq + 1); return 1; }
        const uint16_t *w = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        size_t n = (size_t)st.st_size / 2, nb = n / XENO_V7_BLK, tail = n - nb * XENO_V7_BLK;
        uint32_t cnt[256] = {0}; uint8_t lut[16] = {0}; __m256i vl[15];
        for (size_t i = 0; i < n; i++) cnt[(w[i] >> 7) & 0xFF]++;
        for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; vl[k] = _mm256_set1_epi8((char)b); cnt[b] = 0; }
        uint8_t *blk = malloc(sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK + 3 * XENO_V7_BLK);
        uint16_t *rec = aligned_alloc(32, XENO_V7_BLK * 2);
        size_t comp = 0; int ok = 1;
        for (size_t b = 0; b < nb; b++) {
            comp += xeno_v7_enc_blk(w + b * XENO_V7_BLK, blk, lut, vl);
            xeno_v7_dec_blk(blk, rec);
            if (memcmp(rec, w + b * XENO_V7_BLK, XENO_V7_BLK * 2)) ok = 0;
        }
        comp += tail * 2;
        printf("V7 %s weights=%zu ratio=%.2f%% memcmp=%s\n", argv[a], n, 100.0 * comp / (n * 2.0), ok ? "OK" : "FAIL");
        free(blk); free(rec); munmap((void *)w, (size_t)st.st_size); close(fd);
    }
    return 0;
}
