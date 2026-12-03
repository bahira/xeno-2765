// test_unwrap.c — harnais C pour xeno_unwrap.asm (NASM) : bit-exactitude, mode limite, débit.
// Build : nasm -f elf64 xeno_unwrap.asm -o xu.o && nasm -f elf64 ../../osfs/asm/xeno_v7_dec_nasm.asm -o v7.o
//         gcc -O2 test_unwrap.c xu.o v7.o -o test_unwrap
// Usage : test_unwrap <conteneur> <original> [limite]
//   code retour : 0 = décodé et identique (préfixe >= min(limite, orig)), 1 = rejeté, 2 = différent
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct { uint8_t *p; int64_t n; } unwrap_ret;          // rax:rdx (SysV, 2 x INTEGER)
extern unwrap_ret xeno_unwrap(const void *base, uint64_t size, uint64_t limit);
extern uint64_t xeno_unwrap_bytes;

static void *map(const char *p, uint64_t *n) {
    int fd = open(p, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(p); exit(3); }
    *n = (uint64_t)st.st_size;
    void *m = *n ? mmap(0, *n, PROT_READ, MAP_PRIVATE, fd, 0) : NULL;
    close(fd);
    if (m == MAP_FAILED) { perror("mmap"); exit(3); }
    return m;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <container> <original> [limit]\n", argv[0]); return 3; }
    uint64_t cn, on, lim = argc > 3 ? strtoull(argv[3], 0, 10) : 0;
    void *c = map(argv[1], &cn);
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    unwrap_ret r = xeno_unwrap(c, cn, lim);
    clock_gettime(CLOCK_MONOTONIC, &b);
    if ((int64_t)r.p < 0) { printf("rejected (%ld)\n", (long)(int64_t)r.p); return 1; }
    const uint8_t *o = map(argv[2], &on);
    uint64_t want = (lim && lim < on) ? lim : on;
    if ((uint64_t)r.n != on || xeno_unwrap_bytes < want || xeno_unwrap_bytes > on || memcmp(o, r.p, xeno_unwrap_bytes)) {
        printf("DIFF size=%ld/%lu valid=%lu\n", (long)r.n, (unsigned long)on, (unsigned long)xeno_unwrap_bytes);
        return 2;
    }
    double dt = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
    printf("ok %lu B valid / %lu B%s, %.2f GB/s\n", (unsigned long)xeno_unwrap_bytes, (unsigned long)on,
           r.p == c ? " (pass-through)" : "", (double)xeno_unwrap_bytes / dt / 1e9);
    return 0;
}
