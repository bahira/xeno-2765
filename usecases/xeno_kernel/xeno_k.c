// xeno_k.c - run the real XENO codec inside the bare-metal kernel.
// Freestanding: provides the tiny libc subset the decoder needs, then calls
// xeno_decompress_auto() from core/xeno_core.h on an embedded XN27 container.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "xeno_core.h"

// ---- serial (COM1) ----
static inline void outb(uint16_t p, uint8_t v) { __asm__ volatile("outb %0,%1" :: "a"(v), "Nd"(p)); }
static inline uint8_t inb(uint16_t p) { uint8_t v; __asm__ volatile("inb %1,%0" : "=a"(v) : "Nd"(p)); return v; }
static void kputs(const char *s) { while (*s) { while (!(inb(0x3fd) & 0x20)); outb(0x3f8, (uint8_t)*s++); } }
static void khex(uint64_t v) {
    char b[17];
    for (int i = 15; i >= 0; i--) { int d = (int)(v & 15); b[i] = (char)(d < 10 ? '0' + d : 'a' + d - 10); v >>= 4; }
    b[16] = 0;
    kputs(b);
}

// ---- minimal libc ----
void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *dd = d; const unsigned char *ss = s;
    while (n--) *dd++ = *ss++;
    return d;
}
void *memset(void *d, int c, size_t n) {
    unsigned char *dd = d;
    while (n--) *dd++ = (unsigned char)c;
    return d;
}
void *memmove(void *d, const void *s, size_t n) {
    unsigned char *dd = d; const unsigned char *ss = s;
    if (dd < ss) { while (n--) *dd++ = *ss++; }
    else { dd += n; ss += n; while (n--) *--dd = *--ss; }
    return d;
}
static unsigned char arena[1 << 20];
static size_t arena_off;
void *malloc(size_t n) {
    n = (n + 15) & ~(size_t)15;
    void *p = arena + arena_off;
    arena_off += n;
    return p;
}
void free(void *p) { (void)p; }

// math symbols pulled in by the XN27 router (mode 5 path); our blob is mode 4,
// so these are never executed, but the linker needs them defined.
float fmaf(float a, float b, float c) { return a * b + c; }
long long llround(double x) { return (long long)(x + (x >= 0 ? 0.5 : -0.5)); }
float fabsf(float x) { return x < 0 ? -x : x; }
double fabs(double x) { return x < 0 ? -x : x; }
double log2(double x) { (void)x; return 0; }
double exp(double x) { (void)x; return 0; }
double sqrt(double x) { (void)x; return 0; }

// ---- embedded XN27 container ----
extern const unsigned char blob_start[], blob_end[];
extern const unsigned char orig_start[], orig_end[];
static unsigned char outbuf[8192];

static int kmemcmp(const void *a, const void *b, size_t n) {
    const unsigned char *x = a, *y = b;
    while (n--) { if (*x != *y) return (int)*x - (int)*y; x++; y++; }
    return 0;
}

void xeno_run(void) {
    size_t clen = (size_t)(blob_end - blob_start);
    size_t olen = (size_t)(orig_end - orig_start);
    kputs("XENO: container ");
    khex(clen);
    kputs(" bytes, decoding...\r\n");
    size_t n = xeno_decompress_auto(blob_start, clen, outbuf);
    kputs("XENO: decoded ");
    khex(n);
    kputs(" bytes, expected ");
    khex(olen);
    kputs("\r\n");
    if (n == olen && kmemcmp(outbuf, orig_start, n) == 0)
        kputs("XENO: MATCH bit-exact with the original\r\n");
    else
        kputs("XENO: MISMATCH\r\n");
    kputs("XENO: done\r\n");
}
