/* selftest.c - emits bn operation results as hex lines, cross-checked by check_bn.py.
 * Format: op a b [m] result   (all hex) */
#include "bn.h"
#include <stdio.h>
#include <string.h>

static uint64_t rs = 0x123456789abcdefULL;
static uint64_t rnd64(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return rs;
}

static void rnd_bn(bn *a, int limbs) {
    bn_zero(a);
    a->n = limbs;
    for (int i = 0; i < limbs; i++) a->d[i] = rnd64();
    if (limbs > 0) a->d[limbs - 1] |= (uint64_t)1 << 63; /* keep top limb nonzero */
    bn_norm(a);
}

int main(void) {
    char buf[4096];
    for (int t = 0; t < 40; t++) {
        int la = 1 + (int)(rnd64() % 12), lb = 1 + (int)(rnd64() % 12);
        bn a, b, r, m;
        rnd_bn(&a, la);
        rnd_bn(&b, lb);
        if (bn_cmp(&a, &b) < 0) { bn tmp = a; a = b; b = tmp; }
        bn_add(&r, &a, &b);
        bn_to_hex(buf, &a); printf("add %s", buf);
        bn_to_hex(buf, &b); printf(" %s", buf);
        bn_to_hex(buf, &r); printf(" %s\n", buf);
        bn_sub(&r, &a, &b);
        bn_to_hex(buf, &a); printf("sub %s", buf);
        bn_to_hex(buf, &b); printf(" %s", buf);
        bn_to_hex(buf, &r); printf(" %s\n", buf);
        bn_mul(&r, &a, &b);
        bn_to_hex(buf, &a); printf("mul %s", buf);
        bn_to_hex(buf, &b); printf(" %s", buf);
        bn_to_hex(buf, &r); printf(" %s\n", buf);
        rnd_bn(&m, 1 + (int)(rnd64() % 10));
        m.d[0] |= 1; /* Montgomery needs an odd modulus */
        bn_mod(&r, &a, &m);
        bn_to_hex(buf, &a); printf("mod %s", buf);
        bn_to_hex(buf, &m); printf(" %s", buf);
        bn_to_hex(buf, &r); printf(" %s\n", buf);
        bn_gcd(&r, &a, &b);
        bn_to_hex(buf, &a); printf("gcd %s", buf);
        bn_to_hex(buf, &b); printf(" %s", buf);
        bn_to_hex(buf, &r); printf(" %s\n", buf);
        uint32_t dv = (uint32_t)rnd64() | 1u, rem = 0;
        bn_divmod_small(&r, &rem, &a, dv);
        bn_to_hex(buf, &a); printf("div %s", buf);
        bn_to_hex(buf, &r); printf(" %u %s %u\n", dv, buf, rem);
        bn e; bn_set_u64(&e, rnd64() % 100000 + 2);
        Mont M; mont_init(&M, &m);
        mont_pow(&r, &a, &e, &M);
        bn_to_hex(buf, &a); printf("pow %s", buf);
        bn_to_hex(buf, &e); printf(" %s", buf);
        bn_to_hex(buf, &m); printf(" %s", buf);
        bn_to_hex(buf, &r); printf(" %s\n", buf);
    }
    return 0;
}
