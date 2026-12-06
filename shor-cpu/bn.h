/* bn.h - minimal fixed-capacity big integer (64-bit limbs) for the Shor CPU engine.
 * Private research code, not for distribution. */
#ifndef BN_H
#define BN_H

#include <stdint.h>
#include <stddef.h>

#define BN_MAX 96 /* 96 * 64 = 6144 bits */

typedef struct {
    int n;              /* number of used limbs, 0 == zero */
    uint64_t d[BN_MAX]; /* little-endian */
} bn;

void bn_zero(bn *a);
void bn_set_u64(bn *a, uint64_t v);
void bn_norm(bn *a);
int  bn_is_zero(const bn *a);
int  bn_cmp(const bn *a, const bn *b);      /* -1,0,1 */
int  bn_bitlen(const bn *a);                /* 0 for zero */
int  bn_get_bit(const bn *a, int i);
void bn_shl1(bn *a);
void bn_shr1(bn *a);
void bn_shl(bn *a, int bits);
void bn_add(bn *r, const bn *a, const bn *b);
void bn_sub(bn *r, const bn *a, const bn *b); /* requires a >= b */
void bn_mul(bn *r, const bn *a, const bn *b);
void bn_mod_pow2(bn *r, const bn *a, int bits); /* r = a mod 2^bits */
void bn_divmod_small(bn *q, uint32_t *rem, const bn *a, uint32_t m);
void bn_mod(bn *r, const bn *a, const bn *m);   /* slow binary long division */
void bn_gcd(bn *r, const bn *a, const bn *b);
int  bn_to_hex(char *out, const bn *a);          /* returns length */
int  bn_from_hex(bn *a, const char *s);
long double bn_to_ld(const bn *a);               /* a / 2^bits helper: see bn_frac */
long double bn_frac(const bn *a, int bits);      /* a / 2^bits as long double */

/* Montgomery arithmetic for an odd modulus */
typedef struct {
    bn N;
    int L;
    uint64_t n0inv; /* -N^-1 mod 2^64 */
    bn Rmod;        /* 2^(64L) mod N */
    bn R2mod;       /* 2^(128L) mod N */
} Mont;

void mont_init(Mont *M, const bn *N);
void mont_mul(bn *r, const bn *a, const bn *b, const Mont *M);
void mont_pow(bn *r, const bn *base, const bn *exp, const Mont *M);
void mont_pow_u64(bn *r, const bn *base, uint64_t e, const Mont *M);

#endif
