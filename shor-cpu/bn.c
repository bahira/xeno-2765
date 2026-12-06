/* bn.c - fixed-capacity big integer + Montgomery arithmetic. Private research code. */
#include "bn.h"
#include <string.h>
#include <stdio.h>
#include <math.h>

void bn_zero(bn *a) { a->n = 0; memset(a->d, 0, sizeof a->d); }
int bn_is_zero(const bn *a) { return a->n == 0; }

void bn_norm(bn *a) {
    int n = a->n;
    if (n > BN_MAX) n = BN_MAX;
    while (n > 0 && a->d[n - 1] == 0) n--;
    for (int i = n; i < BN_MAX; i++) a->d[i] = 0;
    a->n = n;
}

void bn_set_u64(bn *a, uint64_t v) {
    a->n = (v == 0) ? 0 : 1;
    a->d[0] = v;
    for (int i = 1; i < BN_MAX; i++) a->d[i] = 0;
}

int bn_cmp(const bn *a, const bn *b) {
    if (a->n != b->n) return a->n < b->n ? -1 : 1;
    for (int i = a->n - 1; i >= 0; i--)
        if (a->d[i] != b->d[i]) return a->d[i] < b->d[i] ? -1 : 1;
    return 0;
}

int bn_bitlen(const bn *a) {
    if (a->n == 0) return 0;
    uint64_t top = a->d[a->n - 1];
    int b = 0;
    while (top) { b++; top >>= 1; }
    return 64 * (a->n - 1) + b;
}

int bn_get_bit(const bn *a, int i) {
    int l = i / 64, b = i % 64;
    if (l >= a->n) return 0;
    return (int)((a->d[l] >> b) & 1);
}

void bn_add(bn *r, const bn *a, const bn *b) {
    bn t; bn_zero(&t);
    int n = a->n > b->n ? a->n : b->n;
    unsigned __int128 carry = 0;
    for (int i = 0; i < n; i++) {
        unsigned __int128 s = carry;
        if (i < a->n) s += a->d[i];
        if (i < b->n) s += b->d[i];
        t.d[i] = (uint64_t)s;
        carry = s >> 64;
    }
    t.n = n;
    if (carry) t.d[t.n++] = (uint64_t)carry;
    bn_norm(&t);
    *r = t;
}

void bn_sub(bn *r, const bn *a, const bn *b) {
    bn t; bn_zero(&t);
    uint64_t borrow = 0;
    for (int i = 0; i < a->n; i++) {
        uint64_t av = a->d[i];
        uint64_t bv = (i < b->n) ? b->d[i] : 0;
        uint64_t lo = av - bv;
        uint64_t bo = (av < bv) ? 1 : 0;
        uint64_t lo2 = lo - borrow;
        if (lo < borrow) bo++;
        t.d[i] = lo2;
        borrow = bo;
    }
    t.n = a->n;
    bn_norm(&t);
    *r = t;
}

void bn_shl1(bn *a) {
    uint64_t carry = 0;
    for (int i = 0; i < a->n; i++) {
        uint64_t nc = a->d[i] >> 63;
        a->d[i] = (a->d[i] << 1) | carry;
        carry = nc;
    }
    if (carry) { a->d[a->n] = carry; a->n++; }
}

void bn_shr1(bn *a) {
    uint64_t carry = 0;
    for (int i = a->n - 1; i >= 0; i--) {
        uint64_t nc = a->d[i] & 1;
        a->d[i] = (a->d[i] >> 1) | (carry << 63);
        carry = nc;
    }
    bn_norm(a);
}

void bn_shl(bn *a, int bits) {
    if (a->n == 0 || bits == 0) return;
    int q = bits / 64, b = bits % 64;
    bn t; bn_zero(&t);
    t.n = a->n + q + (b ? 1 : 0);
    for (int i = 0; i < a->n; i++) {
        t.d[i + q] |= a->d[i] << b;
        if (b) t.d[i + q + 1] |= a->d[i] >> (64 - b);
    }
    bn_norm(&t);
    *a = t;
}

void bn_mul(bn *r, const bn *a, const bn *b) {
    bn t; bn_zero(&t);
    if (a->n == 0 || b->n == 0) { *r = t; return; }
    for (int i = 0; i < a->n; i++) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < b->n; j++) {
            unsigned __int128 cur = (unsigned __int128)a->d[i] * b->d[j] + t.d[i + j] + carry;
            t.d[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        t.d[i + b->n] = (uint64_t)carry;
    }
    t.n = a->n + b->n;
    bn_norm(&t);
    *r = t;
}

void bn_mod_pow2(bn *r, const bn *a, int bits) {
    bn t = *a;
    int q = bits / 64, b = bits % 64;
    if (t.n > q + 1) t.n = q + 1;
    if (t.n > 0) {
        if (b == 0) { if (t.n > q) t.n = q; }
        else t.d[q] &= ((uint64_t)1 << b) - 1;
    }
    bn_norm(&t);
    *r = t;
}

void bn_divmod_small(bn *q, uint32_t *rem, const bn *a, uint32_t m) {
    bn t; bn_zero(&t);
    unsigned __int128 cur = 0;
    for (int i = a->n - 1; i >= 0; i--) {
        cur = (cur << 64) | a->d[i];
        t.d[i] = (uint64_t)(cur / m);
        cur %= m;
    }
    t.n = a->n;
    bn_norm(&t);
    if (q) *q = t;
    if (rem) *rem = (uint32_t)cur;
}

void bn_mod(bn *r, const bn *a, const bn *m) {
    bn t; bn_zero(&t);
    int bits = bn_bitlen(a);
    for (int i = bits - 1; i >= 0; i--) {
        bn_shl1(&t);
        if (bn_get_bit(a, i)) {
            if (t.n == 0) { t.n = 1; t.d[0] = 1; }
            else t.d[0] |= 1;
        }
        if (bn_cmp(&t, m) >= 0) bn_sub(&t, &t, m);
    }
    *r = t;
}

void bn_gcd(bn *r, const bn *a0, const bn *b0) {
    bn a = *a0, b = *b0;
    if (bn_is_zero(&a)) { *r = b; return; }
    if (bn_is_zero(&b)) { *r = a; return; }
    int sh = 0;
    while (((a.d[0] | b.d[0]) & 1) == 0) { bn_shr1(&a); bn_shr1(&b); sh++; }
    while ((a.d[0] & 1) == 0) bn_shr1(&a);
    do {
        while ((b.d[0] & 1) == 0) bn_shr1(&b);
        if (bn_cmp(&a, &b) > 0) { bn t = a; a = b; b = t; }
        bn_sub(&b, &b, &a);
    } while (!bn_is_zero(&b));
    bn_shl(&a, sh);
    *r = a;
}

int bn_to_hex(char *out, const bn *a) {
    if (a->n == 0) { out[0] = '0'; out[1] = 0; return 1; }
    int len = 0;
    for (int i = a->n - 1; i >= 0; i--) {
        if (i == a->n - 1) len += sprintf(out + len, "%llx", (unsigned long long)a->d[i]);
        else len += sprintf(out + len, "%016llx", (unsigned long long)a->d[i]);
    }
    return len;
}

int bn_from_hex(bn *a, const char *s) {
    bn_zero(a);
    int len = (int)strlen(s), len2 = 0;
    for (int i = 0; i < len; i++) {
        int v;
        char c = s[i];
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else continue;
        bn_shl(a, 4);
        if (a->n == 0) { a->n = 1; a->d[0] = 0; }
        a->d[0] |= (uint64_t)v;
        len2++;
    }
    return len2;
}

long double bn_frac(const bn *a, int bits) {
    int bl = bn_bitlen(a);
    if (bl == 0) return 0.0L;
    if (bl <= 64) return ldexpl((long double)a->d[0], -bits);
    int shift = bl - 64;
    uint64_t m = 0;
    for (int i = 0; i < 64; i++) m = (m << 1) | (uint64_t)bn_get_bit(a, bl - 1 - i);
    return ldexpl((long double)m, shift - bits);
}

long double bn_to_ld(const bn *a) {
    return bn_frac(a, 0);
}

void mont_init(Mont *M, const bn *N) {
    M->N = *N;
    M->L = N->n;
    uint64_t inv = 1;
    uint64_t n0 = N->d[0];
    for (int i = 0; i < 6; i++) inv *= 2 - n0 * inv;
    M->n0inv = (uint64_t)0 - inv;
    bn t; bn_zero(&t);
    t.n = M->L + 1;
    t.d[M->L] = 1; /* 2^(64L) */
    bn_mod(&M->Rmod, &t, N);
    M->R2mod = M->Rmod;
    for (int i = 0; i < 64 * M->L; i++) {
        bn_add(&M->R2mod, &M->R2mod, &M->R2mod);
        if (bn_cmp(&M->R2mod, N) >= 0) bn_sub(&M->R2mod, &M->R2mod, N);
    }
}

void mont_mul(bn *r, const bn *a, const bn *b, const Mont *M) {
    int L = M->L;
    uint64_t t[2 * BN_MAX + 2];
    memset(t, 0, sizeof(t));
    /* full product, 2L limbs */
    for (int i = 0; i < L; i++) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < L; j++) {
            unsigned __int128 s = (unsigned __int128)a->d[i] * b->d[j] + t[i + j] + carry;
            t[i + j] = (uint64_t)s;
            carry = s >> 64;
        }
        t[i + L] = (uint64_t)carry;
    }
    /* Montgomery reduction (SOS): t <- (t + m*N)/R */
    for (int i = 0; i < L; i++) {
        uint64_t m = t[i] * M->n0inv;
        unsigned __int128 carry = 0;
        for (int j = 0; j < L; j++) {
            unsigned __int128 s = (unsigned __int128)m * M->N.d[j] + t[i + j] + carry;
            t[i + j] = (uint64_t)s;
            carry = s >> 64;
        }
        int k = i + L;
        while (carry) {
            unsigned __int128 s = (unsigned __int128)t[k] + carry;
            t[k] = (uint64_t)s;
            carry = s >> 64;
            k++;
        }
    }
    bn out; bn_zero(&out);
    out.n = L + 1;
    for (int i = 0; i <= L; i++) out.d[i] = t[L + i];
    bn_norm(&out);
    while (bn_cmp(&out, &M->N) >= 0) bn_sub(&out, &out, &M->N);
    *r = out;
}

void mont_pow(bn *r, const bn *base, const bn *exp, const Mont *M) {
    bn bm;
    bn_mod(&bm, base, &M->N);
    mont_mul(&bm, &bm, &M->R2mod, M);
    bn acc; bn_zero(&acc); acc.n = 1; acc.d[0] = 1;
    mont_mul(&acc, &acc, &M->R2mod, M);
    int bl = bn_bitlen(exp);
    for (int i = bl - 1; i >= 0; i--) {
        mont_mul(&acc, &acc, &acc, M);
        if (bn_get_bit(exp, i)) mont_mul(&acc, &acc, &bm, M);
    }
    bn one; bn_zero(&one); one.n = 1; one.d[0] = 1;
    mont_mul(r, &acc, &one, M);
}

void mont_pow_u64(bn *r, const bn *base, uint64_t e, const Mont *M) {
    bn be; bn_set_u64(&be, e);
    mont_pow(r, base, &be, M);
}
