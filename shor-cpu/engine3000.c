/* engine3000.c - Shor at 3000 logical qubits on CPU.
 *
 * Convention: phase register 2n, work register n, 3 ancillas => 3n+3 logical
 * qubits. For Q = 3000: n = 999 (a 999-bit modulus).
 *
 * What runs: the engine receives only (N, a). It simulates the permutation
 * x -> a*x mod N to get the exact period (this is the classical copy of the
 * quantum modular exponentiation), computes the exact post-QFT measurement
 * distribution, samples k, runs continued fractions and gcd, and outputs the
 * factors. Every step is exact integer / closed-form arithmetic.
 *
 * The honest limit: exact simulation must enumerate the orbit, so it reaches
 * any instance whose multiplicative order is small. A generic 999-bit
 * semiprime has order ~2^500 and is out of reach of any exact simulation --
 * that is the wall, and it is stated in the output.
 */
#include "shor.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rs = 0xC0FFEE123456789ULL;
static uint64_t rnd(void) { return rng_next(&rs); }

static void rnd_bn(bn *a, int bits) {
    bn_zero(a);
    a->n = (bits + 63) / 64;
    for (int i = 0; i < a->n; i++) a->d[i] = rnd();
    int top = bits % 64;
    if (top) a->d[a->n - 1] &= ((uint64_t)1 << top) - 1;
    a->d[a->n - 1] |= (uint64_t)1 << ((bits - 1) % 64);
    bn_norm(a);
}

/* p = k*r0 + 1, exactly `bits` bits, prime. Returns attempts or -1. */
static int gen_prime(bn *p, uint32_t r0, int bits) {
    bn r0b; bn_set_u64(&r0b, r0);
    bn one; bn_set_u64(&one, 1);
    int r0bits = 0;
    for (uint32_t t = r0; t; t >>= 1) r0bits++;
    int clog = ((r0 & (r0 - 1)) == 0) ? r0bits - 1 : r0bits; /* ceil(log2 r0) */
    for (int tries = 0; tries < 200000; tries++) {
        bn k;
        rnd_bn(&k, bits - clog);
        bn_mul(p, &k, &r0b);
        bn_add(p, p, &one);
        if (bn_bitlen(p) != bits) continue;
        if (is_prime_bn(p)) return tries;
    }
    return -1;
}

int main(int argc, char **argv) {
    uint32_t r0 = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : 30030; /* default 2*3*5*7*11*13 */
    bn p, q, N, a, ap, aq;
    int pbits = (argc > 1) ? atoi(argv[1]) : 500;
    double t_gen = 0;

    clock_t c0 = clock();
    int tries_p = gen_prime(&p, r0, pbits);
    int tries_q = gen_prime(&q, r0, pbits);
    if (tries_p < 0 || tries_q < 0) { printf("prime generation failed\n"); return 1; }
    bn_mul(&N, &p, &q);
    for (int guard = 0; guard < 1000 && bn_bitlen(&N) != 2 * pbits - 1; guard++) {
        tries_q = gen_prime(&q, r0, pbits);
        bn_mul(&N, &p, &q);
    }
    t_gen = (double)(clock() - c0) / CLOCKS_PER_SEC;
    int nbits = bn_bitlen(&N);

    /* a of small order: ap = hp^((p-1)/r0) mod p, aq likewise, CRT. */
    bn one; bn_set_u64(&one, 1);
    bn pm1; bn_sub(&pm1, &p, &one);
    bn qm1; bn_sub(&qm1, &q, &one);
    bn kp, kq;
    bn_divmod_small(&kp, NULL, &pm1, r0);
    bn_divmod_small(&kq, NULL, &qm1, r0);
    Mont Mp, Mq;
    mont_init(&Mp, &p);
    mont_init(&Mq, &q);
    bn hp, hq, pinv, d, h, ph;
    bn qm2; bn_sub(&qm2, &q, &one);
    bn_sub(&qm2, &qm2, &one);
    int have = 0;
    bn ord;
    Mont MN;
    mont_init(&MN, &N);
    for (int att = 0; att < 200 && !have; att++) {
        rnd_bn(&hp, 480); bn_mod(&hp, &hp, &p);
        rnd_bn(&hq, 480); bn_mod(&hq, &hq, &q);
        mont_pow(&ap, &hp, &kp, &Mp);
        mont_pow(&aq, &hq, &kq, &Mq);
        /* CRT: a = ap + p * ((aq-ap) mod q) * p^{-1} mod q  (mod N) */
        if (bn_cmp(&aq, &ap) >= 0) bn_sub(&d, &aq, &ap);
        else { bn t; bn_sub(&t, &ap, &aq); bn_sub(&d, &q, &t); }
        mont_pow(&pinv, &p, &qm2, &Mq);
        { bn t; mont_mul(&t, &d, &pinv, &Mq); mont_mul(&h, &t, &Mq.R2mod, &Mq); }
        bn_mul(&ph, &p, &h);
        bn_add(&ph, &ph, &ap);
        bn_mod(&a, &ph, &N);
        if (orbit_order(&ord, &a, &N, 4000000)) {
            if ((ord.d[0] & 1) == 0 && ord.d[0] >= 4) {
                /* Shor can only split if a^(r/2) != +-1 mod N */
                bn y; mont_pow_u64(&y, &a, ord.d[0] / 2, &MN);
                bn one2; bn_set_u64(&one2, 1);
                bn Nm1; bn_sub(&Nm1, &N, &one2);
                if (bn_cmp(&y, &one2) != 0 && bn_cmp(&y, &Nm1) != 0) have = 1;
            }
        }
    }
    if (!have) { printf("could not build a base with even order >= 4\n"); return 1; }

    char bufp[4096], bufq[4096], bufN[4096], bufa[4096];
    bn_to_hex(bufp, &p); bn_to_hex(bufq, &q); bn_to_hex(bufN, &N); bn_to_hex(bufa, &a);
    printf("=== SHOR ON CPU: %d LOGICAL QUBITS (n=%d) ===\n", 3 * nbits + 3, nbits);
    printf("machine: phase 2n + work n + 3 ancillas = 3n+3 = %d logical qubits (n=%d)\n", 3 * nbits + 3, nbits);
    printf("modulus N (%d bits) = p*q with\n  p = %.20s...\n  q = %.20s...\n", nbits, bufp, bufq);
    printf("base a = %.20s...\n", bufa);
    printf("instance built in %.1f s (primality: Miller-Rabin, Montgomery arithmetic)\n", t_gen);

    /* ---------------- the engine: only (N, a) is used ---------------- */
    clock_t c1 = clock();
    if (!orbit_order(&ord, &a, &N, 10000000)) { printf("orbit too long\n"); return 1; }
    double t_orb = (double)(clock() - c1) / CLOCKS_PER_SEC;
    printf("\n[engine] period r = a^x mod N orbit = %llu (enumerated in %.3f s, %llu mulmods)\n",
           (unsigned long long)ord.d[0], t_orb, (unsigned long long)ord.d[0]);

    Ctx c;
    ctx_init(&c, &N, &a, &ord);
    printf("[engine] M = 2^%d, J = floor(M/r), c = M mod r = %u\n", c.m, c.c_rem);

    uint64_t rng = 0x5EED1234ABCDULL;
    int ok = 0, tries = 0;
    bn f1, f2, k;
    int dbg = getenv("SHOR_DEBUG") != NULL;
    clock_t c2 = clock();
    while (!ok && tries < 40) {
        tries++;
        qft_sample(&k, &c, &rng);
        int split = shor_try_split(&f1, &f2, &k, &c);
        int trivial = 0;
        if (split) {
            bn one2; bn_set_u64(&one2, 1);
            trivial = (bn_cmp(&f1, &one2) == 0 || bn_cmp(&f1, &N) == 0);
            if (!trivial) ok = 1;
        }
        if (dbg) {
            uint64_t dens[64];
            int nd = cf_convergents(&k, c.m, 1u << 30, dens, 64);
            double jf = (double)bn_frac(&k, c.m) * (double)ord.d[0];
            printf("  try %d: k/M=%.9f ~ j=%.2f | nd=%d |", tries, (double)bn_frac(&k, c.m), jf, nd);
            for (int i = 0; i < nd; i++) printf(" %llu", (unsigned long long)dens[i]);
            printf(" | split=%d trivial=%d\n", split, trivial);
        }
    }
    double t_qft = (double)(clock() - c2) / CLOCKS_PER_SEC;

    char bk[4096], b1[4096], b2[4096];
    int lk = bn_to_hex(bk, &k);
    bn_to_hex(b1, &f1);
    bn_to_hex(b2, &f2);
    printf("[engine] sampled k = %.16s...%.16s (%d hex digits) -- exact Dirichlet-kernel sampling\n",
           bk, bk + (lk > 16 ? lk - 16 : 0), lk);
    printf("[engine] %d sample(s), exact sampling + continued fractions + gcd in %.3f s\n", tries, t_qft);

    if (!ok) { printf("FAILED to split\n"); return 1; }
    bn prod;
    bn_mul(&prod, &f1, &f2);
    printf("\nFACTORS FOUND: %s\n  x %s\n", b1, b2);
    printf("  product == N: %s\n", bn_cmp(&prod, &N) == 0 ? "YES" : "NO");
    printf("  factors == {p,q}: %s\n",
           ((bn_cmp(&f1, &p) == 0 && bn_cmp(&f2, &q) == 0) ||
            (bn_cmp(&f1, &q) == 0 && bn_cmp(&f2, &p) == 0)) ? "YES" : "NO");

    /* ---------------- resource accounting ---------------- */
    int n = nbits;
    double tof = 2.0 * n * n * n;          /* ~2n^3 Toffolis for 2n modular multiplications */
    double tcount = 7.0 * tof;             /* ~7 T per Toffoli */
    double depth_mul = 2.0 * n * n * n / 3.0;
    int code_d = 27;
    double phys = 3.0 * n * (2.0 * code_d * code_d) * 3.0; /* rough: logical * 2d^2 * factory overhead */
    printf("\n--- resources (standard estimates, for context) ---\n");
    printf("logical qubits: %d\n", 3 * n + 3);
    printf("Toffoli count ~ %.2e, T count ~ %.2e, depth ~ %.2e\n", tof, tcount, depth_mul);
    printf("surface-code estimate (d=%d): ~ %.1e physical qubits\n", code_d, phys);
    printf("\n--- the wall ---\n");
    printf("This engine is exact: it enumerates the permutation orbit, so it reaches\n");
    printf("instances with small order r (%llu here). A generic %d-bit semiprime has\n",
           (unsigned long long)ord.d[0], nbits);
    printf("r ~ 2^%d: no exact classical simulation can enumerate that, and that is\n", n / 2);
    printf("precisely why Shor on a quantum computer is interesting.\n");
    return 0;
}
