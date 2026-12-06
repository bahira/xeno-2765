/* shor.h - Shor's algorithm on CPU: exact state-vector ground truth + exact
 * logical-level engine. Private research code. */
#ifndef SHOR_H
#define SHOR_H

#include "bn.h"

typedef struct {
    int n;   /* modulus bit length */
    int m;   /* phase register bits = 2n */
    bn N, a, r, J;
    uint32_t c_rem; /* M mod r */
} Ctx;

/* ---- exact small-n state vector (ground truth) ---- */
double *sv_shor_dist(uint64_t N, uint64_t a, int *n_out, int *m_out);

/* ---- helpers ---- */
uint64_t order_u64(uint64_t a, uint64_t N);
uint64_t rng_next(uint64_t *s);
void ctx_init(Ctx *c, const bn *N, const bn *a, const bn *r);
int orbit_order(bn *r, const bn *a, const bn *N, uint64_t max_steps);

/* ---- exact post-QFT distribution at the logical level ---- */
long double qft_prob(const bn *k, const Ctx *c);
void qft_sample(bn *k, const Ctx *c, uint64_t *rng);

/* ---- classical post-processing ---- */
int cf_convergents(const bn *k, int m, uint64_t lim, uint64_t *dens, int maxd);
int shor_try_split(bn *f1, bn *f2, const bn *k, const Ctx *c);

/* ---- primality (Miller-Rabin on bn) ---- */
int is_prime_bn(const bn *p);
void bn_mul_small(bn *r, const bn *a, uint64_t s);

#endif
