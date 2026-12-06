/* shor.c - Shor's algorithm on CPU.
 *
 * Two layers, both exact:
 *  1. sv_shor_dist(): full state-vector simulation for small moduli (ground truth).
 *  2. qft_prob()/qft_sample(): exact post-QFT distribution at the logical level
 *     for arbitrary register sizes, using the coset structure of the state and
 *     the closed-form Dirichlet kernel of the inverse QFT.
 * Classical post-processing (continued fractions + gcd) is shared.
 *
 * Private research code, not for distribution. */
#include "shor.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MPI 3.141592653589793238462643383279502884L

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

uint64_t order_u64(uint64_t a, uint64_t N) {
    uint64_t x = 1 % N, r = 0;
    do { x = (uint64_t)((unsigned __int128)x * a % N); r++; } while (x != 1 && r < (1u << 24));
    return r;
}

/* ------------------------------------------------------------------ */
/* 1. exact state-vector ground truth (small n)                        */
/* ------------------------------------------------------------------ */

typedef struct { double re, im; } cpx;

static void fft(cpx *a, int n, int inverse) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { cpx t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * M_PI / len * (inverse ? 1.0 : -1.0);
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < len / 2; j++) {
                /* twiddle from the exact angle: no accumulated roundoff */
                cpx w = { cos(ang * j), sin(ang * j) };
                cpx u = a[i + j];
                cpx v = a[i + j + len / 2];
                cpx t = { v.re * w.re - v.im * w.im, v.re * w.im + v.im * w.re };
                a[i + j].re = u.re + t.re; a[i + j].im = u.im + t.im;
                a[i + j + len / 2].re = u.re - t.re; a[i + j + len / 2].im = u.im - t.im;
            }
        }
    }
    if (inverse) {
        for (int i = 0; i < n; i++) { a[i].re /= n; a[i].im /= n; }
    }
}

/* P[k] for k in [0, 2^(2n)) after inverse QFT of register 1, exact state vector */
double *sv_shor_dist(uint64_t N, uint64_t a, int *n_out, int *m_out) {
    int n = 0;
    for (uint64_t t = N; t; t >>= 1) n++;
    int m = 2 * n;
    if (3 * n > 24) return NULL; /* cap: 2^24 complex amplitudes */
    size_t M = (size_t)1 << m, R2 = (size_t)1 << n;
    cpx *psi = calloc(M * R2, sizeof(cpx));
    cpx *col = malloc(M * sizeof(cpx));
    if (!psi || !col) { free(psi); free(col); return NULL; }
    double amp = 1.0 / sqrt((double)M);
    uint64_t y = 1 % N;
    for (size_t x = 0; x < M; x++) {
        psi[(size_t)y * M + x].re = amp;
        y = (uint64_t)((unsigned __int128)y * a % N);
    }
    double sc = 1.0 / sqrt((double)M);
    for (size_t yy = 0; yy < R2; yy++) {
        for (size_t x = 0; x < M; x++) col[x] = psi[yy * M + x];
        fft(col, (int)M, 0); /* QFT^-1 up to the 1/sqrt(M) factor */
        for (size_t x = 0; x < M; x++) {
            psi[yy * M + x].re = col[x].re * sc;
            psi[yy * M + x].im = col[x].im * sc;
        }
    }
    double *P = calloc(M, sizeof(double));
    for (size_t k = 0; k < M; k++) {
        double s = 0.0;
        for (size_t yy = 0; yy < R2; yy++) {
            cpx v = psi[yy * M + k];
            s += v.re * v.re + v.im * v.im;
        }
        P[k] = s;
    }
    free(psi); free(col);
    if (n_out) *n_out = n;
    if (m_out) *m_out = m;
    return P;
}

/* ------------------------------------------------------------------ */
/* 2. exact logical-level engine                                       */
/* ------------------------------------------------------------------ */

void bn_mul_small(bn *r, const bn *a, uint64_t s) {
    bn t; bn_zero(&t);
    unsigned __int128 carry = 0;
    for (int i = 0; i < a->n; i++) {
        unsigned __int128 cur = (unsigned __int128)a->d[i] * s + carry;
        t.d[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    t.n = a->n;
    if (carry) t.d[t.n++] = (uint64_t)carry;
    bn_norm(&t);
    *r = t;
}

static void pow2(bn *r, int bits) {
    bn_zero(r);
    r->n = bits / 64 + 1;
    r->d[bits / 64] = (uint64_t)1 << (bits % 64);
}

void ctx_init(Ctx *c, const bn *N, const bn *a, const bn *r) {
    c->N = *N; c->a = *a; c->r = *r;
    c->n = bn_bitlen(N);
    c->m = 2 * c->n;
    bn M; pow2(&M, c->m);
    uint32_t rem = 0;
    bn_divmod_small(&c->J, &rem, &M, (uint32_t)r->d[0]);
    c->c_rem = rem;
}

int orbit_order(bn *r, const bn *a, const bn *N, uint64_t max_steps) {
    Mont M; mont_init(&M, N);
    bn one; bn_set_u64(&one, 1);
    bn Rm; mont_mul(&Rm, &one, &M.R2mod, &M); /* R mod N = Montgomery form of 1 */
    bn am; bn_mod(&am, a, N);
    mont_mul(&am, &am, &M.R2mod, &M);         /* aR */
    bn x = Rm;
    for (uint64_t i = 1; i <= max_steps; i++) {
        mont_mul(&x, &x, &am, &M);
        if (bn_cmp(&x, &Rm) == 0) { bn_set_u64(r, i); return 1; }
    }
    return 0;
}

static long double sinpi_ld(long double x) {
    if (x > 0.5L) x = 1.0L - x;
    if (x < 0.25L) {
        long double t = MPI * x, t2 = t * t;
        return t * (1.0L - t2 / 6.0L * (1.0L - t2 / 20.0L * (1.0L - t2 / 42.0L * (1.0L - t2 / 72.0L))));
    }
    return sinl(MPI * x);
}

static long double cospi_ld(long double x) {
    int neg = 0;
    if (x > 0.5L) { x = 1.0L - x; neg = 1; } /* cos(pi(1-x)) = -cos(pi x) */
    long double r;
    if (x < 0.25L) {
        long double t = MPI * x, t2 = t * t;
        r = 1.0L - t2 / 2.0L * (1.0L - t2 / 12.0L * (1.0L - t2 / 30.0L * (1.0L - t2 / 56.0L)));
    } else {
        r = cosl(MPI * x);
    }
    return neg ? -r : r;
}

/* Exact post-QFT probability of measuring k.
 * State after modular exponentiation: (1/sqrt(M)) sum_x |x>|a^x mod N>.
 * For each y in the orbit the x's form a coset x0 + j*r, so the amplitude of k is
 *   A(k,y) = (1/M) e^{2 pi i k x0/M} S_J(phi),  phi = frac(k r / M),
 *   S_J(phi) = sum_{j<J} e^{2 pi i j phi},  J = floor(M/r).
 * J_y is J or J+1 (c = M mod r of them), and |A| does not depend on x0, so
 *   P(k) = (1/M^2) [ (r-c) |S_J|^2 + c |S_{J+1}|^2 ]. */
long double qft_prob(const bn *k, const Ctx *c) {
    int m = c->m;
    uint32_t r = (uint32_t)c->r.d[0];
    bn u, v, w;
    bn_mul_small(&u, k, r);
    bn_mod_pow2(&u, &u, m);
    bn_mul(&v, &c->J, &u);
    bn_mod_pow2(&v, &v, m);
    bn_add(&w, &v, &u);
    bn_mod_pow2(&w, &w, m);
    long double x = bn_frac(&u, m), y = bn_frac(&v, m), z = bn_frac(&w, m);
    long double Jl = bn_to_ld(&c->J);
    long double SJ2;
    if (x == 0.0L) SJ2 = Jl * Jl;
    else { long double s = sinpi_ld(y) / sinpi_ld(x); SJ2 = s * s; }
    long double SJ1;
    if (x == 0.0L) {
        SJ1 = (Jl + 1.0L) * (Jl + 1.0L); /* S_J = J real, S_{J+1} = J+1 */
    } else {
        bn t2; bn_add(&t2, &v, &u);
        bn Mb; pow2(&Mb, m);
        long double cross = 2.0L * cospi_ld(z) * sinpi_ld(y) / sinpi_ld(x);
        if (bn_cmp(&t2, &Mb) >= 0) cross = -cross;
        SJ1 = SJ2 + cross + 1.0L;
    }
    long double invM2 = ldexpl(1.0L, -2 * m);
    return invM2 * ((long double)(r - c->c_rem) * SJ2 + (long double)c->c_rem * SJ1);
}

static void peak_center(bn *kj, uint32_t j, int m, uint32_t r) {
    bn t; bn_set_u64(&t, j);
    bn_shl(&t, m);
    uint32_t rem = 0;
    bn_divmod_small(kj, &rem, &t, r);
    if ((uint64_t)rem * 2 >= r) {
        bn one; bn_set_u64(&one, 1);
        bn_add(kj, kj, &one);
    }
}

static void shift_bn(bn *k, const bn *base, int d) {
    if (d >= 0) {
        bn kd; bn_set_u64(&kd, (uint64_t)d);
        bn_add(k, base, &kd);
    } else {
        bn kd; bn_set_u64(&kd, (uint64_t)(-d));
        bn_sub(k, base, &kd);
    }
}

/* sample k from the exact distribution (window of +-W around each of the r peaks) */
void qft_sample(bn *k, const Ctx *c, uint64_t *rng) {
    const int W = 4;
    int m = c->m;
    uint32_t r = (uint32_t)c->r.d[0];
    long double *cum = malloc((size_t)r * sizeof(long double));
    long double tot = 0.0L;
    bn kj;
    for (uint32_t j = 0; j < r; j++) {
        peak_center(&kj, j, m, r);
        long double w = 0.0L;
        int dlo = (kj.n == 0) ? 0 : -W; /* avoid negative k */
        for (int d = dlo; d <= W; d++) {
            bn kk; shift_bn(&kk, &kj, d);
            w += qft_prob(&kk, c);
        }
        tot += w;
        cum[j] = tot;
    }
    long double pick = ldexpl((long double)(*rng >> 11), -53) * tot;
    *rng = rng_next(rng);
    int lo = 0, hi = (int)r - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cum[mid] < pick) lo = mid + 1; else hi = mid;
    }
    uint32_t j = (uint32_t)lo;
    peak_center(&kj, j, m, r);
    long double ws[2 * 4 + 1], wsum = 0.0L;
    int dlo = (kj.n == 0) ? 0 : -W;
    for (int d = dlo; d <= W; d++) {
        bn kk; shift_bn(&kk, &kj, d);
        ws[d - dlo] = qft_prob(&kk, c);
        wsum += ws[d - dlo];
    }
    long double u2 = ldexpl((long double)(*rng >> 11), -53) * wsum;
    *rng = rng_next(rng);
    int chosen = 0;
    for (int i = 0; i <= W - dlo; i++) {
        u2 -= ws[i];
        if (u2 <= 0.0L) { chosen = i; break; }
    }
    shift_bn(k, &kj, dlo + chosen);
    free(cum);
}

/* convergent denominators of k/2^m, at most lim */
int cf_convergents(const bn *k, int m, uint64_t lim, uint64_t *dens, int maxd) {
    long double x = bn_frac(k, m);
    uint64_t p0 = 1, p1 = 0, q0 = 0, q1 = 1;
    int nd = 0;
    for (int i = 0; i < 100 && nd < maxd; i++) {
        long double fl = floorl(x);
        if (fl > 1e18L) break;
        uint64_t a = (uint64_t)fl;
        unsigned __int128 np = (unsigned __int128)a * p0 + p1;
        unsigned __int128 nq = (unsigned __int128)a * q0 + q1;
        if (np > UINT64_MAX || nq > UINT64_MAX) break;
        p1 = p0; p0 = (uint64_t)np;
        q1 = q0; q0 = (uint64_t)nq;
        if (q0 > lim) break;
        if (q0 > 1) dens[nd++] = q0;
        long double fr = x - fl;
        if (fr < 1e-19L) break;
        x = 1.0L / fr;
    }
    return nd;
}

/* Shor classical post-processing: from measured k, find a factor pair of N. */
int shor_try_split(bn *f1, bn *f2, const bn *k, const Ctx *c) {
    uint64_t dens[64];
    int nd = cf_convergents(k, c->m, 1u << 30, dens, 64);
    Mont M; mont_init(&M, &c->N);
    bn one; bn_set_u64(&one, 1);
    bn Nm1; bn_sub(&Nm1, &c->N, &one);
    for (int i = 0; i < nd; i++) {
        uint64_t d = dens[i];
        bn p; mont_pow_u64(&p, &c->a, d, &M);
        if (bn_cmp(&p, &one) != 0) continue;
        if ((d & 1) == 0) {
            bn y; mont_pow_u64(&y, &c->a, d / 2, &M);
            if (bn_cmp(&y, &one) != 0 && bn_cmp(&y, &Nm1) != 0) {
                bn y1; bn_sub(&y1, &y, &one);
                bn y2; bn_add(&y2, &y, &one);
                bn_gcd(f1, &y1, &c->N);
                bn_gcd(f2, &y2, &c->N);
                return 1;
            }
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* primality                                                           */
/* ------------------------------------------------------------------ */

int is_prime_bn(const bn *p) {
    static const uint64_t small[] = { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    if (p->n == 0) return 0;
    if (p->n == 1) {
        uint64_t v = p->d[0];
        if (v < 2) return 0;
        for (int i = 0; i < 12; i++) if (v == small[i]) return 1;
        if ((v & 1) == 0) return 0;
    } else if ((p->d[0] & 1) == 0) return 0;

    bn one; bn_set_u64(&one, 1);
    Mont M; mont_init(&M, p);
    bn pm1; bn_sub(&pm1, p, &one);
    bn d = pm1;
    int s = 0;
    while ((d.d[0] & 1) == 0) { bn_shr1(&d); s++; }
    /* Miller-Rabin in the Montgomery domain */
    bn R1; mont_mul(&R1, &one, &M.R2mod, &M);      /* R mod p */
    bn pm1m; mont_mul(&pm1m, &pm1, &M.R2mod, &M);  /* (p-1) R */
    for (int t = 0; t < 12; t++) {
        bn base; bn_set_u64(&base, small[t]);
        if (bn_cmp(&base, p) >= 0) continue;
        bn x; mont_pow(&x, &base, &d, &M);          /* a^d, true value */
        mont_mul(&x, &x, &M.R2mod, &M);             /* to Montgomery form */
        if (bn_cmp(&x, &R1) == 0 || bn_cmp(&x, &pm1m) == 0) continue;
        int composite = 1;
        for (int i = 0; i < s - 1; i++) {
            mont_mul(&x, &x, &x, &M);
            if (bn_cmp(&x, &pm1m) == 0) { composite = 0; break; }
        }
        if (composite) return 0;
    }
    return 1;
}
