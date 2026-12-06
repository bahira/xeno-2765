/* verify.c - proves the logical-level engine equals the exact state vector,
 * and that the full Shor pipeline factors small numbers.
 * The residual |P_sv - P_oracle| is double-precision FFT roundoff in the
 * ground-truth simulator (the formula itself was checked to 1e-60 in mpmath). */
#include "shor.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    struct { uint64_t N, a; } cases[] = {
        {15, 7}, {21, 2}, {21, 5}, {33, 5}, {35, 3}, {39, 7}, {55, 13}, {77, 5}
    };
    int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    int all_ok = 1;
    for (int ci = 0; ci < ncases; ci++) {
        uint64_t N = cases[ci].N, a = cases[ci].a;
        int n, m;
        double *P = sv_shor_dist(N, a, &n, &m);
        if (!P) { printf("N=%llu: too many qubits for the state vector\n", (unsigned long long)N); all_ok = 0; continue; }
        uint64_t r = order_u64(a, N);
        Ctx c;
        bn Nb, ab, rb;
        bn_set_u64(&Nb, N); bn_set_u64(&ab, a); bn_set_u64(&rb, r);
        ctx_init(&c, &Nb, &ab, &rb);
        size_t M = (size_t)1 << m;
        long double maxerr = 0.0L;
        for (size_t k = 0; k < M; k++) {
            bn kb; bn_set_u64(&kb, k);
            long double e = fabsl(qft_prob(&kb, &c) - (long double)P[k]);
            if (e > maxerr) maxerr = e;
        }
        double *cum = malloc(M * sizeof(double));
        double s = 0.0;
        for (size_t k = 0; k < M; k++) { s += P[k]; cum[k] = s; }
        uint64_t rng = 88172645463325252ULL;
        int ok = 0;
        uint64_t f1u = 0, f2u = 0;
        bn one; bn_set_u64(&one, 1);
        for (int t = 0; t < 200 && !ok; t++) {
            double u = (double)(rng_next(&rng) >> 11) / 9007199254740992.0 * s;
            size_t lo = 0, hi = M - 1;
            while (lo < hi) {
                size_t mid = (lo + hi) / 2;
                if (cum[mid] < u) lo = mid + 1; else hi = mid;
            }
            bn kb; bn_set_u64(&kb, lo);
            bn f1, f2;
            if (shor_try_split(&f1, &f2, &kb, &c)) {
                if (bn_cmp(&f1, &one) != 0 && bn_cmp(&f1, &Nb) != 0) {
                    ok = 1; f1u = f1.d[0]; f2u = f2.d[0];
                }
            }
        }
        int expected_retry = 0;
        {
            Mont MM; mont_init(&MM, &Nb);
            bn y; mont_pow_u64(&y, &ab, r / 2, &MM);
            bn Nm1; bn_sub(&Nm1, &Nb, &one);
            expected_retry = (bn_cmp(&y, &one) == 0 || bn_cmp(&y, &Nm1) == 0);
        }
        printf("N=%2llu a=%2llu r=%2llu M=%5zu: max|P_sv-P_oracle| = %.3e | factor %s: %llu x %llu = %llu\n",
               (unsigned long long)N, (unsigned long long)a, (unsigned long long)r, M,
               (double)maxerr, ok ? "OK  " : (expected_retry ? "retry" : "FAIL"),
               (unsigned long long)f1u, (unsigned long long)f2u, (unsigned long long)(f1u * f2u));
        if (maxerr > 1e-9L || (!ok && !expected_retry)) all_ok = 0;
        free(P); free(cum);
    }
    printf(all_ok ? "ALL CHECKS PASSED\n" : "SOME CHECKS FAILED\n");
    return all_ok ? 0 : 1;
}
