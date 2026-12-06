/* Exhaustive check of the unsigned-safe phi32 bijection on all 2^32 patterns.
   phi(u) = m if u31==0 else -m-1,  m = u & 0x7FFFFFFF   (as int32)
   inverse(v) = (uint32)v if v>=0 else 0x80000000 | ~(uint32)v
   Z(d) = ((uint32)d << 1) ^ (0u - ((uint32)d >> 31))
   Checks: (1) inverse(phi(u)) == u for all u;
           (2) phi is strictly order-preserving w.r.t. the IEEE total order
               t(u) = (u & 0x80000000) ? ~u : (u | 0x80000000);
           (3) Zinv(Z(d)) == d for all d.
   Build: gcc -O2 phi32_verify.c -o phi32_verify */
#include <stdio.h>
#include <stdint.h>

static inline int32_t phi(uint32_t u) {
    uint32_t m = u & 0x7FFFFFFFu;
    return (u >> 31) ? (int32_t)(~m) : (int32_t)m;   /* -m-1 == ~m */
}
static inline uint32_t phi_inv(int32_t v) {
    uint32_t uv = (uint32_t)v;
    return (v >= 0) ? uv : (0x80000000u | ~uv);
}
static inline uint32_t total_order(uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static inline uint32_t Z(uint32_t d) {
    return (d << 1) ^ (0u - (d >> 31));
}
static inline uint32_t Zinv(uint32_t z) {
    return (z >> 1) ^ (0u - (z & 1u));
}

int main(void) {
    uint64_t inv_err = 0, ord_err = 0, z_err = 0;
    int32_t prev = phi(0);
    uint32_t prev_t = total_order(0);
    for (uint64_t i = 0; i < 0x100000000ull; i++) {
        uint32_t u = (uint32_t)i;
        int32_t v = phi(u);
        if (phi_inv(v) != u) inv_err++;
        if (i > 0) {
            uint32_t t = total_order(u);
            /* same strict order: sign(phi-prev) == sign(t-prev_t) */
            int s_phi = (v > prev) - (v < prev);
            int s_t = (t > prev_t) - (t < prev_t);
            if (s_phi != s_t) ord_err++;
            prev = v; prev_t = t;
        }
        if (Zinv(Z(u)) != u) z_err++;
    }
    printf("phi32: inverse errors %llu | order errors %llu | Z inverse errors %llu\n",
           (unsigned long long)inv_err, (unsigned long long)ord_err,
           (unsigned long long)z_err);
    printf("RESULT: %s\n", (inv_err + ord_err + z_err == 0) ? "PASS" : "FAIL");
    return (inv_err + ord_err + z_err == 0) ? 0 : 1;
}
