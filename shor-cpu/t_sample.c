/* t_sample.c - verifies the exact sampler end-to-end at small n:
 * qft_sample -> continued fractions -> gcd must split N. */
#include "shor.h"
#include <stdio.h>

int main(void) {
    struct { uint64_t N, a, r; } cs[] = { {21, 2, 6}, {33, 5, 10}, {77, 5, 30}, {55, 13, 20} };
    int all = 1;
    for (int i = 0; i < 4; i++) {
        bn N, a, r;
        bn_set_u64(&N, cs[i].N); bn_set_u64(&a, cs[i].a); bn_set_u64(&r, cs[i].r);
        Ctx c; ctx_init(&c, &N, &a, &r);
        uint64_t rng = 0x1234ABCD0000ULL + (uint64_t)i;
        int ok = 0, tries = 300;
        bn one; bn_set_u64(&one, 1);
        for (int t = 0; t < tries && !ok; t++) {
            bn k;
            qft_sample(&k, &c, &rng);
            bn f1, f2;
            if (shor_try_split(&f1, &f2, &k, &c)) {
                if (bn_cmp(&f1, &one) != 0 && bn_cmp(&f1, &N) != 0) ok = 1;
            }
        }
        printf("N=%2llu a=%2llu r=%2llu: sampler split %s within %d samples\n",
               (unsigned long long)cs[i].N, (unsigned long long)cs[i].a,
               (unsigned long long)cs[i].r, ok ? "OK" : "FAIL", tries);
        if (!ok) all = 0;
    }
    printf(all ? "SAMPLER OK\n" : "SAMPLER FAILED\n");
    return all ? 0 : 1;
}
