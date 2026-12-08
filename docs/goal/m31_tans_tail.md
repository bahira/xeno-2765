# #31 - tANS tail fix, tested

Shipped codec loses data for any N%8 != 0: `xeno_tans10_comp` codes only N/8
groups and `xeno_tans10_decomp` writes only 8*(N/8) bytes. Internal callers
already pad (`xeno_core.h` line ~288: `pn=(rn+7)&~7`), so existing results are
unaffected, but the contract is implicit and any external caller can lose data
silently.

Proposed minimal fix (no codec copy), verified in `benchmarks/tans_tail_test.c`:

```c
static size_t comp_fixed(const uint8_t *in, size_t N, uint8_t *out, uint8_t *sc) {
    size_t Np = (N + 7) & ~(size_t)7;
    if (Np == N) return xeno_tans10_comp(in, N, out, sc);
    uint8_t *p = malloc(Np);
    memcpy(p, in, N); memset(p + N, in[N - 1], Np - N);
    size_t r = xeno_tans10_comp(p, Np, out, sc);
    free(p); return r;
}
static void decomp_fixed(const uint8_t *in, size_t N, uint8_t *out) {
    size_t Np = (N + 7) & ~(size_t)7;
    if (Np == N) { xeno_tans10_decomp(in, N, out); return; }
    uint8_t *tmp = malloc(Np);
    xeno_tans10_decomp(in, Np, tmp);
    memcpy(out, tmp, N); free(tmp);
}
```

Measured (N = 1..300, skewed residual-like data):

| codec | sizes failing roundtrip | coded bytes |
|---|---|---|
| shipped | 261/300 | 51289 |
| fixed wrappers | 0/300 | 51692 (+0.79%) |

A zero-alloc variant (handling the last partial group with an 8-byte stack temp
in decomp) is possible later; the wrappers are correct today.
