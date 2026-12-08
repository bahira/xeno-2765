# #31 - tANS tail fix

Shipped codec lost data for any N%8 != 0: `xeno_tans10_comp` coded only N/8
groups and `xeno_tans10_decomp` wrote only 8*(N/8) bytes. Internal callers
already pad (`xeno_core.h`: `pn=(rn+7)&~7`), so existing results are unaffected,
but the contract was implicit and any external caller could lose data silently.

## Applied fix (branch `fix/tans-tail`)

In `core/xeno_core.h`, both functions now pad internally:

- `xeno_tans10_comp`: if `N & 7`, copy to `Np=(N+7)&~7` bytes (last byte
  repeated) and recurse on `Np`.
- `xeno_tans10_decomp`: if `N & 7`, decode `Np` into a temp buffer and copy the
  first `N` bytes.

The recursion runs once because `Np` is a multiple of 8.

**Compatibility**: decomp must be called with the same N as comp. Old streams
that coded N%8 != 0 were already undecodable (the tail was never written), so
nothing that roundtripped before changes semantics.

## Measured (benchmarks/tans_tail_test.c, N = 1..300, skewed residual-like data)

| codec | sizes failing roundtrip | coded bytes |
|---|---|---|
| before | 261/300 | 51289 |
| after | 0/300 | 51692 (+0.79%) |

No regression on multiple-of-8 users: `benchmarks/xeno_rope_predict.c` gives the
same 56.28% (AR2) / 55.23% (rotation) ratios and memcmp OK before and after.

Applied in a separate worktree because `core/xeno_core.h` was held with
uncommitted changes by a parallel session on `main`.
