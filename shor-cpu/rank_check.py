# rank_check.py - verifies the exact Schmidt rank of the post-exponentiation
# state across the (phase | work) cut: state = (1/sqrt(M)) sum_x |x> |a^x mod N>.
# The reduced state on the work register is diagonal in the y = a^x basis with
# eigenvalue count(y)/M. Rank = number of distinct y = r exactly.
import math

def orbit(N, a):
    seen = {}
    x, y = 0, 1
    while y not in seen:
        seen[y] = x
        y = (y * a) % N
        x += 1
    return seen

def check(N, a):
    seen = orbit(N, a)
    r = len(seen)
    n = N.bit_length()
    M = 1 << (2 * n)
    J, c = divmod(M, r)
    counts = {y: (M - 1 - x0) // r + 1 for y, x0 in seen.items()}
    vals = sorted(set(counts.values()))
    nJp1 = sum(1 for v in counts.values() if v == J + 1)
    H = -sum((v / M) * math.log2(v / M) for v in counts.values())
    ok = all(v in (J, J + 1) for v in counts.values()) and nJp1 == c
    print(f"N={N:>8} a={a} r={r:>7} M=2^{2*n} J={J} c={c} "
          f"counts={vals} #(J+1)={nJp1} rank={len(counts)} "
          f"H={H:.9f} log2(r)={math.log2(r):.9f} {'OK' if ok else 'MISMATCH'}")

for N, a in [(15, 2), (21, 2), (33, 5), (55, 2), (77, 5), (1040399, 2)]:
    check(N, a)
