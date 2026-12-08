"""Check the two falsifiable claims of the XENO-PHOTON CODEX v6.0 ledger on real KV.

The ledger (XENO-PHOTON MASTER BENCHMARK LEDGER) is a monograph without code.
Two of its claims can be tested here without reproducing its machine:

  A. tail-softmax arithmetic: the zero-skip argument writes
     `256 * e^-21 < eps_FP32`. This is pure arithmetic, so it is either true or not.
  B. multi-agent non-collapse: a superpage holding ANOTHER agent's needle inflates
     the ball radius and saturates Top-k for everyone; `min(AABB, Ball)` is said to
     stay tight. We inject an orthogonal needle into one chunk of real post-RoPE
     Qwen keys and count opened chunks for box-only, ball-only and dual.

Every printed number is measured here. The exactness asserts can fail: top-k must
never be missed by an upper bound.

usage: python check_ledger_claims.py [layer] [n_queries] [k]
"""
import sys
import math
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 64
TOPK = int(sys.argv[3]) if len(sys.argv) > 3 else 8
CHUNK = int(sys.argv[4]) if len(sys.argv) > 4 else 16
rng = np.random.default_rng(0)

d = np.load(f"kv_layer{LAYER}.npz")
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, D = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv


def block_stats(X, size):
    n = (X.shape[0] + size - 1) // size
    L = np.empty((n, D)); U = np.empty((n, D)); mu = np.empty((n, D)); rad = np.empty(n)
    for b in range(n):
        seg = X[b * size:(b + 1) * size]
        L[b] = seg.min(0); U[b] = seg.max(0); mu[b] = seg.mean(0)
        rad[b] = np.sqrt(((seg - mu[b]) ** 2).sum(1).max()) * (1 + 1e-6)
    return L, U, mu, rad


def ubounds(Q, L, U, mu, rad):
    pos = Q >= 0
    box = np.where(pos, Q * U, Q * L).sum(1)
    ball = mu @ Q + np.linalg.norm(Q) * rad
    return box, ball, np.minimum(box, ball)


# ------------------------------------------------------------------ A. arithmetic
print("A. tail-softmax arithmetic (ledger: 256*e^-21 < eps_FP32)")
eps32 = 2.0 ** -23
tail = 256.0 * math.exp(-21.0)
print(f"   256*e^-21 = {tail:.6e}   eps_FP32 = {eps32:.6e}   ledger inequality holds: {tail < eps32}")
print(f"   CORRECTION: {tail:.3e} is {tail / eps32:.2f} x eps_FP32, i.e. not below it."

      if tail >= eps32 else "   ledger inequality is correct")
assert abs(tail - 1.941e-7) < 1e-9, "arithmetic mismatch"
assert tail > eps32, "expected the ledger inequality to be false"

# ------------------------------------------------------ B. multi-agent non-collapse
print(f"\nB. injected orthogonal needle, layer {LAYER}, chunk={CHUNK}, k={TOPK}")
qs = np.linspace(256, S - 1, NQ).astype(int)
for h in range(Hkv):
    hq = h * GROUP
    K = k[:, h, :]
    scale = np.linalg.norm(K, axis=1).mean()
    extra = {"box": [], "ball": [], "dual": []}   # chunks opened beyond the no-needle set
    slack = {"box": [], "ball": []}                # injected chunk UB - kth, in score units
    miss = {"box": 0, "ball": 0, "dual": 0}
    used = 0
    for i in qs:
        Q = q[i, hq, :]
        Kp = K[:i + 1]
        s = Kp @ Q
        kth = np.partition(s, -TOPK)[-TOPK]
        truth = set(np.where(s >= kth - 1e-9)[0] // CHUNK)

        L0, U0, mu0, r0 = block_stats(Kp, CHUNK)
        b0, l0, d0 = ubounds(Q, L0, U0, mu0, r0)
        base = {nm: set(np.where(ub >= kth - 1e-9)[0])
                for nm, ub in (("box", b0), ("ball", l0), ("dual", d0))}

        # needle orthogonal to Q, injected into one key of a non-top chunk
        u = rng.standard_normal(D)
        u -= (u @ Q) / (Q @ Q) * Q
        u /= np.linalg.norm(u)
        cand = [c for c in range(len(b0))
                if c not in truth and c not in base["box"] and c not in base["ball"] and c not in base["dual"]]
        if not cand:
            continue
        used += 1
        c = cand[rng.integers(len(cand))]
        Kp2 = Kp.copy()
        Kp2[c * CHUNK] += 5.0 * scale * u

        L, U, mu, rad = block_stats(Kp2, CHUNK)
        box, ball, dual = ubounds(Q, L, U, mu, rad)
        slack["box"].append(box[c] - kth)
        slack["ball"].append(ball[c] - kth)
        for nm, ub in (("box", box), ("ball", ball), ("dual", dual)):
            opened = set(np.where(ub >= kth - 1e-9)[0])
            extra[nm].append(len(opened - base[nm]))
            miss[nm] += len(truth - opened)
    if used == 0:
        print(f"   head {h}: every chunk is already open at this chunk size, nothing to inject")
        continue
    for nm in ("box", "ball", "dual"):
        print(f"   head {h} {nm:4s}: extra chunks opened by the needle {np.mean(extra[nm]):5.2f} "
              f"| top-k missed {miss[nm]}")
    print(f"   head {h} injected chunk slack over kth: box {np.mean(slack['box']):+.3f} "
          f"ball {np.mean(slack['ball']):+.3f}  (on {used} queries)")
    assert miss["dual"] == 0 and miss["box"] == 0 and miss["ball"] == 0, "upper bound missed top-k"

# ------------------------------------------------- C. crystallisation beta_c(N)
# The ledger calls beta_c(N) a law tied to the extreme-value scale sqrt(2 ln N).
# On real scores, find the smallest temperature beta where the top-1 softmax
# mass reaches 0.9, and see which scale its growth follows.
print('C. softmax crystallisation on real scores (top-1 mass = 0.9)')
qs_c = np.linspace(64, S - 1, min(NQ, 32)).astype(int)
betas = np.arange(0.1, 20.0, 0.1)
Ns = [128, 256, 512, 1024, 2048]
for h in range(Hkv):
    hq = h * GROUP
    K = k[:, h, :]
    row = []
    for N in Ns:
        bstars = []
        for i in qs_c:
            if i + 1 < N:
                continue
            Q = q[i, hq, :]
            s = K[:N] @ Q
            s = s - s.max()
            for b in betas:
                p = np.exp(b * s); p /= p.sum()
                if p.max() >= 0.9:
                    bstars.append(b); break
        row.append(np.mean(bstars) if bstars else np.nan)
    evt = np.sqrt(2 * np.log(Ns))
    print(f'   head {h}: ' + '  '.join(f'N={N}: b*={b:.2f} (b*/sqrt2lnN={b/e:.2f})' for N, b, e in zip(Ns, row, evt)))

