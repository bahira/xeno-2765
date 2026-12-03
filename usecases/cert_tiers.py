"""Certified tier selection for truncated BF16 weights (Proof Elasticity x XENO tiers).

Each class weight vector is decoded mantissa plane by mantissa plane. A class is
certified at tier k when, for every competitor j, the truncated margin minus the
exact worst-case truncation error still forces the BF16 model's argmax:

    L_aj - E_aj > 0  (j < a, strict so the lower index cannot tie)
    L_aj - E_aj >= 0 (j > a, a tie keeps a by lowest-index breaking)

E_aj = sum_i (eps_a,i + eps_j,i) |x_i|; eps is the exact bound of the dropped
mantissa bits of that weight (exponent is known from the top plane). Margins are
float, so the paper's integer tau=1 condition is replaced by strict/non-strict.
Every certified decision must equal the dense argmax.

Strategies: uniform (all classes at one tier), all (raise the candidate and every
failing competitor), pair (raise only the worst pair) and smart (raise the class
whose next plane cuts the most error against the failing competitors).

Run: python usecases/cert_tiers.py
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

TIERS = 7  # mantissa bits kept at the finest tier


def to_bf16_bits(w):
    u = np.asarray(w, np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = (u + (0x7FFF + lsb)) >> 16
    return u.astype(np.uint16)


def trunc_bits(bits, k):
    keep = np.uint16((0xFFFF << (TIERS - k)) & 0xFFFF) if k < TIERS else np.uint16(0xFFFF)
    return bits & keep


def bits_to_float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def err_bound(bits, k):
    """Exact worst-case error of dropping the low (7-k) mantissa bits."""
    if k >= TIERS:
        return np.zeros(bits.shape)
    exp = ((bits >> 7) & 0xFF).astype(np.int32)
    e = np.maximum(exp, 1)  # subnormals: ulp = 2^-133, not 2^-134
    m = (1 << (TIERS - k)) - 1
    return np.ldexp(float(m), e - 127 - TIERS)


class Layer:
    def __init__(self, W, b):
        Wb = to_bf16_bits(W)
        self.b = np.asarray(b, np.float64)
        self.K = W.shape[0]
        self.Wt3 = np.stack([[bits_to_float(trunc_bits(Wb[c], k)) for k in range(TIERS + 1)]
                            for c in range(self.K)])
        self.Et3 = np.stack([[err_bound(trunc_bits(Wb[c], k), k) for k in range(TIERS + 1)]
                            for c in range(self.K)])
        self.Wf = self.Wt3[:, TIERS]
        self.idx = np.arange(self.K)

    def dense(self, x):
        return int(np.argmax(self.Wf @ x + self.b))

    def status(self, x, tiers, ax):
        margins = self.Wt3[self.idx, tiers] @ x + self.b
        a = int(np.argmax(margins))
        E = (self.Et3[self.idx, tiers] + self.Et3[a, tiers[a]]) @ ax
        slack = margins[a] - margins - E
        slack[a] = np.inf
        viol = np.where(self.idx < a, slack <= 0, slack < 0)
        viol[a] = False
        return a, slack, viol

    def solve_exc(self, x):
        """Per-weight exceptions: keep planes, but decode single weights to full precision.

        The v7 container already stores a per-block exception list, so raising one
        weight costs (TIERS - tier) bits instead of a whole plane (d bits). Greedy:
        on the worst failing pair, decode the weight that removes the most error.
        Returns (equivalent planes, exception count, decision).
        """
        dense = self.dense(x)
        ax = np.abs(x)
        d = ax.size
        tiers = np.zeros(self.K, int)
        exc = np.zeros((self.K, d), bool)
        for _ in range(4 * self.K * d):
            Wc = np.where(exc, self.Wf, self.Wt3[self.idx, tiers])
            Ec = np.where(exc, 0.0, self.Et3[self.idx, tiers])
            margins = Wc @ x + self.b
            a = int(np.argmax(margins))
            ea = Ec @ ax
            slack = margins[a] - margins - (ea + ea[a])
            slack[a] = np.inf
            viol = np.where(self.idx < a, slack <= 0, slack < 0)
            viol[a] = False
            if not viol.any():
                assert a == dense
                bits = float((tiers * d).sum() + (exc.sum(1) * (TIERS - tiers)).sum())
                return bits / d, int(exc.sum()), a
            j = int(np.argmin(slack))
            contrib = (Ec[a] + Ec[j]) * ax
            i = int(np.argmax(contrib))
            if contrib[i] > 0:
                if Ec[a, i] >= Ec[j, i]:
                    exc[a, i] = True
                else:
                    exc[j, i] = True
            else:  # no error left to remove: raise planes
                for c in (a, j):
                    tiers[c] = min(tiers[c] + 1, TIERS)
        raise RuntimeError("solve_exc did not converge")

    def solve(self, x, strategy):
        dense = self.dense(x)
        ax = np.abs(x)
        tiers = np.zeros(self.K, int)
        while True:
            a, slack, viol = self.status(x, tiers, ax)
            if not viol.any():
                assert a == dense
                return int(tiers.sum()), tiers.copy(), a
            failing = np.flatnonzero(viol)
            if strategy == "uniform":
                tiers[:] = min(tiers.max() + 1, TIERS)
            elif strategy == "all":
                for c in np.append(failing, a):
                    tiers[c] = min(tiers[c] + 1, TIERS)
            elif strategy == "pair":
                for c in (a, int(np.argmin(slack))):
                    tiers[c] = min(tiers[c] + 1, TIERS)
            elif strategy == "pairgreedy":
                j = int(np.argmin(slack))
                best, best_s = None, -np.inf
                for cs in ((a,), (j,), (a, j)):
                    if all(tiers[c] >= TIERS for c in cs):
                        continue
                    t2 = tiers.copy()
                    for c in cs:
                        t2[c] = min(t2[c] + 1, TIERS)
                    _, sl2, v2 = self.status(x, t2, ax)
                    sc = sl2[v2].min() if v2.any() else np.inf
                    if sc > best_s:
                        best_s, best = sc, t2
                if best is not None:
                    tiers = best
            elif strategy == "smart":
                nt = np.minimum(tiers + 1, TIERS)
                dE = (self.Et3[self.idx, nt] - self.Et3[self.idx, tiers]) @ ax
                score = np.where(self.idx == a, dE * len(failing), dE)
                cand = tiers < TIERS
                score[~cand] = -np.inf
                tiers[int(np.argmax(score))] = min(tiers[int(np.argmax(score))] + 1, TIERS)
            else:
                raise ValueError(strategy)


def run(name, X, W, b, strategies=("uniform", "all", "pair", "pairgreedy", "smart")):
    L = Layer(W, b)
    dense = np.array([L.dense(x) for x in X])
    print(f"\n== {name}: K={W.shape[0]} d={X.shape[1]} n={len(X)} ==")
    rates = []
    for k in range(TIERS + 1):
        ok = 0
        for i, x in enumerate(X):
            a, slack, viol = L.status(x, np.full(L.K, k), np.abs(x))
            if not viol.any():
                assert a == dense[i]
                ok += 1
        rates.append(ok / len(X))
    print("certified at uniform tier k=0..7: " + " ".join(f"{r*100:5.1f}%" for r in rates))
    full = TIERS * L.K
    for s in strategies:
        planes, mism, tier_mean = [], 0, np.zeros(L.K)
        for i, x in enumerate(X):
            p, t, a = L.solve(x, s)
            planes.append(p)
            tier_mean += t
            mism += int(a != dense[i])
        print(f"{s:8s} mantissa planes {np.mean(planes):6.2f} / {full}  "
              f"({100*np.mean(planes)/full:5.1f}% of full)  mismatches {mism}  "
              f"mean tier/class {tier_mean.sum()/len(X)/L.K:.2f}")
    planes, excs, mism = [], [], 0
    for i, x in enumerate(X):
        p, e, a = L.solve_exc(x)
        planes.append(p)
        excs.append(e)
        mism += int(a != dense[i])
    print(f"{'exc':8s} mantissa planes {np.mean(planes):6.2f} / {full}  "
          f"({100*np.mean(planes)/full:5.1f}% of full)  mismatches {mism}  "
          f"mean exceptions {np.mean(excs):.1f}")


def main():
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.35, stratify=y, random_state=42)
    clf = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr, ytr)
    run("digits logistic", Xte.astype(np.float64), clf.coef_, clf.intercept_)
    print("dense test accuracy", clf.score(Xte, yte))

    rng = np.random.default_rng(7)
    for tag, scale in (("sparse", 80.0), ("diffuse", 1.0)):
        K, d, n = 8, 256, 100
        W = rng.normal(0, 1, (K, d)) * scale
        W[:, 16:] *= 0.02 if tag == "sparse" else 1.0
        b = rng.normal(0, 1, K)
        X = (rng.random((n, d)) > 0.5).astype(np.float64)
        run(f"synthetic {tag}", X, W, b)


if __name__ == "__main__":
    main()
