"""XENO-SCHRÖDINGER-FLOW (paper: papers/XENO-SCHRÖDINGER-FLOW.md) -- exact empirical
Tweedie denoiser D*, ln Z, Shannon entropy S and N_eff = e^S at scale, with the isometric
UB_ball,L2 bound pruning chunks. Verified against an FP64 brute-force oracle.

This is a NumPy reimplementation at a scale this CPU can run (N=2^18, D=16/64), not the
paper's 1M x 64 C/OpenMP build. Same algorithm, same certified bound.

Run: python scripts/xeno_schrodinger_flow.py
"""
import time
import numpy as np

RNG = np.random.default_rng(0)
D_CUT = 28.0          # e^-28 tail cutoff, same as the paper
CHUNK = 16


def toroidal_manifold(n, d, modes=16, radius=1.0, noise=0.01):
    """16 discrete modes on a circle (as in the paper) + small transverse noise."""
    theta = RNG.integers(0, modes, n) * (2 * np.pi / modes)
    X = np.zeros((n, d))
    X[:, 0] = radius * np.cos(theta) + RNG.normal(0, noise, n)
    X[:, 1] = radius * np.sin(theta) + RNG.normal(0, noise, n)
    X[:, 2:] = RNG.normal(0, noise, (n, d - 2))
    return X


def build_chunks(K):
    """Recursive median split along the widest coordinate into chunks of CHUNK points."""
    n = len(K)
    order = np.arange(n)
    leaves = []

    def split(idx):
        if len(idx) <= CHUNK:
            leaves.append(idx)
            return
        sub = K[idx]
        ax = int(np.argmax(sub.std(axis=0)))
        med = np.median(sub[:, ax])
        left = idx[sub[:, ax] <= med]
        right = idx[sub[:, ax] > med]
        if len(left) == 0 or len(right) == 0:       # degenerate split
            half = len(idx) // 2
            left, right = idx[:half], idx[half:]
        split(left)
        split(right)

    split(order)
    mus, radii, members = [], [], []
    for idx in leaves:
        pts = K[idx]
        mu = pts.mean(axis=0)
        R = np.max(np.linalg.norm(pts - mu, axis=1)) * (1 + 1e-6)
        mus.append(mu)
        radii.append(R)
        members.append(idx)
    return np.array(mus), np.array(radii), members


def exact_query(x, K, sigma, mus, radii, members):
    """Returns (D*, lnZ, S, Neff, chunks_opened) using the certified isometric bound."""
    beta = 1.0 / sigma ** 2
    qn2 = float(x @ x)
    # exact per-point log weights are only needed inside opened chunks
    def chunk_ub(mu, R):
        dmin = max(0.0, np.sqrt(max(0.0, qn2 - 2 * float(x @ mu) + float(mu @ mu))) - R)
        return -beta / 2 * dmin * dmin

    ubs = np.array([chunk_ub(mu, R) for mu, R in zip(mus, radii)])
    # pass 1: find m_best exactly from the best chunk candidate
    best = np.argmax(ubs)
    st_best = -beta / 2 * np.sum((x - K[members[best]]) ** 2, axis=1)
    m_best = float(st_best.max())

    opened = ubs >= m_best - D_CUT
    w_sum, dsum, eavg = 0.0, np.zeros_like(x), 0.0
    for ci in np.nonzero(opened)[0]:
        st = -beta / 2 * np.sum((x - K[members[ci]]) ** 2, axis=1)
        w = np.exp(st - m_best)
        w_sum += w.sum()
        dsum += w @ K[members[ci]]
        eavg += float((w * (m_best - st)).sum())
    D_star = dsum / w_sum
    lnZ = m_best + np.log(w_sum)
    S = np.log(w_sum) + eavg / w_sum
    return D_star, lnZ, S, float(np.exp(S)), int(opened.sum())


def brute(x, K, sigma):
    beta = 1.0 / sigma ** 2
    st = -beta / 2 * np.sum((x - K) ** 2, axis=1)
    m = st.max()
    w = np.exp(st - m)
    W = w.sum()
    D = (w @ K) / W
    S = np.log(W) + float((w * (m - st)).sum()) / W
    return D, m + np.log(W), S, float(np.exp(S))


def run(n, d):
    K = toroidal_manifold(n, d)
    mus, radii, members = build_chunks(K)
    x0 = RNG.normal(0, 1.0, d)
    print(f"N={n} D={d} chunks={len(members)}")
    print(f"{'sigma':>7} {'Neff':>10} {'brute Neff':>10} {'chunks%':>8} "
          f"{'D* err':>9} {'lnZ err':>9} {'S err':>9} {'ms':>7}")
    for sigma in (0.25, 0.12, 0.06, 0.035, 0.025):
        t0 = time.perf_counter()
        Dp, lnZp, Sp, Np, opened = exact_query(x0, K, sigma, mus, radii, members)
        ms = (time.perf_counter() - t0) * 1e3
        Db, lnZb, Sb, Nb = brute(x0, K, sigma)
        print(f"{sigma:7.3f} {Np:10.2f} {Nb:10.2f} {100*opened/len(members):8.2f} "
              f"{np.abs(Dp-Db).max():9.2e} {abs(lnZp-lnZb):9.2e} {abs(Sp-Sb):9.2e} {ms:7.1f}")


if __name__ == "__main__":
    run(2 ** 16, 16)
    run(2 ** 16, 64)
