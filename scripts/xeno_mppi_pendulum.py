"""XENO-MPPI (paper: papers/XENO-MPPI.md) -- isometric advantage embedding + certified
BVH pruning, on a damped nonlinear pendulum. Verified against a brute-force weighted mean.

Embedding (paper §3.1): K_t = [x0_t, sqrt(2a(dJ_t + c))], query Q = [x_now, 0].
Then s_t = -b/2 ||Q-K_t||^2 = -b/2||x_now-x0_t||^2 - b a dJ_t  (the +c shift cancels in the
softmax). Pruning uses the isometric UB_ball,L2 bound with an e^-28 tail cutoff.

NumPy port at N=2^16 rollouts on CPU (paper: 2^20 in C/OpenMP). Same algebra, same bound.
Run: python scripts/xeno_mppi_pendulum.py
"""
import time
import numpy as np

RNG = np.random.default_rng(0)
G, L, ZETA = 9.81, 1.0, 0.2
H, DT = 10, 0.02
BETA, ALPHA, D_CUT, CHUNK = 180.0, 0.05, 28.0, 16


def f(x, u):
    th, om = x
    return np.array([om, -G / L * np.sin(th) - ZETA * om + u])


def rk4(x, u, dt=DT):
    k1 = f(x, u)
    k2 = f(x + dt / 2 * k1, u)
    k3 = f(x + dt / 2 * k2, u)
    k4 = f(x + dt * k3, u)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def cost(x, u=0.0):
    th, om = x
    return th * th + 0.1 * om * om + 0.01 * u * u


def build_library(n):
    x0 = np.stack([RNG.uniform(-np.pi, np.pi, n), RNG.uniform(-2, 2, n)], axis=1)
    u0 = RNG.uniform(-2, 2, n)
    xe = np.empty_like(x0)
    for i in range(n):
        x = x0[i]
        for _ in range(H):
            x = rk4(x, u0[i])
        xe[i] = x
    dJ = np.array([cost(xe[i]) - cost(x0[i]) + 0.01 * u0[i] ** 2 for i in range(n)])
    c = -dJ.min() + 1e-9
    K = np.concatenate([x0, np.sqrt(2 * ALPHA * (dJ + c))[:, None]], axis=1)   # isometric embedding
    return K, u0


def build_chunks(K):
    leaves = []

    def split(idx):
        if len(idx) <= CHUNK:
            leaves.append(idx)
            return
        sub = K[idx]
        ax = int(np.argmax(sub.std(axis=0)))
        med = np.median(sub[:, ax])
        left, right = idx[sub[:, ax] <= med], idx[sub[:, ax] > med]
        if len(left) == 0 or len(right) == 0:
            h = len(idx) // 2
            left, right = idx[:h], idx[h:]
        split(left)
        split(right)

    split(np.arange(len(K)))
    mus = np.array([K[i].mean(0) for i in leaves])
    radii = np.array([np.max(np.linalg.norm(K[i] - m, axis=1)) * (1 + 1e-6) for i, m in zip(leaves, mus)])
    return mus, radii, leaves


def control(x_now, K, u0, mus, radii, leaves):
    Q = np.array([x_now[0], x_now[1], 0.0])
    qn2 = float(Q @ Q)

    def ub(mu, R):
        dmin = max(0.0, np.sqrt(max(0.0, qn2 - 2 * float(Q @ mu) + float(mu @ mu))) - R)
        return -BETA / 2 * dmin * dmin

    ubs = np.array([ub(m, R) for m, R in zip(mus, radii)])
    best = np.argmax(ubs)
    st_best = -BETA / 2 * np.sum((Q - K[leaves[best]]) ** 2, axis=1)
    m_best = float(st_best.max())
    opened = ubs >= m_best - D_CUT
    wsum, usum = 0.0, 0.0
    for ci in np.nonzero(opened)[0]:
        idx = leaves[ci]
        st = -BETA / 2 * np.sum((Q - K[idx]) ** 2, axis=1)
        w = np.exp(st - m_best)
        wsum += w.sum()
        usum += float(w @ u0[idx])
    return usum / wsum, int(opened.sum()), len(leaves)


def brute_control(x_now, K, u0):
    Q = np.array([x_now[0], x_now[1], 0.0])
    st = -BETA / 2 * np.sum((Q - K) ** 2, axis=1)
    w = np.exp(st - st.max())
    return float(w @ u0 / w.sum())


if __name__ == "__main__":
    n = 2 ** 16
    t0 = time.perf_counter()
    K, u0 = build_library(n)
    mus, radii, leaves = build_chunks(K)
    print(f"N={n} rollouts, {len(leaves)} chunks, library {time.perf_counter()-t0:.1f}s")

    # exactness: pruned control vs brute force at several live states
    print(f"{'state':>18} {'u_pruned':>10} {'u_brute':>10} {'|err|':>9} {'open%':>7} {'ms':>6}")
    errs = []
    for th, om in [(2.35, -1.8), (1.0, 0.5), (0.2, -0.3), (3.0, 1.0)]:
        t1 = time.perf_counter()
        up, op, tot = control(np.array([th, om]), K, u0, mus, radii, leaves)
        ms = (time.perf_counter() - t1) * 1e3
        ub_ = brute_control(np.array([th, om]), K, u0)
        errs.append(abs(up - ub_))
        print(f"({th:5.2f},{om:5.2f})  {up:10.5f} {ub_:10.5f} {abs(up-ub_):9.1e} {100*op/tot:7.2f} {ms:6.1f}")

    # closed loop from the paper's initial state
    x = np.array([2.35, -1.8])
    traj = [x.copy()]
    t2 = time.perf_counter()
    for _ in range(50):
        u, _, _ = control(x, K, u0, mus, radii, leaves)
        x = rk4(x, u)
        traj.append(x.copy())
    ms_total = (time.perf_counter() - t2) * 1e3
    th = np.array([s[0] for s in traj])
    print(f"closed loop 50 steps: theta {traj[0][0]:+.3f} -> {traj[-1][0]:+.3f} rad "
          f"(min |theta| {np.abs(th).min():.4f}), {ms_total/50:.1f} ms/step")
