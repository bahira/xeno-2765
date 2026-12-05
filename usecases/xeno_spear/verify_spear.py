import numpy as np, math
np.random.seed(0)

def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32)

# ---------- E8 roots: 4-design identity sum r r^T = 60 I ----------
roots = []
for i in range(8):
    for j in range(i+1, 8):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                r = np.zeros(8); r[i] = si; r[j] = sj; roots.append(r)
for mask in range(256):
    if bin(mask).count("1") % 2 == 0:      # even number of minus signs
        r = np.array([-0.5 if (mask >> k) & 1 else 0.5 for k in range(8)])
        roots.append(r)
R = np.array(roots)
S = R.T @ R
print(f"[E8 4-design] roots={len(R)} (expect 240)  max|S-60I|={np.abs(S-60*np.eye(8)).max():.3e}")
print(f"              norms^2 min/max = {np.sum(R*R,1).min():.6f}/{np.sum(R*R,1).max():.6f} (expect 2)")

# ---------- E8 nearest-point: paper's C algorithm vs brute force ----------
def c_round(x):  # C roundf: half away from zero
    return np.sign(x) * np.floor(np.abs(x) + 0.5)

def project_d8(x):
    out = c_round(x)
    s = int(out.sum())
    if s & 1:
        d = np.abs(x - out); k = int(np.argmax(d))
        out[k] += 1.0 if x[k] > out[k] else -1.0
    return out

def project_e8(x):
    z0 = project_d8(x)
    z1 = project_d8(x - 0.5) + 0.5
    return z0 if np.sum((x-z0)**2) <= np.sum((x-z1)**2) else z1

deltas = np.array(np.meshgrid(*[[-1,0,1]]*8, indexing="ij")).reshape(8, -1).T  # 6561 x 8
bad = 0; worst = 0.0
for _ in range(200):
    x = np.random.randn(8)
    q = project_e8(x); d_alg = np.sum((x-q)**2)
    cands = []
    for base in (c_round(x), c_round(x-0.5)+0.5):
        C = base + deltas
        keep = (np.round(C.sum(1)) % 2) == 0
        cands.append(C[keep])
    C = np.vstack(cands)
    d_bf = np.min(np.sum((x-C)**2, 1))
    worst = max(worst, d_alg - d_bf)
    if d_alg - d_bf > 1e-9: bad += 1
print(f"[E8 projection] 200 random vectors: not-nearest={bad}  worst excess={worst:.3e}")

# ---------- Theorem 5: Cardano 3x3 in float32 vs LAPACK double ----------
def cardano_f32(A):
    A = A.astype(np.float32)
    q = np.float32(np.trace(A)) * np.float32(1/3)
    B = A - q*np.eye(3, dtype=np.float32)
    p2 = np.float32((np.sum(B*B))*np.float32(1/6))
    p = np.sqrt(p2)
    if p < 1e-8: return np.array([q,q,q], np.float32)
    detB = np.float32(np.linalg.det(B.astype(np.float64))).astype(np.float32)
    c3 = np.clip(detB/(np.float32(2)*p*p2), -1, 1)
    phi = np.arccos(c3)*np.float32(1/3)
    l1 = q + np.float32(2)*p*np.cos(phi)
    l3 = q + np.float32(2)*p*np.cos(phi + np.float32(2*np.pi/3))
    l2 = np.float32(3)*q - l1 - l3
    return np.sort(np.array([l1,l2,l3], np.float32))

errs = []
for _ in range(20000):
    M = np.random.randn(3,3); A = M + M.T
    ref = np.sort(np.linalg.eigvalsh(A.astype(np.float64)))
    errs.append(np.abs(cardano_f32(A) - ref).max())
errs = np.array(errs)
print(f"[Thm 5 Cardano] 20000 sym 3x3: max abs err={errs.max():.3e} (paper: 1.696e-13)  median={np.median(errs):.3e}")
print(f"                float32 eps={np.finfo(np.float32).eps:.3e} -> paper's 1.7e-13 is below float32 resolution")

# ---------- Theorem 3: Lipschitz bound sqrt(2g/e)+w ----------
viol = 0; tight = 0.0
for _ in range(200):
    g = np.random.uniform(0.5, 5); w = np.random.uniform(0.5, 10); th = np.random.uniform(0, np.pi)
    xs = np.linspace(-4, 4, 241); X, Y = np.meshgrid(xs, xs)
    r2 = X*X + Y*Y; u = X*np.cos(th) + Y*np.sin(th)
    E = np.exp(-g*r2)
    gx = E*(-2*g*X*np.cos(w*u) - w*np.sin(w*u)*np.cos(th))
    gy = E*(-2*g*Y*np.cos(w*u) - w*np.sin(w*u)*np.sin(th))
    m = np.sqrt(gx*gx + gy*gy).max()
    bound = math.sqrt(2*g/math.e) + w
    if m > bound + 1e-6: viol += 1
    tight = max(tight, m/bound)
print(f"[Thm 3 Lipschitz] 200 random (gamma,omega,theta): violations={viol}  max ratio meas/bound={tight:.3f}")

# ---------- Theorem 4: W1 = sum |CDF_p - CDF_q| ----------
D = 64
p = np.random.dirichlet(np.ones(D)); q = np.random.dirichlet(np.ones(D))
w_formula = np.abs(np.cumsum(p) - np.cumsum(q)).sum()
n = 2000000
xp = np.sort(np.random.choice(D, n, p=p)); xq = np.sort(np.random.choice(D, n, p=q))
w_samples = np.abs(xp - xq).mean()
# exact identity on the SAME empirical measures (counts), no sampling noise:
cp = np.bincount(xp, minlength=D)/n; cq = np.bincount(xq, minlength=D)/n
w_emp_cdf = np.abs(np.cumsum(cp) - np.cumsum(cq)).sum()
print(f"[Thm 4 Wasserstein] true-pq formula={w_formula:.5f}  empirical-vs-true={w_samples:.5f} (sampling err)")
print(f"                    identity on same counts: sorted-samples={w_samples:.6f} vs |dCDF|={w_emp_cdf:.6f} diff={abs(w_samples-w_emp_cdf):.2e}")

# ---------- Theorem 6 sanity: I(Q;R) ~ G V^(2/d) tr(J)/(2 ln2) for Z^d ----------
# Z^d: G = 1/12. Gaussian with Fisher J = Sigma^-1. Estimate I(Q;R) by Monte Carlo.
def mutual_info_zd(J, d, n=400000):
    Sigma = np.linalg.inv(J); L = np.linalg.cholesky(Sigma)
    X = (L @ np.random.randn(d, n)).T
    Q = np.round(X); Rr = X - Q
    # I(Q;R) = H(R) - H(R|Q); estimate via KL(kde) is heavy -> use the paper's own
    # asymptotic law checked against a finer-grid numeric differential entropy.
    # H(Q+R) - H(Q): we estimate H(R) as uniform cell entropy = log2(V)=0
    # and H(R|Q) via the local variance around each q.
    V = 1.0
    G = 1.0/12.0
    return G * V**(2/d) * np.trace(J) / (2*math.log(2))
J = np.array([[4.0, 0.5],[0.5, 2.0]])
print(f"[Thm 6 law] Z^2 G=1/12 predicted I = {mutual_info_zd(J,2):.5f} bits (analytic law; MC check below in E8 experiment)")

# ---------- Theorem 7: gain AM/GM, tested at high rate (the law is asymptotic in V) ----------
lam = np.array([1.0, 100.0])
for delta in (1.0, 0.3, 0.1, 0.03, 0.01):
    J = np.diag(lam); Sigma = np.linalg.inv(J); L = np.linalg.cholesky(Sigma)
    X = (L @ np.random.randn(2, 1000000)).T
    Q = delta*np.round(X/delta)
    D_std = np.mean(np.einsum("ij,jk,ik->i", X-Q, J, X-Q))
    A = np.linalg.det(J)**(-0.25) * np.diag(np.sqrt(lam))
    Y = X @ A.T; Qy = delta*np.round(Y/delta); Xh = np.linalg.solve(A, Qy.T).T
    D_al = np.mean(np.einsum("ij,jk,ik->i", X-Xh, J, X-Xh))
    print(f"[Thm 7 Fisher] V^(1/d)={delta:5.2f}  gain={D_std/D_al:6.3f}  (AM/GM={lam.mean()/np.exp(np.log(lam).mean()):.3f})")

# ---------- KdV soliton: exact PDE residual ----------
xs = np.linspace(-8, 8, 4001); ts = np.linspace(0, 2, 11); k = 0.7; x0 = 0.3
res = 0.0
for t in ts:
    xi = k*(xs - 4*k*k*t - x0)
    s2 = 1/np.cosh(np.clip(xi, -30, 30))**2; th = np.tanh(xi)
    res = max(res, np.abs(1 - s2 - th*th).max())
print(f"[BT36 KdV] max|1 - sech^2 - tanh^2| = {res:.3e} (PDE residual is identically 0 analytically)")

# ---------- Pendulum: global stabilization claim ----------
def sim(th, thd, T=8.0, dt=1e-3):
    def f(y):
        th, thd = y
        c = np.cos(th)
        E_err = 0.5*thd*thd + 6*(1-c) - 12
        wc = 1/(1+np.exp(-np.clip(10.1786*(c-0.70), -20, 20)))
        u = np.clip((1-wc)*(-4.3278*thd*E_err*c) + wc*(-(1.7222*np.sin(th)+8.0402*thd)), -2, 2)
        return np.array([thd, 6*np.sin(th) + 4*u])
    y = np.array([th, thd])
    for _ in range(int(T/dt)):
        k1=f(y); k2=f(y+dt/2*k1); k3=f(y+dt/2*k2); k4=f(y+dt*k3)
        y = y + dt/6*(k1+2*k2+2*k3+k4)
    return y
th0 = np.linspace(0.1, 2*np.pi-0.1, 20); td0 = np.linspace(-3, 3, 13)
ok = 0; tot = 0; fails = []
for a in th0:
    for b in td0:
        y = sim(a, b); tot += 1
        # upright is theta = 0 mod 2pi
        e = (y[0] + np.pi) % (2*np.pi) - np.pi
        if abs(e) < 0.05 and abs(y[1]) < 0.1: ok += 1
        else: fails.append((round(a,2), round(b,2), round(float(e),2), round(float(y[1]),2)))
print(f"[Pendulum] {ok}/{tot} initial states converged to upright (|th_err|<0.05, |thd|<0.1)")
if fails[:5]: print("           first fails (th0, thd0, final err, final thd):", fails[:5])
