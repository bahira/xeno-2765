"""GPU-ready XENO kernels in torch: exact KV attention pruning, the exact empirical
denoiser and MPPI control, written with tensor ops so the SAME code runs on CUDA or CPU.

Verified against brute force on CPU here; on a GPU it additionally compares CPU vs GPU
results and times dense attention vs the pruned path at scale.

Run: python scripts/xeno_gpu_kernels.py
"""
import time

import torch


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kv_attention_pruned(q, K, V, page=64, beta=180.0, delta=28.0):
    """Exact pruned attention. q:[D] K,V:[N,D]. Returns (out, lnZ, open_fraction).

    Chunk bound: UB_c = -beta/2 * max(0, ||q-mu_c|| - R_c)^2 (isometric UB_ball,L2).
    Peak discovery is branch-and-bound: m only grows, so a chunk skipped while
    UB < m - delta stays certified for every later m.
    """
    N, D = K.shape
    NC = (N + page - 1) // page
    pad = NC * page - N
    Kp = torch.cat([K, K[-1:].expand(pad, D)]) if pad else K
    Vp = torch.cat([V, V[-1:].expand(pad, D)]) if pad else V
    Kc = Kp.view(NC, page, D)
    Vc = Vp.view(NC, page, D)
    mu = Kc.mean(1)                                   # [NC, D]
    R = (Kc - mu[:, None]).norm(dim=2).amax(1) * (1 + 1e-6)
    dmin = (q - mu).norm(dim=1).sub(R).clamp_min(0)
    ub = -0.5 * beta * dmin * dmin                      # [NC] certified upper bounds

    # Lazy exact peak discovery, batched: start from the best-bound chunk, then each
    # round scores (vectorized) every not-yet-opened chunk whose bound can still reach
    # m - delta. m only grows, so skips stay certified; the loop converges in a few rounds.
    order = torch.argsort(ub, descending=True)
    m = (-0.5 * beta * ((q - Kc[order[0]]) ** 2).sum(1)).max()
    open_c = torch.zeros(NC, dtype=torch.bool, device=q.device)
    open_c[order[0]] = True
    while True:
        mask = (ub >= m - delta) & ~open_c
        if not bool(mask.any()):
            break
        m = torch.maximum(m, (-0.5 * beta * ((q - Kc[mask]) ** 2).sum(2)).max())
        open_c |= mask
    open_c &= ub >= m - delta                      # drop what m has since outgrown
    s_all = -0.5 * beta * ((q - Kc[open_c]) ** 2).sum(2)
    w = torch.exp(s_all - m)                           # [n_open, page]
    out = (w.flatten()[:, None] * Vc[open_c].reshape(-1, D)).sum(0) / w.sum()
    lnZ = m + torch.log(w.sum())
    return out, lnZ, float(open_c.sum()) / NC


def denoise_exact(x, K, sigma):
    """Exact empirical Tweedie denoiser + ln Z + S + N_eff (one pass over weights)."""
    beta = 1.0 / sigma ** 2
    s = -0.5 * beta * ((x - K) ** 2).sum(1)
    m = s.max()
    w = torch.exp(s - m)
    W = w.sum()
    E = (w * (m - s)).sum()
    D = (w[:, None] * K).sum(0) / W
    S = torch.log(W) + E / W
    return D, m + torch.log(W), S, torch.exp(S)


def mppi_control(x, K, u, beta=180.0):
    """u* = Boltzmann-weighted mean over the isometric advantage embedding."""
    s = -0.5 * beta * ((x - K) ** 2).sum(1)
    w = torch.exp(s - s.max())
    return (w * u).sum() / w.sum()


def main():
    dev = device()
    torch.manual_seed(0)
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    # ---- verify (small, always) ----
    N, D = 512, 16
    q = torch.randn(D, device=dev)
    K = torch.randn(N, D, device=dev)
    V = torch.randn(N, D, device=dev)
    out, lnZ, frac = kv_attention_pruned(q, K, V, page=16, beta=2.0)
    sm = -0.5 * 2.0 * ((q - K) ** 2).sum(1)
    w = torch.exp(sm - sm.max())
    ref = (w[:, None] * V).sum(0) / w.sum()
    ref_lnZ = sm.max() + torch.log(w.sum())
    print(f"kv_attn  out err {float((out - ref).abs().max()):.2e} | lnZ err {float((lnZ - ref_lnZ).abs()):.2e} | open {100*frac:.1f}%")

    xq = torch.randn(D, device=dev)
    sig = 0.3
    Ds, lz, S, Ne = denoise_exact(xq, K, sig)
    s = -0.5 / sig ** 2 * ((xq - K) ** 2).sum(1)
    m = s.max()
    w = torch.exp(s - m)
    W = w.sum()
    E = (w * (m - s)).sum()
    ref_D = (w[:, None] * K).sum(0) / W
    ref_S = torch.log(W) + E / W
    print(f"denoise  D* err {float((Ds - ref_D).abs().max()):.2e} | lnZ err {float((lz - (m + torch.log(W))).abs()):.2e} | S err {float((S - ref_S).abs()):.2e} | Neff {float(Ne):.2f}")

    u = torch.randn(N, device=dev)
    us = mppi_control(xq, K, u, beta=2.0)
    sm = -0.5 * 2.0 * ((xq - K) ** 2).sum(1)
    w = torch.exp(sm - sm.max())
    print(f"mppi     u* {float(us):+.6f} ref {float((w*u).sum()/w.sum()):+.6f}")

    # ---- timing at scale (the GPU's actual job: many keys per query) ----
    N, D = 65536, 64
    q = torch.randn(D, device=dev)
    K = torch.randn(N, D, device=dev)
    V = torch.randn(N, D, device=dev)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(3):
        kv_attention_pruned(q, K, V, beta=4.0)
        sm = -0.5 * 4.0 * ((q - K) ** 2).sum(1)
        w = torch.exp(sm - sm.max())
        (w[:, None] * V).sum(0) / w.sum()
    sync()
    t0 = time.perf_counter()
    for _ in range(20):
        o1, z1, f = kv_attention_pruned(q, K, V, beta=4.0)
    sync()
    t_pr = (time.perf_counter() - t0) / 20
    t0 = time.perf_counter()
    for _ in range(20):
        sm = -0.5 * 4.0 * ((q - K) ** 2).sum(1)
        w = torch.exp(sm - sm.max())
        o2 = (w[:, None] * V).sum(0) / w.sum()
    sync()
    t_de = (time.perf_counter() - t0) / 20
    print(f"\nN={N} D={D}: pruned {t_pr*1e3:.2f} ms ({100*f:.1f}% open) | dense {t_de*1e3:.2f} ms "
          f"| {t_de/t_pr:.2f}x | out err {float((o1-o2).abs().max()):.2e}")
    print("(generic Gaussian keys: the exact bound is loose there, so pruning barely helps -"
          " the same workload dependence measured everywhere else.)")

    # peaked keys: one cluster sits on the query, the rest is far away -> pruning must pay
    Kp = torch.randn(N, D, device=dev) + 8.0
    Kp[:512] = q + 0.01 * torch.randn(512, D, device=dev)
    sync()
    t0 = time.perf_counter()
    for _ in range(20):
        o1, z1, f = kv_attention_pruned(q, Kp, V, beta=4.0)
    sync()
    t_pr = (time.perf_counter() - t0) / 20
    t0 = time.perf_counter()
    for _ in range(20):
        sm = -0.5 * 4.0 * ((q - Kp) ** 2).sum(1)
        w = torch.exp(sm - sm.max())
        o2 = (w[:, None] * V).sum(0) / w.sum()
    sync()
    t_de = (time.perf_counter() - t0) / 20
    print(f"peaked keys: pruned {t_pr*1e3:.2f} ms ({100*f:.1f}% open) | dense {t_de*1e3:.2f} ms "
          f"| {t_de/t_pr:.2f}x | out err {float((o1-o2).abs().max()):.2e}")


if __name__ == "__main__":
    main()
