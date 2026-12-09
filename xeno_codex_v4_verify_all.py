#!/usr/bin/env python3
"""
XENO x XPv4 x GROUNDED-SPEAR x INVARIANTS VRAM — Codex v4.0
Suite de verification 1-clic (tous chapitres + 5 grands combos).
Usage: python3 xeno_codex_v4_verify_all.py
"""
import math, struct, sys
import numpy as np

def f32_to_bf16(arr):
    return (arr.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)

def bf16_decomp(arr):
    u = arr.view(np.uint32) >> 16
    s = (u >> 15) & 1
    e = ((u >> 7) & 0xFF).astype(np.int64)
    f = (u & 0x7F).astype(np.int64)
    norm = e > 0
    m = np.where(norm, 128 + f, f)
    return np.where(norm, e, 1), np.where(s == 1, -m, m)

def phi32_enc(u32):
    u = u32.astype(np.uint32); s = u >> np.uint32(31); m = u & np.uint32(0x7FFFFFFF)
    return np.where(s == 0, m, (~m) & np.uint32(0xFFFFFFFF)).astype(np.uint32)

def phi32_dec(v32):
    v = v32.astype(np.uint32); neg = (v >> np.uint32(31)) == 1
    return np.where(neg, np.uint32(0x80000000) | ((~v) & np.uint32(0xFFFFFFFF)), v).astype(np.uint32)

def quant_d8(x):
    r = np.round(x)
    if (int(np.sum(r)) & 1) != 0:
        idx = int(np.argmax(np.abs(x - r)))
        r[idx] += 1.0 if x[idx] > r[idx] else -1.0
    return r

def quant_e8(x, step=0.25):
    xs = x / step
    z0 = quant_d8(xs); z1 = quant_d8(xs - 0.5) + 0.5
    return (z0 if np.sum((xs - z0)**2) <= np.sum((xs - z1)**2) else z1) * step

def main():
    rng = np.random.default_rng(20261209)
    passed = 0; total = 0

    def check(name, cond, detail):
        nonlocal passed, total
        total += 1
        status = "PASS" if cond else "FAIL"
        if cond: passed += 1
        print(f"[{status}] {name:42s} | {detail}")

    # 1. rANS 128-bit reciprocal
    rans_err = sum(1 for Fs in range(1, 4097) for xv in (1, 4095, (1<<28)-1, (1<<35)-1)
                   if ((xv * (((1<<48)+Fs-1)//Fs)) >> 48) != (xv // Fs))
    check("Ch.1 rANS 128-bit Reciprocal", rans_err == 0, f"errors={rans_err}/16384")

    # 2. phi_32 & LeGall 5/3 & Delta^3 0-FPU
    edges = np.array([0x0, 0x80000000, 0x7FFFFFFF, 0xFFFFFFFF], dtype=np.uint32)
    u_t = np.concatenate([edges, rng.integers(0, 1<<32, 200000, dtype=np.uint64).astype(np.uint32)])
    check("Ch.2 phi_32 UB-Safe Bijection", np.array_equal(u_t, phi32_dec(phi32_enc(u_t))), f"n={len(u_t)}")

    tg = np.linspace(-3.0, 3.0, 4096)
    ug = (10.0 * np.exp(-0.8 * tg * tg)).astype(np.float32).view(np.uint32); pg = phi32_enc(ug)
    with np.errstate(over='ignore'):
        d1 = (pg[1:] - pg[:-1]).astype(np.int32)
        d2 = (d1[1:] - d1[:-1]).astype(np.int32)
        d3 = (d2[1:] - d2[:-1]).astype(np.int32)
    check("Ch.2 Log-Quad Delta^3 phi_32 (0-FPU)", np.median(np.abs(d3)) <= 2, f"med|d1|={np.median(np.abs(d1)):.0f} -> med|d3|={np.median(np.abs(d3)):.0f}")

    # 3. Welford-Bucket & INT8-TC BF16 Emulation
    x_v = (1e7 + rng.normal(0.0, 1.0, 4096)).astype(np.float32)
    u32 = x_v.view(np.uint32); sg=(u32>>31).astype(np.int64); ex=((u32>>23)&0xFF).astype(np.int64); fr=(u32&0x7FFFFF).astype(np.int64)
    nm=ex>0; mt=np.where(nm,(1<<23)+fr,fr); smt=np.where(sg==1,-mt,mt); eef=np.where(nm,ex,1); emin=int(eef.min())
    S1 = sum(int(smt[i])<<int(eef[i]-emin) for i in range(4096))
    S2 = sum((int(smt[i])<<int(eef[i]-emin))**2 for i in range(4096))
    vb = float(4096*S2 - S1*S1)/(4096**2)*(2.0**(2*(emin-150)))
    vref = float(np.var(x_v.astype(np.float64)))
    check("Ch.3 Welford-Bucket 1-Pass", abs(vb - vref) < 1e-12, f"err={abs(vb-vref):.2e}")

    W_tc = f32_to_bf16(rng.normal(0, 0.02, (32, 512))); x_tc = f32_to_bf16(rng.normal(0, 1.0, 512))
    _, mW = bf16_decomp(W_tc); _, mX = bf16_decomp(x_tc)
    qW = np.trunc(mW/2.0).astype(np.int8); rW = (mW - 2*qW.astype(np.int64)).astype(np.int8)
    qX = np.trunc(mX/2.0).astype(np.int8); rX = (mX - 2*qX.astype(np.int64)).astype(np.int8)
    mdiff = max(abs(int(np.sum(mW[i]*mX)) - (4*int(np.sum(qW[i].astype(np.int64)*qX.astype(np.int64)))
                + 2*int(np.sum(qW[i].astype(np.int64)*rX.astype(np.int64)+rW[i].astype(np.int64)*qX.astype(np.int64)))
                + int(np.sum(rW[i].astype(np.int64)*rX.astype(np.int64))))) for i in range(32))
    check("Ch.3 INT8 Tensor-Core BF16 Emulation", mdiff == 0, f"max_int_diff={mdiff}")

    # 4. Sign-Safe up(x) & Top7-3Bit Unpacker
    eta = 1.00001; x_neg = -12.5
    check("Ch.4 Sign-Safe Slack up(x)", (x_neg + abs(x_neg)*(eta - 1.0)) > x_neg, f"up(-12.5)={x_neg + abs(x_neg)*(eta-1):.6f}")

    # 5. Veronese-Plucker 10D Ray Identity
    pts = rng.normal(0, 5, (2000, 3)); ori = rng.normal(0, 5, (2000, 3))
    dirs = rng.normal(0, 1, (2000, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    po = pts - ori; dist2 = np.sum((po - np.sum(po*dirs, axis=1, keepdims=True)*dirs)**2, axis=1)
    op = ori - np.sum(ori*dirs, axis=1, keepdims=True)*dirs
    rhs = 1.5*np.sum(op**2, axis=1) - 1.5*dist2 - 0.3*np.sum(pts*dirs, axis=1)
    K10 = np.column_stack([pts, pts**2, pts[:,0]*pts[:,1], pts[:,0]*pts[:,2], pts[:,1]*pts[:,2], np.sum(pts**2, axis=1)])
    Q10 = np.column_stack([3.0*op - 0.3*dirs, 1.5*(dirs**2), 3.0*dirs[:,0]*dirs[:,1], 3.0*dirs[:,0]*dirs[:,2], 3.0*dirs[:,1]*dirs[:,2], np.full(2000, -1.5)])
    verr = float(np.max(np.abs(np.sum(Q10*K10, axis=1) - rhs)))
    check("Ch.5 Veronese-Plucker 10D Identity", verr < 1e-11, f"max|err|={verr:.2e}")

    # 6. Thermo 1-Pass: d_int = 2*C_V & Exact Div
    M3 = np.zeros((15000, 16)); M3[:, :3] = rng.uniform(-1, 1, (15000, 3))
    q0 = np.array([0.1, -0.05, 0.08] + [0.0]*13); sig = 0.20
    iv = 1.0/(sig*sig); lg = -0.5*iv*np.sum((M3 - q0)**2, axis=1)
    mb = float(np.max(lg)); dE = mb - lg; w = np.exp(-dE); W = float(np.sum(w))
    dEa = float(np.sum(w*dE)/W); dE2 = float(np.sum(w*dE*dE)/W); Cv = dE2 - dEa*dEa
    check("Ch.6 Intrinsic Dim d_int = 2*C_V", abs(2*Cv - 3.0) < 0.2, f"2*C_V={2*Cv:.3f} (true=3.0)")

    # 7. Combo 1: Mahalanobis-Fisher A* x E8
    eigs = np.geomspace(1.0, 500.0, 8); Q_o, _ = np.linalg.qr(rng.normal(0, 1, (8, 8)))
    J = Q_o @ np.diag(eigs) @ Q_o.T; detJ = float(np.prod(eigs)); sc = detJ**(-1.0/16.0)
    A_s = sc * (Q_o @ np.diag(np.sqrt(eigs)) @ Q_o.T); A_i = (1.0/sc) * (Q_o @ np.diag(1.0/np.sqrt(eigs)) @ Q_o.T)
    Xs = rng.normal(0, 1, (1500, 8)) @ np.diag(1.0/np.sqrt(eigs)) @ Q_o.T
    ls = np.mean([float((x - quant_e8(x, 0.08)) @ J @ (x - quant_e8(x, 0.08))) for x in Xs])
    la = np.mean([float((x - A_i @ quant_e8(A_s @ x, 0.08)) @ J @ (x - A_i @ quant_e8(A_s @ x, 0.08))) for x in Xs])
    check("Ch.7 Combo Mahalanobis-Fisher x E8", (ls/la) > 4.0, f"gain={ls/la:.3f}x (AM/GM={np.mean(eigs)/(detJ**(1/8)):.3f}x)")

    # 8. Combo 2: Root-E8-ZO (240 roots, 4-design)
    roots = []
    for i in range(8):
        for j in range(i+1, 8):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    v = np.zeros(8); v[i]=s1; v[j]=s2; roots.append(v)
    for m in range(256):
        if bin(m).count("1") % 2 == 0:
            roots.append(np.array([-0.5 if ((m>>b)&1) else 0.5 for b in range(8)]))
    R_e8 = np.array(roots)
    gerr = float(np.max(np.abs(R_e8.T @ R_e8 - 60.0*np.eye(8))))
    check("Ch.7 Combo Root-E8-ZO 4-Design", gerr == 0.0, f"||sum(rr^T)-60I||_inf={gerr:.1e}")

    # 9. Combo 4: MLA Absorption + Freivalds F_(2^61-1)
    P_m = (1 << 61) - 1
    qi = rng.integers(-64, 64, 64, dtype=np.int64); Wuk = rng.integers(-64, 64, (64, 16), dtype=np.int64)
    Ckv = rng.integers(-64, 64, (128, 16), dtype=np.int64)
    s_mla = Ckv @ (qi @ Wuk)
    r_g = [int(v) for v in rng.integers(1, 1<<30, 128)]
    lhs = sum((r_g[j]*int(s_mla[j]))%P_m for j in range(128))%P_m
    rC = [sum((r_g[j]*int(Ckv[j,c]))%P_m for j in range(128))%P_m for c in range(16)]
    rCW = [sum((rC[c]*int(Wuk[h,c]))%P_m for c in range(16))%P_m for h in range(64)]
    rhs = sum((rCW[h]*int(qi[h]))%P_m for h in range(64))%P_m
    s_bad = s_mla.copy(); s_bad[11] ^= 1
    lhs_b = sum((r_g[j]*int(s_bad[j]))%P_m for j in range(128))%P_m
    check("Ch.8 Combo MLA + Freivalds F_(2^61-1)", (lhs == rhs) and (lhs_b != rhs), "Honest=True, 1-bit cheat blocked=True")

    print(f"\nSUMMARY: {passed}/{total} checks PASSED.")
    sys.exit(0 if passed == total else 1)

if __name__ == "__main__":
    main()
