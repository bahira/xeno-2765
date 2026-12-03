"""Unitary rational rotation for RoPE without libm (llm.asm-friendly).

P(i th) / P(-i th) with P(z) = 1 + z/2 + sum c_k z^k is unitary by construction:
cos + i sin = ((E^2 - v^2) + 2i E v) / (E^2 + v^2),  v = th O(t), t = th^2,
E(t) = 1 - c2 t + c4 t^2 - ..., O(t) = 1/2 - c3 t + c5 t^2 - ...
Only polynomials, multiplications and one division: no sin/cos, no libm.

The c_k are fitted here by Lawson-weighted least squares (minimax phase error on
[0, pi]); the paper bounds the phase-derivative objective for this family.
Fixed point is Q31 on int64, with th reduced mod 2pi and the polynomial
evaluated in u = t/pi^2 in [0,1] so magnitudes stay O(1).

Run: python usecases/rope_rational.py
"""
import math
import numpy as np
from scipy.optimize import least_squares

R = np.pi
TH = np.linspace(0, R, 2001)


def P(z, c):
    out = 1 + z / 2
    for k, ck in enumerate(c, start=2):
        out = out + ck * z ** k
    return out


def phase_err(c, th=TH):
    return 2 * np.angle(P(1j * th, c)) - th


def fit(m):
    c = np.array([1.0 / (2 ** k * math.factorial(k)) for k in range(2, m + 1)])
    w = np.ones_like(TH)
    for _ in range(80):  # Lawson: reweight toward the minimax solution
        r = least_squares(lambda x: w * phase_err(x), c, xtol=1e-15, ftol=1e-15)
        c = r.x
        err = np.abs(phase_err(c))
        w = w * (err + 1e-16) ** 0.5
        w /= w.mean()
    return c, np.abs(phase_err(c)).max()


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return u.view(np.float32).astype(np.float64)


def eval_q31(c, th, Q=31):
    one = 1 << Q
    mul = lambda a, b: (a * b) >> Q
    th = (th + R) % (2 * R) - R                       # angle reduction
    thQ = int(round(th * one))
    # u = th^2/pi^2 ; E(u) = sum (-1)^j c2j pi^2j u^j ; v(u) = th * sum (-1)^j c2j+1 pi^2j u^j
    m = len(c) + 1
    e = [1.0] + [((-1) ** j) * c[2 * j - 2] * R ** (2 * j) for j in range(1, m // 2 + 1)]
    o = [0.5] + [((-1) ** j) * c[2 * j - 1] * R ** (2 * j) for j in range(1, (m - 1) // 2 + 1)]
    eQ = [int(round(v * one)) for v in e]
    oQ = [int(round(v * one)) for v in o]
    u = (thQ * thQ) // int(round(R * R * one))        # u = th^2/pi^2 in Q31, [0,1]
    E, O = eQ[-1], oQ[-1]
    for v in reversed(eQ[:-1]):
        E = mul(E, u) + v
    for v in reversed(oQ[:-1]):
        O = mul(O, u) + v
    V = mul(thQ, O)
    re = mul(E, E) - mul(V, V)
    im = 2 * mul(E, V)
    den = mul(E, E) + mul(V, V)
    return re / den, im / den


def main():
    print(f"{'m':>2} {'phase err':>10} {'cos/sin err':>12} {'Q31 err':>10} {'BF16 tbl':>10} {'muls':>5}")
    cos_ex, sin_ex = np.cos(TH), np.sin(TH)
    tbl = np.abs(np.array([bf16(cos_ex) - cos_ex, bf16(sin_ex) - sin_ex])).max()
    for m in range(2, 9):
        c, pe = fit(m)
        z = 1j * TH
        rot = P(z, c) / P(-z, c)
        f64 = np.abs(np.array([rot.real - cos_ex, rot.imag - sin_ex])).max()
        q = np.array([eval_q31(c, th) for th in TH])
        q31 = np.abs(np.array([q[:, 0] - cos_ex, q[:, 1] - sin_ex])).max()
        muls = m + 4  # Horner E/O (m) + complex division
        print(f"{m:>2} {pe:>10.2e} {f64:>12.2e} {q31:>10.2e} {tbl:>10.2e} {muls:>5}")


if __name__ == "__main__":
    main()
