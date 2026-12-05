import numpy as np, subprocess, os, zlib, json
np.random.seed(1)
T = os.environ["TEMP"]; XENO = os.path.join(os.getcwd(), "bin", "xeno.exe"); N = 262144
def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32); u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32)
w = bf16(np.random.randn(N).astype(np.float32) * np.float32(0.02))
def c_round(x): return np.sign(x) * np.floor(np.abs(x) + 0.5)
def pd8(X):
    out = c_round(X); odd = (out.sum(1).astype(np.int64) & 1).astype(bool)
    k = np.abs(X - out).argmax(1); idx = np.where(odd)[0]
    if len(idx):
        out[idx, k[idx]] += np.where(X[idx, k[idx]] > out[idx, k[idx]], 1.0, -1.0)
    return out
def pe8(X):
    z0 = pd8(X); z1 = pd8(X - 0.5) + 0.5
    return np.where((((X-z0)**2).sum(1) <= ((X-z1)**2).sum(1))[:, None], z0, z1)
def ent_bits(a):
    a = np.ravel(a).astype("<i2").view(np.uint8); cnt = np.bincount(a, minlength=256).astype(float); p = cnt/cnt.sum()
    return -(p[p > 0]*np.log2(p[p > 0])).sum()
var = float(np.var(w)); W8 = w.reshape(-1, 8); rows = []
for k in (5, 6, 7, 8, 9, 10):
    d = 2.0 ** -k
    qe = pe8(W8/d); qs = c_round(w/d)
    mse_e = float(np.mean((w - qe.reshape(-1)*d)**2)); mse_s = float(np.mean((w - qs*d)**2))
    be = len(zlib.compress(qe.astype("<i2").tobytes(), 9))*8/N
    bs = len(zlib.compress(qs.astype("<i2").tobytes(), 9))*8/N
    he = ent_bits(qe); hs = ent_bits(qs)
    rows.append((k, np.sqrt(mse_e), np.sqrt(mse_s), be, bs, he, hs))
    print(f"d=2^-{k:<2d} RMSE e8={np.sqrt(mse_e):.5f} sc={np.sqrt(mse_s):.5f} "
          f"[{20*np.log10(np.sqrt(mse_s)/np.sqrt(mse_e)):.2f} dB] | zlib bits e8={be:6.3f} sc={bs:6.3f} "
          f"| H0 e8={he:6.3f} sc={hs:6.3f}")
print("theory: E8 over Z8 granular gain = 10log10((1/12)/0.0717) = %.2f dB" % (10*np.log10((1/12)/0.0717)))
# matched-distortion bit rate by log-log interpolation of zlib bits vs RMSE
def interp(R, rm):
    k, re, rs, be, bs, he, hs = sorted(R, key=lambda r: r[1])
    xs = np.log([r[1] for r in k]); ys = [r[3] for r in k]
    return np.interp(np.log(rm), xs, ys)
print("\nmatched-distortion (zlib bits needed at a common RMSE):")
def interp(R, rm, col):
    R = sorted(R, key=lambda r: r[1])
    xs = np.log([r[1] for r in R])
    return np.interp(np.log(rm), xs, [r[col] for r in R])
for target in (0.004, 0.002, 0.001, 0.0005):
    e = interp(rows, target, 3); s = interp(rows, target, 4)
    print(f"  RMSE={target:.4f}: E8={e:6.3f} bits  scalar={s:6.3f} bits  gain={s-e:+.3f}")
