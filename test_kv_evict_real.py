"""Feature #7 premise on real KV keys: is per-token max exponent a good proxy
for key norm (the thing a query actually attends to)?  Also compares FIFO vs
ExpNorm recall of the top-norm tokens at a 25% budget."""
import numpy as np
from scipy.stats import spearmanr

for layer in (0, 12, 23):
    k = np.load(f"real-kv-validation/kv_layer{layer}.npz")["k"].astype(np.float32)  # (2048, 2, 64)
    T = k.shape[0]
    flat = k.reshape(T, -1)
    norm = (flat.astype(np.float64) ** 2).sum(1)
    emax = ((flat.view(np.uint32) >> 23) & 0xFF).max(1)   # BF16 exponent field, max per token

    rho, _ = spearmanr(emax, norm)

    imp = set(np.argsort(norm)[-int(0.10 * T):])            # top 10% by true norm
    B = int(0.25 * T)
    fifo = set(range(T - B, T))
    recent, rest = T - B // 2, np.arange(T - B // 2)
    thr = np.sort(emax[rest])[::-1][B // 2 - 1]             # top half by exponent
    expn = set(range(recent, T)) | set(rest[emax[rest] >= thr])

    print(f"layer {layer:2d}: spearman(max_exp, ||k||^2)={rho:+.3f}  "
          f"FIFO recall {len(imp & fifo)}/{len(imp)}  ExpNorm recall {len(imp & expn)}/{len(imp)}")
