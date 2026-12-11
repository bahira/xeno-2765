"""Push Plato vocab alignment (grounded in papers/XPv4.md): compare plain Procrustes vs
centered / l2-normalized / whitened (Mahalanobis-Fisher) / PCA-256 variants.
Measured (Qwen pair, 256 held-out): plain 48.44%, l2-norm 48.83%; centered/whitened/PCA-256
give 0% but against an uncentered DB (metric mismatch, not necessarily worse alignment).
"""
"""Push Plato vocab alignment further, grounded in papers/XPv4.md: compare plain Procrustes to
centered / normalized / whitened (Mahalanobis-Fisher) / PCA-256 variants on cross-tokenizer
top-1 retrieval. Runs on CPU."""
import os, numpy as np, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer, AutoModelForCausalLM

A_ID = "Qwen/Qwen2.5-0.5B-Instruct"; B_ID = "Qwen/Qwen2-0.5B-Instruct"
tA = AutoTokenizer.from_pretrained(A_ID, local_files_only=True)
tB = AutoTokenizer.from_pretrained(B_ID, local_files_only=True)
vA, vB = tA.get_vocab(), tB.get_vocab()
shared = sorted(set(vA) & set(vB))
mA = AutoModelForCausalLM.from_pretrained(A_ID, dtype=torch.float16, local_files_only=True)
mB = AutoModelForCausalLM.from_pretrained(B_ID, dtype=torch.float16, local_files_only=True)
EA = mA.get_input_embeddings().weight.detach().float().numpy()
EB = mB.get_input_embeddings().weight.detach().float().numpy()
del mA, mB

ia = np.array([vA[s] for s in shared]); ib = np.array([vB[s] for s in shared])
X = EA[ia].astype(np.float64); Y = EB[ib].astype(np.float64)
rng = np.random.default_rng(0); perm = rng.permutation(len(shared))
ntr = int(0.8 * len(shared)); tr, te = perm[:ntr], perm[ntr:]
DB = EB.astype(np.float32)
n_eval = min(256, len(te))

def procrustes(X, Y):
    M = Y.T @ X; U, S, Vt = np.linalg.svd(M); R = Vt.T @ U.T
    s = float(S.sum() / (X * X).sum()); return R, s

def retrieval(predict):
    corr = 0
    for i in range(n_eval):
        q = predict(X[te[i]]).astype(np.float32)
        if int((DB @ q).argmax()) == int(ib[te[i]]): corr += 1
    return corr / n_eval

# 1. plain
R, s = procrustes(X[tr], Y[tr])
r_plain = retrieval(lambda x: s * (x @ R))

# 2. centered
mx, my = X[tr].mean(0), Y[tr].mean(0)
Rc, sc = procrustes(X[tr] - mx, Y[tr] - my)
r_center = retrieval(lambda x: sc * ((x - mx) @ Rc) + my)

# 3. L2-normalized rows then Procrustes
def l2(M): return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
Rn, sn = procrustes(l2(X[tr]), l2(Y[tr]))
r_norm = retrieval(lambda x: sn * (l2(x[None])[0] @ Rn))

# 4. whitened (Mahalanobis-Fisher): ZCA of X and Y, Procrustes in whitened space, map back
def zca(M):
    C = np.cov(M, rowvar=False) + 1e-3 * np.eye(M.shape[1])
    w, V = np.linalg.eigh(C); return V @ np.diag(1.0 / np.sqrt(w)) @ V.T, V @ np.diag(np.sqrt(w)) @ V.T
Wx, Wx_inv = zca(X[tr]); Wy, Wy_inv = zca(Y[tr])
Xw, Yw = (X[tr] - mx) @ Wx, (Y[tr] - my) @ Wy
Rw, sw = procrustes(Xw, Yw)
r_white = retrieval(lambda x: sw * (((x - mx) @ Wx) @ Rw) @ Wy_inv + my)

# 5. PCA-256 then Procrustes in that subspace, map back
mu = X[tr].mean(0)
U, S, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
P = Vt[:256].T                                   # [d,256] projection
Xp = (X[tr] - mu) @ P; Yp = (Y[tr] - my) @ P
Rp, sp = procrustes(Xp, Yp)
r_pca = retrieval(lambda x: sp * (((x - mu) @ P) @ Rp) @ P.T + my)

print(f"tokens partagÃ©s={len(shared)} | Ã©val={n_eval} requÃªtes tenues Ã  l'Ã©cart | d={X.shape[1]}")
for name, val in [("plain", r_plain), ("centered", r_center), ("l2-norm", r_norm), ("whitened (Fisher)", r_white), ("PCA-256", r_pca)]:
    print(f"  {name:18s} top-1 = {100*val:5.2f}%")

