"""Fair re-eval of Plato vocab alignment variants.

Protocol fix: the aligned prediction p lives in B's embedding space, so the retrieval
base is always B's RAW embedding matrix EB (that is what the model actually uses).
Ranking by raw dot product and by cosine are both reported, for every variant.
Small models (distilgpt2 + opt-125m, GPT-2 tokenizer, d=768) for speed.

Run: HF_HUB_OFFLINE=1 python scripts/plato_fair_variants.py
"""
import os
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer, AutoModelForCausalLM

# XENO_LOCAL_ONLY=0 allows the first-run download (e.g. in a fresh Colab)
LOCAL = os.environ.get('XENO_LOCAL_ONLY', '1') != '0'

A_ID, B_ID = "distilgpt2", "facebook/opt-125m"
tA = AutoTokenizer.from_pretrained(A_ID, local_files_only=LOCAL)
tB = AutoTokenizer.from_pretrained(B_ID, local_files_only=LOCAL)
vA, vB = tA.get_vocab(), tB.get_vocab()
shared = sorted(set(vA) & set(vB))
EA = AutoModelForCausalLM.from_pretrained(A_ID, local_files_only=LOCAL).get_input_embeddings().weight.detach().float().numpy()
EB = AutoModelForCausalLM.from_pretrained(B_ID, local_files_only=LOCAL).get_input_embeddings().weight.detach().float().numpy()
ia = np.array([vA[s] for s in shared])
ib = np.array([vB[s] for s in shared])
X = EA[ia].astype(np.float64)
Y = EB[ib].astype(np.float64)

rng = np.random.default_rng(0)
perm = rng.permutation(len(shared))
ntr = int(0.8 * len(shared))
tr, te = perm[:ntr], perm[ntr:]
DB = EB.astype(np.float64)                    # RAW base, always
DBn = DB / (np.linalg.norm(DB, axis=1, keepdims=True) + 1e-9)
n_eval = min(256, len(te))


def procrustes(X, Y):
    M = Y.T @ X
    U, S, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T
    s = float(S.sum() / (X * X).sum())
    return R, s


def score(predict):
    dot = cos = 0
    for i in range(n_eval):
        q = predict(X[te[i]]).astype(np.float64)
        if int((DB @ q).argmax()) == int(ib[te[i]]):
            dot += 1
        qn = q / (np.linalg.norm(q) + 1e-9)
        if int((DBn @ qn).argmax()) == int(ib[te[i]]):
            cos += 1
    return dot / n_eval, cos / n_eval


def l2(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def zca(M):
    C = np.cov(M, rowvar=False) + 1e-3 * np.eye(M.shape[1])
    w, V = np.linalg.eigh(C)
    return V @ np.diag(1.0 / np.sqrt(w)) @ V.T, V @ np.diag(np.sqrt(w)) @ V.T


mx, my = X[tr].mean(0), Y[tr].mean(0)
variants = {}
R, s = procrustes(X[tr], Y[tr])
variants["plain"] = lambda x: s * (x @ R)
Rc, sc = procrustes(X[tr] - mx, Y[tr] - my)
variants["centered"] = lambda x: sc * ((x - mx) @ Rc) + my
Rn, sn = procrustes(l2(X[tr]), l2(Y[tr]))
variants["l2-norm"] = lambda x: sn * (l2(x[None])[0] @ Rn)
Wx, _ = zca(X[tr])
Wy, Wy_inv = zca(Y[tr])
Rw, sw = procrustes((X[tr] - mx) @ Wx, (Y[tr] - my) @ Wy)
variants["whitened"] = lambda x: sw * (((x - mx) @ Wx) @ Rw) @ Wy_inv + my
mu = X[tr].mean(0)
U, S, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
P = Vt[:256].T
Rp, sp = procrustes((X[tr] - mu) @ P, (Y[tr] - my) @ P)
variants["PCA-256"] = lambda x: sp * (((x - mu) @ P) @ Rp) @ P.T + my

print(f"tokens={len(shared)} eval={n_eval} d={X.shape[1]} base=RAW EB (dot / cosine)")
for name, fn in variants.items():
    d, c = score(fn)
    print(f"  {name:10s} dot={100*d:5.2f}%  cos={100*c:5.2f}%")
