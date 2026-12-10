"""Plato's Key for VOCABULARY alignment across two models with different tokenizers.
Experiment: fit orthogonal R + scale s on shared-token embedding pairs (Procrustes),
then measure cross-tokenizer top-1 retrieval on held-out tokens.
Measured (Qwen2.5-0.5B vs Qwen2-0.5B, this machine): 48.44% top-1 vs 0.00% identity baseline.
Run: HF_HUB_OFFLINE=1 python scripts/plato_vocab_align.py
"""
"""Plato's Key for VOCABULARY: align two models' token-embedding spaces with an orthogonal
rotation fitted on shared tokens, then test cross-tokenizer retrieval on held-out tokens."""
import os, numpy as np, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer, AutoModelForCausalLM

A_ID = "Qwen/Qwen2.5-0.5B-Instruct"
B_ID = "Qwen/Qwen2-0.5B-Instruct"
tA = AutoTokenizer.from_pretrained(A_ID, local_files_only=True)
tB = AutoTokenizer.from_pretrained(B_ID, local_files_only=True)
vA, vB = tA.get_vocab(), tB.get_vocab()
shared = sorted(set(vA) & set(vB))
print(f"vocab A={len(vA)} B={len(vB)} | tokens partagÃ©s (mÃªme chaÃ®ne) = {len(shared)}")

mA = AutoModelForCausalLM.from_pretrained(A_ID, dtype=torch.float16, local_files_only=True)
mB = AutoModelForCausalLM.from_pretrained(B_ID, dtype=torch.float16, local_files_only=True)
EA = mA.get_input_embeddings().weight.detach().float().numpy()
EB = mB.get_input_embeddings().weight.detach().float().numpy()
del mA, mB
print(f"embeddings A={EA.shape} B={EB.shape}")

ia = np.array([vA[s] for s in shared]); ib = np.array([vB[s] for s in shared])
X = EA[ia].astype(np.float64); Y = EB[ib].astype(np.float64)

rng = np.random.default_rng(0); perm = rng.permutation(len(shared))
ntr = int(0.8 * len(shared)); tr, te = perm[:ntr], perm[ntr:]

M = Y[tr].T @ X[tr]
U, S, Vt = np.linalg.svd(M)
R = Vt.T @ U.T; s = float(S.sum() / (X[tr] ** 2).sum())
cos = np.mean(np.sum((s * X[tr] @ R) * Y[tr], 1) / (np.linalg.norm(s * X[tr] @ R, axis=1) * np.linalg.norm(Y[tr], axis=1) + 1e-9))
print(f"Plato map ajustÃ©e: scale={s:.4f} | cos moyen (train) = {cos:.4f}")

# Retrieval: map held-out A embeddings into B space, nearest neighbour over the FULL B vocab.
DB = EB.astype(np.float32)
Q = (s * (X[te] @ R)).astype(np.float32)
target = ib[te]
n_eval = min(256, len(te))
correct = 0
for i in range(n_eval):
    if int((DB @ Q[i]).argmax()) == int(target[i]):
        correct += 1
print(f"Retrieval inter-tokenizer (top-1 sur {len(vB)} tokens B, {n_eval} requÃªtes tenues Ã  l'Ã©cart): {correct}/{n_eval} = {100*correct/n_eval:.2f}%")

# Baseline sans Plato (identitÃ©)
correct0 = 0
for i in range(n_eval):
    if int((DB @ X[te[i]].astype(np.float32)).argmax()) == int(target[i]):
        correct0 += 1
print(f"Baseline sans Plato (identitÃ©)                : {correct0}/{n_eval} = {100*correct0/n_eval:.2f}%")

