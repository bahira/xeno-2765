"""Quantitative eval: teacher-forced perplexity of A, B, ensemble, Plato-gated combination.
Measured (CPU, 8 short texts): ens beats both parents on Qwen pairs (15.82 vs 16.36/18.83;
17.01 vs 18.83/21.55), but the Plato gate does NOT beat plain averaging, and cross-family
pairs (distilgpt2+opt-125m) are harmful. Run: HF_HUB_OFFLINE=1 python scripts/xenolm_ppl_eval.py
"""
"""Quantitative eval: teacher-forced perplexity of A, B, ensemble, and Plato-gated combination
across several model pairs. Runs on CPU. Lower PPL = better."""
import os, gc, torch, numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch.set_num_threads(4)
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXTS = [
    "The capital of France is Paris, a city known for the Eiffel Tower.",
    "Machine learning models can be compressed without losing information.",
    "In 1889, engineers completed the tallest structure in the world.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Neural networks store their knowledge in large matrices of weights.",
    "Lossless compression preserves every bit of the original data exactly.",
    "Scientists discovered a new species of frog in the rainforest canopy.",
    "The stock market fell sharply after the unexpected interest rate news.",
]

PAIRS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2-0.5B-Instruct"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"),  # placeholder replaced below
    ("distilgpt2", "facebook/opt-125m"),
]
# pair 2: same family, base vs instruct
PAIRS[1] = ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct")


def load(mid):
    m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16, local_files_only=True).eval()
    return m


def ppl_pair(A_ID, B_ID):
    tok = AutoTokenizer.from_pretrained(A_ID, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    A = load(A_ID)
    B = load(B_ID)
    NL = min(A.config.num_hidden_layers, B.config.num_hidden_layers)
    seam = NL // 2
    dA = A.config.hidden_size
    dB = B.config.hidden_size
    if dA != dB:
        print(f"[{A_ID} | {B_ID}] dims {dA}!={dB} -> sautÃ© (Plato exige mÃªme dim)")
        del A, B; gc.collect(); return
    VA = A.config.vocab_size; VB = B.config.vocab_size; V = min(VA, VB)

    # fit Plato R,s: B -> A at seam, on all calibration positions
    Xs, Ys = [], []
    with torch.no_grad():
        for tx in TEXTS:
            ids = tok(tx, return_tensors="pt").input_ids
            ha = A(ids, output_hidden_states=True).hidden_states[seam][0].double().numpy()
            hb = B(ids, output_hidden_states=True).hidden_states[seam][0].double().numpy()
            Xs.append(hb); Ys.append(ha)
    X = np.concatenate(Xs); Y = np.concatenate(Ys)
    M = Y.T @ X; U, S, Vt = np.linalg.svd(M); R = Vt.T @ U.T; s = float(S.sum() / (X * X).sum())
    Rt = torch.tensor(R, dtype=torch.float32); st = s

    nll = {k: 0.0 for k in ["A", "B", "ens", "plato"]}
    cnt = 0
    with torch.no_grad():
        for tx in TEXTS:
            ids = tok(tx, return_tensors="pt").input_ids
            if ids.shape[1] < 3: continue
            oa = A(ids, output_hidden_states=True); ob = B(ids, output_hidden_states=True)
            la = oa.logits[0, :-1, :V].float(); lb = ob.logits[0, :-1, :V].float()
            ha = oa.hidden_states[seam][0, :-1].float(); hb = ob.hidden_states[seam][0, :-1].float()
            hbm = (st * (hb @ Rt.T))
            cos = (ha * hbm).sum(1) / (ha.norm(dim=1) * hbm.norm(dim=1) + 1e-9)
            w = torch.sigmoid(4.0 * (cos - 0.5)).unsqueeze(1)
            combos = {"A": la, "B": lb, "ens": 0.5 * la + 0.5 * lb, "plato": (1 - w) * la + w * lb}
            tgt = ids[0, 1:]
            valid = tgt < V
            for k, lg in combos.items():
                lp = torch.log_softmax(lg[valid], dim=1)
                nll[k] += float(-lp.gather(1, tgt[valid].unsqueeze(1)).sum())
            cnt += int(valid.sum())
    ppl = {k: float(np.exp(nll[k] / cnt)) for k in nll}
    best = min(ppl, key=ppl.get)
    print(f"[{A_ID.split('/')[-1]:22s} | {B_ID.split('/')[-1]:22s}] seam={seam} cos={float(cos.mean()):.3f} | "
          f"A={ppl['A']:.2f} B={ppl['B']:.2f} ens={ppl['ens']:.2f} plato={ppl['plato']:.2f} | best={best}")
    del A, B; gc.collect()


for a, b in PAIRS:
    try:
        ppl_pair(a, b)
    except Exception as e:
        print(f"[{a} | {b}] Ã©chec: {type(e).__name__}: {e}")

