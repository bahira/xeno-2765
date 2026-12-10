"""XENOLM: multi-model token generator with Plato's Key as an agreement gate.

Combines Qwen2.5-0.5B and Qwen2-0.5B in logit space (same tokenizer trunk).
Plato fits an orthogonal rotation R + scale s mapping B's latent to A's at a seam layer;
the per-token gate weight is sigmoid(4*(cos-0.5)) on the mapped latent.

Measured on CPU (4 threads): ~0.10-0.14 tok/s (two 0.5B models per token), Plato cos 0.9935.
Honest: no dramatic quality gain demonstrated (n=1 sample); the mechanism is the deliverable.
Run: HF_HUB_OFFLINE=1 python scripts/xenolm_multi_model_gen.py
"""
"""XENOLM token generator: combine two mini models in logit space, with Plato's Key as an
agreement gate between their latent spaces. Runs on CPU. Measures tokens/s honestly."""
import os, time, torch, numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
from transformers import AutoModelForCausalLM, AutoTokenizer

A_ID = "Qwen/Qwen2.5-0.5B-Instruct"
B_ID = "Qwen/Qwen2-0.5B-Instruct"
SEAM = 12
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(A_ID, local_files_only=True)
A = AutoModelForCausalLM.from_pretrained(A_ID, dtype=torch.bfloat16, local_files_only=True).eval()
B = AutoModelForCausalLM.from_pretrained(B_ID, dtype=torch.bfloat16, local_files_only=True).eval()
VA = A.config.vocab_size; VB = B.config.vocab_size; V = min(VA, VB)
print(f"A {A_ID} vocab={VA} | B {B_ID} vocab={VB} | V commun={V}")

@torch.no_grad()
def fwd(model, ids):
    o = model(ids, output_hidden_states=True)
    return o.logits[0, -1, :V].float(), o.hidden_states[SEAM][0, -1].float()

# --- Plato's Key A<-B at SEAM on a calibration batch ---
cal = tok(["The quick brown fox", "Hello world", "Paris is in France", "Machine learning"],
          return_tensors="pt", padding=True).input_ids
with torch.no_grad():
    hA = A(cal, output_hidden_states=True).hidden_states[SEAM][0].double().numpy()
    hB = B(cal, output_hidden_states=True).hidden_states[SEAM][0].double().numpy()
M = hA.T @ hB; U, S, Vt = np.linalg.svd(M); R = Vt.T @ U.T; s = float(S.sum() / (hB ** 2).sum())
Rt = torch.tensor(R, dtype=torch.float32); 
print(f"Plato A<-B : scale={s:.3f} | cos moyen = {np.mean(np.sum((s*hB@R)*hA,1)/(np.linalg.norm(s*hB@R,axis=1)*np.linalg.norm(hA,axis=1)+1e-9)):.4f}")

def plato_cos(hA_last, hB_last):
    hm = (s * (Rt @ hB_last)).numpy(); ha = hA_last.numpy()
    return float(ha @ hm / (np.linalg.norm(ha) * np.linalg.norm(hm) + 1e-9))

@torch.no_grad()
def generate(mode, ntok=12, prompt="The capital of France is"):
    ids = tok(prompt, return_tensors="pt").input_ids
    agree = 0; t0 = time.perf_counter()
    for _ in range(ntok):
        la, ha = fwd(A, ids); lb, hb = fwd(B, ids)
        if int(la.argmax()) == int(lb.argmax()): agree += 1
        if mode == "A":
            lg = la
        elif mode == "ens":
            lg = 0.5 * la + 0.5 * lb
        else:  # plato-gated
            c = plato_cos(ha, hb); w = torch.sigmoid(torch.tensor(4.0 * (c - 0.5))).item()
            lg = (1 - w) * la + w * lb
        nxt = lg.argmax().view(1, 1)
        ids = torch.cat([ids, nxt], dim=1)
    dt = time.perf_counter() - t0
    return tok.decode(ids[0], skip_special_tokens=True), ntok / dt, agree

print(f"\n{'mode':>16} {'tok/s':>7} {'Aâ‰¡B argmax':>11}  texte")
for mode in ["A", "ens", "plato"]:
    txt, tps, ag = generate(mode)
    print(f"{mode:>16} {tps:>7.2f} {ag:>6}/12      {txt[:90]!r}")

