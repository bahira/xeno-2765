"""Real-model experiments on Qwen2.5-0.5B: envelope sampling + certified planes.

(1) Envelope sampling on the (tied) lm_head: exact sampling from softmax(w.h)
    without decompressing every row. Cut the vocab into blocks; propose a block
    with weight B*exp(U_b - M), a row uniformly, accept with exp(logit_i - U_b).
    Accepted rows follow the true softmax. The expected acceptance per attempt is
    Z/Zenv exactly (Z = sum_i exp(logit_i - M), Zenv = sum_b exp(U_b - M)), so the
    cost is measured analytically instead of by a possibly endless loop.
    Two cheap envelopes are compared: Cauchy-Schwarz (||h|| max||w_i||) and a
    centered variant (h.c_b + ||h|| max||w_i - c_b||), plus the exact block max.

(2) Certified mantissa-plane decoding on a real layer: the top-K lm_head rows for
    a real hidden state, decoded plane by plane until the argmax is certified.

Run: python usecases/qwen_real.py
"""
import os
import numpy as np
import torch

TEMP = os.environ.get("TEMP", "/tmp")
CKPT = os.path.join(TEMP, "opencode", "qwen05", "model.safetensors.orig")
BLOCK = 128  # divides the 151936-token vocabulary exactly


def load_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=151936, hidden_size=896, intermediate_size=4864,
                      num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
                      head_dim=64, tie_word_embeddings=True, rms_norm_eps=1e-6,
                      rope_theta=1000000.0, max_position_embeddings=32768)
    model = Qwen2ForCausalLM(cfg)
    from safetensors.torch import load_file
    sd = load_file(CKPT)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not [k for k in missing if "lm_head" not in k and "rotary" not in k], missing[:5]
    model.eval()
    return model


def hidden_state(model, ids):
    with torch.no_grad():
        hs = model.model(ids).last_hidden_state[0, -1]
        return model.model.norm(hs).double()


def blocks(W, h):
    V, d = W.shape
    nb = V // BLOCK
    Wb = W[: nb * BLOCK].reshape(nb, BLOCK, d).astype(np.float64)
    nh = np.linalg.norm(h)
    r = np.linalg.norm(Wb, axis=2).max(axis=1)
    U_cs = nh * r
    c = Wb.mean(axis=1)                                    # block centroid
    rc = np.linalg.norm(Wb - c[:, None, :], axis=2).max(axis=1)
    U_ce = Wb @ h                                         # exact block logits
    U_ce = U_ce.max(axis=1)
    U_cc = c @ h + nh * rc
    logits = Wb @ h
    return logits.reshape(-1), {"CS": U_cs, "centered": U_cc, "exact": U_ce}


def attempts(U, logits):
    M = U.max()                       # same reference in both sums
    Z = np.exp(logits - M).sum()
    Zenv = np.exp(U - M).sum()
    return BLOCK * Zenv / Z           # acceptance = Z / (BLOCK * Zenv)


def sample_exact(W, h, U, logits, n, rng):
    V, d = W.shape
    nb = len(U)
    M = U.max()
    w = np.exp(U - M) * BLOCK
    w /= w.sum()
    cw = np.cumsum(w)
    out = np.empty(n, np.int64)
    att = 0
    done = 0
    while done < n:
        b = int(np.searchsorted(cw, rng.random()))
        i = b * BLOCK + int(rng.integers(BLOCK))
        att += 1
        if rng.random() < np.exp(logits[i] - U[b]):
            out[done] = i
            done += 1
    return out, att


def chi_square(samples, probs, top=50):
    V = len(probs)
    order = np.argsort(probs)[::-1][:top]
    mask = np.zeros(V, bool)
    mask[order] = True
    obs = np.array([np.sum(samples == t) for t in order] + [np.sum(~mask[samples])])
    exp = np.array([probs[t] for t in order] + [1 - probs[order].sum()]) * len(samples)
    keep = exp >= 5
    stat = float((((obs - exp) ** 2) / np.maximum(exp, 1e-9))[keep].sum())
    return stat, int(keep.sum()) - 1


def certified_layer(W, h):
    import importlib.util as u
    s = u.spec_from_file_location("ct", os.path.join(os.path.dirname(__file__), "cert_tiers.py"))
    ct = u.module_from_spec(s)
    s.loader.exec_module(ct)
    L = ct.Layer(W, np.zeros(W.shape[0]))
    dense = L.dense(h)
    out = {"pair": L.solve(h, "pair"), "exc": L.solve_exc(h)}
    return dense, out


def main():
    np.random.seed(0)
    rng = np.random.default_rng(0)
    model = load_model()
    ids = torch.tensor([[np.random.randint(0, 1000) for _ in range(32)]])
    h = hidden_state(model, ids).numpy()
    W = model.get_output_embeddings().weight.detach().float().numpy()
    logits, U = blocks(W, h)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    V = W.shape[0]
    print(f"lm_head {W.shape}, |h| {np.linalg.norm(h):.1f}, entropy {-(p*np.log(p)).sum():.2f} nats")
    for name, u in U.items():
        a = attempts(u, logits)
        print(f"  envelope {name:9s}: {a:10.3g} attempts/sample  = {a/V:8.3g} of a full pass")

    # validate the rejection machinery with the exact block max (cheap bound is the only issue)
    n = 200000
    samp, att = sample_exact(W, h, U["exact"], logits, n, rng)
    chi, dof = chi_square(samp, p)
    print(f"  exact-envelope sampler: {att/n:.2f} attempts/sample, chi2 {chi:.1f} dof {dof} "
          f"(reject if > ~{dof+3*np.sqrt(2*dof):.1f})")

    K = 64
    top = np.argsort(logits)[::-1][:K]
    dense, cert = certified_layer(W[top].astype(np.float64), h)
    print(f"certified layer (top-{K} rows, real h): dense argmax {dense}")
    for strat, res in cert.items():
        planes, a = res[0], res[-1]
        print(f"  {strat:5s} {planes:6.2f} / {K*7} planes ({100*planes/(K*7):.1f}%)  argmax {a} "
              f"{'OK' if a == dense else 'MISMATCH'}")


if __name__ == "__main__":
    main()
