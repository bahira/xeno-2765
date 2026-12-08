"""Evaluate superspear's discovered KV-cache eviction policy (4.5*S + A + R)
on XENO-2765's real Qwen2.5-0.5B KV-cache layers (kv_layer0, kv_layer12, kv_layer23).

Protocol:
  - Real GQA tensors from real-kv-validation/kv_layer{0,12,23}.npz:
    q: (2048, 14, 64), k: (2048, 2, 64) -> repeat K 7x to 14 heads.
  - Causal softmax attention on sequence length 2048, split at half = 1024:
    * Past view (queries 0..1023 -> keys 0..1023) builds eviction features (S, A, R).
    * Future view (queries 1024..2047 -> keys 0..1023) scores retained attention mass
      over the cached prefix (strictly causal, zero leakage).
  - Compares superspear (4.5*S + A + R) vs H2O (A), StreamingLLM (sink+recent),
    Random, and Oracle at keep = 128 (12.5% = 8x) and keep = 256 (25% = 4x).

Usage: python real-kv-validation/bench_spear_kv_evict.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = ["kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"]
KV_SINK = 4
RECENT_WIN = 40


def causal_attention_mean(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Return head-averaged causal attention matrix (S, S) for GQA (q: S,Hq,D; k: S,Hk,D)."""
    S, Hq, D = q.shape
    Hk = k.shape[1]
    rep = Hq // Hk
    scale = 1.0 / np.sqrt(float(D))
    k_rep = np.repeat(k, rep, axis=1)  # (S, Hq, D)

    mask = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)
    att_sum = np.zeros((S, S), dtype=np.float64)
    for h in range(Hq):
        scores = (q[:, h, :] @ k_rep[:, h, :].T) * scale + mask
        scores -= scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        att_sum += e / e.sum(axis=1, keepdims=True)
    return (att_sum / Hq).astype(np.float64)


def retain_pct(scores: np.ndarray, future: np.ndarray, keep: int) -> float:
    idx = np.argpartition(-scores, keep - 1)[:keep]
    return 100.0 * float(future[idx].sum()) / float(future.sum())


def main():
    rng = np.random.default_rng(1234)
    for keep in (128, 256):
        print(f"\n=== REAL QWEN KV EVICTION (prefix=1024, keep={keep} = {100.0*keep/1024:.1f}% / {1024/keep:.1f}x) ===")
        agg = {p: [] for p in ("spear", "h2o", "streaming", "random", "oracle")}
        for fname in LAYERS:
            path = os.path.join(HERE, fname)
            d = np.load(path)
            att = causal_attention_mean(d["q"], d["k"])
            half = att.shape[0] // 2  # 1024
            past = att[:half, :half].mean(axis=0)
            future = att[half:, :half].mean(axis=0)

            A = (past / past.sum()) * half
            S = np.zeros(half, dtype=np.float64)
            S[:KV_SINK] = 1.0
            R = np.zeros(half, dtype=np.float64)
            R[half - RECENT_WIN:] = 1.0

            streaming = np.zeros(half, dtype=np.float64)
            streaming[: keep // 2] = 1.0
            streaming[half - (keep - keep // 2):] = 1.0

            policies = {
                "spear": 4.5 * S + A + R,
                "h2o": A,
                "streaming": streaming,
                "random": rng.random(half),
                "oracle": future,
            }
            row = {p: retain_pct(sc, future, keep) for p, sc in policies.items()}
            for p, v in row.items():
                agg[p].append(v)
            print(
                f"  {fname:<15s} | spear {row['spear']:6.2f}% | h2o {row['h2o']:6.2f}% | "
                f"stream {row['streaming']:6.2f}% | rand {row['random']:5.2f}% | oracle {row['oracle']:6.2f}%"
            )
        means = {p: float(np.mean(v)) for p, v in agg.items()}
        print(
            f"  {'MEAN (3 layers)':<15s} | spear {means['spear']:6.2f}% | h2o {means['h2o']:6.2f}% | "
            f"stream {means['streaming']:6.2f}% | rand {means['random']:5.2f}% | oracle {means['oracle']:6.2f}% "
            f"| spear-h2o {means['spear'] - means['h2o']:+.2f} pts"
        )


if __name__ == "__main__":
    main()
