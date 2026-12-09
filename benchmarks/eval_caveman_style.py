"""Does the trained MiniLLaMA actually learn the caveman style?

Trains two char-level models with the identical config and budget:
  - caveman model : on benchmarks/data/caveman_synth.txt (Pareto-Caveman pairs)
  - control model : on the same file with the caveman side replaced by the verbose side
Then generates greedily from the same prompt and scores the output:
  caveman-token rate = share of generated words that are caveman primitives
  (want/do/check/skip/good/done/...) + length ratio.

usage: python benchmarks/eval_caveman_style.py [--corpus benchmarks/data/caveman_synth.txt]
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_lm_benchmark import BaselineSwiGLUFFN, MiniLLaMA  # noqa: E402

CAVEMAN = {"want", "do", "check", "skip", "use", "make", "good", "bad", "maybe",
           "done", "because", "if", "then", "but", "so", "cut", "keep", "ship"}


def train(text: str, steps: int = 1200, seed: int = 42):
    torch.manual_seed(seed)
    data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    model = MiniLLaMA(256, 128, 2, 4, 384, use_xeno_spear=False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    gen = torch.Generator().manual_seed(seed)
    seq, batch = 96, 16
    for _ in range(steps):
        starts = torch.randint(0, len(data) - seq - 1, (batch,), generator=gen)
        x = torch.stack([data[s:s + seq] for s in starts])
        y = torch.stack([data[s + 1:s + seq + 1] for s in starts])
        loss = F.cross_entropy(model(x).view(-1, 256), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def generate(model, prompt: str, n: int = 160) -> str:
    model.eval()
    idx = torch.tensor([list(prompt.encode("utf-8"))], dtype=torch.long)
    for _ in range(n):
        logits = model(idx)[:, -1]
        idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], dim=1)
    return bytes(idx[0, len(prompt.encode("utf-8")):].tolist()).decode("utf-8", "replace")


def score(text: str) -> float:
    words = [w.strip(".,:;()").lower() for w in text.split()]
    words = [w for w in words if w]
    return sum(w in CAVEMAN for w in words) / max(1, len(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "benchmarks/data/caveman_synth.txt"))
    args = ap.parse_args()
    text = Path(args.corpus).read_text(encoding="utf-8")
    # control: the verbose half of every "task: <verbose>\n=> <caveman>" pair
    # control: the same corpus without the caveman-side lines, repeated to a trainable length
    lines = [ln for ln in text.splitlines() if not ln.startswith(("=> ", "-> "))]
    control_text = "\n".join(lines)
    control_text = control_text * (20000 // max(1, len(control_text)) + 1)

    prompt = "task: make the deploy reliable\n=> "
    print("entrainement caveman...")
    m_cav = train(text)
    print("entrainement controle...")
    m_ctl = train(control_text)

    for name, m in (("caveman", m_cav), ("controle", m_ctl)):
        out = generate(m, prompt)
        print(f"--- {name} ---")
        print(repr(out[:110]))
        print(f"  taux de tokens caveman: {100 * score(out):.1f}%  longueur {len(out)}")


if __name__ == "__main__":
    main()
