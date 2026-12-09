import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from xenocodec.torch_v3 import (
        XenoV3SpearSwiGLUFFN,
        load_xeno_v3_lib,
        repack_all_xeno_v3,
        verify_all_xeno_v3_bit_exact,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xenocodec.torch_v3 import (
        XenoV3SpearSwiGLUFFN,
        load_xeno_v3_lib,
        repack_all_xeno_v3,
        verify_all_xeno_v3_bit_exact,
    )

FALLBACK_CORPUS = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles,\n"
    "And by opposing end them. To die-to sleep,\n"
    "No more; and by a sleep to say we end\n"
    "The heart-ache and the thousand natural shocks\n"
    "That flesh is heir to: 'tis a consummation\n"
    "Devoutly to be wish'd. To die, to sleep;\n"
    "To sleep, perchance to dream-ay, there's the rub:\n"
    "For in that sleep of death what dreams may come,\n"
    "When we have shuffled off this mortal coil,\n"
    "Must give us pause-there's the respect\n"
    "That makes calamity of so long life.\n\n"
) * 200


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class BaselineSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_v3: bool):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = XenoV3SpearSwiGLUFFN(d_model, d_ff) if use_v3 else BaselineSwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MiniLLaMA(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_ff: int, use_v3: bool):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, use_v3) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))


def make_batches(data_bytes: torch.Tensor, steps: int, grad_accum: int, batch_size: int, seq_len: int):
    gen = torch.Generator().manual_seed(1234)
    max_start = len(data_bytes) - seq_len - 1
    batches = []
    for _ in range(steps * grad_accum):
        starts = torch.randint(0, max_start, (batch_size,), generator=gen)
        x = torch.stack([data_bytes[s : s + seq_len] for s in starts])
        y = torch.stack([data_bytes[s + 1 : s + seq_len + 1] for s in starts])
        batches.append((x, y))
    return batches


def run_train(model: nn.Module, batches, steps: int, accum: int, is_v3: bool, label: str):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    t_fb, t_op, losses = 0.0, 0.0, []
    ratio = 100.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        t0 = time.perf_counter()
        for a in range(accum):
            xb, yb = batches[step * accum + a]
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1)) / accum
            loss.backward()
            sl += loss.item()
        t1 = time.perf_counter()
        opt.step()
        if is_v3:
            cb, rb = repack_all_xeno_v3(model)
            ratio = 100.0 * cb / rb
        t2 = time.perf_counter()
        losses.append(sl)
        if step > 0:
            t_fb += (t1 - t0)
            t_op += (t2 - t1)
    ms = max(steps - 1, 1)
    tok_step = batches[0][0].numel() * accum
    tok_s = (ms * tok_step) / (t_fb + t_op)
    bit_ok = verify_all_xeno_v3_bit_exact(model) if is_v3 else True
    print(f"--- {label} ---")
    print(f"  Fwd+Bwd : {1e3*t_fb/ms:7.2f} ms/step | Opt+Pack : {1e3*t_op/ms:6.2f} ms/step")
    print(f"  Debit   : {tok_s:8.1f} tok/s | Loss 1->{steps}: {losses[0]:.4f} -> {losses[-1]:.4f}")
    if is_v3:
        print(f"  XENO v3 : ratio FFN = {ratio:.2f}% | bit-exact = {'PASS' if bit_ok else 'FAIL'}")
    return {
        "tok_s": round(tok_s, 1),
        "fwd_bwd_ms": round(1e3 * t_fb / ms, 2),
        "opt_pack_ms": round(1e3 * t_op / ms, 2),
        "losses": [round(x, 6) for x in losses],
        "ratio_pct": round(ratio, 2),
        "bit_exact": bit_ok,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--out-json", type=str, default="minillama_v3_results.json")
    args = parser.parse_args()

    load_xeno_v3_lib()
    raw_bytes = Path(args.data).read_bytes() if (args.data and Path(args.data).exists()) else FALLBACK_CORPUS.encode("utf-8")
    data = torch.tensor(list(raw_bytes), dtype=torch.long)
    batches = make_batches(data, args.steps, args.accum, args.batch, args.seq)

    torch.manual_seed(42)
    base_lm = MiniLLaMA(256, 512, 2, 8, 1536, False)
    v3_lm = MiniLLaMA(256, 512, 2, 8, 1536, True)
    v3_lm.load_state_dict(base_lm.state_dict(), strict=False)
    repack_all_xeno_v3(v3_lm)

    res_b = run_train(base_lm, batches, args.steps, args.accum, False, "Baseline PyTorch (OpenBLAS + F.silu + AdamW)")
    res_v = run_train(v3_lm, batches, args.steps, args.accum, True, "XENO v3 (6x16 L1-Tiled) + SPEAR v3 + AdamW Re-Pack")

    max_diff = max(abs(a - b) for a, b in zip(res_b["losses"], res_v["losses"]))
    ratio_sp = res_v["tok_s"] / res_b["tok_s"]
    print(f"\n>>> V3 vs PyTorch OpenBLAS : {ratio_sp:.2f}x | max_loss_diff = {max_diff:.4e}")

    Path(args.out_json).write_text(
        json.dumps({"baseline": res_b, "xeno_v3": res_v, "speed_ratio": round(ratio_sp, 3), "max_loss_diff": max_diff}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
