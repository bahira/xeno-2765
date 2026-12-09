import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from xeno_spear_torch import (
    XenoLinear,
    XenoSpearSwiGLUFFN,
    load_xeno_spear_lib,
    repack_all_xeno,
    verify_all_xeno_bit_exact,
)

# Corpus intégré par défaut (fonctionne 100% hors-ligne si aucun --data n'est fourni)
FALLBACK_CORPUS = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles,\n"
    "And by opposing end them. To die—to sleep,\n"
    "No more; and by a sleep to say we end\n"
    "The heart-ache and the thousand natural shocks\n"
    "That flesh is heir to: 'tis a consummation\n"
    "Devoutly to be wish'd. To die, to sleep;\n"
    "To sleep, perchance to dream—ay, there's the rub:\n"
    "For in that sleep of death what dreams may come,\n"
    "When we have shuffled off this mortal coil,\n"
    "Must give us pause—there's the respect\n"
    "That makes calamity of so long life.\n\n"
) * 200


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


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
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_xeno_spear: bool):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = XenoSpearSwiGLUFFN(d_model, d_ff) if use_xeno_spear else BaselineSwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MiniLLaMA(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_ff: int, use_xeno_spear: bool):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, use_xeno_spear) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))


def audit_ffn_parity(d_model: int, d_ff: int):
    print("=== 1. AUDIT UNITAIRE FFN (BIT-EXACT + PARITE FORWARD/BACKWARD) ===")
    torch.manual_seed(0)
    base_ffn = BaselineSwiGLUFFN(d_model, d_ff)
    xeno_ffn = XenoSpearSwiGLUFFN(d_model, d_ff)

    # Synchronisation stricte sur poids BF16 pour isoler la précision arithmétique
    with torch.no_grad():
        for name in ("w_gate", "w_up", "w_down"):
            w = getattr(base_ffn, name).weight
            w.copy_(w.to(torch.bfloat16).float())
            getattr(xeno_ffn, name).weight.copy_(w)
    cmp_b, raw_b = repack_all_xeno(xeno_ffn)
    bit_ok = verify_all_xeno_bit_exact(xeno_ffn)

    x1 = torch.randn(4, 16, d_model, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn(4, 16, d_model)

    y1 = base_ffn(x1)
    y1.backward(dy)
    y2 = xeno_ffn(x2)
    y2.backward(dy)

    err_y = (y1 - y2).abs().max().item()
    err_dx = (x1.grad - x2.grad).abs().max().item()
    err_dw = (base_ffn.w_gate.weight.grad - xeno_ffn.w_gate.weight.grad).abs().max().item()

    print(f"  Compression XENO-BF16 v2 : {cmp_b/1048576:.2f} MiB / {raw_b/1048576:.2f} MiB ({100.0*cmp_b/raw_b:.2f}%)")
    print(f"  Bit-exact (memcmp == 0)  : {'PASS' if bit_ok else 'FAIL'}")
    print(f"  Parite Fwd / dX / dW     : max_err_y={err_y:.2e} | max_err_dx={err_dx:.2e} | max_err_dw={err_dw:.2e}\n")
    assert bit_ok, "Echec du contrat bit-exact XENO-BF16 !"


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


def train_model(model: nn.Module, batches, steps: int, grad_accum: int, is_xeno: bool, label: str):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    t_fwd_bwd = 0.0
    t_opt_pack = 0.0
    losses = []
    cmp_ratio = 100.0

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        t0 = time.perf_counter()
        for a in range(grad_accum):
            xb, yb = batches[step * grad_accum + a]
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1)) / grad_accum
            loss.backward()
            step_loss += loss.item()
        t1 = time.perf_counter()

        optimizer.step()
        if is_xeno:
            cmp_b, raw_b = repack_all_xeno(model)
            cmp_ratio = 100.0 * cmp_b / raw_b
        t2 = time.perf_counter()

        losses.append(step_loss)
        if step > 0:  # Ignore warmup step 0
            t_fwd_bwd += (t1 - t0)
            t_opt_pack += (t2 - t1)

    measured_steps = max(steps - 1, 1)
    tok_per_step = batches[0][0].numel() * grad_accum
    tot_t = t_fwd_bwd + t_opt_pack
    tok_s = (measured_steps * tok_per_step) / tot_t

    print(f"--- {label} ---")
    print(f"  Fwd+Bwd : {1e3*t_fwd_bwd/measured_steps:7.2f} ms/step | Opt+Pack : {1e3*t_opt_pack/measured_steps:6.2f} ms/step")
    print(f"  Debit   : {tok_s:8.1f} tok/s | Loss step 1 -> {steps} : {losses[0]:.4f} -> {losses[-1]:.4f}")
    if is_xeno:
        ok = verify_all_xeno_bit_exact(model)
        print(f"  XENO v2 : ratio FFN = {cmp_ratio:.2f}% | bit-exact post-training = {'PASS' if ok else 'FAIL'}")
    print()
    return tok_s, losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="", help="Chemin vers un fichier texte (ex: tinyshakespeare.txt)")
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_ff", type=int, default=1536)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()

    # Pré-compilation immédiate de libxeno_spear.so
    load_xeno_spear_lib()
    audit_ffn_parity(args.d_model, args.d_ff)

    if args.data and Path(args.data).exists():
        raw_text = Path(args.data).read_bytes()
        print(f"Dataset : {args.data} ({len(raw_text):,} octets)")
    else:
        raw_text = FALLBACK_CORPUS.encode("utf-8")
        print(f"Dataset : corpus integre ({len(raw_text):,} octets)")

    data_tensor = torch.tensor(list(raw_text), dtype=torch.long)
    batches = make_batches(data_tensor, args.steps, args.accum, args.batch, args.seq)

    torch.manual_seed(42)
    base_lm = MiniLLaMA(256, args.d_model, args.layers, args.heads, args.d_ff, use_xeno_spear=False)
    xeno_lm = MiniLLaMA(256, args.d_model, args.layers, args.heads, args.d_ff, use_xeno_spear=True)

    # Clonage strict des poids initiaux entre les deux modèles
    xeno_lm.load_state_dict(base_lm.state_dict(), strict=False)
    repack_all_xeno(xeno_lm)

    print(f"=== 2. ENTRAINEMENT MINI-LLAMA ({args.layers}L, d={args.d_model}, d_ff={args.d_ff}, eff_batch={args.batch*args.accum}) ===\n")
    tok_base, loss_base = train_model(base_lm, batches, args.steps, args.accum, False, "Baseline PyTorch (nn.Linear + F.silu + AdamW)")
    tok_xeno, loss_xeno = train_model(xeno_lm, batches, args.steps, args.accum, True, "XENO v2 + SPEAR v2 (C99/AVX2/OMP + AdamW Re-Pack)")

    max_diff = max(abs(a - b) for a, b in zip(loss_base, loss_xeno))
    print("=" * 64)
    print(f"Ratio vitesse global (XENO+SPEAR / PyTorch) : {tok_xeno / tok_base:.2f}x")
    print(f"Ecart max de loss sur {args.steps} steps             : {max_diff:.4e}")
    print("=" * 64)


if __name__ == "__main__":
    main()
