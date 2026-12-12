"""Token/s: a Qwen-shaped decoder, baseline torch vs ``XenoInfLinear``.

Same weights, same shapes, batch-1 decode with a KV cache, bf16. The only
difference between the two runs is that every ``nn.Linear`` of the decoder
blocks (not the lm_head) is swapped for a packed ``XenoInfLinear``. The report
gives tok/s AND weight bytes: the codec trades speed for host RAM, and this
measures that trade instead of asserting it.

This is a synthetic stack, not Qwen4 itself: llama.cpp runs the real model and
we cannot inject our layers into it. Attention is the same dense SDPA in both
runs, so the delta is the linear layers only; KV pruning is benchmarked
separately in ``scripts/xeno_gpu_kernels.py``.

Run: python scripts/bench_tok_s.py                # T4-sized decoder on cuda
     python scripts/bench_tok_s.py --device cpu --layers 2 --hidden 128 \
         --heads 4 --kv-heads 2 --ffn 256 --vocab 1024 --steps 4   # smoke test
"""
import argparse
import copy
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

if os.name == "nt":
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

import torch
import torch.nn as nn
import torch.nn.functional as F

from xeno_py.xeno_py.xeno_inf import XenoInfLinear, replace_linear_with_xeno


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class KVCache:
    def __init__(self, cfg, device):
        self.k = torch.zeros(cfg.layers, cfg.kv_heads, cfg.ctx, cfg.head_dim,
                             dtype=torch.bfloat16, device=device)
        self.v = torch.zeros_like(self.k)
        self.pos = 0


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, d = cfg.hidden, cfg.head_dim
        self.q = nn.Linear(h, cfg.heads * d, bias=False)
        self.k = nn.Linear(h, cfg.kv_heads * d, bias=False)
        self.v = nn.Linear(h, cfg.kv_heads * d, bias=False)
        self.o = nn.Linear(cfg.heads * d, h, bias=False)
        self.heads, self.kv_heads, self.head_dim = cfg.heads, cfg.kv_heads, cfg.head_dim

    def forward(self, x, cache, layer):
        q = self.q(x).view(1, self.heads, 1, self.head_dim)
        k = self.k(x).view(1, self.kv_heads, 1, self.head_dim)
        v = self.v(x).view(1, self.kv_heads, 1, self.head_dim)
        n = cache.pos + 1
        cache.k[layer, :, cache.pos] = k[0, :, 0]
        cache.v[layer, :, cache.pos] = v[0, :, 0]
        K = cache.k[layer, :, :n].unsqueeze(0)
        V = cache.v[layer, :, :n].unsqueeze(0)
        try:
            o = F.scaled_dot_product_attention(q, K, V, enable_gqa=True)
        except TypeError:  # older torch: expand the KV heads by hand
            g = self.heads // self.kv_heads
            o = F.scaled_dot_product_attention(
                q, K.repeat_interleave(g, 1), V.repeat_interleave(g, 1))
        return self.o(o.reshape(1, -1))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = Norm(cfg.hidden)
        self.attn = Attn(cfg)
        self.n2 = Norm(cfg.hidden)
        self.gate = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.up = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.hidden, bias=False)

    def forward(self, x, cache, layer):
        x = x + self.attn(self.n1(x), cache, layer)
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab, cfg.hidden)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = Norm(cfg.hidden)
        self.lm_head = nn.Linear(cfg.hidden, cfg.vocab, bias=False)
        self.cfg = cfg

    def forward(self, tok, cache):
        x = self.emb(tok)
        for i, b in enumerate(self.blocks):
            x = b(x, cache, i)
        cache.pos += 1
        return self.lm_head(self.norm(x))


def _weights_bytes(module, cls=None):
    total = 0
    for m in module.modules():
        if cls is not None and not isinstance(m, cls):
            continue
        for t in list(m.parameters(recurse=False)) + list(m.buffers(recurse=False)):
            total += t.numel() * t.element_size()
    return total


@torch.inference_mode()
def bench(model, cfg, device, steps, warmup):
    cache = KVCache(cfg, device)
    toks = torch.randint(0, cfg.vocab, (steps + warmup,), device=device)
    for i in range(warmup):
        model(toks[i], cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(warmup, warmup + steps):
        model(toks[i], cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return steps / dt, dt / steps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=2816)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--ternary", action="store_true",
                    help="round every block-linear weight to {-1, 0, 1} (BitNet-like)")
    cfg = ap.parse_args()
    cfg.head_dim = cfg.hidden // cfg.heads
    cfg.ctx = cfg.steps + cfg.warmup
    device = torch.device(cfg.device)

    torch.manual_seed(0)
    base = Model(cfg)
    if cfg.ternary:  # same ternary weights for both runs: only the layer impl differs
        for name, m in base.named_modules():
            if isinstance(m, nn.Linear) and not name.startswith("lm_head"):
                m.weight.data = torch.sign(m.weight.data)
    xeno = copy.deepcopy(base)
    n_rep, raw, packed = replace_linear_with_xeno(xeno, min_features=64, skip=("lm_head",))
    base = base.to(device).to(torch.bfloat16)
    xeno = xeno.to(device).to(torch.bfloat16)  # packed buffers stay host uint8

    # base_lin must be the dense bytes of the *replaced* linears only: counting
    # every nn.Linear would include the untouched lm_head in the denominator.
    base_lin = raw
    xeno_lin = _weights_bytes(xeno, XenoInfLinear)
    base_all, xeno_all = _weights_bytes(base), _weights_bytes(xeno)
    print(f"config      : {cfg.layers}L h{cfg.hidden} {cfg.heads}/{cfg.kv_heads}kv "
          f"ffn{cfg.ffn} vocab{cfg.vocab} | {device} | {cfg.steps} decode steps")
    print(f"replaced    : {n_rep} linears | block linears {base_lin/1e6:.1f} MB -> "
          f"{xeno_lin/1e6:.1f} MB ({100*xeno_lin/base_lin:.1f} %) | all weights "
          f"{base_all/1e6:.1f} -> {xeno_all/1e6:.1f} MB")
    res = {}
    variants = [("baseline", base), ("xeno host-decode", xeno)]
    for name, m in variants:
        tps, ms = bench(m, cfg, device, cfg.steps, cfg.warmup)
        res[name] = tps
        print(f"{name:17s} : {tps:8.2f} tok/s | {ms:8.2f} ms/token")
    if device.type == "cuda":
        for m in xeno.modules():
            if isinstance(m, XenoInfLinear):
                m.device_decode = True
        tps, ms = bench(xeno, cfg, device, cfg.steps, cfg.warmup)
        res["xeno device-decode"] = tps
        print(f"{'xeno device-decode':17s} : {tps:8.2f} tok/s | {ms:8.2f} ms/token")
    print(f"speed       : xeno {res['xeno host-decode']/res['baseline']:.2f}x"
          + (f", device-decode {res['xeno device-decode']/res['baseline']:.2f}x"
             if "xeno device-decode" in res else "")
          + f"  (RAM saved: {100*(1-xeno_lin/base_lin):.1f} % of block linears)")
    if device.type == "cuda":  # row_chunk only drives the GPU path
        try:
            sweep(xeno, cfg, device)
        except Exception as e:  # a broken experiment must not hide the rest
            print(f"sweep failed: {type(e).__name__}: {e}")
    micro(device)
    if device.type == "cpu":  # the full model's linear stack, where the batch helps
        macro(xeno, device)


def sweep(xeno, cfg, device):
    """Row-chunk sweep: how many rows decoded per staging chunk on the GPU path."""
    mods = [m for m in xeno.modules() if isinstance(m, XenoInfLinear)]
    for decode in (False, True):
        if decode and device.type != "cuda":
            continue
        for m in mods:
            m.device_decode = decode
        label = "device-decode" if decode else "host-decode"
        line = []
        for rc in (256, 1024, 4096):
            for m in mods:
                m.row_chunk = rc
            tps, _ = bench(xeno, cfg, device, cfg.steps, cfg.warmup)
            line.append(f"rc{rc}: {tps:.2f} tok/s")
        print(f"sweep {label:13s}: " + " | ".join(line))
    for m in mods:
        m.device_decode, m.row_chunk = False, 1024


@torch.inference_mode()
def micro(device, din=1024, dout=1024, batches=(1, 16, 128), reps=5):
    """One linear layer, dense vs packed: the decode is per weight element, the
    matmul is per weight element AND token, so the cost amortises with batch."""
    torch.manual_seed(0)
    dense = nn.Linear(din, dout, bias=False).to(device).to(torch.bfloat16)
    packed = XenoInfLinear.from_linear(dense).to(device)

    def t_ms(m, x):
        m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            m(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        return best * 1e3

    print(f"micro       : one {dout}x{din} linear, min of {reps}")
    for b in batches:
        x = torch.randn(b, din, dtype=torch.bfloat16, device=device)
        td, tx = t_ms(dense, x), t_ms(packed, x)
        print(f"  batch {b:4d} : dense {td:8.2f} ms | xeno {tx:8.2f} ms | {td/tx:5.2f}x")


@torch.inference_mode()
def macro(xeno, device, batches=(1, 8, 32, 128), reps=3):
    """Every block linear of the model, dense twin vs packed, per batch size.

    The micro-benchmark is one square layer; this uses the real mix of shapes
    (qkv, o, gate/up/down) so the crossover is measured on the model, not a toy.
    """
    pairs = []
    for m in xeno.modules():
        if isinstance(m, XenoInfLinear):
            d = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None)
            d.weight.copy_(m.rehydrate())
            pairs.append((d.to(device).to(torch.bfloat16), m))

    def run(mods, xs):
        best = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            for m, x in zip(mods, xs):
                m(x)
            best = min(best, time.perf_counter() - t0)
        return best * 1e3

    print(f"macro       : all {len(pairs)} block linears, min of {reps}")
    for b in batches:
        xs = [torch.randn(b, m.in_features, dtype=torch.bfloat16, device=device)
              for _, m in pairs]
        td = run([d for d, _ in pairs], xs)
        tx = run([m for _, m in pairs], xs)
        print(f"  batch {b:4d} : dense {td:8.2f} ms | xeno {tx:8.2f} ms | {td/tx:5.2f}x")


if __name__ == "__main__":
    main()


