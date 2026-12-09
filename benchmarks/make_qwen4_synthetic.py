"""Realistic synthetic Qwen4-style safetensors shard, for load benchmarks / CI.

No network and no 70 GB download: the weights mimic the statistics that matter
for the XENO codec (BF16 exponents concentrated on a handful of values, small
int16/int32 metadata tensors stored raw) at a configurable size.

    python benchmarks/make_qwen4_synthetic.py --out /tmp/qwen4-synthetic --shards 2
"""
import argparse
import json
from pathlib import Path


def _bf16_from_normal(rng, shape, scale):
    import numpy as np
    x = rng.standard_normal(shape, dtype=np.float32) * scale
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def make_shard(rng, out: Path, index: int, *, n_experts: int, hidden: int, seed_scale=1.0):
    import numpy as np
    from safetensors.torch import save_file
    import torch

    t = {}
    def bf16(name, shape, scale=0.02):
        raw = _bf16_from_normal(rng, shape, scale * seed_scale)
        t[name] = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)

    bf16("model.embed_tokens.weight", (4096, hidden), 0.02)
    bf16("lm_head.weight", (4096, hidden), 0.02)
    for layer in range(2):
        p = f"model.layers.{layer}"
        bf16(f"{p}.self_attn.q_proj.weight", (hidden, hidden))
        bf16(f"{p}.self_attn.k_proj.weight", (512, hidden))
        bf16(f"{p}.self_attn.v_proj.weight", (512, hidden))
        bf16(f"{p}.self_attn.o_proj.weight", (hidden, hidden))
        bf16(f"{p}.mlp.gate.weight", (n_experts, hidden), 0.05)
        bf16(f"{p}.mlp.experts.gate_proj", (n_experts * 4, hidden), 0.02)
        bf16(f"{p}.mlp.experts.down_proj", (hidden, n_experts * 4), 0.02)
        bf16(f"{p}.input_layernorm.weight", (hidden,), 0.3)
        t[f"{p}.self_attn.rotary_emb.inv_freq"] = torch.arange(0, 64, dtype=torch.int64)
    t["model.aux.router_bias"] = torch.zeros(n_experts, dtype=torch.float32)

    out.parent.mkdir(parents=True, exist_ok=True)
    path = out / f"model-{index:05d}-of-00002.safetensors"
    save_file({k: v.contiguous() for k, v in t.items()}, str(path),
              metadata={"format": "pt", "synthetic": "qwen4"})
    return path


def main(argv=None):
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/qwen4-synthetic")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)
    for i in range(a.shards):
        p = make_shard(rng, out, i, n_experts=a.experts, hidden=a.hidden)
        print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")
    (out / "config.json").write_text(json.dumps({"model_type": "qwen4", "synthetic": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
