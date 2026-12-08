"""Per-tensor-type xeno ratio on the real Qwen2.5-0.5B-Instruct BF16 weights.
Shows how the ratio varies between embedding tables (dominant in Qwen4:
20B n-gram + 248K vocab) and transformer linears.
"""
import glob, os, subprocess, tempfile
import numpy as np
import torch, zstandard as zstd
from safetensors import safe_open

XENO = r"C:\Users\Yuri\Documents\XENO-2765\bin\xeno.exe"
snap = glob.glob(os.path.join(os.environ["USERPROFILE"], ".cache", "huggingface", "hub",
                             "models--Qwen--Qwen2.5-0.5B-Instruct", "snapshots", "*",
                             "model.safetensors"))[0]
picks = ["model.embed_tokens.weight", "lm_head.weight",
         "model.layers.0.self_attn.q_proj.weight",
         "model.layers.12.mlp.down_proj.weight",
         "model.layers.12.mlp.gate_proj.weight"]
tmp = tempfile.mkdtemp()
with safe_open(snap, framework="pt") as f:
    for name in picks:
        if name not in f.keys():   # tied embeddings: lm_head may be absent
            continue
        t = f.get_tensor(name)
        if t.dtype != torch.bfloat16:
            continue
        raw = t.view(torch.uint16).numpy().tobytes()
        src = os.path.join(tmp, "t.u16le"); open(src, "wb").write(raw)
        out = os.path.join(tmp, "t.xn27")
        subprocess.run([XENO, "p", src, out], check=True, capture_output=True)
        xs = os.path.getsize(out)
        zs = len(zstd.ZstdCompressor(level=19).compress(raw))
        print(f"{name:45s} {len(raw)//1024:8d} KiB  xeno {100*xs/len(raw):5.2f}%  zstd19 {100*zs/len(raw):5.2f}%")
