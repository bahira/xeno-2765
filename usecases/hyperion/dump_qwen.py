import json, struct, os, sys

# Dump selected BF16 tensors from the Qwen2.5-0.5B safetensors checkpoint to raw
# .bf16 files for hyperion.exe. Usage: python dump_qwen.py
P = os.path.join(os.environ["TEMP"], "opencode", "qwen05", "model.safetensors.orig")
OUT = os.path.dirname(os.path.abspath(__file__))
WANT = [
    "model.layers.0.self_attn.q_proj.weight",   # 896 x 896
    "model.layers.0.mlp.up_proj.weight",        # 4864 x 896
    "model.embed_tokens.weight",                # 151936 x 896 (tied lm_head)
]

with open(P, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    base = 8 + n
    for name in WANT:
        v = h[name]
        assert v["dtype"] == "BF16", v["dtype"]
        rows, cols = v["shape"]
        f.seek(base + v["data_offsets"][0])
        data = f.read(v["data_offsets"][1] - v["data_offsets"][0])
        assert len(data) == rows * cols * 2
        fn = os.path.join(OUT, name.split(".")[-2] + "_%dx%d.bf16" % (rows, cols))
        with open(fn, "wb") as g:
            g.write(data)
        print(fn, rows, cols, len(data))
