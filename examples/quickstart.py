"""XENO quickstart: lossless bf16 compression + compressed-RAM inference.

Runs offline, no model download, no GPU:

    pip install xenocodec
    python examples/quickstart.py

Part 1 compresses a bf16 tensor and checks it round-trips bit-exactly.
Part 2 runs a Linear layer on its compressed weights and compares the output.
"""
import os
import sys

if os.name == "nt":
    # the C kernels are built with MinGW: its runtime must be findable
    for d in (r"C:\ProgramData\mingw64\mingw64\bin",):
        if os.path.isdir(d):
            os.add_dll_directory(d)

try:
    import xenocodec
except ImportError:  # running from the source tree, not pip-installed
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "bindings", "python"))
    import xenocodec

import torch  # noqa: E402

torch.set_grad_enabled(False)

# ---------------------------------------------------------------- 1. codec ---
w = torch.randn(512, 1024, dtype=torch.bfloat16) * 0.02

data = xenocodec.pack_bf16_storage(w)
back = xenocodec.unpack_bf16_storage(data, tuple(w.shape))

dense_bytes = w.numel() * 2
print(f"codec      : {dense_bytes/1e6:6.2f} -> {len(data)/1e6:6.2f} MB "
      f"({100*len(data)/dense_bytes:.1f} %)")
print(f"lossless   : {torch.equal(back.view(w.shape), w)}")

# ------------------------------------------------------------- 2. inference ---
lin = xenocodec.XenoV3Linear(1024, 512)  # weights packed in RAM
x = torch.randn(1, 1024, dtype=torch.bfloat16)

ref = torch.nn.functional.linear(x.float(), lin.weight.to(torch.bfloat16).float())
got = lin(x)

print(f"linear     : {100*lin.compressed_bytes/lin.raw_bf16_bytes:.1f} % of the dense bytes kept")
print(f"max|dy|    : {(ref-got).abs().max().item():.3e}")
