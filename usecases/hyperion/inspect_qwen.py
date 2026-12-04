import json, struct, os
from collections import Counter

p = os.path.join(os.environ["TEMP"], "opencode", "qwen05", "model.safetensors.orig")
with open(p, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
items = [(k, v) for k, v in h.items() if k != "__metadata__"]
for k, v in items[:12]:
    print(k, v["dtype"], v["shape"])
print("total tensors", len(items))
print(Counter(v["dtype"] for _, v in items))
print("bytes", os.path.getsize(p))
