#!/usr/bin/env python3
"""Split a native .safetensors file into one raw file per tensor (layout used by the
forward / u4k / v7 tools of this directory) + an index json {name: {dtype, shape}}.

  st_split.py MODEL.safetensors OUT_DIR [--strip PREFIX] [--keep PREFIX]

BF16 tensors are written verbatim (.bf16) - no conversion at all, so every byte the
codecs see is a byte of the published checkpoint. F32 tensors whose low 16 bits are all
zero are stored as .bf16 (exact), other F32 as .f32, anything else as .raw.
"""
import argparse, hashlib, json, os, struct
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('--strip', default='', help='prefix removed from tensor names')
ap.add_argument('--keep', default='', help='only keep tensors starting with this prefix (before strip)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
mm = np.memmap(a.src, dtype=np.uint8, mode='r')
hl = struct.unpack('<Q', bytes(mm[:8]))[0]; hdr = json.loads(bytes(mm[8:8 + hl])); base = 8 + hl
info = {}; sha = {}
for k, v in hdr.items():
    if k == '__metadata__' or not k.startswith(a.keep): continue
    name = k[len(a.strip):] if a.strip and k.startswith(a.strip) else k
    s, e = v['data_offsets']; raw = np.asarray(mm[base + s: base + e])
    dt = v['dtype']
    if dt == 'BF16':
        ext = '.bf16'; data = raw
    elif dt == 'F32' and not np.count_nonzero(raw.view(np.uint32) & 0xFFFF):
        ext = '.bf16'; data = (raw.view(np.uint32) >> 16).astype(np.uint16); dt = 'BF16'
    elif dt == 'F32':
        ext = '.f32'; data = raw
    else:
        ext = '.raw'; data = raw
    data.tofile(os.path.join(a.out, name + ext))
    info[name] = {'dtype': dt, 'shape': v['shape'], 'src_dtype': v['dtype'], 'src_name': k}
    sha[name] = hashlib.sha256(data.tobytes()).hexdigest()
json.dump(info, open(os.path.join(a.out, 'index.json'), 'w'), indent=0)
open(os.path.join(a.out, 'SHA256SUMS'), 'w').write(''.join('%s  %s\n' % (h, n) for n, h in sorted(sha.items())))
from collections import Counter
print('%d tensors' % len(info), dict(Counter(x['src_dtype'] for x in info.values())),
      'stored:', dict(Counter(x['dtype'] for x in info.values())))
