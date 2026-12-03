#!/usr/bin/env python3
# Download YONEK0/llm-hybrid-loop export (Qwen3.5-4B-Base backbone, FP32 container),
# reassemble each shard, verify every FP32 tensor has zero low-16 bits (=> exact BF16),
# and store tensors as raw BF16 (or F32 if not exactly representable).
import json, os, struct, subprocess, sys, numpy as np, concurrent.futures as cf
REPO = 'YONEK0/llm-hybrid-loop'; DIR = 'export/hybridloop-v0.1-hf'
OUT = '/tmp/q35/t'; TMP = '/tmp/q35/tmp'
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
TOK = subprocess.check_output(['gh', 'auth', 'token'], text=True).strip()
listing = json.loads(subprocess.check_output(['gh', 'api', 'repos/%s/contents/%s' % (REPO, DIR)]))
splits = {}
for e in listing:
    n = e['name']
    if '.safetensors.split-' in n:
        base, part = n.rsplit('.split-', 1); splits.setdefault(base, []).append((int(part), n, e['size']))
def dl(name, dst, size):
    for attempt in range(5):
        subprocess.run(['curl', '-s', '-m', '600', '-H', 'Accept: application/vnd.github.raw', '-H', 'Authorization: token ' + TOK,
                        '-o', dst, 'https://api.github.com/repos/%s/contents/%s/%s' % (REPO, DIR, name)])
        if os.path.exists(dst) and os.path.getsize(dst) == size: return
    raise SystemExit('download failed ' + name)
def do_shard(base):
    done = os.path.join(OUT, base + '.done')
    if os.path.exists(done): return base, 'cached'
    parts = sorted(splits[base]); shard = os.path.join(TMP, base)
    with open(shard, 'wb') as f:
        for i, n, sz in parts:
            p = os.path.join(TMP, n); dl(n, p, sz)
            with open(p, 'rb') as g:
                while True:
                    b = g.read(1 << 24)
                    if not b: break
                    f.write(b)
            os.remove(p)
    mm = np.memmap(shard, dtype=np.uint8, mode='r')
    hl = struct.unpack('<Q', bytes(mm[:8]))[0]; hdr = json.loads(bytes(mm[8:8 + hl])); base_off = 8 + hl
    info = {}
    for k, v in hdr.items():
        if k == '__metadata__': continue
        s, e = v['data_offsets']; raw = mm[base_off + s: base_off + e]
        if v['dtype'] == 'F32':
            u = raw.view(np.uint32); C = 1 << 24
            nz = sum(int(np.count_nonzero(u[i:i + C] & 0xFFFF)) for i in range(0, u.size, C))
            if nz == 0:
                with open(os.path.join(OUT, k + '.bf16'), 'wb') as fo:
                    for i in range(0, u.size, C): (u[i:i + C] >> 16).astype(np.uint16).tofile(fo)
                dt = 'BF16'
            else:
                np.asarray(raw).tofile(os.path.join(OUT, k + '.f32')); dt = 'F32'
        else:
            np.asarray(raw).tofile(os.path.join(OUT, k + '.raw')); dt = v['dtype']; nz = -1
        info[k] = {'dtype': dt, 'shape': v['shape'], 'low16_nonzero': nz, 'src_dtype': v['dtype']}
    del mm; os.remove(shard)
    json.dump(info, open(os.path.join(OUT, base + '.json'), 'w'))
    open(done, 'w').close()
    return base, '%d tensors, %d not-BF16-exact' % (len(info), sum(1 for x in info.values() if x['dtype'] != 'BF16'))
with cf.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
    for r in ex.map(do_shard, sorted(splits)): print(*r, flush=True)
print('ALL DONE', flush=True)
