#!/usr/bin/env python3
"""Fetch a model.safetensors that a GitHub repo stores as plain (non-LFS) split volumes,
reassemble it and check its SHA-256 against the official Hugging Face value.

  gh_split_fetch.py OWNER/REPO REF PART_PREFIX OUT_DIR SHA256 [extra files...]

Example (byte-identical mirror of Qwen/Qwen3-0.6B, 72 x 20 MiB volumes):
  gh_split_fetch.py lsb/Qwen3-0.6B trunk model.safetensors.part. /tmp/q06/t \
      f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b config.json tokenizer.json
Uses the authenticated GitHub contents API (raw media type), so it works where
huggingface.co and *.githubusercontent.com are not reachable.
"""
import concurrent.futures as cf, hashlib, json, os, subprocess, sys
repo, ref, prefix, out, sha = sys.argv[1:6]; extra = sys.argv[6:]
os.makedirs(out, exist_ok=True)
TOK = subprocess.check_output(['gh', 'auth', 'token'], text=True).strip()
d = os.path.dirname(prefix)
listing = json.loads(subprocess.check_output(['gh', 'api', 'repos/%s/contents/%s?ref=%s' % (repo, d, ref)]))
parts = sorted((e['name'], e['size']) for e in listing if (os.path.join(d, e['name']) if d else e['name']).startswith(prefix))
print('%d volumes, %d bytes' % (len(parts), sum(s for _, s in parts)), flush=True)
def dl(name, size=None):
    dst = os.path.join(out, name); src = (d + '/' if d else '') + name
    for _ in range(5):
        subprocess.run(['curl', '-s', '-m', '600', '-H', 'Accept: application/vnd.github.raw', '-H', 'Authorization: token ' + TOK,
                        '-o', dst, 'https://api.github.com/repos/%s/contents/%s?ref=%s' % (repo, src, ref)])
        if os.path.exists(dst) and (size is None or os.path.getsize(dst) == size): return dst
    raise SystemExit('download failed: ' + name)
with cf.ThreadPoolExecutor(6) as ex: files = list(ex.map(lambda p: dl(*p), parts))
for f in extra: dl(f)
target = os.path.join(out, 'model.safetensors'); h = hashlib.sha256()
with open(target, 'wb') as fo:
    for f in files:
        b = open(f, 'rb').read(); h.update(b); fo.write(b); os.remove(f)
got = h.hexdigest(); print('sha256', got, flush=True)
if got != sha: raise SystemExit('SHA-256 MISMATCH (expected %s)' % sha)
print('SHA-256 OK: byte-identical to the official checkpoint')
