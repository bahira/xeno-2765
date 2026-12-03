#!/usr/bin/env python3
"""Run u4k_real over every BF16-exact tensor of a checkpoint dump and aggregate by group.
Usage: u4k_driver.py BIN WEIGHT_DIR OUT.json [--max_embed N] [--extra name=path ...]"""
import filecmp, glob, json, os, re, subprocess, sys, collections
binp, wdir, outp = sys.argv[1:4]
max_embed = 64 << 20; extra = []
a = sys.argv[4:]
while a:
    if a[0] == '--max_embed': max_embed = int(a[1]); a = a[2:]
    elif a[0] == '--extra': extra.append(a[1]); a = a[2:]
    else: raise SystemExit('bad arg ' + a[0])
index = {}
for j in glob.glob(os.path.join(wdir, '*.json')): index.update(json.load(open(j)))
def group(n):
    if 'embed_tokens' in n or n == 'lm_head.weight': return 'embed/lm_head'
    m = re.search(r'\.(mlp|self_attn|linear_attn)\.([a-z_0-9]+)\.weight$', n)
    return m.group(2) if m else None
jobs = []
for n, v in sorted(index.items()):
    g = group(n)
    if v['dtype'] != 'BF16' or g is None or v['shape'][0] * (v['shape'][1] if len(v['shape']) > 1 else 1) < 4096: continue
    if g == 'conv1d': continue
    emb = os.path.join(wdir, 'model.embed_tokens.weight.bf16')
    if n == 'lm_head.weight' and os.path.exists(emb) and filecmp.cmp(emb, os.path.join(wdir, n + '.bf16'), shallow=False):
        print('skip lm_head.weight: byte-identical to embed_tokens (tied)', flush=True); continue
    jobs.append((g, n, os.path.join(wdir, n + '.bf16')))
for e in extra:
    nm, p = e.split('=', 1); jobs.append((nm.split(':')[0], nm, p))
agg = collections.defaultdict(lambda: dict(weights=0, raw=0, comp=0, tables=0, tail=0, tiles=[0, 0, 0], ok=True, n=0,
                                           HE=0.0, HSM=0.0, kurt=[], maxsd=[], out20=0, top7=0.0, top15=0.0))
per = []
for g, n, p in jobs:
    args = [binp] + (['-m', str(max_embed)] if g == 'embed/lm_head' else []) + ['%s=%s' % (n, p)]
    r = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '2')))
    o = r.stdout
    t = re.search(r'TENSOR \S+ weights=(\d+) tiles=(\d+) tail_raw=(\d+)', o)
    s = re.search(r'kurt=([\d.inf]+) out6sd=\S+ out20sd=(\d+) H_E=([\d.]+) H_SM\|E=([\d.]+) Rmin=\S+ top7=([\d.]+)% top15=([\d.]+)%', o)
    mx = re.search(r'max/sd=([\d.]+)', o)
    u = re.search(r'Ratio=([\d.]+)% \| Tiles\(Top7=(\d+), v7=(\d+), v6=(\d+)\) \| Enc=([\d.]+) GB/s \| Dec=([\d.]+) GB/s \| memcmp=(\S+)', o)
    tb = re.search(r'table_bytes=(\d+)', o)
    if not (t and s and u):
        print('FAILED', n, r.returncode, o[-500:], r.stderr[-500:]); sys.exit(1)
    nw = int(t.group(1)); tail = int(t.group(3)); tw = nw - tail; comp = float(u.group(1)) / 100 * tw * 2
    A = agg[g]; A['n'] += 1; A['weights'] += nw; A['raw'] += 2 * nw; A['comp'] += comp + 2 * tail; A['tables'] += int(tb.group(1)); A['tail'] += tail
    for i in range(3): A['tiles'][i] += int(u.group(2 + i))
    A['ok'] &= u.group(7) == 'OK'
    A['HE'] += float(s.group(3)) * nw; A['HSM'] += float(s.group(4)) * nw; A['top7'] += float(s.group(5)) * nw; A['top15'] += float(s.group(6)) * nw
    A['kurt'].append(float(s.group(1))); A['maxsd'].append(float(mx.group(1))); A['out20'] += int(s.group(2))
    per.append(dict(name=n, group=g, weights=nw, ratio_pct=float(u.group(1)), ratio_tables_pct=round(100 * (comp + int(tb.group(1))) / (2 * tw), 2),
                    tiles=[int(u.group(2)), int(u.group(3)), int(u.group(4))], memcmp=u.group(7), enc_gbs=float(u.group(5)), dec_gbs=float(u.group(6)),
                    kurt=float(s.group(1)), max_over_sd=float(mx.group(1)), H_E=float(s.group(3)), H_SM_E=float(s.group(4))))
    print('%-55s %6.2f%% (+tables %6.2f%%) tiles=%s kurt=%7.1f max/sd=%6.1f %s' % (n, per[-1]['ratio_pct'], per[-1]['ratio_tables_pct'], per[-1]['tiles'], per[-1]['kurt'], per[-1]['max_over_sd'], u.group(7)), flush=True)
summary = {}
tot = dict(raw=0, comp=0, tables=0)
for g, A in sorted(agg.items()):
    w = A['weights']
    summary[g] = dict(tensors=A['n'], weights=w, ratio_pct=round(100 * A['comp'] / A['raw'], 2),
                      ratio_with_v6_tables_pct=round(100 * (A['comp'] + A['tables']) / A['raw'], 2),
                      tiles_top7_v7_v6=A['tiles'], memcmp_all_ok=A['ok'], H_E=round(A['HE'] / w, 3), H_SM_given_E=round(A['HSM'] / w, 3),
                      Rmin_pct=round(100 * (A['HE'] + A['HSM']) / w / 16, 2), top7_cov_pct=round(A['top7'] / w, 3), top15_cov_pct=round(A['top15'] / w, 4),
                      kurt_median=sorted(A['kurt'])[len(A['kurt']) // 2], kurt_max=max(A['kurt']), max_over_sd_max=max(A['maxsd']), weights_beyond_20sd=A['out20'])
    if not g.startswith('KV') and not g.startswith('ACT'):
        tot['raw'] += A['raw']; tot['comp'] += A['comp']; tot['tables'] += A['tables']
if tot['raw']:
    summary['ALL_WEIGHTS'] = dict(ratio_pct=round(100 * tot['comp'] / tot['raw'], 2), ratio_with_v6_tables_pct=round(100 * (tot['comp'] + tot['tables']) / tot['raw'], 2))
json.dump(dict(summary=summary, per_tensor=per), open(outp, 'w'), indent=1)
print(json.dumps(summary, indent=1))
