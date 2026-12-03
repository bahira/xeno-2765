#!/usr/bin/env python3
"""Hölder KV-page pruning (docs/XENO_WILD.md section D) evaluated on a REAL KV cache.

Metadata: for each 64-token page, each KV head and each dimension, one byte = the max
BF16 exponent e of K in that page. Upper bound of any score in the page for query q:
    u = sum_d |q_d| * 2^(e_d + 1 - 127) / sqrt(head_dim)
(|K_d| < 2^(e_d+1-127) holds for every BF16 value with exponent field e_d.)

For each simulated decode step (query at position t, causal over keys 0..t) we test:
  doc     : prune if u < gmax - 0.5, gmax = exact max score (oracle, as in XENO_WILD D)
  safe    : prune if u < gmax - tau, tau = ln(t / eps), eps = 1e-3  => pruned mass <= eps
  online  : as safe, but gmax replaced by a lower bound computed only from the always-kept
            pages (sink page 0 + current page + previous page) -> deployable, no oracle
Measured: pruned page fraction, attention mass removed, relative error of the attention
output (renormalised softmax over kept tokens), and the bound slack u - max score.

Two bounds are compared with the same three rules:
  holder : the XENO_WILD D metadata above (1 byte / dim / page, sign-free L1 bound)
  minmax : signed per-dimension interval [kmin_d, kmax_d] of the page (Quest-style,
           2 BF16 / dim / page), u = sum_d max(q_d kmin_d, q_d kmax_d) / sqrt(head_dim)
"""
import argparse, glob, json, math, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='/tmp/q35/run')
ap.add_argument('--nh', type=int, default=16); ap.add_argument('--nkv', type=int, default=4)
ap.add_argument('--hd', type=int, default=256); ap.add_argument('--page', type=int, default=64)
ap.add_argument('--queries', type=int, default=64, help='decode positions sampled in the 2nd half')
ap.add_argument('--eps', type=float, default=1e-3)
args = ap.parse_args()
P, HD = args.page, args.hd
ids = np.load(os.path.join(args.run, 'ids.npy')); T = len(ids)
qpos = np.unique(np.linspace(T // 2, T - 1, args.queries).astype(int))
res = {}
for kf in sorted(glob.glob(os.path.join(args.run, 'K_L*.bf16'))):
    L = int(re.search(r'K_L(\d+)', kf).group(1))
    Kb = np.fromfile(kf, np.uint16).reshape(T, args.nkv, HD)
    V = (np.fromfile(kf.replace('K_L', 'V_L'), np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(T, args.nkv, HD)
    K = (Kb.astype(np.uint32) << 16).view(np.float32)
    Q = np.fromfile(os.path.join(args.run, 'Q_L%02d.f32' % L), np.float32).reshape(T, args.nh, HD)
    NP = (T + P - 1) // P
    E = ((Kb >> 7) & 0xFF).astype(np.int32)
    Emax = np.zeros((NP, args.nkv, HD), np.int32)
    for p in range(NP): Emax[p] = E[p * P:(p + 1) * P].max(0)
    Kup = np.ldexp(1.0, Emax + 1 - 127).astype(np.float64)        # per-dim |K| bound
    # K channel outliers: how much of the bound budget comes from the top-8 dims
    kabs = np.abs(K).max(0)                                           # [nkv, HD]
    top8 = np.sort(kabs, -1)[:, -8:].sum(-1) / kabs.sum(-1)
    Kmin = np.zeros((NP, args.nkv, HD), np.float64); Kmax = np.zeros((NP, args.nkv, HD), np.float64)
    for p in range(NP): Kmin[p] = K[p * P:(p + 1) * P].min(0); Kmax[p] = K[p * P:(p + 1) * P].max(0)
    modes = [(b, m) for b in ('holder', 'minmax') for m in ('doc', 'safe', 'online')]
    acc = {bm: dict(pruned=0, cand=0, mass=[], err=[]) for bm in modes}
    slack = {'holder': [], 'minmax': []}
    need = {0.99: [], 0.999: []}   # oracle: fraction of pages needed to keep that attention mass
    sc = 1.0 / math.sqrt(HD)
    for t in qpos:
        cur = t // P
        for h in range(args.nh):
            g = h // (args.nh // args.nkv)
            q = Q[t, h].astype(np.float64)
            s = (K[:t + 1, g].astype(np.float64) @ q) * sc
            gmax = s.max(); w = np.exp(s - gmax); Z = w.sum(); o = (w[:, None] * V[:t + 1, g]).sum(0) / Z
            U = {'holder': (Kup[:cur, g] @ np.abs(q)) * sc,          # full pages strictly before current
                 'minmax': np.maximum(Kmin[:cur, g] * q, Kmax[:cur, g] * q).sum(-1) * sc}
            pm = np.array([s[p * P:(p + 1) * P].max() for p in range(cur)])
            for b in U: slack[b].extend((U[b] - pm).tolist())
            pmass = np.sort(np.add.reduceat(w, np.arange(0, t + 1, P)) / Z)[::-1]; cm = np.cumsum(pmass)
            for k in need: need[k].append((int(np.searchsorted(cm, k)) + 1) / len(pmass))
            keep_idx = [0, cur - 1] if cur >= 2 else list(range(cur))
            kept_s = np.concatenate([s[cur * P:t + 1]] + [s[p * P:(p + 1) * P] for p in keep_idx if p >= 0])
            glb = kept_s.max()
            tau = math.log(max(t, 2) / args.eps)
            for (b, m) in modes:
                thr = {'doc': gmax - 0.5, 'safe': gmax - tau, 'online': glb - tau}[m]
                pr = U[b] < thr
                if m == 'online' and cur >= 1: pr[0] = False
                if cur >= 2 and m == 'online': pr[cur - 1] = False
                acc[(b, m)]['cand'] += cur; acc[(b, m)]['pruned'] += int(pr.sum())
                mask = np.ones(t + 1, bool)
                for p in np.nonzero(pr)[0]: mask[p * P:(p + 1) * P] = False
                mass = 1.0 - w[mask].sum() / Z
                o2 = (w[mask, None] * V[:t + 1, g][mask]).sum(0) / w[mask].sum()
                acc[(b, m)]['mass'].append(mass); acc[(b, m)]['err'].append(float(np.linalg.norm(o2 - o) / (np.linalg.norm(o) + 1e-30)))
    out = {'k_top8dims_share_of_absmax_sum': [round(float(x), 3) for x in top8],
           'k_absmax': round(float(np.abs(K).max()), 2),
           'oracle_pages_for_99pct_mass': round(float(np.mean(need[0.99])), 3),
           'oracle_pages_for_99.9pct_mass': round(float(np.mean(need[0.999])), 3)}
    for b in slack:
        out[b + '_slack_median'] = round(float(np.median(slack[b])), 2); out[b + '_slack_p10'] = round(float(np.percentile(slack[b], 10)), 2)
    for (b, m), a in acc.items():
        out[b + '/' + m] = dict(pruned_pct=round(100.0 * a['pruned'] / max(a['cand'], 1), 2),
                      mass_lost_max=float('%.3g' % max(a['mass'])), mass_lost_mean=float('%.3g' % np.mean(a['mass'])),
                      out_rel_err_max=float('%.3g' % max(a['err'])), out_rel_err_mean=float('%.3g' % np.mean(a['err'])))
    res['L%02d' % L] = out
    print('L%02d' % L, json.dumps(out), flush=True)
json.dump(dict(T=T, page=P, queries=len(qpos), per_layer=res), open(os.path.join(args.run, 'holder_eval.json'), 'w'), indent=1)
