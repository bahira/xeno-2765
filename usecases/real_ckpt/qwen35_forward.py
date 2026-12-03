#!/usr/bin/env python3
"""Reference NumPy forward pass of Qwen3.5 text models (hybrid Gated-DeltaNet +
gated full attention), written for this test from the HF `qwen3_5` architecture.

It reads raw BF16 tensors (one file per tensor, see q35_fetch.py), runs a real
prompt, checks the model with next-token accuracy / perplexity, and dumps:
  * K, V cache of every full-attention layer (BF16, post k_norm + RoPE) and Q (F32)
  * down_proj inputs (SwiGLU activations, BF16) of a few layers
  * per-layer activation outlier stats (residual stream and down_proj input)

Memory use stays under ~2 GB at T=4096 (one matrix in F32 at a time).
"""
import argparse, glob, json, math, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--weights', default='/tmp/q35/t')
ap.add_argument('--config', required=True)
ap.add_argument('--tokenizer', required=True)
ap.add_argument('--prompt', required=True, help='text file')
ap.add_argument('--tokens', type=int, default=4096)
ap.add_argument('--out', default='/tmp/q35/run')
ap.add_argument('--eval_last', type=int, default=512)
ap.add_argument('--dump_act_layers', default='0,3,15,31')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

cfg = json.load(open(args.config)); cfg = cfg.get('text_config', cfg)
D = cfg['hidden_size']; FF = cfg['intermediate_size']; NL = cfg['num_hidden_layers']
NH = cfg['num_attention_heads']; NKV = cfg['num_key_value_heads']; HD = cfg['head_dim']
EPS = cfg['rms_norm_eps']; LT = cfg['layer_types']
rp = cfg.get('rope_parameters', {}); THETA = rp.get('rope_theta', cfg.get('rope_theta', 1e7))
ROT = int(HD * rp.get('partial_rotary_factor', cfg.get('partial_rotary_factor', 1.0)))
LK, LV = cfg['linear_num_key_heads'], cfg['linear_num_value_heads']
DK, DV = cfg['linear_key_head_dim'], cfg['linear_value_head_dim']; KC = cfg['linear_conv_kernel_dim']

index = {}
for j in glob.glob(os.path.join(args.weights, '*.json')):
    for k, v in json.load(open(j)).items(): index[k] = v
def path_of(name):
    for ext in ('.bf16', '.f32'):
        p = os.path.join(args.weights, name + ext)
        if os.path.exists(p): return p, ext
    raise KeyError(name)
def W(name):
    p, ext = path_of(name)
    if ext == '.f32': a = np.fromfile(p, dtype=np.float32)
    else: a = (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return a.reshape(index[name]['shape'])
def bf16(x):  # fp32 -> bf16 bits, round-to-nearest-even
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

# Norm convention check: Qwen3.5 RMSNorm is zero-centred (x * (1 + w)).
w_in0 = W('model.layers.0.input_layernorm.weight')
ZC = abs(float(w_in0.mean())) < 0.5
print('input_layernorm[0] mean=%.3f -> %s' % (w_in0.mean(), 'x*(1+w)' if ZC else 'x*w'), flush=True)
def rms(x, w, zc=ZC):
    x = x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS))
    return x * ((1.0 + w) if zc else w)
def silu(x): return x / (1.0 + np.exp(-x))
def softplus(x): return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))

from tokenizers import Tokenizer
tok = Tokenizer.from_file(args.tokenizer)
text = open(args.prompt, encoding='utf-8').read()
ids = tok.encode(text).ids[:args.tokens]
T = len(ids); print('prompt tokens:', T, flush=True)
np.save(os.path.join(args.out, 'ids.npy'), np.array(ids, dtype=np.int32))

emb_p, _ = path_of('model.embed_tokens.weight')
emb = np.memmap(emb_p, dtype=np.uint16, mode='r').reshape(-1, D)
x = (np.asarray(emb[ids]).astype(np.uint32) << 16).view(np.float32).astype(np.float32)

inv = 1.0 / (THETA ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT))
fr = np.outer(np.arange(T, dtype=np.float64), inv); fr = np.concatenate([fr, fr], -1)
COS, SIN = np.cos(fr).astype(np.float32), np.sin(fr).astype(np.float32)
def rope(q):  # q: [T, H, HD]
    r, p = q[..., :ROT], q[..., ROT:]
    h = ROT // 2; rot = np.concatenate([-r[..., h:], r[..., :h]], -1)
    return np.concatenate([r * COS[:, None, :] + rot * SIN[:, None, :], p], -1)

def full_attn(L, h):
    pre = 'model.layers.%d.self_attn.' % L
    qg = (h @ W(pre + 'q_proj.weight').T).reshape(T, NH, 2 * HD)
    q, gate = qg[..., :HD], qg[..., HD:].reshape(T, NH * HD)
    k = (h @ W(pre + 'k_proj.weight').T).reshape(T, NKV, HD)
    v = (h @ W(pre + 'v_proj.weight').T).reshape(T, NKV, HD)
    q = rope(rms(q, W(pre + 'q_norm.weight'))); k = rope(rms(k, W(pre + 'k_norm.weight')))
    kb, vb = bf16(k), bf16(v)  # the KV cache as a BF16 engine would store it
    kb.tofile(os.path.join(args.out, 'K_L%02d.bf16' % L)); vb.tofile(os.path.join(args.out, 'V_L%02d.bf16' % L))
    q.astype(np.float32).tofile(os.path.join(args.out, 'Q_L%02d.f32' % L))
    kf = (kb.astype(np.uint32) << 16).view(np.float32); vf = (vb.astype(np.uint32) << 16).view(np.float32)
    o = np.empty((T, NH, HD), np.float32); sc = 1.0 / math.sqrt(HD); mask = np.triu(np.ones((T, T), bool), 1)
    for hh in range(NH):
        g = hh // (NH // NKV)
        s = (q[:, hh, :] @ kf[:, g, :].T) * sc; s[mask] = -np.inf
        s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
        o[:, hh, :] = s @ vf[:, g, :]
    o = o.reshape(T, NH * HD) * (1.0 / (1.0 + np.exp(-gate)))
    return o @ W(pre + 'o_proj.weight').T

def lin_attn(L, h):
    pre = 'model.layers.%d.linear_attn.' % L
    qkv = h @ W(pre + 'in_proj_qkv.weight').T                     # [T, 2*LK*DK + LV*DV]
    z = (h @ W(pre + 'in_proj_z.weight').T).reshape(T, LV, DV)
    b = h @ W(pre + 'in_proj_b.weight').T; a = h @ W(pre + 'in_proj_a.weight').T
    cw = W(pre + 'conv1d.weight')[:, 0, :]                         # [C, KC]
    pad = np.concatenate([np.zeros((KC - 1, qkv.shape[1]), np.float32), qkv], 0)
    conv = sum(pad[j:j + T] * cw[:, j] for j in range(KC)); qkv = silu(conv)
    q = qkv[:, :LK * DK].reshape(T, LK, DK); k = qkv[:, LK * DK:2 * LK * DK].reshape(T, LK, DK)
    v = qkv[:, 2 * LK * DK:].reshape(T, LV, DV)
    beta = 1.0 / (1.0 + np.exp(-b))
    g = -np.exp(W(pre + 'A_log')) * softplus(a + W(pre + 'dt_bias'))
    rep = LV // LK; q = np.repeat(q, rep, 1); k = np.repeat(k, rep, 1)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6); k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    q = q * (1.0 / math.sqrt(DK))
    S = np.zeros((LV, DK, DV), np.float32); o = np.empty((T, LV, DV), np.float32); eg = np.exp(g).astype(np.float32)
    for t in range(T):
        S *= eg[t][:, None, None]
        kt = k[t]; mem = np.einsum('hk,hkv->hv', kt, S)
        d = (v[t] - mem) * beta[t][:, None]
        S += kt[:, :, None] * d[:, None, :]
        o[t] = np.einsum('hk,hkv->hv', q[t], S)
    o = rms(o, W(pre + 'norm.weight'), zc=False) * silu(z)
    return o.reshape(T, LV * DV) @ W(pre + 'out_proj.weight').T

dump_act = set(int(s) for s in args.dump_act_layers.split(',') if s != '')
stats = []
t0 = time.time()
for L in range(NL):
    pre = 'model.layers.%d.' % L
    h = rms(x, W(pre + 'input_layernorm.weight'))
    x = x + (full_attn(L, h) if LT[L] == 'full_attention' else lin_attn(L, h))
    h = rms(x, W(pre + 'post_attention_layernorm.weight'))
    act = silu(h @ W(pre + 'mlp.gate_proj.weight').T) * (h @ W(pre + 'mlp.up_proj.weight').T)
    if L in dump_act: bf16(act).tofile(os.path.join(args.out, 'ACT_down_in_L%02d.bf16' % L))
    mo = act @ W(pre + 'mlp.down_proj.weight').T
    x = x + mo
    ra = np.abs(x); aa = np.abs(act); sd = float(act.std())
    tmax, dmax = np.unravel_index(int(ra.argmax()), ra.shape)
    st = dict(layer=L, type=LT[L], resid_absmax=float(ra.max()), resid_median_abs=float(np.median(ra)),
              resid_max_tok=int(tmax), resid_max_dim=int(dmax),
              down_in_absmax=float(aa.max()), down_in_sd=sd, down_in_max_over_sd=float(aa.max() / sd),
              down_in_frac_gt_20sd=float((aa > 20 * sd).mean()), down_out_absmax=float(np.abs(mo).max()))
    stats.append(st)
    print('L%02d %-16s |x|max=%9.1f (tok %d, dim %d) med=%.3f  down_in max/sd=%7.1f  %.1fs' % (
        L, LT[L], st['resid_absmax'], tmax, dmax, st['resid_median_abs'], st['down_in_max_over_sd'], time.time() - t0), flush=True)
json.dump(stats, open(os.path.join(args.out, 'act_stats.json'), 'w'), indent=1)

# Correctness check: next-token prediction on the last eval_last positions.
h = rms(x[-args.eval_last - 1:-1], W('model.norm.weight'))
head = 'lm_head.weight' if 'lm_head.weight' in index else 'model.embed_tokens.weight'
hp, _ = path_of(head); hm = np.memmap(hp, dtype=np.uint16, mode='r').reshape(-1, D)
V = hm.shape[0]; best = np.full(len(h), -np.inf, np.float32); arg = np.zeros(len(h), np.int64)
lse_m = np.full(len(h), -np.inf); lse_s = np.zeros(len(h)); tgt = np.array(ids[-args.eval_last:]); tl = np.zeros(len(h))
for r0 in range(0, V, 16384):
    Wc = (np.asarray(hm[r0:r0 + 16384]).astype(np.uint32) << 16).view(np.float32)
    lg = h @ Wc.T
    m = lg.max(1); i = lg.argmax(1); upd = m > best; best[upd] = m[upd]; arg[upd] = i[upd] + r0
    nm = np.maximum(lse_m, m); lse_s = lse_s * np.exp(lse_m - nm) + np.exp(lg - nm[:, None]).sum(1); lse_m = nm
    inr = (tgt >= r0) & (tgt < r0 + Wc.shape[0]); tl[inr] = lg[inr, tgt[inr] - r0]
nll = (lse_m + np.log(lse_s)) - tl
res = dict(T=T, eval_positions=int(len(h)), top1_acc=float((arg == tgt).mean()), ppl=float(np.exp(nll.mean())),
           seconds=time.time() - t0, norm='x*(1+w)' if ZC else 'x*w')
json.dump(res, open(os.path.join(args.out, 'eval.json'), 'w'), indent=1)
print('EVAL', res, flush=True)
