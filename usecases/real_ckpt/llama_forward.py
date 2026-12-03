#!/usr/bin/env python3
"""Reference NumPy forward pass for dense decoder LLMs of the Llama family
(HF `llama`, `qwen2`, `qwen3`, `mistral`): RMSNorm, GQA attention with RoPE, optional
QKV bias (qwen2), optional per-head q_norm / k_norm (qwen3), SwiGLU MLP, tied or untied
lm_head. Same inputs / outputs as qwen35_forward.py:

  * K, V cache of EVERY layer (BF16, post RoPE) and Q (F32, post RoPE)  -> K_Lxx / V_Lxx / Q_Lxx
  * down_proj inputs (SwiGLU activations, BF16) of a few layers         -> ACT_down_in_Lxx
  * per-layer activation outlier stats (act_stats.json) and next-token accuracy / perplexity
    on the last --eval_last positions (eval.json)
"""
import argparse, glob, json, math, os, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--config', required=True)
ap.add_argument('--tokenizer', required=True)
ap.add_argument('--prompt', required=True, help='text file')
ap.add_argument('--tokens', type=int, default=4096)
ap.add_argument('--out', required=True)
ap.add_argument('--eval_last', type=int, default=512)
ap.add_argument('--dump_act_layers', default='0,2,7,14,27')
ap.add_argument('--bos', type=int, default=-1, help='prepend this token id (-1: none)')
ap.add_argument('--lens', action='store_true', help='logit-lens top1 after every layer (diagnostic)')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

cfg = json.load(open(args.config)); cfg = cfg.get('text_config', cfg)
D = cfg['hidden_size']; NL = cfg['num_hidden_layers']; NH = cfg['num_attention_heads']
NKV = cfg.get('num_key_value_heads', NH); HD = cfg.get('head_dim') or D // NH
EPS = cfg['rms_norm_eps']; THETA = cfg.get('rope_theta', (cfg.get('rope_parameters') or {}).get('rope_theta', 1e4))
print('arch=%s D=%d L=%d heads=%d/%d hd=%d theta=%g' % (cfg.get('model_type'), D, NL, NH, NKV, HD, THETA), flush=True)

index = {}
for j in glob.glob(os.path.join(args.weights, '*.json')): index.update(json.load(open(j)))
def path_of(name):
    for ext in ('.bf16', '.f32'):
        p = os.path.join(args.weights, name + ext)
        if os.path.exists(p): return p, ext
    raise KeyError(name)
def has(name): return name in index
def W(name):
    p, ext = path_of(name)
    if ext == '.f32': a = np.fromfile(p, dtype=np.float32)
    else: a = (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return a.reshape(index[name]['shape'])
def bf16(x):  # fp32 -> bf16 bits, round-to-nearest-even
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def rms(x, w):
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * w
def silu(x):
    with np.errstate(over='ignore'): return x / (1.0 + np.exp(-x))  # exp overflow -> silu=0, exact
def lin(h, pre):
    y = h @ W(pre + '.weight').T
    return y + W(pre + '.bias') if has(pre + '.bias') else y

from tokenizers import Tokenizer
tok = Tokenizer.from_file(args.tokenizer)
ids = tok.encode(open(args.prompt, encoding='utf-8').read(), add_special_tokens=False).ids
if args.bos >= 0: ids = [args.bos] + ids
ids = ids[:args.tokens]; T = len(ids); print('prompt tokens:', T, flush=True)
np.save(os.path.join(args.out, 'ids.npy'), np.array(ids, dtype=np.int32))

emb = np.memmap(path_of('model.embed_tokens.weight')[0], dtype=np.uint16, mode='r').reshape(-1, D)
x = (np.asarray(emb[ids]).astype(np.uint32) << 16).view(np.float32).astype(np.float32)

inv = 1.0 / (THETA ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
fr = np.outer(np.arange(T, dtype=np.float64), inv); fr = np.concatenate([fr, fr], -1)
COS, SIN = np.cos(fr).astype(np.float32), np.sin(fr).astype(np.float32)
def rope(q):  # [T, H, HD], rotate_half convention (HF)
    h = HD // 2; rot = np.concatenate([-q[..., h:], q[..., :h]], -1)
    return q * COS[:, None, :] + rot * SIN[:, None, :]

mask = np.triu(np.ones((T, T), bool), 1)
def attn(L, h):
    pre = 'model.layers.%d.self_attn.' % L
    q = lin(h, pre + 'q_proj').reshape(T, NH, HD)
    k = lin(h, pre + 'k_proj').reshape(T, NKV, HD)
    v = lin(h, pre + 'v_proj').reshape(T, NKV, HD)
    if has(pre + 'q_norm.weight'): q = rms(q, W(pre + 'q_norm.weight')); k = rms(k, W(pre + 'k_norm.weight'))
    q = rope(q); k = rope(k)
    kb, vb = bf16(k), bf16(v)  # the KV cache as a BF16 engine would store it
    kb.tofile(os.path.join(args.out, 'K_L%02d.bf16' % L)); vb.tofile(os.path.join(args.out, 'V_L%02d.bf16' % L))
    q.astype(np.float32).tofile(os.path.join(args.out, 'Q_L%02d.f32' % L))
    kf = (kb.astype(np.uint32) << 16).view(np.float32); vf = (vb.astype(np.uint32) << 16).view(np.float32)
    o = np.empty((T, NH, HD), np.float32); sc = 1.0 / math.sqrt(HD)
    for hh in range(NH):
        g = hh // (NH // NKV)
        s = (q[:, hh, :] @ kf[:, g, :].T) * sc; s[mask] = -np.inf
        s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
        o[:, hh, :] = s @ vf[:, g, :]
    return lin(o.reshape(T, NH * HD), pre + 'o_proj')

def evaluate(x):
    h = rms(x[-args.eval_last - 1:-1], W('model.norm.weight'))
    head = 'lm_head.weight' if has('lm_head.weight') else 'model.embed_tokens.weight'
    hm = np.memmap(path_of(head)[0], dtype=np.uint16, mode='r').reshape(-1, D)
    V = hm.shape[0]; best = np.full(len(h), -np.inf, np.float32); arg = np.zeros(len(h), np.int64)
    lse_m = np.full(len(h), -np.inf); lse_s = np.zeros(len(h)); tgt = np.array(ids[-args.eval_last:]); tl = np.zeros(len(h))
    for r0 in range(0, V, 16384):
        Wc = (np.asarray(hm[r0:r0 + 16384]).astype(np.uint32) << 16).view(np.float32)
        lg = h @ Wc.T
        m = lg.max(1); i = lg.argmax(1); upd = m > best; best[upd] = m[upd]; arg[upd] = i[upd] + r0
        nm = np.maximum(lse_m, m); lse_s = lse_s * np.exp(lse_m - nm) + np.exp(lg - nm[:, None]).sum(1); lse_m = nm
        inr = (tgt >= r0) & (tgt < r0 + Wc.shape[0]); tl[inr] = lg[inr, tgt[inr] - r0]
    nll = (lse_m + np.log(lse_s)) - tl
    return arg, nll

dump_act = set(int(s) for s in args.dump_act_layers.split(',') if s != '')
stats = []; t0 = time.time()
for L in range(NL):
    pre = 'model.layers.%d.' % L
    x = x + attn(L, rms(x, W(pre + 'input_layernorm.weight')))
    h = rms(x, W(pre + 'post_attention_layernorm.weight'))
    act = silu(h @ W(pre + 'mlp.gate_proj.weight').T) * (h @ W(pre + 'mlp.up_proj.weight').T)
    if L in dump_act: bf16(act).tofile(os.path.join(args.out, 'ACT_down_in_L%02d.bf16' % L))
    mo = act @ W(pre + 'mlp.down_proj.weight').T
    x = x + mo
    ra = np.abs(x); aa = np.abs(act); sd = float(act.std())
    tmax, dmax = np.unravel_index(int(ra.argmax()), ra.shape)
    st = dict(layer=L, type='full_attention', resid_absmax=float(ra.max()), resid_median_abs=float(np.median(ra)),
              resid_max_tok=int(tmax), resid_max_dim=int(dmax),
              down_in_absmax=float(aa.max()), down_in_sd=sd, down_in_max_over_sd=float(aa.max() / sd),
              down_in_frac_gt_20sd=float((aa > 20 * sd).mean()), down_out_absmax=float(np.abs(mo).max()))
    stats.append(st)
    if args.lens:
        la, ln = evaluate(x); st['lens_top1'] = float((la == np.array(ids[-args.eval_last:])).mean()); st['lens_ppl'] = float(np.exp(ln.mean()))
        print('    lens top1=%.3f ppl=%.1f' % (st['lens_top1'], st['lens_ppl']), flush=True)
    print('L%02d |x|max=%9.1f (tok %d, dim %d) med=%.3f  down_in max/sd=%7.1f  %.1fs' % (
        L, st['resid_absmax'], tmax, dmax, st['resid_median_abs'], st['down_in_max_over_sd'], time.time() - t0), flush=True)
json.dump(stats, open(os.path.join(args.out, 'act_stats.json'), 'w'), indent=1)

arg, nll = evaluate(x)
tgt = np.array(ids[-args.eval_last:])
res = dict(T=T, eval_positions=int(len(arg)), top1_acc=float((arg == tgt).mean()), ppl=float(np.exp(nll.mean())),
           seconds=time.time() - t0, arch=cfg.get('model_type'), lm_head='lm_head.weight' if has('lm_head.weight') else 'model.embed_tokens.weight (tied)')
json.dump(res, open(os.path.join(args.out, 'eval.json'), 'w'), indent=1)
print('EVAL', res, flush=True)
