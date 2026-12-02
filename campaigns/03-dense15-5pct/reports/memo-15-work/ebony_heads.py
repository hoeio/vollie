#!/usr/bin/env python3
"""memo-15 (Ebony): host screen of a static attention-head rule on a served Q4_0 file.

Rule: a fixed set of heads (chosen once per model from wikitext-2 TRAIN) has its output replaced by a constant
vector (its calibration mean). At decode those heads' q rows (and k, v rows when a whole kv group is in the set)
are contiguous row ranges that are never read. Float32 numpy forward pass, activations in float: a screen, NOT
llama-perplexity. Protocol as llama-perplexity: chunks of 512, the last 255 positions scored; the rule is applied
at every position (context half too).

usage: ebony_heads.py <model.gguf> <test ids> <train ids> <n_test_chunks> <n_calib_chunks>
Every output is *host*.
"""
import os, sys, re, time, numpy as np, gguf
from gguf.quants import dequantize

path, tokf, calf, N, NC = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
C, H2 = 512, 256
r = gguf.GGUFReader(path)
T = {t.name: t for t in r.tensors}
def meta(k): return r.fields[k].parts[-1][0]
L, d, nh, nkv = (int(meta('llama.' + k)) for k in ('block_count', 'embedding_length', 'attention.head_count', 'attention.head_count_kv'))
eps = float(meta('llama.attention.layer_norm_rms_epsilon'))
base = float(meta('llama.rope.freq_base')) if 'llama.rope.freq_base' in r.fields else 10000.0
add_bos = bool(meta('tokenizer.ggml.add_bos_token')) if 'tokenizer.ggml.add_bos_token' in r.fields else True
bos = int(meta('tokenizer.ggml.bos_token_id'))
hd, rep = d // nh, nh // nkv
def W(name): t = T[name]; return dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32, copy=False)
def load(f, n, c):
    ids = np.array([int(x) for x in re.findall(r'-?\d+', open(f).read())], dtype=np.int64)
    t = ids[:n * c].reshape(n, c).copy()
    if add_bos: t[:, 0] = bos
    return t
toks, ctoks = load(tokf, N, C), load(calf, NC, H2)

def norm(x, w): return x * (w / np.sqrt((x * x).mean(-1, keepdims=True) + eps)).astype(np.float32)
def mm(x, w): return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])
inv = (base ** (-np.arange(0, hd, 2) / hd)).astype(np.float64)
def rope(x):
    a = np.arange(x.shape[1], dtype=np.float64)[:, None] * inv[None, :]
    c, s = np.cos(a).astype(np.float32)[None, :, None, :], np.sin(a).astype(np.float32)[None, :, None, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    o = np.empty_like(x); o[..., 0::2] = x0 * c - x1 * s; o[..., 1::2] = x0 * s + x1 * c
    return o
def heads(x, an, wq, wk, wv):                        # -> per-head outputs (n, T, nh, hd), attention weight on position 0
    h = norm(x, an); n, Tn = x.shape[0], x.shape[1]
    q = rope(mm(h, wq).reshape(n, Tn, nh, hd)).transpose(0, 2, 1, 3)           # (n, nh, T, hd): batched BLAS below
    k = np.repeat(rope(mm(h, wk).reshape(n, Tn, nkv, hd)), rep, axis=2).transpose(0, 2, 3, 1)
    v = np.repeat(mm(h, wv).reshape(n, Tn, nkv, hd), rep, axis=2).transpose(0, 2, 1, 3)
    s = (q @ k) / np.float32(np.sqrt(hd))
    s += np.where(np.arange(Tn)[None, :] > np.arange(Tn)[:, None], -np.inf, 0).astype(np.float32)
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
    return np.ascontiguousarray((s @ v).transpose(0, 2, 1, 3)), s[:, :, 1:, 0].mean((0, 2))
def silu(x): return x / (1 + np.exp(-x))
def ffn(x, fn, wg, wu, wd, ud=False, cn=None):
    h = norm(x, fn); u = mm(h, wu); z = silu(mm(h, wg)) * u
    if isinstance(ud, tuple):                        # ('d', keep, weighted): down columns by |h| or |h| x ||down column|| (WINA's score)
        a = np.abs(z) * cn if ud[2] else np.abs(z); k = int(round(ud[1] * a.shape[-1])); z = z * (a >= -np.partition(-a, k - 1, axis=-1)[..., k - 1:k])
    elif ud:                                         # UD as memo-13: drop 30 % by |up|, then keep the top half by |h|
        a = np.abs(u); k = int(round(0.7 * a.shape[-1])); z = z * (a >= -np.partition(-a, k - 1, axis=-1)[..., k - 1:k])
        a = np.abs(z); k = int(round(0.5 * a.shape[-1])); z = z * (a >= -np.partition(-a, k - 1, axis=-1)[..., k - 1:k])
    return mm(z, wd)
def layer(l): b = f'blk.{l}.'; return [W(b + s + '.weight') for s in ('attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_down')]

# pass 1: calibration on TRAIN text, dense. Per head: constant c (mean output, positions >= 1), score = energy of
# o_h (z_h - c_h) relative to the residual's energy at that layer, share of attention on position 0.
t0 = time.time()
emb = W('token_embd.weight'); x = emb[ctoks]
cst, score, sink = np.zeros((L, nh, hd), np.float32), np.zeros((L, nh)), np.zeros((L, nh))
for l in range(L):
    an, wq, wk, wv, wo, fn, wg, wu, wd = layer(l)
    z, sink[l] = heads(x, an, wq, wk, wv)
    cst[l] = z[:, 1:].mean((0, 1)); dev = (z - cst[l])[:, 1:].reshape(-1, nh, hd); xe = float((x[:, 1:] ** 2).sum(-1).mean())
    for h in range(nh):
        oh = wo[:, h * hd:(h + 1) * hd]; score[l, h] = float(((dev[:, h] @ oh.T) ** 2).sum(-1).mean()) / xe
    x = x + mm(z.reshape(*x.shape[:2], d), wo); x = x + ffn(x, fn, wg, wu, wd)
    print(f'calib layer {l} {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
order = np.argsort(score, axis=None)                 # global, cheapest first
def gset(f):
    m = np.zeros(L * nh, bool); m[order[:int(round(f * L * nh))]] = True; return m.reshape(L, nh)
def lset(f):
    m = np.zeros((L, nh), bool)
    for l in range(L): m[l, np.argsort(score[l])[:int(round(f * nh))]] = True
    return m
def saved(m):                                        # share of the body's weights never read at decode
    body = L * (2 * d * d + 2 * nkv * hd * d) + sum(int(np.prod(T[f'blk.{l}.ffn_{s}.weight'].shape)) for l in range(L) for s in ('gate', 'up', 'down'))
    grp = m.reshape(L, nkv, rep).all(-1).sum()
    return (m.sum() * hd * d + grp * 2 * hd * d) / body
# variants: name -> (mask, zero instead of the constant, UD in the FFN)
V = {'dense': (gset(0), False, False), 'UD': (gset(0), False, True)}
for f in (5, 10, 20, 30): V[f'H{f:02d}'] = (gset(f / 100), False, False)
if 'llama2' in path: V.update({'H15': (gset(.15), False, False), 'Z10': (gset(.10), True, False)})   # zero-instead-of-constant control, one subject
V.update({'UD+H10': (gset(.10), False, True),
          'D50': (gset(0), False, ('d', .5, 0)), 'D50w': (gset(0), False, ('d', .5, 1)), 'D35w': (gset(0), False, ('d', .35, 1))})
if os.environ.get('HEADS_V') == 'L':                 # second criterion: the same share of heads in every layer (lowest score per layer)
    V = {'dense': V['dense'], 'L05': (lset(.0625), False, False), 'L10': (lset(.125), False, False), 'L20': (lset(.1875), False, False)}

# pass 2: TEST chunks, every variant
xs = {v: emb[toks].copy() for v in V}; del emb
for l in range(L):
    an, wq, wk, wv, wo, fn, wg, wu, wd = layer(l)
    cn = np.linalg.norm(wd, axis=0)
    for v, (m, zero, ud) in V.items():
        z, _ = heads(xs[v], an, wq, wk, wv)
        if m[l].any(): z[:, :, m[l]] = 0 if zero else cst[l][m[l]]
        xs[v] += mm(z.reshape(N, C, d), wo); xs[v] += ffn(xs[v], fn, wg, wu, wd, ud, cn)
    print(f'test layer {l} {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
on, wout = W('output_norm.weight'), W('output.weight')
tgt = toks[:, H2 + 1:]; res = {}
for v in V:
    lg = mm(norm(xs[v][:, H2:-1], on), wout).astype(np.float64); lg -= lg.max(-1, keepdims=True)
    res[v] = (np.log(np.exp(lg).sum(-1)) - np.take_along_axis(lg, tgt[..., None], -1)[..., 0]).mean(1)
dn = res['dense']
print(f'model {path.split("/")[-1]} L {L} heads {nh} kv heads {nkv} test chunks {N} scored {N * (H2 - 1)} calib tokens {NC * H2} add_bos {add_bos}')
print('dense running PPL per chunk:', ' '.join(f'{np.exp(dn[:i + 1].mean()):.4f}' for i in range(N)))
for v, (m, zero, ud) in V.items():
    dl = res[v] - dn; se = dl.std(ddof=1) / np.sqrt(N)
    per = ' '.join(str(int(c)) for c in m.sum(1))
    print(f'{v:7s} PPL {np.exp(res[v].mean()):8.4f} ratio {np.exp(dl.mean()):.4f} +-{se:.4f}  heads {int(m.sum()):4d}  body weights not read {saved(m):.4f}  mean sink share of set {sink[m].mean() if m.any() else 0:.3f}  per layer: {per}')
print(f'sink share (attention on position 0), all heads: mean {sink.mean():.3f}; heads above 0.9: {(sink > .9).mean():.3f}; above 0.99: {(sink > .99).mean():.3f}')
np.savez(path.split('/')[-1] + ('.L' if os.environ.get('HEADS_V') else '') + '.heads.npz', score=score, sink=sink)
