#!/usr/bin/env python3
"""memo-15 (Tom): sidecar tables for patch 0014 (E-T31, E-T32). Every output is *host*.

Pass 1 of ebony_heads.py unchanged (float32 numpy forward pass on wikitext-2 TRAIN ids, dense), then writes:
  <out>.heads.bin  E-T32, Ebony's per-layer criterion (lset): the K lowest-score heads of every layer and their
                   calibration mean output (positions >= 1). int32 L, nh, hd, K; per layer int32[K] heads, float32[K*hd].
  <out>.dcn.bin    E-T31, WINA's column norm of ffn_down (norm over the output dim of each input column, as
                   ebony_heads.py: np.linalg.norm(wd, axis=0)). int32 L, n_ff; float32[L*n_ff].
usage: tom_sidecar.py <model.gguf> <train ids> <n_calib_chunks> <out prefix> [K=2] [ebony .heads.npz to check scores]
"""
import sys, re, time, numpy as np, gguf
from gguf.quants import dequantize

path, calf, NC, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
K = int(sys.argv[5]) if len(sys.argv) > 5 else 2
H2 = 256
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
ids = np.array([int(x) for x in re.findall(r'-?\d+', open(calf).read())], dtype=np.int64)
ctoks = ids[:NC * H2].reshape(NC, H2).copy()
if add_bos: ctoks[:, 0] = bos

def norm(x, w): return x * (w / np.sqrt((x * x).mean(-1, keepdims=True) + eps)).astype(np.float32)
def mm(x, w): return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])
inv = (base ** (-np.arange(0, hd, 2) / hd)).astype(np.float64)
def rope(x):
    a = np.arange(x.shape[1], dtype=np.float64)[:, None] * inv[None, :]
    c, s = np.cos(a).astype(np.float32)[None, :, None, :], np.sin(a).astype(np.float32)[None, :, None, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    o = np.empty_like(x); o[..., 0::2] = x0 * c - x1 * s; o[..., 1::2] = x0 * s + x1 * c
    return o
def heads(x, an, wq, wk, wv):
    h = norm(x, an); n, Tn = x.shape[0], x.shape[1]
    q = rope(mm(h, wq).reshape(n, Tn, nh, hd)).transpose(0, 2, 1, 3)
    k = np.repeat(rope(mm(h, wk).reshape(n, Tn, nkv, hd)), rep, axis=2).transpose(0, 2, 3, 1)
    v = np.repeat(mm(h, wv).reshape(n, Tn, nkv, hd), rep, axis=2).transpose(0, 2, 1, 3)
    s = (q @ k) / np.float32(np.sqrt(hd))
    s += np.where(np.arange(Tn)[None, :] > np.arange(Tn)[:, None], -np.inf, 0).astype(np.float32)
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
    return np.ascontiguousarray((s @ v).transpose(0, 2, 1, 3))
def silu(x): return x / (1 + np.exp(-x))
def layer(l): b = f'blk.{l}.'; return [W(b + s + '.weight') for s in ('attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_down')]

t0 = time.time()
x = W('token_embd.weight')[ctoks]
cst, score, cn = np.zeros((L, nh, hd), np.float32), np.zeros((L, nh)), []
for l in range(L):
    an, wq, wk, wv, wo, fn, wg, wu, wd = layer(l)
    z = heads(x, an, wq, wk, wv)
    cst[l] = z[:, 1:].mean((0, 1)); dev = (z - cst[l])[:, 1:].reshape(-1, nh, hd); xe = float((x[:, 1:] ** 2).sum(-1).mean())
    for h in range(nh):
        oh = wo[:, h * hd:(h + 1) * hd]; score[l, h] = float(((dev[:, h] @ oh.T) ** 2).sum(-1).mean()) / xe
    x = x + mm(z.reshape(*x.shape[:2], d), wo)
    hn = norm(x, fn); x = x + mm(silu(mm(hn, wg)) * mm(hn, wu), wd)
    cn.append(np.linalg.norm(wd, axis=0).astype(np.float32))
    print(f'calib layer {l} {time.time() - t0:.0f}s', file=sys.stderr, flush=True)

sel = np.stack([np.sort(np.argsort(score[l])[:K]) for l in range(L)]).astype(np.int32)   # lset(K / nh)
with open(out + '.heads.bin', 'wb') as f:
    np.array([L, nh, hd, K], np.int32).tofile(f)
    for l in range(L): sel[l].tofile(f); cst[l][sel[l]].astype(np.float32).tofile(f)
cn = np.stack(cn)
with open(out + '.dcn.bin', 'wb') as f:
    np.array([L, cn.shape[1]], np.int32).tofile(f); cn.tofile(f)
print(f'model {path.split("/")[-1]} L {L} nh {nh} nkv {nkv} hd {hd} K {K} calib tokens {NC * H2}')
print('heads per layer:', ' '.join(f'{a},{b}' for a, b in sel[:, :2]) if K >= 2 else sel.ravel())
if len(sys.argv) > 6:                                  # same pass as Ebony's, so the scores must match hers
    e = np.load(sys.argv[6])['score']
    print(f'max |score - ebony| / max score: {np.abs(e - score).max() / np.abs(e).max():.2e}; same heads: {all(set(sel[l]) == set(np.argsort(e[l])[:K]) for l in range(L))}')
