#!/usr/bin/env python3
"""memo-20 (Ebony): host screen of STATIC reformulations of the attention block and of the block order.

A float32 forward pass (PyTorch on Metal; statistics in numpy) of a served llama-architecture Q4_0 GGUF (weights dequantised from the file, activations
in float: NOT llama.cpp's numerics; a screen, not the gate). llama-perplexity's protocol: chunks of 512, the first 256
are context, 255 positions scored. Unlike memo-13's ebony_seqsel.py, every variant runs the WHOLE chunk under its rule
(context included), because a static rule also changes the context's K/V.

Rules (all static: the same set at every position, so batch size and lookahead width cannot change them):
  QKg<p>  drop p % of the RoPE pairs of q/k, ranked per layer by E[q_pair^2] * E[k_pair^2] on a calibration chunk
          (wikitext-2 TRAIN; the ranking is the sidecar). Saves p % of the rows of attn_q and attn_k, in place.
  QKu50   the same, 50 % per KV head instead of per layer.
  QKw50   50 % per layer, ranked by weight row norms only (no calibration text, no sidecar).
  V25     drop 25 % of the value dimensions per layer, ranked by E[v^2] * |W_o column|^2. Saves rows of attn_v.
  PAR<a>  "parallel block": the FFN reads the residual from BEFORE the attention of its own layer, in the last
          a/4 of the layers (PAR4 = every layer). x_out = x + Attn(x) + FFN(x). Saves no byte; it removes the
          dependency of gate|up on o (two forced joins per layer instead of four in the row-split lane).
  A<l>[-<l>..]  skip the attention sublayer of the named layers (no q, k, v, o read, no attention, two joins fewer); Aall = each layer alone.
  QKtop   drop every q/k pair in the last quarter of the layers (uniform causal attention there; HARP's form).
  QV      QKg50 and V25 together.
usage: <python with torch and gguf> -I -B ebony_att20.py <model.gguf> <train.ids> <test.ids> <n_test_chunks> [variants,comma]
(on this laptop: pyenv 3.11.9 has torch; gguf-py is taken from the 3.8.12 site-packages by the GGUF_PY path below)
Every number printed is *host*.
"""
import os, re, sys, time, numpy as np, torch
sys.path.append(os.environ.get('GGUF_PY', os.path.expanduser('~/.pyenv/versions/3.8.12/lib/python3.8/site-packages')))
import gguf
from gguf.quants import dequantize

path, calf, tokf, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
C, H2, NC = 512, 256, 1
r = gguf.GGUFReader(path)
T = {t.name: t for t in r.tensors}
def meta(k): return r.fields[k].parts[-1][0]
L, d, nh, nkv = (int(meta('llama.' + k)) for k in ('block_count', 'embedding_length', 'attention.head_count', 'attention.head_count_kv'))
eps = float(meta('llama.attention.layer_norm_rms_epsilon'))
base = float(meta('llama.rope.freq_base')) if 'llama.rope.freq_base' in r.fields else 10000.0
add_bos = bool(meta('tokenizer.ggml.add_bos_token')) if 'tokenizer.ggml.add_bos_token' in r.fields else True
bos = int(meta('tokenizer.ggml.bos_token_id'))
hd, rep, npair = d // nh, nh // nkv, d // nh // 2
dev = os.environ.get('ATT_DEV') or ('mps' if torch.backends.mps.is_available() else 'cpu')
def W(name): return torch.from_numpy(dequantize(np.asarray(T[name].data), T[name].tensor_type).astype(np.float32)).to(dev)
def ids(f, n):
    a = [int(x) for x in re.findall(r'-?\d+', open(f).read())]              # ids made with --no-bos
    a = np.array(([bos] if add_bos else []) + a, dtype=np.int64)[:n * C].reshape(n, C).copy()   # llama-perplexity's chunks
    if add_bos: a[:, 0] = bos
    return a
toks = np.concatenate([ids(calf, NC), ids(tokf, N)])            # chunk 0 = calibration (train), 1.. = test

VAR = {'dense': {}, 'QKg10': {'qk': ('g', .10)}, 'QKg25': {'qk': ('g', .25)}, 'QKg50': {'qk': ('g', .5)}, 'QKg75': {'qk': ('g', .75)},
       'QKu50': {'qk': ('u', .5)}, 'QKw50': {'qk': ('w', .5)}, 'V25': {'v': .25},
       'PAR1': {'par': 1}, 'PAR2': {'par': 2}, 'PAR4': {'par': 4},
       'QKtop': {'qk': ('top', 1.0)}, 'QV': {'qk': ('g', .5), 'v': .25}}
for a_ in (sys.argv[5].split(',') if len(sys.argv) > 5 else []):          # A3 or A3-17-29: skip these layers' attention sublayers
    if a_ == 'Aall': VAR.update({f'A{i}': {'askip': {i}} for i in range(L)})
    elif a_[0] == 'A': VAR[a_] = {'askip': {int(i) for i in a_[1:].split('-')}}
if len(sys.argv) > 5: VAR = {k: VAR[k] for k in VAR if k == 'dense' or k in sys.argv[5].split(',') or (k[0] == 'A' and 'Aall' in sys.argv[5])}

def norm(x, w): return x * (w / torch.sqrt((x * x).mean(-1, keepdim=True) + eps))
def mm(x, w): return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])
silu = torch.nn.functional.silu
ang = np.arange(C, dtype=np.float64)[:, None] * (base ** (-np.arange(0, hd, 2) / hd))[None, :]
cs, sn = (torch.from_numpy(f(ang).astype(np.float32))[None, :, None, :].to(dev) for f in (np.cos, np.sin))
def rope(x):                                       # x (n, C, heads, hd), adjacent pairs (ggml_rope_ext mode 0)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cs - b * sn, a * sn + b * cs], -1).reshape(x.shape)
causal = torch.triu(torch.full((C, C), float('-inf')), 1).to(dev)
def attn(q, k, v):                                 # q (n,C,nh,hd); k, v (n,C,nkv,hd) -> (n,C,d)
    k = k.repeat_interleave(rep, 2).permute(0, 2, 3, 1); v = v.repeat_interleave(rep, 2).permute(0, 2, 1, 3)
    s = torch.softmax(q.permute(0, 2, 1, 3) @ k / np.sqrt(hd) + causal, -1)
    return (s @ v).permute(0, 2, 1, 3).reshape(q.shape[0], C, d)
def keepmask(imp, drop, per_row):                  # imp (rows, n): True = keep; drop the share `drop` with the smallest imp
    if per_row:
        k = int(round(drop * imp.shape[1])); return imp >= np.partition(imp, k, axis=1)[:, k:k + 1]
    k = int(round(drop * imp.size)); return imp >= np.partition(imp.ravel(), k)[k]

emb = W('token_embd.weight')
x = {v: emb[torch.from_numpy(toks if v == 'dense' else toks[NC:]).to(dev)].clone() for v in VAR}
del emb
saved = {v: [0.0, 0.0] for v in VAR}               # [bytes of q|k|v rows not read, total body bytes] in weights
t0 = time.time()
for l in range(L):
    b = f'blk.{l}.'
    an, wq, wk, wv, wo = (W(b + n) for n in ('attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight'))
    fn, wg, wu, wd = (W(b + n) for n in ('ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight'))
    body = sum(w.numel() for w in (wq, wk, wv, wo, wg, wu, wd)); cpu = lambda t: t.cpu().double().numpy()
    pe = lambda a: (a * a).reshape(*a.shape[:-1], npair, 2).sum(-1)       # pair energy
    # calibration statistics from the dense stream's chunk 0
    h0 = norm(x['dense'][:NC], an)
    eq = cpu(pe(mm(h0, wq).reshape(-1, nh, hd)).mean(0).reshape(nkv, rep, npair).sum(1))   # (nkv, npair)
    ek = cpu(pe(mm(h0, wk).reshape(-1, nkv, hd)).mean(0))
    ev = cpu((mm(h0, wv).reshape(-1, nkv, hd) ** 2).mean(0))                               # (nkv, hd)
    imp = {'c': eq * ek,
           'w': cpu(((wq * wq).sum(1).reshape(nh, npair, 2).sum(-1)).reshape(nkv, rep, npair).sum(1) * (wk * wk).sum(1).reshape(nkv, npair, 2).sum(-1))}
    impv = ev * cpu((wo * wo).sum(0).reshape(nkv, rep, hd).sum(1))
    tm = lambda m: torch.from_numpy(m.astype(np.float32)).to(dev)
    for v, o in VAR.items():
        xv = x[v]; h = norm(xv, an); n = xv.shape[0]
        if l in o.get('askip', ()):                                    # the attention sublayer is not run: x passes through
            saved[v][0] += wq.numel() + wk.numel() + wv.numel() + wo.numel(); saved[v][1] += body
            hf = norm(xv, fn); x[v] = xv + mm(silu(mm(hf, wg)) * mm(hf, wu), wd); continue
        q, k, vv = mm(h, wq).reshape(n, C, nh, hd), mm(h, wk).reshape(n, C, nkv, hd), mm(h, wv).reshape(n, C, nkv, hd)
        if 'qk' in o:
            kind, drop = o['qk']
            if kind == 'top': m = np.full((nkv, npair), l < L - L // 4)
            else: m = keepmask(imp['w' if kind == 'w' else 'c'], drop, kind == 'u')     # (nkv, npair)
            q = q * tm(np.repeat(np.repeat(m, 2, axis=1), rep, axis=0))[None, None]
            saved[v][0] += (1 - m.mean()) * (wq.numel() + wk.numel())
        if 'v' in o:
            m = keepmask(impv, o['v'], False)
            vv = vv * tm(m)[None, None]
            saved[v][0] += (1 - m.mean()) * wv.numel()
        saved[v][1] += body
        da = mm(attn(rope(q), rope(k), vv), wo)
        par = 'par' in o and l >= L - o['par'] * L // 4
        hf = norm(xv if par else xv + da, fn)
        x[v] = xv + da + mm(silu(mm(hf, wg)) * mm(hf, wu), wd)
    del wq, wk, wv, wo, wg, wu, wd
    # Metal under memory pressure returns zeros or garbage without raising (the 2026-12-09 Llama-2 runs: 'Insufficient Memory'
    # command-buffer errors on stderr, dense PPL = vocabulary size). Stop at the first layer where the dense stream is dead.
    xd = x['dense']; assert bool(torch.isfinite(xd).all()) and float(xd.abs().max()) > 0, f'dense stream dead after layer {l}: Metal out of memory? rerun alone or with ATT_DEV=cpu'
    if dev == 'mps': torch.mps.empty_cache()
    print(f'layer {l} {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
on, wout = W('output_norm.weight'), W('output.weight')
tgt = toks[NC:, H2 + 1:]
res = {}
for v in VAR:
    lp = torch.log_softmax(mm(norm(x[v][-N:, H2:-1], on), wout).cpu().double(), -1)
    res[v] = -lp.gather(-1, torch.from_numpy(tgt)[..., None])[..., 0].mean(1).numpy()                 # per chunk
dn = res['dense']
print(f'model {path.split("/")[-1]} test chunks {N} scored tokens {N * (H2 - 1)} add_bos {add_bos} layers {L} heads {nh}/{nkv}')
print('dense running PPL per chunk:', ' '.join(f'{np.exp(dn[:i + 1].mean()):.4f}' for i in range(N)))
REF = {'llama2': 5.8104, 'yi15': 5.0145, 'deepseek': 5.1429}    # llama-perplexity, chunk 1 (*host*, memo-13 header)
ref = [v for k, v in REF.items() if k in path]
assert ref and abs(np.exp(dn[0]) / ref[0] - 1) < 0.01, ('the forward pass is not the model', np.exp(dn[0]), ref)
for v in VAR:
    dl = res[v] - dn; se = dl.std(ddof=1) / np.sqrt(N) if N > 1 else 0
    print(f'{v:6s} PPL {np.exp(res[v].mean()):9.4f}  ratio to dense {np.exp(dl.mean()):.4f} (+-{se:.4f})  body bytes not read {100 * saved[v][0] / saved[v][1]:.2f} %')
    if os.environ.get('ATT_PER_CHUNK') and v != 'dense': print('       per chunk:', ' '.join(f'{np.exp(z):.4f}' for z in dl))
