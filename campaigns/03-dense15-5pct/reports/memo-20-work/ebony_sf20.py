#!/usr/bin/env python3
"""memo-20 (Ebony): host screen of SCALE-FACTORED Q4 blocks (invention E1).

Q4_0 stores one fp16 scale per 32 weights: 2 of every 18 bytes (11.1 % of the body) are scales. Here the scale of block b
of row i is replaced by  r_i * c_b * m[code]  (r: one number per row, c: one per 32-column block of the matrix, both kept in
a small table; code: 0 to 4 bits stored with the block) and the 32 nibbles are re-rounded to that scale. c_b folds into the
activation vector and r_i into one multiply per row, so the kernel reads 16 (or 16.125 .. 16.5) bytes per block instead of 18.
A block whose squared error would exceed SF_ESC (default 3 %) of its energy keeps its own fp16 scale in an escape list (exact;
4 bytes per escaped block): without it the few blocks that hold the massive weights are clipped and the model is destroyed
(first run, *host*: PPL x 2,681 on Llama-2 at 0.2 % mean error).
It is a re-encode of the frozen weights at load: a numerics change (the nibbles move), static, the same at every batch size.

Variants (bytes of the body against Q4_0):
  SF0   no code: scale = kappa * r_i * c_b, kappa per tensor               16/18    = -11.1 %
  SF1   1 bit: the sign of the scale (Q4_0's own trick: the largest weight sits on code 0)   16.125/18 = -10.4 %
  SF2   2 bits: sign and 2 magnitudes                                       16.25/18 = -9.7 %
  SF4   4 bits: sign and 8 magnitudes                                       16.5/18  = -8.3 %
  SF6   6 bits: sign and 32 magnitudes                                      16.75/18 = -6.9 %
  L11   11 levels (-5..5; two weights in 7 bits) with a 4-bit scale code    14.5/18  = -19.4 %
  L8    8 levels (3 bits) with sign and 8 magnitudes                        12.5/18  = -30.6 %
  Q8 / SF4q / SF4g  activations quantised as the kernel does (Q8_0 per 32 values) on file weights / on SF4 weights / SF4 with
        c_b folded into the activations and ONE int8 scale per vector (E4, the integer scale path)
  B8    control without factoring: one fp16 scale per 256 weights (8 blocks) 16.25/18 = -9.7 %
  B8q / Q8h  B8 weights / file weights with ONE activation scale per 256 values (integer sums over 8 blocks; E2's kernel form)
  SFnq / SFng  any SF variant with Q8_0 activations / with c_b folded and one int8 scale per vector
  RQ    control: re-round every block to its OWN scale (must reproduce the file: relative error 0)
A float32 forward pass (PyTorch on Metal), llama-perplexity's chunks (512, first half context, 255 scored); NOT llama.cpp's
numerics: a screen, not the gate. Every number printed is *host*.
usage: <python with torch> -I -B ebony_sf20.py <model.gguf> <test.ids from llama-tokenize --ids --no-bos> <n_chunks> [variants,comma]
"""
import os, re, sys, time, numpy as np, torch
sys.path.append(os.environ.get('GGUF_PY', os.path.expanduser('~/.pyenv/versions/3.8.12/lib/python3.8/site-packages')))
import gguf
from gguf.quants import dequantize

path, tokf, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
C, H2 = 512, 256
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
r = gguf.GGUFReader(path)
T = {t.name: t for t in r.tensors}
def meta(k): return r.fields[k].parts[-1][0]
L, d, nh, nkv = (int(meta('llama.' + k)) for k in ('block_count', 'embedding_length', 'attention.head_count', 'attention.head_count_kv'))
eps = float(meta('llama.attention.layer_norm_rms_epsilon'))
base = float(meta('llama.rope.freq_base')) if 'llama.rope.freq_base' in r.fields else 10000.0
add_bos = bool(meta('tokenizer.ggml.add_bos_token')) if 'tokenizer.ggml.add_bos_token' in r.fields else True
bos = int(meta('tokenizer.ggml.bos_token_id'))
hd, rep = d // nh, nh // nkv
def Wf(name): return torch.from_numpy(dequantize(np.asarray(T[name].data), T[name].tensor_type).astype(np.float32)).to(dev)
def q4(name):
    """raw Q4_0: weights as (rows, blocks, 32) float32 and the file's block scales (rows, blocks)"""
    t = T[name]; n_in, n_out = int(t.shape[0]), int(t.shape[1])
    b = np.asarray(t.data).reshape(-1, 18)
    ds = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(n_out, n_in // 32)
    nib = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype(np.int8) - 8
    ds = torch.from_numpy(ds).to(dev)
    return torch.from_numpy(nib.reshape(n_out, n_in // 32, 32)).to(dev).float() * ds[:, :, None], ds

#        magnitudes, sign bit, lowest and highest level
MAGS = {'SF0': (1, False, -8, 7), 'SF1': (1, True, -8, 7), 'SF2': (2, True, -8, 7), 'SF4': (8, True, -8, 7), 'SF6': (32, True, -8, 7),
        'L11': (16, False, -5, 5), 'L8': (8, True, -4, 3)}
ERR, SD, ESCS = {}, [], {}
ESC_T = float(os.environ.get('SF_ESC', 0.03))     # escape when the block's squared error exceeds this share of its energy
ESC_A = float(os.environ.get('SF_ESCA', 'inf'))  # escape also when the block's squared error exceeds this share of the tensor's MEAN block energy
KEEP = set(filter(None, os.environ.get('SF_KEEP', '').split(',')))   # matrices left as served (diagnosis: which family carries the loss)
CB = {}
def reenc(w, ds, mode):
    """w (rows, blocks, 32) exact file weights -> re-encoded weights of the same shape; records relative squared error"""
    mode = 'dense' if mode in ('Q8', 'Q8g', 'Q8h') else mode.rstrip('q') if mode[0] == 'B' else mode.rstrip('qg') if mode.startswith('SF') else mode
    CB['c'] = None
    if mode == 'dense': return w
    lo, hi = -8, 7
    t = ds.abs().clamp_min(1e-12)
    if mode == 'RQ': cand = [ds.where(ds != 0, torch.ones_like(ds))]
    elif mode[0] == 'B':                              # B<n>: one fp16 scale per n blocks (32 n weights), Q4_0's own rule on the group
        G = int(mode[1:]); g = w.reshape(w.shape[0], -1, 32 * G); i = g.abs().argmax(-1, keepdim=True)
        c = (g.gather(-1, i) / -8).expand(-1, -1, G).reshape(ds.shape)
        cand = [torch.where(c == 0, torch.ones_like(c), c)]
    else:
        lt = t.log(); fit = (lt.mean(1, keepdim=True) + lt.mean(0, keepdim=True) - lt.mean()).exp()     # r_i * c_b
        CB['c'] = lt.mean(0).exp()                    # c_b up to a constant
        nm, sign, lo, hi = MAGS[mode]; sd = float((lt - fit.log()).std()); fit = fit * (8.0 / -lo)
        SD.append(sd)
        if nm == 1:                                   # one magnitude per tensor: scan kappa on a sample of rows
            ks = [0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7]; s = slice(0, w.shape[0], 16)
            def e(k):
                cs = [k * fit[s]] + ([-k * fit[s]] if sign else [])
                return float(torch.stack([((torch.clamp(torch.round(w[s] / c[:, :, None]), lo, hi) * c[:, :, None] - w[s]) ** 2).sum(-1) for c in cs]).min(0)[0].sum())
            mags = [min(ks, key=e)]
        else:                                         # magnitudes span the 0.3 % to 99.7 % quantiles of the residual
            rs = (lt - fit.log()).flatten()[::17].cpu().numpy(); mags = list(np.exp(np.linspace(np.quantile(rs, .003), np.quantile(rs, .997), nm)))
        cand = [sg * m * fit for m in mags for sg in ((1, -1) if sign else (1,))]
    best, out = None, None
    for c in cand:
        o = torch.clamp(torch.round(w / c[:, :, None]), lo, hi) * c[:, :, None]
        e = ((o - w) ** 2).sum(-1)
        if best is None: best, out = e, o
        else:
            m = e < best; best = torch.where(m, e, best); out = torch.where(m[:, :, None], o, out)
    if mode not in ('RQ',):                           # escape: a block the code cannot hold keeps its own fp16 scale (exact)
        en = (w * w).sum(-1)
        esc = (best > ESC_T * en) | (best > ESC_A * en.mean())    # relative rule; absolute rule (SF_ESCA): a block of massive weights
        #   passes the relative rule with an error that is many typical blocks large (Yi: SF6 +3.9 % PPL at 0.014 % mean error)
        out = torch.where(esc[:, :, None], w, out); best = torch.where(esc, torch.zeros_like(best), best)
        ESCS.setdefault(mode, []).append(float(esc.float().mean()))
    ERR.setdefault(mode, []).append(float(best.sum() / (w * w).sum()))
    return out

a = [int(x) for x in re.findall(r'-?\d+', open(tokf).read())]
toks = np.array(([bos] if add_bos else []) + a, dtype=np.int64)[:N * C].reshape(N, C).copy()
if add_bos: toks[:, 0] = bos
VAR = ['dense', 'RQ', 'SF0', 'SF1', 'SF2', 'SF4', 'SF6', 'B8', 'L11', 'L8']
if len(sys.argv) > 4: VAR = ['dense'] + sys.argv[4].split(',')

def norm(x, w): return x * (w / torch.sqrt((x * x).mean(-1, keepdim=True) + eps))
def mm(x, w): return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])
silu = torch.nn.functional.silu
ang = np.arange(C, dtype=np.float64)[:, None] * (base ** (-np.arange(0, hd, 2) / hd))[None, :]
cs, sn = (torch.from_numpy(f(ang).astype(np.float32))[None, :, None, :].to(dev) for f in (np.cos, np.sin))
def rope(x):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cs - b * sn, a * sn + b * cs], -1).reshape(x.shape)
causal = torch.triu(torch.full((C, C), float('-inf')), 1).to(dev)
def attn(q, k, v):
    k = k.repeat_interleave(rep, 2).permute(0, 2, 3, 1); v = v.repeat_interleave(rep, 2).permute(0, 2, 1, 3)
    s = torch.softmax(q.permute(0, 2, 1, 3) @ k / np.sqrt(hd) + causal, -1)
    return (s @ v).permute(0, 2, 1, 3).reshape(q.shape[0], C, d)

emb = Wf('token_embd.weight')
x = {v: emb[torch.from_numpy(toks).to(dev)].clone() for v in VAR}
del emb
NAMES = ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down')
t0 = time.time()
for l in range(L):
    b = f'blk.{l}.'
    an, fn = Wf(b + 'attn_norm.weight'), Wf(b + 'ffn_norm.weight')
    for v in VAR:                                  # one matrix in memory at a time (the laptop is shared)
        def P(x_, n_):
            w_, ds_ = q4(b + n_ + '.weight'); wr = reenc(w_, ds_, 'dense' if n_ in KEEP else v).reshape(w_.shape[0], -1)
            if v == 'Q8' or (v.startswith('SF') and v.endswith('q')):                # ggml's Q8_0 activations: one scale per 32 values
                xb = x_.reshape(*x_.shape[:-1], -1, 32); dq = xb.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
                x_ = (torch.round(xb / dq) * dq).reshape(x_.shape)
            if v == 'Q8h' or (v[0] == 'B' and v[-1] == 'q'):   # one activation scale per group (256 for Q8h): the group's block sums add up as integers
                xb = x_.reshape(*x_.shape[:-1], -1, 256 if v == 'Q8h' else 32 * int(v[1:-1])); dq = xb.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
                x_ = (torch.round(xb / dq) * dq).reshape(x_.shape)
            if v == 'Q8g':                         # E4 on the plain file: ONE int8 scale per activation vector
                dq = x_.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127; x_ = torch.round(x_ / dq) * dq
            if v.startswith('SF') and v.endswith('g'):                        # E4: c_b folded into the activations, then ONE int8 scale per vector
                cb = CB['c'].repeat_interleave(32); xw = x_ * cb; dq = xw.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
                x_ = torch.round(xw / dq) * dq / cb
            return mm(x_, wr)
        xv = x[v]; h = norm(xv, an); n = xv.shape[0]
        q, k, vv = P(h, 'attn_q').reshape(n, C, nh, hd), P(h, 'attn_k').reshape(n, C, nkv, hd), P(h, 'attn_v').reshape(n, C, nkv, hd)
        xv = xv + P(attn(rope(q), rope(k), vv), 'attn_output')
        hf = norm(xv, fn)
        x[v] = xv + P(silu(P(hf, 'ffn_gate')) * P(hf, 'ffn_up'), 'ffn_down')
    xd = x['dense']; assert bool(torch.isfinite(xd).all()) and float(xd.abs().max()) > 0, f'dense stream dead after layer {l}: Metal out of memory? rerun alone'
    if dev == 'mps': torch.mps.empty_cache()
    print(f'layer {l} {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
on, wout = Wf('output_norm.weight'), Wf('output.weight')
tgt = toks[:, H2 + 1:]
res = {}
for v in VAR:
    lp = torch.log_softmax(mm(norm(x[v][:, H2:-1], on), wout).cpu().double(), -1)
    res[v] = -lp.gather(-1, torch.from_numpy(tgt)[..., None])[..., 0].mean(1).numpy()
dn = res['dense']
print(f'model {path.split("/")[-1]} chunks {N} scored tokens {N * (H2 - 1)} add_bos {add_bos} SF_ESC {ESC_T} SF_ESCA {ESC_A} SF_KEEP {sorted(KEEP)}')
print('dense running PPL per chunk:', ' '.join(f'{np.exp(dn[:i + 1].mean()):.4f}' for i in range(N)))
REF = {'llama2': 5.8104, 'yi15': 5.0145, 'deepseek': 5.1429}    # llama-perplexity, chunk 1 (*host*, memo-13 header)
ref = [v for k, v in REF.items() if k in path]
assert ref and abs(np.exp(dn[0]) / ref[0] - 1) < 0.01, ('the forward pass is not the model', np.exp(dn[0]), ref)
assert 'RQ' not in ERR or max(ERR['RQ']) < 1e-9, ('re-rounding a block to its own scale must reproduce the file', max(ERR['RQ']))
BY = {**{f'B{n}{q}': 16 + 2 / n for n in (2, 4, 8, 16) for q in ('', 'q')}, 'Q8h': 18, 'Q8g': 18, 'Q8': 18, 'SF4q': 16.5, 'SF4g': 16.5, 'SF0q': 16, 'SF0g': 16, 'SF1q': 16.125, 'SF6q': 16.75, 'dense': 18, 'RQ': 18, 'SF0': 16, 'SF1': 16.125, 'SF2': 16.25, 'SF4': 16.5, 'SF6': 16.75, 'B8': 16.25, 'L11': 14.5, 'L8': 12.5}
if SD: print(f'sd of log(block scale / (r_i c_b)) over tensors: mean {np.mean(SD):.3f} [{min(SD):.3f}, {max(SD):.3f}]')
for v in VAR:
    dl = res[v] - dn; se = dl.std(ddof=1) / np.sqrt(N) if N > 1 else 0
    k_ = v.rstrip('qg') if v.startswith('SF') else v.rstrip('q') if v[0] == 'B' else v; er = np.mean(ERR[k_]) if k_ in ERR else 0.0; es = np.mean(ESCS[k_]) if k_ in ESCS else 0.0
    print(f'{v:6s} PPL {np.exp(res[v].mean()):9.4f}  ratio to dense {np.exp(dl.mean()):.4f} (+-{se:.4f})  body bytes {100 * ((BY[v] + 4 * es) / 18 - 1):+.1f} %  escaped blocks {100 * es:.2f} % (4 bytes each)  re-encode error / weight energy {er:.5f} (max {max(ERR[k_]) if k_ in ERR else 0:.5f})')
    if os.environ.get('SF_PER_CHUNK') and v != 'dense': print('       per chunk:', ' '.join(f'{np.exp(z):.4f}' for z in dl))
