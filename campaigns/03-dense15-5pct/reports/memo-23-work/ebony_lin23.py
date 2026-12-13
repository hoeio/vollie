#!/usr/bin/env python3
"""memo-23 (Ebony): host screen of LINEAR SURROGATES for sublayers (lever LS).

Idea: an attention sublayer whose output is mostly a position-local linear function of its own (normed) input is replaced by
that function, y = A h + b (one d x d matrix: 16.8 M weights instead of q, k, v, o and the attention itself). A and b are a
closed-form ridge fit on calibration text (a sidecar in the 2026-11-19 sense; no gradient training). Static: the same set at
every position, so batch size and lookahead width cannot change it. memo-20's E3 (plain skip of the sublayer) is the control.

A float32 forward pass (PyTorch on Metal) of a served Q4_0 GGUF, weights dequantised from the file: NOT llama.cpp's numerics;
a screen, not the gate. Protocol of llama-perplexity: chunks of 512, 255 positions scored. Forward code = memo-20's
ebony_att20.py (dense path unchanged).

Streams:  dense          test chunks only
          A<t>           calibration + test chunks; from layer 2 on, each attention sublayer is fitted ON THIS STREAM
                         (sequential calibration) and replaced when the held-out R^2 of the fit is >= t/100
          L<l>-<l>..     as A<t>, for exactly the named layers (fitted on its own stream, replaced whatever the R^2)
          SA<t>, SL<..>  test chunks; plain skip (no surrogate) of exactly the layers its A or L stream replaced (= E3's form, the control)
          F<t>           as A<t> for the FFN sublayer (gate, up, down -> one d x d matrix)
usage: <python with torch and gguf> -I -B ebony_lin23.py <model.gguf> <cal.ids> <test.ids> <n_test_chunks> [A40,A15,F40]
env: LIN_NCAL (calibration chunks, default 22; the last 2 are the fit's hold-out), LIN_REF (llama-perplexity chunk-1 value of the test ids)
Every number printed is *host*.
"""
import os, re, sys, time, numpy as np, torch
sys.path.append(os.environ.get('GGUF_PY', os.path.expanduser('~/.pyenv/versions/3.8.12/lib/python3.8/site-packages')))
import gguf
from gguf.quants import dequantize

path, calf, tokf, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
names = (sys.argv[5] if len(sys.argv) > 5 else 'A40,A15,F40').split(',')
C, H2, NC, NHO, BS = 512, 256, int(os.environ.get('LIN_NCAL', 22)), 2, 6
r = gguf.GGUFReader(path)
T = {t.name: t for t in r.tensors}
def meta(k): return r.fields[k].parts[-1][0]
L, d, nh, nkv = (int(meta('llama.' + k)) for k in ('block_count', 'embedding_length', 'attention.head_count', 'attention.head_count_kv'))
eps = float(meta('llama.attention.layer_norm_rms_epsilon'))
base = float(meta('llama.rope.freq_base')) if 'llama.rope.freq_base' in r.fields else 10000.0
add_bos = bool(meta('tokenizer.ggml.add_bos_token')) if 'tokenizer.ggml.add_bos_token' in r.fields else True
bos = int(meta('tokenizer.ggml.bos_token_id'))
hd, rep = d // nh, nh // nkv
dev = os.environ.get('ATT_DEV') or ('mps' if torch.backends.mps.is_available() else 'cpu')
def W(name): return torch.from_numpy(dequantize(np.asarray(T[name].data), T[name].tensor_type).astype(np.float32)).to(dev)
def ids(f, n):
    a = [int(x) for x in re.findall(r'-?\d+', open(f).read())]              # ids made with --no-bos
    a = np.array(([bos] if add_bos else []) + a, dtype=np.int64)[:n * C].reshape(n, C).copy()
    if add_bos: a[:, 0] = bos
    return a
toks = np.concatenate([ids(calf, NC), ids(tokf, N)])            # chunks 0..NC-1 = calibration, then test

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
def batched(fn, t): return torch.cat([fn(t[i:i + BS]) for i in range(0, t.shape[0], BS)])

def fit(X, Y, Xh, Yh):
    """ridge fit Y ~ (X - mx) A + my on the fit rows; -> (A (d,d) on dev, b, held-out R^2). Closed form, float64 solve on the CPU."""
    X, Y, Xh, Yh = (t.reshape(-1, d) for t in (X, Y, Xh, Yh))
    mx, my = X.mean(0), Y.mean(0); Xc = X - mx
    G = (Xc.T @ Xc).cpu().double(); Cm = (Xc.T @ (Y - my)).cpu().double()
    den = float(((Yh - my) ** 2).sum()); best = None
    for lam in (1e-2, 1e-1, 1.0):
        A = torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(d, dtype=torch.float64), Cm).float().to(dev)
        r2 = 1 - float(((Yh - my - (Xh - mx) @ A) ** 2).sum()) / den
        if best is None or r2 > best[2]: best = (A, my - mx @ A, r2)
    return best

ST = {'dense': None}
for n_ in names:                                                    # L11-30 = surrogates for exactly these layers (no threshold)
    ST[n_] = ('A', 9.0, {int(i) for i in n_[1:].split('-')}) if n_[0] == 'L' else (n_[0], int(n_[1:]) / 100, None)
for n_ in names:
    if ST[n_][0] == 'A': ST['S' + n_] = ('S', n_, None)
cal = lambda v: v != 'dense' and ST[v][0] in 'AF'
emb = W('token_embd.weight')
x = {v: emb[torch.from_numpy(toks if cal(v) else toks[NC:]).to(dev)].clone() for v in ST}
del emb
saved = {v: [0.0, 0.0] for v in ST}; chosen = {v: [] for v in ST}; r2s = {v: [] for v in ST}
t0 = time.time()
for l in range(L):
    b_ = f'blk.{l}.'
    an, wq, wk, wv, wo = (W(b_ + n) for n in ('attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight'))
    fn, wg, wu, wd = (W(b_ + n) for n in ('ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight'))
    na, nf = sum(w.numel() for w in (wq, wk, wv, wo)), sum(w.numel() for w in (wg, wu, wd))
    def att_sub(h):
        n = h.shape[0]
        return mm(attn(rope(mm(h, wq).reshape(n, C, nh, hd)), rope(mm(h, wk).reshape(n, C, nkv, hd)), mm(h, wv).reshape(n, C, nkv, hd)), wo)
    def ffn_sub(hf): return mm(silu(mm(hf, wg)) * mm(hf, wu), wd)
    for v, o in ST.items():
        xv = x[v]; kind = o[0] if o else 'D'; saved[v][1] += na + nf
        h = norm(xv, an)
        if kind == 'S' and l in chosen[o[1]]:                          # plain skip of the layers its A stream replaced
            da = 0; saved[v][0] += na; chosen[v].append(l)
        else:
            da = batched(att_sub, h)
            if kind == 'A' and l >= 2 and (o[2] is None or l in o[2]):
                A, bb, r2 = fit(h[:NC - NHO], da[:NC - NHO], h[NC - NHO:NC], da[NC - NHO:NC]); r2s[v].append(r2)
                if r2 >= o[1] or o[2]: da = h @ A + bb; saved[v][0] += na - d * d; chosen[v].append(l)
                del A
        xa = xv + da
        hf = norm(xa, fn); df = batched(ffn_sub, hf)
        if kind == 'F' and l >= 2:
            A, bb, r2 = fit(hf[:NC - NHO], df[:NC - NHO], hf[NC - NHO:NC], df[NC - NHO:NC]); r2s[v].append(r2)
            if r2 >= o[1]: df = hf @ A + bb; saved[v][0] += nf - d * d; chosen[v].append(l)
            del A
        x[v] = xa + df
    del wq, wk, wv, wo, wg, wu, wd
    xd = x['dense']; assert bool(torch.isfinite(xd).all()) and float(xd.abs().max()) > 0, f'dense stream dead after layer {l}: Metal out of memory?'
    if dev == 'mps': torch.mps.empty_cache()
    print(f'layer {l} {time.time() - t0:.0f}s  ' + '  '.join(f'{v} R2 {r2s[v][-1]:.3f}{"*" if chosen[v] and chosen[v][-1] == l else ""}' for v in ST if r2s[v]), file=sys.stderr, flush=True)
on, wout = W('output_norm.weight'), W('output.weight')
tgt = toks[NC:, H2 + 1:]
res = {}
for v in ST:
    lp = torch.log_softmax(mm(norm(x[v][-N:, H2:-1], on), wout).cpu().double(), -1)
    res[v] = -lp.gather(-1, torch.from_numpy(tgt)[..., None])[..., 0].mean(1).numpy()
dn = res['dense']
print(f'model {path.split("/")[-1]} cal chunks {NC} (hold-out {NHO}) test chunks {N} scored tokens {N * (H2 - 1)} layers {L} heads {nh}/{nkv}')
print('dense running PPL per chunk:', ' '.join(f'{np.exp(dn[:i + 1].mean()):.4f}' for i in range(N)))
ref = float(os.environ.get('LIN_REF', 0))
assert not ref or abs(np.exp(dn[0]) / ref - 1) < 0.01, ('the forward pass is not the model', np.exp(dn[0]), ref)
for v in ST:
    if v == 'dense': continue
    dl = res[v] - dn; se = dl.std(ddof=1) / np.sqrt(N) if N > 1 else 0
    print(f'{v:5s} layers {len(chosen[v]):2d} {chosen[v]}  ratio to dense {np.exp(dl.mean()):.4f} (+-{se:.4f})  body weights not read {100 * saved[v][0] / saved[v][1]:.2f} %')
    if r2s[v]: print('      held-out R2 by layer (2..):', ' '.join(f'{z:.2f}' for z in r2s[v]))
