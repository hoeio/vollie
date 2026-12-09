# memo-20 (Bonnie), host only: a float32 numpy forward pass of a served llama-arch Q4_0 GGUF, to measure what a
# reformulated computation could use. No build, no llama.cpp run except llama-tokenize. Every number printed is *host*.
#   A. between consecutive tokens, at the input of each matrix group (a: q|k|v, z: o, f: gate|up, h: down):
#      relative change, share of Q8_0 activation codes that are equal / zero, and the share of coordinates that must be
#      touched at equal error by a delta rule (reuse the last token's product) against a magnitude rule.
#   B. PCA of the gate|up input: held-out energy outside the top-r subspace (activation-aware low rank).
#   C. top bit planes of Q4_0 `gate`: share of dot products whose sign is certified by an exact bound, and rms error.
#   D. head (Q6_K): rank of the exact argmax under a top-3-bit / top-2-bit plane; rows an exact bound cannot prune;
#      cosine of the winning row with the state (what any norm bound must beat).
# Self-check: next-token top-1 and perplexity on the text must be sane (asserted), so the forward pass is the model.
# usage: python3 -I -B bonnie_fwd20.py <gguf-py dir> <model.gguf> <llama-tokenize> <text> <out.json> [windows=12]
# ponytail: activations are float32 (not the kernel's Q8_0 inputs) and the head is float; fine for statistics, not for PPL claims.
import json, subprocess, sys, time
import numpy as np
sys.path.insert(0, sys.argv.pop(1)); import gguf   # the tree's gguf-py; a numpy with a fast BLAS matters (venv)

MODEL, TOK, TEXT, OUT = sys.argv[1:5]
NW = int(sys.argv[5]) if len(sys.argv) > 5 else 12
T, T0, NS = 256, 16, 3            # window, first scored position, windows used for the sorted statistics
r = gguf.GGUFReader(MODEL)
kv = lambda k: r.fields[k].contents()
NL, NH, NKV = kv('llama.block_count'), kv('llama.attention.head_count'), kv('llama.attention.head_count_kv')
EPS, BASE, BOS = kv('llama.attention.layer_norm_rms_epsilon'), kv('llama.rope.freq_base'), kv('tokenizer.ggml.bos_token_id')
tens = {t.name: t for t in r.tensors}
t00 = time.time()


def q4(name):
    """(nibbles - 8 as int8 [out, in], block scales float32 [out, in/32])"""
    t = tens[name]; n_in, n_out = int(t.shape[0]), int(t.shape[1])
    b = np.asarray(t.data).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(n_out, n_in // 32)
    qs = b[:, 2:]
    nib = np.concatenate([qs & 15, qs >> 4], axis=1).astype(np.int8) - 8
    return nib.reshape(n_out, n_in), d


def w4(name):
    nib, d = q4(name)
    return (nib.reshape(d.shape[0], d.shape[1], 32) * d[:, :, None]).reshape(nib.shape).astype(np.float32)


def q6(name):
    """Q6_K: (q in -32..31 as int8 [out, in], scale per 16 weights float32 [out, in/16])"""
    t = tens[name]; n_in, n_out = int(t.shape[0]), int(t.shape[1])
    b = np.asarray(t.data).reshape(-1, 210); nb = b.shape[0]
    ql, qh, sc, d = b[:, :128], b[:, 128:192], b[:, 192:208], b[:, 208:210]
    s = (d.copy().view(np.float16).astype(np.float32) * sc.view(np.int8).astype(np.float32)).reshape(n_out, n_in // 16)
    ql = (ql.reshape(nb, -1, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & 15
    qh = (qh.reshape(nb, -1, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & 3
    q = (ql.reshape(nb, -1, 32) | (qh.reshape(nb, -1, 32) << 4)).astype(np.int8) - 32
    return q.reshape(n_out, n_in), s


def mm(x, name):
    """x [..., n_in] times the Q4_0 matrix; 2-D so that BLAS is used"""
    W = w4(name)
    return (x.reshape(-1, W.shape[1]) @ W.T).reshape(x.shape[:-1] + (W.shape[0],))


def f32(name):
    return np.asarray(tens[name].data, dtype=np.float32)


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def q8(x):
    """ggml quantize_row_q8_0: per 32 values d = max|x| / 127, code = round(x / d)"""
    b = x.reshape(x.shape[:-1] + (-1, 32))
    d = np.abs(b).max(-1, keepdims=True) / 127.0
    q = np.rint(b / np.where(d == 0, 1, d)).astype(np.int8)
    return q, d


def keep(e2, e, epss):
    """share of coordinates that must be kept so that the dropped squared values sum to <= eps * e (per row)"""
    c = np.cumsum(np.sort(e2, axis=-1), axis=-1)
    return [float((1.0 - (c <= (eps * e)[:, None]).sum(-1) / e2.shape[-1]).mean()) for eps in epss]


def pair_stats(V):
    """V [NS, T, n]: consecutive-token statistics from position T0 on"""
    n = V.shape[-1]
    cur, prev = V[:, T0 + 1:].reshape(-1, n), V[:, T0:-1].reshape(-1, n)
    e = (cur * cur).sum(-1); dl = cur - prev; de = (dl * dl).sum(-1)
    o = {'rel_delta_energy': float(np.median(de / e)),
         'cos': float(np.median((cur * prev).sum(-1) / np.sqrt(e * (prev * prev).sum(-1))))}
    best = de.copy()                                   # nearest of the last 8 tokens instead of the last one
    for lag in range(2, 9):
        d2 = ((V[:, T0 + 1:] - V[:, T0 + 1 - lag:-lag]) ** 2).sum(-1).reshape(-1)
        best = np.minimum(best, d2)
    o['rel_delta_energy_best_of_8'] = float(np.median(best / e))
    qc, dc = q8(cur); qp, dp = q8(prev)
    o['q8_equal'] = float((qc == qp).mean()); o['q8_zero'] = float((qc == 0).mean())
    o['q8_abs_le1'] = float((np.abs(qc) <= 1).mean())
    o['q8_block_equal'] = float(((qc == qp).all(-1) & (dc == dp)[..., 0]).mean())
    o['keep_magnitude_0.01'], o['keep_magnitude_0.05'] = keep(cur * cur, e, (0.01, 0.05))
    o['keep_delta_0.01'], o['keep_delta_0.05'] = keep(dl * dl, e, (0.01, 0.05))
    return o


def topbits(name, x):
    """x [m, n_in] float: Q8_0 it, then the Q4_0 rows by top 2 and top 3 bit planes with an exact bound on the rest"""
    nib, d = q4(name); n_out, n_in = nib.shape
    q, dx = q8(x); xq = (q * dx).reshape(x.shape[0], n_in).astype(np.float32)
    l1 = np.abs(xq).reshape(x.shape[0], -1, 32).sum(-1)                  # per activation block
    y = xq @ (nib.reshape(n_out, -1, 32) * d[:, :, None]).reshape(n_out, n_in).T
    o = {}
    for bits, sh, half in ((2, 2, 1.5), (3, 1, 0.5)):
        hi = ((nib + 8) >> sh << sh) - 8 + half                          # plane value at the centre of what is dropped
        yh = xq @ (hi.reshape(n_out, -1, 32) * d[:, :, None]).reshape(n_out, n_in).astype(np.float32).T
        bound = half * (l1 @ np.abs(d).T)                                # exact: |sum (low - centre) x| <= half * d * sum|x|
        assert (np.abs(y - yh) <= bound * 1.0001 + 1e-4).all()
        o['top%d' % bits] = {'sign_certified': float((np.abs(yh) > bound).mean()),
                             'sign_agrees': float((np.sign(yh) == np.sign(y)).mean()),
                             'rms_err_over_rms_y': float(np.sqrt(((y - yh) ** 2).mean() / (y * y).mean())),
                             'rms_err_over_bound': float(np.sqrt(((y - yh) ** 2).mean()) / bound.mean())}
    return o


ids = json.loads(subprocess.run([TOK, '-m', MODEL, '-f', TEXT, '--ids', '--no-bos', '--log-disable'],
                                capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
assert len(ids) >= NW * (T - 1), (len(ids), NW)
ids = np.array([[BOS] + ids[i * (T - 1):(i + 1) * (T - 1)] for i in range(NW)])
X = w4('token_embd.weight')[ids]                                        # [NW, T, n]
n = X.shape[-1]; hd = n // NH
pos = np.arange(T)[:, None] * BASE ** (-2.0 * np.arange(hd // 2) / hd)[None, :]
cs, sn = np.cos(pos).astype(np.float32), np.sin(pos).astype(np.float32)


def rope(v):                                                            # v [NW, T, heads, hd], pairs (2i, 2i+1)
    a, b = v[..., 0::2], v[..., 1::2]
    o = np.empty_like(v)
    o[..., 0::2] = a * cs[None, :, None, :] - b * sn[None, :, None, :]
    o[..., 1::2] = a * sn[None, :, None, :] + b * cs[None, :, None, :]
    return o


mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
PCA_L = sorted({NL // 8, 3 * NL // 8, 5 * NL // 8, 7 * NL // 8}); BIT_L = sorted({NL // 8, NL // 2, NL - 2})
res = {'model': MODEL.split('/')[-1], 'windows': NW, 'T': T, 'layers': {}, 'pca': {}, 'topbits': {}}
for il in range(NL):
    p = 'blk.%d.' % il; st = {}
    a = rms(X, f32(p + 'attn_norm.weight'))
    q = rope(mm(a, p + 'attn_q.weight').reshape(NW, T, NH, hd)).transpose(0, 2, 1, 3)
    k = rope(mm(a, p + 'attn_k.weight').reshape(NW, T, NKV, hd)).transpose(0, 2, 1, 3)
    v = mm(a, p + 'attn_v.weight').reshape(NW, T, NKV, hd).transpose(0, 2, 1, 3)
    k, v = np.repeat(k, NH // NKV, axis=1), np.repeat(v, NH // NKV, axis=1)
    s = np.einsum('bhtd,bhsd->bhts', q, k) / np.sqrt(hd) + mask          # einsum: many small BLAS calls crawl on a busy host
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    z = np.einsum('bhts,bhsd->bthd', s, v).reshape(NW, T, n)
    X = X + mm(z, p + 'attn_output.weight')
    f = rms(X, f32(p + 'ffn_norm.weight'))
    g = mm(f, p + 'ffn_gate.weight')
    h = g / (1 + np.exp(-g)) * mm(f, p + 'ffn_up.weight')
    for nm, V in (('a', a), ('z', z), ('f', f), ('h', h)):
        st[nm] = pair_stats(V[:NS])
    if il in PCA_L:                                                      # fit on all but the last two windows
        fit, held = f[:-2].reshape(-1, n).astype(np.float64), f[-2:, T0:].reshape(-1, n).astype(np.float64)
        w, U = np.linalg.eigh(fit.T @ fit); U = U[:, ::-1]; w = w[::-1]
        tot = (held * held).sum()
        res['pca'][il] = {'fit_tokens': fit.shape[0], 'held_tokens': held.shape[0],
                          'held_energy_outside_top_r': {rr: float(1 - ((held @ U[:, :rr]) ** 2).sum() / tot) for rr in (64, 256, 1024, 2048)},
                          'fit_energy_outside_top_r': {rr: float(1 - w[:rr].sum() / w.sum()) for rr in (64, 256, 1024, 2048)}}
    if il in BIT_L:
        res['topbits'][il] = topbits(p + 'ffn_gate.weight', f[0, T0:T0 + 48])
    X = X + mm(h, p + 'ffn_down.weight')
    res['layers'][il] = st
    print('layer %d  %.0f s  f: delta %.2f q8eq %.3f keep(mag/delta@1%%) %.2f/%.2f  h: zero %.3f keep %.2f/%.2f' % (
        il, time.time() - t00, st['f']['rel_delta_energy'], st['f']['q8_equal'], st['f']['keep_magnitude_0.01'],
        st['f']['keep_delta_0.01'], st['h']['q8_zero'], st['h']['keep_magnitude_0.01'], st['h']['keep_delta_0.01']), flush=True)

# head
Hs = rms(X, f32('output_norm.weight'))[:NS, T0:].reshape(-1, n)          # states that predict the next token
tgt = np.concatenate([ids[:NS, T0 + 1:], np.zeros((NS, 1), dtype=ids.dtype)], axis=1).reshape(-1)
ok = np.ones(len(tgt), bool); ok[T - T0 - 1::T - T0] = False             # the last position of a window has no target
q, s = q6('output.weight'); nv = q.shape[0]
Wh = (q.reshape(nv, -1, 16) * s[:, :, None]).reshape(nv, n).astype(np.float32)
L = Hs @ Wh.T
am = L.argmax(-1)
lp = L - L.max(-1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
top1 = float((am == tgt)[ok].mean()); ppl = float(np.exp(-lp[np.arange(len(tgt)), tgt][ok].mean()))
print('self-check: next-token top-1 %.3f, perplexity %.2f on %d positions' % (top1, ppl, ok.sum()))
assert top1 > 0.30 and ppl < 40, 'the forward pass is not the model'
hres = {'top1_on_text': top1, 'ppl_on_text': ppl, 'positions': int(len(am))}
wn = np.sqrt((Wh * Wh).sum(-1)); hn = np.sqrt((Hs * Hs).sum(-1))
hres['cos_winning_row_median'] = float(np.median(L[np.arange(len(am)), am] / (wn[am] * hn)))
l1 = np.abs(Hs).reshape(len(Hs), -1, 16).sum(-1)
for bits, sh, half in ((3, 3, 3.5), (2, 4, 7.5)):
    hi = ((q + 32) >> sh << sh) - 32 + half
    Lh = Hs @ (hi.reshape(nv, -1, 16) * s[:, :, None]).reshape(nv, n).astype(np.float32).T
    bound = half * (l1 @ np.abs(s).T)
    rank = (Lh > Lh[np.arange(len(am)), am][:, None]).sum(-1)            # rows the plane puts above the exact winner
    floor = (Lh - bound).max(-1, keepdims=True)
    hres['plane%d' % bits] = {'argmax_same': float((rank == 0).mean()),
                              'winner_in_top': {kk: float((rank < kk).mean()) for kk in (2, 4, 16, 64, 256)},
                              'worst_rank': int(rank.max()),
                              'rows_not_pruned_by_exact_bound_median': float(np.median((Lh + bound >= floor).sum(-1))),
                              'rows': nv}
    del Lh, bound, hi
res['head'] = hres
json.dump(res, open(OUT, 'w'), indent=1)
print('done %.0f s' % (time.time() - t00), json.dumps(hres))
