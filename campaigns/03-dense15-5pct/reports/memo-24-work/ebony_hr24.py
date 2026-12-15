#!/usr/bin/env python3
"""memo-24 HR review (Ebony): T40 as written in bonnie.md, plus a Chinese arm beside it. Every number printed is *host*.
Run: python -I -B ebony_hr24.py <repo root> [subject ...]   (numpy with a fast BLAS: the pyenv 3.11.9 one here; gguf-py from
     lab/llama.cpp-c3; no model run by this script. The Chinese dump zh24 is a model run: see ebony-hr.md)

Two-tier head (HR): logits of a FIXED hot set of rows are exact (served output.weight, dequantised, times the dump's final
state); every other row's logit is the value of memo-20's N7 object, the int8 sketch of memo-19 T3 (tom_t3_analyse.sketch:
basis = top eigenvectors of the second moment of final states; rows and state int8 with one scale per row), here used as a
VALUE (both scales multiplied back), not as a ranking. Score against the exact head on the same states:
  loss  = mean over positions of log p_exact(next) - log p_HR(next), in nat; next = .arows' fifth column
  agree = share of positions where the two argmaxes are the same token
Arm A (the written line): hot set = the top share x n_vocab tokens by count among the `next` tokens of the memo-21 T23
  training dump (lab/c3/head/m21/<m>/train.arows: oasst1 English + dolly-15k, 3,000 pairs, tokenised by the dump tool with
  the subject's own tokenizer and template; the .a16 states were deleted, the token file was not). Ties (count 0) by lower
  id. Basis = lab/c3/head/m19/<m>/wikiA.h16 (the 12,489 to 12,800 wikitext-2 train decode states memo-19 T3 used).
Arm B (beside the written line): bilingual calibration. Counts = relative frequency in train.arows + relative frequency in
  the fit part of the Chinese dump (zh24.arows, prompts with index % 4 != 1); basis second moment = wikiA's + the Chinese
  fit states', each divided by its row count.
Scored on: set-nosys (the written line: 32 English prompts, every position) and zh24 prompts with index % 4 == 1 (oasst1
  Chinese pairs, teacher-forced, every position; ebony_hr24_zh.py).
  and x24 (oasst1 Russian 60 pairs, Japanese 50, Korean 5; in neither arm's calibration), per language.
Beside the written cells: "+R256" = the 256 cold rows the sketch ranks highest are also read exactly (N7's rescoring inside
  the same pass, without N7's full exact check)."""
import sys, os, numpy as np

def basis(C):
    ev, V = np.linalg.eigh(C); return V[:, ::-1].astype(np.float32)

def moment(H):
    C = np.zeros((H.shape[1],) * 2)
    for s in range(0, len(H), 4096):
        x = np.asarray(H[s:s + 4096], np.float64); C += x.T @ x
    return C / len(H)

def make_sketch(W, V, k):
    WV = W @ V[:, :k]; sw = np.maximum(np.abs(WV).max(1, keepdims=True), 1e-30) / 127
    return np.round(WV / sw).astype(np.float32), sw.T.astype(np.float32)

def sketch_logits(H, V, k, Wq, sw):
    hv = H @ V[:, :k]; sh = np.maximum(np.abs(hv).max(1, keepdims=True), 1e-30) / 127
    return (np.round(hv / sh) @ Wq.T) * sw * sh

def lsm_at(L, nxt):
    m = L.max(1, keepdims=True)
    return L[np.arange(len(L)), nxt] - (m[:, 0] + np.log(np.exp(L - m).sum(1)))

def hot_mask(counts, share):
    order = np.lexsort((np.arange(len(counts)), -counts))          # count descending, then id ascending
    hot = np.zeros(len(counts), bool); hot[order[:int(round(share * len(counts)))]] = True
    return hot

def two_tier(L, S, hot, M=0):
    T = np.where(hot[None, :], L, S)
    if M:
        Sc = np.where(hot[None, :], -np.inf, S); idx = np.argpartition(Sc, -M, axis=1)[:, -M:]
        r = np.arange(len(L))[:, None]; T[r, idx] = L[r, idx]
    return T

def demo():
    rng = np.random.default_rng(0); W = rng.standard_normal((300, 16)).astype(np.float32); H = rng.standard_normal((50, 16)).astype(np.float32)
    V = basis(moment(H)); L = H @ W.T; nxt = L.argmax(1)
    Wq, sw = make_sketch(W, V, 16); S = sketch_logits(H, V, 16, Wq, sw)
    assert np.abs(S - L).max() < 0.2 * np.abs(L).max()                           # full rank: only the int8 rounding is left
    assert np.allclose(two_tier(L, S, np.ones(300, bool)), L)                    # all rows hot = the exact head
    assert np.allclose(two_tier(L, S, np.zeros(300, bool), M=300), L)            # every cold row rescored = the exact head
    c = np.zeros(300); c[[5, 7]] = (3, 9); h = hot_mask(c, 0.01); assert h.sum() == 3 and h[5] and h[7] and h[0]
    assert abs(np.exp(lsm_at(L, nxt)).max() - 1) < 1 and (lsm_at(L, nxt) <= 0).all()

def tok_text(rd):
    """token strings; byte-level BPE vocabularies (GPT-2 byte map) are mapped back to bytes"""
    f = rd.fields['tokenizer.ggml.tokens']; toks = [bytes(f.parts[i]) for i in f.data]
    if bytes(rd.fields['tokenizer.ggml.model'].parts[-1]).decode() != 'gpt2': return [t.decode('utf-8', 'ignore') for t in toks]
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    return [bytes(inv.get(ch, 63) for ch in t.decode('utf-8', 'ignore')).decode('utf-8', 'ignore') for t in toks]

def cov(root):
    """'cov': share of tokens outside arm A's hot set, by hot share: wikitext-2 train text (memo-19's wikiA.ptok), set, zh"""
    def ptok(f):
        a = np.fromfile(f, np.int32); i = 0; out = []
        while i < len(a): out.append(a[i + 2:i + 2 + a[i + 1]]); i += 2 + a[i + 1]
        return np.concatenate(out)
    for d, nv in (('yi', 64000), ('llama2', 32000), ('deepseek', 102400)):
        nx = lambda f: np.fromfile(os.path.join(root, 'lab/c3/head/m21', d, f + '.arows'), np.int32).reshape(-1, 5)[:, 4]
        c = np.bincount(nx('train'), minlength=nv).astype(np.float64); w = ptok(os.path.join(root, 'lab/c3/head/m19', d, 'wikiA.ptok'))
        for sh in (0.3, 0.4, 0.5, 0.7, 0.9):
            h = hot_mask(c, sh); print('%-8s hot %.1f: cold share of tokens: wikitext-2 train %.4f (n %d) | set next %.4f | zh next %.4f' % (d, sh, (~h[w]).mean(), len(w), (~h[nx('set-nosys')]).mean(), (~h[nx('zh24')]).mean()))

def main():
    demo(); root = sys.argv[1]
    if 'cov' in sys.argv: return cov(root)
    sys.path.insert(0, os.path.join(root, 'lab/llama.cpp-c3/gguf-py')); import gguf
    want = [x for x in sys.argv[2:] if x != 'x-only'] or ['yi', 'llama2', 'deepseek']   # 'x-only': score only the x24 dumps
    for lab, d, m in [("Yi", "yi", "yi15-6b"), ("Llama-2", "llama2", "llama2-7b"), ("DeepSeek", "deepseek", "deepseek7b")]:
        if d not in want: continue
        D = os.path.join(root, 'lab/c3/head/m21', d)
        rd = gguf.GGUFReader(os.path.join(root, 'lab/c3/models/%s-q4_0.gguf' % m))
        ow = next(t for t in rd.tensors if t.name == 'output.weight')
        W = gguf.quants.dequantize(ow.data, ow.tensor_type).astype(np.float32); nv, ne = W.shape
        cjk = np.array([any('一' <= ch <= '鿿' for ch in t) for t in tok_text(rd)])
        load = lambda f: (np.fromfile(os.path.join(D, f + '.arows'), np.int32).reshape(-1, 5), np.memmap(os.path.join(D, f + '.a16'), np.float16, 'r').reshape(-1, ne))
        tr = np.fromfile(os.path.join(D, 'train.arows'), np.int32).reshape(-1, 5)
        Hw = np.memmap(os.path.join(root, 'lab/c3/head/m19', d, 'wikiA.h16'), np.float16, 'r').reshape(-1, ne)
        ev = {'set (written line)': load('set-nosys')}
        cA = np.bincount(tr[:, 4], minlength=nv).astype(np.float64); CA = moment(Hw); arms = {'A': (cA, basis(CA))}
        print('\n== %s: %d rows x %d (%s); rows whose token holds a CJK ideograph: %d (%.3f)' % (lab, nv, ne, ow.tensor_type.name, cjk.sum(), cjk.mean()))
        print('   train next tokens %d, distinct %d (%.3f of rows); basis states %d' % (len(tr), (cA > 0).sum(), (cA > 0).mean(), len(Hw)))
        if os.path.exists(os.path.join(D, 'zh24.arows')):
            za, zh = load('zh24'); fit = za[:, 0] % 4 != 1; fi = np.flatnonzero(fit); si = np.flatnonzero(~fit)
            ev['zh (oasst1 Chinese, held out)'] = (za[si], zh, si)
            cz = np.bincount(za[fit, 4], minlength=nv).astype(np.float64)
            Cz = np.zeros_like(CA)
            for s in range(0, len(fi), 4096):
                x = np.asarray(zh[fi[s:s + 4096]], np.float64); Cz += x.T @ x
            arms['B'] = (cA / cA.sum() + cz / cz.sum(), basis(CA + Cz / len(fi)))
            print('   zh: %d rows, fit %d (distinct next %d), scored %d; scored next tokens that are CJK rows: %.3f' % (len(za), len(fi), (cz > 0).sum(), len(si), cjk[za[si, 4]].mean()))
        if os.path.exists(os.path.join(D, 'x24.arows')):                           # in no calibration: ebony_hr24_zh.py ru:60,ja,ko
            xa, xh = load('x24')
            for l, lo, hi in (('ru', 0, 60), ('ja', 60, 110), ('ko', 110, 115)):
                xi = np.flatnonzero((xa[:, 0] >= lo) & (xa[:, 0] < hi)); ev['other language, in no calibration: %s (oasst1)' % l] = (xa[xi], xh, xi)
        if 'x-only' in sys.argv: ev = {k: v for k, v in ev.items() if k.startswith('other')}
        cells = [(a, sh, k, M) for a in arms for sh in (0.3, 0.5) for k in (256, 512) for M in (0, 256)]
        hots = {(a, sh): hot_mask(arms[a][0], sh) for a in arms for sh in (0.3, 0.5)}
        sk = {(a, k): make_sketch(W, arms[a][1], k) for a in arms for k in (256, 512)}
        for a, sh in sorted(hots): print('   hot set %s %.1f: %d rows, CJK rows in it %d (%.3f of the CJK rows)' % (a, sh, hots[a, sh].sum(), (hots[a, sh] & cjk).sum(), (hots[a, sh] & cjk).sum() / max(cjk.sum(), 1)))
        for name, e in ev.items():
            ar, H = e[0], e[1]; ix = e[2] if len(e) > 2 else np.arange(len(ar)); nxt = ar[:, 4]; rep = ar[:, 1] >= 0
            acc = {c: [] for c in cells}; top1 = 0; nll = 0.0
            for s in range(0, len(ar), 256):
                h = np.asarray(H[ix[s:s + 256]], np.float32); t = nxt[s:s + 256]; L = h @ W.T; le = lsm_at(L, t); am = L.argmax(1)
                top1 += int((am == t).sum()); nll -= float(le.sum())
                pe = np.exp(L - L.max(1, keepdims=True)); pe /= pe.sum(1, keepdims=True)
                for a in arms:
                    for k in (256, 512):
                        S = sketch_logits(h, arms[a][1], k, *sk[a, k])
                        for shr in (0.3, 0.5):
                            hot = hots[a, shr]
                            for M in (0, 256):
                                T = two_tier(L, S, hot, M)
                                acc[a, shr, k, M].append(np.stack([le - lsm_at(T, t), T.argmax(1) == am, ~hot[t], pe @ (~hot).astype(np.float32)], 1))
            print(' -- scored on %s: %d positions (%d prompt, %d reply); exact head top-1 on next %.3f, exp(mean -log p) %.2f' % (name, len(ar), (~rep).sum(), rep.sum(), top1 / len(ar), np.exp(nll / len(ar))))
            print('    arm share rank  +R |  loss nat (prompt pos / reply pos) | agree  | next is cold | loss when cold | exact mass on cold rows | p99 loss')
            for c in cells:
                x = np.concatenate(acc[c]); cold = x[:, 2] > 0
                print('    %s   %.1f   %3d %3d | %+.4f (%+.4f / %+.4f) | %.4f | %.4f | %+.3f | %.4f | %+.3f' % (c[0], c[1], c[2], c[3], x[:, 0].mean(), x[~rep, 0].mean() if (~rep).any() else 0, x[rep, 0].mean() if rep.any() else 0, x[:, 1].mean(), cold.mean(), x[cold, 0].mean() if cold.any() else 0, x[:, 3].mean(), np.quantile(x[:, 0], 0.99)))
            sys.stdout.flush()

if __name__ == '__main__':
    main()
