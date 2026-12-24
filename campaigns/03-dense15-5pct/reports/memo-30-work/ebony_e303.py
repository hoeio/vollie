#!/usr/bin/env python3
"""memo-30 E30-3 (Ebony): what a shortlist head costs in perplexity, without runtime code. NOT RUN on a model by me; only --selfcheck.

Input: ebony_e303_dump's files for TRAIN chunks and for the first 40 TEST chunks of wikitext-2 (final states of the runtime at
positions 255 .. 510 of each 512-token chunk; 256 .. 510 are llama-perplexity's scored positions, the same at -b 512 and -ub 1),
and the served head read from the GGUF (Q6_K decoded as memo-20's tom_t10_planes.q6k, kept as int8 codes and scales).
Screens:  sk512 / sk256  int8 sketch: the head projected on the top 512 (first 256) second-moment directions of train states
          plane          the served file's own 2-bit high plane times the sub-block scales (Q6_K heads only)
Forms:    screen x M (256, 1,024, 4,096 rows taken by the screen) x free rows off / on (context tokens, the previous step's
          256 best exact rows, the 1,024 most frequent train targets)
Tails:    screen, cap, flat as defined in ebony_head30.py. Constants a, b (least squares on rows outside S), a mass shift per
          tail and mu come from train chunks that the basis did not use. The tail of each form is chosen by its train ratio.
TRAIN only decides basis, constants and the choice; TEST is only scored.
Per form and tail: loss ratio to the exact head (and its standard error over chunks), argmax inside S, target inside S, and the
added loss split in two parts that sum to it:  outside = mean(exact logit of the target - the logit the form gives it), nonzero
only when the target is outside S;  normaliser = mean(log-sum-exp of the form - of the exact head).
Checks before any result (exit 3 if one fails):
  A  the dump tool's own running perplexity equals llama-perplexity's log, chunk by chunk, within 0.05 %  (same tokens and chunks)
  B  the exact head in this arithmetic gives the dump tool's running perplexity within 0.3 % at every chunk and 0.15 % at the end
     (float states in fp16 and a float head against the runtime's integer Q6_K dot)
usage: python -I -B ebony_e303.py analyse <gguf-py> <model.gguf> <train prefix> <test prefix> <llama-perplexity stock log> <out.json>
       python -I -B ebony_e303.py verdict <a.json> <b.json> <c.json>      (DeepSeek is recognised by 'deepseek' in the file name)
       python -I -B ebony_e303.py --selfcheck
Every number printed is *host*. Lines (memo-30 lane B section 5): pass = some form reading <= 25 % of the head's bytes with
ratio <= 1.005 and argmax inside S >= 0.999 on all three; kill = every form reading <= 50 % has ratio > 1.02 on DeepSeek."""
import sys, os, re, json, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MS, RANKS, TAILS = (256, 1024, 4096), (512, 256), ('screen', 'cap', 'flat')
NPREV, NFREQ, FIT = 256, 1024, 8                       # free rows; the last FIT train chunks fit the tails, the others the basis
TOL_A, TOL_B, TOL_B_END = 5e-4, 3e-3, 1.5e-3
VB = 8192                                              # vocabulary rows per block


def lse(x):
    m = x.max(1); m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide='ignore'): return m + np.log(np.exp(x - m[:, None]).sum(1, dtype=np.float64))


def q8k(H, top=-127.0):
    """lead, 2026-12-24: the runtime's Q6_K head reads the state as Q8_K (int8, one scale per 256 values, -127 / signed largest magnitude as in
    quantize_row_q8_K_ref); widths not a multiple of 256 pass through (self-test)"""
    if H.shape[1] % 256: return H
    b = H.reshape(len(H), -1, 256); m = np.take_along_axis(b, np.abs(b).argmax(2)[..., None], 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(m == 0, 0, top / m).astype(np.float32); d = np.where(s == 0, 0, 1 / s).astype(np.float32)
    return (np.minimum(127, np.rint(s * b)) * d).astype(np.float32).reshape(H.shape)


class Head:
    """q int8 codes [V, d] and scales s [V, d/16] (Q6_K), or W float32 [V, d] for any other type (then no plane screen)"""
    def __init__(self, q=None, s=None, W=None):
        self.q, self.s, self.W = q, s, W
        self.V, self.d = (q if q is not None else W).shape
        self.row_bytes = self.d * 210 / 256 if q is not None else None

    def block(self, a, b, plane=False):
        if self.W is not None: return self.W[a:b]
        q = self.q[a:b]
        if plane: q = (((q.astype(np.int16) + 32) >> 4 << 4) - 32).astype(np.float32) + 7.5
        return (q.reshape(b - a, -1, 16) * self.s[a:b, :, None]).reshape(b - a, self.d).astype(np.float32)

    def logits(self, H, plane=False):
        out = np.empty((len(H), self.V), np.float32)
        if self.q is not None: H = q8k(H)
        for a in range(0, self.V, VB): out[:, a:a + VB] = H @ self.block(a, min(a + VB, self.V), plane).T
        return out


def load_head(gguf_py, model):
    sys.path.insert(0, gguf_py); sys.path.insert(0, os.path.join(HERE, '..', 'memo-20-work'))
    import gguf
    t = next(t for t in gguf.GGUFReader(model).tensors if t.name == 'output.weight')
    d, V = int(t.shape[0]), int(t.shape[1])
    if t.tensor_type != gguf.GGMLQuantizationType.Q6_K:
        h = Head(W=gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32).reshape(V, d))
        h.row_bytes = np.asarray(t.data).nbytes / V
        return h
    from tom_t10_planes import q6k
    raw = np.asarray(t.data).reshape(-1); rb = d * 210 // 256
    q = np.empty((V, d), np.int8); s = np.empty((V, d // 16), np.float32)
    for a in range(0, V, VB):
        b = min(a + VB, V); q[a:b], s[a:b], _ = q6k(raw[a * rb:b * rb], b - a, d)
    return Head(q, s)


class Dump:
    def __init__(self, prefix=None, H=None, tok=None, nll=None):
        if prefix:
            n, C, d, V, bos, first = (int(x) for x in open(prefix + '.meta').read().split())
            assert C == 512 and first == 256
            H = np.memmap(prefix + '.h16', np.float16, 'r').reshape(n, 256, d)
            tok = np.fromfile(prefix + '.tok', np.int32).reshape(n, C); nll = np.fromfile(prefix + '.nll', np.float32).reshape(n, 255)
        self.H, self.tok, self.nll, self.n = H, tok, nll, len(H)
        self.C = tok.shape[1]; self.first = self.C - H.shape[1]                       # rows are positions first - 1 .. C - 2


def sketch_tables(head, dumps_H):
    C = np.zeros((head.d, head.d))
    for H in dumps_H:
        x = np.asarray(H, np.float64).reshape(-1, head.d); C += x.T @ x
    Vk = np.linalg.eigh(C)[1][:, ::-1][:, :max(RANKS)].astype(np.float32)
    WV = np.concatenate([head.block(a, min(a + VB, head.V)) @ Vk for a in range(0, head.V, VB)])
    sw = np.maximum(np.abs(WV).max(1), 1e-30) / 127
    return Vk, np.round(WV / sw[:, None]).astype(np.float32), sw.astype(np.float32)


def screens(head, H, sk):
    Vk, Wq, sw = sk
    hv = H @ Vk; sh = np.maximum(np.abs(hv).max(1, keepdims=True), 1e-30) / 127; hq = np.round(hv / sh)
    out = {'sk%d' % r: (hq[:, :r] @ Wq[:, :r].T) * sw[None, :] * sh for r in RANKS if r <= Vk.shape[1]}
    if head.q is not None: out['plane'] = head.logits(H, plane=True)
    return out


def chunk(head, sk, H, tok, first, freq, consts, acc, mode, ms=MS):
    """one chunk: H [P + 1, d] states of positions first - 1 .. , tok the chunk's tokens. mode fit1 | fit2 | eval"""
    H = np.asarray(H, np.float32); E = head.logits(H); X = screens(head, H, sk)
    n, V = len(H) - 1, head.V; ar = np.arange(n)
    tgt = tok[first + 1:first + 1 + n]
    Es = E[1:]; lseE = lse(Es); et = Es[ar, tgt].astype(np.float64); amax = Es.argmax(1)
    Fm = np.zeros((n, V), bool); Fm[:, freq] = True
    Fm[ar[:, None], np.argpartition(-E[:-1], NPREV - 1, axis=1)[:, :NPREV]] = True      # the previous step's best exact rows
    for j in range(n): Fm[j, tok[:first + 1 + j]] = True                                # the context, the token read included
    exact_nll = lseE - et
    for name, Xa in X.items():
        Xs = Xa[1:]; top = max(ms)
        o = np.argpartition(-Xs, top - 1, axis=1)[:, :top] if top < V else np.tile(np.arange(V), (n, 1))
        o = np.take_along_axis(o, np.argsort(-np.take_along_axis(Xs, o, 1), axis=1, kind='stable'), 1)
        for M in ms:
            base = np.zeros((n, V), bool); base[ar[:, None], o[:, :M]] = True
            for fr in (0, 1):
                S = base | Fm if fr else base
                form = '%s:%d:%d' % (name, M, fr)
                lseS = lse(np.where(S, Es, -np.inf)); mS = np.where(S, Es, np.inf).min(1)
                tin, ain, size = S[ar, tgt], S[ar, amax], S.sum(1)
                tailE = lse(np.where(S, -np.inf, Es))
                A = acc.setdefault(form, {})
                if mode == 'fit1':
                    x, y = Xs[~S].astype(np.float64), Es[~S].astype(np.float64)
                    for k, v in (('n', x.size), ('x', x.sum()), ('y', y.sum()), ('xx', (x * x).sum()), ('xy', (x * y).sum()),
                                 ('mu', (1 - np.exp(lseS - lseE)).sum()), ('pos', n)): A[k] = A.get(k, 0.0) + float(v)
                    continue
                a, b, ds, dc, mu = consts[form]
                t = a * Xs + b
                tc = np.minimum(t + dc, mS[:, None].astype(np.float32))
                ls_, lc_ = lse(np.where(S, -np.inf, t + ds)), lse(np.where(S, -np.inf, tc))
                if mode == 'fit2':
                    for k, v in (('e', np.exp(tailE - lseS).sum()), ('s', np.exp(ls_ - lseS).sum()), ('c', np.exp(lc_ - lseS).sum())):
                        A[k] = A.get(k, 0.0) + float(v)
                    continue
                full = size == V
                lf_ = np.where(full, -np.inf, lseS + np.log(mu / (1 - mu)))
                tails = {'screen': (ls_, (t + ds)[ar, tgt]), 'cap': (lc_, tc[ar, tgt]),
                         'flat': (lf_, lf_ - np.log(np.maximum(V - size, 1)))}
                for tl, (lt, tv) in tails.items():
                    out = et - np.where(tin, et, tv); nrm = np.logaddexp(lseS, lt) - lseE
                    R = A.setdefault(tl, {'out': [], 'norm': [], 'ain': 0, 'tin': 0, 'size': 0, 'n': 0})
                    R['out'].append(float(out.mean())); R['norm'].append(float(nrm.mean()))
                    R['ain'] += int(ain.sum()); R['tin'] += int(tin.sum()); R['size'] += int(size.sum()); R['n'] += n
    return exact_nll


def bytes_share(head, form, size):
    name, M, fr = form.split(':'); rb = head.row_bytes
    table = 82 / 210 * head.V * rb if name == 'plane' else head.V * int(name[2:]) + int(name[2:]) * head.d * 4
    return (table + size * rb) / (head.V * rb)


def summarise(head, acc):
    res = {}
    for form, A in acc.items():
        res[form] = {}
        for tl, R in A.items():
            tot = np.array(R['out']) + np.array(R['norm'])
            res[form][tl] = {'ratio': float(np.exp(tot.mean())), 'se': float(tot.std(ddof=1) / np.sqrt(len(tot))) if len(tot) > 1 else 0.0,
                             'outside': float(np.mean(R['out'])), 'normaliser': float(np.mean(R['norm'])),
                             'argmax_in': R['ain'] / R['n'], 'target_in': R['tin'] / R['n'], 'rows': R['size'] / R['n'],
                             'bytes': float(bytes_share(head, form, R['size'] / R['n']))}
    return res


def running(nll): return np.exp(np.cumsum(nll.sum(1)) / (np.arange(len(nll)) + 1) / nll.shape[1])


def run(head, train, test, ref, ms=MS, fit=FIT, log=print):
    """ref: llama-perplexity's running values per chunk for the test chunks, or None. Returns the result dict or exits 3."""
    if ref is not None:
        ra = running(test.nll); da = np.abs(ra / ref[:test.n] - 1).max()
        log('check A: dump tool against llama-perplexity, largest running difference %.5f %% (limit %.3f %%)' % (100 * da, 100 * TOL_A))
        if da > TOL_A: log('STOP: the dump is not llama-perplexity\'s chunks'); sys.exit(3)
    nb = train.n - fit; assert nb >= 1
    sk = sketch_tables(head, [train.H[c] for c in range(nb)])
    freq = np.argsort(-np.bincount(train.tok[:nb, 1:].ravel(), minlength=head.V), kind='stable')[:min(NFREQ, head.V)]
    acc1, acc2, tr, te = {}, {}, {}, {}
    fitc = range(nb, train.n)
    for c in fitc: chunk(head, sk, train.H[c], train.tok[c], train.first, freq, None, acc1, 'fit1', ms)
    consts = {}
    for form, A in acc1.items():
        den = A['n'] * A['xx'] - A['x'] ** 2
        a = (A['n'] * A['xy'] - A['x'] * A['y']) / den if A['n'] > 1 and den > 0 else 1.0
        b = (A['y'] - a * A['x']) / A['n'] if A['n'] else 0.0
        consts[form] = [float(a), float(b), 0.0, 0.0, float(min(max(A['mu'] / A['pos'], 1e-9), 0.5))]
    for c in fitc: chunk(head, sk, train.H[c], train.tok[c], train.first, freq, consts, acc2, 'fit2', ms)
    for form, A in acc2.items():
        for i, k in ((2, 's'), (3, 'c')):
            if A['e'] > 0 and A[k] > 0: consts[form][i] = float(np.log(A['e'] / A[k]))
    for c in fitc: chunk(head, sk, train.H[c], train.tok[c], train.first, freq, consts, tr, 'eval', ms)
    exact = np.array([chunk(head, sk, test.H[c], test.tok[c], test.first, freq, consts, te, 'eval', ms) for c in range(test.n)])
    rb = running(exact); rt = running(test.nll); dB = np.abs(rb / rt - 1)
    log('check B: exact head here against the runtime, largest running difference %.4f %% (limit %.2f %%), at the end %.4f %% (limit %.2f %%); PPL %.4f against %.4f'
        % (100 * dB.max(), 100 * TOL_B, 100 * dB[-1], 100 * TOL_B_END, rb[-1], rt[-1]))
    if dB.max() > TOL_B or dB[-1] > TOL_B_END: log('STOP: the exact head in this arithmetic is not the runtime\'s head'); sys.exit(3)
    trs, tes = summarise(head, tr), summarise(head, te)
    return {'V': head.V, 'd': head.d, 'chunks': test.n, 'consts': consts, 'train': trs, 'test': tes,
            'chosen': {f: min(TAILS, key=lambda t: trs[f][t]['ratio']) for f in trs}}


def line(form, tl, r):
    return ('%-14s %-6s bytes %5.1f %%  ratio %.4f (se %.4f)  argmax in S %.4f  target in S %.4f  added loss %+.5f = outside %+.5f + normaliser %+.5f'
            % (form, tl, 100 * r['bytes'], r['ratio'], r['se'], r['argmax_in'], r['target_in'], r['outside'] + r['normaliser'], r['outside'], r['normaliser']))


def report(res, log=print):
    el = [f for f in res['train'] if res['train'][f][res['chosen'][f]]['bytes'] <= 0.25] or list(res['train'])
    best = min(el, key=lambda f: res['train'][f][res['chosen'][f]]['ratio'])
    log('\nchosen on train (lowest train ratio among forms reading <= 25 %% of the head): %s, tail %s; its TEST result, %d chunks:' % (best, res['chosen'][best], res['chunks']))
    log('  ' + line(best, res['chosen'][best], res['test'][best][res['chosen'][best]]))
    log('\nall forms, TEST (* = the tail chosen on train); form = screen:M:free rows')
    for f in res['test']:
        for tl in TAILS: log(' %s%s' % ('*' if res['chosen'][f] == tl else ' ', line(f, tl, res['test'][f][tl])))


def verdict(paths, log=print):
    R = {p: json.load(open(p)) for p in paths}
    forms = set.intersection(*[set(r['test']) for r in R.values()])
    worst = lambda f, tl, part, key, fn: fn(r[part][f][tl][key] for r in R.values())
    joint = {f: min(TAILS, key=lambda t: worst(f, t, 'train', 'ratio', max)) for f in forms}
    el = [f for f in forms if worst(f, joint[f], 'test', 'bytes', max) <= 0.25]
    ok = [f for f in el if worst(f, joint[f], 'train', 'argmax_in', min) >= 0.999] or el
    if not ok: log('E30-3: no form reads <= 25 % on every subject: pass line not met'); best = None
    else:
        best = min(ok, key=lambda f: worst(f, joint[f], 'train', 'ratio', max))
        log('form chosen on train for all subjects: %s, tail %s; TEST:' % (best, joint[best]))
        for p, r in R.items(): log('  %-28s %s' % (os.path.basename(p), line(best, joint[best], r['test'][best][joint[best]])))
        met = worst(best, joint[best], 'test', 'ratio', max) <= 1.005 and worst(best, joint[best], 'test', 'argmax_in', min) >= 0.999
        log('E30-3 pass line (ratio <= 1.005 and argmax in S >= 0.999 on all): %s' % ('MET' if met else 'not met'))
    ds = [r for p, r in R.items() if 'deepseek' in os.path.basename(p).lower()]
    if ds:
        half = {f: ds[0]['test'][f][ds[0]['chosen'][f]] for f in ds[0]['test']}
        half = {f: v for f, v in half.items() if v['bytes'] <= 0.5}
        k = bool(half) and all(v['ratio'] > 1.02 for v in half.values())
        log('E30-3 kill line (every form reading <= 50 %% above 1.02 on DeepSeek): %s (lowest %.4f of %d forms)'
            % ('MET: HS and HP closed as budget levers' if k else 'not met', min(v['ratio'] for v in half.values()) if half else float('nan'), len(half)))
    else: log('E30-3 kill line: no DeepSeek file given')
    return best


def selfcheck():
    import tempfile
    sys.path.insert(0, HERE); from ebony_head30 import hybrid
    rng = np.random.default_rng(0); V, d, P = 640, 64, 24
    q = rng.integers(-32, 32, (V, d)).astype(np.int8); s = (rng.random((V, d // 16)).astype(np.float32) + 0.5) * 0.02
    head = Head(q, s); W = head.block(0, V)
    def build(n):
        C = 2 * P + 2; first = P + 1                                                   # rows = positions first - 1 .. C - 2 (P + 1 rows)
        H = (W[rng.integers(0, V, (n, P + 1))] * 3 + rng.standard_normal((n, P + 1, d)) * 1.5).astype(np.float16)
        tok = rng.integers(0, V, (n, C)).astype(np.int32); nll = np.zeros((n, P), np.float32)
        for c in range(n):
            E = head.logits(np.asarray(H[c, 1:], np.float32)); L = E - lse(E)[:, None]; p = np.exp(L); p /= p.sum(1, keepdims=True)
            t = np.array([rng.choice(V, p=p[j]) for j in range(P)]); tok[c, first + 1:first + 1 + P] = t
            nll[c] = -L[np.arange(P), t]
        D = Dump(H=H, tok=tok, nll=nll); assert D.first == first
        return D
    global NPREV, NFREQ, RANKS
    NPREV, NFREQ, RANKS = 8, 16, (32, 16)
    train, test = build(10), build(6)
    quiet = lambda *a: None
    res = run(head, train, test, running(test.nll), ms=(16, 64, V), fit=3, log=quiet)
    for f in res['test']:
        for tl in TAILS:
            r = res['test'][f][tl]
            if ':%d:' % V in f:                                                         # M = V is the stock head
                assert abs(r['ratio'] - 1) < 1e-6 and r['argmax_in'] == 1 and r['target_in'] == 1 and abs(r['outside']) < 1e-9, (f, tl, r)
            assert abs(np.log(r['ratio']) - r['outside'] - r['normaliser']) < 1e-9
            if f.endswith(':0') and tl == 'flat': assert r['outside'] >= -1e-9 or r['target_in'] < 1
    # one form against ebony_head30.hybrid, chunk by chunk, with the fitted constants
    sk = sketch_tables(head, [train.H[c] for c in range(7)]); form = 'plane:16:0'; a, b, ds, dc, mu = res['consts'][form]
    tot = []
    for c in range(test.n):
        H = np.asarray(test.H[c], np.float32); E = head.logits(H)[1:].astype(np.float64); X = head.logits(H, plane=True)[1:].astype(np.float64)
        tgt = test.tok[c, test.first + 1:test.first + 1 + P]
        tot.append(np.mean(hybrid(E, a * X + b + ds, 16, tgt, 'screen')[0] - (lse(E) - E[np.arange(P), tgt])))
    assert abs(np.exp(np.mean(tot)) - res['test'][form]['screen']['ratio']) < 1e-4, (np.exp(np.mean(tot)), res['test'][form]['screen']['ratio'])
    assert res['test']['plane:64:0']['cap']['argmax_in'] >= res['test']['sk16:16:0']['cap']['argmax_in'] - 0.2
    report(res, quiet)
    d_ = tempfile.mkdtemp(); ps = [os.path.join(d_, n + '.json') for n in ('yi', 'llama2', 'deepseek')]
    for p in ps: json.dump(res, open(p, 'w'))
    verdict(ps, quiet)
    bad = Dump(H=test.H, tok=test.tok, nll=test.nll + 0.05)                              # a runtime that disagrees must stop the run
    try: run(head, train, bad, None, ms=(16,), fit=3, log=quiet); raise AssertionError('check B did not stop')
    except SystemExit as e: assert e.code == 3
    try: run(head, train, test, running(test.nll) * 1.01, ms=(16,), fit=3, log=quiet); raise AssertionError('check A did not stop')
    except SystemExit as e: assert e.code == 3
    print('selfcheck ok: M = V is the stock head; parts sum to the added loss; one form equals ebony_head30.hybrid; checks A and B stop a wrong dump')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selfcheck']: selfcheck()
    elif len(a) == 7 and a[0] == 'analyse':
        head = load_head(a[1], a[2]); train, test = Dump(a[3]), Dump(a[4])
        ref = np.array([float(x) for x in re.findall(r'\[\d+\](\d+\.\d+)', open(a[5]).read())])
        assert len(ref) >= test.n, 'the reference log has fewer chunks than the dump'
        print('%s: head %d x %d, %s; train chunks %d (%d for the basis, %d for the tails), test chunks %d'
              % (os.path.basename(a[2]), head.V, head.d, 'Q6_K' if head.q is not None else 'not Q6_K (no plane screen)', train.n, train.n - FIT, FIT, test.n))
        res = run(head, train, test, ref); json.dump(res, open(a[6], 'w')); report(res)
        print('\npeak RSS %.2f GB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == 'darwin' else 2 ** 20)))
    elif len(a) >= 2 and a[0] == 'verdict': verdict(a[1:])
    else: sys.exit(__doc__)
