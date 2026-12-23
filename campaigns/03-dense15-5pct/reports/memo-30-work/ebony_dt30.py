#!/usr/bin/env python3
"""memo-30 lane B (Ebony): T54 = E29-2, the DT oracle from logits. NOT RUN on a model by me; only --selfcheck was run.

DT (memo-29 lane B section 3): two levels of the column rule, the deeper one for tokens of a class known before the pass.
This script decides from three llama-perplexity runs per subject (stock, rule at the shipped share, rule deeper), each with
--kl-divergence-base, whether the added loss of the deeper level follows a class. Every position took the same level in each
run, so damage carried through the KV store by other positions is inside the numbers (it overstates DT's cost, not its gain).

  extract <run.kl> <out.npz>     per scored position: -log p(target), log p(top), the id read, from the tool's 16-bit log-probs
  analyse <dir> <subject> ...    reads <dir>/<subject>-{stock,ship,deep}.npz, prints the classes and the two lines
  --selfcheck                    synthetic file against a direct log-softmax; planted pass and kill cases

Lines (memo-29 lane B section 7, fixed there before any run):
  pass  a real-signal class holding >= 25 % of positions whose mean added loss at the deeper level is <= the all-token mean
        at the shipped level, on both subjects
  kill  the oracle class's (stock top probability >= 0.9) mean added loss at the deeper level is > 0.6 x the all-token mean
        at that level, on either subject
Real-signal classes are fitted on chunks 1 to 20 and scored on 21 to 40 (FIT = first half of the chunks):
  id-loss   ids read, ordered by their mean added loss at the deeper level on the fit half (>= 3 occurrences), to 30 % of positions
  id-conf   ids read, ordered by the mean stock top probability of the pass that read them, to 30 %
  prev      the probability the previous step gave the token now read (teacher forced: exp(-loss) of the position before), top 30 %
  both      id-conf at 50 % and prev above a fit threshold, to 30 %
Four classes are tried, so one of them passing by chance is more likely than for one; the output prints all four.
Every number printed is *host*."""
import sys, os, struct
import numpy as np

COVER, MINCOV, KILLX, ORACLE_P = 0.30, 0.25, 0.6, 0.9


def extract(path, out):
    with open(path, 'rb') as f:
        assert f.read(8) == b'_logits_', 'not a --kl-divergence-base file'
        n_ctx, n_vocab, n_chunk = struct.unpack('<3i', f.read(12))
        toks = np.fromfile(f, '<i4', n_chunk * n_ctx).reshape(n_chunk, n_ctx)
        nv, first = 2 * ((n_vocab + 1) // 2) + 4, n_ctx // 2
        npos = n_ctx - 1 - first
        nll = np.zeros((n_chunk, npos), np.float32); top = np.zeros_like(nll); clipped = 0
        ar = np.arange(npos)
        for c in range(n_chunk):
            a = np.fromfile(f, '<u2', npos * nv)
            assert a.size == npos * nv, 'file ends inside chunk %d of %d (run not finished?)' % (c + 1, n_chunk)
            a = a.reshape(npos, nv)
            hdr = np.ascontiguousarray(a[:, :4]).view('<f4')          # scale, min_log_prob per position
            q = a[:, 4:4 + n_vocab]
            qt = q[ar, toks[c, first + 1:first + 1 + npos]]
            nll[c] = -(hdr[:, 0] * qt + hdr[:, 1]); top[c] = hdr[:, 0] * q.max(1) + hdr[:, 1]
            clipped += int((qt == 0).sum())                           # target more than 16 below the top logit: loss is a floor
        assert f.read(1) == b'', 'bytes left after the last chunk'
    np.savez(out, nll=nll, top=top, ids=toks[:, first:first + npos], n_vocab=n_vocab, n_ctx=n_ctx, clipped=clipped)
    print('%s: chunks %d, positions %d, vocab %d, PPL %.4f (compare with the log\'s final estimate), clipped targets %d'
          % (os.path.basename(path), n_chunk, nll.size, n_vocab, float(np.exp(nll.astype(np.float64).mean())), clipped))


def se(x, mask):
    """mean over masked positions and its standard error from per-chunk means"""
    m = np.array([x[c][mask[c]].mean() for c in range(len(x)) if mask[c].any()])
    return float(x[mask].mean()) if mask.any() else float('nan'), float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float('nan')


def id_set(ids, key, cover, minn=3):
    """ids with the smallest mean key (>= minn occurrences), taken until they cover `cover` of the positions"""
    u, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    mean = np.bincount(inv.ravel(), key.ravel().astype(np.float64)) / cnt
    order = [j for j in np.argsort(mean, kind='stable') if cnt[j] >= minn]
    take, got = [], 0
    for j in order:
        if got >= cover * ids.size: break
        take.append(u[j]); got += cnt[j]
    return np.array(take)


def subject(d, name):
    z = {a: np.load(os.path.join(d, '%s-%s.npz' % (name, a))) for a in ('stock', 'ship', 'deep')}
    ids = z['stock']['ids']
    assert all(np.array_equal(z[a]['ids'], ids) for a in z), 'the three runs did not score the same tokens'
    s = z['stock']['nll'].astype(np.float64)
    dS, dD = z['ship']['nll'] - s, z['deep']['nll'] - s
    ptop = np.exp(z['stock']['top'].astype(np.float64))
    prev = np.full(s.shape, np.nan); prev[:, 1:] = np.exp(-s[:, :-1])            # probability given to the token now read
    n = len(s); fit = n // 2
    F, S = slice(0, fit), slice(fit, n)
    allm = np.ones(s.shape, bool)
    print('\n%s: %d chunks, %d positions; stock PPL %.4f, shipped x %.4f, deeper x %.4f; clipped targets %s'
          % (name, n, s.size, np.exp(s.mean()), np.exp(dS.mean()), np.exp(dD.mean()), [int(z[a]['clipped']) for a in z]))
    if dS.mean() <= 0 or dD.mean() <= 0:
        print('  VOID: a rule level adds no loss in this sample'); return None, None
    orc = ptop >= ORACLE_P
    mo, eo = se(dD, orc); ma, ea = se(dD, allm)
    kill = mo > KILLX * ma
    print('  oracle (stock top p >= %.1f): %.1f %% of positions; added loss at the deeper level %.5f (se %.5f) against all-token %.5f (se %.5f); ratio %.2f -> kill line %s'
          % (ORACLE_P, 100 * orc.mean(), mo, eo, ma, ea, mo / ma, 'MET' if kill else 'not met'))
    for lab, v in (('stock top p', ptop), ('prev p of the token read', prev)):
        ok = ~np.isnan(v); e = np.quantile(v[ok], np.linspace(0, 1, 6)); e[-1] += 1e-9
        print('  added loss at the deeper level by fifth of %s: ' % lab +
              ' '.join('%.4f' % dD[ok & (v >= e[j]) & (v < e[j + 1])].mean() if (ok & (v >= e[j]) & (v < e[j + 1])).any() else '-' for j in range(5)))
    conf_ids = lambda cov: id_set(ids[F], -ptop[F], cov)
    half = np.isin(ids, conf_ids(0.5))
    pf = prev[F][half[F] & ~np.isnan(prev[F])]
    tau_both = np.quantile(pf, max(0.0, 1 - COVER * half[F].size / max(pf.size, 1))) if pf.size else 2.0
    cls = {'id-loss': np.isin(ids, id_set(ids[F], dD[F], COVER)),
           'id-conf': np.isin(ids, conf_ids(COVER)),
           'prev': prev >= np.nanquantile(prev[F], 1 - COVER),
           'both': half & (prev >= tau_both)}
    ship_all, ship_se = se(dS[S], allm[S])
    print('  scored on chunks %d to %d; all-token added loss at the shipped level there: %.5f (se %.5f)' % (fit + 1, n, ship_all, ship_se))
    passed = []
    for k, m in cls.items():
        m = np.where(np.isnan(prev), False, m) if k in ('prev', 'both') else m
        cov = m[S].mean(); md, ed = se(dD[S], m[S]); rest = se(dS[S], ~m[S])[0]
        ok = cov >= MINCOV and md <= ship_all
        if ok: passed.append(k)
        mixed = cov * md + (1 - cov) * rest                                   # easy tokens deeper, the rest at the shipped level
        print('  %-8s holds %.1f %% (fit half %.1f %%); added loss at the deeper level %.5f (se %.5f) -> pass line %s; '
              'mix estimate %.5f against %.5f all-shipped' % (k, 100 * cov, 100 * m[F].mean(), md, ed, 'MET' if ok else 'not met', mixed, ship_all))
    return passed, kill


def analyse(d, names):
    res = {nm: subject(d, nm) for nm in names}
    if any(r[0] is None for r in res.values()): print('\nT54: VOID'); return
    kill = [nm for nm, r in res.items() if r[1]]
    common = set.intersection(*[set(r[0]) for r in res.values()])
    print('\nT54 kill line (either subject): %s' % ('MET on %s: DT closed' % ', '.join(kill) if kill else 'not met'))
    print('T54 pass line (one class on every subject): %s' % ('MET by %s' % ', '.join(sorted(common)) if common else 'not met'))
    if common and kill: print('both lines met: the kill line was written for the oracle and decides; report both')


def selfcheck():
    import tempfile
    rng = np.random.default_rng(0); d = tempfile.mkdtemp()
    n_ctx, n_vocab, n_chunk = 16, 101, 3                                       # odd vocabulary: the writer pads to even
    toks = rng.integers(0, n_vocab, (n_chunk, n_ctx)).astype('<i4')
    first, nv = n_ctx // 2, 2 * ((n_vocab + 1) // 2) + 4
    npos = n_ctx - 1 - first
    logits = (rng.standard_normal((n_chunk, npos, n_vocab)) * 4).astype(np.float32)
    p = os.path.join(d, 't.kl')
    with open(p, 'wb') as f:                                                   # perplexity.cpp's writer, in numpy
        f.write(b'_logits_' + struct.pack('<3i', n_ctx, n_vocab, n_chunk) + toks.tobytes())
        for c in range(n_chunk):
            a = np.zeros((npos, nv), '<u2')
            for i in range(npos):
                x = logits[c, i]; mx = x.max(); mn = max(x.min(), mx - 16)
                lse = np.float32(np.log(np.exp((x - mx).astype(np.float64)).sum()))
                sc = np.float32((mx - mn) / 65535.0)
                a[i, :4] = np.array([sc, mn - mx - lse], '<f4').view('<u2')
                a[i, 4:4 + n_vocab] = np.where(x > mn, np.rint((x - mn) / sc), 0).astype('<u2')
            f.write(a.tobytes())
    extract(p, os.path.join(d, 't.npz')); z = np.load(os.path.join(d, 't.npz'))
    ls = logits - np.log(np.exp(logits.astype(np.float64)).sum(-1, keepdims=True))
    for c in range(n_chunk):
        for i in range(npos):
            assert abs(z['nll'][c, i] + ls[c, i, toks[c, first + i + 1]]) < 5e-4 or ls[c, i, toks[c, first + i + 1]] < ls[c, i].max() - 16
            assert abs(z['top'][c, i] - ls[c, i].max()) < 5e-4 and z['ids'][c, i] == toks[c, first + i]

    def fake(tag, follows):                                                    # 40 chunks; easy flag e drives every signal
        C, P = 40, 255
        e = rng.random((C, P + 1)) < 0.4
        ids = np.where(e, rng.integers(0, 50, e.shape), rng.integers(50, 400, e.shape))[:, :P]
        stock = np.where(e[:, 1:], 0.05, 2.5) + 0.01 * rng.random((C, P))      # loss at i is small when token i + 1 is easy, so
                                                                               # the prev p of the token read at i follows e[i]
        top = np.log(np.where(e[:, :P], 0.97, 0.4))
        dD = (np.where(e[:, :P], 0.005, 0.12) if follows else 0.08) + 0.02 * rng.standard_normal((C, P))
        dS = 0.03 + 0.02 * rng.standard_normal((C, P))
        for a, x in (('stock', stock), ('ship', stock + dS), ('deep', stock + dD)):
            np.savez(os.path.join(d, '%s-%s.npz' % (tag, a)), nll=x.astype(np.float32), top=top.astype(np.float32), ids=ids, clipped=0)
    fake('follows', True); fake('flat', False)
    pa, ka = subject(d, 'follows'); pb, kb = subject(d, 'flat')
    assert set(pa) == {'id-loss', 'id-conf', 'prev', 'both'} and not ka, (pa, ka)
    assert pb == [] and kb, (pb, kb)
    print('\nselfcheck ok: the reader equals a direct log-softmax on a synthetic file; a planted class passes, a flat added loss kills')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selfcheck']: selfcheck()
    elif len(a) == 3 and a[0] == 'extract': extract(a[1], a[2])
    elif len(a) >= 3 and a[0] == 'analyse': analyse(a[1], a[2:])
    else: sys.exit(__doc__)
