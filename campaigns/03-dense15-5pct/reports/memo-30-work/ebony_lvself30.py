#!/usr/bin/env python3
"""memo-30 lane B (Ebony): what a runtime needs to know about LV beyond T53's `reads`. NOT RUN on a model by me; only --selfcheck.

It runs memo-29's ebony_lazyv29.py unchanged on disk (the file is read, one hook line is added in memory after the line that
computes `mass` in lv_apply, and the text is executed as that script). Same arguments, same model run, same printed lines, plus:

  self      share of (step, KV head) whose OWN value row is asked at its own step (self-weight >= eps in a query head of the group).
            The own row is always new at its own step, so reads >= self: this is the floor under f at that eps.
  late      reads - self: steps where the head is read only because an older, still absent row is asked
  lag >= W  share of newly asked rows that are first asked W or more steps after their position (W 8, 16, 32, 64, 128):
            what a store bound "not asked within W steps = never" would cut off
  self-weight tail: share of (step, KV head) with max self-weight >= 0.005 .. 0.5 (eps-independent; printed once)
  <out>.npz per variant: reads, self, mass per (layer, KV head), for a per-head eps table (lazy only where it saves a read)

usage: <python with torch and gguf> -I -B ebony_lvself30.py <model.gguf> <train.ids> <test.ids> <n_test_chunks> LV5,LV10,LV20,LV50 [out.npz]
       <python with torch> -I -B ebony_lvself30.py --selfcheck
Every number printed is *host* and a screen (float activations, every position lazy)."""
import os, sys, torch

HERE = os.path.dirname(os.path.abspath(__file__))
LV29 = os.path.join(HERE, '..', 'memo-29-work', 'ebony_lazyv29.py')
ANCHOR = "    mass = float((s - su).sum(-1).mean())"
LAGS = (8, 16, 32, 64, 128)
TAIL = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
REC = {}                                              # variant -> list per layer of dict
G = {}


def SELF(s, m, av, new, rep):
    """s (n, nh, C, C) post-softmax; m asked, av present, new newly asked: (n, nkv, query, key) bool on the CPU"""
    n, nkv, C, _ = m.shape
    diag = m.diagonal(dim1=2, dim2=3)                                          # own row asked at its own step
    reads = new.any(-1)
    lag = torch.arange(C).view(C, 1) - torch.arange(C).view(1, C)              # query - key
    tot = max(int(new.sum()), 1)
    sw = s.diagonal(dim1=2, dim2=3).reshape(n, nkv, rep, C).amax(2).cpu()      # largest self-weight in the group
    drop = (s.cpu() * (~av).repeat_interleave(rep, 1).to(s.dtype)).sum(-1)     # mass dropped per (query head, step)
    r = {'self': float(diag.float().mean()), 'late': float((reads & ~diag).float().mean()), 'reads': float(reads.float().mean()),
         'lag': [int((new & (lag >= W)).sum()) / tot for W in LAGS],
         'tail': [float((sw >= t).float().mean()) for t in TAIL],
         'reads_h': reads.float().mean((0, 2)), 'self_h': diag.float().mean((0, 2)),
         'mass_h': drop.reshape(n, nkv, rep, C).mean((0, 2, 3))}
    REC.setdefault(G['cur']['name'] if 'cur' in G else 'selfcheck', []).append(r)


def source():
    src = open(LV29).read()
    assert src.count(ANCHOR) == 1, 'anchor line not found exactly once in ebony_lazyv29.py'
    return src.replace(ANCHOR, ANCHOR + "\n    SELF(s, m, av, new, rep)")


def selfcheck():
    g = {'__name__': 'lv29', '__file__': LV29, 'SELF': SELF}
    exec(compile(source(), LV29, 'exec'), g)
    torch.manual_seed(1)
    n, nh, rep, C, eps = 2, 8, 2, 40, 0.03
    s = torch.softmax(torch.randn(n, nh, C, C) * 3 + torch.triu(torch.full((C, C), float('-inf')), 1), -1)
    su, st = g['lv_apply'](s, eps, False, rep)
    r = REC['selfcheck'][-1]
    selfc = reads = far = newc = 0
    for b in range(n):
        for k in range(nh // rep):
            have = set()
            for q in range(C):
                ask = {t for t in range(q + 1) if any(float(s[b, k * rep + j, q, t]) >= eps for j in range(rep))}
                selfc += q in ask; nw = ask - have; reads += bool(nw); have |= ask
                newc += len(nw); far += sum(1 for t in nw if q - t >= 8)
    tot = n * (nh // rep) * C
    assert abs(r['self'] - selfc / tot) < 1e-6 and abs(r['reads'] - reads / tot) < 1e-6 and abs(r['reads'] - st[0]) < 1e-6, r
    assert abs(r['late'] - (reads - selfc) / tot) < 1e-6 and abs(r['lag'][0] - far / newc) < 1e-6, r
    assert abs(float(r['mass_h'].mean()) - st[2]) < 1e-6                         # per-head dropped mass averages to lv29's `mass`
    assert r['self'] <= r['reads'] and r['tail'][0] >= r['tail'][-1]
    import tempfile; report(os.path.join(tempfile.mkdtemp(), 't.npz'))
    print('selfcheck ok: self, late, reads and lag equal a step-by-step count on random causal attention; reads >= self')


def report(out):
    print('\nLV self-weight statistics (*host* screen; every position lazy); mean over layers:')
    save = {}
    for i, (name, rows) in enumerate(REC.items()):
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        lag = [sum(r['lag'][j] for r in rows) / len(rows) for j in range(len(LAGS))]
        print(f'{name:6s} reads {mean("reads"):.3f} = self {mean("self"):.3f} (floor) + late {mean("late"):.3f};  first asked at lag >= '
              + ' '.join(f'{W}: {v:.3f}' for W, v in zip(LAGS, lag)))
        print('       self per layer: ' + ' '.join(f'{r["self"]:.2f}' for r in rows))
        if i == 0:
            print('       self-weight tail, share of (step, KV head) with a self-weight >= '
                  + ' '.join(f'{t}: {sum(r["tail"][j] for r in rows) / len(rows):.3f}' for j, t in enumerate(TAIL)))
        for k in ('reads_h', 'self_h', 'mass_h'): save[f'{name}:{k}'] = torch.stack([r[k] for r in rows]).numpy()
        rh, mh = torch.stack([r['reads_h'] for r in rows]), torch.stack([r['mass_h'] for r in rows])
        print('       per-head table: heads with reads <= 0.5: %.3f of heads; if only those are lazy, reads %.3f, mass dropped %.4f'
              % (float((rh <= 0.5).float().mean()), float(torch.where(rh <= 0.5, rh, torch.ones_like(rh)).mean()),
                 float(torch.where(rh <= 0.5, mh, torch.zeros_like(mh)).mean())))
    if out:
        import numpy as np
        np.savez(out, **save); print('per-head arrays written to', out)


if __name__ == '__main__':
    if sys.argv[1:] == ['--selfcheck']: selfcheck(); sys.exit(0)
    out = sys.argv.pop(6) if len(sys.argv) > 6 else None
    G.update(__name__='__main__', __file__=LV29, SELF=SELF)
    sys.argv[0] = LV29
    exec(compile(source(), LV29, 'exec'), G)
    report(out)
