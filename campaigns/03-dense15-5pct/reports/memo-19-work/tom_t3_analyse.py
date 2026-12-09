"""memo-19 T3, Tom: scores on the re-dump. Every number this prints is *host*.

  guesses  load a head trained by tools/c3_head_train.py (--tok), guess at every row of a prompt-set or official dump;
           write <out>.npz (guess, its softmax probability, hit) and <out>.miss (int32 triples {prompt, step, guess} of
           every missed guess, for tom_t3_hind)
  report   head top-1 and tokens per pass (tools/c3_head_train.py's own definitions); N5: the head's probability against
           being right; N8: the hindsight draft (needs <out>.hind from tom_t3_hind); N7: the int8 sketch in a basis fitted
           on wikitext-2 train decode states, rank 256 / 512, M = 16 / 64 / 256 rows rescored
usage: python -I -B tom_t3_analyse.py guesses <gguf-py> <model> <head.pt> <dump> <out>
       python -I -B tom_t3_analyse.py report  <gguf-py> <model> <wiki dump> <label>=<dump>:<out> ...
"""
import sys, os
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..'))
sys.path.insert(0, os.path.join(REPO, 'tools'))
from c3_head_train import load_dump, pairs, tau   # the definitions every earlier head number used


def head_matrix(gguf_py, model):
    sys.path.insert(0, gguf_py)
    import gguf
    rd = gguf.GGUFReader(model)
    ow = next((t for t in rd.tensors if t.name == 'output.weight'), None) or next(t for t in rd.tensors if t.name == 'token_embd.weight')
    W = gguf.quants.dequantize(ow.data, ow.tensor_type)
    et = next(t for t in rd.tensors if t.name == 'token_embd.weight')
    return rd, W, et


def silu(x):
    return x / (1.0 + np.exp(-x))


def cmd_guesses(gguf_py, model, head_pt, dump, out):
    import torch
    rd, W, et = head_matrix(gguf_py, model)
    import gguf
    E = gguf.quants.dequantize(et.data, et.tensor_type).astype(np.float16)
    Wh = W.astype(np.float16).astype(np.float32)         # as the training script scores: fp16 head, fp32 arithmetic
    sd = torch.load(head_pt, weights_only=True)
    assert sd['meta']['tok'] and sd['meta']['rank'] == 0, sd['meta']
    Wb, b, Wt = sd['W'].numpy(), sd['b'].numpy(), sd['Wt'].numpy()
    n_vocab, n_embd = W.shape
    rows, H = load_dump(dump, n_embd)
    g = np.full(len(rows), -1, np.int32); p = np.zeros(len(rows), np.float32)
    for s in range(0, len(rows), 512):
        x = np.asarray(H[s:s + 512], np.float32)
        x = x + silu(x @ Wb.T + E[rows[s:s + 512, 2]].astype(np.float32) @ Wt.T + b)
        lg = x @ Wh.T
        g[s:s + 512] = lg.argmax(1)
        m = lg.max(1, keepdims=True); p[s:s + 512] = 1.0 / np.exp(lg - m).sum(1)
    ia, ib = pairs(rows)
    hit = np.zeros(len(rows), bool); hit[ia] = g[ia] == rows[ib, 2]
    has_next = np.zeros(len(rows), bool); has_next[ia] = True
    np.savez(out + '.npz', g=g, p=p, hit=hit, has_next=has_next)
    miss = ia[~hit[ia]]
    order = np.lexsort((rows[miss, 1], rows[miss, 0])); miss = miss[order]
    np.stack([rows[miss, 0], rows[miss, 1], g[miss]], 1).astype(np.int32).tofile(out + '.miss')
    print(f'{os.path.basename(dump)}: rows {len(rows)}, pairs {len(ia)}, top1 {hit[ia].mean():.4f}, misses {len(miss)}')


def n8(rows, g, hit, miss_trip, d):
    """after a miss at row r: d_r guesses t_{r+2}; the head's own next guess is g at row r+1"""
    key = {(int(p), int(s)): i for i, (p, s) in enumerate(zip(rows[:, 0], rows[:, 1]))}
    n = agree = d_ok = h_ok = agree_ok = either = 0
    for (p, s, _), dv in zip(miss_trip, d):
        r1, r2 = key.get((p, s + 1)), key.get((p, s + 2))
        if r1 is None or r2 is None:
            continue
        t2 = rows[r2, 2]; hg = g[r1]
        n += 1; agree += dv == hg; d_ok += dv == t2; h_ok += hg == t2; agree_ok += (dv == hg) and hg == t2; either += (dv == t2) or (hg == t2)
    return dict(n=n, d_top1=d_ok / n, head_top1_there=h_ok / n, share_agree=agree / n,
                head_acc_in_agree=agree_ok / max(agree, 1), either=either / n)


def sketch(W, Hw, evals, ranks=(256, 512), Ms=(16, 64, 256)):
    C = np.zeros((W.shape[1],) * 2)
    for s in range(0, len(Hw), 4096):
        x = np.asarray(Hw[s:s + 4096], np.float64); C += x.T @ x
    ev, V = np.linalg.eigh(C); V = V[:, ::-1].astype(np.float32)
    out = {}
    for k in ranks:
        WV = W @ V[:, :k]; sw = np.maximum(np.abs(WV).max(1, keepdims=True), 1e-30) / 127; Wq = np.round(WV / sw).astype(np.float32)
        for name, (rows, H) in evals.items():
            truth = rows[:, 2]; cont = {M: 0 for M in (1,) + Ms}
            for s in range(0, len(rows), 256):
                hv = np.asarray(H[s:s + 256], np.float32) @ V[:, :k]
                sh = np.abs(hv).max(1, keepdims=True) / 127; hq = np.round(hv / sh)
                S = (hq @ Wq.T) * sw.T
                t = truth[s:s + 256]
                cont[1] += int((S.argmax(1) == t).sum())
                for M in Ms:
                    idx = np.argpartition(S, -M, axis=1)[:, -M:]
                    cont[M] += int((idx == t[:, None]).any(1).sum())
            out[(k, name)] = {M: v / len(rows) for M, v in cont.items()} | {'n': len(rows)}
    return out


def cmd_report(gguf_py, model, wiki, specs):
    rd, W, et = head_matrix(gguf_py, model)
    W = W.astype(np.float32)
    n_embd = W.shape[1]
    evals = {}
    for sp in specs:
        label, rest = sp.split('=', 1); dump, out = rest.split(':', 1)
        rows, H = load_dump(dump, n_embd); evals[label] = (rows, H)
        if not os.path.exists(out + '.npz'):
            print(f'\n[{label}] rows {len(rows)}: no head guesses ({out}.npz), sketch only'); continue
        z = np.load(out + '.npz'); g, p, hit, hn = z['g'], z['p'], z['hit'], z['has_next']
        ia, ib = pairs(rows)
        print(f'\n[{label}] rows {len(rows)} prompts {len(np.unique(rows[:, 0]))} pairs {len(ia)}')
        print(f'  head top-1 {hit[ia].mean():.4f}; tokens per pass {tau(rows, dict(zip(ia.tolist(), hit[ia].tolist())), set(rows[ia, 0].tolist())):.3f}')
        # N5: probability against being right
        pp, hh = p[ia], hit[ia]
        print(f'  N5: mean p {pp.mean():.3f} vs top-1 {hh.mean():.3f}; bins (p range: n, accuracy):', end='')
        for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
            m = (pp >= lo) & (pp < hi)
            print(f' [{lo:.1f},{hi:.1f}) {m.sum()} {hh[m].mean() if m.any() else float("nan"):.3f};', end='')
        print()
        for th in (0.16, 0.30, 0.50):
            m = pp >= th
            print(f'  N5 gate p >= {th:.2f}: share of rows {m.mean():.3f}, accuracy inside {hh[m].mean() if m.any() else float("nan"):.3f}, '
                  f'accuracy outside {hh[~m].mean() if (~m).any() else float("nan"):.3f}')
        if os.path.exists(out + '.hind'):
            trip = np.fromfile(out + '.miss', np.int32).reshape(-1, 3); d = np.fromfile(out + '.hind', np.int32)
            assert len(trip) == len(d)
            r = n8(rows, g, hit, trip, d)
            print('  N8 (after a miss): ' + ', '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in r.items()))
    Hw = load_dump(wiki, n_embd)[1]
    print(f'\nN7 sketch: basis from {len(Hw)} wikitext-2 train decode states ({os.path.basename(wiki)}); truth = the dump\'s greedy token')
    for (k, name), v in sketch(W, Hw, evals).items():
        print(f'  rank {k} int8 [{name}] n {v["n"]}: sketch top-1 = exact {v[1]:.4f}; exact in top-16 {v[16]:.4f}, top-64 {v[64]:.4f}, top-256 {v[256]:.4f}')


def selftest():
    rows = np.array([[0, 0, 5, 0], [0, 1, 6, 1], [0, 2, 7, 2], [0, 3, 8, 3]], np.int32)
    g = np.array([9, 7, 8, -1]); hit = np.array([False, True, True, False])
    r = n8(rows, g, hit, [(0, 0, 9)], [7])      # miss at row 0; d = 7 = t_2; head at row 1 guessed 7 too
    assert r['n'] == 1 and r['d_top1'] == 1 and r['share_agree'] == 1 and r['head_acc_in_agree'] == 1
    W = np.vstack([np.eye(4) * 3, np.full((4, 4), 0.5)]).astype(np.float32); rows2 = np.array([[0, 0, 2, 0]], np.int32); H = np.eye(4, dtype=np.float16)[2:3]
    o = sketch(W, np.eye(4, dtype=np.float16), {'x': (rows2, H)}, ranks=(4,), Ms=(2,))
    assert o[(4, 'x')][1] == 1.0 and o[(4, 'x')][2] == 1.0


if __name__ == '__main__':
    selftest()
    if sys.argv[1] == 'guesses':
        cmd_guesses(*sys.argv[2:7])
    elif sys.argv[1] == 'report':
        cmd_report(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif sys.argv[1] != 'selftest':
        sys.exit(__doc__)
