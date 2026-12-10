"""memo-20 T11, Tom: prompt-to-prompt spread of head top-1 and tokens per pass, in 31-pair windows. *host* numbers only.

Windows: 32 consecutive decode rows (31 pairs) of one prompt of the 32-prompt set; 'first' = rows at steps 0..31 (the same
place in the answer as the official prompt's 32 rows), 'all' = every non-overlapping window from step 0. tokens per pass and
top-1 use tools/c3_head_train.py's tau and pairs on the window alone, as T3 scored the official prompt.
usage: python -I -B tom_t11_spread.py <set dump> <set guesses .npz> <label>=<dump>:<guesses .npz> ...
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../tools'))
from c3_head_train import pairs, tau

W = 32


def score(rows, hit):
    """top-1 over pairs and tau of a set of rows; hit is per row (guess at row j == token of row j+1)"""
    ia, _ = pairs(rows)
    return hit[ia].mean(), tau(rows, {int(j): bool(hit[j]) for j in ia})


def windows(rows, hit):
    out = []
    for p in np.unique(rows[:, 0]):
        idx = np.where(rows[:, 0] == p)[0]; idx = idx[np.argsort(rows[idx, 1])]
        for k, a in enumerate(range(0, len(idx) - W + 1, W)):
            w = idx[a:a + W]
            if rows[w[-1], 1] - rows[w[0], 1] != W - 1:
                continue
            t1, tp = score(rows[w], hit[w])
            out.append((int(p), k, t1, tp))
    return np.array(out)


def main(set_dump, set_npz, others):
    rows = np.fromfile(set_dump + '.rows', np.int32).reshape(-1, 4); hit = np.load(set_npz)['hit']
    t1, tp = score(rows, hit)
    print(f'set, whole: top-1 {t1:.3f}, tokens per pass {tp:.3f}')
    win = windows(rows, hit)
    for name, m in (('first', win[:, 1] == 0), ('all', np.ones(len(win), bool))):
        v = win[m]
        print(f'  {name} windows n {len(v)}: tokens per pass p10 {np.percentile(v[:, 3], 10):.3f} p25 {np.percentile(v[:, 3], 25):.3f} '
              f'median {np.median(v[:, 3]):.3f} p75 {np.percentile(v[:, 3], 75):.3f} p90 {np.percentile(v[:, 3], 90):.3f} '
              f'min {v[:, 3].min():.3f} max {v[:, 3].max():.3f}; top-1 p10 {np.percentile(v[:, 2], 10):.3f} median {np.median(v[:, 2]):.3f} '
              f'p90 {np.percentile(v[:, 2], 90):.3f}')
    for sp in others:
        label, rest = sp.split('=', 1); dump, npz = rest.split(':', 1)
        r2 = np.fromfile(dump + '.rows', np.int32).reshape(-1, 4); h2 = np.load(npz)['hit']
        o1, op = score(r2, h2)
        line = f'{label}: top-1 {o1:.3f}, tokens per pass {op:.3f};'
        for name, m in (('first', win[:, 1] == 0), ('all', np.ones(len(win), bool))):
            v = win[m]
            line += f' {name}: share of windows below {np.mean(v[:, 3] < op):.3f} (top-1 below {np.mean(v[:, 2] < o1):.3f}),'
        print(line)


def selftest():
    rows = np.array([[0, s, s, 0] for s in range(64)], np.int32)
    hit = np.zeros(64, bool); hit[:32:2] = True                  # first window: 16 hits of 31 pairs
    w = windows(rows, hit)
    assert len(w) == 2 and abs(w[0, 2] - 16 / 31) < 1e-9 and abs(w[0, 3] - 32 / 16) < 1e-9 and w[1, 3] == 1.0


if __name__ == '__main__':
    selftest()
    if len(sys.argv) > 2:
        main(sys.argv[1], sys.argv[2], sys.argv[3:])
