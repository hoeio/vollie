#!/usr/bin/env python3
"""memo-22 (Ebony) L1: what a logit bonus delta on the guessed token would add to first-token acceptance. Counting
only; every number printed is *host*. Reads Tom's T3 dumps and head guesses (lab/c3/head/m19/<subject>/, untracked);
writes nothing. Run: python3 -I -B ebony_bonus22.py [repo root]
With the bonus, the guess g for row j+1 is committed when logit(g) + delta >= the largest logit of row j+1. The dumps
hold the top-64 ids and the gap between the best and the second-best logit, so the count is exact for guesses at
rank 1 and 2 and a LOWER bound overall (a guess at rank 3 or below is counted as rejected).
ponytail: counted on the stock greedy text; a decode with the bonus follows another text after the first changed
token. The perplexity side is not measured here (needs a teacher-forced dump: test T26)."""
import os, sys
import numpy as np
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))
DELTAS = (0.0, 0.25, 0.5, 1.0, 2.0)

def count(subj, dump, out):
    d = os.path.join(REPO, "lab/c3/head/m19", subj)
    rows = np.fromfile(os.path.join(d, dump + ".rows"), dtype=np.int32).reshape(-1, 4)
    topk = np.fromfile(os.path.join(d, dump + ".topk"), dtype=np.int32).reshape(-1, 64)
    gap = np.fromfile(os.path.join(d, dump + ".gap"), dtype=np.float32)
    g = np.load(os.path.join(d, "h-" + out + ".npz"))["g"]
    assert len(rows) == len(topk) == len(gap) == len(g)
    assert (topk[:, 0] == rows[:, 2]).mean() > 0.999          # column 2 is the row's argmax
    n = 0; r1 = 0; r2gaps = []; rank_le = {4: 0, 8: 0, 64: 0}
    for p in np.unique(rows[:, 0]):
        idx = np.where(rows[:, 0] == p)[0]; idx = idx[np.argsort(rows[idx, 1])]
        for a, b in zip(idx[:-1], idx[1:]):                     # guess made at row a for row b
            n += 1
            w = np.where(topk[b] == g[a])[0]
            if len(w) == 0: continue
            r = int(w[0]) + 1
            for k in rank_le: rank_le[k] += r <= k
            if r == 1: r1 += 1
            elif r == 2: r2gaps.append(float(gap[b]))
    r2gaps = np.array(r2gaps)
    acc = [(r1 + int((r2gaps <= dl).sum())) / n for dl in DELTAS]
    return n, acc, len(r2gaps) / n, {k: v / n for k, v in rank_le.items()}

if __name__ == "__main__":
    print("L1 logit bonus on the head's guess: first-token acceptance (*host*, lower bound for delta > 0), T3 heads (1,500 prompts)")
    print("subject dump     pairs  " + "  ".join(f"d={d:<4}" for d in DELTAS) + "  rank2  rank<=4 rank<=8 rank<=64")
    for s in ("yi", "llama2", "deepseek"):
        for dump, out in (("eval", "set"), ("official", "official")):
            n, acc, r2, rk = count(s, dump, out)
            print(f"{s:8s} {out:8s} {n:5d}  " + "  ".join(f"{a:.4f}" for a in acc) + f"  {r2:.3f}  {rk[4]:.3f}   {rk[8]:.3f}   {rk[64]:.3f}")
