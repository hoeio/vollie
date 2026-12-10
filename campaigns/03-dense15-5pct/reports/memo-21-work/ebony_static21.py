#!/usr/bin/env python3
"""memo-21 (Ebony) V1b: a third proposer source, a static n-gram store of the model's own greedy text (the head's
training dump, 1,500 prompts; SAM-Decoding's "static automaton"). Counting only; every number is *host*.
Rule: copy from the context when its match is >= 2 (rule T's form); else the store's most frequent successor when the
store's match is >= NS tokens and it was seen >= CMIN times; else the head. NS and CMIN are fitted on the even prompts of
the set (three subjects pooled) and scored on the odd prompts, the official prompt and the phone's text.
Run: python3 -I -B ebony_static21.py"""
import os, sys
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ebony_fuse21 as F
NMAX = 6

def store(subj):
    rows = np.fromfile(os.path.join(F.REPO, "lab/c3/head/m19", subj, "train.rows"), dtype=np.int32).reshape(-1, 4)
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    cnt = [defaultdict(Counter) for _ in range(NMAX + 1)]
    for seg in np.split(rows[:, 2], np.flatnonzero(np.diff(rows[:, 0])) + 1):
        y = seg.tolist()
        for e in range(1, len(y)):
            for n in range(1, min(NMAX, e) + 1): cnt[n][tuple(y[e - n:e])][y[e]] += 1
    return [{k: v.most_common(1)[0] for k, v in c.items()} for c in cnt]

def static_guess(st, y_hist):
    """longest suffix of the reply so far (the store holds replies only) found in the store -> (length, token, count)."""
    for n in range(min(NMAX, len(y_hist)), 0, -1):
        r = st[n].get(tuple(y_hist[-n:]))
        if r is not None: return n, r[0], r[1]
    return 0, None, 0

def demo():
    st = [dict(), {(1,): (2, 3)}, {(1, 2): (9, 1)}] + [dict()] * (NMAX - 2)
    assert static_guess(st, [5, 1, 2]) == (2, 9, 1) and static_guess(st, [1]) == (1, 2, 3) and static_guess(st, [7]) == (0, None, 0)

def main():
    demo(); F.demo()
    D = {(s, n): F.load(s, f, n) for s in F.SUBJ for n, f in F.DUMPS}
    S = {s: store(s) for s in F.SUBJ}
    SG = {k: {p: [static_guess(S[k[0]], y[:j + 1]) for j in range(len(st))] for p, (y, st) in seqs.items()} for k, seqs in D.items()}
    def run(key, NS, CMIN, only=None, src="all"):
        seqs = {}
        for p, (y, st) in D[key].items():
            new = []
            for j, x in enumerate(st):
                n, t, c = SG[key][p][j]
                g = x[3] if x[2] >= 2 else (t if (src == "all" and n >= NS and c >= CMIN) else x[0])
                new.append((g,) + x[1:])
            seqs[p] = (y, new)
        return F.run(seqs, lambda s: s[0], only)
    grid = [(ns, cm) for ns in range(2, NMAX + 1) for cm in (1, 2, 3, 5)]
    best = max(grid, key=lambda g: sum(run((s, "set"), *g, 0)[1] for s in F.SUBJ))
    print(f"V1b static store (the head's own training replies). *host*. Fitted on even set prompts: store match >= {best[0]}, seen >= {best[1]} times.")
    f3 = lambda xs: " / ".join(f"{x:.3f}" for x in xs)
    for label, dump, only in (("set, odd prompts (held out)", "set", 1), ("set, all", "set", None), ("official, host text", "official", None), ("official, phone text", "phone", None)):
        a = [run((s, dump), 99, 99, only, "ctx") for s in F.SUBJ]; b = [run((s, dump), *best, only) for s in F.SUBJ]
        print(f"  {label:<28s} rule T form: top-1 {f3([x[0] for x in a])} tokens/pass {f3([x[1] for x in a])} | + store: top-1 {f3([x[0] for x in b])} tokens/pass {f3([x[1] for x in b])}")
    for s in F.SUBJ:      # where the store has a long match: its accuracy against the head's on the same rows (set, no context match >= 2)
        line = []
        for n in range(1, NMAX + 1):
            k = c = h = 0
            for p, (y, st) in D[(s, "set")].items():
                for j, x in enumerate(st):
                    m, t, _ = SG[(s, "set")][p][j]
                    if x[2] < 2 and m == n: k += 1; c += t == y[j + 1]; h += x[0] == y[j + 1]
            line.append(f"{n}: {k} {c / max(k, 1):.2f} {h / max(k, 1):.2f}")
        print(f"  {s:8s} store match length: n rows, store accuracy, head accuracy there: " + "; ".join(line))

if __name__ == "__main__":
    main()
