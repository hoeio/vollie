#!/usr/bin/env python3
"""memo-21 (Ebony) V1: a fused proposer for the width-2 guess: copy (longest earlier match of the context's suffix)
or the trained head, chosen per step by match length and the head's own probability. Counting only; every number
printed is *host*. Reads Tom's T3 dumps and head guesses (lab/c3/head/m19/<subject>/, untracked); writes nothing.
Run from anywhere: python3 -I -B ebony_fuse21.py [repo root]
Rule (two integers and one threshold, the same for every model): use the copy candidate when its match length is
>= N and the head's probability is < TH; otherwise the head. N and TH are fitted on the even-numbered prompts of the
32-prompt set of all three subjects together and scored on the odd-numbered prompts, the official prompt (host text)
and the phone's own official text, which the fit never sees."""
import os, sys
import numpy as np
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))
SUBJ = ("yi", "llama2", "deepseek")
DUMPS = (("set", "eval"), ("official", "official"), ("phone", "phoneoff"))
T3_TOP1 = {("yi", "set"): 0.349, ("llama2", "set"): 0.449, ("deepseek", "set"): 0.457,        # tom-host-tests.md 3.2
           ("yi", "official"): 0.419, ("llama2", "official"): 0.258, ("deepseek", "official"): 0.323}
T3_TAU = {("yi", "set"): 1.306, ("llama2", "set"): 1.402, ("deepseek", "set"): 1.426,
          ("yi", "official"): 1.391, ("llama2", "official"): 1.185, ("deepseek", "official"): 1.333,
          ("yi", "phone"): 1.455, ("llama2", "phone"): 1.143, ("deepseek", "phone"): 1.391}
NMAX = 8
W3_COST = 1.18      # *estimated*: a width-3 pass against a width-2 pass at 2,150 (third column 0.49 on the GPU, e 0.65 on the CPU)

def match(ctx, nmax=NMAX):
    """longest suffix of ctx (<= nmax tokens) that occurs earlier; -> (length, successor, successor's successor or None).
    Newest occurrence wins, as tools/c3_head_t1.py's lookup (which stops at 3)."""
    for n in range(min(nmax, len(ctx) - 1), 0, -1):
        suf = ctx[-n:]
        for s in range(len(ctx) - n - 1, -1, -1):
            if ctx[s:s + n] == suf:
                return n, ctx[s + n], (ctx[s + n + 1] if s + n + 1 < len(ctx) else None)
    return 0, None, None

def load(subj, dump, out):
    d = os.path.join(REPO, "lab/c3/head/m19", subj)
    rows = np.fromfile(os.path.join(d, dump + ".rows"), dtype=np.int32).reshape(-1, 4)
    raw = np.fromfile(os.path.join(d, dump + ".ptok"), dtype=np.int32)
    z = np.load(os.path.join(d, "h-" + out + ".npz"))
    ptok, i = {}, 0
    while i < len(raw):
        p, n = int(raw[i]), int(raw[i + 1]); ptok[p] = raw[i + 2:i + 2 + n].tolist(); i += 2 + n
    seqs = {}
    for p in np.unique(rows[:, 0]):
        idx = np.where(rows[:, 0] == p)[0]; idx = idx[np.argsort(rows[idx, 1])]
        y = rows[idx, 2].tolist()
        st = []                                   # per row j with a row j+1: head guess, head p, match length, copy 1, copy 2
        for j in range(len(y) - 1):
            n, c1, c2 = match(ptok[int(p)] + y[:j + 1])
            st.append((int(z["g"][idx[j]]), float(z["p"][idx[j]]), n, c1, c2))
        seqs[int(p)] = (y, st)
    return seqs

def pick(st, N, TH):
    g, p, n, c1, _ = st
    return c1 if (n >= N and p < TH) else g

def run(seqs, rule, only=None, burst=None):
    """-> top-1 over guesses, tokens per pass, and tokens per unit of width-2 pass cost when burst=(Nb) adds a third
    position (the copy's second successor) on passes whose match length is >= Nb and whose guess is the copy's."""
    ok = n = tok = passes = 0; cost = 0.0
    for p, (y, st) in seqs.items():
        if only is not None and (p % 2) != only: continue
        gs = [rule(s) for s in st]
        hit = [g == y[j + 1] for j, g in enumerate(gs)]
        ok += sum(hit); n += len(hit)
        j = 0
        while j < len(y):
            passes += 1; c = 1.0; step = 1
            if j < len(st):
                if hit[j]: step = 2
                if burst is not None and st[j][2] >= burst and gs[j] == st[j][3] and st[j][4] is not None and j + 2 < len(y):
                    c = W3_COST
                    if hit[j] and st[j][4] == y[j + 2]: step = 3
            cost += c; j += step
        tok += len(y)
    return ok / max(n, 1), tok / max(passes, 1), tok / max(cost, 1e-9)

def demo():
    assert match([1, 2, 3, 9, 8, 1, 2, 3]) == (3, 9, 8) and match([5, 6]) == (0, None, None) and match([4, 7, 4]) == (1, 7, 4)
    y = [5, 6, 7, 8, 9]; st = [(0, .9, 0, None, None), (0, .1, 2, 7, 8), (0, .9, 0, None, None), (9, .9, 0, None, None)]
    assert run({0: (y, st)}, lambda s: s[0])[:2] == (1 / 4, 5 / 4)                 # head: one hit at row 3 -> passes at rows 0, 1, 2, 3
    assert run({0: (y, st)}, lambda s: pick(s, 1, .5))[:2] == (2 / 4, 5 / 3)       # the copy repairs row 1 -> passes at rows 0, 1, 3
    assert abs(run({0: (y, st)}, lambda s: pick(s, 1, .5), burst=1)[2] - 5 / (1 + W3_COST + 1)) < 1e-9   # row 1 commits three
    return True

def main():
    demo()
    D = {(s, n): load(s, f, n) for s in SUBJ for n, f in DUMPS}
    head = lambda s: s[0]
    print("V1 fused proposer. All numbers *host* (counts on Tom's T3 dumps and head-tok1500 guesses). Yi / Llama-2 / DeepSeek.")
    for (s, n), want in T3_TOP1.items():                                           # self-check against Tom's printed values
        t1, tau, _ = run(D[(s, n)], head)
        assert abs(t1 - want) < 0.0006 and abs(tau - T3_TAU[(s, n)]) < 0.0006, (s, n, t1, tau)
    # fit one rule for all three subjects on the even prompts of the set
    grid = [(N, TH) for N in range(1, NMAX + 1) for TH in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)]
    def fit_score(N, TH, only): return [run(D[(s, "set")], lambda x: pick(x, N, TH), only)[1] for s in SUBJ]
    best = max(grid, key=lambda g: min(a - b for a, b in zip(fit_score(*g, 0), [run(D[(s, "set")], head, 0)[1] for s in SUBJ])))
    bsum = max(grid, key=lambda g: sum(fit_score(*g, 0)))
    print(f"fitted on even set prompts: max-min-gain rule N {best[0]} TH {best[1]}; max-sum rule N {bsum[0]} TH {bsum[1]}")
    N, TH = bsum
    ths = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)
    tab = {0: 0.0}
    for n in range(1, NMAX + 1):                     # hits on the fit half, pooled over the three subjects, per match length
        def hits(th):
            k = 0
            for sj in SUBJ:
                for p, (y, st) in D[(sj, "set")].items():
                    if p % 2: continue
                    for j, x in enumerate(st):
                        if x[2] == n: k += (x[3] if x[1] < th else x[0]) == y[j + 1]
            return k
        tab[n] = max(ths, key=hits)
    for n in range(2, NMAX + 1): tab[n] = max(tab[n], tab[n - 1])     # monotone: a longer match is trusted at least as much
    print("per-length thresholds (copy when head p < th[match length]), fitted on even set prompts, made monotone:", tab)
    ptab = lambda x: x[3] if x[1] < tab[x[2]] else x[0]
    f3 = lambda xs, p=3: " / ".join(f"{x:.{p}f}" for x in xs)
    rules = (("head alone (T3)", head, None), ("copy first, n >= 1, else head (memo-09 'ah', nmax 8)", lambda x: pick(x, 1, 1.01), None),
             ("rule T's form (r24): copy when match >= 2, else head (longest match up to 8 here, 3 there)", lambda x: pick(x, 2, 1.01), None),
             (f"fused: copy when match >= {N} and head p < {TH}", lambda x: pick(x, N, TH), None),
             (f"max-min rule: match >= {best[0]}, p < {best[1]}", lambda x: pick(x, *best), None),
             ("fused, per-length thresholds", ptab, None),
             ("oracle: head or copy, whichever is right (upper bound of any selector)", "oracle", None),
             (f"per-length + width-3 burst at match >= 4 (tokens per width-2 pass cost, W3 {W3_COST})", ptab, 4),
             (f"per-length + width-3 burst at match >= 8", ptab, 8))
    for label, only in (("set, odd prompts (held out from the fit)", 1), ("set, all 32 prompts", None), ("official prompt, host text (31 pairs)", "official"),
                        ("official prompt, the phone's text (31 pairs)", "phone")):
        print(f"\n== {label}: top-1 | tokens per pass ==")
        for rl, rule, burst in rules:
            out = []
            for s in SUBJ:
                seqs = D[(s, only if isinstance(only, str) else "set")]; o = None if isinstance(only, str) else only
                if rule == "oracle":
                    # truth-aware selector: needs y, so score by hand
                    ok = n = tok = passes = 0
                    for p, (y, st) in seqs.items():
                        if o is not None and p % 2 != o: continue
                        hit = [(x[0] == y[j + 1]) or (x[3] == y[j + 1]) for j, x in enumerate(st)]
                        ok += sum(hit); n += len(hit); j = 0
                        while j < len(y):
                            passes += 1; j += 2 if (j < len(st) and hit[j]) else 1
                        tok += len(y)
                    out.append((ok / n, tok / passes, tok / passes))
                else:
                    out.append(run(seqs, rule, o, burst))
            print(f"  {rl:<92s} {f3([x[0] for x in out])} | {f3([x[2] if burst else x[1] for x in out])}")
    print("\n== where the copy candidate is right, by match length (set, all prompts): n rows, copy accuracy, head accuracy on the same rows ==")
    for s in SUBJ:
        line = []
        for n in range(0, NMAX + 1):
            c = h = k = 0
            for p, (y, st) in D[(s, "set")].items():
                for j, x in enumerate(st):
                    if x[2] == n or (n == NMAX and x[2] >= n): k += 1; c += x[3] == y[j + 1]; h += x[0] == y[j + 1]
            line.append(f"{n}: {k} {c / max(k, 1):.2f} {h / max(k, 1):.2f}")
        print(f"  {s:8s} " + "; ".join(line))

if __name__ == "__main__":
    main()
