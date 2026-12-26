#!/usr/bin/env python3
"""memo-34 N3 (Ebony's idea, Bonnie's run): open the second position only when the guess is likely right. *host* hit rates; tok/s *estimated* by model34.
Confidence: logistic fit on (guesser's own log-odds, copy-rule match length, agreement), 4 folds by prompt, so no prompt is scored by a fit that saw it.
usage: lab/venv-c3/bin/python -B gate34.py <yi|llama2|deepseek> <layer.pt|-> <name>"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(f"{HERE}/bonnie_swap34.py").read()
assert src.rstrip().endswith("\nmain()"); src = src.rstrip()[:-len("main()")]
__file__ = f"{HERE}/bonnie_swap34.py"; exec(src); sys.path.insert(0, HERE); import model34 as P
I = {"yi": 0, "llama2": 1, "deepseek": 2}[subj]
def fit(X, y, it=30):
    X = np.c_[X, np.ones(len(X))]; b = np.zeros(X.shape[1])
    for _ in range(it): p = 1 / (1 + np.exp(-X @ b)); g = X.T @ (y - p) - 1e-2 * b; b += np.linalg.solve((X.T * (p * (1 - p))) @ X + 1e-2 * np.eye(len(b)), g)
    return lambda Z: 1 / (1 + np.exp(-np.c_[Z, np.ones(len(Z))] @ b))
def walk(reps, thr, c1, c2):
    t = tok = w2 = hit = n = 0
    for p, h in reps:
        j, m = 0, len(h) + 1; tok += m
        while j < m:
            n += 1
            if j < len(h) and p[j] >= thr: t += c2; w2 += 1; hit += h[j]; j += 1 + int(h[j])
            else: t += c1; j += 1
    return tok / n, w2 / n, hit / max(w2, 1), t / tok
def run():
    E, Wt = T.load_base(); HB = head_block(E); L = T.load_eagle("q4_0")[0] if lpt != "-" else None
    def out(X): lp = torch.log_softmax(X @ Wt.T, 1).max(1); return lp.indices.numpy(), lp.values.numpy()
    def g_head(A, nx):
        r = []
        for s in range(0, len(A), 1024):
            h = torch.from_numpy(A[s:s+1024].astype(np.float32)); e = E[torch.as_tensor(nx[s:s+1024].astype(np.int64))]
            r.append(out(h + torch.nn.functional.silu(h @ HB["W"].T + e @ HB["Wt"].T + HB["b"])))
        return [np.concatenate(z) for z in zip(*r)]
    def g_layer(A, nx):
        X = torch.cat((E[torch.as_tensor(nx.astype(np.int64))], torch.from_numpy(A.astype(np.float32))), 1) @ L["fc"].T + L["fcb"]
        return out(T.layer(L, X, torch.arange(len(A))))
    D = {}
    for gn, gf in ({"head": g_head} | ({lname: g_layer} if L else {})).items():
        for name in ("set", "official", "phone"):
            seqs, ptok = T.load_dump(f"{T.D21}/{name}-nosys"); reps = []
            for p, (ar, A) in seqs.items():
                r = np.where(ar[:, 1] >= 0)[0]; y = ar[r, 4]; g, lp = gf(A, ar[:, 4]); g, lp = g[r][:-1], lp[r][:-1]
                mm = matches(ptok[p], y[:-1].tolist()); n = np.array([k for k, _ in mm]); c = np.array([c for _, c in mm]); tt = n >= 2
                d = np.where(tt, c, g); lo = lp - np.log1p(-np.exp(np.minimum(lp, -1e-6)))
                X = np.c_[lo * ~tt, lo * (tt & (c == g)), lo * (tt & (c != g)), tt, tt & (c == g), np.minimum(n, 8) * tt]
                reps.append((X.astype(float), (d == y[1:]).astype(float)))
            D[name] = reps
        S = D["set"]; F = [fit(np.concatenate([x for k, (x, _) in enumerate(S) if k % 4 != q]), np.concatenate([h for k, (_, h) in enumerate(S) if k % 4 != q])) for q in range(4)]
        allf = fit(np.concatenate([x for x, _ in S]), np.concatenate([h for _, h in S]))
        PR = {"set": [(F[k % 4](x), h) for k, (x, h) in enumerate(S)], **{n: [(allf(x), h) for x, h in D[n]] for n in ("official", "phone")}}
        p = np.concatenate([a for a, _ in PR["set"]]); h = np.concatenate([b for _, b in PR["set"]]); o = np.argsort(-p)
        print(f"{subj} {gn} + T, set: n {len(h)}, acceptance {h.mean():.3f}; hit rate of the most confident 20/30/40/50/60 %: " + " ".join(f"{h[o[:int(len(o)*q)]].mean():.3f}" for q in (.2, .3, .4, .5, .6)))
        dr = 1.9 if gn == "head" else 6.5
        for st in P.ST:
            for cpu in ("row", "4row"):
                for hs in (False, True):
                    hd = P.F[I] * P.HEAD[P.ST[st][5]][I] * (P.HS[I] if hs else 1)
                    c1 = 1e3 / P.tok(I, st, draft=dr, hs=hs) - hd; c2 = 1e3 / P.tok(I, st, w=2, cpu=cpu, draft=dr, hs=hs) - hd; r = []
                    for name in PR:
                        u = c1
                        for _ in range(4): u = walk(PR[name], (c2 - c1) / u, c1, c2)[3]   # open if p saves more than it costs: p u > c2 - c1
                        ta, sh, hi, u = walk(PR[name], (c2 - c1) / u, c1, c2); a = walk(PR[name], -1, c1, c2)[3]
                        r.append(f"{name} {1e3/(u+hd):5.2f} (always {1e3/(a+hd):5.2f}; share {sh:.2f}, hit {hi:.2f}, tau {ta:.2f})")
                    print(f"   {st:9s} {cpu:4s} {'HS' if hs else '  '} w1 {P.tok(I, st, hs=hs):5.2f}, C2 {c2/c1:.2f}: " + " | ".join(r))
with torch.no_grad(): run()
