#!/usr/bin/env python3
"""memo-24 (Bonnie), *host*, seconds: does a reference-relative skip rule drop more columns than TEAL's zero-relative rule
at the SAME dropped input energy?  Reads EXISTING dumps only (memo-21 T19/T23, tools/c3_head_dump.cpp, C3_HEAD_ALLPOS):
  <m>/set-nosys.l16  the last layer's input (residual, before attn_norm)  -> a = RMSNorm(l16) * attn_norm.weight = the
                     q|k|v input of the last layer
  <m>/set-nosys.a16  the final state after output_norm = the head's input
No model run, no new dump. Text = the 32-prompt chat set with greedy replies (not wikitext, not the gate).
Rules compared, one scalar threshold per input as in tools/c3_colskip.py:
  teal   keep j iff |x_j| >= t                      error = dropped x_j
  shift  keep j iff |x_j - mu_j| >= t               error = dropped (x_j - mu_j);  mu = per-column mean on the FIT prompts;
                                                    the runtime adds b = W mu from a sidecar
  hold   reference r_j (starts at mu or 0 per prompt); if |x_j - r_j| >= t: read column j, r_j <- x_j
                                                    error = x_j - r_j on the columns not read; y_t = y_(t-1) + W (kept delta)
Thresholds are set on the fit prompts (even index) and scored on the held-out prompts (odd index).
usage: python3 -I -B bonnie_shift24.py <gguf-py dir> <lab/c3 dir>"""
import sys, os
import numpy as np
sys.path.insert(0, sys.argv[1]); import gguf
LAB = sys.argv[2]
MODELS = (("yi", "yi15-6b-q4_0.gguf"), ("llama2", "llama2-7b-q4_0.gguf"), ("deepseek", "deepseek7b-q4_0.gguf"))
SKIP = 0.40                                              # TEAL's skipped share on the fit prompts (the frontier's level)

def load(m, ext, n):
    return np.fromfile(os.path.join(LAB, "head", "m21", m, "set-nosys." + ext), dtype=np.float16).reshape(-1, n).astype(np.float32)

def seqs(rows, sel):
    """list of index arrays, one per prompt, in position order, restricted to sel"""
    out = []
    for p in np.unique(rows[:, 0]):
        i = np.nonzero((rows[:, 0] == p) & sel)[0]
        if len(i) > 1: out.append(i[np.argsort(rows[i, 3], kind="stable")])
    return out

def hold(X, sq, t, mu):
    """-> (kept share, dropped energy / total energy) of the hold rule over sequences sq"""
    kept = err = tot = 0.0; n = X.shape[1]
    for i in sq:
        r = mu.copy()
        for x in X[i]:
            d = x - r; k = np.abs(d) >= t
            kept += k.sum(); err += float((d[~k] ** 2).sum()); tot += float((x * x).sum())
            r[k] = x[k]
    return kept / (sum(len(i) for i in sq) * n), err / tot

def thr_rule(D, X, t):
    k = np.abs(D) >= t
    return float(k.mean()), float((D[~k] ** 2).sum() / (X * X).sum())

def solve(f, target, lo, hi):
    """threshold at which the dropped energy f(t) equals target (f rises with t)"""
    for _ in range(26):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2

def demo():
    rng = np.random.default_rng(0); n = 512
    mu = rng.normal(size=n).astype(np.float32); X = (mu + rng.normal(size=(400, n))).astype(np.float32)
    t = np.quantile(np.abs(X), SKIP); k0, e0 = thr_rule(X, X, t)
    ts = solve(lambda u: thr_rule(X - mu, X, u)[1], e0, 0.0, 10.0); k1, e1 = thr_rule(X - mu, X, ts)
    assert abs(k0 - 0.6) < 0.01 and abs(e1 - e0) < 1e-3 * e0 + 1e-6 and k1 < k0 - 0.05, (k0, k1, e0, e1)   # a known mean must help
    Z = rng.normal(size=(400, n)).astype(np.float32); z0 = np.zeros(n, np.float32)
    kz, ez = thr_rule(Z, Z, np.quantile(np.abs(Z), SKIP)); kh, eh = hold(Z, [np.arange(400)], np.quantile(np.abs(Z), SKIP), z0)
    assert kh > kz                                                                                          # white noise: hold must lose

def one(tag, X, rows):
    n = X.shape[1]
    reply = rows[:, 1] >= 1
    fit_p, held_p = rows[:, 0] % 2 == 0, rows[:, 0] % 2 == 1
    for sub, sel in (("reply positions", reply), ("all positions from 8 on", rows[:, 3] >= 8)):
        F, H = X[sel & fit_p], X[sel & held_p]
        sf, sh = seqs(rows, sel & fit_p), seqs(rows, sel & held_p)
        mu = F.mean(0); z0 = np.zeros(n, np.float32)
        c_mean = 1 - float(((H - mu) ** 2).sum() / (H * H).sum())
        top = np.sort(mu * mu)[::-1]; conc = float(top[: n // 100].sum() / top.sum())
        cs = []
        for i in sh:
            a, b = X[i][1:], X[i][:-1]
            cs.append((a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1)))
        cosm = float(np.median(np.concatenate(cs)))
        t0 = float(np.quantile(np.abs(F), SKIP)); _, e_fit = thr_rule(F, F, t0)
        k0, e0 = thr_rule(H, H, t0)
        ts = solve(lambda u: thr_rule(F - mu, F, u)[1], e_fit, 0.0, 4 * t0 + 1e-6)
        k1, e1 = thr_rule(H - mu, H, ts)
        tq = float(np.quantile(np.abs(F - mu), SKIP)); k1b, e1b = thr_rule(H - mu, H, tq)          # same skipped share: the error ratio
        th = solve(lambda u: hold(X, sf, u, mu)[1], e_fit, 0.0, 4 * t0 + 1e-6); k2, e2 = hold(X, sh, th, mu)
        th0 = solve(lambda u: hold(X, sf, u, z0)[1], e_fit, 0.0, 4 * t0 + 1e-6); k3, e3 = hold(X, sh, th0, z0)
        print(f"  {tag:<24s} {sub:<24s} rows fit/held {len(F)}/{len(H)}  mean share {c_mean:5.2f} (top 1 % of columns hold {conc:4.2f} of it)  "
              f"cos(t, t-1) {cosm:4.2f}")
        print(f"      kept share at equal dropped energy (held-out):  teal {k0:.3f} (drops {100 * e0:.2f} % of the energy) | shift {k1:.3f} ({100 * e1:.2f} %) | "
              f"hold from mu {k2:.3f} ({100 * e2:.2f} %) | hold from 0 {k3:.3f} ({100 * e3:.2f} %)")
        print(f"      at an equal kept share ({k1b:.3f}): shift drops {100 * e1b:.2f} % against teal's {100 * e0:.2f} %  (x {e1b / e0:.2f})")

def main():
    demo()
    print("All numbers *host* (existing dumps, chat set text, one threshold per input, thresholds from the even prompts, scored on the odd ones).")
    for m, f in MODELS:
        r = gguf.GGUFReader(os.path.join(LAB, "models", f))
        T = {t.name: t for t in r.tensors}
        nl = max(int(k.split(".")[1]) for k in T if k.startswith("blk.")) + 1
        w = np.asarray(T["blk.%d.attn_norm.weight" % (nl - 1)].data, dtype=np.float32).reshape(-1); n = len(w)
        rows = np.fromfile(os.path.join(LAB, "head", "m21", m, "set-nosys.arows"), dtype=np.int32).reshape(-1, 5)
        L = load(m, "l16", n); A = load(m, "a16", n)
        assert len(L) == len(rows) == len(A), (len(L), len(rows), len(A))
        a = L / np.sqrt((L * L).mean(1, keepdims=True) + 1e-5) * w
        print(f"\n{m}: {len(rows)} positions, {len(np.unique(rows[:, 0]))} prompts, layer {nl - 1} (the last)")
        one("q|k|v input, last layer", a, rows)
        one("head input", A, rows)

if __name__ == "__main__":
    main()
