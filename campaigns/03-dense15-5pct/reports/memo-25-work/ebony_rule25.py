#!/usr/bin/env python3
"""memo-25 (Ebony): column-rule variants at ONE site, at equal exact output error. *host*, no model run, no perplexity.
Run: python3 -I -B ebony_rule25.py <repo root>
Site: the last layer's q|k|v input x (states lab/c3/head/m21/<m>/set-nosys.l16, as ebony_ctr24.py; position 0 dropped).
Readers under the rule: attn_q (Llama-2, DeepSeek: k and v are dense), attn_q|k|v (Yi). W = the served Q4_0 weights, dequantised.
Error: e = ||W (x - x_kept)||^2 / ||W x||^2 summed over held-out positions (odd prompts); parameters fitted on even prompts.
Rules (each a runtime rule on the frozen file; c_j = ||W[:, j]||, a sidecar of one float per column):
  teal   skip when |x_j| < t                      (today's B16 rule)
  wina   skip when |x_j| c_j < t                  (WINA's score, as a threshold: the same kernel, x pre-scaled)
  chan   skip when |x_j| < t_j, t_j = the column's own |x| quantile at one common level (my reading of CHESS's per-channel idea)
  topk   per token, skip the s smallest |x_j|     (fixed share per token)
  topkw  per token, skip the s smallest |x_j| c_j (WINA as published)
Positions are thinned (every 5th fit, every 7th held-out) to keep the run under a minute on a loaded laptop.
Output: skip share of each rule at the error teal has at `base` share. Equal output error at one site is NOT equal perplexity."""
import sys, os, numpy as np

def err(X, m, W, den): return float((((X * m) @ W.T) ** 2).sum() / den)        # m = 1 where skipped

def mask(rule, X, s, par):
    """skip mask at nominal share s; par = fitted on the fit split by fit()"""
    a = np.abs(X)
    if rule == "teal": return a < np.interp(s, par["q"], par["teal"])
    if rule == "wina": return a * par["c"] < np.interp(s, par["q"], par["wina"])
    if rule == "chan": return a < par["chan"][np.searchsorted(par["q"], s).clip(0, len(par["q"]) - 1)]
    sc = a if rule == "topk" else a * par["c"]
    k = int(round(s * X.shape[1])); return sc <= np.partition(sc, k, axis=1)[:, k:k + 1] if k else np.zeros_like(sc, bool)

def fit(X, c):
    q = np.linspace(0, 0.9, 181); a = np.abs(X)
    return dict(q=q, c=c, teal=np.quantile(a, q), wina=np.quantile(a * c, q), chan=np.quantile(a, q, axis=0))

def share_at(rule, X, W, den, par, target):
    lo, hi = 0.0, 0.9
    for _ in range(10):
        s = (lo + hi) / 2; m = mask(rule, X, s, par)
        if err(X, m, W, den) < target: lo = s
        else: hi = s
    return float(mask(rule, X, lo, par).mean())                                  # realised share on the held-out split

def demo():
    rng = np.random.default_rng(0); W = rng.standard_normal((64, 256)) * np.linspace(0.2, 2.0, 256); X = rng.standard_normal((400, 256))
    c = np.linalg.norm(W, axis=0); par = fit(X[:200], c); H = X[200:]; den = ((H @ W.T) ** 2).sum()
    t = err(H, mask("teal", H, 0.4, par), W, den)
    assert share_at("wina", H, W, den, par, t) > share_at("teal", H, W, den, par, t) + 0.05   # unequal column norms: the weighted score wins
    assert abs(share_at("teal", H, W, den, par, t) - 0.4) < 0.02

def main():
    demo(); import gguf; from gguf.quants import dequantize
    root = sys.argv[1]
    for lab, d, m, base in (("Yi", "yi", "yi15-6b", 0.42), ("Llama-2", "llama2", "llama2-7b", 0.35), ("DeepSeek", "deepseek", "deepseek7b", 0.38)):
        r = gguf.GGUFReader(os.path.join(root, "lab/c3/models/%s-q4_0.gguf" % m)); T = {t.name: t for t in r.tensors}
        nl = max(int(n.split(".")[1]) for n in T if n.startswith("blk."))
        gain = np.array(T["blk.%d.attn_norm.weight" % nl].data, dtype=np.float32)
        names = ["attn_q"] + (["attn_k", "attn_v"] if lab == "Yi" else [])
        W = np.concatenate([dequantize(T["blk.%d.%s.weight" % (nl, n)].data, T["blk.%d.%s.weight" % (nl, n)].tensor_type).reshape(-1, len(gain)) for n in names]).astype(np.float32)
        c = np.linalg.norm(W, axis=0)
        ar = np.fromfile(os.path.join(root, "lab/c3/head/m21/%s/set-nosys.arows" % d), dtype=np.int32).reshape(-1, 5)
        l = np.fromfile(os.path.join(root, "lab/c3/head/m21/%s/set-nosys.l16" % d), dtype=np.float16).reshape(len(ar), -1).astype(np.float32)
        X = l / np.sqrt((l ** 2).mean(1, keepdims=True) + 1e-6) * gain
        ok = ar[:, 3] > 0; F = X[ok & (ar[:, 0] % 2 == 0)][::5]; H = X[ok & (ar[:, 0] % 2 == 1)][::7][:1200]
        par = fit(F, c); den = float(((H @ W.T) ** 2).sum())
        print("%s: layer %d, readers %s, W %s, fit %d / held-out %d positions; column norm c: CV %.3f, p5/p95 %.2f; corr(log c, log rms x) %.2f"
              % (lab, nl, "+".join(names), W.shape, len(F), len(H), c.std() / c.mean(), np.quantile(c, 0.05) / np.quantile(c, 0.95),
                 np.corrcoef(np.log(c + 1e-9), np.log(np.sqrt((F ** 2).mean(0)) + 1e-9))[0, 1]))
        for b in (base, base + 0.05):
            t = err(H, mask("teal", H, b, par), W, den)
            print("  teal at %.2f: output error %.5f; equal-error skip share: " % (b, t) + ", ".join("%s %.3f" % (k, share_at(k, H, W, den, par, t)) for k in ("teal", "wina", "chan", "topk", "topkw")))
        ts = mask("teal", H, base, par).mean(1)
        print("  teal per-token realised share at %.2f: mean %.3f, sd %.3f, p1 %.3f, p99 %.3f" % (base, ts.mean(), ts.std(), np.quantile(ts, 0.01), np.quantile(ts, 0.99)))

if __name__ == "__main__": main()
