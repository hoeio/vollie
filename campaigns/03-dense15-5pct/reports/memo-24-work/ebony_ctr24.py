#!/usr/bin/env python3
"""memo-24 (Ebony): CT, the column rule on a centred input. *host*, real states, ONE site per model, no model run.
Run: python3 -I -B ebony_ctr24.py <repo root>
Data: lab/c3/head/m21/<m>/set-nosys.l16 (memo-21 T19/T23 dumps: the residual state entering the LAST layer at every position
of the prompt set, fp16) and .arows {prompt, step, argmax, pos, next}. The last layer's q|k|v input is x = RMSNorm(l) * gain
(gain = blk.<last>.attn_norm.weight of the served file). Position 0 of each prompt is dropped (BOS / first-token outliers).
Rule: x_j is skipped when |x_j - r_j| < t, and the runtime adds W r once (exact, no weight read per token when r is static).
  plain: r = 0 (TEAL's rule, today's B16).   mean: r = per-column mean, fitted on even prompts, scored on odd prompts.
  pm:    r = the mean of x over the prompt's own positions, fixed for the reply (the prefill side: W r is computed once
         when the prefill ends, exactly, outside the timed decode).
  ema:   r_t = (1 - b) r_{t-1} + b x_{t-1} inside a prompt, started at the mean (W r_t is then a running sum of products
         already computed; here with the exact x_{t-1}, i.e. an upper bound for the rule that feeds back the masked input).
Score: share of columns skipped when the skipped energy is eps of the plain input's energy (one pooled threshold per rule),
unweighted by column norms. This is input-error energy at one site, not perplexity."""
import sys, os, numpy as np
root = sys.argv[1]
MODELS = [("Yi", "yi", "yi15-6b"), ("Llama-2", "llama2", "llama2-7b"), ("DeepSeek", "deepseek", "deepseek7b")]

def skip_at(z, budget):
    """share of entries of z skipped by one threshold on |z| when their summed energy is `budget`"""
    a = np.sort((z.astype(np.float64) ** 2).ravel()); c = np.cumsum(a)
    return float(np.searchsorted(c, budget)) / a.size

def demo():
    rng = np.random.default_rng(0); n = rng.standard_normal((2000, 512))
    assert abs(skip_at(n, 0.05 * (n ** 2).sum()) - 0.45) < 0.02               # Gaussian: 5 % of the energy sits in the smallest 45 %
    x = n + 1.0                                                                # a spread mean with half of the energy
    assert skip_at(x - 1.0, 0.05 * (x ** 2).sum()) > skip_at(x, 0.05 * (x ** 2).sum()) + 0.05

def main():
    demo(); import gguf
    print("== CT at the last layer's q|k|v input (*host*, prompt-set states; fit on even prompts, scored on odd) ==")
    for lab, d, m in MODELS:
        r = gguf.GGUFReader(os.path.join(root, "lab/c3/models/%s-q4_0.gguf" % m))
        nl = max(int(t.name.split(".")[1]) for t in r.tensors if t.name.startswith("blk."))
        gain = np.array([t for t in r.tensors if t.name == "blk.%d.attn_norm.weight" % nl][0].data, dtype=np.float32)
        ar = np.fromfile(os.path.join(root, "lab/c3/head/m21/%s/set-nosys.arows" % d), dtype=np.int32).reshape(-1, 5)
        l = np.fromfile(os.path.join(root, "lab/c3/head/m21/%s/set-nosys.l16" % d), dtype=np.float16).reshape(len(ar), -1).astype(np.float32)
        x = l / np.sqrt((l ** 2).mean(1, keepdims=True) + 1e-6) * gain
        ok = ar[:, 3] > 0; fit = ok & (ar[:, 0] % 2 == 0); held = ok & (ar[:, 0] % 2 == 1)
        mu = x[fit].mean(0); xh = x[held]; ph = ar[held, 0]; E = float((xh.astype(np.float64) ** 2).sum())
        share = float((mu.astype(np.float64) ** 2).sum()) * len(xh) / E
        pr = float((mu.astype(np.float64) ** 2).sum() ** 2 / (mu.astype(np.float64) ** 4).sum())   # how many columns carry the mean
        top16 = float(np.sort(mu.astype(np.float64) ** 2)[-16:].sum() / (mu.astype(np.float64) ** 2).sum())
        cosn = float(np.mean([(xh[i] @ xh[i + 1]) / np.linalg.norm(xh[i]) / np.linalg.norm(xh[i + 1]) for i in range(0, len(xh) - 1, 7) if ph[i] == ph[i + 1]]))
        ema = {}
        for b in (0.1, 0.3):
            z = np.empty_like(xh); ref = mu.copy(); last = -1
            for i in range(len(xh)):
                if ph[i] != last: ref = mu.copy(); last = ph[i]
                z[i] = xh[i] - ref; ref = (1 - b) * ref + b * xh[i]
            ema[b] = z
        print("  %s: %d positions scored (%d prompts fitted), n_embd %d; mean's share of the input energy %.3f, carried by %.0f columns (participation), top 16 columns hold %.2f of it; cosine of consecutive tokens %.2f" % (
            lab, len(xh), len(set(ar[fit, 0])), x.shape[1], share, pr, top16, cosn))
        for eps in (0.02, 0.035, 0.05):
            row = [skip_at(xh, eps * E), skip_at(xh - mu, eps * E)] + [skip_at(ema[b], eps * E) for b in (0.1, 0.3)]
            print("     skipped energy %.3f of the input's: columns skipped plain %.3f | mean %.3f | ema 0.1 %.3f | ema 0.3 %.3f" % (eps, *row))
        # pm: r = the mean over the prompt's own positions (known when the prefill ends; W r is one mat-vec per matrix there),
        # scored on the reply positions (step >= 0) of ALL prompts; plain and the global mean on the same positions
        rep = ok & (ar[:, 1] >= 0); xr = x[rep]; zr = np.empty_like(xr); pr_ = ar[rep, 0]; Er = float((xr.astype(np.float64) ** 2).sum())
        for p in np.unique(pr_):
            pm = x[ok & (ar[:, 0] == p) & (ar[:, 1] < 0)].mean(0); zr[pr_ == p] = xr[pr_ == p] - pm
        for eps in (0.02, 0.035, 0.05):
            print("     reply positions only (%d), skipped energy %.3f: plain %.3f | prompt mean (pm) %.3f ; energy left under pm %.3f" % (
                len(xr), eps, skip_at(xr, eps * Er), skip_at(zr, eps * Er), float((zr.astype(np.float64) ** 2).sum()) / Er))
        zc = xh - mu; rest = float((zc.astype(np.float64) ** 2).sum()) / E
        print("     energy left after centring %.3f (mean), %.3f (ema 0.1), %.3f (ema 0.3)" % (rest, float((ema[0.1].astype(np.float64) ** 2).sum()) / E, float((ema[0.3].astype(np.float64) ** 2).sum()) / E))

if __name__ == "__main__":
    main()
