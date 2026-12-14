#!/usr/bin/env python3
"""memo-24 (Ebony): GR, graded-precision column reads. Desk arithmetic on existing host artefacts; no model run.
Run: python3 -I -B ebony_gr24.py <repo root>          (about a minute; reads a sample of blocks from the served files)
Part 1 (*host*, counts on the served Q4_0 files): rho_b = energy of the error when a Q4_0 code keeps only its top b bits
        (reconstruction = the bucket's mean code, one small table per tensor), as a share of the tensor's energy.
Part 2 (*host* tables, *estimated* result): with the calibration quantiles of |x| per layer and input (lab/c3/thr6-*.npz,
        wikitext-2 train, memo-07), the output-error energy of the column rule at skip share s is I(s) = int_0^s q(u)^2 du
        (per unit column energy). GR skips below q(s0), reads the top 2 bits between q(s0) and q(s2), all 4 bits above.
        Equal error energy: I(s0) + rho2 * (I(s2) - I(s0)) = I(s). Smallest bits per weight over s0.
ASSUMPTION that decides GR and is NOT tested here: equal output-error energy per matrix costs equal perplexity."""
import sys, os, numpy as np
root = sys.argv[1]
MODELS = [("Yi", "yi15-6b", 0.42, False), ("Llama-2", "llama2-7b", 0.40, True), ("DeepSeek", "deepseek7b", 0.40, True)]

def rho_of(path, names, step=8):
    import gguf
    r = gguf.GGUFReader(path); out = {}
    for t in r.tensors:
        if t.name not in names: continue
        raw = np.frombuffer(t.data.tobytes() if hasattr(t.data, "tobytes") else t.data, dtype=np.uint8).reshape(-1, 18)[::step]
        d = raw[:, :2].copy().view(np.float16).astype(np.float64)                     # block scale
        q = np.concatenate([raw[:, 2:] & 15, raw[:, 2:] >> 4], axis=1).astype(np.int64)  # codes 0..15
        w2 = d * d                                                                    # weight of a block in the energy
        tot = float((w2 * ((q - 8) ** 2).sum(1, keepdims=True)).sum())
        res = []
        for b in (1, 2, 3):
            bucket = q >> (4 - b); cen = np.array([q[bucket == k].mean() if (bucket == k).any() else 0 for k in range(1 << b)])
            err = (q - cen[bucket]) ** 2
            res.append(float((w2 * err.sum(1, keepdims=True)).sum()) / tot)
        res.append((1 / 12) * float((w2 * 32).sum()) / tot)                             # the stock file's own rounding noise, for scale
        out[t.name] = res
    return out

def I_of(qs, qv):
    """I(p) = int_0^p q(u)^2 du on a fine grid, q piecewise linear through (0,0) and the table; valid up to qs[-1]."""
    u = np.linspace(0, qs[-1], 4001); q = np.interp(u, np.r_[0, qs], np.r_[0, qv])
    I = np.r_[0, np.cumsum((q[1:] ** 2 + q[:-1] ** 2) / 2 * np.diff(u))]
    return u, I

def gr(qs, qv, s, rho, smax):
    u, I = I_of(qs, qv); Is = np.interp(s, u, I); best = (4 * (1 - s), s, s)          # (bits per weight, s0, s2); start: the column rule
    for s0 in np.arange(0.0, s + 1e-9, 0.01):
        need = np.interp(s0, u, I) + (Is - np.interp(s0, u, I)) / rho
        if need > I[-1]: continue
        s2 = float(np.interp(need, I, u))
        if s2 > smax: continue
        bits = 4 * (1 - s2) + 2 * (s2 - s0)
        if bits < best[0]: best = (bits, float(s0), s2)
    return best

def demo():
    qs = np.array([.1, .2, .4, .8]); u, I = I_of(qs, qs)                               # q(u) = u  ->  I(p) = p^3 / 3
    assert abs(np.interp(0.6, u, I) - 0.072) < 1e-4
    b, s0, s2 = gr(qs, qs, 0.4, 0.1, 0.8)
    assert b < 2.4 and s0 < 0.4 < s2 and abs((s0 ** 3 + 0.1 * (s2 ** 3 - s0 ** 3)) - 0.064) < 2e-3, (b, s0, s2)
    assert gr(qs, qs, 0.4, 1.0, 0.8)[0] == 4 * 0.6                                     # rho 1: a 2-bit read is worth a skip, nothing to gain

def main():
    demo()
    print("== 1. rho_b on the served files (*host* count; every 8th block of 12 tensors per model: layers 1, 15 and the last-but-one) ==")
    RHO = {}
    for lab, m, s, kvd in MODELS:
        import gguf
        path = os.path.join(root, "lab/c3/models/%s-q4_0.gguf" % m)
        nl = max(int(t.name.split(".")[1]) for t in gguf.GGUFReader(path).tensors if t.name.startswith("blk."))
        names = {"blk.%d.%s.weight" % (l, k) for l in (1, 15, nl - 1) for k in ("attn_q", "attn_output", "ffn_up", "ffn_down")}
        o = rho_of(path, names); a = np.array(list(o.values()))
        RHO[lab] = a.mean(0)
        print("  %-9s rho1 %.3f (%.3f-%.3f)  rho2 %.4f (%.4f-%.4f)  rho3 %.4f (%.4f-%.4f)  stock rounding noise %.4f  [%d tensors]" % (
            lab, a[:, 0].mean(), a[:, 0].min(), a[:, 0].max(), a[:, 1].mean(), a[:, 1].min(), a[:, 1].max(), a[:, 2].mean(), a[:, 2].min(), a[:, 2].max(), a[:, 3].mean(), len(a)))
    print("\n== 2. GR at the column rule's error energy, per input, mean over layers (*estimated* from *host* tables) ==")
    print("   columns: the rule's skip s -> GR skip s0, 2-bit share (s2 - s0), 4-bit share; weight bits per weight rule -> GR; columns touched rule -> GR")
    OUT = {}
    for lab, m, s, kvd in MODELS:
        z = np.load(os.path.join(root, "lab/c3/thr6-%s-q4_0.npz" % m)); qs = np.array(z["qs"], float); rho = float(RHO[lab][1])
        for smax, tag in ((0.80, "2-bit band may reach the 0.80 quantile (the table's end)"), (0.60, "2-bit band capped at the 0.60 quantile")):
            OUT[(lab, smax)] = {}
            print("  %s, rule at %.2f, rho2 %.4f; %s" % (lab, s, rho, tag))
            for g in ("qkv", "o", "gu", "down"):
                rows = [gr(qs, np.array(z[k], float), s, rho, smax) for k in z.files if k.split(":")[-1] == g and k[0].isdigit()]
                b, s0, s2 = np.mean(rows, 0)
                OUT[(lab, smax)][g] = (s0, s2)
                print("     %-5s s %.2f -> s0 %.3f, 2-bit %.3f, 4-bit %.3f ; bits %.2f -> %.2f (x %.3f) ; touched %.2f -> %.3f   [%d layers]" % (
                    g, s, s0, s2 - s0, 1 - s2, 4 * (1 - s), b, b / (4 * (1 - s)), 1 - s, 1 - s0, len(rows)))
    return RHO, OUT

if __name__ == "__main__":
    main()
