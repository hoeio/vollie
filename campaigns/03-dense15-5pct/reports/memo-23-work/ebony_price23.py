#!/usr/bin/env python3
"""memo-23 (Ebony): rows of memo-21's model (memo-21-work/bonnie_price21.py -> memo-20-work/joint20.py, loaded UNCHANGED).
Every output is *estimated*. Run: python3 -I -B ebony_price23.py     Order: Yi / Llama-2 / DeepSeek; columns cool | 2,150 | cap.
Added here, nothing else:
  DD   demand-driven decode: the pass whose logits nobody reads (the app's 32nd graph) is not run. In the model that is the
       term last / 32 of decode()'s `outside`; DD subtracts exactly that term.
  LS n linear surrogates for n attention sublayers, priced through the model's att_skip knob at n x (1 - d^2 / sublayer weights):
       the surrogate's d x d matrix is still read (MHA 0.75 n, Yi's GQA 0.556 n). Scenario rows: n is NOT a measurement.
       A tuple gives n per subject."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("bonnie_price21", os.path.join(_h, "..", "memo-21-work", "bonnie_price21.py"))
BP = importlib.util.module_from_spec(_s); _s.loader.exec_module(BP)
Q, B, KA, fmt, S = BP.Q, BP.B, BP.KA, BP.fmt, BP.Q.S512
X1S, X2ES = BP.X1S, dict(Q.R1n, **Q.G2)
V1 = (1.359, 1.450, 1.472)                      # rule T on the set, *host* (memo-21)
LSF = (0.556, 0.75, 0.75)                       # share of an attention sublayer's weights a surrogate removes

def price(c, tau, ka=1.0, ls=0, e3=(0, 0, 0)):
    """-> {traj: (tok/s, tok/s with DD, DD's ms)} per model"""
    out = {}
    for tn, traj in Q.TRAJS:
        a, b, m = [], [], []
        for i in range(3):
            ci = dict(c, tau_add=tau[i] - Q.BASE_TAU[i], att_skip=(ls[i] if isinstance(ls, tuple) else ls) * LSF[i] + e3[i]); ci.update({k: v[i] for k, v in S.items()})
            KA[0] = ka; r = B.decode(i, ci, traj, 32, 2)
            ds = "U" if traj[0][1] == "ramp" else traj[0][1]
            last = B.pass_parts(i, B.state_at(traj, r["seconds"]), 1, ci, B.design(i, ds, 1, ci))["pass"] / 32; KA[0] = 1.0
            assert 0 < last < r["outside"]
            a.append(r["toks"]); b.append(1e3 / (r["metric"] - last)); m.append(last)
        out[tn] = (a, b, m)
    return out

def row(label, *a, dd=True, **k):
    o = price(*a, **k)
    print(f"  {label:<58s} " + " | ".join(fmt(o[t][1 if dd else 0], 2) for t in ("cool", "2,150", "cap")))
    return o

def main():
    Q.demo()
    o = price(X1S, Q.TAU["set"]); v = price(X1S, V1)
    assert fmt(o["2,150"][0], 2) == "11.54 / 10.61 / 10.77" and fmt(v["2,150"][0], 2) == "11.97 / 10.93 / 11.07"      # memo-21's rows
    print("tok/s cool | 2,150 | cap; all *estimated*")
    print(f"DD's term (the unread last pass / 32), ms per metric token, X1s: " + " | ".join(fmt(o[t][2]) for t in ("cool", "2,150", "cap")))
    row("X1s (memo-21)", X1S, Q.TAU["set"], dd=False)
    row("X1s + DD", X1S, Q.TAU["set"])
    row("X1s + V1 (memo-21)", X1S, V1, dd=False)
    row("X1s + V1 + DD", X1S, V1)
    row("X2es (G2) + DD", X2ES, Q.TAU["set"], ka=8 / 6)
    row("X2es + V1 + DD", X2ES, V1, ka=8 / 6)
    row("X2es + E3 on Yi and Llama-2 + V1 + DD", X2ES, V1, ka=8 / 6, e3=(2, 2, 0))
    print("-- LS scenarios (n = replaced attention sublayers; no n is measured as inside the budget)")
    for n in (2, 4, 8):
        row(f"X1s + LS {n}", X1S, Q.TAU["set"], ls=n, dd=False)
        row(f"X1s + LS {n} + DD", X1S, Q.TAU["set"], ls=n)
        row(f"X2es + LS {n}", X2ES, Q.TAU["set"], ka=8 / 6, ls=n, dd=False)
        row(f"X2es + LS {n} + DD", X2ES, Q.TAU["set"], ka=8 / 6, ls=n)
        row(f"X2es + LS {n} + V1", X2ES, V1, ka=8 / 6, ls=n, dd=False)
        row(f"X2es + LS {n} + V1 + DD", X2ES, V1, ka=8 / 6, ls=n)
    print("-- LS per subject as the host screens leave it: Yi 0 (its budget holds one item, G2) / Llama-2 4 / DeepSeek 2")
    row("X1s + LS 0/4/2", X1S, Q.TAU["set"], ls=(0, 4, 2), dd=False)
    row("X2es + LS 0/4/2 + DD", X2ES, Q.TAU["set"], ka=8 / 6, ls=(0, 4, 2))
    row("X2es + LS 0/4/2 + V1 + DD", X2ES, V1, ka=8 / 6, ls=(0, 4, 2))
    row("X2es + LS 0/4/0 + V1 + DD (DeepSeek without LS)", X2ES, V1, ka=8 / 6, ls=(0, 4, 0))
    print("-- for scale: E3 (plain skip of two attention sublayers) where it is open (Yi, Llama-2; closed on DeepSeek, T15)")
    row("X1s + E3 on Yi and Llama-2", X1S, Q.TAU["set"], e3=(2, 2, 0), dd=False)

if __name__ == "__main__":
    main()
