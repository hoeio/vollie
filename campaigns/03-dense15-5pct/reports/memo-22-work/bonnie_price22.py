#!/usr/bin/env python3
"""memo-22 (Bonnie): what a cheaper or better draft layer is worth, on memo-21's model loaded UNCHANGED
(memo-21-work/bonnie_price21.py -> memo-20-work/joint20.py). Every output is *estimated*. Order Yi / Llama-2 / DeepSeek.
Run: python3 -I -B bonnie_price22.py"""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p21", os.path.join(_h, "..", "memo-21-work", "bonnie_price21.py"))
M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
Q, B, KA, fmt, X1S, S = M.Q, M.B, M.KA, M.fmt, M.X1S, M.Q.S512
X3 = dict(Q.R1n, **Q.G2, att_skip=2)
X2 = dict(Q.R1n, **Q.G2)                 # X2es: G2 without E3 (E3 is closed on DeepSeek, T15)

def need(c, ka):                           # first-token agreement that 12 tok/s needs at 2,150 (memo-21 block 7's solver)
    v = []
    for i in range(3):
        ci = M.cfg_i(c, i, "set", S); KA[0] = ka
        pp = B.pass_parts(i, "2150", 2, ci, B.design(i, "2150", 2, ci))["pass"]
        dec = B.decode(i, ci, ((0, "2150"),), 32, 2); KA[0] = 1.0
        v.append(pp / (B.GOAL - dec["outside"]) - 1)
    return v

print("== 1. agreement that 12 tok/s needs at 2,150, by the layer's ms per pass (6.5 = memo-21's 133 MB layer) ==")
for ms in (6.5, 5.0, 4.0, 3.0, 2.5, 2.0, 0.0):
    print(f"  +{ms:.1f} ms: X1s {fmt(need(dict(X1S, per_token_launch=ms), 1.0), 2)} | X2es {fmt(need(dict(X2, per_token_launch=ms), 8 / 6), 2)} | X3es {fmt(need(dict(X3, per_token_launch=ms), 8 / 6), 2)}")

print("\n== 2. tok/s (cool | 2,150 | cap) at agreement triples, X1s and X3es ==")
abs_tau = lambda a: tuple(1 + x - b for x, b in zip(a, Q.BASE_TAU))
for a in ((0.342, 0.534, 0.387), (0.45, 0.50, 0.50), (0.50, 0.55, 0.55), (0.52, 0.58, 0.57), (0.56, 0.62, 0.61), (0.60, 0.66, 0.65), (0.50, 0.71, 0.55)):
    for ms in (6.5, 2.5):
        for lab, c, ka in (("X1s ", X1S, 1.0), ("X2es", X2, 8 / 6), ("X3es", X3, 8 / 6)):
            o = Q.price(dict(c, per_token_launch=ms), ka, dict(tau_add=abs_tau(a), **S))
            print(f"  {lab} at {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}, +{ms} ms: " + " | ".join(fmt(o[t][0], 2) for t in ("cool", "2,150", "cap")))
