#!/usr/bin/env python3
"""memo-21 (Ebony), step 1: where a metric token goes on the base at 2,150, per subject. Every output is *estimated*
(model of memo-19/20, inputs *device* R74-R81 and *host* T1/T3). Loads memo-20-work/joint20.py unchanged.
Run: python3 -I -B ebony_bn21.py"""
import importlib.util, os, sys, io, contextlib
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("joint20", os.path.join(_h, "..", "memo-20-work", "joint20.py"))
J20 = importlib.util.module_from_spec(_s); _s.loader.exec_module(J20)
B, P, fmt = J20.B, J20.P, J20.fmt
KEYS = ("bus", "gpu_short", "state", "cpu_arith", "joins", "head", "attn", "other", "guess", "launch", "redo")

def parts(c, st, tau):
    """ms per metric token by term, steady state st, width 2."""
    out = []
    for i in range(3):
        ci = dict(c); ci.update({k: v[i] for k, v in c.get("_per", {}).items()}); ci.pop("_per", None)
        pp = B.pass_parts(i, st, 2, ci, B.design(i, st, 2, ci))
        d = {k: pp.get(k, 0.0) / tau[i] for k in KEYS}
        dec = B.decode(i, dict(ci, tau_add=tau[i] - J20.BASE_TAU[i]), ((0, st),), 32, 2)
        d["outside"] = dec["outside"]; d["metric"] = dec["metric"]; d["pass"] = pp["pass"]; d["gpu_idle"] = pp["gpu_idle"]
        # what rejected guesses cost: the pass at tau against the same pass at tau = 2
        d["reject"] = pp["pass"] / tau[i] - pp["pass"] / 2.0
        out.append(d)
    return out

def show(label, c, st, tau):
    ps = parts(c, st, tau)
    print(f"\n-- {label}, state {st}, tokens per pass {fmt(tau, 3)}: metric {fmt([p['metric'] for p in ps])} ms "
          f"= {fmt([1e3 / p['metric'] for p in ps], 2)} tok/s; pass {fmt([p['pass'] for p in ps])} ms")
    for k in KEYS + ("outside",):
        if any(abs(p[k]) > 0.05 for p in ps): print(f"   {k:10s} {fmt([p[k] for p in ps])}")
    print(f"   -- cross-cuts: rejected guesses (pass/tau - pass/2) {fmt([p['reject'] for p in ps])}; "
          f"GPU idle per pass {fmt([p['gpu_idle'] for p in ps])} ms; gap to 12 {fmt([p['metric'] - B.GOAL for p in ps])}")
    return ps

if __name__ == "__main__":
    J20.demo()
    T = dict(e=0.65)
    for name in ("set", "official"):
        for st in ("2150", "U", "1555"):
            show("centre base", dict(J20.cen, **T), st, J20.TAU[name])
    show("X1s (B7 + N7 rank 512 + N4 + E6)", dict(J20.R1n, **T, **J20.E6, _per=J20.S512), "2150", J20.TAU["set"])
    show("X1s", dict(J20.R1n, **T, **J20.E6, _per=J20.S512), "2150", J20.TAU["official"])
