#!/usr/bin/env python3
"""memo-21 (Bonnie): where a metric token goes on the base and on X1s, and the methods of this round as changes to
memo-20's joint model (memo-20-work/joint20.py -> ebony_inv20.py -> bonnie_inv20.py -> memo-19-work/bonnie_base19.py, all
loaded UNCHANGED). Every output is *estimated*. Run: python3 -I -B bonnie_price21.py
Order: Yi / Llama-2 / DeepSeek; 32-token metric; tokens per pass from T3 (set unless said); e 0.65 (T1)."""
import importlib.util, os, sys
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("joint20", os.path.join(_h, "..", "memo-20-work", "joint20.py"))
Q = importlib.util.module_from_spec(_s); _s.loader.exec_module(Q)
B, E, J, P, fmt, KA = Q.B, Q.E, Q.J, Q.P, Q.fmt, Q.KA
T = dict(e=0.65)
CEN = dict(Q.cen, **T)
X1S = dict(Q.R1n, **T, **Q.E6)                       # per-model head_shadow comes from Q.S512
KEYS = ("bus", "gpu_short", "state", "cpu_arith", "joins", "head", "attn", "other", "guess", "launch", "redo")

def cfg_i(c, i, tau_name="set", per=None):
    ci = dict(c); p = dict(tau_add=Q.tadd(tau_name)); p.update(per or {})
    ci.update({k: v[i] for k, v in p.items()}); return ci

def decomp(c, st, i, tau_name="set", per=None, ka=1.0):
    """steady state st: ms per metric token by term (pass term / tokens per pass) + what lies outside the graph"""
    ci = cfg_i(c, i, tau_name, per); KA[0] = ka
    pp = B.pass_parts(i, st, 2, ci, B.design(i, st, 2, ci))
    dec = B.decode(i, ci, ((0, st),), 32, 2); KA[0] = 1.0
    tk = B.tau(i, 2, ci)
    out = {k: pp.get(k, 0.0) / tk for k in KEYS}
    out["att_skip"] = pp.get("att_skip", 0.0) / tk
    out["outside"] = dec["outside"]; out["metric"] = dec["metric"]; out["pass"] = pp["pass"]; out["tau"] = tk
    assert abs(sum(out[k] for k in KEYS) + out["att_skip"] + out["outside"] - out["metric"]) < 0.02, (out, st, i)
    return out

def table(label, c, per=None, tau_name="set", ka=1.0):
    for st, sn in (("U", "cool, steady"), ("2150", "2,150")):
        d = [decomp(c, st, i, tau_name, per, ka) for i in range(3)]
        print(f"-- {label}; state {sn}; tokens per pass {fmt([x['tau'] for x in d], 3)} ({tau_name})")
        for k in KEYS + ("outside",):
            if any(abs(x[k]) > 0.005 for x in d):
                print(f"   {k:10s} {fmt([x[k] for x in d]):24s}  share {fmt([100 * x[k] / x['metric'] for x in d], 0)} %")
        print(f"   {'metric':10s} {fmt([x['metric'] for x in d])}   tok/s {fmt([1e3 / x['metric'] for x in d], 2)}   gap to 12: {fmt([x['metric'] - B.GOAL for x in d])} ms"
              f"   pass {fmt([x['pass'] for x in d])} ms")
        # the pass seen as (work of two positions) wasted on the share of second positions that is rejected
        waste = [x["pass"] * (2 - x["tau"]) / 2 / x["tau"] for x in d]
        print(f"   of which paid for rejected second positions at an even split of the pass: {fmt(waste)} ms per token")

def main():
    Q.demo()
    print("memo-21 pricing. All outputs *estimated* (model inputs *device* R74-R81 and *host* T1, T3). Yi / Llama-2 / DeepSeek.")
    print("\n== 1. ms per metric token by term (steady state; the 32-token rows with the ramp follow in block 2) ==")
    table("centre base (lane + width 2, two-column GPU kernel, head on the CPU)", CEN)
    table("X1s = B7 + N7 (rank-512 sketch) + N4 + E6", X1S, per=Q.S512)
    table("X1s on the official prompt's tokens per pass", X1S, per=Q.S512, tau_name="official")
    print("\n== 2. 32 tokens, time-resolved (tok/s; gap to 12 in ms) ==")
    for name in ("set", "official"):
        per = dict(tau_add=Q.tadd(name))
        print(f"-- tokens per pass: {name}")
        Q.row("centre base", CEN, per=per, gaps=True)
        Q.row("X1s", X1S, per=dict(per, **Q.S512), gaps=True)
    print("\n== 3. the bus term: what 12 needs from it alone (X1s, 2,150, steady) ==")
    for name in ("set", "official"):
        d = [decomp(X1S, "2150", i, name, Q.S512) for i in range(3)]
        gap = [x["metric"] - B.GOAL for x in d]
        print(f"   {name:8s} bus {fmt([x['bus'] for x in d])} ms per token; gap {fmt(gap)}; bus must fall to x {fmt([1 - g / x['bus'] for g, x in zip(gap, d)], 3)}"
              f" = bytes per committed token x that, or tokens per pass {fmt([x['tau'] * x['bus'] / (x['bus'] - g) if g < x['bus'] else float('nan') for g, x in zip(gap, d)], 2)} with the pass unchanged")
        allp = [x["tau"] * (x["metric"] - x["outside"]) / (B.GOAL - x["outside"]) for x in d]
        print(f"            tokens per pass that 12 needs when the whole pass is kept: {fmt(allp, 2)} (measured {fmt([x['tau'] for x in d], 2)})")

    block4()
    block7()
    block8()
    block9()

def toks(c, per, traj_name, ka=1.0):
    o = Q.price(c, ka, per); return o[traj_name]

def line(label, c, per, ka=1.0, base=None):
    o = Q.price(c, ka, per)
    txt = []
    for tn in ("cool", "2,150", "cap"):
        t = fmt(o[tn][0], 2)
        if base is not None: t += " (" + fmt([x - y for x, y in zip(o[tn][1], base[tn][1])]) + ")"
        txt.append(t)
    print(f"  {label:<66s} " + " | ".join(txt)); return o

def block4():
    S = Q.S512
    def per(name, add=(0, 0, 0), extra=None):
        d = dict(tau_add=tuple(x + a for x, a in zip(Q.tadd(name), add)), **S); d.update(extra or {}); return d
    print("\n== 4. methods on X1s: tok/s cool | 2,150 | cap, (delta ms per metric token against X1s in the same column) ==")
    for name in ("set", "official"):
        print(f"-- tokens per pass: {name} {fmt(Q.TAU[name], 3)}")
        b0 = line("X1s", X1S, per(name))
        for a in (0.05, 0.10, 0.15, 0.20, 0.30):
            line(f"acceptance +{a:.2f}, no cost", X1S, per(name, (a,) * 3), base=b0)
        # B12 draft layer: ms per pass added on the critical path (per_token_launch is the model's additive per-pass term)
        for a, cost in ((0.15, 5.0), (0.20, 5.0), (0.20, 8.0), (0.25, 8.0), (0.30, 8.0)):
            line(f"B12 draft layer: acceptance +{a:.2f}, +{cost:.0f} ms per pass", dict(X1S, per_token_launch=cost), per(name, (a,) * 3), base=b0)
    # B11 rule T (lookup at match length 2 or 3, else the head): r24 *host* values with the 2026-11-22 heads
    print("-- B11 rule T (r24, *host*, old heads): set +0.059 / +0.033 / DeepSeek assumed +0.03; official 1.455 / 1.333 / DeepSeek head alone")
    b0 = line("X1s, set", X1S, per("set"))
    line("X1s + rule T, set", X1S, per("set", (0.059, 0.033, 0.03)), base=b0)
    b1 = line("X1s, official", X1S, per("official"))
    offT = tuple(t - b for t, b in zip((1.455, 1.333, 1.333), Q.BASE_TAU))
    line("X1s + rule T, official", X1S, dict(tau_add=offT, **S), base=b1)
    # B13 more training rows for the head (slopes 0.02 / 0.04 per doubling, Tom memo-09; DeepSeek assumed 0.03), 4 doublings, half kept
    for lab, add in (("B13 head on 16 x the rows, slope held (+0.08 / +0.16 / +0.12)", (0.08, 0.16, 0.12)), ("B13 at half the slope (+0.04 / +0.08 / +0.06)", (0.04, 0.08, 0.06))):
        line(lab + ", set", X1S, per("set", add), base=b0)
    line("B11 + B13 at half the slope, set", X1S, per("set", (0.099, 0.113, 0.09)), base=b0)
    line("B11 + B12 (+0.20, 8 ms), set", dict(X1S, per_token_launch=8.0), per("set", (0.259, 0.233, 0.23)), base=b0)
    print("-- bytes and bus, for scale (set)")
    line("bus sum 45.2 -> 46.5, GPU share 26.0", dict(X1S, S=46.5, gbus=26.0), per("set"), base=b0)
    line("X1s with G2 instead of E6 (= X2es)", dict(Q.R1n, **Q.G2), per("set"), ka=8 / 6, base=b0)
    line("X1s + G2 + E3 (= X3es)", dict(Q.R1n, **Q.G2, att_skip=2), per("set"), ka=8 / 6, base=b0)
    # B14 (closed here): progressive planes on gate|up. Bytes of gate|up: nibbles (16 of 18) x (0.5 + 0.5 x union);
    # gate|up is 2 x 11008 x 4096 of the layer's bytes.
    for lab, refine in (("50 % refined per position (union 0.75)", 0.75), ("25 % refined (union 0.44)", 0.44)):
        fr = [2 * 11008 * 4096 * B.BPW / 1e6 * B.LAYERS[i] / (P.BQ[i] * 1e3) for i in range(3)]
        f = [1 - fr[i] * (16 / 18) * 0.5 * (1 - refine) for i in range(3)]
        o = Q.price(X1S, 1.0, dict(per("set"), cbytes=tuple(E.IDX * x for x in f), gbytes=tuple(E.IDX * x for x in f)))
        print(f"  B14 progressive planes, {lab}: bytes x {fmt(f, 3)}; free kernel: " + " | ".join(fmt([x - y for x, y in zip(o[tn][1], b0[tn][1])]) for tn in ("cool", "2,150", "cap")))
        x = 1 + 0.47 * (0.5 + 0.5 * refine)            # gate|up is 0.47 of the body's weights; the low plane is a second dot on the refined rows
        o = Q.price(dict(X1S, Ag2=40.3 / x), 1 / x, dict(per("set"), cbytes=tuple(E.IDX * v for v in f), gbytes=tuple(E.IDX * v for v in f)))
        print(f"      with the second plane's arithmetic on both engines: " + " | ".join(fmt([x - y for x, y in zip(o[tn][1], b0[tn][1])]) for tn in ("cool", "2,150", "cap")))
    # B15 (closed here): UD on the lane at width 2. down columns: union of two half sets 0.75; gate rows: 1 - 0.3^2 = 0.91
    fr_m = [11008 * 4096 * B.BPW / 1e6 * B.LAYERS[i] / (P.BQ[i] * 1e3) for i in range(3)]
    f = [1 - fr_m[i] * 0.25 for i in range(3)]
    o = Q.price(X1S, 1.0, dict(per("set"), cbytes=tuple(E.IDX * x for x in f), gbytes=tuple(E.IDX * x for x in f)))
    print(f"  B15 half of `down` per position at width 2 (union 0.75), bytes x {fmt(f, 3)}, free kernel: " + " | ".join(fmt([x - y for x, y in zip(o[tn][1], b0[tn][1])]) for tn in ("cool", "2,150", "cap")))
    print("\n== 5. tokens per pass that 12 needs on X1s (steady), with a guess that costs 0 / 5 / 8 ms more per pass ==")
    for cost in (0.0, 5.0, 8.0):
        out = []
        for st in ("U", "2150", "1555"):
            v = []
            for i in range(3):
                ci = cfg_i(dict(X1S, per_token_launch=cost), i, "set", S)
                pp = B.pass_parts(i, st, 2, ci, B.design(i, st, 2, ci))["pass"]
                dec = B.decode(i, ci, ((0, st),), 32, 2)
                v.append(pp / (B.GOAL - dec["outside"]))
            out.append(fmt(v, 2))
        print(f"  +{cost:.0f} ms: " + " | ".join(out) + f"   measured: set {fmt(Q.TAU['set'], 2)}, official {fmt(Q.TAU['official'], 2)}")
    print("\n== 6. engines on X1s (GB/s of weight bytes, k = 2): CPU bus share / CPU arithmetic / CPU achieved / GPU ==")
    for st in ("U", "2150", "1555"):
        en = [B.engines(i, st, 2, cfg_i(X1S, i, "set", S)) for i in range(3)]
        print(f"  {st:5s} rb {fmt([x['rb'] for x in en])} | A {fmt([x['A'] for x in en])} | cb {fmt([x['cb'] for x in en])} | g {fmt([x['g'] for x in en])}")

def block7():
    S = Q.S512
    print("\n== 7. stacks of this round (tok/s cool | 2,150 | cap; gap to 12 in ms). B12 by absolute acceptance on all three ==")
    def abs_tau(a): return tuple(1 + a - b for b in Q.BASE_TAU)
    rows = (
        ("X1s (set)", X1S, dict(tau_add=Q.tadd("set"), **S), 1.0),
        ("X1s + B11 rule T (set; DeepSeek assumed)", X1S, dict(tau_add=tuple(x + a for x, a in zip(Q.tadd("set"), (0.059, 0.033, 0.03))), **S), 1.0),
        ("X1s + B11 + B13 at half the slope (set)", X1S, dict(tau_add=tuple(x + a for x, a in zip(Q.tadd("set"), (0.099, 0.113, 0.09))), **S), 1.0),
        ("X1s + B11 + B13, slope held (set)", X1S, dict(tau_add=tuple(x + a for x, a in zip(Q.tadd("set"), (0.139, 0.193, 0.15))), **S), 1.0),
        ("X1s + B12 at 0.55, 6.5 ms", dict(X1S, per_token_launch=6.5), dict(tau_add=abs_tau(0.55), **S), 1.0),
        ("X1s + B12 at 0.65, 6.5 ms (plan centre)", dict(X1S, per_token_launch=6.5), dict(tau_add=abs_tau(0.65), **S), 1.0),
        ("X1s + B12 at 0.65, 8 ms", dict(X1S, per_token_launch=8.0), dict(tau_add=abs_tau(0.65), **S), 1.0),
        ("X1s + B12 at 0.73 (EAGLE's published Llama-2 value), 6.5 ms", dict(X1S, per_token_launch=6.5), dict(tau_add=abs_tau(0.73), **S), 1.0),
        ("X2es + B12 at 0.65 (G2 instead of E6)", dict(Q.R1n, **Q.G2, per_token_launch=6.5), dict(tau_add=abs_tau(0.65), **S), 8 / 6),
        ("X3es + B12 at 0.65 (G2 + E3)", dict(Q.R1n, **Q.G2, att_skip=2, per_token_launch=6.5), dict(tau_add=abs_tau(0.65), **S), 8 / 6),
        ("X3es + B12 at 0.55", dict(Q.R1n, **Q.G2, att_skip=2, per_token_launch=6.5), dict(tau_add=abs_tau(0.55), **S), 8 / 6),
        ("R1c + B12 at 0.65 (B4 head, o cold, no N7, no E6)", dict(Q.R1c, **T, per_token_launch=6.5), dict(tau_add=abs_tau(0.65)), 1.0),
        ("centre base + B12 at 0.65 (nothing else of X1s)", dict(CEN, per_token_launch=6.5), dict(tau_add=abs_tau(0.65)), 1.0),
        ("centre base + B11 + B13 at half the slope", CEN, dict(tau_add=tuple(x + a for x, a in zip(Q.tadd("set"), (0.099, 0.113, 0.09)))), 1.0),
        ("X1s with B7 at its low end + B12 at 0.65", dict(X1S, **J.B7L, per_token_launch=6.5), dict(tau_add=abs_tau(0.65), **S), 1.0),
        ("X1s without N1 (second GPU launch) + B12 at 0.65", dict(X1S, gmode="launch2", per_token_launch=6.5), dict(tau_add=abs_tau(0.65), **S), 1.0),
    )
    for lab, c, per, ka in rows:
        o = Q.price(c, ka, per)
        print(f"  {lab:<62s} " + " | ".join(fmt(o[tn][0], 2) + " (" + fmt(o[tn][1]) + ")" for tn in ("cool", "2,150", "cap")))
    print("  acceptance that 12 needs on Llama-2 at 2,150 with B12's 6.5 ms: X1s, X3es")
    for lab, c, ka in (("X1s", dict(X1S, per_token_launch=6.5), 1.0), ("X3es", dict(Q.R1n, **Q.G2, att_skip=2, per_token_launch=6.5), 8 / 6)):
        v = []
        for i in range(3):
            ci = cfg_i(c, i, "set", S); KA[0] = ka
            pp = B.pass_parts(i, "2150", 2, ci, B.design(i, "2150", 2, ci))["pass"]
            dec = B.decode(i, ci, ((0, "2150"),), 32, 2); KA[0] = 1.0
            v.append(pp / (B.GOAL - dec["outside"]) - 1)
        print(f"    {lab}: {fmt(v, 2)}")

def block8():
    S = Q.S512
    print("\n== 8. Ebony's V1 fused proposer at her *host* counts (ebony-fuse21-out.txt, per-length thresholds), priced on X1s and on the centre ==")
    V1 = dict(set=(1.362, 1.464, 1.485), set_odd=(1.378, 1.492, 1.474), official=(1.455, 1.333, 1.391), phone=(1.391, 1.280, 1.455))
    HEAD = dict(set=Q.TAU["set"], set_odd=(1.310, 1.413, 1.421), official=Q.TAU["official"], phone=Q.TAU["phone"])
    for name in ("set", "set_odd", "official", "phone"):
        ta = lambda t: tuple(x - b for x, b in zip(t, Q.BASE_TAU))
        b0 = Q.price(X1S, 1.0, dict(tau_add=ta(HEAD[name]), **S)); v = Q.price(X1S, 1.0, dict(tau_add=ta(V1[name]), **S))
        c0 = Q.price(CEN, 1.0, dict(tau_add=ta(HEAD[name]))); cv = Q.price(CEN, 1.0, dict(tau_add=ta(V1[name])))
        print(f"  {name:8s} head {fmt(HEAD[name], 3)} -> V1 {fmt(V1[name], 3)}")
        print("     X1s      " + " | ".join(fmt(b0[tn][0], 2) + " -> " + fmt(v[tn][0], 2) + " (" + fmt([x - y for x, y in zip(v[tn][1], b0[tn][1])]) + ")" for tn in ("cool", "2,150", "cap")))
        print("     centre   " + " | ".join(fmt(c0[tn][0], 2) + " -> " + fmt(cv[tn][0], 2) + " (" + fmt([x - y for x, y in zip(cv[tn][1], c0[tn][1])]) + ")" for tn in ("cool", "2,150", "cap")))
    for name in ("set", "official"):
        v = Q.price(dict(Q.R1n, **Q.G2, att_skip=2), 8 / 6, dict(tau_add=tuple(x - b for x, b in zip(V1[name], Q.BASE_TAU)), **S))
        print(f"  X3es + V1, {name}: " + " | ".join(fmt(v[tn][0], 2) + " (" + fmt(v[tn][1]) + ")" for tn in ("cool", "2,150", "cap")))

def block9():
    """the joint memo's rows after Ebony's note: V1's plan value is rule T's form (copy at match >= 2, else the head), her *host* counts"""
    S = Q.S512
    VT = dict(set=(1.359, 1.450, 1.472), official=(1.524, 1.333, 1.391), phone=(1.524, 1.280, 1.455))
    HEAD = dict(set=Q.TAU["set"], official=Q.TAU["official"], phone=Q.TAU["phone"])
    ta = lambda t, add=(0, 0, 0): tuple(x + a - b for x, a, b in zip(t, add, Q.BASE_TAU))
    X3 = dict(Q.R1n, **Q.G2, att_skip=2)
    def pr(lab, c, per, ka=1.0, base=None):
        o = Q.price(c, ka, per)
        print(f"  {lab:<60s} " + " | ".join(fmt(o[tn][0], 2) + " (" + fmt(o[tn][1]) + ")" + ("" if base is None else " d " + fmt([x - y for x, y in zip(o[tn][1], base[tn][1])])) for tn in ("cool", "2,150", "cap")))
        return o
    print("\n== 9. rows at rule T's form (Ebony's *host* counts): tok/s (gap to 12) [d = delta ms against the row's base]; cool | 2,150 | cap ==")
    for name in ("set", "official", "phone"):
        print(f"-- {name}: head {fmt(HEAD[name], 3)} -> rule T {fmt(VT[name], 3)}")
        b0 = pr("X1s, head alone", X1S, dict(tau_add=ta(HEAD[name]), **S))
        pr("X1s + V1", X1S, dict(tau_add=ta(VT[name]), **S), base=b0)
        c0 = pr("centre, head alone", CEN, dict(tau_add=ta(HEAD[name])))
        pr("centre + V1", CEN, dict(tau_add=ta(VT[name])), base=c0)
        pr("X3es + V1", X3, dict(tau_add=ta(VT[name]), **S), ka=8 / 6)
    print("-- set, on X1s + V1")
    b1 = Q.price(X1S, 1.0, dict(tau_add=ta(VT["set"]), **S))
    pr("+ B13 at half the slope (+0.04 / +0.08 / +0.06)", X1S, dict(tau_add=ta(VT["set"], (0.04, 0.08, 0.06)), **S), base=b1)
    pr("+ B13, slope held four doublings (+0.08 / +0.16 / +0.12)", X1S, dict(tau_add=ta(VT["set"], (0.08, 0.16, 0.12)), **S), base=b1)
    for a in (0.05, 0.15, 0.25):
        pr(f"+ V4 (own last layer as the draft): +{a:.2f}, +5 ms per pass", dict(X1S, per_token_launch=5.0), dict(tau_add=ta(VT["set"], (a,) * 3), **S), base=b1)
    pr("V4 break-even check: +0.062 on Llama-2, +5 ms", dict(X1S, per_token_launch=5.0), dict(tau_add=ta(VT["set"], (0.062,) * 3), **S), base=b1)
    pr("X3es + V1 + B13 at half the slope", X3, dict(tau_add=ta(VT["set"], (0.04, 0.08, 0.06)), **S), ka=8 / 6)

if __name__ == "__main__":
    main()
