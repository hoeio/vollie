#!/usr/bin/env python3
"""memo-20 joint re-price (Bonnie): R1 and Ebony's stacks at Tom's measured T1 / T3 values.
Loads ebony_inv20.py -> bonnie_inv20.py -> memo-19-work/bonnie_base19.py, all three UNCHANGED. Every output is *estimated*.
Run: python3 -I -B joint20.py        Order: Yi / Llama-2 / DeepSeek, 32-token metric, start states cool | 2,150 | 1,555 cap.
Added here (nothing else differs from the two researchers' scripts):
  - per-model tokens per pass from T3 (*host*, tom-host-tests.md 3.2) as tau_add against the base's 1.326 / 1.448 / 1.385;
  - shadow_no_other: with B7 the GPU works through the small operations, so N7's exact head may only use the attention and the
    guess time as idle room (the base's head_shadow also counts "other");
  - a consistent agreement-free gate for N5 from T3's probability bins."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("ebony_inv20", os.path.join(_h, "ebony_inv20.py"))
E = importlib.util.module_from_spec(_s); _s.loader.exec_module(E)
J, B, I, fmt, KA = E.J, E.B, E.I, E.fmt, E.KA
P = B.P
TRAJS = (("cool", J.COOL), ("2,150", J.T2150), ("cap", J.CAP))

BASE_TAU = (1.326, 1.448, 1.385)
TAU = dict(m19=BASE_TAU, set=(1.306, 1.402, 1.426), official=(1.391, 1.185, 1.333), phone=(1.455, 1.143, 1.391))
def tadd(name): return tuple(t - b for t, b in zip(TAU[name], BASE_TAU))

_pp = B.pass_parts
def pass_parts(i, st, k, c, dsg, hot=False):
    p = _pp(i, st, k, c, dsg, hot)
    if c.get("shadow_no_other") and c["head_shadow"] and c["head"] != "lane":
        sketch, g6, eps = c["head_shadow"]
        f, gm, _ = B.STATES[st]; cl = 1555.0 / f
        need = P.BH[i] / g6 * 1e3 * 1.45 * (840.0 / gm)
        room = p["attn"] + p["other"] + p["guess"] - 64 * 0.034
        new = sketch * cl + max(0.0, need - (room - p["other"])) * 0.6
        d = new - p["head"]
        p["head"] = new; p["redo"] += eps * d; p["pass"] += d * (1 + eps)
    return p
B.pass_parts = pass_parts

def price(c, ka=1.0, per=None):
    """-> {traj: ([tok/s], [gap to 12 in ms])}"""
    out = {}
    for tn, traj in TRAJS:
        r = []
        for i in range(3):
            ci = dict(c); ci.update({k: v[i] for k, v in (per or {}).items()})
            KA[0] = ka; r.append(B.decode(i, ci, traj, 32, 2)); KA[0] = 1.0
        out[tn] = ([x["toks"] for x in r], [x["metric"] - B.GOAL for x in r])
    return out

def row(label, c, ka=1.0, per=None, gaps=False):
    o = price(c, ka, per)
    print(f"  {label:<62s} " + " | ".join(fmt(o[tn][0], 2) + (" (" + fmt(o[tn][1]) + ")" if gaps else "") for tn, _ in TRAJS))
    return o

cen = B.CEN
N4 = dict(par_attn=0.7, par_oth=0.3)
B7C = dict(J.B7, cold=("o",))                             # B7 with the o launch cold
R1w = dict(cen, **J.B7, head="lane", **N4)                 # Bonnie's draft R1: the o launch warm
R1c = dict(R1w, cold=("o",))                               # Ebony's challenge taken: o cold on all three
E6 = dict(cbytes=E.IDX, gbytes=E.IDX)
G2 = dict(e=7 / 12, cbytes=E.B2, gbytes=E.B2)              # with ka = 8 / 6
N3E6 = dict(gbytes=E.N3, cbytes=E.IDX)
def n7(cost, eps):                                         # per-model head_shadow; o warm behind the head chunks
    return dict(head_shadow=tuple((cost[i], 27.0, eps[i]) for i in range(3)))
PL = n7(E.PLANE_S, (0.002,) * 3); PL1 = n7(E.PLANE_S, (0.01,) * 3)
S256 = n7((2.0,) * 3, (0.043, 0.007, 0.067)); S512 = n7((4.0,) * 3, (0.011, 0.001, 0.018))
R1n = dict(cen, **J.B7, head="cpu", shadow_no_other=True, **N4)                 # B7 already has cold=()

def demo():
    E.demo()
    a = price(R1w, per=dict(tau_add=tadd("official")))["cool"][0]          # Ebony's printed row: 12.35 / 9.17 / 10.39
    assert all(abs(x - y) < 0.006 for x, y in zip(a, (12.35, 9.17, 10.39))), a
    a = price(dict(R1w, e=0.65, **E6))["cool"][0]                          # her X1: 12.08 / 11.13 / 10.99
    assert all(abs(x - y) < 0.006 for x, y in zip(a, (12.08, 11.13, 10.99))), a
    a = price(R1c)["cool"][0]                                              # her "R1 with the o launch cold": 11.28 / 10.46 / 10.33
    assert all(abs(x - y) < 0.006 for x, y in zip(a, (11.28, 10.46, 10.33))), a
    c = dict(cen, head="cpu", cold=(), head_shadow=(2.0, 27.0, 0.01))
    w = dict(c, shadow_no_other=True)                                     # less idle room can only cost
    assert all(x <= y + 1e-9 for x, y in zip(price(w)["cool"][0], price(c)["cool"][0]))

def main():
    demo()
    print("All outputs *estimated*. tok/s Yi / Llama-2 / DeepSeek; columns cool | 2,150 at the first token | 1,555 cap; (gap to 12, ms per metric token).")

    print("\n== 0. attention per layer under N4 (ms, two positions; the GPU is idle for it) and the o launch ==")
    for st in ("U", "2150", "1555"):
        pp = [B.pass_parts(i, st, 2, R1w, B.design(i, st, 2, R1w)) for i in range(3)]
        print(f"  {st:5s} attention per layer {fmt([pp[i]['attn'] / B.LAYERS[i] for i in range(3)], 3)}")

    print("\n== 1. bridge: the drafts' inputs (tokens per pass 1.326 / 1.448 / 1.385, e 0.625) ==")
    row("centre base", cen); row("R1 = B7 + B4 + N4, o warm (Bonnie's draft)", R1w, gaps=True)
    row("R1c = the same, o cold (Ebony's challenge)", R1c, gaps=True)

    for name in ("set", "official", "phone"):
        T = dict(e=0.65); per = dict(tau_add=tadd(name))
        print(f"\n== 2. T1's e 0.65 and T3's tokens per pass, {name}: {fmt(TAU[name], 3)} ==")
        row("centre base", dict(cen, **T), per=per, gaps=True)
        row("B7 alone, o cold", dict(cen, **B7C, **T), per=per)
        row("B7 alone, o warm", dict(cen, **J.B7, **T), per=per)
        row("R1 (o warm, the draft's centre)", dict(R1w, **T), per=per, gaps=True)
        row("R1c = B7 + B4 + N4, o cold", dict(R1c, **T), per=per, gaps=True)
        row("R1 with B7 at its low end", dict(R1w, **J.B7L, **T), per=per)
        for lab, sh in (("planes x 1.25, 0.2 % redone", PL), ("planes x 1.25, 1 % redone", PL1), ("rank-512 sketch, 1.1 / 0.1 / 1.8 %", S512),
                        ("rank-256 sketch, 4.3 / 0.7 / 6.7 %", S256)):
            row(f"R1n = B7 + N7 + N4, {lab}", dict(R1n, **T), per=dict(per, **sh), gaps=(sh is PL))
        row("X1c = R1c + E6 (output identical)", dict(R1c, **T, **E6), per=per, gaps=True)
        row("X1c with E6's CPU kernel 5 % dearer", dict(R1c, **T, **E6), ka=1 / 1.05, per=per)
        row("X1c with E6 on the GPU shard only", dict(R1c, **T, gbytes=E.IDX), per=per)
        row("X1n = R1n (planes) + E6 (output identical)", dict(R1n, **T, **E6), per=dict(per, **PL), gaps=True)
        row("X1s = R1n (rank-512 sketch) + E6 (output identical)", dict(R1n, **T, **E6), per=dict(per, **S512), gaps=True)
        row("X2es = R1n (rank-512 sketch) + G2", dict(R1n, **G2), ka=8 / 6, per=dict(per, **S512), gaps=True)
        row("X3es = X2es + E3", dict(R1n, **G2, att_skip=2), ka=8 / 6, per=dict(per, **S512), gaps=True)
        row("X2c = X1c + N3 on the GPU shard", dict(R1c, **T, **N3E6), per=per, gaps=True)
        row("X2e = R1c + G2 (6 of 8)", dict(R1c, **G2), ka=8 / 6, per=per, gaps=True)
        row("X2e with G2's kernel at 6.5 of 8", dict(R1c, **G2), ka=8 / 6.5, per=per)
        row("X2en = R1n (planes) + G2", dict(R1n, **G2), ka=8 / 6, per=dict(per, **PL), gaps=True)
        row("X3e = X2e + E3 (two layers)", dict(R1c, **G2, att_skip=2), ka=8 / 6, per=per, gaps=True)
        row("X3 = X2c + E3", dict(R1c, **T, **N3E6, att_skip=2), per=per, gaps=True)
        row("X4 = X3 + F", dict(R1c, **T, **N3E6, att_skip=2, **J.F), per=per, gaps=True)
        row("X4e = X3e + F", dict(R1c, **G2, att_skip=2, **J.F), ka=8 / 6, per=per, gaps=True)
        row("X4e without E3 (R1 + G2 + F)", dict(R1c, **G2, **J.F), ka=8 / 6, per=per, gaps=True)
        row("X4e + B4 replaced by N7 planes", dict(R1n, **G2, att_skip=2, **J.F), ka=8 / 6, per=dict(per, **PL), gaps=True)
        row("memo-19 S1 = B1 + B4 + N4 (GPU attention)", dict(cen, **J.TP, head="lane", par_oth=0.3, **T), per=per)
        row("memo-19 S3 = S1 + N3 + F", dict(cen, **J.TP, head="lane", par_oth=0.3, gbytes=0.778, **J.F, **T), per=per, gaps=True)

    T = dict(e=0.65); per = dict(tau_add=tadd("set"))
    print("\n== 3. single items on the centre at the set's tokens per pass (delta ms per metric token) ==")
    b0 = price(dict(cen, **T), per=per)
    def d(label, c, ka=1.0, p2=None, base=b0):
        o = price(c, ka, dict(per, **(p2 or {})))
        print(f"  {label:<62s} " + " | ".join(fmt([x - y for x, y in zip(o[tn][1], base[tn][1])]) for tn, _ in TRAJS))
    d("B7, o cold", dict(cen, **B7C, **T)); d("B7, o warm", dict(cen, **J.B7, **T))
    d("B4", dict(cen, head="lane", **T))
    d("N7 planes x 1.25, 0.2 %", dict(cen, cold=(), **T), p2=PL); d("N7 rank 512", dict(cen, cold=(), **T), p2=S512)
    d("N7 rank 256 at T3's misses", dict(cen, cold=(), **T), p2=S256)
    d("E6", dict(cen, **T, **E6)); d("G2", dict(cen, **G2), ka=8 / 6); d("N3", dict(cen, gbytes=E.N3, **T)); d("E3", dict(cen, att_skip=2, **T))
    d("F", dict(cen, **J.F, **T)); d("acceptance +0.10", dict(cen, **T), p2=dict(tau_add=tuple(x + 0.10 for x in tadd("set"))))
    r1 = price(dict(R1c, **T), per=per)
    print("  -- on R1c")
    d("E3 on R1c", dict(R1c, att_skip=2, **T), base=r1); d("E6 on R1c", dict(R1c, **T, **E6), base=r1)
    d("G2 on R1c", dict(R1c, **G2), ka=8 / 6, base=r1); d("F on R1c", dict(R1c, **J.F, **T), base=r1)
    d("B4 -> N7 planes on R1c (o warm behind the chunks)", dict(R1n, **T), p2=PL, base=r1)
    d("acceptance +0.10 on R1c", dict(R1c, **T), p2=dict(tau_add=tuple(x + 0.10 for x in tadd("set"))), base=r1)

    print("\n== 4. N5 with the head's own probability (T3 3.3), centre, set tokens per pass: tok/s ==")
    top1 = (0.349, 0.449, 0.457); k = [(t - 1) / a for t, a in zip(TAU["set"], top1)]
    row("always width 2", dict(cen, **T), per=per)
    for lab, q, a in (("gate p >= 0.30", (0.805, 0.794, 0.885), (0.412, 0.529, 0.503)), ("gate p >= 0.50", (0.576, 0.596, 0.686), (0.495, 0.618, 0.582))):
        row(lab, dict(cen, **T, gate=tuple((q[i], a[i] * k[i]) for i in range(3))))

    print("\n== 5. tokens per pass that 12 needs (pass ms / (83.33 - outside)), steady, per start state ==")
    for lab, c, ka in (("R1c", dict(R1c, **T), 1.0), ("X1n", dict(R1n, **T, **E6), 1.0), ("X2e", dict(R1c, **G2), 8 / 6), ("X4e", dict(R1c, **G2, att_skip=2, **J.F), 8 / 6)):
        out = []
        for st in ("U", "2150", "1555"):
            v = []
            for i in range(3):
                ci = dict(c)
                if lab == "X1n": ci.update(head_shadow=PL["head_shadow"][i])
                KA[0] = ka
                pp = B.pass_parts(i, st, 2, ci, B.design(i, st, 2, ci))["pass"]
                dec = B.decode(i, ci, ((0, st),), 32, 2); KA[0] = 1.0
                v.append(pp / (B.GOAL - dec["outside"]))
            out.append(fmt(v, 2))
        print(f"  {lab:<5s} " + " | ".join(out) + f"   measured: set {fmt(TAU['set'], 2)}, official {fmt(TAU['official'], 2)}")

if __name__ == "__main__":
    main()
