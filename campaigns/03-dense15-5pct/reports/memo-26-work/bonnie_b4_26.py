#!/usr/bin/env python3
"""memo-26 (Bonnie): B4 priced. The Q6_K head as a lane stage with its own GPU rate (Ag6) and the CPU's own Q6_K arithmetic
(memo-18's KH fit, R81 base arm, *device*), against the head on the CPU with and without H1 (patch 0019).
Loads memo-25's bonnie_z5_25.py UNCHANGED. Every output is *estimated*. Pure arithmetic, no model file, a few seconds of one core.
Run: python3 -I -B bonnie_b4_26.py      Order Yi / Llama-2 / DeepSeek; start state 2,150 unless said."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("z25", os.path.join(_h, "..", "memo-25-work", "bonnie_z5_25.py"))
Z = importlib.util.module_from_spec(_s); _s.loader.exec_module(Z)
M, B, P23 = Z.M, Z.B, Z.P23
P = B.P
f2 = Z.f2
H1_OPS = 51.5 / 68.0          # H1's Q6_K dot, vector ops per 128 weights against stock (*host*, memo-17 T2)
H1_DEV = 0.731                # H1 head time ratio at 1,555, CPU alone (*device*, R81 M2)
AG4 = 30.1                    # the model's Q4_0 one-column GPU arithmetic at 840 MHz, GB/s (R83 row kernel alone: 28.76, *device*)

def head_cpu(i, st, h1=None):
    """head on the CPU alone (GPU idle). h1: None = stock dot (the model's term); 'ops' = KH x 0.757 inside the coupling;
    'dev' = the R81 ratio 0.731 applied flat, floored at the bus term (the model's own floor)."""
    f = B.STATES[st][0]; cl = 1555.0 / f
    bus = P.BH[i] / P.R_CPU * 1e3
    if h1 == "ops": return P.couple(bus, P.KH[i] * cl * H1_OPS)
    t = P.couple(bus, P.KH[i] * cl)
    return max(bus, t * H1_DEV) if h1 == "dev" else t

def head_lane(i, st, c, ag6, h1=False):
    """head as one lane stage: rows split at the best static share, GPU at min(bus share, Ag6), the CPU at its Q6_K arithmetic
    coupled to what the bus leaves; join constants from c (F or launched). Falls back to the CPU alone when that is faster."""
    f, gm, m = B.STATES[st]
    g = min(c["gbus"], ag6 * gm / 840.0)
    A6 = P.BH[i] / (P.KH[i] * (H1_OPS if h1 else 1.0)) * 1e3 * f / 1555.0
    rb = max(1.0, min(P.R_CPU, c["S"] - g)) / m
    cb, ca = B.inv_couple(rb, A6, c["alpha"]), B.inv_couple(P.R_CPU / m, A6, c["alpha"])
    cold = c["Lcold"] > c["Lwarm"]                                   # launched lane: the head's launch priced cold
    t, sig = min((B.stage_ms(P.BH[i] * 1e3, cb, ca, g, c, cold, 1, s / 200.0), s / 200.0) for s in range(1, 200))
    tc = head_cpu(i, st, "ops" if h1 else None)
    return (t, sig, g, cb) if t < tc else (tc, 0.0, g, cb)

_pp = B.pass_parts
def pass_parts(i, st, k, c, dsg, hot=False):
    p = _pp(i, st, k, c, dsg, hot)
    h6 = c.get("h6")
    if h6 is None: return p
    h = head_lane(i, st, c, h6["ag6"], h6.get("h1", False))[0] if h6["where"] == "lane" else head_cpu(i, st, h6.get("h1"))
    p["pass"] += h - p["head"]; p["head"] = h
    return p
B.pass_parts = pass_parts

D25, D40 = Z.D, (0.58, 0.60, 0.62)            # memo-25's cells; Llama-2 at 40 % skipped (T-B pass, 2026-12-16)
def zz(h6, d=D25, base=None): return Z.z(dict(base or Z.Z5, h6=h6), d=d)
def row(label, o, st="2,150"):
    print(f"  {label:<58s} {f2(o[st][0])}   margin {f2([-g for g in o[st][1]])}")

def need(i, d, ok_at, lo=0.5, hi=40.0):
    """smallest Ag6 in [lo, hi] at which ok_at(ag6) holds for subject i (monotone)."""
    if not ok_at(hi): return None
    if ok_at(lo): return lo
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok_at(mid) else (mid, hi)
    return hi

def main():
    ref = Z.z()["2,150"][0]; assert all(abs(x - y) < 0.006 for x, y in zip(ref, (16.22, 12.26, 12.50))), ref
    nob4 = Z.z(dict(Z.Z5, head="cpu"))["2,150"][0]; assert all(abs(x - y) < 0.006 for x, y in zip(nob4, (15.15, 11.94, 11.50))), nob4
    a = zz(dict(where="cpu"))["2,150"][0]; assert all(abs(x - y) < 1e-6 for x, y in zip(a, nob4)), a      # my CPU head = the model's
    assert all(head_lane(i, "2150", Z.Z5, 30.0)[0] < head_lane(i, "2150", Z.Z5, 10.0)[0] <= head_cpu(i, "2150") for i in range(3))
    print("All outputs *estimated*. Yi / Llama-2 / DeepSeek.")
    print("\n== 1. head bytes and the CPU head term ==")
    for i, (v, n) in enumerate(((64000, 4096), (32000, 4096), (102400, 4096))):
        mb = v * n * 210 / 256 / 1e6
        assert abs(mb / 1e3 - P.BH[i]) < 0.001
        print(f"  {B.M[i]:9s} {v} x {n} x 6.5625 bit = {mb:6.1f} MB | CPU head ms, stock dot (R81 base, no H1): 1,555 {head_cpu(i, '1555'):5.2f}, 2,150 {head_cpu(i, '2150'):5.2f}"
              f" | with H1: ops-in-coupling {head_cpu(i, '2150', 'ops'):5.2f}, R81 ratio floored at the bus {head_cpu(i, '2150', 'dev'):5.2f} | bus floor {P.BH[i] / P.R_CPU * 1e3:5.2f}"
              f" | CPU Q6_K arithmetic {P.BH[i] / P.KH[i] * 1e3:4.1f} GB/s at 1,555")
    print("\n== 2. head ms at 2,150 as a lane stage (F joins), by GPU Q6_K arithmetic Ag6 (GB/s at 840 MHz) ==")
    for ag in (5, 10, 15, 20, 24.5, 27.4, 30.1):
        r = [head_lane(i, "2150", Z.Z5, ag) for i in range(3)]
        print(f"  Ag6 {ag:5.1f}: head {f2([x[0] for x in r])} ms | GPU share of rows {f2([x[1] for x in r])} | GPU {r[0][2]:.1f} + CPU {r[0][3]:.1f} GB/s")
    print("  memo-25's B4 term at 2,150 (head at the body's rates, its section 2 table): 5.1 / 2.6 / 8.2")
    print("\n== 3. Z5 at 2,150, tok/s and margin to 83.33 ms (memo-25 cells 42 / 35 / 38 %) ==")
    row("memo-25 Z5 (B4 at the body's rates)", Z.z())
    row("head on the CPU, stock dot (memo-25 'without B4')", zz(dict(where="cpu")))
    row("head on the CPU + H1, ops in the coupling", zz(dict(where="cpu", h1="ops")))
    row("head on the CPU + H1, R81 ratio floored at the bus", zz(dict(where="cpu", h1="dev")))
    for lab, ag in (("floor case 8.6 (R75 `_mc3` class)", 8.6), ("low 15", 15.0), ("centre 27.4", AG4 / 1.10), ("high 30.1", AG4)):
        row(f"B4, Ag6 {lab}", zz(dict(where="lane", ag6=ag)))
    row("B4 centre + H1 on the CPU's rows", zz(dict(where="lane", ag6=AG4 / 1.10, h1=True)))
    print("  -- the same with Llama-2 at 40 % skipped (T-B) --")
    row("memo-25 form (lead's 12.78 was by slope)", Z.z(d=D40))
    row("head on the CPU, stock dot", zz(dict(where="cpu"), D40))
    row("head on the CPU + H1, ops in the coupling", zz(dict(where="cpu", h1="ops"), D40))
    for lab, ag in (("floor case 8.6 (R75 `_mc3` class)", 8.6), ("low 15", 15.0), ("centre 27.4", AG4 / 1.10), ("high 30.1", AG4)):
        row(f"B4, Ag6 {lab}", zz(dict(where="lane", ag6=ag), D40))
    print("  -- other states, memo-25 cells: cool | cap --")
    for lab, h6 in (("head on the CPU", dict(where="cpu")), ("CPU + H1 (ops)", dict(where="cpu", h1="ops")), ("B4 low 15", dict(where="lane", ag6=15.0)), ("B4 centre", dict(where="lane", ag6=AG4 / 1.10))):
        o = zz(h6); print(f"  {lab:<58s} {f2(o['cool'][0])} | {f2(o['cap'][0])}")
    print("  -- launched lane without F (NOF: C1 + KS + PD, `o` cold), memo-25 cells --")
    row("head on the CPU", zz(dict(where="cpu"), base=Z.NOF)); row("B4 centre, the head's launch cold", zz(dict(where="lane", ag6=AG4 / 1.10), base=Z.NOF))
    print("\n== 4. break-even Ag6 (GB/s at 840 MHz), 2,150 ==")
    for i in range(3):
        # the lane's CPU is coupled at alpha 0.17 (memo-19), the CPU-alone head at 0.32 (memo-18's fit): with both at 0.32 the
        # comparison is like for like, and the break-even is not an artefact of the two constants
        e = lambda c, h1: need(i, D25, lambda ag: head_lane(i, "2150", dict(c, alpha=P.ALPHA), ag)[0] < head_cpu(i, "2150", h1) - 1e-9, lo=0.05)
        print(f"  {B.M[i]:9s} (lane CPU at alpha 0.32) B4 beats the CPU head: F joins {e(Z.Z5, None):.1f}, launched cold join {e(Z.NOF, None):.1f}"
              f" | beats CPU + H1 (ops): {e(Z.Z5, 'ops'):.1f} | beats CPU + H1 at the bus floor: {e(Z.Z5, 'dev'):.1f}"
              f" | head at Ag6 27.4, alpha 0.32: {head_lane(i, '2150', dict(Z.Z5, alpha=P.ALPHA), AG4 / 1.10)[0]:.2f} ms")
    for d, dl in ((D25, "memo-25 cells"), (D40, "Llama-2 at 40 %")):
        out = []
        for i in range(3):
            t12 = need(i, d, lambda ag: zz(dict(where="lane", ag6=ag), d)["2,150"][1][i] <= 0, lo=0.05)
            out.append(f"{B.M[i]} " + ("none (12 without B4)" if zz(dict(where="cpu"), d)["2,150"][1][i] <= 0 else "not reached" if t12 is None else f"{t12:.1f}"))
        print(f"  Ag6 needed for 12.0 at 2,150, {dl}: " + " | ".join(out))

if __name__ == "__main__":
    main()
