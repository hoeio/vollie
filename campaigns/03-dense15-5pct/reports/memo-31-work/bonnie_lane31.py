#!/usr/bin/env python3
"""memo-31 (Bonnie): the GPU lane priced again with R86's numbers; validation against R86 part 2; four stacks with bands.
Loads memo-30's bonnie_lv30.py (-> memo-28's bonnie_price28.py -> ...) UNCHANGED and replaces two functions of its own instance:
  rates()  per-group GPU rate by tensor shape (R86 K: rows and S2 on 11008 x 4096 and 4096 x 11008), K1 beside / alone (R86 P, Z)
  layer()  the same join arithmetic, plus 'joins7' (one launch per tensor, as patch 0037 does) instead of one per shared input
Every tok/s and ms printed is *estimated*; the inputs are *device* (R76, R81, R84, R86) unless marked. Order Yi / Llama-2 / DeepSeek.
Run:  taskpolicy -b nice -n 19 python3 -I -B bonnie_lane31.py > bonnie-lane31-out.txt
No model is loaded. The band is a delta method: each uncertain input is moved alone to its 10 % and 90 % value, the changes in
ms per metric token are added over 20,000 draws (seeded), then two judgement factors are applied (named below)."""
import importlib.util, os, random, statistics as S
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("lv30", os.path.join(_h, "..", "memo-30-work", "bonnie_lv30.py")); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
A, B = M.A, M.B; P = B.P
f2 = A.f2
TODAY = (7.55, 6.44, 6.53)          # R86 part 2, b1s, median of 6 (*device*); gated rest starts, clocks mostly 2,150 (Yi) and 1,785
NOSUB = (7.233, 6.268, 6.294)       # R86 part 2, nosub (*device*)

# ---- R86 part 1 (*device*) ----
MB = 11008 * 4096 * 0.5625 / 1e6                          # 25.36 MB, both K shapes
ROW = dict(tall=MB / 895.11 * 1e3, wide=MB / 965.50 * 1e3)                  # GB/s alone at 840 MHz: 28.33, 26.27
S2R = dict(tall=MB / 766.72 * 1e3, wide=MB / 1043.07 * 1e3)                 # dense-equivalent GB/s at keep 0.6: 33.07, 24.31
ROW["sq"] = ROW["tall"]                                   # 4096 x 4096 was not measured: rows as the tall shape
K1_BESIDE, K1_ALONE, GBUS = 12.95, 17.41, 24.23           # P: K1 beside the GPU row kernel, GPU rows beside K1; Z: K1 alone
K1_S2 = K1_BESIDE * 13.19 / 11.87                         # k1zm beside S2 / beside rows (P cells 3 and 2; caps differ): 14.39, *estimated*
SHAPE = {"qkv": "sq", "o": "sq", "gate|up": "tall", "down": "wide"}
for k, v in (("2150/540", (B.STATES["2150"][0], 540, 1.06)), ("1555/676", (1555.0, 676, 1.06)), ("1555/540", (1555.0, 540, 1.06))): B.STATES[k] = v

_rates = A.rates
def rates(i, st, c):
    r = _rates(i, st, c)
    if "cpu" not in c: return dict(r, grp=None)
    f, gm, m = B.STATES[st]; d = c["d"][i]; t = A.touched(d); en = B.engines(i, st, 1, c); s2 = dict(c.get("s2") or ()); grp = {}
    for name, sh in SHAPE.items():
        rows = min(c.get("g_plain", c["gbus"]), ROW[sh] * gm / 840.0); g, is2 = rows, False
        if sh in s2:
            v = min(c["gbus"] / t, s2[sh] * gm / 840.0 * 0.6 / d)          # S2 is arithmetic-bound: it follows the GPU clock (P cell 3)
            if v > rows: g, is2 = v, True
        if c["cpu"] == "dense": sb, sa = r["cb"], r["ca"]
        else: sb, sa = min(en["rb"], c["k1b"] * (K1_S2 / K1_BESIDE if is2 else 1.0)) / t, c["k1a"] / t
        grp[name] = (g, rows, sb, sa)
    return dict(r, grp=grp)

_layer = A.layer
def layer(i, r, c, asg):
    if r.get("grp") is None: return _layer(i, r, c, asg)
    att = P.FA[i] * c["_cl"] / B.LAYERS[i]; tot = idle = 0.0
    for j, (name, ts) in enumerate(A.tensors(i)):
        gd, ge = asg[j]; pg, pe = asg[j - 1]
        d = sum(b for _, b, e in ts if not e); e = sum(b for _, b, e in ts if e)
        g, grow, sb, sa = r["grp"][name]; rj = dict(r, g=g)
        cold = (pg + pe <= 0) or (name in c["cold"])
        if name == "o":
            left = att - (min(att, idle) if c.get("ks") else 0.0); tot += left
            if c.get("ks"): cold = (pg + pe <= 0) or left > A.COLD_GAP
        if c.get("joins7") and len(ts) > 1 and gd + ge > 0:                 # one launched join per tensor, the same GPU share in each
            for n, (_, b, el) in enumerate(ts):
                sh = (ge / e if el else gd / d) if (e if el else d) > 0 else 0.0
                ms, idle = A.stage(b * sh * (1.0 if el else g / grow), ((b * (1 - sh), sb if el else r["cb"], sa if el else r["ca"]),), rj, c, cold and n == 0)
                tot += ms
        else:
            ms, idle = A.stage(ge + gd * g / grow, ((e - ge, sb, sa), (d - gd, r["cb"], r["ca"])), rj, c, cold); tot += ms
    return tot
A.rates, A.layer = rates, layer

# ---- stacks ----
TAIL = 0.085          # ms per join above the p50 the model charges (section 1 of the output)
def stack(kind, joins7=False, tail=TAIL, **kw):
    c = dict(gbus=GBUS, S=45.2, k1b=K1_BESIDE, k1a=K1_ALONE, joins7=joins7, slack=A.MEAS["slack"] + tail,
             launch_extra=0.0 if joins7 else 0.0105)                         # grouped joins queue 3 further kernels per layer at 14 us (R76)
    if kind == "a": c.update(cpu="dense", d=(1.0,) * 3, ks=False, joins7=True, launch_extra=0.0)
    if kind == "b": c.update(cpu="dense", d=(1.0,) * 3, ks=True)
    if kind == "c": c.update(cpu="k1", d=A.KEPT, ks=True)
    if kind == "d": c.update(cpu="k1", d=A.KEPT, ks=True, s2=(("tall", S2R["tall"]), ("sq", MB / (1.614 * 0.6 * 895.11) * 1e3)))   # square: kg 1.614 (R86's scored median); `down` stays on rows
    c.update(kw); return A.X("as", **c)
def toks(c, st, subj=(0, 1, 2)):
    o = A.ev(c, trajs=((st, ((0, st),)),), subj=subj)[st]; return o[0], o[1]
def cpu_only(i, st, h1=True, tok1=0.0, b1s=1.0):
    """memo-18's CPU-only pass in state st (exact at 1,555 by construction: R81's base arm)."""
    cl = 1555.0 / B.STATES[st][0]
    g = P.couple(P.BQ[i] / P.R_CPU * 1e3, P.KQ[i] * cl) / b1s + P.couple(P.BH[i] / P.R_CPU * 1e3, P.KH[i] * cl) * (A.H1 if h1 else 1.0) + (P.FA[i] + P.OTH[i]) * cl
    return g, 1e3 / (g * 33 / 32 + B.SPREAD[i] + tok1 * P.TOK1[i])
def shares(c, st):
    """GPU bytes of the design, GB per subject (the size of the GPU copy), and the share of the body."""
    out = []
    for i in range(3):
        dsg = A.design(i, st, 1, c); out.append(B.LAYERS[i] * sum(a + b for a, b in dsg) / 1e3)
    return out, [g / P.BQ[i] for i, g in enumerate(out)]

def selftest():
    o = M.run(dict(s2_kg=1.614, k1r=12.95, gbus=24.23))["2,150"][0]; assert all(abs(a - b) < 0.006 for a, b in zip(o, (10.39, 8.88, 8.71))), o   # the lead's row
    for i in range(3): assert abs(cpu_only(i, "1555", h1=False, tok1=1.0)[1] - 1e3 / P.METRIC[i]) < 1e-6
    # joins7 with one tensor per group changes nothing; a dense lane with the old constants is memo-28's self-check row
    c = A.X("as", cpu="dense", d=(1.0,) * 3, k1b=1, k1a=1); a = toks(c, "2150")[0]; b = toks(dict(c, joins7=True), "2150")[0]
    assert all(abs(x - y) < 0.12 for x, y in zip(a, (8.59, 7.66, 7.74))), a
    assert all(y < x for x, y in zip(a, b)), (a, b)

# ---- band ----
Z10 = 1.2816
PARAMS = {   # name: (10 % value, centre, 90 % value) and how it enters; 'bad' side first
    "tail":  ((0.160, TAIL, 0.030), lambda v: dict(slack=A.MEAS["slack"] + v)),
    "gbus":  ((22.5, GBUS, 25.5), lambda v: dict(gbus=v)),
    "S":     ((41.3, 45.2, 46.5), lambda v: dict(S=v)),                      # R74's and memo-19 top's bus sums
    "k1b":   ((11.5, K1_BESIDE, 14.5), lambda v: dict(k1b=v)),
    "s2":    ((0, 1, 2), lambda v: dict(s2=(("tall", S2R["tall"] * (0.93, 1.0, 1.05)[v]), ("sq", MB / ((1.801, 1.614, 1.428)[v] * 0.6 * 895.11) * 1e3)))),
}
USES = dict(b=("tail", "gbus", "S"), c=("tail", "gbus", "S", "k1b"), d=("tail", "gbus", "S", "k1b", "s2"))
GPU_MIX = {"2150": (("2150", 0.4), ("2150/676", 0.6)), "1555": (("1555", 0.2), ("1555/676", 0.5), ("1555/540", 0.3))}
P_JOINS7 = 0.3        # judgement: chance that the build keeps one launch per tensor
PHI = (0.60, 0.85, 1.00)      # judgement: share of the modelled gain over CPU-only that a first lane decode realises (10 / 50 / 90 %)
MF = (1.05, 1.00, 0.95)       # model error on ms per token, from the validation (section 2), symmetric

def interp(z, lo, hi):
    """ms change at z standard deviations; lo / hi are the changes at the 10 % (bad) and 90 % (good) values. Clipped at 2 sd."""
    z = max(-2.0, min(2.0, z)); return (lo if z < 0 else hi) * abs(z) / Z10

def band(kind, st, ref, n=20000, seed=31):
    """-> centre triple (GPU 840, grouped joins), samples of tok/s per subject (list of triples)."""
    c0 = stack(kind); base = toks(c0, st)[1]
    dl = {}
    for p in USES[kind]:
        (lo, _, hi), mk = PARAMS[p]
        dl[p] = ([a - b for a, b in zip(toks(dict(c0, **mk(lo)), st)[1], base)], [a - b for a, b in zip(toks(dict(c0, **mk(hi)), st)[1], base)])
    d7 = [a - b for a, b in zip(toks(dict(c0, joins7=True, launch_extra=0.0), st)[1], base)]
    dg = [(w, [a - b for a, b in zip(toks(c0, gs)[1], base)]) for gs, w in GPU_MIX[st]]
    rnd = random.Random(seed); out = []
    for _ in range(n):
        ms = list(base)
        for p in USES[kind]:
            z = rnd.gauss(0, 1)
            for i in range(3): ms[i] += interp(z, dl[p][0][i], dl[p][1][i])
        if rnd.random() < P_JOINS7: ms = [m + x for m, x in zip(ms, d7)]
        u = rnd.random(); acc = 0.0
        for w, d in dg:
            acc += w
            if u <= acc: ms = [m + x for m, x in zip(ms, d)]; break
        z = max(-2.0, min(2.0, rnd.gauss(0, 1))); mf = 1.0 + (MF[0] - 1.0) * (-z if z < 0 else 0) / Z10 + (MF[2] - 1.0) * (z if z > 0 else 0) / Z10
        z = max(-2.0, min(2.0, rnd.gauss(0, 1))); phi = min(1.1, PHI[1] + ((PHI[1] - PHI[0]) * z if z < 0 else (PHI[2] - PHI[1]) * z) / Z10)
        out.append(tuple(ref[i] + phi * (1e3 / (ms[i] * mf) - ref[i]) for i in range(3)))
    return [1e3 / x for x in base], out, dict(d7=d7, dg=dg, dl=dl)
def q(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]

def main():
    selftest()
    print("memo-31, Bonnie: lane price with R86's numbers. All tok/s and ms *estimated*; inputs *device* unless said. Yi / Llama-2 / DeepSeek.")
    print("self-test passed: the lead's 10.39 / 8.88 / 8.71, R81's base arm, memo-28's dense-lane row")

    print("\n== 1. what the model charges per launched join, and R86 block J ==")
    m = A.MEAS; gap = m["Eg"] + m["slack"] + m["H"] + m["Lwarm"]
    print(f"  model constants (R76 x4sg p50, R75): launch + flush {m['Lwarm'] * 1e3:.0f} us warm / {m['Lcold'] * 1e3:.0f} cold, write {m['H'] * 1e3:.1f}, host wait less device time {m['Eg'] * 1e3:.0f}, slack {m['slack'] * 1e3:.0f}")
    print(f"  in R86's definition (gemv n END to gemv n+1 START = the GPU's idle gap) the model has {gap * 1e3:.0f} us per warm join ({(gap - m['Lwarm'] + m['Lcold']) * 1e3:.0f} cold);")
    print(f"    R86 J launched p50 199.9 and 232.2 us (mean of the two 216.1): model / measured {gap * 1e3 / 216.06:.3f}. R76's own dgap_us p50 was 148 and 249 in its two cheap rows.")
    print(f"  of the {gap * 1e3:.0f} us every CPU thread stalls for {(m['Lwarm'] + m['H'] + m['slack']) * 1e3:.0f}; in the other {m['Eg'] * 1e3:.0f} the CPU still reads its rows alone (memo-28 lane C's A0: 135 to 153 us of loss per join).")
    c = B.cfg(H=0.0, slack=0.0); w50 = B.stage_ms(50.72, 20.7, 29.6, 24.5, c, False, 1, 0.50)
    print(f"  the model is a p50 model: R76 x4sc pos 7 was 1.212 ms as the sum of p50s and 1.296 ms as the mean; the model gives {w50:.3f}. Mean less model: {(1.296 - w50) * 1e3:.0f} us on one join.")
    import math
    for p50, p90 in ((199.94, 534.02), (232.19, 740.10)):
        sg = math.log(p90 / p50) / Z10; print(f"  R86 J launched p50 {p50:.0f}, p90 {p90:.0f}: a log-normal through both has mean {p50 * math.exp(sg * sg / 2):.0f} us (+{p50 * math.exp(sg * sg / 2) - p50:.0f} over the p50); *estimated*, the mean was not printed")
    print(f"  -> tail charge used here: +{TAIL * 1e3:.0f} us per join (10 % / 90 %: +160 / +30), added to the slack (all threads wait).")
    lead = M.run(dict(s2_kg=1.614, k1r=12.95, gbus=24.23))
    print(f"  the lead's row (S2 kg 1.614 on every shape, K1 12.95 beside and alone, Ag 30.1, 4 joins, no tail): 2,150 {f2(lead['2,150'][0])} | 1,555 {f2(lead['1,555'][0])}")
    steps = (("+ K1 alone at 17.41 (R86 Z), beside S2 at 14.39", dict(tail=0.0, launch_extra=0.0, s2=(("tall", 30.1 / (1.614 * 0.6)), ("sq", 30.1 / (1.614 * 0.6)), ("wide", 30.1 / (1.614 * 0.6))))),
             ("+ S2 by shape from the measured us (tall 1.428, wide 1.801 -> `down` on rows, square 1.614)", dict(tail=0.0, launch_extra=0.0)),
             ("+ 14 us per further queued kernel (grouped joins)", dict(tail=0.0)),
             (f"+ tail {TAIL * 1e3:.0f} us per join  = stack (d), centre", dict()),
             ("  the same with one launch per tensor (7 per layer, as patch 0037)", dict(joins7=True)))
    for lab, kw in steps:
        cc = stack("d", **kw); print(f"  {lab:<95s} 2,150 {f2(toks(cc, '2150')[0])} | 1,555 {f2(toks(cc, '1555')[0])}")
    print("  sustained state, GPU clock as in R86 block P's later cells (S2 follows the clock; rows are bus-bound until about 700 MHz):")
    for st in ("2150/676", "2150/540", "1555/676", "1555/540"):
        print(f"    stack (d) at {st:<9s} {f2(toks(stack('d'), st)[0])}     stack (b) {f2(toks(stack('b'), st)[0])}")
    print(f"  check of the S2 clock rule against P cell 3 (S2 beside k1zm, GPU 540 to 676): measured 9,894 kernels in 10.00 s = {1e7 / 9894:.0f} us; alone at 840 it took 767 us; x 840 / 640 = {766.72 * 840 / 640:.0f} us")

    print("\n== 2. validation: the model's CPU-only pass against R86 part 2's nosub decode (*device*) ==")
    obs = ((0, "2150", 133.5, 166, "A78 2,227"), (1, "1785", 152.6, 159, "A78 1,881"), (1, "2150", 149.5, 21, "A78 2,227"), (1, "1555", 173.0, 6, "A78 1,555"),
           (2, "1785", 152.5, 140, "A78 1,881"), (2, "2150", 151.2, 43, "A78 2,227"))
    print("  token ms by clock (median token of the report's per-clock rows):")
    for i, st, ms, n, lab in obs:
        g = cpu_only(i, st, h1=False)[0]; print(f"    {B.M[i]:<9s} {lab}: model {g:6.1f}, measured {ms:6.1f} (n {n}); model / measured {g / ms:.3f}")
    mix = (((("2150", 0.99), ("1785", 0.01))), (("1785", 0.85), ("2150", 0.11), ("1555", 0.04)), (("1785", 0.75), ("2150", 0.23), ("1555", 0.02)))
    pred = []
    for i in range(3):
        g = sum(w * cpu_only(i, st, h1=False)[0] for st, w in mix[i]); pred.append([1e3 / (g * 33 / 32 + B.SPREAD[i] + t1 * P.TOK1[i]) for t1 in (0.0, 1.0)])
    print(f"  decode tok/s at the measured clock mix: model {f2([p[0] for p in pred])} without the token-1 excess, {f2([p[1] for p in pred])} with it; measured {f2(NOSUB)}")
    print("    model / measured tok/s: " + f2([p[0] / m for p, m in zip(pred, NOSUB)]) + " (token-1 excess 0) | " + f2([p[1] / m for p, m in zip(pred, NOSUB)]) + " (with it)")
    eff = (3.114 / 115.5e-3, 3.643 / 136.5e-3, 3.415 / 128.0e-3)
    print(f"  Q4_0 bytes per mat-vec time in the measured decode: {' / '.join(f'{x:.1f}' for x in eff)} GB/s; the model's CPU-alone rate in the lane (ca) at 2,150 is 25.4 to 25.5, at 1,555 24.4")
    print("  reading: exact at 1,555 by construction (R81); 7 to 11 % too slow at 1,785 and 2,150. The clock helps the CPU more than the model's coupling says.")
    print(f"  the lane model against block P (K1 beside GPU rows): its bus rule gave the CPU 19.5 GB/s, so K1 kept its 16.6; measured 12.95 (0.78). Dense CPU rows beside the GPU were not measured in R86 (R76: 20.7; model 18.1).")
    print(f"  carried into the band: +-5 % on ms per token (10 / 90 %), centre unchanged; and the share of the modelled gain realised, {PHI[0]} / {PHI[1]} / {PHI[2]} (judgement; R85 -> R86 b1s realised 0.3 to 0.55 of its predicted gain, K1 beside the GPU 0.78 of its rate).")

    print("\n== 3. stacks ==")
    print("  CPU only in the model, + H1, token-1 excess 0:  2,150 " + f2([cpu_only(i, '2150')[1] for i in range(3)]) + " | 1,555 " + f2([cpu_only(i, '1555')[1] for i in range(3)])
          + f"   (measured today, b1s, gated start: {f2(TODAY)})")
    print("  (a) stage 1 as built: plain 18-byte blocks wrapped in place, one launch per tensor, CPU rows stock, no KS. The GPU rate of the plain kernel is the unknown:")
    cpu2150 = [cpu_only(i, "2150")[1] for i in range(3)]
    for g in (1.88, 5.0, 8.0, 12.0, 16.0, 20.0, 24.23):
        cc = stack("a", g_plain=g); t = toks(cc, "2150")[0]; sh = shares(cc, "2150")[1]
        print(f"      plain kernel {g:5.2f} GB/s: 2,150 {f2(t)} | 1,555 {f2(toks(cc, '1555')[0])} | GPU share of the body {f2(sh)}" + ("   <- R69's naive plain kernel (*device*)" if g == 1.88 else ""))
    print("      a GPU share of 0 means the design leaves every row on the CPU: the lane is then CPU-only + H1 + PD.")

    ref = {"2150": TODAY, "1555": tuple(cpu_only(i, "1555", b1s=1.0)[1] * 1.03 for i in range(3))}
    print(f"\n  reference for the realised-gain factor: 2,150 state = today's measured {f2(TODAY)}; 1,555 state = the model's CPU-only + H1 + PD, x 1.03 for b1s: {f2(ref['1555'])}")
    names = dict(b="(b) dense GPU rows from a re-laid copy, CPU rows stock dense, KS, launched joins", c="(c) = b + column rule on the CPU rows as K1 strips (GPU rows dense)",
                 d="(d) = c + S2 on the GPU (tall and square shapes; `down` stays on rows; the rule on every row)")
    res = {}
    for kind in "bcd":
        print(f"\n  {names[kind]}")
        for st in ("2150", "1555"):
            cen, smp, parts = band(kind, st, ref[st]); res[kind, st] = smp
            cc = stack(kind); gb, sh = shares(cc, st)
            lo = [q([s[i] for s in smp], 0.10) for i in range(3)]; md = [q([s[i] for s in smp], 0.50) for i in range(3)]; hi = [q([s[i] for s in smp], 0.90) for i in range(3)]
            mn = [min(s) for s in smp]
            print(f"    state {st}: model centre (GPU 840, grouped joins, tail in) {f2(cen)} | one launch per tensor {f2([1e3 / (1e3 / a + b) for a, b in zip(cen, parts['d7'])])}"
                  f" | GPU states " + "; ".join(f"{gs.split('/')[-1] if '/' in gs else '840'}: {f2([1e3 / (1e3 / a + b) for a, b in zip(cen, d)])}" for (gs, _), (_, d) in zip(GPU_MIX[st], parts["dg"])))
            print(f"       band (median; 80 %): " + " / ".join(f"{m:.2f} ({a:.2f} to {b:.2f})" for m, a, b in zip(md, lo, hi)))
            print(f"       GPU copy {f2(gb)} GB (share of the body {f2(sh)})")
            if st == "2150":
                pa = sum(all(s[i] > TODAY[i] for i in range(3)) for s in smp) / len(smp)
                p5 = sum(all(s[i] > 1.05 * TODAY[i] for i in range(3)) for s in smp) / len(smp)
                print(f"       P(faster than today's on all three) {pa:.2f}; P(at least 5 % faster on all three) {p5:.2f}; per subject " + " / ".join(f"{sum(s[i] > TODAY[i] for s in smp) / len(smp):.2f}" for i in range(3)))
            print(f"       slowest subject: P 0.6 value {q(mn, 0.40):.2f}, P 0.5 value {q(mn, 0.50):.2f}, P 0.3 value {q(mn, 0.70):.2f}, P 0.8 value {q(mn, 0.20):.2f}")
            print("       P(slowest subject at or above x): " + ", ".join(f"{x:.1f}: {sum(v >= x for v in mn) / len(mn):.2f}" for x in (6.5, 7.0, 7.5, 8.0, 8.5)))
            if kind in "cd" and st == "2150":
                for p in USES[kind]: print(f"       sensitivity {p:<5s} 10 % / 90 % value, ms per token: " + " | ".join(" / ".join(f"{x:+.1f}" for x in v) for v in parts["dl"][p]))
            if kind == "b" and st == "2150":
                for p in USES[kind]: print(f"       sensitivity {p:<5s} 10 % / 90 % value, ms per token: " + " | ".join(" / ".join(f"{x:+.1f}" for x in v) for v in parts["dl"][p]))

    print("\n== 4. memory (GB = 1e9 bytes; *estimated* from the designs above and the *device* residency numbers quoted in the memo) ==")
    body, res_today = P.BQ, (3.331, 3.752, 3.765)        # R86 part 2 'res MB' medians, the served file as the decode holds it today
    KGSL = 1.75 / 1.50                                  # R75 x4r: kgsl_page_alloc per GB of GPU buffers
    for kind in "bcd":
        cc = stack(kind); gb, sh = shares(cc, "2150")
        gpu = [g * KGSL for g in gb]
        if kind == "b":
            served = [res_today[i] - gb[i] for i in range(3)]; anon = [0.0] * 3
        else:
            served = [res_today[i] - body[i] for i in range(3)]; anon = [body[i] - gb[i] for i in range(3)]
        tot = [gpu[i] + served[i] + anon[i] for i in range(3)]
        print(f"  ({kind}) GPU copy as kgsl pages {f2(gpu)} | CPU strips (anonymous) {f2(anon)} | served pages still read {f2(served)} | total {f2(tot)}"
              f" | pinned or anonymous {f2([gpu[i] + anon[i] for i in range(3)])} | above today's {f2([tot[i] - res_today[i] for i in range(3)])}")
        print(f"      if the GPU's served rows also had to stay resident: {f2([tot[i] + gb[i] if kind == 'b' else tot[i] + body[i] for i in range(3)])}")
        for sg in (0.34,):
            g2 = [sg * body[i] * KGSL for i in range(3)]
            print(f"      at a GPU share of {sg}: kgsl {f2(g2)}, total {f2([res_today[i] + sg * body[i] * (KGSL - 1) for i in range(3)])}")
    print("  held on this phone (*device*): 3.4 GB anonymous (R72 anon34); 0.85 GPU + 2.6 anonymous (R74); 1.50 GPU (1.75 kgsl) + 2.6 anonymous, VmRSS 4.11, MemAvailable 0.41 to 0.51 after (R75 x4r);")
    print("     3.33 / 3.75 / 3.77 file-backed in all 36 scored decodes of R86 part 2. Not held: 4.2 GB anonymous (R72 anon42).")

if __name__ == "__main__":
    main()
