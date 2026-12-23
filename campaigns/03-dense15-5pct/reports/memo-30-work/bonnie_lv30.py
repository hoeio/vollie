#!/usr/bin/env python3
"""memo-30 lane A (Bonnie): LV (lazy value rows) on its true schedule, the E29-5 check, and decode over a clock path.
Loads memo-28's bonnie_price28.py UNCHANGED (own instance). Every output is *estimated*. Order Yi / Llama-2 / DeepSeek.
Run: taskpolicy -b nice -n 19 python3 -I -B bonnie_lv30.py        (one efficiency core)

What is new here, nothing else:
  modes of attn_v on the MHA subjects (Yi's v is 512 rows and is left alone):
    "ebony"  memo-29 lane B's patch, reproduced: v out of the q|k|v join, f of it added to the attention time at the CPU's
             ALONE rate, and so hidden with attention in the CPU's wait under KS.
    "join"   v stays inside the q|k|v join but all of it on the CPU as dense rows (exact, legal at f = 1): rate cb while the
             GPU kernel runs, ca after it.
    "true"   v is read after the softmax (the scores need this token's k, so the join has ended and the GPU is idle), by the
             CPU alone at ca, not hidden; then `o` is launched. Per (layer, step) a share phi of the 32 heads is asked,
             mean f, spread "even" | "betabin" (beta-binomial, a + b = KAPPA) | "bimodal" (all heads or none).
             The `o` join after a read:
               launched joins  cold when attention left + read > 0.15 ms (the model's own rule, R76);
               F               unchanged (a waiting kernel does not care);
               padded chain    the pad cannot cover a read it did not know: a miss. sched "relaunch": + launch (34 us, or
                               206 us past the cold gap) + enqueue-to-start 121 us (R76; memo-28 lane C's miss term).
                               sched "ahead" (NEW, unbuilt): the lead enqueues [pad(h)][o] before the read, h known after
                               the softmax: + 34 us + 30 us margin + what of the 155 us start the read does not cover;
                               the cheaper of the two per (layer, step).
             npos = positions computed per head read (the read is shared, the arithmetic is not): + (npos - 1) / A per byte.
             Default: the share of (position, head) values ever computed is (1 + f) / 2, so npos = (1 + f) / (2 f); 1 at f = 1.
    "shadow" a variant: under KS the CPU scores the earlier positions during the join (it needs q only), so it can read the
             asked heads there, beside the GPU kernel (rate cb), on a superset taken before the own term arrives. Hidden in
             the CPU's wait like attention; what does not fit follows the join as in "true".
    In "true" and "shadow" the wait hides nothing when the GPU holds rows of q (KS's premise: all of q on the CPU).
  design2d  the q|k|v group searched over (dense MB, eligible MB) on the GPU jointly; memo-28 gives the GPU dense rows first.
  path()    PD prefill then a 32-token decode through a clock trajectory, the static placement fixed at one design state."""
import importlib.util, math, os, itertools
_h = os.path.dirname(os.path.abspath(__file__))
def load(name, rel):
    s = importlib.util.spec_from_file_location(name, os.path.join(_h, rel)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
A = load("p28_m30", "../memo-28-work/bonnie_price28.py")
A.demo()
B, P = A.B, A.P
NH, KAPPA, E2S, PAD_OK, AHEAD = 8, 2.0, 0.121, 0.03, 0.064      # head groups of 4 (the spread's grid); spread; R76 enqueue-to-start ms; pad margin ms; ahead's serial cost ms
vmb = lambda i: B.KVD[i] * B.D * B.BPW / 1e6                      # one layer's attn_v, MB
LV, FREE = [None], [False]
_tensors, _layer, _rates, _design = A.tensors, A.layer, A.rates, A.design
chain = lambda us: dict(Lwarm=us / 1e3, Lcold=us / 1e3, Eg=0.0, slack=0.0, H=0.0, cold=())
is_chain = lambda c: c["Eg"] == 0.0 and c["Lwarm"] == c["Lcold"] and c["Lwarm"] > 0.01

def rates(i, st, c):
    r = _rates(i, st, c); r["A"] = B.engines(i, st, 1, c)["A"]; return r

def tensors(i):
    t = _tensors(i)
    if LV[0] is None or i == 0: return t
    return tuple((n, tuple(x for x in ts if x[0] != "v")) for n, ts in t)

def spread(f, kind):
    """((weight, share of the 32 heads read in one (layer, step)), ...), mean f."""
    if f >= 1.0 or kind == "even": return ((1.0, f),)
    if kind == "bimodal": return ((1 - f, 0.0), (f, 1.0))
    a, b, lg = f * KAPPA, (1 - f) * KAPPA, math.lgamma
    return tuple((math.exp(lg(NH + 1) - lg(k + 1) - lg(NH - k + 1) + lg(k + a) + lg(NH - k + b) - lg(NH + a + b) + lg(a + b) - lg(a) - lg(b)), k / NH)
                 for k in range(NH + 1))

def layer(i, r, c, asg):
    m = LV[0]
    if m is None or i == 0: return _layer(i, r, c, asg)
    att = P.FA[i] * c["_cl"] / B.LAYERS[i]
    if m["mode"] == "ebony": att += m["f"] * vmb(i) / r["ca"]
    tot = idle = 0.0
    for j, (name, ts) in enumerate(tensors(i)):
        gd, ge = asg[j]; pg, pe = asg[j - 1]
        d = sum(b for _, b, e in ts if not e); e = sum(b for _, b, e in ts if e)
        G = ge + gd * r["g"] / r.get("grow", r["g"])
        work = [((e - ge), r["sb"], r["sa"]), ((d - gd), r["cb"], r["ca"])]
        if name == "qkv" and m["mode"] == "join": work.append((vmb(i), r["cb"], r["ca"]))
        cold = (pg + pe <= 0) or (name in c["cold"])
        if name == "o" and m["mode"] in ("true", "shadow"):
            ks, sh = c.get("ks"), m["mode"] == "shadow"
            left0 = att - (min(att, idle) if ks else 0.0); acc = 0.0
            f = m["f"]; npos = m.get("npos") or (1 + f) / (2 * f)
            for w, phi in spread(f, m.get("spread", "betabin")):
                tv = phi * vmb(i) * (1 / (r["cb"] if sh else r["ca"]) + (npos - 1) / r["A"])
                wk = att + (tv if sh else 0.0)
                tail = wk - (min(wk, idle) if ks else 0.0) + (0.0 if sh else tv)       # CPU time between the join's end and the `o` launch
                if G > 0 and is_chain(c) and tail - left0 > PAD_OK:
                    miss = (A.MEAS["Lcold"] if tail > A.COLD_GAP else A.MEAS["Lwarm"]) + E2S
                    if m.get("sched") == "ahead": miss = min(miss, AHEAD + max(0.0, A.MEAS["Lwarm"] + E2S - (tail - left0)))
                    ms = A.stage(G, work, r, c, False)[0] + miss
                else:
                    ms = A.stage(G, work, r, c, (pg + pe <= 0) or (tail > A.COLD_GAP if ks else name in c["cold"]))[0]
                acc += w * (tail + ms)
            tot += acc; continue
        if name == "o":
            left = att - (min(att, idle) if c.get("ks") else 0.0); tot += left
            if c.get("ks"): cold = (pg + pe <= 0) or left > A.COLD_GAP
        ms, idle = A.stage(G, work, r, c, cold); tot += ms
        if name == "qkv" and m["mode"] in ("true", "shadow") and ge > 0: idle = 0.0
    return tot

_memo = {}
def design(i, st, k, c):
    key = (i, st, k, tuple(sorted((a, b) for a, b in c.items() if a != "_cl")), repr(LV[0]), FREE[0])
    if key not in _memo: _memo[key] = design2d(i, st, k, c) if FREE[0] else _design(i, st, k, c)
    return _memo[key]

def design2d(i, st, k, c, n=12):
    """A.design's 'as' search with the q|k|v group over (dense MB, eligible MB) jointly."""
    c = dict(c, _cl=1555.0 / B.STATES[st][0]); r = A.rates(i, st, c); opts = []
    for j, (name, tt) in enumerate(A.tensors(i)):
        d = sum(b for _, b, e in tt if not e); e = sum(b for _, b, e in tt if e)
        o = [(min(d, s / 100 * (d + e)), max(0.0, s / 100 * (d + e) - d)) for s in range(0, 91, 2)]
        if j == 0 and d > 0 and e > 0: o += [(d * a / n, e * b / n) for a in range(n + 1) for b in range(n + 1) if a + b]
        opts.append(o)
    best = None
    for mask in itertools.product((0, 1), repeat=4):
        asg = [opts[j][25] if mask[j] else opts[j][0] for j in range(4)]
        for _ in range(3):
            for j in range(4):
                if mask[j]: asg[j] = min(opts[j][1:], key=lambda a: A.layer(i, r, c, asg[:j] + [a] + asg[j + 1:]))
        t = A.layer(i, r, c, asg)
        if best is None or t < best[0] - 1e-12: best = (t, tuple(asg))
    return best[1]

A.tensors, A.layer, A.rates, A.design = tensors, layer, rates, design

def cfg(c, dd=0.0): return A.X("as", ks=True, d=tuple(x - dd for x in A.KEPT), **c)
TR2 = A.TR[:2]
def run(c, lv=None, dd=0.0, free=False, subj=(0, 1, 2), trajs=TR2):
    LV[0], FREE[0] = lv, free
    try: return A.ev(cfg(c, dd), trajs=trajs, subj=subj)
    finally: LV[0], FREE[0] = None, False
TRUE = lambda f, spread="betabin", sched="relaunch", npos=None, mode="true": dict(mode=mode, f=f, spread=spread, sched=sched, npos=npos)

# ---- clock paths (*device* steps; states with a capped GPU added here, their CPU bus divisor m taken from the CPU state: *estimated*) ----
_fU, _f2150, _f1785 = B.STATES["U"][0], B.STATES["2150"][0], B.STATES["1785"][0]
B.STATES.update({"U/676": (_fU, 676, 1.00), "2150/676": (_f2150, 676, 1.06), "1785/676": (_f1785, 676, 1.05), "1555/608": (1555.0, 608, 1.06)})
PATHS = (("R76 x4sh (2,150 at 14.0 s, GPU 840)", B.TRAJ_COOL),
         ("R85 A (2,150 + GPU 676 inside 5.9-15.9 s)", ((0, "ramp"), (1.2, "U"), (10.9, "2150/676"), (22.8, "1785/676"), (39.6, "1555/608"))),
         ("R84 A (2,150 + GPU 676 inside 15.8-19.1 s)", ((0, "ramp"), (1.2, "U"), (17.5, "2150/676"), (28.1, "1785/676"), (34.9, "1555/608"))))
NPROMPT = (188, 188, 156)
def path(c, i, traj, lv=None, ds="2150", dense_prefill=False, n=32):
    """PD prefill (prompt - 1 passes without the head; under LV every head's v is read: f = 1) from t = 0 of traj, then the decode.
    The placement is fixed at state ds. -> prefill s, tok/s, tokens by state."""
    keep = (B.pass_parts, B.design); B.pass_parts, B.design = A.pass_parts, A.design
    try:
        LV[0] = lv; dsg = A.design(i, ds, 1, c)
        LV[0] = lv and dict(lv, f=1.0, spread="even"); cp = dict(c, d=(1.0,) * 3) if dense_prefill else c; t = 0.0
        for _ in range(NPROMPT[i] - 1):
            p = A.pass_parts(i, B.state_at(traj, t / 1e3), 1, cp, dsg); t += p["pass"] - p["head"]
        LV[0] = lv
        tr = tuple((max(0.0, t0 - t / 1e3), s) for t0, s in traj if t0 > t / 1e3 or s == B.state_at(traj, t / 1e3))
        r = B.decode(i, c, tr, n, 1, design_state=ds)
        return t / 1e3, r["toks"], {k: round(v) for k, v in r["by_state"].items()}
    finally:
        B.pass_parts, B.design = keep; LV[0] = None

STACKS = (("AS + KS, measured parts (K1 16.6, launched joins)", dict()),
          ("dense GPU rows, K1 20.8, chain 34 us (R86 K kills)", dict(k1r=20.8, **chain(34))),
          ("S2 kg 1.67, K1 20.8, chain 34 us", dict(s2_kg=1.67, k1r=20.8, **chain(34))),
          ("S2 kg 1.5, K1 16.6, chain 34 us", dict(s2_kg=1.5, **chain(34))),
          ("S2 kg 1.5, K1 20.8, chain 68 us", dict(s2_kg=1.5, k1r=20.8, **chain(68))),
          ("S2 kg 1.5, K1 20.8, chain 34 us", dict(s2_kg=1.5, k1r=20.8, **chain(34))),
          ("S2 kg 1.3, K1 20.8, chain 34 us", dict(s2_kg=1.3, k1r=20.8, **chain(34))),
          ("S2 kg 1.5, K1 25.0, F, bus rebalanced", dict(s2_kg=1.5, k1r=25.0, gbus=21.5, **dict(A.FJ, cold=()))))
CEN = STACKS[5][1]
f2 = A.f2
def two(o): return " | ".join(" / ".join(f"{x:.2f}" for x in o[tn][0][1:]) for tn, _ in TR2)
def three(o): return " | ".join(f2(o[tn][0]) for tn, _ in TR2)

def selftest():
    o = run({}); assert all(abs(x - y) < 0.006 for x, y in zip(o["2,150"][0], (10.23, 9.03, 8.90))), o          # memo-28 lane A
    o = run(CEN); assert all(abs(x - y) < 0.006 for x, y in zip(o["2,150"][0], (14.79, 12.13, 11.65))), o       # memo-28 lead combo
    o = run(CEN, dict(mode="ebony", f=1.0)); assert all(abs(x - y) < 0.006 for x, y in zip(o["2,150"][0], (14.79, 12.35, 11.82))), o   # lead-mid29-out.txt
    o = run(CEN, dict(mode="ebony", f=0.5)); assert all(abs(x - y) < 0.006 for x, y in zip(o["1,555"][0], (13.96, 12.22, 11.42))), o
    assert abs(sum(w for w, _ in spread(0.5, "betabin")) - 1) < 1e-9 and abs(sum(w * p for w, p in spread(0.3, "betabin")) - 0.3) < 1e-9
    # f = 0 on the true schedule is the stack without attn_v at all: it must beat the base, and f = 1 must be slower than f = 0
    a, b = run(CEN, TRUE(1e-9, "even", npos=1.0), subj=(1,))["2,150"][0][1], run(CEN, TRUE(1.0), subj=(1,))["2,150"][0][1]
    assert a > 12.13 and b < a, (a, b)

def main():
    selftest()
    print("All outputs *estimated*. MHA subjects only where two numbers are shown: Llama-2 / DeepSeek at 2,150 | 1,555. Yi is unchanged by LV.")
    print(f"attn_v per layer {vmb(1):.2f} MB; per token {vmb(1) * 32 / 1e3:.3f} / {vmb(2) * 30 / 1e3:.3f} GB (Llama-2 / DeepSeek)")
    for st in ("2150", "1555"):
        c = cfg(CEN); r = A.rates(1, st, dict(c, _cl=1.0))
        print(f"  state {st}, centre stack, Llama-2: GPU dense rows {r['grow']:.1f}, GPU S2 dense-equivalent {r['g']:.1f}, CPU dense beside {r['cb']:.1f} / alone {r['ca']:.1f},"
              f" CPU arithmetic {r['A']:.1f} GB/s; a full attn_v read alone {vmb(1) / r['ca']:.3f} ms per layer, in the join at GPU + CPU dense {vmb(1) / (r['grow'] + r['cb']):.3f} ms")

    print("\n== 1. E29-5: attn_v out of the q|k|v join with no skipping (f = 1) ==")
    print(f"  {'stack':<52s} {'base':<27s} {'lane B patch f=1':<27s} {'base, 2-D placement':<27s} {'v on CPU in join':<27s} {'true f=1 relaunch':<27s} {'true f=1 ahead':<27s} shadow f=1")
    for lab, c in STACKS:
        cells = [run(c, subj=(1, 2)), run(c, dict(mode="ebony", f=1.0), subj=(1, 2)), run(c, free=True, subj=(1, 2)),
                 run(c, dict(mode="join", f=1.0), subj=(1, 2)), run(c, TRUE(1.0), subj=(1, 2)), run(c, TRUE(1.0, sched="ahead"), subj=(1, 2)), run(c, TRUE(1.0, mode="shadow"), subj=(1, 2))]
        print(f"  {lab:<52s} " + "   ".join(f"{two(o):<24s}" for o in cells))
    print("  why the patch gains: its v read is charged at the CPU's alone rate but placed in the CPU's wait, i.e. beside a running GPU kernel, and before the scores exist.")
    c = cfg(CEN)
    for i in (1, 2):
        LV[0] = None; d0 = A.design(i, "2150", 1, c); LV[0] = dict(mode="ebony", f=1.0); d1 = A.design(i, "2150", 1, c); LV[0] = None
        print(f"  {B.M[i]}: centre stack q|k|v GPU MB (dense, eligible) base {d0[0][0]:.1f}, {d0[0][1]:.1f} of k + v {2 * vmb(i):.1f} and q {vmb(i):.1f};"
              f" under the patch {d1[0][0]:.1f}, {d1[0][1]:.1f} of k {vmb(i):.1f} and q {vmb(i):.1f}")

    print("\n== 2. LV on its true schedule (betabin, npos (1 + f) / 2f): after the softmax, relaunch || after the softmax, ahead || in KS's shadow, relaunch ==")
    for lab, c in STACKS:
        print(f"  {lab}")
        print(f"    {'base':<28s} {two(run(c, subj=(1, 2)))}")
        for f in (1.0, 0.7, 0.5, 0.3):
            print(f"    {'LV f = %.1f' % f:<28s} " + "   ||   ".join(two(run(c, TRUE(f, sched=s, mode=md), subj=(1, 2))) for s, md in (("relaunch", "true"), ("ahead", "true"), ("relaunch", "shadow"))))
    print("\n  spread and positions per read, centre stack (S2 kg 1.5, K1 20.8, chain 34 us); after the softmax: relaunch || ahead")
    for f in (0.7, 0.5, 0.3):
        for sp, npos in (("even", None), ("betabin", None), ("bimodal", None), ("betabin", 1.0), ("betabin", 1 / f)):
            print(f"    f {f} {sp:<8s} npos {npos or (1 + f) / (2 * f):.2f}       " + "   ||   ".join(two(run(CEN, TRUE(f, sp, s, npos), subj=(1, 2))) for s in ("relaunch", "ahead")))
    print("\n  ms per metric token that LV saves against the base (negative = LV loses), Llama-2 / DeepSeek at 2,150, betabin: relaunch | ahead | shadow")
    for lab, c in STACKS:
        b = run(c, subj=(1, 2))["2,150"][1]
        print(f"    {lab:<52s} " + "   ".join(f"f {f}: " + " | ".join(" / ".join(f"{b[i] - run(c, TRUE(f, sched=s, mode=md), subj=(1, 2))['2,150'][1][i]:+.1f}" for i in (1, 2))
                                                                      for s, md in (("relaunch", "true"), ("ahead", "true"), ("relaunch", "shadow"))) for f in (1.0, 0.7, 0.5, 0.3)))

    print("\n== 3. the lead's middle table (memo-29 section 2) corrected; triples 2,150 | 1,555; betabin ==")
    for lab, c in STACKS[1:4] + STACKS[5:7]:
        print(f"  {lab}")
        print(f"    {'base':<40s} {three(run(c))}")
        print(f"    {'DT 0.02 (lane B, unchanged)':<40s} {three(run(c, None, .02))}")
        for l, f, dd in (("LV f 0.7", .7, 0), ("LV f 0.5", .5, 0), ("LV f 0.3", .3, 0), ("LV f 0.5 + DT 0.02", .5, .02)):
            for nm, s_, md in ((", after softmax, relaunch", "relaunch", "true"), (", after softmax, ahead", "ahead", "true"), (", in the shadow", "relaunch", "shadow")):
                print(f"    {l + nm:<40s} {three(run(c, TRUE(f, sched=s_, mode=md), dd))}")

if __name__ == "__main__":
    main()
