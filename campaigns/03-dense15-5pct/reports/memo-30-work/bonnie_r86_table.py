#!/usr/bin/env python3
"""memo-30 lane A (Bonnie), question 4: the decision table for R86 part 1 (blocks K, Z, P, J).
Takes the measured numbers, scores each block against the draft's lines (prereg/R86-...-DRAFT.md section 2, copied below),
builds the best stack the results allow, and prints its tok/s (Yi / Llama-2 / DeepSeek) in the 2,150 state, the 1,555 state
and over the three *device* clock paths of bonnie_clock30.py, with the next build step. Every tok/s is *estimated*; no number
here is a goal claim (draft section 4).

  taskpolicy -b nice -n 19 python3 -I -B bonnie_r86_table.py                 self-test, then the grid of 81 canonical outcomes
  ... bonnie_r86_table.py --selftest                                          self-test only
  ... bonnie_r86_table.py --kg-s2 1.42 --kg-m 1.71 --z 1.31 --p-k1 15.2 --p-gpu 25.1 \\
        [--p-k1zm 18.4] [--p-s2 21.0,19.5] --j 0:0.31,30:0.04,60:0.006,100:0.002 --after-pad 2.1 [--j-void] [--z-id-fail] [--lv 0.5]

Inputs (names of the draft's section 7):
  --kg-s2, --kg-m   kg = (t / t_row) / keep at keep 0.6, median of the two shapes, from dev_us_p50. Leave out a void kernel.
  --z               k1zm / K1, touched GB/s (block Z).            --z-id-fail: identity mismatch, k1zm is not used.
  --p-k1, --p-gpu   block P, GPU row beside CPU K1: cpu_gbs and gpu_gbs.
  --p-k1zm          block P, GPU row beside k1zm: cpu_gbs. Without it the lane's k1zm rate is p-k1 x z.
  --p-s2            block P, GPU S2 beside k1zm: gpu_gbs,cpu_gbs (touched). Reported against the model's own figure, not an input.
  --j               margin_us:miss_share for each margin run; --after-pad the start after the pad, us (after_pad_us_p50).
  --j-void          any wrong / wrong_hit / stale / seen_disagree above 0, or the queued kernel did not see the late write.
  --lv f            also price LV at read share f on its true schedule (bonnie_lv30.py), relaunch and ahead.

Formulas (measured -> model input):
  GPU form   S2 at s2_kg = kg-s2 when kg-s2 <= 1.67; M at m_kg = kg-m when kg-m <= 1.67 (M reads every byte); else dense rows.
             Of the forms allowed, the one with the highest slowest-subject tok/s at 2,150.
  CPU rate   k1r = p-k1 (16.6 when not measured); with Z not killed and identity kept: k1r = p-k1zm, else p-k1 x z.
             The model still caps the CPU beside the GPU at its bus share, (S - GPU traffic) / m.
  bus        gbus = p-gpu (24.5 when not measured), Ag = max(30.1, gbus); S = max(45.2, p-gpu + CPU rate measured beside it).
  join       padded chain, us per join = 34.3 / 4 + 13.3 + (margin + after_pad) x 0.5 + miss x (34.3 + 121.4)
             (memo-28 lane C's A2 with the GPU at half the joint rate), the cheapest margin run. J killed or void: launched joins as R76."""
import argparse, importlib.util, os, sys
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("lv30", os.path.join(_h, "bonnie_lv30.py")); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
A, B = M.A, M.B
_d = M.design
def design(i, st, k, c): return _d(i, st, 1, c)        # width 1 only: the old loop's width-2 design is never used
A.design = design

# ---- the draft's lines (section 2) ----
def score_K(kg_s2, kg_m):
    v = [x for x in (kg_s2, kg_m) if x is not None]
    return "void" if not v else "pass" if min(v) <= 1.30 else "kill" if min(v) > 1.67 else "between"
def score_Z(z, id_fail=False):
    return "void" if z is None or id_fail else "pass" if z >= 1.25 else "kill" if z < 1.05 else "between"
def score_P(k1, gpu):
    return "void" if k1 is None else "kill" if k1 < 11.7 else "pass" if k1 >= 16 and gpu is not None and gpu >= 24 else "between"
def score_J(j, after_pad, void=False):
    if void or not j: return "void"
    if j.get(100, 0.0) > 0.05: return "kill"
    return "pass" if any(m <= 60 and s <= 0.01 for m, s in j.items()) and after_pad is not None and after_pad <= 5 else "between"
def join_us(margin, miss, after_pad, s=0.5): return 34.3 / 4 + 13.3 + (margin + after_pad) * s + miss * (34.3 + 121.4)

def stack(kg_s2=None, kg_m=None, z=None, z_id_fail=False, p_k1=None, p_gpu=None, p_k1zm=None, j=None, after_pad=None, j_void=False, join=None):
    """-> verdicts, [(label, model kwargs), ...] one per GPU form allowed. join (us) overrides the J inputs (canonical grid)."""
    v = dict(K=score_K(kg_s2, kg_m), Z=score_Z(z, z_id_fail), P=score_P(p_k1, p_gpu), J=score_J(j, after_pad, j_void))
    k1 = p_k1 if p_k1 is not None else A.K1R; cpu, cl, beside = k1, f"K1 {k1:.1f}", k1 if p_k1 is not None else 0.0
    if v["Z"] in ("pass", "between"):
        cpu = p_k1zm if p_k1zm is not None else k1 * z; cl = f"k1zm {cpu:.1f}"; beside = max(beside, p_k1zm or 0.0)
    c = dict(k1r=cpu)
    if p_gpu is not None: c.update(gbus=p_gpu, Ag=max(30.1, p_gpu), S=max(45.2, p_gpu + beside))      # beside = a CPU rate measured beside the GPU row kernel
    if join is None and v["J"] in ("pass", "between"): join = min(join_us(m, s, after_pad or 0.0) for m, s in j.items())
    if join is not None: c.update(M.chain(join)); jl = f"chain {join:.0f} us"
    else: jl = "launched joins (R76)"
    forms = [("dense GPU rows", {})]
    if kg_s2 is not None and kg_s2 <= 1.67: forms.append((f"S2 kg {kg_s2:.2f}", dict(s2_kg=kg_s2)))
    if kg_m is not None and kg_m <= 1.67: forms.append((f"M kg {kg_m:.2f}", dict(m_kg=kg_m)))
    return v, [(f"{fl}, {cl}, {jl}", dict(c, **fk)) for fl, fk in forms]

def price(c, lv=None, paths=True):
    """-> triples: 2,150 state, 1,555 state, mean over the three device clock paths (PD prefill, placement of the 2,150 design)."""
    o = M.run(c, lv)
    pm = [sum(M.path(M.cfg(c), i, t, lv)[1] for _, t in M.PATHS) / len(M.PATHS) for i in range(3)] if paths else None
    return o["2,150"][0], o["1,555"][0], pm

def best(cands, lv=None, paths=True):
    r = [(lab, c, price(c, lv, paths=False)) for lab, c in cands]
    lab, c, _ = max(r, key=lambda x: min(x[2][0]))
    return lab, c, price(c, lv, paths)

def next_step(v, lab, tri):
    K, Z, P, J = v["K"], v["Z"], v["P"], v["J"]; out = []
    cpu = "k1zm" if Z in ("pass", "between") else "K1"
    if K in ("kill", "void"):
        out.append("K %s: the GPU stays on dense rows. No GPU column work. The lead states that no priced lane reaches 12 on Llama-2 and DeepSeek (draft section 4)." % K)
        out.append("If the owner continues below 12: T49 (rule on the CPU's rows only, GPU rows unmasked), then %s." % ("FF (T50, T51, D-FF), since joins are dear" if J in ("kill", "void") else "the lane with dense GPU rows, " + cpu + " strips and the padded chain"))
    else:
        form = lab.split(",")[0]
        if J in ("pass", "between"):
            out.append(f"Build the lane runtime: {form} on the GPU, {cpu} strips on the CPU, KS, padded chain at the cheapest margin run. Host first: identity with the knob unset, the rule's gates at both settings on the lane build, T38 (KS order).")
        else:
            out.append(f"J {J}: build the lane with launched joins ({form}, {cpu}); host step A1 (only the lead thread stalls); price FF (96 joins). F stays unmeasured.")
        if K == "between": out.append("K between: the GPU form is slower than the pass line. Open margin on the MHA subjects: T48 (v or k under the rule) and DT (T54). LV does not add on a lane at f 0.3 or more (bonnie-r86-table.md section 2).")
    if Z == "kill": out.append("Z kill: K1 stays at its measured rate; k1zm is closed.")
    if Z == "void": out.append("Z void: k1zm is not used until its identity holds on the phone.")
    if P == "kill": out.append("P kill: K1 collapses beside a GPU row kernel; move rows to the GPU (the table already did) and re-run T43's count beside a bus load on the host.")
    if P == "between": out.append("P between: the pair's measured rates are in the price; no build change.")
    if J == "void": out.append("J void: the chain's check failed or did not run; find the cause on the host before any chained join is used.")
    lo = min(tri[0]); pm = min(tri[2]) if tri[2] else None
    out.append("Slowest subject %.2f at 2,150%s: %s." % (lo, "" if pm is None else ", %.2f over the device paths" % pm,
               "above 12 on paper, the first lane decode is the next device round (own pre-registration)" if lo >= 12 and (pm is None or pm >= 12)
               else "12 only in the cool state" if lo >= 12 else "below 12; say so with these numbers"))
    return out

def selftest():
    chk = lambda got, want: all(abs(a - b) < 0.006 for a, b in zip(got, want))
    rows = (  # memo-28 section 3 (lead_combo28.py's output): GPU part, K1 rate, joins -> 2,150 | 1,555
        (dict(), dict(k1r=16.6), (10.23, 9.03, 8.90), (9.83, 8.74, 8.48)),
        (dict(), dict(k1r=20.8, **M.chain(68)), (12.36, 10.60, 10.34), (11.75, 10.21, 9.78)),
        (dict(s2_kg=1.5), dict(k1r=20.8), (11.97, 10.15, 9.89), (11.42, 9.78, 9.37)),
        (dict(s2_kg=1.5), dict(k1r=20.8, **M.chain(68)), (13.87, 11.50, 11.10), (13.14, 11.04, 10.46)),
        (dict(s2_kg=1.5), dict(k1r=25.0, gbus=21.5, **dict(A.FJ, cold=())), (15.84, 12.68, 12.16), (14.86, 12.15, 11.34)),
        (dict(s2_kg=1.1), dict(k1r=20.8, **M.chain(34)), (15.60, 12.60, 12.06), (14.68, 12.05, 11.31)))
    for g, c, a, b in rows:
        x, y, _ = price(dict(c, **g), paths=False); assert chk(x, a) and chk(y, b), (g, c, x, y)
    # the same rows through the input formulas: every block killed is the measured-parts row; Z 1.253 on K1 16.6 with a 68 us join is row 2
    v, cands = stack(kg_s2=2.4, kg_m=2.1, z=1.0, p_k1=16.6, p_gpu=24.5, j={100: 0.2}, after_pad=3.0)
    assert v == dict(K="kill", Z="kill", P="pass", J="kill") and len(cands) == 1 and chk(price(cands[0][1], paths=False)[0], rows[0][2]), (v, cands)
    v, cands = stack(kg_s2=1.5, z=20.8 / 16.6, p_k1=16.6, p_gpu=24.5, join=68.0)
    assert v["K"] == "between" and v["Z"] == "pass" and chk(price(cands[1][1], paths=False)[0], rows[3][2]) and chk(price(cands[0][1], paths=False)[0], rows[1][2])
    # lines
    assert (score_K(1.30, None), score_K(1.31, 1.9), score_K(1.68, 1.70), score_K(None, None)) == ("pass", "between", "kill", "void")
    assert (score_Z(1.25), score_Z(1.049), score_Z(1.1), score_Z(1.4, True)) == ("pass", "kill", "between", "void")
    assert (score_P(16.0, 24.0), score_P(16.0, 23.9), score_P(11.6, 30), score_P(11.7, 20)) == ("pass", "between", "kill", "between")
    assert score_J({30: 0.02, 60: 0.01, 100: 0.0}, 5.0) == "pass" and score_J({60: 0.01, 100: 0.0}, 6.0) == "between"
    assert score_J({60: 0.2, 100: 0.051}, 1.0) == "kill" and score_J({60: 0.0}, 1.0, True) == "void"
    # the join formula gives memo-28 lane C's figures (bonnie-joins28-out.txt: 34 / 39 and 58 / 68 us)
    assert abs(join_us(30, 0.01, 1.0, 0.34) - 34.0) < 0.1 and abs(join_us(30, 0.01, 1.0) - 38.9) < 0.1 and abs(join_us(60, 0.10, 1.0) - 67.9) < 0.1
    print("self-test passed: memo-28 section 3's six rows, the draft's lines, lane C's join figures")

CANON = dict(K=(("pass", dict(kg_s2=1.30)), ("between", dict(kg_s2=1.50)), ("kill", dict(kg_s2=2.0))),
             Z=(("pass", dict(z=1.25)), ("between", dict(z=1.15)), ("kill", dict(z=1.0))),
             P=(("pass", dict(p_k1=16.6, p_gpu=24.5)), ("between", dict(p_k1=14.0, p_gpu=24.5)), ("kill", dict(p_k1=11.0, p_gpu=24.5))),
             J=(("pass", dict(join=34.0, j={30: 0.01, 100: 0.0}, after_pad=1.0)), ("between", dict(join=68.0, j={60: 0.10, 100: 0.03}, after_pad=1.0)), ("kill", dict(j={100: 0.2}, after_pad=1.0))))

def grid():
    print("\nGrid of canonical outcomes (*estimated*). Values used: K pass S2 kg 1.30, between 1.50, kill dense rows; Z pass 1.25, between 1.15, kill 1.00;")
    print("P pass K1 16.6 beside GPU 24.5, between 14.0, kill 11.0; J pass chain 34 us, between 68 us, kill launched joins. Triples Yi / Llama-2 / DeepSeek.")
    print("step codes: L = build the lane with the padded chain; LJ = lane with launched joins, A1, FF priced; D = GPU stays dense, say 12 is not priced; * = slowest subject at or above 12 at 2,150; ** = also over the device paths")
    print(f"  {'K':<8s}{'Z':<8s}{'P':<8s}{'J':<8s} {'best stack':<46s} {'2,150':<22s} {'1,555':<22s} {'device paths, mean':<22s} step")
    for kn, kk in CANON["K"]:
        for zn, zk in CANON["Z"]:
            for pn, pk in CANON["P"]:
                for jn, jk in CANON["J"]:
                    v, cands = stack(**kk, **zk, **pk, **jk)
                    assert (v["K"], v["Z"], v["P"], v["J"]) == (kn, zn, pn, jn), v
                    lab, c, tri = best(cands)
                    code = ("D" if kn == "kill" else "L" if jn != "kill" else "LJ") + ("**" if min(tri[0]) >= 12 and min(tri[2]) >= 12 else "*" if min(tri[0]) >= 12 else "")
                    print(f"  {kn:<8s}{zn:<8s}{pn:<8s}{jn:<8s} {lab:<46s} {A.f2(tri[0]):<22s} {A.f2(tri[1]):<22s} {A.f2(tri[2]):<22s} {code}", flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--kg-s2", "--kg-m", "--z", "--p-k1", "--p-gpu", "--p-k1zm", "--after-pad", "--lv"): ap.add_argument(a, type=float)
    ap.add_argument("--p-s2"); ap.add_argument("--j")
    for a in ("--j-void", "--z-id-fail", "--selftest"): ap.add_argument(a, action="store_true")
    o = ap.parse_args()
    selftest()
    if o.selftest: return
    if len(sys.argv) == 1: return grid()
    j = {int(float(a)): float(b) for a, b in (x.split(":") for x in o.j.split(","))} if o.j else None
    v, cands = stack(o.kg_s2, o.kg_m, o.z, o.z_id_fail, o.p_k1, o.p_gpu, o.p_k1zm, j, o.after_pad, o.j_void)
    print("All tok/s *estimated* from the *device* inputs given; Yi / Llama-2 / DeepSeek. Not a goal claim.")
    print("verdicts by the draft's lines: " + ", ".join(f"{k} {x}" for k, x in v.items()))
    if j and v["J"] in ("pass", "between"):
        print("join: " + ", ".join(f"margin {m} us, miss {s:.3f}: {join_us(m, s, o.after_pad or 0.0):.0f} us" for m, s in sorted(j.items())))
    for lab, c in cands:
        t = price(c); print(f"  {lab:<52s} 2,150 {A.f2(t[0])} | 1,555 {A.f2(t[1])} | device paths {A.f2(t[2])}")
    lab, c, tri = best(cands)
    print(f"best stack: {lab}")
    if o.p_s2:
        g, cp = (float(x) for x in o.p_s2.split(",")); r = A.rates(1, "U", dict(M.cfg(c), _cl=1.0)); t = A.touched(A.KEPT[1])
        print(f"  block P, S2 beside k1zm: measured GPU {g:.1f}, CPU {cp:.1f} GB/s touched; the model's figures uncapped, Llama-2: GPU {r['g'] * t:.1f}, CPU {r['sb'] * t:.1f}."
              " If the measured pair is lower, scale k1r and s2_kg by the ratios and run again.")
    if o.lv:
        for s in ("relaunch", "ahead"):
            t = price(c, M.TRUE(o.lv, sched=s)); print(f"  + LV f {o.lv}, after the softmax, {s:<9s} 2,150 {A.f2(t[0])} | 1,555 {A.f2(t[1])} | device paths {A.f2(t[2])}")
    print("next:"); [print("  - " + x) for x in next_step(v, lab, tri)]

if __name__ == "__main__":
    main()
