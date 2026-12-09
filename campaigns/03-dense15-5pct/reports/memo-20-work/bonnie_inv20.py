#!/usr/bin/env python3
"""memo-20 (Bonnie): inventions priced as changes to memo-19's base model (memo-19-work/bonnie_base19.py, loaded unchanged).
Every output is *estimated*. Run: python3 -I -B bonnie_inv20.py      Order: Yi / Llama-2 / DeepSeek, 32-token metric.
New knob: seg = the CPU's read rate on rows read as two column segments, against whole rows (1.0 = no loss)."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
def _load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(_h, "..", "memo-19-work", n + ".py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
B = _load("bonnie_base19"); I = _load("bonnie_inv19")
fmt, GOAL, CAP, COOL = B.fmt, B.GOAL, I.CAP, B.TRAJ_COOL
T2150 = ((0, "2150"), (8.0, "1785"))

_eng = B.engines
def engines(i, st, k, c, hot=False):
    """the base's engines plus two knobs: seg (CPU read rate on rows read as two column segments) and cbytes (bytes of the
    CPU's shard per Q4_0 byte: the CPU's bus share then carries 1 / cbytes as many weights; its arithmetic per weight is unchanged)"""
    en = _eng(i, st, k, c, hot); s, cx = c.get("seg", 1.0), c.get("cbytes", 1.0)
    if cx != 1.0:
        m = B.HOT_M.get(st, B.STATES[st][2]) if hot else B.STATES[st][2]
        en["rb"] = max(1.0, min(B.P.R_CPU, en["S"] - en["traffic"])) / m / cx
        en["cb"] = B.inv_couple(en["rb"], en["A"], c["alpha"]); en["ca"] = B.inv_couple(B.P.R_CPU / m / cx, en["A"], c["alpha"])
    for key in ("cb", "ca", "rb"): en[key] *= s
    return en
B.engines = engines

_pp, _stages = B.pass_parts, B.stages
_ONLY = [None]
def stages(i, tp=False):
    g = _stages(i, tp)
    return tuple(x for x in g if _ONLY[0] is None or x[0] in _ONLY[0])
B.stages = stages
def pass_parts(i, st, k, c, dsg, hot=False):
    """the base's pass plus att_skip = n: n layers run without their attention sublayer (no q, k, v, o bytes, two joins fewer,
    no attention; Ebony's E2). Other operations are left as they are."""
    p = _pp(i, st, k, c, dsg, hot); n = c.get("att_skip", 0)
    if n and not c["tp"]:
        en = B.engines(i, st, k, c, hot)
        full = B.body_ms(i, en, c, k, dsg)
        _ONLY[0] = ("gate|up", "down"); ffn = B.body_ms(i, en, c, k, dsg); _ONLY[0] = None
        cut = n * (full - ffn) + n / B.LAYERS[i] * p["attn"]
        p["att_skip"] = -cut; p["pass"] -= cut
    return p
B.pass_parts = pass_parts

def run(c, traj, n=32, width=2, **kw):
    return [B.decode(i, c, traj, n, width, **kw) for i in range(3)]

def row(label, c, base=None, width=2):
    out = []
    for traj in (COOL, T2150, CAP):
        r = run(c, traj, width=width)
        d = "" if base is None else " (" + fmt([x["metric"] - y["metric"] for x, y in zip(r, run(base, traj))]) + ")"
        out.append(fmt([x["toks"] for x in r], 2) + d)
    print(f"  {label:<66s} cool {out[0]} | 2,150 {out[1]} | cap {out[2]}")

# B7 own inputs first: the GPU starts the next group on the part of the input it produced itself (a kernel queued ahead, no host
# step), and finishes it when the CPU's part arrives. The GPU's end-to-seen time then hides under GPU work and no launch is cold.
# The CPU reads whole rows as today (seg 1). Two GPU kernels per group: one more enqueue (14 us, *device* R76).
B7  = dict(Eg=0.0, slack=0.02, cold=(), launch_extra=0.014)
B7H = dict(Eg=0.0, slack=0.0, cold=(), launch_extra=0.014 - 0.75 * 0.048)            # launch on the lead thread only: 1/4 of it serial
B7L = dict(Eg=0.03, slack=0.05, cold=("o",), launch_extra=0.044)                     # `o` stays cold; 30 us of start gap per extra kernel
B7C = dict(Eg=0.0, slack=0.0, cold=(), launch_extra=0.014, seg=0.90)                 # variant: the CPU also runs own inputs first (rows in two segments)
F = I.F; TP = I.TP

def demo():
    B.demo()
    c = dict(B.CEN); c.update(seg=1.0)
    assert abs(run(c, CAP)[0]["toks"] - run(B.CEN, CAP)[0]["toks"]) < 1e-9            # the wrapper is neutral at seg 1
    c.update(seg=0.5)
    assert run(c, COOL)[0]["toks"] < run(B.CEN, COOL)[0]["toks"]
    c = dict(B.CEN); c.update(att_skip=2)                                            # two attention sublayers of 32: 1 to 3 ms per token
    d = [y["metric"] - x["metric"] for x, y in zip(run(c, COOL), run(B.CEN, COOL))]
    assert all(0.5 < x < 4.0 for x in d), d
    c = dict(B.CEN); c.update(cbytes=0.9, gbytes=0.9)                                  # fewer bytes on both shards never hurts
    assert all(x["toks"] > y["toks"] for x, y in zip(run(c, COOL), run(B.CEN, COOL)))
    assert all(x["toks"] >= y["toks"] - 1e-9 for x, y in zip(run(c, CAP), run(B.CEN, CAP)))

def main():
    demo()
    cen = B.CEN
    print("All outputs *estimated*. tok/s Yi / Llama-2 / DeepSeek (delta ms per metric token against the centre base).")
    print("\n== B7 own inputs first, alone on the centre base ==")
    row("centre base", cen)
    for lab, kw in (("B7 centre", B7), ("B7 high (launch on the lead thread, no slack)", B7H),
                    ("B7 low (o cold, 30 us of Eg left, 30 us per extra kernel)", B7L),
                    ("B7c variant: the CPU two-phase as well, segments x 0.90", B7C), ("  the same at segments x 0.80", dict(B7C, seg=0.80)),
                    ("  for scale: persistent kernel F", F), ("  for scale: B1 function split with GPU attention", TP),
                    ("  for scale: B1 without GPU attention", dict(tp=True, cold=("ffn block",))), ("B7 + F", dict(F))):
        c = dict(cen); c.update(kw); row(lab, c, cen)
    print("\n== what is left of the join term (centre, cool, steady, ms per pass) ==")
    for lab, kw in (("base", {}), ("B7", B7), ("B7 high", B7H), ("F", F), ("B1", TP)):
        c = dict(cen); c.update(kw)
        ps = [B.pass_parts(i, "U", 2, c, B.design(i, "U", 2, c)) for i in range(3)]
        print(f"  {lab:<10s} joins {fmt([p['joins'] for p in ps])}  cpu_arith+state {fmt([p['cpu_arith'] + p['state'] for p in ps])}  pass {fmt([p['pass'] for p in ps])}")

    print("\n== B8 movable boundary: what a shard fixed for the wrong state costs (centre; tok/s) ==")
    for lab, traj, ds_bad in (("decode at the 1,555 cap, shard designed cool", CAP, "U"), ("decode cool, shard designed for 1,555", COOL, "1555"),
                              ("decode at 2,150, shard designed cool", T2150, "U"), ("decode at 2,150, shard designed for 1,555", T2150, "1555")):
        good = run(cen, traj); bad = run(cen, traj, design_state=ds_bad)
        print(f"  {lab:<48s} matched {fmt([x['toks'] for x in good], 2)} | fixed {fmt([x['toks'] for x in bad], 2)} | loss ms {fmt([y['metric'] - x['metric'] for x, y in zip(good, bad)])}")
    print("  width 1 run on the width-2 shard (what a per-pass width choice needs), cap and cool:")
    for lab, traj, st in (("cap", CAP, "1555"), ("cool", COOL, "U")):
        own, other = [], []
        for i in range(3):
            d1, d2 = B.design(i, st, 1, cen), B.design(i, st, 2, cen)
            own.append(B.pass_parts(i, st, 1, cen, d1)["pass"]); other.append(B.pass_parts(i, st, 1, cen, d2)["pass"])
        print(f"    {lab}: width-1 pass on its own shard {fmt(own)} ms | on the width-2 shard {fmt(other)} ms")
    print("  128 tokens after a prefill (state changes inside the decode), shard fixed at the start against re-designed per state:")
    for i_lab, c in (("centre", cen),):
        fixed = run(c, B.TRAJ_HOT, 128, 0)
        # re-designed per state: run each state's share of tokens with that state's design
        moved = []
        for i in range(3):
            t = 0.0
            for st, n in fixed[i]["by_state"].items():
                best = min(B.pass_parts(i, st, k, c, B.design(i, st, k, c))["pass"] / B.tau(i, k, c) for k in (1, 2))
                t += best * n
            moved.append(1e3 / (t / 128 + fixed[i]["outside"]))
        print(f"    fixed {fmt([x['toks'] for x in fixed], 2)} | per state {fmt(moved, 2)}")

    print("\n== B9 head screen from the top 2 bits of the served Q6_K head, as the proposer in Ebony's N7 (no sidecar) ==")
    # two positions on the CPU at 1,555: vocab x 4096 weights at 54.4 G weights/s, x 1.625 (e 0.625); misses 0 of 1,680 (*host*): eps 0.002
    plane = [v * 4096 / 54.4e9 * 1e3 * 1.625 for v in (64000, 32000, 102400)]
    print("  plane screen ms per pass at 1,555, two positions:", fmt(plane), "(N7's rank-256 sketch: 2.0)")
    for lab, mk in (("N7, rank-256 int8 sketch, 1 % redone (memo-19)", lambda i: I.N7), ("N7 with the 2-bit plane screen, 0.2 % redone", lambda i: dict(head_shadow=(plane[i], 27.0, 0.002), cold=()))):
        out = []
        for traj in (COOL, T2150, CAP):
            r = [B.decode(i, dict(cen, **mk(i)), traj, 32, 2) for i in range(3)]; b0 = run(cen, traj)
            out.append(fmt([x["toks"] for x in r], 2) + " (" + fmt([x["metric"] - y["metric"] for x, y in zip(r, b0)]) + ")")
        print(f"  {lab:<66s} cool {out[0]} | 2,150 {out[1]} | cap {out[2]}")
    print("\n== stacks (32 tokens) ==")
    S1 = dict(cen); S1.update(TP); S1.update(head="lane", par_oth=0.3)                 # memo-19 S1 = B1 + B4 + N4
    S3 = dict(S1); S3.update(gbytes=0.778); S3.update(F)                               # memo-19 S3 = S1 + N3 + F
    R1 = dict(cen); R1.update(B7); R1.update(head="lane", par_attn=0.7, par_oth=0.3)   # row split: B7 + B4 + N4, no GPU attention, no F
    R1x = dict(cen); R1x.update(B7); R1x.update(lazy_head=True, head_x=0.73, par_attn=0.7, par_oth=0.3)   # head stays on the CPU
    R2 = dict(R1); R2.update(gbytes=0.778)
    R3 = dict(R2); R3.update(F)                                                        # with F there is nothing left for B7 to hide
    R1L = dict(R1); R1L.update(B7L)
    R1N = dict(R1); R1N.update(gmode="launch2")
    for lab, c, w in (("centre base", cen, 2), ("memo-19 S1 = B1 + B4 + N4 (needs GPU attention)", S1, 2), ("memo-19 S3 = S1 + N3 + F", S3, 2),
                      ("R1 = B7 + B4 + N4 (row split; no GPU attention, no F)", R1, 2), ("R1x = B7 + B2 + B3 + N4 (head on the CPU)", R1x, 2),
                      ("R1 with B7 at its low end", R1L, 2), ("R2 = R1 + N3", R2, 2), ("R3 = R2 + F", R3, 2), ("R1 without a two-column GPU kernel, adaptive width", R1N, 0)):
        print(f"  {lab}")
        for tn, traj in (("cool", COOL), ("2,150 at the first token", T2150), ("1,555 cap", CAP)):
            r = run(c, traj, 32, w)
            print(f"      {tn:<26s} {fmt([x['toks'] for x in r], 2)}   gap {fmt([x['metric'] - GOAL for x in r])}")

    print("  128 tokens, adaptive width: R1 cool / after a prefill; R2 cool / after a prefill")
    for cc in (R1, R2):
        print("     ", fmt([x['toks'] for x in run(cc, COOL, 128, 0)], 2), "|", fmt([x['toks'] for x in run(cc, B.TRAJ_HOT, 128, 0)], 2))
    print("  R1 / R2 with the shard fixed for the wrong state (cap decode on a cool shard; cool decode on a cap shard):")
    for lab, cc in (("R1", R1), ("R2", R2)):
        print(f"      {lab}: {fmt([x['toks'] for x in run(cc, CAP, design_state='U')], 2)} | {fmt([x['toks'] for x in run(cc, COOL, design_state='1555')], 2)}")
    print("\n== floors: the centre pass with one term removed (cool, steady; tok/s and ms per metric token saved) ==")
    base = [B.pass_parts(i, "U", 2, cen, B.design(i, "U", 2, cen)) for i in range(3)]
    out = [B.decode(i, cen, ((0, "U"),), 32, 2) for i in range(3)]
    for term in ("bus", "cpu_arith", "joins", "head", "attn", "other", "guess"):
        sv = [base[i][term] / B.tau(i, 2, cen) for i in range(3)]
        print(f"  {term:<10s} per pass {fmt([b[term] for b in base])}  per token {fmt(sv)}  tok/s without it {fmt([1e3 / (out[i]['metric'] - sv[i]) for i in range(3)], 2)}")
    for lab, fac in (("bus bytes x 0.91 (entropy of the nibbles, memo-18)", 0.91), ("bus bytes x 0.889 (no scales at all)", 0.889), ("bus bytes x 0.778 (3.5 bits on the whole body)", 0.778),
                     ("bus bytes x 0.5", 0.5)):
        sv = [base[i]["bus"] * (1 - fac) / B.tau(i, 2, cen) for i in range(3)]
        print(f"  {lab:<52s} tok/s {fmt([1e3 / (out[i]['metric'] - sv[i]) for i in range(3)], 2)}")
    allz = [sum(base[i][t] for t in ("cpu_arith", "joins", "head", "attn", "other", "guess")) / B.tau(i, 2, cen) for i in range(3)]
    print(f"  only the bus left (every other term of the pass zero)  tok/s {fmt([1e3 / (out[i]['metric'] - allz[i]) for i in range(3)], 2)}")
    need = [(out[i]["outside"], base[i]["bus"]) for i in range(3)]
    print(f"  tokens per pass that 12 needs with only the bus left  {fmt([b / (GOAL - o) for o, b in need], 2)}; measured {fmt(B.TAU2, 2)}")

if __name__ == "__main__":
    main()
