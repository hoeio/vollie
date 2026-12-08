#!/usr/bin/env python3
"""memo-19 step 2 (Bonnie): every invention priced as a change to the base model of bonnie_base19.py.
Every output is *estimated*. Run: python3 -I -B bonnie_inv19.py      Order: Yi / Llama-2 / DeepSeek.
Columns: 32-token metric tok/s from a 1,555 start and from a cool start; delta = ms per metric token against the base."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("b19", os.path.join(_h, "bonnie_base19.py"))
B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)
fmt, GOAL = B.fmt, B.GOAL
CAP = ((0, "1555"),)

def run(c, traj, n=32, width=2):
    return [B.decode(i, c, traj, n, width) for i in range(3)]

def price(label, base, **kw):
    c = dict(base); c.update(kw)
    out = []
    for traj in (CAP, B.TRAJ_COOL):
        b = run(base, traj); r = run(c, traj)
        out.append((fmt([x["toks"] for x in r], 2), fmt([x["metric"] - y["metric"] for x, y in zip(r, b)])))
    print(f"  {label:<78s} cap {out[0][0]} ({out[0][1]}) | cool {out[1][0]} ({out[1][1]})")
    return c

# shorthand for the pieces
N1 = dict(gmode="kernel", Ag2=2 * 28.0 / 1.45)             # Ebony N1 centre: G 28, second column 0.45 -> 19.3 GB/s for two positions
N1_LO = dict(gmode="kernel", Ag2=2 * 28.0 / 1.60)          # eg 0.60 -> 17.5
N1_HI = dict(gmode="kernel", Ag2=2 * 28.0 / 1.35)          # eg 0.35 -> 20.7
F = dict(Lwarm=0.0047, Lcold=0.0047, Eg=0.0, slack=0.0, per_token_launch=0.3)
TP = dict(tp=True, cold=(), attn_lane=True, launch_extra=0.042)
#   function split: two joins per layer, attention on both engines; a block is about 5 (attention) or 3 (FFN) GPU kernels
#   queued behind one flush: 14 us of enqueue per further kernel (*device*, R76 x4sg launch_us), 42 us per join on average
GATE = ((0.258, 0.795), (0.376, 0.839), (0.32, 0.82))      # share of passes where head and store agree, head top-1 there
#   (*host*, memo-11 exotic, Yi and Llama-2; DeepSeek has no head: the middle of the two, *estimated*)
N7 = dict(head_shadow=(2.0, 27.0, 0.01), cold=())
#   Ebony N7: sketch 2 ms, GPU Q6_K at 27 GB/s; her claim that the head chunks keep the launch after attention warm is taken;
#   1 % of passes redone = the top-256 rescoring of memo-17's rank-256 screen (0.994 / 0.999 / 0.990 exact, *host*), not her top 16

def main():
    B.demo()
    print("All outputs *estimated*. tok/s Yi / Llama-2 / DeepSeek, 32 tokens; (delta ms per metric token against the row's base).")
    for bn, base in (("LOW base (upstream kernel twice, every launch cold)", B.LOW), ("CENTRE base (two-column kernel at 20.15 GB/s)", B.CEN)):
        print(f"\n== on the {bn} ==")
        price("base", base)
        w1 = [[B.decode(i, base, t, 32, 1)["toks"] for i in range(3)] for t in (CAP, B.TRAJ_COOL)]
        print(f"  {'(width 1 in the same base)':<78s} cap {fmt(w1[0], 2)} | cool {fmt(w1[1], 2)}")
        print("  -- Ebony's")
        price("N1 shared-unpack integer two-column kernel, eg 0.45 (19.3 GB/s)", base, **N1)
        price("N1 at eg 0.60 (17.5 GB/s)", base, **N1_LO)
        price("N1 at eg 0.35 (20.7 GB/s)", base, **N1_HI)
        price("N3 GPU shard at 3.5 bpw (bytes x 0.778)", base, gbytes=0.778)
        price("N3 with a GPU kernel that is byte-bound at one position (Ag 40)", base, gbytes=0.778, Ag=40.0)
        price("N4 serial phase: attention x 0.7, other x 0.3 for the second position", base, par_attn=0.7, par_oth=0.3)
        price("N4 as she prices it (0.3 for both)", base, par_attn=0.3, par_oth=0.3)
        price("N5 gated width (agreement gate: q 0.26 / 0.38 / 0.32, a 0.80 / 0.84 / 0.82)", base, gate=GATE)
        price("N7 head in the GPU's shadow (sketch 2 ms, Q6_K GPU 27 GB/s, 1 % redo, warm launch)", base, **N7)
        price("N7 with the Q6_K GPU kernel at 15 GB/s and 2 % redo, launch after attention cold", base, head_shadow=(2.0, 15.0, 0.02))
        price("N7 as written (top 16 rescored: 11 / 5 / 15 % of passes redone, *host* memo-17)", base, head_shadow=(2.0, 27.0, 0.10), cold=())
        price("N6 Hexagon third reader (+4.7 GB/s of bus)", base, extra_bus=4.7)
        print("  -- Bonnie's")
        price("B1 function split (heads, neurons): 2 joins per layer, attention on both", base, **TP)
        price("B1a function split of the FFN only (neurons): 3 groups per layer", base, tp="ffn", launch_extra=0.02)
        price("B1 with attention left on the CPU (GPU attention kernel not used)", base, tp=True, cold=("ffn block",))
        price("B2 lazy second head (exact)", base, lazy_head=True)
        price("B3 H1 head kernel (x 0.73, *device* R81)", base, head_x=0.73)
        price("B2 + B3", base, lazy_head=True, head_x=0.73)
        price("B4 head at the lane's rate (upstream Q6_K GPU gemv)", base, head="lane")
        price("B5 acceptance +0.10 / +0.20 / to Ghidorah's 0.72 (published, Vicuna-7B)", base, tau_add=0.10)
        price("   +0.20", base, tau_add=0.20)
        c72 = dict(base);
        r = []
        for traj in (CAP, B.TRAJ_COOL):
            old = B.TAU2; B.TAU2 = (1.72, 1.72, 1.72); r.append(fmt([x["toks"] for x in run(base, traj)], 2)); B.TAU2 = old
        print(f"  {'   tokens per pass 1.72 on all three':<78s} cap {r[0]} | cool {r[1]}")
        price("B6 heavier guesser run before the pass: +8 ms serial, acceptance +0.20", base, tau_add=0.20, per_token_launch=8.0)
        price("   the same at +0.10 / +0.30", base, tau_add=0.10, per_token_launch=8.0)
        price("   ", base, tau_add=0.30, per_token_launch=8.0)
        price("persistent kernel F", base, **F)
        price("B1 + F", base, **TP, **F)

    print("\n== stacks on the CENTRE base (each row adds to the one above) ==")
    c = B.CEN
    rows = (("base", {}),
            ("+ B1 function split", TP),
            ("+ B2 + B3 lazy head, H1 (exact)", dict(lazy_head=True, head_x=0.73)),
            ("+ N4 (attention 0.7, other 0.3)", dict(par_attn=0.7, par_oth=0.3)),
            ("+ N3 GPU shard at 3.5 bpw", dict(gbytes=0.778)),
            ("+ F", F),
            ("+ acceptance +0.10", dict(tau_add=0.10)))
    acc = dict(c)
    for lab, kw in rows:
        acc.update(kw)
        res = [run(acc, t) for t in (CAP, B.TRAJ_COOL)]
        print(f"  {lab:<40s} cap {fmt([x['toks'] for x in res[0]], 2)} (gap {fmt([x['metric'] - GOAL for x in res[0]])})"
              f" | cool {fmt([x['toks'] for x in res[1]], 2)} (gap {fmt([x['metric'] - GOAL for x in res[1]])})")
    print("\n== the same stack on the LOW base's GPU (no two-column kernel: second launch), without F ==")
    acc = dict(B.CEN); acc.update(gmode="launch2")
    for lab, kw in rows[:-2]:
        acc.update(kw)
        res = [[B.decode(i, acc, t, 32, 0) for i in range(3)] for t in (CAP, B.TRAJ_COOL)]
        print(f"  {lab:<40s} cap {fmt([x['toks'] for x in res[0]], 2)} | cool {fmt([x['toks'] for x in res[1]], 2)}   (adaptive width)")


def extra():
    print("\n== alternatives for the head inside the stack (centre + B1 + N4; cool / cap) ==")
    base = dict(B.CEN); base.update(TP); base.update(par_attn=0.7, par_oth=0.3)
    for lab, kw in (("head on the CPU, two positions (base)", {}), ("B2 + B3", dict(lazy_head=True, head_x=0.73)), ("B4 head at the lane's rate", dict(head="lane")),
                    ("N7 head in the shadow", N7)):
        c = dict(base); c.update(kw)
        res = [run(c, t) for t in (CAP, B.TRAJ_COOL)]
        print(f"  {lab:<40s} cap {fmt([x['toks'] for x in res[0]], 2)} | cool {fmt([x['toks'] for x in res[1]], 2)}")
    print("\n== N5 by clock state on the full exact stack (centre + B1 + B2 + B3 + N4) ==")
    base.update(lazy_head=True, head_x=0.73)
    g = dict(base); g.update(gate=GATE)
    for lab, t in (("cap", CAP), ("cool", B.TRAJ_COOL)):
        print(f"  {lab}: always width 2 {fmt([x['toks'] for x in run(base, t)], 2)} | gated {fmt([x['toks'] for x in run(g, t)], 2)}"
              f" | width 1 {fmt([x['toks'] for x in run(base, t, width=1)], 2)}")
    print("\n== 128 tokens, the exact stack and the full stack, cool start ==")
    full = dict(base); full.update(gbytes=0.778); full.update(F)
    for lab, c in (("exact stack", base), ("+ N3 + F", full)):
        print(f"  {lab}: {fmt([x['toks'] for x in run(c, B.TRAJ_COOL, 128, 0)], 2)}; after a prefill {fmt([x['toks'] for x in run(c, B.TRAJ_HOT, 128, 0)], 2)}")


def review():
    print("\n== review cells ==")
    c = B.CEN
    print("  centre, 32 tokens, by the state the decode runs in (steady; no ramp):")
    for st in ("U", "2150", "1785", "1555", "1420/676"):
        r = run(c, ((0, st),)); w1 = run(c, ((0, st),), width=1)
        print(f"    {st:9s} width 2 {fmt([x['toks'] for x in r], 2)} (gap {fmt([x['metric'] - GOAL for x in r])}) | width 1 {fmt([x['toks'] for x in w1], 2)}")
    print("  N2 as a run: batched prefill (CPU, e 0.625) then decode; decode state by when the first step fell:")
    for lab, traj in (("no step before the decode ends (R76 lane clock from a passed gate)", B.TRAJ_COOL),
                      ("2,150 already at the first decode token (memo-16: median first step 8.5 s into four-thread load)", ((0, "2150"), (8.0, "1785"))),
                      ("1,785 at the first decode token", ((0, "1785"), (8.0, "1555")))):
        print(f"    {lab}: centre {fmt([x['toks'] for x in run(c, traj)], 2)}")
    pre = [(P_KQ * 0.616 * 0.625 + (B.P.FA[i] + B.P.OTH[i]) * 0.616) * n / 1e3 for i, (P_KQ, n) in enumerate(zip(B.P.KQ, (156, 186, 156)))]
    print(f"    prefill seconds, CPU alone, uncapped, e 0.625, attention and other kept: {fmt(pre)} (device today 19.7 / 28.2 / 21.6)")
    print("  two routes through the idle engine time (cool; cap):")
    ebo = dict(c); ebo.update(N7); ebo.update(par_attn=0.7, par_oth=0.3)
    bon = dict(c); bon.update(TP); bon.update(head="lane", par_attn=0.7, par_oth=0.3)
    both = dict(bon); both.update(head="cpu"); both.update(N7)
    for lab, cc in (("Ebony: N7 + N4 on the row split", ebo), ("Bonnie: B1 + B4 + N4", bon), ("B1 + N7 + N4 (the shadow is smaller: attention is on both)", both)):
        for extra_lab, kw in (("", {}), (" + N3", dict(gbytes=0.778)), (" + N3 + F", dict(gbytes=0.778, **F))):
            c2 = dict(cc); c2.update(kw)
            res = [run(c2, t) for t in (B.TRAJ_COOL, CAP)]
            print(f"    {lab + extra_lab:<62s} cool {fmt([x['toks'] for x in res[0]], 2)} (gap {fmt([x['metric'] - GOAL for x in res[0]])}) | cap {fmt([x['toks'] for x in res[1]], 2)}")
    print("  N7 by sketch quality (centre, cool, launch after attention warm): redo share of passes (top-16 misses 11 / 5 / 15 %, *host* memo-17):")
    for eps in (0.005, 0.01, 0.05, 0.11, 0.15):
        c2 = dict(c); c2.update(head_shadow=(2.0, 27.0, eps), cold=())
        print(f"    eps {eps}: {fmt([x['toks'] for x in run(c2, B.TRAJ_COOL)], 2)}")
    print("  B6 draft layer before the pass (serial ms, acceptance gain), on centre + B1 + B4 + N4, cool:")
    for ms, da in ((4.5, 0.10), (4.5, 0.20), (4.5, 0.30), (8.0, 0.20), (8.0, 0.30)):
        c2 = dict(bon); c2.update(per_token_launch=ms, tau_add=da)
        print(f"    +{ms} ms, +{da}: {fmt([x['toks'] for x in run(c2, B.TRAJ_COOL)], 2)}")


def final():
    """the stacks the joint memo quotes. With B1 the attention is already on both engines, so N4 counts only for the small
    operations there (par_oth 0.3); on the row split N4 is Ebony's (attention 0.7, other 0.3)."""
    print("\n== stacks for the memo (32 tokens; tok/s and gap ms) ==")
    c = B.CEN
    S1 = dict(c); S1.update(TP); S1.update(head="lane", par_oth=0.3)                       # B1 + B4 + N4 (small operations)
    S1x = dict(c); S1x.update(TP); S1x.update(lazy_head=True, head_x=0.73, par_oth=0.3)    # the same with the head on the CPU (B2 + B3)
    E1 = dict(c); E1.update(N7); E1.update(par_attn=0.7, par_oth=0.3)                      # Ebony: N7 + N4 on the row split
    S2 = dict(S1); S2.update(gbytes=0.778)
    S3 = dict(S2); S3.update(F)
    S4 = dict(S3); S4.update(tau_add=0.20, per_token_launch=0.3 + 6.0)                     # + a draft layer: 6 ms before the pass, +0.20
    LOWG = dict(S1); LOWG.update(gmode="launch2")
    trajs = (("cool", B.TRAJ_COOL), ("2,150 at the first token", ((0, "2150"), (8.0, "1785"))), ("1,785 at the first token", ((0, "1785"), (8.0, "1555"))), ("1,555 cap", CAP))
    for lab, cc, w in (("centre base", c, 2), ("E1 = centre + N7 + N4 (Ebony's route)", E1, 2), ("S1x = centre + B1 + B2 + B3 + N4", S1x, 2),
                       ("S1 = centre + B1 + B4 + N4", S1, 2), ("S2 = S1 + N3", S2, 2), ("S3 = S2 + F", S3, 2), ("S4 = S3 + draft layer (+6 ms, +0.20)", S4, 2),
                       ("S1 without a two-column GPU kernel (second launch), adaptive width", LOWG, 0)):
        print(f"  {lab}")
        for tn, traj in trajs:
            r = run(cc, traj, 32, w)
            print(f"      {tn:<26s} {fmt([x['toks'] for x in r], 2)}   gap {fmt([x['metric'] - GOAL for x in r])}")
    print("  128 tokens, adaptive width: S1 cool / after a prefill; S3 cool / after a prefill")
    for cc in (S1, S3):
        print("     ", fmt([x['toks'] for x in run(cc, B.TRAJ_COOL, 128, 0)], 2), "|", fmt([x['toks'] for x in run(cc, B.TRAJ_HOT, 128, 0)], 2))
    print("  acceptance that 12 needs on S1 and S3, cool (measured per pass 0.326 / 0.448 / 0.385):")
    for lab, cc in (("S1", S1), ("S3", S3)):
        need = []
        for i in range(3):
            lo, hi = -0.3, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2; c2 = dict(cc); c2.update(tau_add=mid - (B.TAU2[i] - 1))
                lo, hi = (mid, hi) if B.decode(i, c2, B.TRAJ_COOL, 32, 2)["metric"] > GOAL else (lo, mid)
            need.append(hi)
        print(f"      {lab}: {fmt(need, 2)}")

if __name__ == "__main__":
    main(); extra(); review(); final()
