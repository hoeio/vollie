#!/usr/bin/env python3
"""memo-28 lane A (Bonnie): the best stack without the GPU strip kernel, at measured inputs (R69 to R85).
Loads memo-25's bonnie_z5_25.py UNCHANGED (-> memo-24 -> memo-23 -> memo-20 -> memo-19 -> memo-18). Every output is *estimated*.
Run: python3 -I -B bonnie_price28.py      Order Yi / Llama-2 / DeepSeek.
New here, nothing else:
  - CPU-only rows from memo-18's R81 terms: b1s as the measured cold ratio c on Q4_0 mat-vecs, H1 on the head, KV1 on Yi;
  - an event model of one layer for two splits the old model cannot express, because the engines read different bytes:
      "as"   rows of every group split, GPU part dense on masked inputs (upstream row kernel), CPU part K1 strips;
      "kind" whole tensors per engine: any tensor may go to the GPU dense, the rest is the CPU's (strips where the rule applies);
    K1 enters as its measured rate in GB/s of touched bytes (R72, R84 A2), not as kc. Joins, cold rule, bus sum, clock states
    and the decode loop are the old model's (B.stage_ms's formula, B.engines, B.decode)."""
import importlib.util, io, contextlib, os, itertools
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("z25", os.path.join(_h, "..", "memo-25-work", "bonnie_z5_25.py"))
Z = importlib.util.module_from_spec(_s); _s.loader.exec_module(Z)
M, P23, B, J = Z.M, Z.P23, Z.B, Z.J
P = B.P
f2 = lambda v: " / ".join(f"{x:.2f}" for x in v)
f1 = lambda v: " / ".join(f"{x:.1f}" for x in v)

# ---- measured inputs (*device* unless said) --------------------------------------------------------------------------
KEPT = (0.58, 0.60, 0.62)          # P1: column rule passes at 42 / 40 / 38 % skipped (*host*, tom-p1.md); k, v dense on the MHA subjects
C_B1S = 1.125                      # R85 final: b1s / no-sub on a cold mat-vec (two A78 + two A55; 1.130 on two A78 + X1 + A55)
C_BAND = (1.091, 1.158)            # R85 final: the neighbouring pairs
H_B1S = 0.819                      # R85 final: b1s / no-sub ns per block, hot, cpu 4 (A78 at 2,419)
H1 = 0.731                         # R81 M2: head time ratio with H1 at 1,555 (bit-identical, patch 0019)
KV1_YI = 0.422                     # R81 M3: attention ratio with KV1 on Yi (0.92 / 0.93 on the MHA subjects, with K1-lock stalls: not used)
K1_BODY_R72 = (122.53, 149.06, 140.66)   # R72 L4: K1 body ms on cpus 4-7, caps 1,555 to 1,785, k and v on the stock kernel
K1R = 16.6                         # GB/s of touched bytes: R84 A2 16.61 (2,419 / 2,841 MHz, beside the GPU); R72 16.2 / 17.3 / 17.1 (1,555 to 1,785, alone)
G_ALONE = 28.86                    # R84: GPU row kernel alone at 840 MHz (R83 28.8); the model's 24.5 is its share beside four CPU threads (R76)
HEAD_LANE = (0.215 / 32.03 * 1e3, 0.108 / 31.58 * 1e3, None)   # R84 C q6k2 share beside the CPU, thermal level 3: Yi, Llama-2; DeepSeek's share tripped the cap
COLD_GAP = 0.15                    # ms of GPU idle after which the next launch is cold (R76 G2: step between 0.1 and 0.2 ms)
SEL = M.SEL                        # 0.3 ms per token for the threshold compare (memo-23)
MEAS = dict(P23.cen, tok1=0.0)     # R76's joins as measured: launch 34 / 206 us, end-to-seen 111 us, slack 50 us; bus sum 45.2, GPU share 24.5
FJ = J.F                           # the persistent kernel, memo-19's constants; never measured (hung in R83, R84, R85)

def touched(d, idx=4.0): return (idx + 32 * d) / 36

# ---- 1. CPU only (memo-18's terms: R81 base arm at 1,555, no-sub) --------------------------------------------------------
def cpu_only(i, c=1.0, h1=False, kv1=False, tq=None, tok1=1.0):
    q = (P.TQ[i] if tq is None else tq) / c
    g = q + P.TH[i] * (H1 if h1 else 1.0) + P.FA[i] * (KV1_YI if kv1 and i == 0 else 1.0) + P.OTH[i]
    return 1e3 / (g * 33 / 32 + B.SPREAD[i] + tok1 * P.TOK1[i])
def k1_body(i, b1s_kv=True):
    """R72's K1 body with k, v (MHA subjects) moved from the stock kernel to b1s: stock -> no-sub 1 / 1.169 (R85 D6), -> b1s / c."""
    kv = 0.0 if i == 0 else 2 * 4096 * 4096 * B.BPW / 1e9 * B.LAYERS[i] / 26.0 * 1e3      # ms at ggml stock's 26 GB/s (R72)
    return K1_BODY_R72[i] - (kv * (1 - 1 / (1.169 * C_B1S)) if b1s_kv else 0.0)

# ---- 2. the event model -------------------------------------------------------------------------------------------------
def tensors(i):
    mb = lambda r, c: r * c * B.BPW / 1e6
    el = i == 0                                             # k, v under the column rule on Yi only
    return (("qkv", (("q", mb(B.D, B.D), True), ("k", mb(B.KVD[i], B.D), el), ("v", mb(B.KVD[i], B.D), el))),
            ("o", (("o", mb(B.D, B.D), True),)),
            ("gate|up", (("gate", mb(B.FF, B.D), True), ("up", mb(B.FF, B.D), True))),
            ("down", (("down", mb(B.D, B.FF), True),)))

def rates(i, st, c):
    """GPU dense rows; CPU dense rows (beside, alone); CPU strips in dense-equivalent MB/ms (beside, alone)."""
    P23.KA[0] = c.get("ka", 1.0); en = B.engines(i, st, 1, c); P23.KA[0] = 1.0
    f, gm, m = B.STATES[st]
    t = touched(c["d"][i], c.get("idx", 4.0))
    k1 = c.get("k1r", K1R) * (f / 2524.0) ** c.get("k1_exp", 0.0)          # flat in the clock at the centre (R72 against R84)
    grow = g = min(c.get("g_kind", c["gbus"]), c["Ag"] * gm / 840.0)
    # hypothetical GPU column forms (unbuilt), kg = (t_form / t_row) / keep on the eligible tensors, in dense-equivalent GB/s:
    if c.get("s2_kg"): g = min(c["gbus"] / t, c["Ag"] * gm / 840.0 / (c["s2_kg"] * c["d"][i]))     # S2 reads kept bytes only
    if c.get("m_kg"): g = min(grow, c["Ag"] * gm / 840.0 / (c["m_kg"] * c["d"][i]))               # M reads every byte: the bus share binds
    return dict(g=g, grow=grow, cb=en["cb"], ca=en["ca"], sb=min(en["rb"], k1) / t, sa=k1 / t)

def stage(Bg, work, r, c, cold):
    """one join. Bg MB on the GPU (dense); work = ((MB dense-equivalent, rate beside, rate alone), ...) for the CPU, in order.
    -> (ms, CPU idle before the join ends). With one kind of CPU work this is B.stage_ms (asserted in demo)."""
    if Bg <= 0: return sum(b / a for b, _, a in work), 0.0
    tg = Bg / r["g"]; t = 0.0
    for b, rb, ra in work:
        if t < tg:
            if b <= rb * (tg - t): t += b / rb; continue
            b -= rb * (tg - t); t = tg
        t += b / ra
    end = max(t, tg + c["Eg"])
    return (c["Lcold"] if cold else c["Lwarm"]) + c["launch_extra"] + c["H"] + end + c["slack"], end - t

def layer(i, r, c, asg):
    """asg: per group, the MB the GPU takes of the dense-only tensors and of the eligible ones. -> ms, with attention when c['ks']."""
    att = P.FA[i] * c["_cl"] / B.LAYERS[i]
    tot = 0.0; n = len(asg); idle_cpu = 0.0
    for j, (name, ts) in enumerate(tensors(i)):
        gd, ge = asg[j]; pg, pe = asg[j - 1]
        d = sum(b for _, b, e in ts if not e); e = sum(b for _, b, e in ts if e)
        cold = (pg + pe <= 0) or (name in c["cold"])
        if name == "o":                                     # attention sits before `o`; with KS part of it hides in the CPU's wait
            left = att - (min(att, idle_cpu) if c.get("ks") else 0.0)
            tot += left
            if c.get("ks"): cold = (pg + pe <= 0) or left > COLD_GAP
        ms, idle_cpu = stage(ge + gd * r["g"] / r.get("grow", r["g"]), (((e - ge), r["sb"], r["sa"]), ((d - gd), r["cb"], r["ca"])), r, c, cold)
        tot += ms
    return tot

def design(i, st, k, c):
    """static placement chosen in the design state. 'as': a GPU row share per group (dense-only tensors go to the GPU first);
    'kind': a set of whole tensors per group. Every on/off pattern is tried because a CPU-only group makes the next launch cold."""
    c = dict(c, _cl=1555.0 / B.STATES[st][0]); r = rates(i, st, c); ts = tensors(i)
    opts = []
    for name, tt in ts:
        d = sum(b for _, b, e in tt if not e); e = sum(b for _, b, e in tt if e)
        if c["mode"] == "kind":
            o = set()
            for pick in itertools.product((0, 1), repeat=len(tt)):
                o.add((sum(b for p, (_, b, el) in zip(pick, tt) if p and not el), sum(b for p, (_, b, el) in zip(pick, tt) if p and el)))
            opts.append(sorted(o))
        else:
            opts.append([(min(d, s / 100 * (d + e)), max(0.0, s / 100 * (d + e) - d)) for s in range(0, 91, 2)])
    best = None
    if c["mode"] == "kind":
        for asg in itertools.product(*opts):
            t = layer(i, r, c, asg)
            if best is None or t < best[0] - 1e-12: best = (t, asg)
    else:                                                   # coordinate descent from every on/off start (shares interact through cold flags)
        for mask in itertools.product((0, 1), repeat=4):
            asg = [opts[j][25] if mask[j] else opts[j][0] for j in range(4)]
            for _ in range(3):
                for j in range(4):
                    if mask[j]: asg[j] = min(opts[j][1:], key=lambda a: layer(i, r, c, asg[:j] + [a] + asg[j + 1:]))
            t = layer(i, r, c, asg)
            if best is None or t < best[0] - 1e-12: best = (t, tuple(asg))
    return best[1]

def pass_parts(i, st, k, c, dsg, hot=False):
    f = B.STATES[st][0]; cl = 1555.0 / f
    c = dict(c, _cl=cl); r = rates(i, st, c)
    body = B.LAYERS[i] * layer(i, r, c, dsg)                # attention is inside
    hl = c.get("head_lane", (None,) * 3)[i]
    head = (hl + c["Lcold"] if hl else P.couple(P.BH[i] / P.R_CPU * 1e3, P.KH[i] * cl) * H1) * c.get("head_x28", 1.0)
    other = P.OTH[i] * cl * c.get("oth_x", 1.0)
    return dict(body=body, head=head, other=other, attn=P.FA[i] * cl, **{"pass": body + head + other + c["per_token_launch"] + SEL})

def ev(c, trajs=None, n=32, subj=(0, 1, 2)):
    """tok/s and ms per metric token per subject through the old decode loop, for each trajectory."""
    keep = (B.pass_parts, B.design); B.pass_parts, B.design = pass_parts, design
    try:
        out = {}
        for tn, traj in (trajs or TR):
            r = {i: B.decode(i, c, traj, n, 1) for i in subj}
            out[tn] = ([r[i]["toks"] if i in r else 0.0 for i in range(3)], [r[i]["metric"] if i in r else 0.0 for i in range(3)])
    finally:
        B.pass_parts, B.design = keep
    return out

TR = (("2,150", J.T2150), ("1,555", J.CAP), ("1,420 / GPU 676", ((0, "1420/676"),)))
def X(mode, **kw):
    c = dict(MEAS, mode=mode, d=KEPT); c.update(kw); return c
def old(c, **kw):
    """a stack the old model can express (dense row split): tok/s per trajectory."""
    P23.SP[0] = None; P23.KA[0] = kw.get("ka", 1.0)
    out = {tn: ([B.decode(i, dict(c), traj, 32, 1)["toks"] for i in range(3)],) for tn, traj in TR}
    P23.KA[0] = 1.0
    return out
def line(label, o):
    print(f"  {label:<78s} " + " | ".join(f2(o[tn][0]) for tn, _ in TR))

def cross(i, mk, lo, hi, up=True, tn="2,150", n=10):
    """value of one input at which subject i reaches 12 in state tn (monotone; up: larger is faster). None if hi is not enough."""
    ok = lambda x: ev(mk(x), trajs=[t for t in TR if t[0] == tn], subj=(i,))[tn][1][i] <= B.GOAL
    a, b = (lo, hi) if up else (hi, lo)                     # a = bad end, b = good end
    if not ok(b): return None
    if ok(a): return a
    for _ in range(n):
        mid = (a + b) / 2
        a, b = (a, mid) if ok(mid) else (mid, b)
    return b

def demo():
    a = Z.z()["2,150"][0]; assert all(abs(x - y) < 0.006 for x, y in zip(a, (16.22, 12.26, 12.50))), a      # memo-25's reference
    a = Z.z(kg=3.162, d=KEPT)["2,150"][0]; assert all(abs(x - y) < 0.006 for x, y in zip(a, (12.99, 10.32, 10.17))), a   # R84's score
    for i in range(3): assert abs(cpu_only(i) - 1e3 / P.METRIC[i]) < 1e-6                                  # R81's base arm
    # the event stage equals the old join formula when the CPU has one kind of work
    c = MEAS
    for cold, sig in ((True, 0.45), (False, 0.55), (False, 0.2)):
        mine = stage(sig * 50.72, (((1 - sig) * 50.72, 20.7, 29.6),), dict(g=24.5), dict(c, launch_extra=0.0), cold)[0]
        assert abs(mine - B.stage_ms(50.72, 20.7, 29.6, 24.5, c, cold, 1, sig)) < 1e-9
    # the event model with dense CPU rows on every tensor reproduces the old model's dense lane within 0.1 tok/s
    dense = dict(MEAS, mode="as", d=(1.0,) * 3, k1r=1e9)   # d = 1 with a free K1 is not the same thing: use the dense rates instead
    keep = rates
    def dense_rates(i, st, c):
        r = keep(i, st, c); return dict(r, sb=r["cb"], sa=r["ca"])
    globals()["rates"] = dense_rates
    mine = ev(dense)["2,150"][0]
    globals()["rates"] = keep
    P23.SP[0] = None
    ref = [B.decode(i, dict(MEAS, head_x=H1), J.T2150, 32, 1)["toks"] for i in range(3)]
    assert all(abs(x - y) < 0.12 for x, y in zip(mine, ref)), (mine, ref)   # differs only by SEL (0.3 ms) and the share grid
    return mine, ref

def main():
    mine, ref = demo()
    print("All outputs *estimated*; inputs *device* unless said. tok/s Yi / Llama-2 / DeepSeek.")
    print(f"self-check, dense launched lane at 2,150: event model {f2(mine)} against the old model {f2(ref)}")

    print("\n== 1. CPU only, decode at the 1,555 cap after a CPU prefill (R80, R81 state); token-1 excess as R81 measured ==")
    row = lambda lab, v: print(f"  {lab:<78s} {f2(v)}")
    row("R81 base arm: no-sub (measured, *device*)", [cpu_only(i) for i in range(3)])
    row("+ H1 (head x 0.731, R81)", [cpu_only(i, h1=True) for i in range(3)])
    row(f"+ b1s on every Q4_0 mat-vec at c {C_B1S}", [cpu_only(i, C_B1S, True) for i in range(3)])
    row("   c at the low / high neighbouring pair (1.091 / 1.158)", [cpu_only(i, C_BAND[0], True) for i in range(3)] + [cpu_only(i, C_BAND[1], True) for i in range(3)])
    row(f"   c at the core limit 1 / h = {1 / H_B1S:.3f} (every byte free: not reachable)", [cpu_only(i, 1 / H_B1S, True) for i in range(3)])
    row("S1 = no-sub + b1s + H1 + KV1 on Yi (all bit-identical)", [cpu_only(i, C_B1S, True, True) for i in range(3)])
    row("S1 with the token-1 excess gone (R83 C arm P is a lane proxy, not this path)", [cpu_only(i, C_B1S, True, True, tok1=0.0) for i in range(3)])
    row("K1 column rule on the CPU (R72 body as measured) + H1", [cpu_only(i, 1.0, True, tq=K1_BODY_R72[i]) for i in range(3)])
    row("K1 column rule + b1s on k, v + H1 + KV1 on Yi", [cpu_only(i, 1.0, True, True, tq=k1_body(i)) for i in range(3)])
    print("   Q4_0 body ms at the cap: no-sub " + f1(P.TQ) + " | b1s " + f1([x / C_B1S for x in P.TQ]) + " | K1 (R72) " + f1(K1_BODY_R72)
          + " | K1 + b1s on k, v " + f1([k1_body(i) for i in range(3)]))
    need = [(B.GOAL - B.SPREAD[i] - P.TOK1[i]) * 32 / 33 - P.TH[i] * H1 - P.FA[i] * (KV1_YI if i == 0 else 1) - P.OTH[i] for i in range(3)]
    print("   12 on S1's other terms leaves the Q4_0 body " + f1(need) + " ms; reading its bytes once at 29.9 GB/s (R69, R72) takes "
          + f1([P.BQ[i] / P.R_CPU * 1e3 for i in range(3)]) + " ms: no c reaches 12")

    print("\n== 2. GPU row kernel + CPU, no GPU strip kernel; PD start (token-1 excess 0); columns 2,150 | 1,555 held | 1,420 with GPU 676 ==")
    stacks = (
        ("L0  dense rows on both engines, measured joins, head CPU + H1", "old", dict(MEAS, head_x=H1), {}),
        ("L0b L0 + b1s on the CPU rows (arithmetic x 1 / 0.819)", "old", dict(MEAS, head_x=H1), dict(ka=1 / H_B1S)),
        ("KD  by kind: whole tensors, GPU dense, CPU strips", "ev", X("kind"), {}),
        ("KD + KS (attention in the CPU's wait; o warm when the gap is under 0.15 ms)", "ev", X("kind", ks=True), {}),
        ("AS  rows split: GPU dense on masked inputs, CPU strips", "ev", X("as"), {}),
        ("AS + KS", "ev", X("as", ks=True), {}),
        ("AS + KS + E6 strip scales on the CPU, K1 rate per touched byte unchanged", "ev", X("as", ks=True, idx=2.75), {}),
        ("AS + KS + B7 (memo-20's join, never measured)", "ev", X("as", ks=True, **J.B7), {}),
        ("L0 + F", "old", dict(MEAS, head_x=H1, **FJ), {}),
        ("KD + KS + F", "ev", X("kind", ks=True, **FJ, cold=()), {}),
        ("AS + KS + F", "ev", X("as", ks=True, **FJ, cold=()), {}),
        ("AS + KS + F + E6 strip scales", "ev", X("as", ks=True, idx=2.75, **FJ, cold=()), {}),
    )
    res = {}
    for lab, how, c, kw in stacks:
        res[lab[:3].strip()] = o = old(c, **kw) if how == "old" else ev(c); line(lab, o)
    print("   hypothetical GPU column forms of lane B, UNBUILT (CPU strips, KS, head CPU + H1; kg = (t_form / t_row) / keep):")
    for lab, kw in (("S2 kg 1.5, reads kept bytes only", dict(s2_kg=1.5)), ("M  kg 1.4, masked row kernel, reads every byte, GPU bus share 24.5 (R76)", dict(m_kg=1.4)),
                    ("M  kg 1.4, GPU bus share 28.6 (bus sum 45.2 less K1's 16.6; not measured)", dict(m_kg=1.4, g_kind=28.6, Ag=30.1))):
        line("   " + lab + ", no F", ev(X("as", ks=True, **kw)))
        line("   " + lab + ", + F", ev(X("as", ks=True, **kw, **FJ, cold=())))
    print("   for scale: Z5 with the GPU strip kernel at R84's kg 3.162, 2,150: " + f2(Z.z(kg=3.162, d=KEPT)["2,150"][0]) + " (needs F and B4)")
    best = X("as", ks=True); bestF = X("as", ks=True, **FJ, cold=())
    print("\n   AS + KS, sensitivities (2,150 | 1,555 | 1,420 / 676):")
    line("GPU rows at 28.6 beside K1 (the bus sum 45.2 less K1's 16.6; not measured)", ev(dict(best, g_kind=28.6)))
    line("K1 rate follows the clock (16.6 at 2,419; R72 says it does not)", ev(dict(best, k1_exp=1.0)))
    line("K1 at 14.0 / 20.0 GB/s", {tn: (ev(dict(best, k1r=14.0))[tn][0] + ev(dict(best, k1r=20.0))[tn][0],) for tn, _ in TR})
    line("head on the lane where q6k2 ran (Yi share, Llama-2; R84 C, thermal level 3)", ev(dict(best, head_lane=HEAD_LANE)))
    line("DeepSeek's head by two q6k2 dispatches at 32 GB/s (unpriced route, a scenario)", ev(dict(best, head_lane=HEAD_LANE[:2] + (0.344 / 32.0 * 1e3,))))
    line("token-1 excess x 1.0 (no PD)", ev(dict(best, tok1=1.0)))
    line("every launch cold (206 us)", ev(dict(best, Lwarm=0.206)))
    print("\n   where a pass goes, AS + KS at 2,150 and AS + KS + F, ms:")
    for lab, c in (("AS + KS", best), ("AS + KS + F", bestF)):
        for i in range(3):
            dsg = design(i, "2150", 1, c); p = pass_parts(i, "2150", 1, c, dsg); r = rates(i, "2150", c)
            tot = [sum(b for _, b, _e in tt) for _, tt in tensors(i)]
            print(f"   {lab:<12s} {B.M[i]:9s} body with joins and attention {p['body']:5.1f}, head {p['head']:4.1f}, other {p['other']:3.1f}, pass {p['pass']:5.1f}"
                  f" | GPU share per group " + " ".join(f"{(a + b) / t:.2f}" for (a, b), t in zip(dsg, tot))
                  + f" | GB/s: GPU {r['g']:.1f}, strips dense-equivalent {r['sb']:.1f}, CPU dense {r['cb']:.1f}")

    print("\n== 3. lines for 12: one input moved, the others as measured (bisection); 'none' = not inside the range tried ==")
    lines = (("K1 rate, GB/s of touched bytes (16.6)", lambda c: (lambda x: dict(c, k1r=x)), 16.6, 80.0, True),
             ("GPU row rate beside the CPU, GB/s (24.5; alone 28.86)", lambda c: (lambda x: dict(c, g_kind=x, Ag=max(c["Ag"], x))), 24.5, 80.0, True),
             ("both engines x (bus and arithmetic scaled together; 1.0)", lambda c: (lambda x: dict(c, k1r=16.6 * x, g_kind=24.5 * x, Ag=30.1 * x)), 1.0, 3.0, True),
             ("kept share of columns (0.58 / 0.60 / 0.62)", lambda c: (lambda x: dict(c, d=(x,) * 3)), 0.05, 0.62, False),
             ("join overhead x (launch, end-to-seen, slack; 1.0)", lambda c: (lambda x: dict(c, Lwarm=c["Lwarm"] * x, Lcold=c["Lcold"] * x, Eg=c["Eg"] * x, slack=c["slack"] * x, H=c["H"] * x)), 0.0, 1.0, False))
    for lab, c in (("AS + KS (no F)", best), ("AS + KS + F", bestF)):
        for tn in ("2,150", "1,555"):
            print(f"  {lab}, state {tn}: now {f2(ev(c)[tn][0])}")
            for name, mk, lo, hi, up in lines:
                v = [cross(i, mk(c), lo, hi, up, tn) for i in range(3)]
                print(f"     {name:<62s} " + " / ".join("none" if x is None else "met" if x == lo and up or x == hi and not up else f"{x:.2f}" for x in v))

    print("\n== 4. what a 10 % better input is worth, tok/s at 2,150 (AS + KS, no F | AS + KS + F) and CPU only at 1,555 ==")
    for lab, kw in (("K1 rate + 10 %", dict(k1r=K1R * 1.1)), ("GPU row rate + 10 %", dict(g_kind=24.5 * 1.1, Ag=33.11)),
                    ("kept share x 0.9 (deeper skip; quality not checked)", dict(d=tuple(x * 0.9 for x in KEPT))),
                    ("join overhead x 0.9", "join"), ("head x 0.9", dict(head_x28=0.9)), ("other ops x 0.9", dict(oth_x=0.9))):
        out = []
        for c in (best, bestF):
            c2 = dict(c, **({k: c[k] * 0.9 for k in ("Lwarm", "Lcold", "Eg", "slack", "H")} if kw == "join" else kw))
            out.append([a - b for a, b in zip(ev(c2)["2,150"][0], ev(c)["2,150"][0])])
        print(f"  {lab:<52s} " + " | ".join(" / ".join(f"{x:+.2f}" for x in v) for v in out))
    s1 = [cpu_only(i, C_B1S, True, True) for i in range(3)]
    print("  CPU only (S1): c + 10 % " + " / ".join(f"{cpu_only(i, C_B1S * 1.1, True, True) - s1[i]:+.2f}" for i in range(3))
          + " | clock 1,555 -> 1,785 on the arithmetic share only (bus fixed): not priced, R80 saw 0.87 -> 0.89 op ratios")

if __name__ == "__main__":
    main()
