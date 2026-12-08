#!/usr/bin/env python3
"""memo-19 base model (Bonnie): the whole-SoC lane + width-2 lookahead, time-resolved.
Every output is *estimated*. Inputs are *device* (R74, R75, R76, R80, R81) or *host* (head tau) as marked.
Run: python3 -I -B bonnie_base19.py            Order everywhere: Yi / Llama-2 / DeepSeek.
It loads memo-18's bonnie_price18.py unchanged and asserts that it reproduces memo-18's band and two R76 cells."""
import importlib.util, os, sys
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p18", os.path.join(_h, "..", "memo-18-work", "bonnie_price18.py"))
P = importlib.util.module_from_spec(_s); _s.loader.exec_module(P)

M = P.M
GOAL = P.GOAL
LAYERS = (32, 32, 30)
D, FF, KVD, BPW = 4096, 11008, (512, 4096, 4096), 0.5625        # Q4_0: 18 bytes per 32 weights
TAU2 = (1.326, 1.448, 1.385)        # tokens per pass at width 2, trained head (*host*, tom-head.md; DeepSeek *estimated*)
TOP1 = (0.379, 0.497, 0.438)        # head top-1 (*host*; DeepSeek *estimated*)
GUESS_MS = 2.6                      # one head evaluation, ms at 1,555 (memo-18)
SPREAD = tuple(P.REST[i] - P.GRAPH[i] / 32 for i in range(3))    # token-time spread above the median, ms per metric token

def stages(i, tp=False):
    """Q4_0 mat-vec groups of one layer that share an input, MB (1e6 bytes).
    tp = split by function (heads and FFN neurons, each engine runs its part of a block end to end): two joins per layer."""
    mb = lambda rows, cols: rows * cols * BPW / 1e6
    g = (("qkv", mb(D, D) + 2 * mb(KVD[i], D)), ("o", mb(D, D)), ("gate|up", 2 * mb(FF, D)), ("down", mb(D, FF)))
    if tp == "ffn":                                # neurons only: gate|up, GLU and down fused per engine; attention as in the base
        return (g[0], g[1], ("ffn block", g[2][1] + g[3][1]))
    return (("attn block", g[0][1] + g[1][1]), ("ffn block", g[2][1] + g[3][1])) if tp else g

# --- phone states. f = effective MHz of the four big cores, gpu = GPU max MHz, m = CPU bus share divisor beside the GPU
# m from R76 x4sh (*device*): ms per matrix against the cool arms 1.448: first second 1.610, onset stretch 1.606-1.664,
# 2,150: 1.513-1.576, 1,785: 1.511-1.558, 1,420 with GPU 676: 1.617.  "1555" has no lane arm: interpolated.
STATES = {
    "ramp":     ((3 * 2419 + 2841) / 4, 840, 1.11),
    "U":        ((3 * 2419 + 2841) / 4, 840, 1.00),
    "B":        ((3 * 2419 + 2841) / 4, 840, 1.12),      # the slow stretch before the first cap
    "2150":     ((3 * 2227 + 2150) / 4, 840, 1.06),
    "1785":     ((3 * 1881 + 1785) / 4, 840, 1.05),
    "1555":     (1555.0, 840, 1.06),
    "1420/676": (1420.0, 676, 1.11),
    "1420/491": (1420.0, 491, 1.11),
}
# trajectories: (seconds since the decode began at lane power, state)
TRAJ_COOL = ((0, "ramp"), (1.2, "U"), (11.2, "B"), (14.0, "2150"), (24.0, "1785"), (34.0, "1420/676"), (44.0, "1420/491"))
#   R76 x4sh from a passed gate (*device*): slow stretch from 11.2 s, caps at 14.0 / 24.0 / 34.0 s; GPU 491 from R75 x4s (43-48 s)
TRAJ_HOT = ((0, "1555"), (10.0, "1420/676"), (20.0, "1420/491"))
#   after a four-thread CPU prefill of 19.7 / 28.2 / 21.6 s the decode starts at 1,555 (*device*, R80, R81); the later steps are
#   *estimated* with R76's 10 s rungs. No lane decode exists.
HOT_M = {"B": 2.0, "1555": 1.4, "1420/676": 1.2, "1420/491": 1.6}
#   hot end: R75 x4s states B (x 2.0), C (x 1.2), D (x 1.6) of the CPU rate beside the GPU (*device* lines); 1,555 has no arm: 1.4 is a guess

# --- configurations of the base (memo-18 paradigm 1) -------------------------------------------------------------------
def cfg(**kw):
    c = dict(S=45.2, gbus=24.5, Ag=30.1, gmode="launch2", Ag2=None,      # GB/s; Ag = one-column GPU arithmetic at 840 MHz
             Lwarm=0.034, Lcold=0.206, Eg=0.111, H=0.0133, slack=0.05,   # ms; R76 x4sg lf_us, wait - dev; R75 H1 write
             cold=("o",), per_token_launch=0.0,
             alpha=0.17, e=0.625, eh=0.8, head="cpu", tok1=0.5,
             # knobs for the inventions (memo-19 step 2); the defaults are the base
             tp=False, attn_lane=False, par_attn=1.0, par_oth=1.0, gbytes=1.0, head_x=1.0, lazy_head=False,
             tau_add=0.0, gate=None, extra_bus=0.0, head_shadow=None, launch_extra=0.0)
    c.update(kw); return c
LOW = cfg(S=41.3, gbus=21.5, alpha=0.32, slack=0.08, cold=("qkv", "o", "gate|up", "down"), tok1=1.0)
CEN = cfg(gmode="kernel", Ag2=40.3)                               # a two-column GPU kernel at 20.15 GB/s of weights
TOP = cfg(S=46.5, gbus=26.0, gmode="kernel", Ag2=40.3, Lwarm=0.0047, Lcold=0.0047, Eg=0.0, slack=0.0, cold=(),
          per_token_launch=0.3, alpha=0.0, head="lane", tok1=0.0)
CONFIGS = (("low", LOW), ("centre", CEN), ("top", TOP))

def cpu_arith(i, f, k, e):
    """CPU arithmetic rate in GB/s of weight bytes: plain no-sub rows, k positions in one read (KQ is memo-18's fit)."""
    return P.BQ[i] / P.KQ[i] * 1e3 * f / 1555.0 / (1 + e * (k - 1))

def inv_couple(bus, arith, alpha):
    return 1.0 / (max(1 / bus, 1 / arith) + alpha * min(1 / bus, 1 / arith))

def engines(i, st, k, c, hot=False):
    """rates in GB/s of weight bytes: CPU while the GPU kernel runs, CPU alone, GPU; plus the CPU's bus share and arithmetic."""
    f, gm, m = STATES[st]
    if hot: m = HOT_M.get(st, m)
    a1 = c["Ag"] * gm / 840.0
    gb = c["gbytes"]                               # bytes of the GPU shard per Q4_0 byte (1 = stock rows)
    if k == 1:
        g = min(c["gbus"] / gb, a1); traffic = g * gb
    elif c["gmode"] == "launch2":                  # the upstream kernel launched once per position: the shard is read k times
        run = min(c["gbus"] / gb, a1); traffic = run * gb; g = run / k
    else:                                          # a k-column kernel that reads once
        g = min(c["gbus"] / gb, c["Ag2"] * gm / 840.0 / k); traffic = g * gb
    S = min(c["S"], 43.8) if gm == 676 else min(c["S"], 33.0) if gm == 491 else c["S"]     # DDR vote follows the GPU level
    S += c["extra_bus"]
    rb = max(1.0, min(P.R_CPU, S - traffic)) / m
    A = cpu_arith(i, f, k, c["e"])
    return dict(cb=inv_couple(rb, A, c["alpha"]), ca=inv_couple(P.R_CPU / m, A, c["alpha"]), g=g, rb=rb, A=A, traffic=traffic, S=S)

def stage_ms(B, cb, ca, g, c, cold, k, sigma):
    """one join: B MB split at GPU share sigma. The launch and flush are serial (lead thread); the CPU reads at cb while the
    GPU kernel runs and at ca after it; the GPU's end is seen Eg later. Checked against R76 cells in demo()."""
    if sigma <= 0.0:
        return B / ca
    L = (c["Lcold"] if cold else c["Lwarm"]) + (0.014 * (k - 1) if c["gmode"] == "launch2" else 0.0) + c["launch_extra"]
    tg = sigma * B / g
    bc = (1 - sigma) * B
    tc = bc / cb if bc <= cb * tg else tg + (bc - cb * tg) / ca
    return L + c["H"] + max(tc, tg + c["Eg"]) + c["slack"]

def cold_flags(c, names, sig):
    """a launch is cold when the GPU sat idle before it: after attention (the groups named in c["cold"]) and after a
    group the CPU ran alone (Ebony's review of the first draft: the launch after a CPU-only `o` is cold too)."""
    return [(n in c["cold"]) or sig[names[j - 1]] <= 0.0 for j, n in enumerate(names)]

def body_ms(i, en, c, k, sig):
    st = stages(i, c["tp"]); names = [n for n, _ in st]
    cold = cold_flags(c, names, sig)
    return sum(stage_ms(B, en["cb"], en["ca"], en["g"], c, cold[j], k, sig[n]) for j, (n, B) in enumerate(st))

def design(i, st, k, c):
    """static GPU share per matrix group, chosen for the design state (rows are fixed at load); 0 = CPU only.
    Every on/off placement of the groups is tried, because a CPU-only group makes the next launch cold."""
    en = engines(i, st, k, c)
    sts = stages(i, c["tp"]); names = [n for n, _ in sts]
    best = None
    for mask in range(1 << len(sts)):
        sig = {n: (0.5 if mask >> j & 1 else 0.0) for j, n in enumerate(names)}
        cold = cold_flags(c, names, sig)
        for j, (n, B) in enumerate(sts):
            if sig[n] > 0:
                sig[n] = min((stage_ms(B, en["cb"], en["ca"], en["g"], c, cold[j], k, s / 200.0), s / 200.0) for s in range(1, 181))[1]
        t = body_ms(i, en, c, k, sig)
        if best is None or t < best[0] - 1e-12: best = (t, sig)
    return best[1]

def pass_parts(i, st, k, c, dsg, hot=False):
    """ms of one pass over the weights that evaluates k positions, by term."""
    en = engines(i, st, k, c, hot)
    f, gm, m = STATES[st]
    cl = 1555.0 / f
    L = LAYERS[i]
    bq = P.BQ[i] * 1e3                                                   # MB
    body = L * body_ms(i, en, c, k, dsg)
    rbs = en["rb"] * (HOT_M.get(st, m) if hot else m)                   # the CPU's bus share before the state's divisor
    t_bus = bq / en["S"]                                                 # every byte once at the bus sum
    t_gpu = bq / (rbs + en["g"])                                         # + the GPU's shortfall against its bus share (second reads)
    t_state = bq / (en["rb"] + en["g"])                                  # + the CPU's bus share lost in this state
    t_cpu = bq / (en["cb"] + en["g"])                                    # + the CPU's arithmetic and coupling
    if c["head"] == "lane":
        head = P.BH[i] * 1e3 / (en["cb"] + en["g"])
    else:
        hk = 1 if c["lazy_head"] else k            # lazy: the second position's head only when the guess was right
        head = P.couple(P.BH[i] / P.R_CPU * 1e3, P.KH[i] * cl * (1 + c["eh"] * (hk - 1))) * c["head_x"]
        if c["lazy_head"] and k == 2: head *= tau(i, 2, c)
    parts = dict(bus=t_bus, gpu_short=t_gpu - t_bus, state=t_state - t_gpu, cpu_arith=t_cpu - t_state, joins=body - t_cpu, head=head,
                 attn=P.FA[i] * cl * (1 + c["par_attn"] * (k - 1)) * (en["cb"] / (en["cb"] + en["g"]) if c["attn_lane"] else 1.0),
                 other=P.OTH[i] * cl * (1 + c["par_oth"] * (k - 1)), guess=GUESS_MS * cl * (k - 1), launch=c["per_token_launch"])
    if c["head_shadow"] and c["head"] != "lane":
        # Ebony N7: a sketch picks the token, the exact two-column head runs on the GPU while it would otherwise idle;
        # what does not fit that room is charged at 0.6; a wrong sketch (eps) redoes the pass
        sketch, g6, eps = c["head_shadow"]
        need = P.BH[i] / g6 * 1e3 * 1.45 * (840.0 / gm)
        room = (0.0 if c["attn_lane"] else parts["attn"]) + parts["other"] + parts["guess"] - 64 * 0.034
        parts["head"] = sketch * cl + max(0.0, need - room) * 0.6
        parts["redo"] = eps * sum(parts.values())
    parts["pass"] = sum(parts.values())
    parts["gpu_idle"] = parts["head"] * (c["head"] != "lane") + parts["attn"] + parts["other"] + parts["guess"]
    return parts

def tau(i, k, c=None):
    return (TAU2[i] + (c["tau_add"] if c else 0.0)) if k == 2 else 1.0

def state_at(traj, t):
    return [s for t0, s in traj if t0 <= t][-1]

def decode(i, c, traj, n_tok, width=2, hot=False, design_state=None):
    """time-resolved decode of n_tok tokens: each pass runs in the state the clock is in when it starts.
    width 0 = the runtime picks 1 or 2 per pass by the cheaper ms per token (both designs fixed at the start state)."""
    ds = design_state or traj[0][1]
    ds = "U" if ds == "ramp" else ds
    dsg = {k: design(i, ds, k, c) for k in (1, 2)}
    t = done = 0.0
    by_state = {}
    while done < n_tok - 1e-9:
        st = state_at(traj, t / 1e3)
        cand = [(pass_parts(i, st, k, c, dsg[k], hot)["pass"], tau(i, k, c)) for k in ((1, 2) if width == 0 else (width,))]
        if c["gate"] and width == 2:               # width 2 on a share q of passes, where the guess holds with a_hi; width 1 elsewhere
            q, a_hi = c["gate"][i]
            p1 = pass_parts(i, st, 1, c, dsg[1], hot)["pass"]
            cand = [((1 - q) * p1 + q * cand[0][0], 1 + q * a_hi)]
        p, tk = min(cand, key=lambda x: x[0] / x[1])
        got = min(tk, n_tok - done)
        t += p * got / tk; done += got
        by_state[st] = by_state.get(st, 0.0) + got
    graph = t / n_tok
    last = pass_parts(i, state_at(traj, t / 1e3), 1, c, dsg[1], hot)["pass"]          # the app's unused graph after the last token
    outside = last / n_tok + SPREAD[i] + c["tok1"] * P.TOK1[i] * 32.0 / n_tok
    if c["head_shadow"]: outside += P.BH[i] / c["head_shadow"][1] * 1e3 / n_tok      # the last token's exact head ends inside the timed window
    return dict(graph=graph, outside=outside, metric=graph + outside, toks=1e3 / (graph + outside), seconds=t / 1e3, by_state=by_state)

def fmt(xs, p=1): return " / ".join(f"{x:.{p}f}" for x in xs)

def demo():
    # 1. memo-18's band (bonnie_price18.soc_pass, unchanged)
    G = 2.6
    for args, want in (((2, 41.3, 21.5, 21.5, 1.0, 10.4), (8.59, 8.10, 7.99)), ((2, 41.3, 21.5, 40.3, 1.0, 10.4), (10.42, 9.74, 9.64)),
                       ((2, 46.5, 26.0, 40.3, 1.0, 0.3), (11.32, 10.45, 10.36))):
        got = [P.toks(i, (P.soc_pass(i, *args) + G) / TAU2[i]) for i in range(3)]
        assert all(abs(a - b) < 0.01 for a, b in zip(got, want)), (got, want)
    # 2. layer shapes give the bottleneck report's bytes
    for i in range(3):
        assert abs(LAYERS[i] * sum(b for _, b in stages(i)) / 1e3 - P.BQ[i]) < 0.005 * P.BQ[i]
    # 3. the join model against R76 (*device*): 22016 x 4096 (50.72 MB), packed CPU kernel (bus-bound: 20.7 beside, 29.6 alone), GPU 24.5
    c = cfg(H=0.0, slack=0.0)
    cold45 = stage_ms(50.72, 20.7, 29.6, 24.5, c, True, 1, 0.45)       # x4sh pos 1-6: 1.446 to 1.454 ms; x4sc pos 4: 1.475
    warm55 = stage_ms(50.72, 20.7, 29.6, 24.5, c, False, 1, 0.55)      # x4sc pos 19: 1.285; pos 10: 1.372
    warm50 = stage_ms(50.72, 20.7, 29.6, 24.5, c, False, 1, 0.50)      # x4sc pos 7: 1.296 (mean), 1.212 (sum of p50s)
    assert abs(cold45 - 1.448) < 0.03 and abs(warm55 - 1.285) < 0.03 and 1.19 < warm50 < 1.30, (cold45, warm55, warm50)
    # 4. limits: a free second position and tau 2 halve the per-token time
    assert abs(inv_couple(20.0, 1e9, 0.3) - 20.0) < 1e-3 and state_at(TRAJ_COOL, 12.0) == "B"

def main():
    demo()
    print("memo-19 base model. All outputs *estimated*. Yi / Llama-2 / DeepSeek. Goal 83.33 ms per metric token.")
    print("\n== 0. layer shapes (MB per matrix group, layers) and joins per pass ==")
    for i in range(3):
        print(f"  {M[i]}: " + ", ".join(f"{n} {b:.2f}" for n, b in stages(i)) + f"; {LAYERS[i]} layers; {4 * LAYERS[i]} joins if every group is split")

    print("\n== 1. engines by state (GB/s of weight bytes; CPU = plain no-sub rows beside the GPU kernel) ==")
    for cn, c in CONFIGS:
        print(f"-- {cn}: bus sum {c['S']}, GPU bus share {c['gbus']}, GPU second position: " +
              ("a second launch (the shard is read twice)" if c["gmode"] == "launch2" else f"two-column kernel, {c['Ag2'] / 2:.2f} GB/s at 840 MHz") +
              f", coupling alpha {c['alpha']}, e {c['e']}")
        print("   state      | k | CPU bus share | CPU arithmetic (Yi/Ll/DS)   | CPU achieved               | GPU  | sum (Yi)")
        for st in ("U", "2150", "1785", "1555", "1420/676", "1420/491"):
            for k in (1, 2):
                en = [engines(i, st, k, c) for i in range(3)]
                print(f"   {st:10s} | {k} | {en[0]['rb']:5.1f}         | {fmt([x['A'] for x in en]):27s} | {fmt([x['cb'] for x in en]):26s} | {en[0]['g']:4.1f} | {en[0]['cb'] + en[0]['g']:.1f}")

    print("\n== 2. shards (design state = the state the decode starts in; GB) ==")
    for cn, c in CONFIGS:
        for ds in ("U", "1555"):
            for k in (1, 2):
                row = []
                for i in range(3):
                    dsg = design(i, ds, k, c)
                    gpu = LAYERS[i] * sum(dsg[n] * b for n, b in stages(i, c["tp"])) / 1e3
                    row.append((gpu, P.BQ[i] - gpu + P.BH[i] * (c["head"] != "lane"), dsg))
                print(f"  {cn:6s} start {ds:5s} k={k}: GPU shard {fmt([r[0] for r in row], 2)} | CPU shard (with the head when it is the CPU's) "
                      f"{fmt([r[1] for r in row], 2)} | GPU share per group, Yi: " + ", ".join(f"{n} {s:.2f}" for n, s in row[0][2].items()))

    print("\n== 3. where a pass goes, ms (width 2 unless said); gap = ms per metric token - 83.33 ==")
    keys = ("bus", "gpu_short", "state", "cpu_arith", "joins", "head", "attn", "other", "guess", "launch", "pass")
    for cn, c in CONFIGS:
        for st in ("1555", "U"):
            print(f"-- {cn}, state {st}")
            pp = [pass_parts(i, st, 2, c, design(i, st, 2, c)) for i in range(3)]
            p1 = [pass_parts(i, st, 1, c, design(i, st, 1, c)) for i in range(3)]
            for k in keys:
                print(f"   {k:10s} {fmt([x[k] for x in pp])}")
            per = [pp[i]["pass"] / TAU2[i] for i in range(3)]
            out = [p1[i]["pass"] / 32 + SPREAD[i] + c["tok1"] * P.TOK1[i] for i in range(3)]
            print(f"   / tau      {fmt(per)}   (tau {fmt(TAU2, 3)})")
            print(f"   + outside  {fmt(out)}   (unused last graph, spread, token-1 excess x {c['tok1']})")
            tot = [per[i] + out[i] for i in range(3)]
            print(f"   = metric   {fmt(tot)}  -> tok/s {fmt([1e3 / x for x in tot], 2)}  gap to 12: {fmt([x - GOAL for x in tot])} ms")
            w1 = [p1[i]["pass"] + out[i] for i in range(3)]
            print(f"   width 1 in the same state: pass {fmt([x['pass'] for x in p1])} -> tok/s {fmt([1e3 / x for x in w1], 2)};"
                  f" GPU idle per width-2 pass {fmt([x['gpu_idle'] for x in pp])} ms")
            need = [(pp[i]["pass"]) / (GOAL - out[i]) for i in range(3)]
            print(f"   tau that 12 needs at this pass: {fmt(need, 2)}  (acceptance {fmt([x - 1 for x in need], 2)}; head top-1 {fmt(TOP1, 3)})")

    print("\n== 4. time-resolved decodes (metric tok/s; seconds of decode; tokens by state) ==")
    for label, traj, hot in (("cool start (reused prefix or rested, gate passed), R76 clock", TRAJ_COOL, False),
                             ("after a CPU prefill (decode starts at 1,555), centre", TRAJ_HOT, False),
                             ("after a CPU prefill, hot end (R75 x4s CPU-beside-GPU rates)", TRAJ_HOT, True)):
        print(f"-- {label}")
        for cn, c in CONFIGS:
            for n in (32, 128):
                for w, wn in ((2, "width 2"), (1, "width 1"), (0, "adaptive")):
                    r = [decode(i, c, traj, n, w, hot) for i in range(3)]
                    print(f"   {cn:6s} {n:3d} tokens {wn:8s}: {fmt([x['toks'] for x in r], 2)} tok/s | gap {fmt([x['metric'] - GOAL for x in r])} ms"
                          f" | {fmt([x['seconds'] for x in r])} s | Llama-2 tokens by state: " +
                          ", ".join(f"{s} {v:.0f}" for s, v in r[1]["by_state"].items()))

    print("\n== 5. bridge from memo-18's band to this model (width 2, 32 tokens, tok/s) ==")
    G = 2.6
    for cn, c, args in (("low", LOW, (2, 41.3, 21.5, 21.5, 1.0, 10.4)), ("centre", CEN, (2, 41.3, 21.5, 40.3, 1.0, 10.4)), ("top", TOP, (2, 46.5, 26.0, 40.3, 1.0, 0.3))):
        m18 = [P.toks(i, (P.soc_pass(i, *args) + G) / TAU2[i]) for i in range(3)]
        cap = [decode(i, c, (((0, "1555"),)), 32, 2) for i in range(3)]
        hotc = [decode(i, c, TRAJ_HOT, 32, 2) for i in range(3)]
        cool = [decode(i, c, TRAJ_COOL, 32, 2) for i in range(3)]
        c128 = [decode(i, c, TRAJ_COOL, 128, 0) for i in range(3)]
        print(f"  {cn:6s}: memo-18 {fmt(m18, 2)} | this model at the 1,555 cap {fmt([x['toks'] for x in cap], 2)} | cool start, 32 tokens"
              f" {fmt([x['toks'] for x in cool], 2)} | cool start, 128 tokens, adaptive {fmt([x['toks'] for x in c128], 2)}")

    print("\n== 5b. the centre step by step (state 1555 unless said; ms per metric token) ==")
    steps = (("memo-18's inputs in this model's form (bus 41.3 / 21.5, no coupling, head on the lane, token-1 excess gone)",
              dict(S=41.3, gbus=21.5, alpha=0.0, head="lane", tok1=0.0)),
             ("+ head on the CPU, two positions", dict(S=41.3, gbus=21.5, alpha=0.0, tok1=0.0)),
             ("+ coupling 0.17", dict(S=41.3, gbus=21.5, tok1=0.0)),
             ("+ bus sum 45.2 / 24.5", dict(tok1=0.0)),
             ("+ half the token-1 excess (= centre at the cap)", dict()))
    print("  memo-18 centre:", fmt([1e3 / P.toks(i, (P.soc_pass(i, 2, 41.3, 21.5, 40.3, 1.0, 10.4) + G) / TAU2[i]) for i in range(3)]))
    for lab, kw in steps:
        c2 = dict(CEN); c2.update(kw)
        print(f"  {lab}: {fmt([decode(i, c2, ((0, '1555'),), 32, 2)['metric'] for i in range(3)])}")
    print("  decode starts cool, steady / with the ramp:", fmt([decode(i, CEN, ((0, 'U'),), 32, 2)['metric'] for i in range(3)]), ";",
          fmt([decode(i, CEN, TRAJ_COOL, 32, 2)['metric'] for i in range(3)]))
    print("\n== 6. what one unit is worth (centre, cool start, 32 tokens, width 2; ms per metric token, Yi / Llama-2 / DeepSeek) ==")
    base = [decode(i, CEN, TRAJ_COOL, 32, 2)["metric"] for i in range(3)]
    def d(label, **kw):
        c2 = dict(CEN)
        fa_old, oth_old = P.FA, P.OTH
        ax = kw.pop("attn_x", 1.0); P.FA = tuple(x * ax for x in P.FA)
        c2.update(kw)
        new = [decode(i, c2, TRAJ_COOL, 32, 2)["metric"] for i in range(3)]
        P.FA, P.OTH = fa_old, oth_old
        print(f"  {label:66s} {fmt([n - b for n, b in zip(new, base)], 2)}")
    print(f"  base {fmt(base)} ms; gap {fmt([b - GOAL for b in base])}")
    d("acceptance +0.10 (tau +0.10)", tau_add=0.10)
    d("GPU two-column rate 20.15 -> 24.5 GB/s (its bus share)", Ag2=49.0)
    d("GPU second position by a second launch (12.25 GB/s)", gmode="launch2")
    d("bus sum 45.2 -> 46.5 with the GPU share 26.0", S=46.5, gbus=26.0)
    d("bus sum 45.2 -> 41.3 with the GPU share 21.5 (R74)", S=41.3, gbus=21.5)
    d("every launch warm (no cold flush after attention)", cold=())
    d("every launch cold", cold=("qkv", "o", "gate|up", "down"))
    d("persistent kernel F (join 18 us, one launch per token)", Lwarm=0.0047, Lcold=0.0047, Eg=0.0, slack=0.0, per_token_launch=0.3)
    d("CPU coupling alpha 0.17 -> 0", alpha=0.0)
    d("CPU coupling alpha 0.17 -> 0.32", alpha=0.32)
    d("CPU second position e 0.625 -> 1.0 (as built)", e=1.0)
    d("CPU second position e 0.625 -> 0.45", e=0.45)
    d("head on the lane (GPU Q6_K kernel)", head="lane")
    d("attention x 0.5 (GPU or KV1-class)", attn_x=0.5)
    d("token-1 excess gone", tok1=0.0)

if __name__ == "__main__":
    main()
