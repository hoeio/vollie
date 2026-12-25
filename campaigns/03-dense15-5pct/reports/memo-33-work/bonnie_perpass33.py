#!/usr/bin/env python3
"""memo-33 (Bonnie): what 12 tok/s needs in tokens per pass, by pass width, at R87's rates; and what acceptance that implies.
A small closed model, calibrated on quoted numbers; it does NOT load the memo-18..32 chain (that one takes 20 minutes).
Every tok/s, ms, tau and acceptance printed is *estimated*; inputs are *device* / *host* / *published* / judged as marked.
Order Yi / Llama-2 / DeepSeek. No model is loaded.   Run: taskpolicy -b nice -n 19 python3 -I -B bonnie_perpass33.py > bonnie-perpass33-out.txt"""
M = ("Yi", "Llama-2", "DeepSeek"); GOAL = 1000.0 / 12
BQ = (3.114, 3.643, 3.415)            # GB of Q4_0 body per pass (memo-18, from shapes)
LAYERS = (32, 32, 30)
# serial terms, ms at the 2,150 state (memo-32 section 3; *estimated* from *device* R81/R86): lane | CPU-only
ATT = ((3.4, 3.0, 3.7), (4.5, 5.7, 4.6)); HEAD = (6.8, 3.4, 10.9); OTH = ((3.0, 3.7, 3.8), (2.7, 3.4, 3.5))
SPREAD = (1.47, 4.34, 3.35)           # ms per metric token outside the graphs (memo-32: outside - pass / 32)
HS = (55 / 215, 39 / 108, 75 / 344)   # shortlist head's share of the head's bytes (*host* form sizes, memo-30)
TODAY = (7.55, 6.44, 6.53)            # CPU path, *device*, R86
MEDX = (7.73 / 8.24, 6.80 / 7.41, 6.88 / 7.47)   # memo-32's median / centre on lane (b): judgement factors of that model
# bus / kernel sums, GB/s, GPU + CPU together
RATES = {"45.2": (45.2,) * 3, "Pb": (37.2, 42.1, 38.0), "res": (32.4, 37.5, 33.4)}        # R76 | R87 Pb | R87 30 s res (*device*)
D3 = (19.94, 21.51, 20.89)            # dense CPU rows beside the GPU in the Pb cells (*device*, R87)
AG = {"45.2": (28.3,) * 3, "Pb": (25.7, 26.9, 25.0), "res": (13.8, 16.0, 14.3)}           # GPU row kernel alone (*device*, R86 K; R87 block start / end)
AC = {"45.2": 43.5, "Pb": 43.5, "res": 43.5 * 1555 / 2207.75}   # CPU arithmetic, no-sub fit (memo-32; *estimated* from *device* R81). b1s arithmetic: x 1.22 (R85)
HOT = {"45.2": 1.0, "Pb": 1.0, "res": 1.25}                     # serial terms at 1,555 / at 2,150 (memo-32's two tables: 1.22 to 1.35)
JOIN = {"cool": 0.230, "hot": 0.440}  # ms per launched join (*device*, R87 means at GPU 840 / 540 MHz)
ALPHA, ALPHA_CPU = 0.17, 0.32         # coupling t = max(bus, arith) + alpha * min (memo-15/16 fit, memo-19 centre)
CPU_BUS = 29.9                        # CPU alone read rate (*device*, R72)
def aw(w):                            # CPU arithmetic of w positions / 1: w 2 *host* 1.65 (memo-19 T1; A78 count 1.67 to 1.71); w 4 by count 3.08; else 0.75 per position (k 16: 0.705 to 0.79)
    return {1: 1.0, 2: 1.65, 3: 2.35, 4: 3.08}.get(w, 0.75 * w + 0.08)
def cgw(w, cg=1.7): return 1 + (cg - 1) * (w - 1)   # GPU: NEVER measured. judged 1.7 (1.4 to 2.1); upstream's multi-column kernel 3.3 x (*device*, R75)
EXTRA = 0.93                          # committed extra tokens per accepted guess in a 32-token window: (tau - 1) / top-1 = 0.90 to 0.95 on the set (*host*, T20/T23/T24)
G_HEAD, G_LAYER, G_HALF = 1.9, 6.5, 2.75   # ms per draft depth at 2,150: one-state head (memo-18), B12 layer 133 MB (5 to 8; count 5.5 to 10.1, T23), half-width layer 43 MB (memo-22)
SEL = 0.3

def inv(bus, arith, a): return 1.0 / (max(1 / bus, 1 / arith) + a * min(1 / bus, 1 / arith))
def calib(r1, A, a):
    """latent (bus, arith) of an engine that delivers r1 at width 1 with arithmetic A: bus-bound if it can be, else arithmetic-bound at r1."""
    if r1 <= A / (1 + a): return 1.0 / (1 / r1 - a / A), A
    return 1e9, r1                                                  # arithmetic-bound: the rate scales as 1 / cost
def lane_rate(i, rk, w, cg=1.7, agx=1.0, acx=1.0, free_x=0.5):
    """GB/s of body bytes through both engines at width w, perfect balance. Returns (sum, cpu, gpu, cpu_bound, gpu_bound)."""
    S = RATES[rk][i]; rc1 = D3[i] * S / RATES["Pb"][i]; rg1 = S - rc1
    cb, Ac = calib(rc1, AC[rk] * acx, ALPHA); gb, Ag = calib(rg1, AG[rk][i] * agx, ALPHA)
    def eng(bus, A, cost):
        if bus > 1e8: return A / cost, "arith"
        return inv(bus, A / cost, ALPHA), ("arith" if A / cost < bus else "bus")
    rg, gl = eng(gb, Ag, cgw(w, cg)); rc, cl = eng(cb, Ac, aw(w))
    if rg < rg1:                                                    # the CPU gets free_x of the bus the GPU no longer draws, up to its rate alone
        rc, cl = eng(min(cb + free_x * (rg1 - rg), CPU_BUS), Ac, aw(w))
    rc0, _ = eng(cb, Ac, aw(w))
    if rc0 < rc1 and gb < 1e8: rg, gl = eng(min(gb + free_x * (rc1 - rc0), 28.3), Ag, cgw(w, cg))
    return rc + rg, rc, rg, cl, gl
CPU1 = []                                                           # CPU-only body rate at width 1, calibrated on today's *device* decode
for i in range(3):
    p1 = (1e3 / TODAY[i] - SPREAD[i]) * 32 / 33; CPU1.append(BQ[i] / (p1 - ATT[1][i] - HEAD[i] - OTH[1][i]) * 1e3)
def cpu_rate(i, w, acx=1.0):
    k = CPU1[i] / inv(CPU_BUS, 43.5, ALPHA_CPU)                     # the fit's known pessimism (memo-32: 6 to 8 %), kept as a factor
    return k * inv(CPU_BUS, 43.5 * acx / aw(w), ALPHA_CPU)

def tau_of(p, depth, r=0.92):
    t, q = 1.0, 1.0
    for k in range(depth): q *= min(1.0, p * r ** k); t += EXTRA * q
    return t
def tree_tau(p, nodes, r=0.92, s=0.18):
    """best-first tree: a child of rank j at depth k holds with p_k (rank 1), then s of what is left per further rank. -> tau, depth used"""
    import heapq
    h = [(-min(1.0, p), 1, 1)]; t = 1.0; dmax = 0                   # (-path probability, depth, rank)
    for _ in range(nodes):
        q, d, j = heapq.heappop(h); q = -q; t += EXTRA * q; dmax = max(dmax, d)
        pk = min(1.0, p * r ** (d - 1)); cond = pk if j == 1 else (1 - pk) * (1 - s) ** (j - 2) * s
        nxt = (1 - pk) * (1 - s) ** (j - 1) * s
        heapq.heappush(h, (-q / cond * nxt, d, j + 1)); heapq.heappush(h, (-q * min(1.0, p * r ** d), d + 1, 1))
    return t, dmax
def solve_p(f, need):
    if f(1.0) < need: return None
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < need else (lo, mid)
    return hi

def P0(i, rk, joins, w, lane=True, hs=False, g=G_HEAD, depth=None, jus=None, **kw):
    """ms of one pass without the head (the head is paid once per committed token), and the ms outside the passes per metric token."""
    hot = HOT[rk] if lane else 1.0; k = 0 if lane else 1
    rate = lane_rate(i, rk, w, **kw)[0] if lane else cpu_rate(i, w, **kw)
    r1 = lane_rate(i, rk, 1)[0] if lane else cpu_rate(i, 1)
    nj = {"4": 4, "ff": 3, "0": 0}[joins] * LAYERS[i] if lane else 0
    ju = jus if jus is not None else (JOIN["hot"] if rk == "res" else JOIN["cool"])
    ser = (ATT[k][i] + OTH[k][i]) * hot
    head = HEAD[i] * hot * (HS[i] if hs else 1.0)
    d = (w - 1) if depth is None else depth
    p0 = BQ[i] / rate * 1e3 + nj * ju + ser * w + g * hot * d + SEL
    out = (BQ[i] / r1 * 1e3 + nj * ju + ser + head) / 32 + SPREAD[i]
    return p0, head, out
def need_tau(i, rk, joins, w, **kw):
    p0, head, out = P0(i, rk, joins, w, **kw); return p0 / (GOAL - out - head)
def toks(i, rk, joins, w, tau, **kw):
    p0, head, out = P0(i, rk, joins, w, **kw); return 1e3 / (p0 / tau + head + out)
f2 = lambda xs: " / ".join(f"{x:5.2f}" for x in xs)
def cell(x, w): return "  -  " if x > w else f"{x:5.2f}"

def selftest():
    # the lead's R87-result section 5 row "at the Pb rates" (7.2 / 6.8 / 6.4) and memo-32's "joins 0 and every byte at 45.2" (11.62 / 10.22 / 9.97)
    lead = [toks(i, "Pb", "4", 1, 1.0) * MEDX[i] for i in range(3)]; assert all(abs(a - b) < 0.12 for a, b in zip(lead, (7.2, 6.8, 6.4))), lead
    m32 = [1e3 / ((BQ[i] / 45.2 * 1e3 + ATT[0][i] + HEAD[i] + OTH[0][i]) * 33 / 32 + SPREAD[i]) for i in range(3)]
    assert all(abs(a - b) < 0.03 for a, b in zip(m32, (11.62, 10.22, 9.97))), m32
    assert all(abs(toks(i, "45.2", "0", 1, 1.0, lane=False) - TODAY[i]) < 0.02 for i in range(3))           # CPU path reproduces today's decode
    r = [lane_rate(i, "45.2", 2)[0] / lane_rate(i, "45.2", 1)[0] for i in range(3)]; assert all(0.78 < x < 0.90 for x in r), r   # memo-32: a width-2 pass costs 1.20 x (1.12 to 1.34)
    assert abs(tau_of(0.686, 1) - 1.638) < 0.02 and abs(tree_tau(0.5, 1)[0] - tau_of(0.5, 1)) < 1e-9 and tree_tau(0.5, 3)[0] >= tau_of(0.5, 2) - 0.2
    assert solve_p(lambda p: tau_of(p, 1), 2.5) is None

def main():
    selftest()
    print("memo-33, Bonnie: tokens per pass that 12 tok/s needs. Everything *estimated*; Yi / Llama-2 / DeepSeek. Self-test passed (lead's R87 row, memo-32's bound, today's CPU decode).")
    print("\n== A. where compute replaces the bus (GB/s of body bytes; arithmetic per width against the engine's bus share) ==")
    print("  CPU arithmetic / width: " + ", ".join(f"w{w} {43.5 / aw(w):.1f} (b1s {53.1 / aw(w):.1f})" for w in (1, 2, 3, 4, 6, 8)) + " at 2,150; x 0.70 at 1,555")
    print("  GPU arithmetic / width (cg 1.7 judged): " + ", ".join(f"w{w} {28.3 / cgw(w):.1f}" for w in (1, 2, 3, 4, 6, 8)) + " at 840 MHz cool; hot 13.8 to 16.0 at w1 (*device*)")
    print(f"  bus: CPU alone {CPU_BUS} (R72), calibrated on today's decode {f2(CPU1)}; CPU beside the GPU {f2(D3)}; GPU beside the CPU = sum - CPU")
    for rk in RATES:
        print(f"  lane, rate case {rk}: sum by width (cpu-limit/gpu-limit), Llama-2: " + "; ".join(
            (lambda r: f"w{w} {r[0]:.1f} ({r[3]}/{r[4]})")(lane_rate(1, rk, w)) for w in (1, 2, 3, 4, 6)))
    print("  CPU only, rate by width: " + "; ".join(f"w{w} {f2([cpu_rate(i, w) for i in range(3)])}" for w in (1, 2, 3, 4)))

    print("\n== B. tokens per pass needed for 12 (guess priced as a one-state head, 1.9 ms per extra position; '-' = more than the width can give) ==")
    print("  w = 1 column shows the tok/s of the stack without a draft. Joins: 4 = launched, 4 per layer; ff = one per FFN (3 per layer); 0 = free. 230 us (440 us in the res case).")
    for rk in RATES:
        for joins in ("4", "ff", "0"):
            row = []
            for i in range(3):
                row.append(f"{toks(i, rk, joins, 1, 1.0):5.2f} tok/s |" + " ".join(f"w{w} {cell(need_tau(i, rk, joins, w), w)}" for w in (2, 3, 4, 6)))
            print(f"  {rk:>4s} joins {joins:>2s}: " + "  ||  ".join(row))
    print("  the res case with cool joins (230 us) and 2,150 serial terms, joins 4, w 1 (the lead's row before the median factor): "
          + f2([1e3 / ((BQ[i] / RATES['res'][i] * 1e3 + 4 * LAYERS[i] * 0.23 + ATT[0][i] + HEAD[i] + OTH[0][i]) * 33 / 32 + SPREAD[i]) for i in range(3)])
          + " ; with hot joins and hot serial terms: " + f2([toks(i, "res", "4", 1, 1.0) for i in range(3)]))
    print("  CPU only (no lane; today " + f2(TODAY) + "): " + "  ||  ".join(" ".join(f"w{w} {cell(need_tau(i, '45.2', '0', w, lane=False), w)}" for w in (2, 3, 4, 6, 8)) for i in range(3)))
    print("  CPU only with b1s arithmetic (x 1.22, judged to carry to k positions): " + "  ||  ".join(" ".join(f"w{w} {cell(need_tau(i, '45.2', '0', w, lane=False, acx=1.22), w)}" for w in (2, 3, 4, 6, 8)) for i in range(3)))

    print("\n== C. first-guess acceptance p that this implies, draft cost included ==")
    print("  chain: depth k holds with p x 0.92^(k-1) (*published* for a layer, EAGLE Table 8: 0.90 to 0.94); tree: best-first, a sibling holds in 0.18 of the misses (*estimated*, memo-10)")
    print("  guesser cost per depth: head 1.9 ms (only depth 1 was ever trained), layer 6.5 ms and 133 MB, half layer 2.75 ms and 43 MB. '-' = not reachable at p = 1")
    def preq(i, rk, joins, w, g, tree, **kw):
        if tree:
            def f(p):
                t, d = tree_tau(p, w - 1); return t - need_tau(i, rk, joins, w, g=g, depth=d, **kw)
            x = solve_p(lambda p: f(p), 0.0)
        else: x = solve_p(lambda p: tau_of(p, w - 1), need_tau(i, rk, joins, w, g=g, **kw))
        return "  -  " if x is None else f"{x:5.2f}"
    for gl, g in (("head", G_HEAD), ("half layer", G_HALF), ("layer", G_LAYER)):
        for rk in ("45.2", "Pb"):
            for joins in ("ff", "0"):
                for hs in (False, True):
                    print(f"  {gl:<10s} {rk:>4s} joins {joins:>2s} {'HS' if hs else '  '}: " + "  ||  ".join(
                        " ".join((lambda c, t: f"w{w} {c}" + ("" if t == c else f" (tree {t})"))(preq(i, rk, joins, w, g, False, hs=hs), preq(i, rk, joins, w, g, True, hs=hs)) for w in (2, 3, 4)) for i in range(3)))
    print("  a tree is printed only where it differs from the chain: at s 0.18 a sibling is worth (1 - p) x 0.18, the chain's next node p x 0.92 p, so the best tree is the chain for p above 0.36")
    print("  CPU only, layer: " + "  ||  ".join(" ".join(f"w{w} {preq(i, '45.2', '0', w, G_LAYER, False, lane=False)}" for w in (2, 3, 4)) for i in range(3)))

    print("\n== D. the unmeasured inputs: tokens per pass needed at width 2 | best of widths 2 to 4 as first-guess acceptance (layer, chain), Llama-2 / DeepSeek, 45.2, HS ==")
    def best_p(i, joins, **kw):
        xs = [solve_p(lambda p: tau_of(p, w - 1), need_tau(i, "45.2", joins, w, g=G_LAYER, hs=True, **kw)) for w in (2, 3, 4)]
        xs = [x for x in xs if x is not None]; return f"{min(xs):.2f}" if xs else " - "
    for lab, kw in (("cg 1.0 (a free second column)", dict(cg=1.0)), ("cg 1.2", dict(cg=1.2)), ("cg 1.35", dict(cg=1.35)), ("cg 1.5", dict(cg=1.5)), ("cg 1.7 (centre, judged)", dict()),
                    ("cg 2.1", dict(cg=2.1)), ("cg 3.3 (upstream's kernel, R75)", dict(cg=3.3)), ("GPU arithmetic x 2 (the alone rate was load-bound), cg 1.7", dict(agx=2.0)),
                    ("CPU with b1s arithmetic", dict(acx=1.22)), ("the CPU gets none of the freed bus", dict(free_x=0.0)), ("cg 1.2 and b1s arithmetic", dict(cg=1.2, acx=1.22))):
        print(f"  {lab:<62s} " + " | ".join(f"joins {j}: tau2 {need_tau(1, '45.2', j, 2, g=G_LAYER, hs=True, **kw):.2f} / {need_tau(2, '45.2', j, 2, g=G_LAYER, hs=True, **kw):.2f}, p {best_p(1, j, **kw)} / {best_p(2, j, **kw)}" for j in ("ff", "0")))
    print("  by join price (us per join, one per FFN = 3 per layer), cg 1.7 and cg 1.2: p needed, Llama-2 / DeepSeek")
    for us in (230, 150, 100, 60, 30, 0):
        print(f"    {us:3d} us: cg 1.7 {best_p(1, 'ff', jus=us / 1e3)} / {best_p(2, 'ff', jus=us / 1e3)}   cg 1.2 {best_p(1, 'ff', jus=us / 1e3, cg=1.2)} / {best_p(2, 'ff', jus=us / 1e3, cg=1.2)}")

    print("\n== E. stacks, tok/s: centre | x memo-32's median factor (0.94 / 0.92 / 0.92) ==")
    TS = {"head + rule T, scored prompt (*host*, 31 pairs)": (1.524, 1.333, 1.391), "head + rule T, set (*host*, 3,519 pairs)": (1.359, 1.450, 1.472),
          "layer at 0.55 on all three (T24 reached 0.534 on Llama-2)": (tau_of(0.55, 1),) * 3, "layer at 0.68 (public layer, Llama-2, set)": (tau_of(0.68, 1),) * 3,
          "layer, Llama-2's scored-prompt value 1.684 on all three": (1.684,) * 3, "every guess right (tau 2)": (2.0,) * 3}
    def line(lab, fn):
        c = [fn(i) for i in range(3)]; print(f"  {lab:<86s} {f2(c)} | {f2([a * b for a, b in zip(c, MEDX)])}")
    for rk in RATES:
        print(f"  -- rate case {rk} --")
        line("lane (b), 4 launched joins", lambda i: toks(i, rk, "4", 1, 1.0))
        line("(b) + FF + HS", lambda i: toks(i, rk, "ff", 1, 1.0, hs=True))
        line("(b) + FF + HS, joins free (bound)", lambda i: toks(i, rk, "0", 1, 1.0, hs=True))
        for tl, tv in TS.items():
            g = G_HEAD if tl.startswith("head") else G_LAYER
            line(f"W2 + FF + HS, {tl}", lambda i: toks(i, rk, "ff", 2, tv[i], hs=True, g=g))
            line(f"   the same, joins free", lambda i: toks(i, rk, "0", 2, tv[i], hs=True, g=g))
        line("W3 chain + FF + HS, layer 0.68 then x 0.92", lambda i: toks(i, rk, "ff", 3, tau_of(0.68, 2), hs=True, g=G_LAYER))
        line("   the same, joins free", lambda i: toks(i, rk, "0", 3, tau_of(0.68, 2), hs=True, g=G_LAYER))
    print("  -- CPU only (no lane, no copies; no median factor: calibrated on the *device* decode) --")
    for tl, tv in TS.items():
        g = G_HEAD if tl.startswith("head") else G_LAYER
        print(f"  W2, {tl:<82s} {f2([toks(i, '45.2', '0', 2, tv[i], lane=False, g=g) for i in range(3)])}   with HS {f2([toks(i, '45.2', '0', 2, tv[i], lane=False, g=g, hs=True) for i in range(3)])}")
    print(f"  W3 chain, layer 0.68 then x 0.92: {f2([toks(i, '45.2', '0', 3, tau_of(0.68, 2), lane=False, g=G_LAYER) for i in range(3)])};  a width-2 pass costs x {f2([P0(i, '45.2', '0', 2, lane=False)[0] / P0(i, '45.2', '0', 1, lane=False)[0] for i in range(3)])} of a width-1 pass")

    print("  with b1s arithmetic (x 1.22; b1s was killed for the build list at width 1, R86, and never built for k positions): W2 head + rule T scored / set / tau 2: "
          + " ; ".join(f2([toks(i, '45.2', '0', 2, tv[i], lane=False, acx=1.22) for i in range(3)]) for tv in (TS["head + rule T, scored prompt (*host*, 31 pairs)"], TS["head + rule T, set (*host*, 3,519 pairs)"], (2.0,) * 3)))
    print("  need in tau at width 2, lane, 45.2 | Pb, HS, joins free: head " + f2([need_tau(i, '45.2', '0', 2, hs=True) for i in range(3)]) + " | " + f2([need_tau(i, 'Pb', '0', 2, hs=True) for i in range(3)])
          + " ; layer " + f2([need_tau(i, '45.2', '0', 2, hs=True, g=G_LAYER) for i in range(3)]) + " | " + f2([need_tau(i, 'Pb', '0', 2, hs=True, g=G_LAYER) for i in range(3)]))
    print("  the same with one launched join per FFN: head " + f2([need_tau(i, '45.2', 'ff', 2, hs=True) for i in range(3)]) + " | " + f2([need_tau(i, 'Pb', 'ff', 2, hs=True) for i in range(3)])
          + " ; layer " + f2([need_tau(i, '45.2', 'ff', 2, hs=True, g=G_LAYER) for i in range(3)]) + " | " + f2([need_tau(i, 'Pb', 'ff', 2, hs=True, g=G_LAYER) for i in range(3)]))
    print("\n== F. how many pairs resolve an acceptance (binomial, 1 sd) ==")
    for n in (31, 100, 300, 1000, 3519): print(f"  n {n:5d}: sd of p at 0.4 / 0.55 / 0.7 = {(0.24 / n) ** .5:.3f} / {(0.2475 / n) ** .5:.3f} / {(0.21 / n) ** .5:.3f}; sd of tau at width 2 = 0.93 x that")
    print("\n== G. training cost on the laptop (from T23, T24 logs, *host*) ==")
    slope, p24, n24, h24 = 0.148, 0.534, 5.05, 20.5
    for tgt in (0.55, 0.60, 0.65, 0.68, 0.71, 0.75):
        n = n24 * 10 ** ((tgt - p24) / slope); print(f"  Llama-2 to {tgt:.2f} on the set: {n:6.1f} M reply positions, {n / n24 * h24:6.0f} laptop-hours ({n / n24 * h24 / 24:.1f} days); Yi starts 0.044 lower at equal data (T23): x {10 ** (0.044 / slope):.1f}")

if __name__ == "__main__":
    main()
