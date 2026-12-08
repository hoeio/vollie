#!/usr/bin/env python3
"""memo-18 pricing model (Bonnie). Every output is *estimated*; inputs are *device* (R81 base arm,
bottlenecks-2026-12-08.md; R69/R72/R74/R75) unless marked. Run: python3 -I -B bonnie_price18.py
Order everywhere: Yi / Llama-2 / DeepSeek."""
M = ("Yi", "Llama-2", "DeepSeek")
# --- device inputs (bottlenecks-2026-12-08.md §1; ms per token at A78 1,555 MHz, no-sub base) -----------
BQ   = (2.435 + 0.679, 2.435 + 1.208, 2.283 + 1.132)   # GB per pass, Q4_0 mat-vecs (FFN + projections), est. from shapes
BH   = (0.215, 0.108, 0.344)                            # GB per pass, head (Q6_K)
TQ   = (106.2 + 30.5, 106.1 + 53.3, 99.1 + 49.8)        # ms, Q4_0 mat-vecs
TH   = (11.9, 5.9, 19.0)                                # ms, head
FA   = (6.4, 8.1, 6.6)                                  # ms, flash attention (q8_0 KV)
GRAPH = (158.8, 178.2, 179.5)                           # ms, graph median
METRIC = (168.8, 194.8, 195.5)                          # ms per metric token
TOK1 = (3.6, 6.7, 7.0)                                  # ms per metric token, token-1 excess / 32
R_CPU = 29.9                                            # GB/s, CPU read (R69/R72)
GOAL = 1000.0 / 12.0
ALPHA = 0.32                                            # coupling, memo-15/16 fit: t = max(bus, cpu) + 0.32 min(bus, cpu)
F_CAP, F_FREE = 1555.0, (3 * 2419 + 2841) / 4.0         # effective MHz, capped / uncapped (never seen in a decode)
OTH = tuple(GRAPH[i] - TQ[i] - TH[i] - FA[i] for i in range(3))     # other ops + GLU + per-op median residue
REST = tuple(METRIC[i] - GRAPH[i] - TOK1[i] for i in range(3))      # 32nd graph + spread, per metric token

def couple(bus, cpu):
    return max(bus, cpu) + ALPHA * min(bus, cpu)

def solve_k(t, bus):
    """compute term K (ms at 1,555) such that couple(bus, K) == t"""
    k = (t - bus) / ALPHA
    return k if k <= bus else t - ALPHA * bus

KQ = tuple(solve_k(TQ[i], BQ[i] / R_CPU * 1e3) for i in range(3))   # no-sub Q4_0 compute at 1,555
KH = tuple(solve_k(TH[i], BH[i] / R_CPU * 1e3) for i in range(3))

def pass_ms(i, k=1, e=0.625, eh=0.8, f=F_CAP, bytes_q=1.0, s=1.0, R=R_CPU, draft_ms=0.0, head_positions=None):
    """one sweep over the weights that evaluates k positions.
    e  = arithmetic of each extra position / arithmetic of the first (Q4_0 mat-vecs)
    s  = kernel arithmetic per weight against the no-sub Q4_0 dot; bytes_q = Q4_0 bytes as a share of stock
    draft_ms = cost of producing one drafted token (charged k-1 times)"""
    cl = F_CAP / f
    hp = k if head_positions is None else head_positions
    q = couple(BQ[i] * bytes_q / R * 1e3, KQ[i] * s * cl * (1 + e * (k - 1)))
    h = couple(BH[i] / R * 1e3, KH[i] * cl * (1 + eh * (hp - 1))) if hp else 0.0
    return q + h + (FA[i] + OTH[i]) * cl * k + draft_ms * (k - 1)

def budget(i, tok1_fixed=True):
    return GOAL - REST[i] - (0.0 if tok1_fixed else TOK1[i])

def tau_chain(a, k):
    return k if a >= 1 else (1 - a ** k) / (1 - a)

def need_a(tau, k):
    """smallest per-token acceptance a of a k-1 token chain draft that gives tau tokens per pass"""
    if tau <= 1: return 0.0
    if tau > k: return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tau_chain(mid, k) < tau else (lo, mid)
    return hi

def toks(i, ms_graph, tok1_fixed=True):
    return 1000.0 / (ms_graph + REST[i] + (0.0 if tok1_fixed else TOK1[i]))

def fmt(xs, p=1): return " / ".join("none" if x is None else f"{x:.{p}f}" for x in xs)

def demo():
    # self-checks against bottlenecks-2026-12-08.md
    assert all(abs(pass_ms(i, 1) - GRAPH[i]) < 0.05 for i in range(3)), "k=1 must reproduce the graph median"
    floor = [toks(i, (BQ[i] + BH[i]) / R_CPU * 1e3) for i in range(3)]
    assert all(abs(a - b) < 0.06 for a, b in zip(floor, (8.49, 7.39, 7.42))), floor
    needR = [(BQ[i] + BH[i]) / budget(i) * 1e3 for i in range(3)]
    assert all(abs(a - b) < 0.25 for a, b in zip(needR, (43.3, 51.1, 50.6))), needR
    assert abs(tau_chain(0.5, 2) - 1.5) < 1e-9 and abs(need_a(1.5, 2) - 0.5) < 1e-6

if __name__ == "__main__":
    demo()
    print("derived: KQ (no-sub Q4_0 compute, ms at 1,555)", fmt(KQ), "| bus", fmt([b / R_CPU * 1e3 for b in BQ]),
          "| KH", fmt(KH), "| OTH", fmt(OTH), "| REST", fmt(REST), "| budget (token 1 fixed / as is)",
          fmt([budget(i) for i in range(3)]), ";", fmt([budget(i, False) for i in range(3)]))
    print("uncapped clock factor", round(F_CAP / F_FREE, 3))

    print("\n== 1. pass cost and break-even, CPU only, stock bytes ==")
    for name, e, eh in (("stock plain path (no batch economy, device-derived)", 1.0, 1.0),
                        ("dedicated k-position kernel on plain rows, count 5/8", 0.625, 0.8),
                        ("packed-kernel class / optimistic floor", 0.45, 0.6)):
        for f, fn in ((F_CAP, "1,555 cap"), (F_FREE, "uncapped")):
            print(f"\n-- e={e} eh={eh} ({name}); {fn}")
            print("k | pass ms | tau needed | chain acceptance a needed (draft free) | tok/s at a=0.8 / a=1.0")
            for k in (1, 2, 3, 4, 6, 8, 12, 16):
                p = [pass_ms(i, k, e, eh, f) for i in range(3)]
                tn = [p[i] / budget(i) for i in range(3)]
                an = [need_a(tn[i], k) for i in range(3)]
                t8 = [toks(i, p[i] / tau_chain(0.8, k)) for i in range(3)]
                t1 = [toks(i, p[i] / k) for i in range(3)]
                print(f"{k:2d} | {fmt(p)} | {fmt(tn, 2)} | {fmt(an, 2)} | {fmt(t8, 2)} ; {fmt(t1, 2)}")
    print("\nbest k and the lowest acceptance that reaches 12 (dedicated kernel e 0.625), by draft cost per token:")
    for f, fn in ((F_CAP, "cap"), (F_FREE, "uncapped")):
        for d in (0.0, 3.0, 10.0, 25.0):
            out = []
            for i in range(3):
                best = min(((need_a(pass_ms(i, k, 0.625, 0.8, f, draft_ms=d) / budget(i), k) or 9, k) for k in range(2, 17)))
                out.append(f"{best[0]:.2f}@k{best[1]}" if best[0] < 9 else "none")
            print(f"  {fn}, draft {d:4.1f} ms/token: " + " / ".join(out))

    print("\n== 2. multi-engine aggregate bandwidth (width 1 unless said) ==")
    print("R needed at stock bytes, zero join cost, bus-bound everywhere:", fmt([(BQ[i] + BH[i]) / budget(i) * 1e3 for i in range(3)]))
    for joins_ms in (0.0, 5.2, 10.4, 20.8):       # 0 / 32 / 64 / 128 joins x 162.3 us (R75 K_eff)
        row = []
        for R in (41.3, 46.5, 51.2):
            row.append(fmt([toks(i, (BQ[i] + BH[i]) / R * 1e3 + joins_ms + FA[i] + OTH[i]) for i in range(3)], 2))
        print(f"  joins {joins_ms:4.1f} ms: tok/s at R 41.3 | 46.5 | 51.2 = " + " | ".join(row))
    print("  R needed with attention+other kept (fa+oth) and joins 0 / 10.4 ms:",
          fmt([(BQ[i] + BH[i]) / (budget(i) - FA[i] - OTH[i]) * 1e3 for i in range(3)]), ";",
          fmt([(BQ[i] + BH[i]) / (budget(i) - FA[i] - OTH[i] - 10.4) * 1e3 for i in range(3)]))
    print("  multi-engine + k positions: rate(k) = min(R_bus, cpu(k) + gpu(k)); cpu = min(cpu_bus, C/c(k)), gpu = g/cg(k)")
    for Rb, g, eg, lab in ((41.3, 21.5, 1.0, "R 41.3, g 21.5, two launches per extra position (cg 2.0, R75)"),
                           (46.5, 21.5, 0.25, "R 46.5, g 21.5, cg 1.25 (memo-12 centre, never built)")):
        print("  --", lab)
        for k in (1, 2, 3, 4):
            p, tn = [], []
            for i in range(3):
                C = BQ[i] / KQ[i] * 1e3                      # CPU compute rate GB/s at 1,555, no-sub
                rate = min(Rb, min(Rb - g / (1 + eg * (k - 1)), C / (1 + 0.625 * (k - 1))) + g / (1 + eg * (k - 1)))
                ms = (BQ[i] + BH[i]) / rate * 1e3 + 10.4 + (FA[i] + OTH[i]) * k
                p.append(ms); tn.append(ms / budget(i))
            print(f"    k={k}: pass {fmt(p)} | tau needed {fmt(tn, 2)} | chain a needed {fmt([need_a(tn[i], k) for i in range(3)], 2)}")

    print("\n== 3. runtime re-encoding to b bits (bytes of the Q4_0 mat-vecs x b/4.5; head kept) ==")
    for f, fn in ((F_CAP, "1,555 cap"), (F_FREE, "uncapped")):
        for s in (1.0, 0.75, 0.5, 0.25):
            need = []
            for i in range(3):
                b = None
                for bb in [x / 100 for x in range(450, 49, -1)]:
                    if pass_ms(i, 1, f=f, bytes_q=bb / 4.5, s=s) <= budget(i): b = bb; break
                need.append(b)
            at3 = [toks(i, pass_ms(i, 1, f=f, bytes_q=3.0 / 4.5, s=s)) for i in range(3)]
            at2 = [toks(i, pass_ms(i, 1, f=f, bytes_q=2.0 / 4.5, s=s)) for i in range(3)]
            print(f"  {fn}, kernel s={s}: bits needed {fmt(need, 2)} | tok/s at 3.0 bpw {fmt(at3, 2)} | at 2.0 bpw {fmt(at2, 2)}")
    print("  with a k=2 chain on top (e 0.625, a 0.5 / 0.8), uncapped, s 0.75, 3.5 bpw:",
          fmt([toks(i, pass_ms(i, 2, f=F_FREE, bytes_q=3.5 / 4.5, s=0.75) / tau_chain(0.5, 2)) for i in range(3)], 2), ";",
          fmt([toks(i, pass_ms(i, 2, f=F_FREE, bytes_q=3.5 / 4.5, s=0.75) / tau_chain(0.8, 2)) for i in range(3)], 2))

    print("\n== 4. summary: per-position floor and break-even by clock state ==")
    STATES = (("1,555 cap", 1555.0), ("1,785 state", (3 * 1881 + 1785) / 4.0), ("2,150 state", (3 * 2227 + 2150) / 4.0), ("uncapped", F_FREE))
    for e, eh in ((0.625, 0.8), (0.45, 0.6)):
        for sn, f in STATES:
            cl = F_CAP / f
            marg = [KQ[i] * cl * e + KH[i] * cl * eh + (FA[i] + OTH[i]) * cl for i in range(3)]   # ms per extra position, compute side
            emax = [(budget(i) - KH[i] * cl * eh - (FA[i] + OTH[i]) * cl) / (KQ[i] * cl) for i in range(3)]
            best = []
            for i in range(3):
                b = min(((need_a(pass_ms(i, k, e, eh, f) / budget(i), k) or 9, k) for k in range(2, 17)))
                best.append(f"a>={b[0]:.2f} at k={b[1]}, tau>={pass_ms(i, b[1], e, eh, f) / budget(i):.2f}" if b[0] < 9 else "none")
            print(f"e={e} {sn}: k=1 tok/s {fmt([toks(i, pass_ms(i, 1, e, eh, f)) for i in range(3)], 2)} | marginal ms per extra position {fmt(marg)}"
                  f" (budget {fmt([budget(i) for i in range(3)])}) | e that puts the marginal on the budget {fmt(emax, 2)} | cheapest chain: " + " ; ".join(best))
    print("tau needed at k = 2 / 4 / 8, e 0.625:")
    for sn, f in STATES:
        print(f"  {sn}: " + " | ".join(fmt([pass_ms(i, k, 0.625, 0.8, f) / budget(i) for i in range(3)], 2) for k in (2, 4, 8)))
    print("clock check, model graph ms at the 2,150 state vs device rows (thin: 7 / 10 / 4 tokens) 145.1 / 156.1 / 148.2:",
          fmt([pass_ms(i, 1, f=(3 * 2227 + 2150) / 4.0) for i in range(3)]))

def soc_pass(i, k, Rb, g_bus, g_arith, eg, joins_ms, e=0.625):
    """CPU + GPU on disjoint rows, k positions. GPU rate = min(bus share, arithmetic / (1 + eg (k-1))); CPU takes the rest of the
    bus up to its own arithmetic at the 1,555 cap (no coupling term: optimistic)."""
    gpu = min(g_bus, g_arith / (1 + eg * (k - 1)))
    cpu = min(Rb - gpu, R_CPU, BQ[i] / KQ[i] * 1e3 / (1 + e * (k - 1)))
    return (BQ[i] + BH[i]) / (cpu + gpu) * 1e3 + joins_ms + (FA[i] + OTH[i]) * k

def section5():
    print("\n== 5. prices of the scouted paradigms (memo-18) ==")
    TAU2 = (1.326, 1.448, 1.385)          # tokens per pass at width 2, trained head (*host*, tom-head.md; DeepSeek est.)
    G = 2.6                               # ms per head evaluation
    S2150 = (3 * 2227 + 2150) / 4.0
    for lab, f in (("cap", F_CAP), ("2,150", S2150), ("uncapped", F_FREE)):
        w1 = [toks(i, pass_ms(i, 1, f=f)) for i in range(3)]
        for e in (0.5, 0.625, 0.75):
            w2 = [toks(i, pass_ms(i, 2, e, 0.8, f, draft_ms=G) / TAU2[i]) for i in range(3)]
            print(f"S1 width 2, measured heads, {lab}, e={e}: {fmt(w2, 2)}   (width 1: {fmt(w1, 2)})")
    print("S14 non-identical acceptance 0.8, width 2, cap:", fmt([toks(i, pass_ms(i, 2) / 1.8) for i in range(3)], 2))
    for lab, Rb, gb, ga, eg, j in (("S4 width 1, upstream kernel, 64 joins", 41.3, 21.5, 21.5, 1.0, 10.4),
                                   ("S4 width 1, upstream kernel, one launch per token (F)", 41.3, 21.5, 21.5, 1.0, 0.3),
                                   ("S4 width 1, MNN-class kernel (2.2 x 18.3 GB/s arithmetic), F, bus 46.5", 46.5, 26.0, 40.3, 1.0, 0.3)):
        print(lab + ":", fmt([toks(i, soc_pass(i, 1, Rb, gb, ga, eg, j)) for i in range(3)], 2))
    for lab, Rb, gb, ga, eg, j in (("S4+S1 width 2, upstream kernel two launches, 64 joins", 41.3, 21.5, 21.5, 1.0, 10.4),
                                   ("S4+S1 width 2, MNN-class, two launches, 64 joins, bus 41.3", 41.3, 21.5, 40.3, 1.0, 10.4),
                                   ("S4+S1 width 2, MNN-class, F, bus 46.5", 46.5, 26.0, 40.3, 1.0, 0.3)):
        p = [soc_pass(i, 2, Rb, gb, ga, eg, j) + G for i in range(3)]
        print(lab + f": pass {fmt(p)} | measured heads {fmt([toks(i, p[i] / TAU2[i]) for i in range(3)], 2)}"
              f" | chain a for 12: {fmt([need_a(p[i] / budget(i), 2) for i in range(3)], 2)}")
    for lab, b, s in (("S7 lossless, bytes x 0.91, free decoder", 0.91, 1.0), ("S9 3-bit file 3.44 bpw, LUT s 0.75", 3.44 / 4.5, 0.75),
                      ("S9 3-bit file, U2's kernel s 1.25", 3.44 / 4.5, 1.25), ("S9 2-bit-class file b 0.66, U2's kernel s 0.9", 0.66, 0.9),
                      ("S9 2-bit-class file b 0.66, s 0.5", 0.66, 0.5), ("S9 retrained 2-bit b 0.5, s 0.5", 0.5, 0.5)):
        print(lab + ": cap", fmt([toks(i, pass_ms(i, 1, bytes_q=b, s=s)) for i in range(3)], 2), "| uncapped",
              fmt([toks(i, pass_ms(i, 1, f=F_FREE, bytes_q=b, s=s)) for i in range(3)], 2))

if __name__ == "__main__":
    section5()
