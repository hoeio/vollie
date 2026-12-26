#!/usr/bin/env python3
"""memo-34 shared price model (Bonnie owns it; Ebony and Tom attack it). Every output is *estimated*; Yi / Llama-2 / DeepSeek.
ms/token = f x ((body(w) + joins + serial(w) + draft) / tau + head).  body = B / (GPU + CPU), perfect split, times BAL.
GB/s are FILE-equivalent (bytes of Q4_0 body finished per second). An engine is held by its bytes or by its products, whichever is slower.
Run: python3 -I -B model34.py"""
M = ("Yi", "Llama-2", "DeepSeek"); R = range(3)
B = (3.114, 3.643, 3.415); W = tuple(b / .5625 for b in B)      # GB; G weights
HEAD = ((10.2, 5.15, 15.7), (11.9, 5.9, 18.9)); SER = ((9.6, 11.4, 11.9), (11.2, 13.0, 13.8)); F = (1.043, 1.042, 1.055)   # *device*, Tom, R89 T runs: cool | hot
NJ = (128, 128, 120); JUS = .030                                # spin join, *device* probe R89; never held in a decode (R90 tests it)
HS = (55 / 215, 39 / 108, 75 / 344)                             # shortlist head, costs 1.4 to 2.0 perplexity points (*host*, memo-30)
SW = 1.8                                                        # serial terms at width 2 / width 1. NOT measured: Tom's count from the graph (he withdrew 1.3)
BAL = 1.05                                                      # split never perfect: judged, R90 will show
# state: GPU GB/s at w1 beside the CPU | GPU products G/s (from R89's w2 cells) | dense CPU beside | CPU products, one-row, beside | the same, four-row | hot serial
ST = {"cool 840": (23.0, 78., 19.3, 43., 55.5, 0),               # *device* tall 23.1 + 18.8; w2 22.9 alone; CPU w2 12.4/11.1 beside; four-row by Tom's A78 count, 1.33 x one-row: 16 tall, 14.5 wide, *estimated* (first version had 19)
      # cool is EXTRAPOLATED: R89 ran side by side at 676 (tall) and 491 to 540 MHz (Ebony, objection C)
      "warm 676": (21.0, 66., 19.0, 43., 55.5, 0),
      "hot ~500": (16.2, 48., 17.0, 38., 49., 1)}               # *device* wide 16.9 / 13.0 at 491; R87 res 14.8 + 17; four-row x 0.88 for the clock
BUS = 45.2
SKIP2 = 13.0                                                    # file GB/s beside the GPU, skipping at two positions. Tom: 12 to 17 with one union walk (tom_k1zm2_34.c, ZIP + SDOT, never on the phone); 12.5 with K1 run twice.
                                                                # The first versions had min(touched/.84, 43 G/.64) = 18.9, one-row dot products without the cost of the gather
def body(i, st, w=1, cpu="row", bits=1.0, kc=1.0, touched=None, gbits=None):
    """bits: bytes / Q4_0 bytes; kc: arithmetic of the kernel / the 4-bit one; touched: K1 GB/s touched beside the GPU, keep 0.6 (0.6425 of bytes)"""
    g, gp, c, p1, p4, _ = ST[st]
    prod = lambda p: p * .5625 / w / kc                         # GB/s of file bytes if only products bind
    G = min(g / (gbits or bits), prod(gp))
    C = min(c / bits, prod(p4 if cpu == "4row" else p1)) if touched is None else touched / .6425 if w == 1 else SKIP2 * (.88 if ST[st][5] else 1)  # skip at w2: Tom's count; bytes do not bind
    load = G * (gbits or bits) + (C * bits if touched is None else C * (.84 if w == 2 else .6425))
    s = min(1.0, BUS / load); return B[i] / ((G + C) * s) * 1e3 * BAL
def tok(i, st, tau=1.0, w=1, hs=False, draft=0.0, sw=SW, **k):
    h = ST[st][5]; hd = HEAD[h][i] * (HS[i] if hs else 1)
    return 1e3 / (F[i] * ((body(i, st, w, **k) + NJ[i] * JUS + SER[h][i] * (sw if w == 2 else 1) + draft) / tau + hd))
def need(i, st, **k):
    lo, hi = 1.0, 4.0
    for _ in range(40): m = (lo + hi) / 2; lo, hi = (m, hi) if tok(i, st, m, **k) < 12 else (lo, m)
    return hi
f = lambda v: " / ".join(f"{x:5.2f}" for x in v)
# tau, *host*. set: 3,487 / 3,597 / 2,698 pairs, 1,500-prompt heads for both texts (the 3,000-prompt Llama-2 head: 1.476 set, 1.231 phone); phone text: 31 pairs, the text the phone itself wrote (R81)
TAU = {"set": (1.359, 1.450, 1.472), "phone": (1.524, 1.280, 1.455)}
T24 = {"set": (1.359, 1.530, 1.472), "phone": (1.524, 1.391, 1.455)}
ROADS = {"lane, dense (R90 passes)": {}, "Tom: K1 skip as measured, 13.5 touched": dict(touched=13.5), "Tom: K1 + prefetch, 17.5 touched (his pass line)": dict(touched=17.5),
         "Ebony: P8, kernel x 1.1": dict(bits=.791, kc=1.1), "Ebony: P8, kernel x 1.3": dict(bits=.791, kc=1.3),
         "Bonnie: width 2, today's CPU kernel": dict(w=2), "Bonnie: width 2, four-row kernel": dict(w=2, cpu="4row"),
         "pair: skip 17.5 on CPU rows + P8 x 1.1 on GPU rows": dict(touched=17.5, gbits=.791, kc=1.1), "pair: width 2 four-row + P8 x 1.1": dict(w=2, cpu="4row", bits=.791, kc=1.1), "pair: width 2 + skip (union walk, 13 GB/s)": dict(w=2, touched=17.5)}
if __name__ == "__main__":
    imp = [B[i] / ((1e3 / t) / F[i] - SER[0][i] - HEAD[0][i]) * 1e3 for i, t in enumerate((7.55, 6.44, 6.53))]
    assert all(26.5 < x < 30 for x in imp), imp                 # today's decode implies the CPU rate that was measured alone (27 to 30)
    print("CPU-only body rate implied by today's decode:", f(imp), "GB/s; products both engines, G/s (one-row | four-row): " + ", ".join(f"{s} {v[1]+v[3]:.0f} | {v[1]+v[4]:.0f}" for s, v in ST.items()))
    for st in ST:
        print(f"== {st}")
        for n, k in ROADS.items():
            if k.get("w") == 2:
                for tn, t in (("set", TAU), ("phone", TAU)):
                    print(f"  {n:<48s} tau {tn:<5s} {f([tok(i, st, t[tn][i], draft=1.9, **k) for i in R])} | + HS {f([tok(i, st, t[tn][i], hs=True, draft=1.9, **k) for i in R])} | tau needed (HS) {f([need(i, st, hs=True, draft=1.9, **k) for i in R])}")
            else: print(f"  {n:<48s}           {f([tok(i, st, **k) for i in R])} | + HS {f([tok(i, st, hs=True, **k) for i in R])}")
    print("== serial terms at width 2 (cool, four-row, HS): set | phone")
    for sw in (1.3, 1.8, 2.0): print(f"  SW {sw}: " + " | ".join(f([tok(i, "cool 840", TAU[t][i], w=2, cpu="4row", hs=True, draft=1.9, sw=sw) for i in R]) for t in ("set", "phone")))
    print("== CPU alone, no lane, does not depend on R90. File GB/s: one-row w2 16.2 (*device* tall 17.2, wide 14.1); four-row w2 21.6 (x 1.33, *estimated*; exact b1s-style k2 17.7)")
    def cpu(i, r, tau, w=2, dr=1.9, hs=False): return 1e3 / (F[i] * ((B[i] / r * 1e3 + SER[0][i] * (SW if w == 2 else 1) + (dr if w == 2 else 0)) / tau + HEAD[0][i] * (HS[i] if hs else 1)))
    assert all(abs(cpu(i, imp[i], 1.0, w=1) - t) < .01 for i, t in enumerate((7.55, 6.44, 6.53)))
    for r in (16.2, 17.7, 21.6): print(f"  {r:4.1f} GB/s: " + " | ".join(f"{n} {f([cpu(i, r, t[i]) for i in R])}, HS {f([cpu(i, r, t[i], hs=True) for i in R])}" for n, t in TAU.items()))
    print("== what the CPU rate at width 2 buys (cool | warm | hot, HS, phone tau; last column T24 + rule T on Llama-2 only)")
    keep = dict(ST)
    for c in (12.1, 13.2, 15.6, 18, 22):
        for st in ST: ST[st] = keep[st][:4] + (c * 2 / .5625 * (.88 if st[0] == "h" else 1),) + keep[st][5:]
        print(f"  {c:4.1f} GB/s: " + " | ".join(f([tok(i, st, TAU["phone"][i], w=2, cpu="4row", hs=True, draft=1.9) for i in R]) for st in ST) + " | " + ", ".join(f"{tok(1, st, T24['phone'][1], w=2, cpu='4row', hs=True, draft=6.5):.2f}" for st in ST) + " | tau needed " + " | ".join(f([need(i, st, w=2, cpu="4row", hs=True, draft=1.9) for i in R]) for st in ST))
    ST.update(keep)
    print("== skipping + two positions + HS, phone tau, by CPU rate (cool | warm | hot; last: T24 on Llama-2)")
    for SKIP2 in (12.0, 12.5, 13.0, 15.0, 16.0, 17.0, 18.5):
        k = dict(w=2, touched=17.5, hs=True)
        print(f"  {SKIP2:4.1f} GB/s: " + " | ".join(f([tok(i, st, TAU["phone"][i], draft=1.9, **k) for i in R]) for st in ST) + " | " + ", ".join(f"{tok(1, st, T24['phone'][1], draft=6.5, **k):.2f}" for st in ST))
    print("  bus full (45.2) whatever the kernels: " + f([1e3 / (F[i] * ((B[i] / BUS * 1e3 + NJ[i] * JUS + SER[0][i] * SW + 1.9) / TAU["phone"][i] + HEAD[0][i] * HS[i])) for i in R]))
