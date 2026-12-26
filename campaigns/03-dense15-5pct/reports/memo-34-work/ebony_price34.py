#!/usr/bin/env python3
"""memo-34 (ebony): price of P8 (C8 + protected columns) and of a gated second column. Everything printed is *estimated*.
Base = lead_r88_reprice.py's lane centres in tok/s (width 1, 4 joins per layer, 56.6 us, shortlist head HS / today's head after the median factor),
rebased to 30 us joins (R89 S, *device*). Bodies and rates: memo-32 / R87. Perfect balance between engines is assumed: a ceiling. Run: python3 -I -B ebony_price34.py"""
S = ("Yi", "Llama-2", "DeepSeek"); body = (3.11, 3.64, 3.42); w = (5.53, 6.47, 6.08); joins = (128, 128, 120)
HS = {"45.2": (11.28, 9.67, 10.13), "Pb": (9.62, 9.13, 8.81), "res": (8.41, 8.16, 7.76)}          # centres with the shortlist head
TH = {"45.2": (9.99, 8.69, 8.56), "Pb": (8.59, 8.21, 7.53), "res": (7.48, 7.32, 6.59)}              # today's head, after the median factor
rate = {"45.2": (45.2,) * 3, "Pb": (37.2, 42.1, 38.0), "res": (32.4, 37.5, 33.4)}
med = (10.58 / 11.28, 8.87 / 9.67, 9.33 / 10.13); cap = {"45.2": 121., "Pb": 105., "res": 92.}       # G weights/s, both engines; 121 and 92 memo-32, 105 = midpoint, assumed
fmt = lambda v: " / ".join(f"{x:5.2f}" for x in v)
for r in HS:
    print(f"rates {r}")
    for name, src, m in (("today's head", TH, 1), ("shortlist head", HS, 2)):
        for b, k in ((1, 1.0), (.791, 1.1), (.791, 1.3), (.70, 1.1), (.60, 1.1)):
            out = []
            for i in range(3):
                mf = 1 if m == 1 else med[i]; ms = 1000 / (src[r][i] * mf); q = 1 / med[i]
                old = body[i] / rate[r][i] * 1000
                new = max(old * b, 0 if b == 1 else w[i] / cap[r] * 1000 * k)
                out.append(1000 / (ms - (old - new) * q - joins[i] * .0266 * q))
            print(f"  {name:15s} body bytes x {b:5.3f} kernel x {k:.1f}: {fmt(out)}")
print("gated second column: speed-up over width 1 = (1 + c p) / (1 + c (C2 - 1)); c = share of steps with a confident guess, p = its hit rate, C2 = cost of a width-2 pass")
for C2 in (1.35, 1.45, 1.6):
    print(f"  C2 {C2}: " + "  ".join(f"c {c} p {p}: {(1 + c * p) / (1 + c * (C2 - 1)):.3f}" for c, p in ((1, .39), (1, .53), (.3, .9), (.4, .85), (.5, .8), (.6, .75))))
