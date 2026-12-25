#!/usr/bin/env python3
"""R88 re-pricing (lead): Bonnie's memo-33 model with R88's measured join and CPU second column. Everything printed is *estimated*; Yi / Llama-2 / DeepSeek.
Run from this folder: python3 -B lead_r88_reprice.py"""
import bonnie_perpass33 as b
b.selftest()
f = lambda x: " / ".join("  - " if v is None else f"{v:.2f}" for v in x)
R = range(3)
# R88 (*device*): two positions / one, four big cores alone: 1.449 at row length 4096, 1.721 at 11008.
# Byte share of the long rows (FFN down) per layer, from shapes; attention rows are 4096 long and priced as the tall shape (not measured).
att, ffn = (4096*4096*2 + 2*4096*512, 4*4096**2, 4*4096**2), 11008*4096
w = [ffn / (a + 3*ffn) for a in att]
c = [1.449*(1-x) + 1.721*x for x in w]
model = [b.cpu_rate(i, 1) / b.cpu_rate(i, 2) for i in R]
print("long-row share", f(w), "| CPU body cost of a second position: measured", f(c), "| memo-33's model", f(model))
def cpu(i, tau, cost, hs=False):
    p0, head, out = b.P0(i, "45.2", "0", 2, lane=False, hs=hs)
    p0 += b.BQ[i] * 1e3 * (cost / b.cpu_rate(i, 1) - 1 / b.cpu_rate(i, 2))
    return 1e3 / (p0 / tau + head + out)
assert all(abs(cpu(i, 1.4, model[i]) - b.toks(i, "45.2", "0", 2, 1.4, lane=False)) < 1e-9 for i in R)
for n, t in (("scored prompt", (1.524, 1.333, 1.391)), ("set", (1.359, 1.450, 1.472)), ("every guess right", (2.0,)*3)):
    print(f"CPU path, width 2, {n}: model {f([cpu(i, t[i], model[i]) for i in R])} | R88 cost {f([cpu(i, t[i], c[i]) for i in R])} | worst shape everywhere 1.721 {f([cpu(i, t[i], 1.721) for i in R])}")
def need(i, rk, cg, us):
    return b.solve_p(lambda p: b.tau_of(p, 1), b.need_tau(i, rk, "ff", 2, g=b.G_LAYER, hs=True, cg=cg, jus=us/1e3))
print("first-guess acceptance needed at width 2 (layer, shortlist head, one join per FFN); CPU inputs of memo-33 unchanged")
for rk in ("45.2", "Pb"):
    for us in (230, 56.6):
        print(f"  {rk:>4} join {us:5.1f} us: " + " | ".join(f"cg {g}: {f([need(i, rk, g, us) for i in R])}" for g in (1.2, 1.35, 1.7, 2.1, 3.3)))
# The lane with R88's CPU increments: the second position adds its measured extra time per byte (alone) to the CPU's time beside the GPU
# (width 2 side by side was not measured); the GPU's time grows by cg; perfect balance; no bus freed for the other engine.
alone1 = [1 / ((1-x) / 24.95 + x / 24.12) for x in w]      # width-1 GB/s alone, mean of both halves (*device*)
def lane2(i, rk, cg):
    S = b.RATES[rk][i]; rc = b.D3[i] * S / b.RATES["Pb"][i]
    return 1 / (1/rc + (c[i] - 1) / alone1[i]) + (S - rc) / cg
orig = b.lane_rate
def patched(cg): b.lane_rate = lambda i, rk, wd, **k: (lane2(i, rk, cg),) if wd == 2 else orig(i, rk, wd)
print("the same need with R88's CPU increments in the lane ('-' = not reachable with every guess right)")
for rk in ("45.2", "Pb"):
    out = []
    for g in (1.0, 1.2, 1.35, 1.7):
        patched(g); out.append(f"cg {g}: {f([need(i, rk, g, 56.6) for i in R])}")
    print(f"  {rk:>4} join  56.6 us: " + " | ".join(out))
print("tok/s of the lane at width 2, join 56.6 us, shortlist head, layer accepted at 0.342 / 0.534 / 0.387 (measured, *host*) and at 0.68 on all three, before memo-32's median factor")
for rk in ("45.2", "Pb"):
    for g in (1.2, 1.35, 1.7):
        patched(g)
        print(f"  {rk:>4} cg {g}: " + " | ".join(f([b.toks(i, rk, "ff", 2, b.tau_of(p[i], 1), g=b.G_LAYER, hs=True, jus=0.0566) for i in R]) for p in ((0.342, 0.534, 0.387), (0.68,)*3)))
b.lane_rate = orig
print("lane at width 1 (no draft), shortlist head: 4 joins per layer | one per FFN, join 56.6 us, before | after the median factor")
for rk in ("45.2", "Pb", "res"):
    r = [[b.toks(i, rk, j, 1, 1.0, hs=True, jus=0.0566) for i in R] for j in ("4", "ff")]
    print(f"  {rk:>4}: " + " | ".join(f(x) + " -> " + f([a*m for a, m in zip(x, b.MEDX)]) for x in r))
print("the same lane at width 1 with today's head, 4 joins per layer, join 56.6 us, after the median factor (stage 2 as designed: no FF, no shortlist head)")
for rk in ("45.2", "Pb", "res"):
    print(f"  {rk:>4}: " + f([b.toks(i, rk, "4", 1, 1.0, jus=0.0566) * b.MEDX[i] for i in R]) + " ; with launched joins (0.23 / 0.44 ms) " + f([b.toks(i, rk, "4", 1, 1.0) * b.MEDX[i] for i in R]))
