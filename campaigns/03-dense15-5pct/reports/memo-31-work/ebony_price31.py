#!/usr/bin/env python3
"""memo-31, Ebony: rough prices for K1g (hole-proof strips) and W2b (width 2 on idle arithmetic).
All outputs *estimated*. Inputs are *device* (R85, R86, R81 base arm) or *host* (tokens per pass, memo-21) as marked.
Loads no model. K1g uses Bonnie's table model unchanged (memo-30-work/bonnie_r86_table.py). Run: python3 ebony_price31.py"""
import importlib.util, io, contextlib, os
H = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("t", os.path.join(H, "..", "memo-30-work", "bonnie_r86_table.py"))
t = importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(t)
N = ("Yi", "Llama-2", "DeepSeek")
f3 = lambda v: " / ".join(f"{x:.2f}" for x in v)

# ---- 0. the four R86 cells read as bus traffic (device inputs) ----
B_TOUCH = (4 + 32 * 0.6) / 36                      # touched share of a strip at keep 0.6 (memo-05 T7, exact count)
print(f"touched share at keep 0.6: {B_TOUCH:.4f}")
for lab, cpu, gpu in (("Z alone, 2,419", 17.874, 0), ("Z alone, 1,881", 16.949, 0), ("P row beside K1, 2,419", 12.95, 24.23),
                      ("P row beside k1zm", 11.87, 23.93), ("R84 A2, slow GPU strip (share 0.34)", 16.61, None)):
    de = cpu / B_TOUCH
    print(f"  {lab:38s} CPU touched {cpu:6.2f} -> pass rate {de:5.2f} GB/s dense-equivalent" + (f"; + GPU {gpu:.2f} = {de + gpu:.1f} (bus sum 45.2, R76)" if gpu else ""))
print("  dense kernels in the same Z cells: b1s 25.76, read 24.60 GB/s")
assert abs(12.95 / B_TOUCH + 24.23 - 44.33) < 0.1   # self-check of the arithmetic above

# ---- 1. K1g: CPU strip rate beside the GPU, Bonnie's model unchanged ----
def lane(k1, s2=True, join=None):
    v, c = t.stack(kg_s2=1.614, kg_m=2.581, z=0.934, p_k1=k1, p_gpu=24.23, j_void=True, join=join)
    kw = c[1][1] if s2 else c[0][1]
    o = t.M.run(kw); return o["2,150"], o["1,555"]
print("\nK1g on the lane (S2 kg 1.61 on the GPU, launched joins as the table prices them); CPU strip rate beside the GPU, GB/s touched")
base = lane(12.95)
for k1 in (12.95, 15.0, 17.0, 19.0, 21.0):
    a, b = lane(k1)
    print(f"  K1 {k1:5.2f}: 2,150 {f3(a[0])} (slowest {min(a[0]) - min(base[0][0]):+.2f}) | 1,555 {f3(b[0])}")
print("  compute bound of K1 from Z (>= 16.95 at 1,881 scaled by clock): 2,150 >= %.1f, 1,555 >= %.1f GB/s touched" % (16.949 * 2150 / 1881, 16.949 * 1555 / 1881))

# ---- 2. W2b on the dense lane ----
Q4 = (3.114, 3.643, 3.415)                         # body GB (FFN + projections, bottlenecks memo, estimated from shapes)
HEAD = (9.8, 4.9, 15.6)                            # head ms on the CPU (memo-20's value)
SER15 = (6.4 + 2.8, 8.1 + 3.8, 6.6 + 3.6)          # flash attention + other ops at 1,555 (device, R81 base arm)
OUT = (6.4, 9.9, 9.0)                              # outside the graph without token-1 excess (device, R81; PD start assumed)
ACC = {"set, rule T": (0.359, 0.450, 0.472), "scored prompt, host text": (0.524, 0.333, 0.391), "heads only": (0.31, 0.40, 0.43)}
CAP = lambda mhz: 4.2 * mhz * 1e6 / 4.14 * 18 / 1e9  # b1s arithmetic capacity GB/s: 4.14 cycles per block (device, R85), 3 A78 + X1 as 4.2
def w2(i, mhz, tok1, acc, a, cg, bus=45.2, gpu=24.23, jx=1.0):
    ser = SER15[i] * 1555 / mhz
    body1 = Q4[i] / 44.0 * 1e3
    joins = tok1 - body1 - HEAD[i] - ser - OUT[i]
    cpu2 = min(CAP(mhz) / a, bus - gpu / cg); rate2 = min(bus, cpu2 + gpu / cg)
    p = Q4[i] / rate2 * 1e3 + joins * jx + ser * 1.55 + HEAD[i] * (1 + acc)
    return p / (1 + acc) + OUT[i], joins
d0 = lane(12.95, s2=False)
print("\nW2b on the dense lane (GPU dense rows, launched joins). Base from the table: 2,150 %s | 1,555 %s" % (f3(d0[0][0]), f3(d0[1][0])))
print("  implied join ms per token at 2,150: " + f3([w2(i, 2150, d0[0][1][i], 0, 1, 1)[1] for i in range(3)]))
for mhz, d in ((2150, d0[0]), (1555, d0[1])):
    for a in (1.5, 1.75):
        for cg, jx in ((1.5, 1.0), (2.0, 1.5)):
            for lab, acc in ACC.items():
                r = [1e3 / w2(i, mhz, d[1][i], acc[i], a, cg, jx=jx)[0] for i in range(3)]
                print(f"  {mhz} a {a} cg {cg} {lab:26s} {f3(r)}  delta {f3([r[i] - d[0][i] for i in range(3)])}")

# ---- 3. W2b on the CPU alone (R86 part 2, device: b1s decode) ----
T1 = (1e3 / 7.55, 1e3 / 6.44, 1e3 / 6.53); MHZ = (2227, 1881, 1881); OUTC = (10.0, 16.6, 16.0)
print("\nW2b on the CPU alone, at the clocks of R86 part 2 (2,227 / 1,881 / 1,881)")
for a in (1.5, 1.75):
    for lab, acc in ACC.items():
        r = []
        for i in range(3):
            ser = SER15[i] * 1555 / MHZ[i]; body = T1[i] - HEAD[i] - ser - OUTC[i]; B = Q4[i] / body * 1e3
            p = body * max(1.0, B * a / CAP(MHZ[i])) + ser * 1.55 + HEAD[i] * (1 + acc[i])
            r.append(1e3 / (p / (1 + acc[i]) + OUTC[i]))
        print(f"  a {a} {lab:26s} {f3(r)}  delta {f3([r[i] - 1e3 / T1[i] for i in range(3)])}")

# ---- 4. the same two levers on Bonnie's memo-31 stacks (bonnie_lane31.py loaded unchanged; her join tail is in) ----
sb = importlib.util.spec_from_file_location("b31", os.path.join(H, "bonnie_lane31.py")); b31 = importlib.util.module_from_spec(sb)
with contextlib.redirect_stdout(io.StringIO()): sb.loader.exec_module(b31)
print("\nK1g on Bonnie's memo-31 stacks (c = dense GPU rows + strips, d = c + S2)")
ref = {}
for kind in "bcd":
    for lab, kw in (("as measured (K1 12.95 beside, 17.41 alone)", {}), ("K1g 16.5 beside, 19.4 alone", dict(k1b=16.5, k1a=19.4)), ("K1g 19.0 beside, 19.4 alone", dict(k1b=19.0, k1a=19.4))):
        if kind == "b" and kw: continue
        c = b31.stack(kind); c.update(kw); a, z = b31.toks(c, "2150")[0], b31.toks(c, "1555")[0]
        if not kw: ref[kind] = (a, z)
        print(f"  ({kind}) {lab:44s} 2,150 {f3(a)} (slowest {min(a) - min(ref[kind][0]):+.2f}) | 1,555 {f3(z)}")
assert all(abs(x - y) < 0.006 for x, y in zip(ref["d"][0], (9.30, 8.15, 8.05))), ref["d"]     # her centre row
print("\nW2b on Bonnie's stack (b) (dense GPU rows, her join tail)")
for mhz, k in ((2150, 0), (1555, 1)):
    base = ref["b"][k]; ms = [1e3 / x for x in base]
    print(f"  {mhz} base {f3(base)}; implied join ms {f3([w2(i, mhz, ms[i], 0, 1, 1)[1] for i in range(3)])}")
    for a, cg, jx in ((1.5, 1.5, 1.0), (1.75, 1.5, 1.0), (1.75, 2.0, 1.5)):
        for lab, acc in ACC.items():
            r = [1e3 / w2(i, mhz, ms[i], acc[i], a, cg, jx=jx)[0] for i in range(3)]
            print(f"    a {a} cg {cg} {lab:26s} {f3(r)}  delta {f3([r[i] - base[i] for i in range(3)])}")
