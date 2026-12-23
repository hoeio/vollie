#!/usr/bin/env python3
"""memo-28 (lead): the new parts TOGETHER, which no lane priced. Loads bonnie_price28.py unchanged; every output *estimated*.
S2 = lane B's GPU form at kg; K1 rate = lane D's k1zm at touched GB/s; joins: measured | padded chain (lane C, flat 34 / 68 us) | F.
gbus lowered to what S2 can use hands the rest of the 45.2 bus sum to the CPU ("rebalanced"); otherwise the CPU is capped at 20.7 beside the GPU."""
import importlib.util, os
h = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("p28", os.path.join(h, "bonnie_price28.py")); A = importlib.util.module_from_spec(s); s.loader.exec_module(A)
A.demo()
chain = lambda us: dict(Lwarm=us / 1e3, Lcold=us / 1e3, Eg=0.0, slack=0.0, H=0.0, cold=())
joins = (("measured joins", {}), ("chain 68 us", chain(68)), ("chain 34 us", chain(34)), ("F", dict(A.FJ, cold=())))
print("tok/s Yi / Llama-2 / DeepSeek at 2,150 | 1,555 | 1,420+GPU 676; all *estimated*; AS + KS, head CPU + H1, PD start")
base = A.ev(A.X("as", ks=True))["2,150"][0]
assert all(abs(x - y) < 0.006 for x, y in zip(base, (10.23, 9.03, 8.90))), base      # reproduces lane A
for kg in (None, 1.5, 1.1):
    for k1 in (16.6, 20.8, 25.0):
        for jl, j in joins:
            c = dict(k1r=k1, **j)
            if kg: c.update(s2_kg=kg)
            A.line(f"GPU {'dense rows' if not kg else 'S2 kg %.1f' % kg}, K1 {k1}, {jl}", A.ev(A.X("as", ks=True, **c)))
print("rebalanced bus (GPU share 21.5, CPU up to 23.7), S2 kg 1.5:")
for k1 in (20.8, 25.0):
    for jl, j in joins: A.line(f"K1 {k1}, {jl}", A.ev(A.X("as", ks=True, k1r=k1, s2_kg=1.5, gbus=21.5, **j)))
