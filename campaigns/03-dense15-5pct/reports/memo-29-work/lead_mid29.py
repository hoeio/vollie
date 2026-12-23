#!/usr/bin/env python3
"""memo-29, lead: LV and DT on the middle stacks lane B's table left out. Loads ebony_price29.py unchanged; all *estimated*.
Run: python3 -I -B lead_mid29.py"""
import contextlib, importlib.util, io, os
h = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("e29", os.path.join(h, "ebony_price29.py"))
E = importlib.util.module_from_spec(s)
with contextlib.redirect_stdout(io.StringIO()): s.loader.exec_module(E)
MID = (("dense GPU rows, K1 20.8, chain 34 us", dict(k1r=20.8, **E.chain(34))),
       ("S2 kg 1.67, K1 20.8, chain 34 us", dict(s2_kg=1.67, k1r=20.8, **E.chain(34))),
       ("S2 kg 1.5, K1 16.6 (measured), chain 34 us", dict(s2_kg=1.5, **E.chain(34))),
       ("S2 kg 1.5, K1 20.8, chain 34 us", dict(s2_kg=1.5, k1r=20.8, **E.chain(34))),
       ("S2 kg 1.3, K1 20.8, chain 34 us", dict(s2_kg=1.3, k1r=20.8, **E.chain(34))))
ref = E.run(MID[3][1])["2,150"][0]
assert all(abs(x - y) < 0.006 for x, y in zip(ref, (14.79, 12.13, 11.65))), ref   # memo-28 lead-combo28-out.txt
print("tok/s Yi / Llama-2 / DeepSeek at 2,150 | 1,555 | 1,420+GPU 676; all *estimated*")
for lab, c in MID:
    print(lab)
    for l, f, dd in (("base", None, 0), ("LV f 1.0 (reorder only)", 1.0, 0), ("LV f 0.7", .7, 0), ("LV f 0.5", .5, 0),
                     ("DT 0.02", None, .02), ("LV f 0.7 + DT 0.02", .7, .02), ("LV f 0.5 + DT 0.02", .5, .02)):
        E.A.line("  " + l, E.run(c, f, dd))
