#!/usr/bin/env python3
"""memo-25 (Ebony): Z5 (C2 + KS + PD + E6 strips) against the skipped share. Loads memo-24's bonnie_price24.py UNCHANGED, as
clyde_r83_z5.py does, and asserts its reference row first. Every output is *estimated*. Order Yi / Llama-2 / DeepSeek.
Run: python3 -I -B ebony_price25.py"""
import importlib.util, io, contextlib, os
_h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "memo-24-work")
_s = importlib.util.spec_from_file_location("p24", os.path.join(_h, "bonnie_price24.py"))
M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
with contextlib.redirect_stdout(io.StringIO()): M.P23.demo()
M.P23.IDXN[0] = 2.75
Z5 = dict(M.L1F, attn_lane=True, tok1=0.0)
def z(skip, kg=1.15): return M.tri(Z5, M.fac(tuple(1 - s for s in skip)), kg=kg)["2,150"][0]
assert abs(z((0.42, 0.35, 0.40))[1] - 12.26) < 0.01 and abs(z((0.42, 0.35, 0.38))[2] - 12.50) < 0.03   # memo-24 row; the lead's 12.5
f = lambda v: " / ".join("%.2f" % x for x in v)
print("Z5 at 2,150 MHz, token-1 excess 0, kg 1.15 (tok/s; ms per metric token to 12 in brackets, negative = margin)")
for s in (0.35, 0.38, 0.40, 0.42, 0.45, 0.50):
    r = z((0.42, s, s)); print("  Llama-2 and DeepSeek at %.0f %% skipped: %s   [%+.1f / %+.1f ms]" % (100 * s, f(r), 1000 / r[1] - 83.33, 1000 / r[2] - 83.33))
print("  measured shares 42 / 35 / 38:", f(z((0.42, 0.35, 0.38))), "; at kg 1.40:", f(z((0.42, 0.35, 0.38), 1.40)))
print("  shares 42 / 40 / 40:", f(z((0.42, 0.40, 0.40))), "; at kg 1.40:", f(z((0.42, 0.40, 0.40), 1.40)))
for i, n in ((1, "Llama-2"), (2, "DeepSeek")):
    a, b = z((0.42, 0.35, 0.35))[i], z((0.42, 0.45, 0.45))[i]; print("  %s: %.3f tok/s per point of skipped share (35 to 45 %%)" % (n, (b - a) / 10))
