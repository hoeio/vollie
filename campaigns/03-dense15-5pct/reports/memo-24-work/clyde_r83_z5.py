#!/usr/bin/env python3
"""R83 draft (lead): Z5 = C2 + KS + PD + E6 strips at the measured shares (Yi 42 %, Llama-2 35 %, DeepSeek 38 % skipped),
priced over the probe's cells. Loads bonnie_price24.py UNCHANGED. Every output is *estimated*.
Run: python3 -I -B clyde_r83_z5.py     Order Yi / Llama-2 / DeepSeek."""
import importlib.util, io, contextlib, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p24", os.path.join(_h, "bonnie_price24.py"))
M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
with contextlib.redirect_stdout(io.StringIO()): M.P23.demo()
M.P23.IDXN[0] = 2.75
Z5 = dict(M.L1F, attn_lane=True)
SH = M.fac((0.58, 0.65, 0.62))
f2 = lambda v: " / ".join(f"{x:.2f}" for x in v)
def z(kg=1.15, tok1=0.0, L=None, idx=2.75, traj=None):
    M.P23.IDXN[0] = idx; c = dict(Z5, tok1=tok1); f = M.fac((0.58, 0.65, 0.62))
    if L is not None: c.update(Lwarm=L, Lcold=L)
    if traj is None: return M.tri(c, f, kg=kg)["2,150"][0]
    M.P23.SP[0] = f; M.P23.KA[0] = 1 / M.KC
    cc = dict(c, Ag=c["Ag"] / kg, per_token_launch=c["per_token_launch"] + M.SEL)
    r = [M.B.decode(i, cc, traj, 32, 1)["toks"] for i in range(3)]; M.P23.SP[0] = None; M.P23.KA[0] = 1.0
    return r

assert abs(M.tri(dict(Z5, tok1=0.0), M.fac((0.58, 0.65, 0.60)))["2,150"][0][1] - 12.26) < 0.01   # memo-24 row
print("Z5 at 2,150 (kg 1.15, kc 1.6, token-1 excess 0, F as modelled):", f2(z()))
for kg in (1.0, 1.3, 1.5, 2.0): print(f"  kg {kg}:", f2(z(kg=kg)))
for t in (0.25, 0.5, 1.0): print(f"  token-1 excess x {t} of the model's {M.B.P.TOK1} ms/metric token:", f2(z(tok1=t)))
for st in ("2150", "1785", "1555"): print(f"  clock held at {st}:", f2(z(traj=((0, st),))))
for L in (0.010, 0.018, 0.020, 0.050): print(f"  F join {L*1e3:.0f} us:", f2(z(L=L)))
print("  F rate 0.8 (kg 1.15 / 0.8):", f2(z(kg=1.15 / 0.8)))
print("  without E6 strip scales:", f2(z(idx=4.0)))
for i in (1, 2):
    kg = next(k / 100 for k in range(100, 300) if z(kg=k / 100)[i] < 12.0)
    t1 = next(k / 100 for k in range(0, 101) if z(tok1=k / 100)[i] < 12.0)
    print(f"  {M.B.M[i]} falls under 12 at kg {kg}, at token-1 excess x {t1}")
# E6 strip-scales kernel (ED2/B17, added 2026-12-15 on the owner's decision 2). k6 = (t_E6 / t_strip at keep 0.6) / R6, R6 = the
# touched-byte ratio at keep 0.6; k6 is time per touched byte against the plain strip kernel, so the E6 kernel's kg is 1.15 x k6.
R6 = (2.75 + 32 * 0.6) / (4.0 + 32 * 0.6)
print(f"  E6 kernel: touched-byte ratio R6 = {R6:.4f}; Z5 without E6 strip scales: {f2(z(idx=4.0))}")
for k6 in (1.0, 1.05, 1.10, 1.20): print(f"  E6 kernel at k6 {k6}:", f2(z(kg=1.15 * k6)))
for i in (1, 2):
    k6 = next(k / 1000 for k in range(1000, 2000) if z(kg=1.15 * k / 1000)[i] < 12.0)
    print(f"  {M.B.M[i]} falls under 12 at k6 {k6}")
