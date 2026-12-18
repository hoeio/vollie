#!/usr/bin/env python3
"""R84 (lead): Z5 = C2 + KS + PD + E6 strips at the measured shares Yi 42 / Llama-2 40 / DeepSeek 38 % skipped (Llama-2 40 %:
T-B, 2026-12-16), priced over R84's cells. Same model as memo-24-work/clyde_r83_z5.py; loads memo-24-work/bonnie_price24.py
UNCHANGED. Every output is *estimated*. Run: python3 -I -B clyde_r84_z5.py     Order Yi / Llama-2 / DeepSeek."""
import importlib.util, io, contextlib, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p24", os.path.join(_h, "..", "memo-24-work", "bonnie_price24.py"))
M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
with contextlib.redirect_stdout(io.StringIO()): M.P23.demo()
Z5 = dict(M.L1F, attn_lane=True)
KEPT = (0.58, 0.60, 0.62)                                   # 1 - share skipped
f2 = lambda v: " / ".join(f"{x:.2f}" for x in v)
def z(kg=1.15, L=None, idx=2.75, kept=KEPT):
    M.P23.IDXN[0] = idx; c = dict(Z5, tok1=0.0)
    if L is not None: c.update(Lwarm=L, Lcold=L)
    return M.tri(c, M.fac(kept), kg=kg)["2,150"][0]
def under12(i, f, lo, hi, step):
    x = lo
    while x <= hi + 1e-9:
        if f(x)[i] < 12.0: return round(x, 3)
        x += step
    return None

assert all(abs(a - b) < 0.006 for a, b in zip(z(kept=(0.58, 0.65, 0.62)), (16.22, 12.26, 12.50)))   # R83's reference
print("Z5 at 2,150, shares 42 / 40 / 38 % (kg 1.15, kc 1.6, F 4.7 us, token-1 excess 0):", f2(z()))
for kg in (1.0, 1.3, 1.5, 2.0, 2.5): print(f"  kg {kg}:", f2(z(kg=kg)))
for k6 in (1.05, 1.10, 1.20): print(f"  E6 kernel at k6 {k6} (kg 1.15 x k6):", f2(z(kg=1.15 * k6)))
print("  without E6 strip scales:", f2(z(idx=4.0)))
for L in (0.010, 0.018, 0.050): print(f"  F join {L*1e3:.0f} us:", f2(z(L=L)))
for r in (0.9, 0.8): print(f"  F rate {r} (kg 1.15 / {r}):", f2(z(kg=1.15 / r)))
for i in (1, 2):
    print(f"  {M.B.M[i]} under 12 at kg {under12(i, lambda x: z(kg=x), 1.0, 3.0, 0.01)},"
          f" k6 {under12(i, lambda x: z(kg=1.15 * x), 1.0, 2.5, 0.001)},"
          f" F join {under12(i, lambda x: z(L=x / 1e3), 1, 200, 1)} us (L is in ms; first value under 12),"
          f" F rate {round(1.0 - under12(i, lambda x: z(kg=1.15 / (1.0 - x)), 0.0, 0.9, 0.01), 2)} or below")
print("  A and B at their pass edges (kg 1.30, F rate 0.90, join 10 us):", f2(z(kg=1.30 / 0.90, L=0.010)))
print("  the same with k6 at its pass edge 1.05:", f2(z(kg=1.30 * 1.05 / 0.90, L=0.010)))
