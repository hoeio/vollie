#!/usr/bin/env python3
"""memo-29 lane B (Ebony): prices of LV (lazy value rows) and DT (column level by token class) on memo-28's cost model.
Loads memo-28's bonnie_price28.py UNCHANGED (lane A's event model) the way lead_combo28.py does. Every output is *estimated*.
Run: python3 -I -B ebony_price29.py        Order Yi / Llama-2 / DeepSeek.

LV in the model (MHA subjects only; Yi's v is 512 rows and stays as it is):
  - attn_v leaves the q|k|v join (its rows are asked for only after the scores exist);
  - the share f of its bytes is read by the CPU alone, dense rows, after the softmax, as part of the attention step
    (so it sits in the CPU's wait under KS when there is one, and can make the `o` launch cold: the model's own rule).
  f = 1 is the reordering alone (what LV costs when every row is asked for). f is NOT measured.
DT in the model: the kept share of columns lowered by the stated points on every ruled tensor (an average over tokens)."""
import importlib.util, os
h = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("p28", os.path.join(h, "..", "memo-28-work", "bonnie_price28.py"))
A = importlib.util.module_from_spec(s); s.loader.exec_module(A)
A.demo()
B, P = A.B, A.P
vmb = lambda i: B.KVD[i] * B.D * B.BPW / 1e6                      # one layer's attn_v, MB
LVF = [None]
_tensors, _layer = A.tensors, A.layer

def tensors(i):
    t = _tensors(i)
    if LVF[0] is None or i == 0: return t
    return tuple((n, tuple(x for x in ts if x[0] != "v")) for n, ts in t)
def layer(i, r, c, asg):
    if LVF[0] is None or i == 0: return _layer(i, r, c, asg)
    fa = P.FA; extra = LVF[0] * vmb(i) / r["ca"]                  # ms per layer, CPU alone, dense rows
    P.FA = tuple(x + (B.LAYERS[i] * extra / c["_cl"] if j == i else 0.0) for j, x in enumerate(fa))
    try: return _layer(i, r, c, asg)
    finally: P.FA = fa
A.tensors, A.layer = tensors, layer

chain = lambda us: dict(Lwarm=us / 1e3, Lcold=us / 1e3, Eg=0.0, slack=0.0, H=0.0, cold=())
STACKS = (("AS + KS, measured parts", dict()),
          ("S2 kg 1.5, K1 20.8, chain 68 us", dict(s2_kg=1.5, k1r=20.8, **chain(68))),
          ("S2 kg 1.1, K1 20.8, chain 34 us", dict(s2_kg=1.1, k1r=20.8, **chain(34))),
          ("S2 kg 1.5, K1 25.0, F, bus rebalanced", dict(s2_kg=1.5, k1r=25.0, gbus=21.5, **dict(A.FJ, cold=()))))

def run(c, f=None, dd=0.0):
    LVF[0] = f
    try: return A.ev(A.X("as", ks=True, d=tuple(x - dd for x in A.KEPT), **c))
    finally: LVF[0] = None

print("tok/s Yi / Llama-2 / DeepSeek at 2,150 | 1,555 | 1,420+GPU 676; all *estimated*; lane AS + KS, head CPU + H1, PD start")
ref = run({})["2,150"][0]
assert all(abs(x - y) < 0.006 for x, y in zip(ref, (10.23, 9.03, 8.90))), ref      # reproduces memo-28 lane A
ref = run(STACKS[2][1])["2,150"][0]
assert all(abs(x - y) < 0.006 for x, y in zip(ref, (15.60, 12.60, 12.06))), ref    # reproduces memo-28 section 3, last row
for lab, c in STACKS:
    print(lab)
    A.line("  base", run(c))
    for f in (1.0, 0.7, 0.5, 0.3): A.line(f"  LV, share of attn_v read f = {f}", run(c, f))
    for dd in (0.02, 0.04): A.line(f"  DT, kept share lower by {dd:.2f}", run(c, None, dd))
    A.line("  LV f 0.5 + DT 0.02", run(c, 0.5, 0.02))

print("\nCPU only at the 1,555 cap (S1 = no-sub + b1s + H1 + KV1 on Yi; dense rows, so no column rule and no DT):")
vsh = [0.0 if i == 0 else vmb(i) * B.LAYERS[i] / 1e3 / P.BQ[i] for i in range(3)]
print("  attn_v share of the Q4_0 body bytes: " + " / ".join(f"{x:.3f}" for x in vsh) + "; GB per token: "
      + " / ".join(f"{vmb(i) * B.LAYERS[i] / 1e3 if i else 0:.3f}" for i in range(3)))
for f in (1.0, 0.7, 0.5, 0.3):
    print(f"  S1 with LV f = {f}: " + A.f2([A.cpu_only(i, A.C_B1S, True, True, tq=P.TQ[i] * (1 - (1 - f) * vsh[i])) for i in range(3)]))
