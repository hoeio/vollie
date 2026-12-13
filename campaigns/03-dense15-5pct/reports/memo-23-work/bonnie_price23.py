#!/usr/bin/env python3
"""memo-23 (Bonnie): the lane at ONE position per pass (no guess, no draft), dense and with column (input) sparsity.
Loads memo-20's joint20.py UNCHANGED (which loads ebony_inv20 -> bonnie_inv20 -> memo-19 bonnie_base19). Every output is *estimated*.
Run: python3 -I -B bonnie_price23.py      Order: Yi / Llama-2 / DeepSeek, 32-token metric, start states cool | 2,150 | 1,555 cap.
Added here, nothing else:
  - width 1 rows (the base model has had the k = 1 branch since memo-19; memo-19 to memo-22 printed width 2 only);
  - SP: bytes per stage that a column-sparse pass touches. A kept share d of the input columns in K1's strip layout touches
    (4 + 32 d) / 36 of a tensor's bytes (*host*, memo-05 T7: a strip's block scales are read whenever one of its 32 columns is kept);
  - kg, kc: arithmetic per touched weight of the column kernel against the row kernel, GPU and CPU. A skipped column skips its
    arithmetic too, so only kg and kc enter. kc also slows the dense k, v rows and the head here (slightly pessimistic);
  - sel: ms per token for the threshold compare and the index lists (static thresholds from a sidecar table)."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("joint20", os.path.join(_h, "..", "memo-20-work", "joint20.py"))
Q = importlib.util.module_from_spec(_s); _s.loader.exec_module(Q)
B, J, E, KA, fmt, TRAJS = Q.B, Q.J, Q.E, Q.KA, Q.fmt, Q.TRAJS
GOAL = B.GOAL

SP = [None]
_st = B.stages
def stages(i, tp=False):
    g = _st(i, tp)
    if SP[0] is None: return g
    if not tp: return tuple((n, b * SP[0][i][n]) for n, b in g)
    w = {n: b * SP[0][i][n] for n, b in _st(i)}                 # function split: each block is the sum of its groups
    blk = {"attn block": w["qkv"] + w["o"], "ffn block": w["gate|up"] + w["down"]}
    assert tp is True, tp
    return tuple((n, blk[n]) for n, _ in g)
B.stages = stages

IDXN = [4.0]                                             # nibbles of block scale per 32 weights: 4 (fp16) or 2.75 (E6's 11-bit index)
def touched(d): return (IDXN[0] + 32 * d) / 36
def factors(d, kv_dense):
    """per model: stage -> share of its bytes touched. d = kept share of input columns per model; k and v dense where kv_dense."""
    out = []
    for i in range(3):
        mb = lambda r, c: r * c * B.BPW / 1e6
        q, kv = mb(B.D, B.D), 2 * mb(B.KVD[i], B.D)
        t = touched(d[i])
        out.append({"qkv": (q * t + kv * (1.0 if kv_dense[i] else t)) / (q + kv), "o": t, "gate|up": t, "down": t})
    return out
def body_share(f):
    return [sum(b * f[i][n] for n, b in _st(i)) / sum(b for _, b in _st(i)) for i in range(3)]

def price(c, sp=None, kg=1.0, kc=1.0, sel=0.0, width=1, per=None):
    out = {}
    SP[0] = sp; KA[0] = 1.0 / kc
    cc = dict(c, Ag=c["Ag"] / kg, per_token_launch=c["per_token_launch"] + sel)
    for tn, traj in TRAJS:
        r = []
        for i in range(3):
            ci = dict(cc); ci.update({k: v[i] for k, v in (per or {}).items()})
            r.append(B.decode(i, ci, traj, 32, width))
        out[tn] = ([x["toks"] for x in r], [x["metric"] - GOAL for x in r])
    SP[0] = None; KA[0] = 1.0
    return out

def row(label, c, gaps=False, **kw):
    o = price(c, **kw)
    print(f"  {label:<70s} " + " | ".join(fmt(o[tn][0], 2) + (" (" + fmt(o[tn][1]) + ")" if gaps else "") for tn, _ in TRAJS))
    return o

T = dict(e=0.65)
cen = dict(Q.cen, **T)
L1 = dict(Q.R1c, **T)                                   # B7 with `o` cold + B4 (head at the lane's rate); N4 is inert at width 1
L1F = dict(L1, **J.F)                                   # + the persistent kernel F (memo-19's constants)
D_C = (0.58, 0.60, 0.60); KV = (False, True, True)      # *host* frontiers: Yi 0.58 of the body (R69 amendment, provisional);
SPC = factors(D_C, KV)                                  #   Llama-2 / DeepSeek 0.40 skipped on every input but k, v (memo-07 addendum)
SP35 = factors((0.58, 0.65, 0.60), KV)                  # Llama-2 one grid step back (its 40 % cell is 0.5 point under the line)
UD = [{"qkv": 1.0, "o": 1.0, "gate|up": (0.7 + 1.0) / 2, "down": touched(0.5)} for _ in range(3)]   # E-T25's rule, for scale

def need_d(i, c, kg, kc, sel, tn="2,150"):
    """largest kept share d (k, v as in KV) at which model i reaches 12 in start state tn; None if d = 0.30 is not enough"""
    ok = lambda d: price(c, factors(tuple(d if j == i else 1.0 for j in range(3)), KV), kg, kc, sel)[tn][1][i] <= 0
    if not ok(0.30): return None
    lo, hi = 0.30, 1.0
    if ok(hi): return 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo

def demo():
    Q.demo()
    a = Q.price(dict(Q.R1n, **T, **Q.E6), per=dict(tau_add=Q.tadd("set"), **Q.S512))["2,150"][0]
    assert all(abs(x - y) < 0.006 for x, y in zip(a, (11.54, 10.61, 10.77))), a          # memo-20's X1s at 2,150, width 2
    ones = [{n: 1.0 for n in ("qkv", "o", "gate|up", "down")}] * 3
    assert price(L1)["cool"][0] == price(L1, ones)["cool"][0]                             # SP of ones changes nothing
    assert all(x > y for x, y in zip(price(L1, SPC)["cool"][0], price(L1)["cool"][0]))     # fewer bytes can only help
    assert all(x < y for x, y in zip(price(L1, SPC, kg=3.0, kc=3.0)["cap"][0], price(L1, SPC)["cap"][0]))
    assert abs(touched(0.5) - 0.556) < 1e-3 and all(abs(x - y) < 0.01 for x, y in zip(body_share(UD), (0.81, 0.83, 0.83)))

def main():
    demo()
    print("All outputs *estimated*. tok/s Yi / Llama-2 / DeepSeek; columns cool | 2,150 at the first token | 1,555 cap; (gap to 12, ms per metric token).")
    print("\n== 1. one position per pass, dense (no guess anywhere) ==")
    row("W1 centre lane (memo-19 centre at k = 1)", cen, gaps=True)
    row("L1 = W1 + B7 (o cold) + B4", L1, gaps=True)
    row("L1 + E6 (exact, bytes x 0.965)", dict(L1, **Q.E6), gaps=True)
    row("L1 + F", L1F, gaps=True)
    row("L1 + E6 + F", dict(L1F, **Q.E6), gaps=True)
    row("L1 + E6 + G2 + F (budget: G2)", dict(L1F, **Q.G2), gaps=True, kc=6 / 8)
    print("   the whole 'closer to the LPDDR5 peak' family, as a ceiling (bus sum 45.2 -> 48.0 -> 51.2 nominal, nothing else changed):")
    row("L1 + E6, bus sum 48.0", dict(L1, **Q.E6, S=48.0, gbus=26.0), gaps=True)
    row("L1 + E6 + F, bus sum 51.2 (nominal; no protocol loss at all)", dict(L1F, **Q.E6, S=51.2, gbus=27.5), gaps=True)
    row("a free lossless decoder at the nibble entropy (bytes x 0.88), + F", dict(L1F, cbytes=0.88, gbytes=0.88), gaps=True)
    print("   for scale, width 2 with the head's guess (memo-20 X1s, set tokens per pass):")
    Q.row("X1s (width 2)", dict(Q.R1n, **T, **Q.E6), per=dict(tau_add=Q.tadd("set"), **Q.S512), gaps=True)

    print("\n== 2. column-sparse lane at one position per pass (B16) ==")
    print("   body bytes touched: column rule %s ; Llama-2 at 0.35: %s ; UD (E-T25) %s" % (fmt(body_share(SPC), 3), fmt(body_share(SP35), 3), fmt(body_share(UD), 3)))
    C = dict(sp=SPC, sel=0.3)
    row("C1 = L1 + column rule, kg 1.15, kc 1.6 (centre)", L1, gaps=True, kg=1.15, kc=1.6, **C)
    row("C1, free kernels (kg 1, kc 1): the byte cut alone", L1, kg=1.0, kc=1.0, **C)
    row("C1, kg 1.5", L1, kg=1.5, kc=1.6, **C)
    row("C1, kg 2.0", L1, kg=2.0, kc=1.6, **C)
    row("C1, kc 2.1", L1, kg=1.15, kc=2.1, **C)
    row("C1, kg 1.5 and kc 2.1 (both at the bad end)", L1, kg=1.5, kc=2.1, **C)
    row("C1, Llama-2 at 0.35 skipped", L1, gaps=True, kg=1.15, kc=1.6, sp=SP35, sel=0.3)
    row("C1 with B7 at its low end", dict(L1, **J.B7L), kg=1.15, kc=1.6, **C)
    row("C1 on the centre base (no B7, head on the CPU)", cen, kg=1.15, kc=1.6, **C)
    row("C2 = C1 + F", L1F, gaps=True, kg=1.15, kc=1.6, **C)
    row("C2, kg 1.5 and kc 2.1", L1F, gaps=True, kg=1.5, kc=2.1, **C)
    row("C2, Llama-2 at 0.35 skipped", L1F, gaps=True, kg=1.15, kc=1.6, sp=SP35, sel=0.3)
    row("for scale: L1 + UD (E-T25's rule), kg 1.15, kc 1.6, sel 0.5", L1, gaps=True, kg=1.15, kc=1.6, sp=UD, sel=0.5)

    print("   variants (kg 1.15, kc 1.6, sel 0.3):")
    B1 = dict(cen, **J.TP, head="lane")                   # memo-19's B1: split by function, GPU attention, two joins per layer
    row("C1b = column rule on B1 + B4 instead of B7 (needs GPU attention)", B1, gaps=True, kg=1.15, kc=1.6, **C)
    row("C2b = C1b + F", dict(B1, **J.F), gaps=True, kg=1.15, kc=1.6, **C)
    IDXN[0] = 2.75
    row("C2 with the strip scales as E6's 11-bit index (exact)", L1F, gaps=True, kg=1.15, kc=1.6, sp=factors(D_C, KV), sel=0.3)
    row("C2 + E6 strips, kept share 0.54 on Llama-2 / DeepSeek (scenario)", L1F, gaps=True, kg=1.15, kc=1.6, sp=factors((0.58, 0.54, 0.54), KV), sel=0.3)
    row("C2b + E6 strips at the measured frontier", dict(B1, **J.F), gaps=True, kg=1.15, kc=1.6, sp=factors(D_C, KV), sel=0.3)
    row("C1 + E6 strips (no F)", L1, gaps=True, kg=1.15, kc=1.6, sp=factors(D_C, KV), sel=0.3)
    IDXN[0] = 4.0

    print("\n== 3. kept share of input columns that 12 needs (k, v dense on Llama-2 / DeepSeek); measured frontier 0.58 / 0.60 / 0.60 ==")
    for lab, c, kg, kc in (("C1 centre kernels", L1, 1.15, 1.6), ("C1 free kernels", L1, 1.0, 1.0), ("C2 (+F) centre kernels", L1F, 1.15, 1.6), ("C2 (+F), kg 1.5, kc 2.1", L1F, 1.5, 2.1)):
        for tn in ("cool", "2,150", "cap"):
            nd = [need_d(i, c, kg, kc, 0.3, tn) for i in range(3)]
            print(f"  {lab:<28s} {tn:>6s}: " + " / ".join("none" if x is None else f"{x:.2f}" for x in nd))

    print("\n== 4. kg at which C1 falls back to L1 + E6 (2,150), per model; and the terms of one token on C1 and C2, 2,150 state, ms ==")
    base = price(dict(L1, **Q.E6))["2,150"][0]
    for i in range(3):
        lo, hi = 1.0, 4.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if price(L1, SPC, kg=mid, kc=1.6, sel=0.3)["2,150"][0][i] > base[i] else (lo, mid)
        print(f"  {B.M[i]:9s} break-even kg {lo:.2f}")
    for lab, c in (("C1", L1), ("C2", L1F)):
        SP[0] = SPC; KA[0] = 1 / 1.6
        cc = dict(c, Ag=c["Ag"] / 1.15)
        for i in range(3):
            p = B.pass_parts(i, "2150", 1, cc, B.design(i, "2150", 1, cc))
            body = p["bus"] + p["gpu_short"] + p["state"] + p["cpu_arith"] + p["joins"]
            print(f"  {lab} {B.M[i]:9s} mat-vecs with joins {body:5.1f}  head {p['head']:4.1f}  attention {p['attn']:4.1f}  other {p['other']:4.1f}  pass {p['pass'] + 0.3:5.1f}")
        SP[0] = None; KA[0] = 1.0

if __name__ == "__main__":
    main()
