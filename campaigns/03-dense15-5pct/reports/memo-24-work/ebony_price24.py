#!/usr/bin/env python3
"""memo-24 (Ebony): price GR (graded-precision column reads) in Bonnie's memo-23 model, loaded UNCHANGED. All outputs *estimated*.
Run: python3 -I -B ebony_price24.py <repo root>
GR per input group: skip below q(s0), top 2 bits between q(s0) and q(s2), 4 bits above (ebony_gr24.py, equal error energy).
  bytes touched of a strip tensor  = (idx + 32 * ((1 - s2) + (s2 - s0) / 2)) / 36
  weights touched (arithmetic)     = (idx + 32 * (1 - s0)) / 36
Bonnie's model takes arithmetic = bytes touched x k, so GR enters as her byte factors plus k x (touched / bytes, body mean) x ov,
ov = cost of a split-plane kernel per touched weight against her strip kernel (UNKNOWN; 1.0, 1.15, 1.3 shown).
The global k also slows the dense k, v rows and the head (pessimistic, as in her script)."""
import sys, os, importlib.util, numpy as np
h = os.path.dirname(os.path.abspath(__file__)); root = sys.argv[1]
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P = load("bonnie_price23", os.path.join(h, "..", "memo-23-work", "bonnie_price23.py"))
G = load("ebony_gr24", os.path.join(h, "ebony_gr24.py"))
B, J, fmt = P.B, P.J, P.fmt
P.demo()
MODELS = [("Yi", "yi15-6b", False), ("Llama-2", "llama2-7b", True), ("DeepSeek", "deepseek7b", True)]
RHO2 = (0.1129, 0.1107, 0.1091)                         # ebony-gr24-out.txt part 1 (*host* count)
IDX = 2.75                                              # E6's index on strip scales, as in Bonnie's C2b row

def alloc(i, s, smax=0.80):
    z = np.load(os.path.join(root, "lab/c3/thr6-%s-q4_0.npz" % MODELS[i][1])); qs = np.array(z["qs"], float); out = {}
    for g in ("qkv", "o", "gu", "down"):
        r = np.mean([G.gr(qs, np.array(z[k], float), s, RHO2[i], smax) for k in z.files if k.split(":")[-1] == g and k[0].isdigit()], 0)
        out[g] = (r[1], r[2])
    return out

def factors(al, kv_gr=None):
    """al[i][group] = (s0, s2). Returns Bonnie-style byte factors and the body-mean touched / bytes ratio per model."""
    f, ratio = [], []
    for i in range(3):
        by = lambda s0, s2: (IDX + 32 * ((1 - s2) + (s2 - s0) / 2)) / 36
        to = lambda s0, s2: (IDX + 32 * (1 - s0)) / 36
        mb = lambda r, c: r * c * B.BPW / 1e6
        q, kv = mb(B.D, B.D), 2 * mb(B.KVD[i], B.D)
        kvb, kvt = (1.0, 1.0) if MODELS[i][2] else (by(*al[i]["qkv"]), to(*al[i]["qkv"]))
        if kv_gr and MODELS[i][2]: kvb, kvt = by(0.0, kv_gr), to(0.0, kv_gr)      # k, v never skipped, 2-bit below q(kv_gr)
        fb = {"qkv": (q * by(*al[i]["qkv"]) + kv * kvb) / (q + kv), "o": by(*al[i]["o"]), "gate|up": by(*al[i]["gu"]), "down": by(*al[i]["down"])}
        ft = {"qkv": (q * to(*al[i]["qkv"]) + kv * kvt) / (q + kv), "o": to(*al[i]["o"]), "gate|up": to(*al[i]["gu"]), "down": to(*al[i]["down"])}
        f.append(fb); ratio.append(P.body_share([ft] * 3)[i] / P.body_share([fb] * 3)[i])
    return f, ratio

def row(label, c, f, ratio, ov, kg=1.15, kc=1.6):
    r = [ov * x for x in ratio]; o = {tn: ([], []) for tn, _ in P.TRAJS}
    for i in range(3):                                   # one model at a time: k differs per model
        p = P.price(c, f, kg * r[i], kc * r[i], 0.3)
        for tn, _ in P.TRAJS: o[tn][0].append(p[tn][0][i]); o[tn][1].append(p[tn][1][i])
    print(f"  {label:<78s} " + " | ".join(fmt(o[tn][0], 2) + " (" + fmt(o[tn][1]) + ")" for tn, _ in P.TRAJS)); return o

rule = lambda s: [{g: (s[i], s[i]) for g in ("qkv", "o", "gu", "down")} for i in range(3)]
P.IDXN[0] = IDX
C2, C2b = P.L1F, dict(dict(P.cen, **J.TP, head="lane"), **J.F)   # B1 as built in her main()
print("All outputs *estimated* (Bonnie's memo-23 model). tok/s Yi / Llama-2 / DeepSeek; cool | 2,150 at the first token | 1,555 cap; (gap to 12, ms per metric token).")
f0, r0 = factors(rule((0.42, 0.40, 0.40)))
a = row("C2b + E6 strips, column rule 0.42 / 0.40 / 0.40 (Bonnie's row, reproduced)", C2b, f0, r0, 1.0)
assert all(abs(x - y) < 0.006 for x, y in zip(a["2,150"][0], (15.82, 12.29, 12.19))), a["2,150"][0]
print("     body bytes touched %s" % fmt(P.body_share(f0), 3))
f35, r35 = factors(rule((0.42, 0.35, 0.40)))
row("C2b + E6 strips, Llama-2 at 0.35", C2b, f35, r35, 1.0); print("     body bytes touched %s" % fmt(P.body_share(f35), 3))
row("C2 + E6 strips, column rule (Bonnie's row)", C2, f0, r0, 1.0)
for smax in (0.80, 0.60):
    al = [alloc(i, s, smax) for i, s in enumerate((0.42, 0.40, 0.40))]; f, r = factors(al)
    print("  -- GR at the error energy of 0.42 / 0.40 / 0.40, 2-bit band up to the %.2f quantile: body bytes %s, touched / bytes %s" % (smax, fmt(P.body_share(f), 3), fmt(r, 3)))
    for ov in (1.0, 1.15, 1.3):
        row("C2b + E6 strips + GR, ov %.2f" % ov, C2b, f, r, ov)
    row("C2  + E6 strips + GR, ov 1.15", C2, f, r, 1.15)
al = [alloc(i, s) for i, s in enumerate((0.42, 0.35, 0.40))]; f, r = factors(al)
print("  -- GR with Llama-2 at the error energy of 0.35: body bytes %s, touched / bytes %s" % (fmt(P.body_share(f), 3), fmt(r, 3)))
row("C2b + E6 strips + GR (Llama-2 at 0.35's energy), ov 1.15", C2b, f, r, 1.15)
row("C2  + E6 strips + GR (Llama-2 at 0.35's energy), ov 1.15", C2, f, r, 1.15)
al = [alloc(i, s) for i, s in enumerate((0.42, 0.40, 0.40))]; f, r = factors(al, kv_gr=0.40)
print("  -- GR + k, v read at 2 bits below their 0.40 quantile on the MHA subjects (error energy rho2 x the skip's; NOT inside the equal-energy rule): body bytes %s" % fmt(P.body_share(f), 3))
row("C2b + E6 strips + GR + GR-kv, ov 1.15", C2b, f, r, 1.15)
al = [alloc(i, s) for i, s in enumerate((0.42, 0.35, 0.40))]; f, r = factors(al)
row("C2b + E6 strips + GR (Llama-2 at 0.35's energy), ov 1.00", C2b, f, r, 1.0)
print("  -- break-even ov (GR = the column rule's row at the same error energy), C2b + E6 strips; Yi / Llama-2 / DeepSeek")
import io, contextlib
def quiet(*a):
    with contextlib.redirect_stdout(io.StringIO()): return row(*a)
for smax in (0.80, 0.60):
    al = [alloc(i, s, smax) for i, s in enumerate((0.42, 0.40, 0.40))]; f, r = factors(al); base = quiet("", C2b, f0, r0, 1.0)
    for tn in ("cool", "2,150", "cap"):
        be = []
        for i in range(3):
            lo, hi = 0.7, 1.6
            for _ in range(24):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if quiet("", C2b, f, r, mid)[tn][0][i] >= base[tn][0][i] else (lo, mid)
            be.append(lo)
        print("     2-bit band to %.2f, %-5s: %s" % (smax, tn, fmt(be, 2)))
