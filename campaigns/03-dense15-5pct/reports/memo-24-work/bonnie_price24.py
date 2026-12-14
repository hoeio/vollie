#!/usr/bin/env python3
"""memo-24 (Bonnie): what a further byte cut is worth on B16's C2b, and prices of this round's ideas.
Loads memo-23's bonnie_price23.py UNCHANGED (-> memo-20 joint20.py -> ...). Every output is *estimated*.
Run: python3 -I -B bonnie_price24.py     Order Yi / Llama-2 / DeepSeek; states cool | 2,150 | cap."""
import importlib.util, os, sys
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p23", os.path.join(_h, "..", "memo-23-work", "bonnie_price23.py"))
P23 = importlib.util.module_from_spec(_s); _s.loader.exec_module(P23)
B, J, Q, fmt = P23.B, P23.J, P23.Q, P23.fmt
KG, KC, SEL = 1.15, 1.6, 0.3
B1F = dict(P23.cen, **J.TP, head="lane", **J.F)   # C2b base: memo-19 B1 (function split, GPU attention) + B4 + F
L1F = P23.L1F                                 # C2's base: row split + B7 + B4 + F
D_C, KV = P23.D_C, P23.KV

_pp = B.pass_parts
def pass_parts(i, st, k, c, dsg, hot=False):
    """memo-24 knobs: head_scale (per model: share of the head's bytes read), head_add (ms), head_dense (the head is read at the
    engines' dense rates even when cbytes or kc describe a sparse CPU shard)."""
    p = _pp(i, st, k, c, dsg, hot)
    h = p["head"]
    if c.get("head_dense") and c["head"] == "lane":
        ka = P23.KA[0]; P23.KA[0] = 1.0
        en = B.engines(i, st, k, dict(c, cbytes=1.0), hot); P23.KA[0] = ka
        h = B.P.BH[i] * 1e3 / (en["cb"] + en["g"])
    h = h * c.get("head_scale", (1, 1, 1))[i] + c.get("head_add", (0, 0, 0))[i]
    p["pass"] += h - p["head"]; p["head"] = h
    return p
B.pass_parts = pass_parts

def fac(d, kv=None, scale=None):
    """stage factors: d kept share per model; kv = share of k,v bytes touched per model (None: dense where KV says);
    scale = extra multiplier per stage name."""
    f = P23.factors(d, KV)
    if kv is not None:
        for i in range(3):
            mb = lambda r, c: r * c * B.BPW / 1e6
            q, kvb = mb(B.D, B.D), 2 * mb(B.KVD[i], B.D)
            f[i]["qkv"] = (q * P23.touched(d[i]) + kvb * kv[i]) / (q + kvb)
    if scale:
        for i in range(3):
            for n, s in scale.items(): f[i][n] *= s
    return f

def p1_tiers(g_lo, skip0=0.40):
    """Gaussian |x|: columns under t1 skipped, t1..t2 read on the top two planes (error g_lo of the column's energy), above t2 in
    full. Reverse water-filling at multiplier lam: plane pair p is read iff x^2 * gain_p / 0.5 > lam. lam is solved so that the
    dropped energy equals TEAL's at skip0. -> (nibble bytes share, dots with full columns at 1.4, skipped share, full share)"""
    from math import erf, exp, pi, sqrt
    cdf = lambda a: erf(a / sqrt(2))                                # P(|z| < a)
    E = lambda a: cdf(a) - 2 * a * exp(-a * a / 2) / sqrt(2 * pi)   # E[z^2; |z| < a]
    inv = lambda q: next(a / 1e4 for a in range(1, 60000) if cdf(a / 1e4) >= q)
    target = E(inv(skip0))
    def at(lam):
        t1, t2 = sqrt(lam * 0.5 / (1 - g_lo)), sqrt(lam * 0.5 / g_lo)
        return E(t1) + g_lo * (E(t2) - E(t1)), t1, t2
    lo, hi = 1e-4, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if at(mid)[0] < target else (lo, mid)
    _, t1, t2 = at(lo)
    sk, full = cdf(t1), 1 - cdf(t2)
    return (1 - sk - full) * 0.5 + full, (1 - sk - full) + 1.4 * full, sk, full

def tri(c, sp, kg=KG, kc=KC, sel=SEL, per=None):
    o = P23.price(c, sp=sp, kg=kg, kc=kc, sel=sel, per=per)
    return o

def row(label, c, sp, **kw):
    o = tri(c, sp, **kw)
    print(f"  {label:<74s} " + " | ".join(fmt(o[t][0], 2) for t in ("cool", "2,150", "cap")) + "   gap@2150 " + fmt(o["2,150"][1]))
    return o

def parts(label, c, sp, kg=KG, kc=KC):
    P23.SP[0] = sp; P23.KA[0] = 1 / kc
    cc = dict(c, Ag=c["Ag"] / kg)
    for i in range(3):
        en = B.engines(i, "2150", 1, cc)
        p = B.pass_parts(i, "2150", 1, cc, B.design(i, "2150", 1, cc))
        print(f"  {label} {B.M[i]:9s} head {p['head']:4.1f} attn {p['attn']:4.1f} other {p['other']:4.1f} pass {p['pass']+SEL:5.1f} | GB/s of touched bytes: "
              f"GPU bus share {cc['gbus']:.1f}, GPU arithmetic {cc['Ag']:.1f}; CPU bus share {en['rb']:.1f}, CPU arithmetic {en['A']:.1f}")
    for st in ("U", "1555"):
        en = B.engines(1, st, 1, cc)
        print(f"  {label} Llama-2 in state {st}: GPU arithmetic {cc['Ag'] * B.STATES[st][1] / 840:.1f}, CPU bus share {en['rb']:.1f}, CPU arithmetic {en['A']:.1f}")
    P23.SP[0] = None; P23.KA[0] = 1.0

def main():
    P23.demo()
    P23.IDXN[0] = 2.75
    base = fac(D_C)
    a = tri(B1F, base)["2,150"][0]
    assert all(abs(x - y) < 0.006 for x, y in zip(a, (15.82, 12.29, 12.19))), a      # memo-23's C2b + E6 strips
    print("All outputs *estimated*. tok/s Yi / Llama-2 / DeepSeek; cool | 2,150 | cap; gap to 12 at 2,150 in ms per metric token.")
    print("\n== 0. where a token goes (2,150), and the engines' bus share against their arithmetic, in GB/s of touched bytes ==")
    parts("C2  + E6 strips", L1F, base); parts("C2b + E6 strips", B1F, base)
    print("\n== 1. C2b + E6 strips: what further cuts are worth ==")
    row("C2b + E6 strips (memo-23)", B1F, base)
    for x in (0.9, 0.8):
        s = {n: x for n in ("qkv", "o", "gate|up", "down")}
        row(f"  bytes x {x}, weights dotted x {x} (a deeper skip)", B1F, fac(D_C, scale=s))
        row(f"  bytes x {x}, weights dotted unchanged (sharing, coding, planes)", B1F, fac(D_C, scale=s), kg=KG / x, kc=KC / x)
    print("\n== 2. ideas ==")
    t = P23.touched
    row("K1 k,v at the column rule too (ceiling of any k,v rule)", B1F, fac(D_C, kv=(t(.58), t(.6), t(.6))))
    row("K2 k,v at a kept share 0.80", B1F, fac(D_C, kv=(t(.58), t(.8), t(.8))))
    # UD2: gate rows by up's output, on top of the column rule on up and down
    for lab, kg_rows in (("U2 gate rows kept 0.6 of neurons, down = the same neurons", 0.6), ("U2 gate rows kept 0.5", 0.5)):
        # gate|up stage: up at touched(d), gate at d_in x rows kept is not available in strips; gate as dense rows x kept rows
        f = fac(D_C)
        for i in range(3):
            f[i]["gate|up"] = (t(D_C[i]) + kg_rows * 34.75 / 36) / 2
            f[i]["down"] = t(kg_rows)
        row(lab + " (gate on the row kernel)", B1F, f)
    print("\n== 3. simplifications of C2b's piece list (E6 strips on every row) ==")
    L1 = P23.L1
    row("C1 + E6 strips (memo-23; B7, o cold, no F)", L1, base)
    row("C2 + E6 strips (memo-23; + F)", L1F, base)
    row("KS on C1: k,v in attention's shadow, o cold (no F, no GPU attention kernel)", dict(L1, attn_lane=True), base)
    row("KS on C1, o warm (the GPU never idles before o)", dict(L1, attn_lane=True, cold=()), base)
    row("KS on C2 (+ F): the function split's attention gain without B1", dict(L1F, attn_lane=True), base)
    row("C2b + E6 strips (memo-23), for scale", B1F, base)
    # AS: the GPU keeps the upstream dense row kernel on masked inputs; only the CPU reads strips (K1, device-measured)
    cb_ = P23.touched(0.6)
    for lab, c in (("AS on C1 (no F): GPU dense rows, CPU strips", L1), ("AS + F", L1F), ("AS + KS + F", dict(L1F, attn_lane=True))):
        o = P23.price(dict(c, cbytes=cb_, head_dense=True), sp=None, kg=1.0, kc=KC * 0.6, sel=SEL)
        print(f"  {lab:<74s} " + " | ".join(fmt(o[t][0], 2) for t in ("cool", "2,150", "cap")) + "   gap@2150 " + fmt(o["2,150"][1]))
    print("\n== 4. kernel and precision rows on C2b + E6 strips ==")
    row("S1 scale-late GPU strip kernel, kg 1.15 x 0.8", B1F, base, kg=KG * 0.8)
    row("   C2b if the Adreno's kg is 1.5 / 2.0", B1F, base, kg=1.5); row("   ... 2.0", B1F, base, kg=2.0)
    row("   the same with S1 (x 0.8): 1.2 / 1.6", B1F, base, kg=1.2); row("   ... 1.6", B1F, base, kg=1.6)
    # P1: two precision tiers per column (top two bit planes | all four), Gaussian inputs, at TEAL-40's dropped energy
    nib, dots, sk, full = p1_tiers(0.05)
    print(f"   P1 at equal dropped energy (Gaussian inputs; top-2-plane error 5 % of a column's energy, *host*, memo-20 fwd20):"
          f" skip {sk:.2f}, 2-bit {1 - sk - full:.2f}, full {full:.2f} -> nibble bytes {nib:.2f} (TEAL 0.60), dots {dots:.2f} with full columns at 1.4")
    cb1 = P23.touched(nib) / P23.touched(0.6)
    row("P1 on both engines", dict(B1F, cbytes=cb1, gbytes=cb1, head_dense=True), base, kg=KG * dots / 0.6, kc=KC * dots / 0.6)
    row("P1 on the CPU shard only", dict(B1F, cbytes=cb1, head_dense=True), base, kc=KC * dots / 0.6)
    row("P1 on both engines with S1 on the GPU", dict(B1F, cbytes=cb1, gbytes=cb1, head_dense=True), base, kg=KG * 0.8 * dots / 0.6, kc=KC * dots / 0.6)
    row("for scale: TEAL deeper at P1's bytes is not at equal energy; bytes x 0.9, dots x 0.9", B1F, fac(D_C, scale={n: 0.9 for n in ("qkv", "o", "gate|up", "down")}))
    print("\n== 5. head rows on C2b + E6 strips ==")
    row("H-col column rule on the head, 20 % skipped (bytes x 0.82)", dict(B1F, head_scale=(0.82,) * 3), base)
    row("H-col 40 % skipped (bytes x 0.64)", dict(B1F, head_scale=(0.64,) * 3), base)
    row("HR hot rows exact (0.40 / 0.50 / 0.30 of rows), cold rows by a rank-512 sketch", dict(B1F, head_scale=(0.40, 0.50, 0.30), head_add=(0.5, 0.2, 0.9)), base)
    print("\n== 6. stacks ==")
    ks2 = dict(L1F, attn_lane=True)
    row("Z1 = C2 + KS + E6 strips (no B1; prefill on masked dense rows)", ks2, base)
    row("Z2 = Z1 + HR", dict(ks2, head_scale=(0.40, 0.50, 0.30), head_add=(0.5, 0.2, 0.9)), base)
    row("Z3 = Z1 + k,v at kept 0.80 (scenario, not measured)", ks2, fac(D_C, kv=(t(.58), t(.8), t(.8))))
    row("Z4 = Z2 + k,v at kept 0.80", dict(ks2, head_scale=(0.40, 0.50, 0.30), head_add=(0.5, 0.2, 0.9)), fac(D_C, kv=(t(.58), t(.8), t(.8))))
    row("Z1 with Llama-2 at 35 % skipped (T30's -ub 1 cell inside the pass line)", ks2, fac((0.58, 0.65, 0.60)))
    row("C2b with Llama-2 at 35 % skipped", B1F, fac((0.58, 0.65, 0.60)))
    print("\n== 7. terms outside the pass, C2b + E6 strips at 2,150 (ms per metric token), and the token-1 excess as a sensitivity ==")
    P23.SP[0] = base; P23.KA[0] = 1 / KC
    c = dict(B1F, Ag=B1F["Ag"] / KG, per_token_launch=B1F["per_token_launch"] + SEL)
    for i in range(3):
        r = B.decode(i, c, J.T2150, 32, 1); last = B.pass_parts(i, "2150", 1, c, B.design(i, "2150", 1, c))
        print(f"  {B.M[i]:9s} graph {r['graph']:5.1f} | unused last graph {last['pass'] / 32:4.2f} + spread {B.SPREAD[i]:4.2f} + token-1 excess x 0.5 {0.5 * B.P.TOK1[i]:4.2f} = {r['outside']:5.2f} | metric {r['metric']:5.1f}"
              f" | prefill by decode passes: {(188, 188, 156)[i]} positions x {last['pass'] - last['head']:4.1f} ms = {(188, 188, 156)[i] * (last['pass'] - last['head']) / 1e3:4.1f} s")
    P23.SP[0] = None; P23.KA[0] = 1.0
    for x in (0.0, 0.5, 1.0):
        row(f"C2b + E6 strips, token-1 excess x {x}", dict(B1F, tok1=x), base)
    row("Z5 = Z1 (C2 + KS) with the token-1 excess gone (prefill by decode passes keeps K and V in use)", dict(ks2, tok1=0.0), base)
    row("Z5 with Llama-2 at 35 % skipped", dict(ks2, tok1=0.0), fac((0.58, 0.65, 0.60)))
    row("Z5 with Llama-2 at 35 %, kg 1.5 and kc 2.1", dict(ks2, tok1=0.0), fac((0.58, 0.65, 0.60)), kg=1.5, kc=2.1)
    P23.IDXN[0] = 4.0

if __name__ == "__main__":
    main()
