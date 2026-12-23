#!/usr/bin/env python3
"""memo-29 lane A (Bonnie): work backwards from 12 tok/s. Loads memo-28's bonnie_price28.py UNCHANGED. Every output is *estimated*.
Run: nice -n 19 python3 -I -B bonnie_need12.py      Order Yi / Llama-2 / DeepSeek.
New here, nothing else:
  - terms(): the pass of a lane stack split into its terms (mirrors A.layer; asserted equal to it and to A.ev);
  - the frontier bytes / rate / overhead for 12;
  - FF: the FFN as ONE stage per layer (each engine owns a set of neurons: its gate and up rows and its down columns), by
    swapping A.tensors and A.design for n-group versions (asserted to reproduce memo-28 on the 4-group form);
  - ms per point of skipped share, for the budget question."""
import importlib.util, os, itertools
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p28", os.path.join(_h, "..", "memo-28-work", "bonnie_price28.py"))
A = importlib.util.module_from_spec(_s); _s.loader.exec_module(A)
B, P = A.B, A.P
f2 = lambda v: " / ".join(f"{x:.2f}" for x in v)
f1 = lambda v: " / ".join(f"{x:.1f}" for x in v)
ST = {"2,150": "2150", "1,555": "1555"}
chain = lambda us: dict(Lwarm=us / 1e3, Lcold=us / 1e3, Eg=0.0, slack=0.0, H=0.0, cold=())     # the lead's form (lead_combo28.py)
JOINS = (("measured joins", {}), ("chain 68 us", chain(68)), ("chain 34 us", chain(34)), ("F", dict(A.FJ, cold=())))
ENQ = 0.014            # ms per further enqueue behind one flush (*device*, R76; memo-19 section 3)
T4, D4 = A.tensors, A.design

def design_n(i, st, k, c):
    """A.design's 'as' branch for any number of groups (A.design has 4 written in)."""
    c = dict(c, _cl=1555.0 / B.STATES[st][0]); r = A.rates(i, st, c); ts = A.tensors(i); n = len(ts)
    opts = []
    for _, tt in ts:
        d = sum(b for _, b, e in tt if not e); e = sum(b for _, b, e in tt if e)
        opts.append([(min(d, s / 100 * (d + e)), max(0.0, s / 100 * (d + e) - d)) for s in range(0, 91, 2)])
    best = None
    for mask in itertools.product((0, 1), repeat=n):
        asg = [opts[j][25] if mask[j] else opts[j][0] for j in range(n)]
        for _ in range(3):
            for j in range(n):
                if mask[j]: asg[j] = min(opts[j][1:], key=lambda a: A.layer(i, r, c, asg[:j] + [a] + asg[j + 1:]))
        t = A.layer(i, r, c, asg)
        if best is None or t < best[0] - 1e-12: best = (t, tuple(asg))
    return best[1]

def tensors_ff(i):
    """FF: gate, up and down are one stage. Valid because y = sum over neurons n of down[:, n] * act(gate[n] . x) * (up[n] . x):
    a neuron's term needs x only, so an engine can run gate, up, the product and its down columns without the other engine."""
    q, o, gu, dn = T4(i)
    return (q, o, ("ffn", gu[1] + dn[1]))
_layer4 = A.layer
def layer_ff(i, r, c, asg):
    return _layer4(i, r, c, asg) + (2 * ENQ if sum(asg[2]) > 0 else 0.0)        # two more kernels queued behind the same flush

class form:
    """with form('ff'): FFN fused; with form('n4'): the 4-group form through design_n (the self-check)."""
    def __init__(s, kind): s.kind = kind
    def __enter__(s):
        A.design = design_n
        if s.kind == "ff": A.tensors, A.layer = tensors_ff, layer_ff
    def __exit__(s, *a): A.tensors, A.design, A.layer = T4, D4, _layer4

def terms(i, st, c):
    """the pass split into terms, ms. Mirrors A.layer and A.stage line by line; asserted against A.layer."""
    cl = 1555.0 / B.STATES[st][0]; c = dict(c, _cl=cl); r = A.rates(i, st, c); asg = A.design(i, st, 1, c)
    att = P.FA[i] * cl / B.LAYERS[i]; ts = A.tensors(i); t_ = A.touched(c["d"][i], c.get("idx", 4.0))
    o = dict(ffn=0.0, amv=0.0, kv=0.0, jfix=0.0, wait=0.0, joins=0, gb_gpu=0.0, gb_cpu=0.0); idle = 0.0
    for j, (name, tt) in enumerate(ts):
        gd, ge = asg[j]; pg, pe = asg[j - 1]
        d = sum(b for _, b, e in tt if not e); e = sum(b for _, b, e in tt if e)
        cold = (pg + pe <= 0) or (name in c["cold"])
        if name == "o":
            left = att - (min(att, idle) if c.get("ks") else 0.0); o["kv"] += left
            if c.get("ks"): cold = (pg + pe <= 0) or left > A.COLD_GAP
        Bg = ge + gd * r["g"] / r.get("grow", r["g"]); work = ((e - ge, r["sb"], r["sa"]), (d - gd, r["cb"], r["ca"]))
        key = "amv" if name in ("qkv", "o") else "ffn"
        o["gb_gpu"] += (ge * (t_ if c.get("s2_kg") else 1.0) + gd) / 1e3; o["gb_cpu"] += ((e - ge) * t_ + d - gd) / 1e3
        if Bg <= 0:
            o[key] += sum(b / a for b, _, a in work); idle = 0.0; continue
        tg = Bg / r["g"]; t = 0.0
        for b, rb, ra in work:
            if t < tg:
                if b <= rb * (tg - t): t += b / rb; continue
                b -= rb * (tg - t); t = tg
            t += b / ra
        end = max(t, tg + c["Eg"]); idle = end - t
        o[key] += max(t, tg); o["wait"] += end - max(t, tg); o["joins"] += 1
        o["jfix"] += (c["Lcold"] if cold else c["Lwarm"]) + c["launch_extra"] + c["H"] + c["slack"] + (2 * ENQ if name == "ffn" else 0.0)
    L = B.LAYERS[i]
    assert abs(sum(o[k] for k in ("ffn", "amv", "kv", "jfix", "wait")) - A.layer(i, r, c, asg)) < 1e-9
    o = {k: v * L for k, v in o.items()}
    pp = A.pass_parts(i, st, 1, c, asg)
    o.update(head=pp["head"], other=pp["other"] + c["per_token_launch"] + A.SEL, share=asg)
    o["pass"] = sum(o[k] for k in ("ffn", "amv", "kv", "jfix", "wait", "head", "other")); assert abs(o["pass"] - pp["pass"]) < 1e-9
    o["unused"] = o["pass"] / 32; o["spread"] = B.SPREAD[i]; o["metric"] = o["pass"] * 33 / 32 + B.SPREAD[i]
    return o

def toks(c, tn): return [1e3 / terms(i, ST[tn], c)["metric"] for i in range(3)]
PB = [(B.GOAL - B.SPREAD[i]) * 32 / 33 for i in range(3)]       # what one pass may cost at 12 (token-1 excess 0: PD start)

def demo():
    A.demo()
    base = A.X("as", ks=True)
    ref = A.ev(base)
    for tn in ST:                                                # terms() reproduces the decode loop in a held state
        mine = toks(base, tn)
        if tn == "1,555": assert all(abs(x - y) < 0.006 for x, y in zip(mine, ref[tn][0])), (mine, ref[tn][0])
    assert all(abs(x - y) < 0.006 for x, y in zip(toks(base, "2,150"), (10.23, 9.03, 8.90)))
    with form("n4"):                                             # design_n on four groups is A.design
        assert all(abs(x - y) < 0.006 for x, y in zip(toks(base, "2,150"), (10.23, 9.03, 8.90)))

def main():
    demo()
    print("All outputs *estimated*; inputs *device* unless said. Triples Yi / Llama-2 / DeepSeek. PD start (token-1 excess 0).")
    print("pass budget at 12 = (83.33 - spread) x 32 / 33 (the app's unused 33rd graph is in the metric): " + f1(PB) + " ms")

    print("\n== 1a. where the token goes, ms per metric token (pass terms x 33 / 32 are shown as 'pass'; unused graph and spread outside) ==")
    stacks = (("AS + KS, K1 16.6, measured joins (best from measured parts)", A.X("as", ks=True)),
              ("AS + KS, k1zm 20.8, chain 68 us (R86 Z and J pass, K killed)", A.X("as", ks=True, k1r=20.8, **chain(68))),
              ("S2 kg 1.1, k1zm 20.8, chain 34 us (memo-28's passing row)", A.X("as", ks=True, k1r=20.8, s2_kg=1.1, **chain(34))))
    hdr = f"  {'':10s}{'FFN mv':>8s}{'attn mv':>8s}{'KV attn':>8s}{'head':>6s}{'joins':>7s}{'wait':>6s}{'other':>6s}{'pass':>7s}{'unused':>7s}{'spread':>7s}{'token':>7s}{'tok/s':>7s}  joins  GB read GPU+CPU  joint GB/s  need"
    for lab, c in stacks:
        for tn in ST:
            print(f"  {lab}; state {tn}\n{hdr}")
            for i in range(3):
                o = terms(i, ST[tn], c); mv = o["ffn"] + o["amv"]; gb = o["gb_gpu"] + o["gb_cpu"]
                ovh = o["pass"] - mv
                print(f"  {B.M[i]:10s}{o['ffn']:8.1f}{o['amv']:8.1f}{o['kv']:8.1f}{o['head']:6.1f}{o['jfix']:7.1f}{o['wait']:6.1f}{o['other']:6.1f}{o['pass']:7.1f}"
                      f"{o['unused']:7.1f}{o['spread']:7.1f}{o['metric']:7.1f}{1e3 / o['metric']:7.2f}  {o['joins']:5.0f}  {o['gb_gpu']:.2f}+{o['gb_cpu']:.2f}={gb:.2f}"
                      f"  {gb / mv * 1e3:10.1f}  " + (f"{gb / (PB[i] - ovh) * 1e3:.1f} GB/s at this overhead {ovh:.1f}" if PB[i] > ovh else f"none: overhead {ovh:.1f} >= budget"))
    print("  CPU only at the 1,555 cap, S1 (no-sub + b1s c 1.125 + H1 + KV1 on Yi), token-1 excess as R81 measured:")
    for i in range(3):
        q = P.TQ[i] / A.C_B1S; fshare = 3 * B.FF * B.D / (3 * B.FF * B.D + 2 * B.D * B.D + 2 * B.KVD[i] * B.D)
        kv = P.FA[i] * (A.KV1_YI if i == 0 else 1); hd = P.TH[i] * A.H1; g = q + hd + kv + P.OTH[i]
        m = g * 33 / 32 + B.SPREAD[i] + P.TOK1[i]
        print(f"  {B.M[i]:10s}{q * fshare:8.1f}{q * (1 - fshare):8.1f}{kv:8.1f}{hd:6.1f}{0:7.1f}{0:6.1f}{P.OTH[i]:6.1f}{g:7.1f}{g / 32:7.1f}{B.SPREAD[i] + P.TOK1[i]:7.1f}{m:7.1f}{1e3 / m:7.2f}"
              f"      0  {P.BQ[i]:.2f} at {P.BQ[i] / q * 1e3:.1f} GB/s; 12 needs the body in {(B.GOAL - B.SPREAD[i] - P.TOK1[i]) * 32 / 33 - hd - kv - P.OTH[i]:.1f} ms = {P.BQ[i] / ((B.GOAL - B.SPREAD[i] - P.TOK1[i]) * 32 / 33 - hd - kv - P.OTH[i]) * 1e3:.1f} GB/s (CPU reads 29.9)")

    print("\n== 1b. frontier for 12: body GB per token <= joint GB/s x (pass budget - overhead) ==")
    print("  overhead = head + KV attention + joins + wait + other. Rows: overhead cases; columns: joint rate (GB/s of bytes really read).")
    rates = ((29.9, "CPU alone (R69, R72)"), (41.3, "CPU+GPU (R74)"), (45.2, "bus sum (R76 x4s)"), (51.0, "LPDDR5 nominal (recalled)"))
    print("  rates: " + "; ".join(f"{r} {n}" for r, n in rates))
    for tn in ST:
        print(f"  state {tn}: GB the body may read per token (full Q4_0 body {f2(P.BQ)}; P1 strips everywhere would read " + f2([P.BQ[i] * A.touched(A.KEPT[i]) for i in range(3)]) + ", k and v counted as strips)")
        for jl, j in JOINS:
            o = [terms(i, ST[tn], A.X("as", ks=True, k1r=20.8, **j)) for i in range(3)]
            ovh = [x["pass"] - x["ffn"] - x["amv"] for x in o]
            print(f"   overhead as AS + KS with {jl:<15s} {f1(ovh)} ms -> " + " | ".join(f"{r}: " + f2([max(0.0, (PB[i] - ovh[i]) * r / 1e3) for i in range(3)]) for r, _ in rates))
        fl = [terms(i, ST[tn], A.X("as", ks=True))["head"] + P.OTH[i] * 1555.0 / B.STATES[ST[tn]][0] + A.SEL for i in range(3)]
        print(f"   floor: head (H1) + other only         {f1(fl)} ms -> " + " | ".join(f"{r}: " + f2([(PB[i] - fl[i]) * r / 1e3 for i in range(3)]) for r, _ in rates))

    print("\n== 2. if R86 kills GPU column sparsity: GPU dense rows only (CPU strips, KS, head CPU + H1); tok/s 2,150 | 1,555 ==")
    def row(lab, c, kind=None):
        if kind:
            with form(kind): v = [toks(c, tn) for tn in ST]; n = [terms(i, "2150", c)["joins"] for i in range(3)]
        else: v = [toks(c, tn) for tn in ST]; n = [terms(i, "2150", c)["joins"] for i in range(3)]
        print(f"  {lab:<86s} {f2(v[0])} | {f2(v[1])}   joins {' / '.join(f'{x:.0f}' for x in n)}")
        return v
    DEEP = (0.47, 0.50, 0.52)     # HYPOTHESIS, not measured: GPU rows read the unmasked input, so half the rows carry no error; the CPU's skip is raised by 2^(1/3)
    for k1 in (16.6, 20.8):
        for jl, j in JOINS:
            row(f"4 stages, K1 {k1}, {jl}", A.X("as", ks=True, k1r=k1, **j))
            row(f"FF (FFN one stage), K1 {k1}, {jl}", A.X("as", ks=True, k1r=k1, **j), "ff")
    for jl, j in JOINS:
        row(f"FF + GPU rows unmasked, CPU kept {DEEP} (quality UNMEASURED), k1zm 20.8, {jl}", A.X("as", ks=True, k1r=20.8, d=DEEP, **j), "ff")
    print("  if J also dies (launched joins only) the FF rows with 'measured joins' are the design; if Z dies, the K1 16.6 rows.")
    for lab, c in (("FF, K1 16.6, measured joins", A.X("as", ks=True)), ("FF, k1zm 20.8, chain 68 us", A.X("as", ks=True, k1r=20.8, **chain(68)))):
        with form("ff"):
            for i in range(3):
                o = terms(i, "2150", c); tot = [sum(b for _, b, _e in tt) for _, tt in A.tensors(i)]
                print(f"   {lab:<28s} {B.M[i]:9s} FFN mv {o['ffn']:5.1f} attn mv {o['amv']:5.1f} KV {o['kv']:4.1f} head {o['head']:4.1f} joins {o['jfix']:4.1f} wait {o['wait']:4.1f} other {o['other']:3.1f}"
                      f" pass {o['pass']:5.1f} (budget {PB[i]:.1f}) | GPU share qkv / o / ffn " + " ".join(f"{(a + b) / t:.2f}" for (a, b), t in zip(o["share"], tot)))

    print("\n== 3. budget: ms per metric token for one more point of skipped share on the CPU strips, at 2,150 | 1,555 ==")
    def per_point(c):
        """mean over 10 points of deeper skip (the GPU share grid is 2 %, so one point alone is noise)"""
        return [[(terms(i, ST[tn], c)["metric"] - terms(i, ST[tn], dict(c, d=tuple(x - 0.10 for x in c["d"])))["metric"]) / 10 for i in range(3)] for tn in ST]
    def sublayer(c):
        """one attention sublayer (q, k, v, attention, o and their joins) per metric token, ms, at 2,150"""
        out = []
        for i in range(3):
            o = terms(i, "2150", c); nj = max(1, o["joins"]); ja = sum(1 for (a, b) in o["share"][:2] if a + b > 0) * B.LAYERS[i]
            out.append(((o["amv"] + o["kv"]) + (o["jfix"] + o["wait"]) * ja / nj) / B.LAYERS[i] * 33 / 32)
        return out
    for lab, c, kind in (("4 stages, K1 16.6, measured joins", A.X("as", ks=True), None),
                         ("FF, k1zm 20.8, chain 68 us", A.X("as", ks=True, k1r=20.8, **chain(68)), "ff"),
                         ("S2 kg 1.1, k1zm 20.8, chain 34 us (GPU skips too)", A.X("as", ks=True, k1r=20.8, s2_kg=1.1, **chain(34)), None)):
        if kind:
            with form(kind): v = per_point(c); sl = sublayer(c)
        else: v = per_point(c); sl = sublayer(c)
        print(f"  {lab:<52s} {f2(v[0])} | {f2(v[1])} ms per point; one attention sublayer removed at 2,150: {f2(sl)} ms")

if __name__ == "__main__":
    main()
