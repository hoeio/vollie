#!/usr/bin/env python3
"""memo-25 (Bonnie): Z5 = C2 + KS + PD re-priced at the measured column-rule cells (Yi 42 / Llama-2 35 / DeepSeek 38 % skipped;
T30, T42, *host*), three start states, with and without E6 strip scales, margins in ms per metric token; and the cells the
post-R83 build plan branches on. Loads memo-24's bonnie_price24.py UNCHANGED. Every output is *estimated*.
Run: python3 -I -B bonnie_z5_25.py      Order Yi / Llama-2 / DeepSeek; states cool | 2,150 | cap."""
import importlib.util, io, contextlib, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("p24", os.path.join(_h, "..", "memo-24-work", "bonnie_price24.py"))
M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
P23, B, J = M.P23, M.B, M.J
with contextlib.redirect_stdout(io.StringIO()): P23.demo()
ST = ("cool", "2,150", "cap")
f2 = lambda v: " / ".join(f"{x:.2f}" for x in v)
D = (0.58, 0.65, 0.62)                                   # kept share, nominal cells
# realised zeroed fraction per input at -ub 1 (the decode's setting), 40 chunks, *host*: t30-logs/yi-42-ub1-40.log,
# t30-logs/llama2-35kv-ub1-40.log, t42-logs/deepseek-38kv-ub1-40.log. Order down, gate|up, o, qkv.
REAL = ((0.4300, 0.4142, 0.4335, 0.4137), (0.3598, 0.3462, 0.3471, 0.3453), (0.3886, 0.3720, 0.3828, 0.3711))
Z5 = dict(M.L1F, attn_lane=True, tok1=0.0)               # C2 (row split + B7 + B4 + F) + KS + PD
C2PD = dict(M.L1F, tok1=0.0)                             # the same without KS
NOF = dict(P23.L1, attn_lane=True, tok1=0.0)             # no F: C1 + KS + PD, `o` cold
TOK1_MS = [x * 32 for x in B.P.TOK1]                     # the model's token-1 excess at x 1.0, ms on token 1

def fac_real():
    """stage factors from the realised per-input fractions (k, v dense on the two MHA subjects, as measured)."""
    f = []
    for i, (dn, gu, o, q) in enumerate(REAL):
        t = P23.touched
        mb = lambda r, c: r * c * B.BPW / 1e6
        qb, kvb = mb(B.D, B.D), 2 * mb(B.KVD[i], B.D)
        f.append({"qkv": (qb * t(1 - q) + kvb * (1.0 if P23.KV[i] else t(1 - q))) / (qb + kvb), "o": t(1 - o), "gate|up": t(1 - gu), "down": t(1 - dn)})
    return f

def z(c=Z5, idx=2.75, real=False, kg=M.KG, kc=M.KC, L=None, per=None, d=D):
    P23.IDXN[0] = idx
    c = dict(c)
    if L is not None: c.update(Lwarm=L, Lcold=L)
    o = M.tri(c, fac_real() if real else M.fac(d), kg=kg, kc=kc, per=per)
    P23.IDXN[0] = 4.0
    return o
def line(label, o, margin=True):
    print(f"  {label:<66s} " + " | ".join(f2(o[t][0]) for t in ST))
    if margin: print(f"  {'    margin to 83.33 ms, ms per metric token':<66s} " + " | ".join(f2([-g for g in o[t][1]]) for t in ST))
def held(c, st, idx=2.75, kg=M.KG, per=None):
    """clock held in one state for the whole decode"""
    P23.IDXN[0] = idx; P23.SP[0] = M.fac(D); P23.KA[0] = 1 / M.KC
    cc = dict(c, Ag=c["Ag"] / kg, per_token_launch=c["per_token_launch"] + M.SEL)
    r = [B.decode(i, dict(cc, **{k: v[i] for k, v in (per or {}).items()}), ((0, st),), 32, 1)["toks"] for i in range(3)]
    P23.SP[0] = None; P23.KA[0] = 1.0; P23.IDXN[0] = 4.0
    return r
def cross(i, kw, lo, hi, n=12):
    """largest x in [lo, hi] at which subject i still reaches 12 from the 2,150 start state (monotone; bisection, one subject priced).
    Returns lo if 12 is already missed there."""
    def ok(x):
        k = dict(kw(x)); P23.IDXN[0] = k.pop("idx", 2.75); c = dict(Z5); L = k.pop("L", None); per = k.pop("per", None) or {}
        if L is not None: c.update(Lwarm=L, Lcold=L)
        kg, kc = k.pop("kg", M.KG), k.pop("kc", M.KC); P23.SP[0] = M.fac(k.pop("d", D)); P23.KA[0] = 1 / kc
        c.update(Ag=c["Ag"] / kg, per_token_launch=c["per_token_launch"] + M.SEL, **{a: v[i] for a, v in per.items()})
        r = B.decode(i, c, J.T2150, 32, 1)["metric"] <= B.GOAL
        P23.SP[0] = None; P23.KA[0] = 1.0; P23.IDXN[0] = 4.0
        return r
    if not ok(lo): return lo
    for _ in range(n):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo

def main():
    # anchors: memo-24's Z5 row with Llama-2 at 35 % and the lead's R83 reference
    a = z(d=(0.58, 0.65, 0.60))["2,150"][0]; assert all(abs(x - y) < 0.006 for x, y in zip(a, (16.22, 12.26, 12.70))), a
    a = z()["2,150"][0]; assert all(abs(x - y) < 0.006 for x, y in zip(a, (16.22, 12.26, 12.50))), a
    assert z(real=True)["2,150"][0][1] < z()["2,150"][0][1]          # realised skip on Llama-2 is under the nominal 35 %: slower
    assert abs(cross(1, lambda k: dict(kg=k), 1.0, 3.0) - 1.40) < 0.02   # the lead's line: Llama-2 under 12 above kg 1.40
    print("All outputs *estimated*. tok/s Yi / Llama-2 / DeepSeek; cool | 2,150 | cap. kg 1.15, kc 1.6, F 4.7 us, token-1 excess 0.")
    print("\n== 1. Z5 at the measured cells (42 / 35 / 38 % skipped; k, v dense on Llama-2 and DeepSeek) ==")
    line("Z5, nominal shares, E6 strip scales", z())
    line("Z5, nominal shares, fp16 strip scales (no E6)", z(idx=4.0))
    line("Z5, realised -ub 1 shares per input, E6 strip scales", z(real=True))
    line("Z5, realised -ub 1 shares per input, no E6", z(real=True, idx=4.0))
    cb = tuple((2.75 + 32 * d) / (4.0 + 32 * d) for d in D)
    line("Z5, E6 scales on the CPU shard only (approx.: cbytes x %s)" % "/".join(f"{x:.3f}" for x in cb), z(dict(Z5, head_dense=True), idx=4.0, per=dict(cbytes=cb)))
    print("   E6's worth, ms per metric token (nominal): " + " | ".join(f2([a - b for a, b in zip(z(idx=4.0)[t][1], z()[t][1])]) for t in ST))
    print("\n== 2. terms at 2,150 (nominal, E6), ms per metric token ==")
    P23.IDXN[0] = 2.75; P23.SP[0] = M.fac(D); P23.KA[0] = 1 / M.KC
    c = dict(Z5, Ag=Z5["Ag"] / M.KG, per_token_launch=Z5["per_token_launch"] + M.SEL)
    for i in range(3):
        r = B.decode(i, c, J.T2150, 32, 1); p = B.pass_parts(i, "2150", 1, c, B.design(i, "2150", 1, c))
        print(f"  {B.M[i]:9s} graph {r['graph']:5.2f} (head {p['head']:.1f}, attention {p['attn']:.1f}, other {p['other']:.1f}) + last graph/32 {r['outside'] - B.SPREAD[i]:4.2f}"
              f" + spread {B.SPREAD[i]:4.2f} = metric {r['metric']:5.2f} | margin {B.GOAL - r['metric']:5.2f} | decode {r['seconds']:.2f} s, tokens by state {r['by_state']}")
    P23.SP[0] = None; P23.KA[0] = 1.0; P23.IDXN[0] = 4.0
    print("\n== 3. pieces taken out one at a time (nominal, E6) ==")
    line("Z5 without KS (C2 + PD)", z(C2PD))
    line("Z5 without PD, token-1 excess x 0.5 (memo-19's judgement)", z(dict(Z5, tok1=0.5)))
    line("Z5 without PD, token-1 excess x 1.0 (R81's CPU-path value)", z(dict(Z5, tok1=1.0)))
    line("Z5 without F (C1 + KS + PD, o cold)", z(NOF))
    line("Z5 without F, o warm", z(dict(NOF, cold=())))
    line("Z5 without F and without E6, o warm", z(dict(NOF, cold=()), idx=4.0))
    line("Z5 with the in-kernel threshold test (kg x 1.03)", z(kg=M.KG * 1.03))
    line("Z5, CPU strip kernel at kc 2.1", z(kc=2.1))
    line("stack per subject: Yi = C2 + PD, MHA subjects = Z5", {t: ([z(C2PD)[t][0][0]] + z()[t][0][1:], [z(C2PD)[t][1][0]] + z()[t][1][1:]) for t in ST})
    print("\n== 4. R83's cells, one moved at a time, then jointly (nominal; E6 unless said) ==")
    for kg in (1.30, 1.40, 1.50, 2.00): line(f"A: kg {kg:.2f}", z(kg=kg), margin=False)
    for kg in (1.50, 2.00): line(f"A: kg {kg:.2f} with S1 scale-late (x 0.8, a count by eye)", z(kg=kg * 0.8), margin=False)
    for L in (0.010, 0.018): line(f"B: F join {L * 1e3:.0f} us", z(L=L), margin=False)
    for r in (0.90, 0.80): line(f"B: F rate {r}", z(kg=M.KG / r), margin=False)
    for ms in (50, 107):
        per = dict(tok1=tuple(ms / t for t in TOK1_MS)); line(f"C: token-1 excess {ms} ms on every subject", z(per=per), margin=False)
    for st in ("1785", "1555"): print(f"  {'C: clock held at ' + st + ' for the whole decode':<66s} {'':>22s}| " + f2(held(Z5, st)))
    edge = dict(kg=1.30 / 0.90, L=0.010, per=dict(tok1=tuple(50 / t for t in TOK1_MS)))
    line("every cell at its pass edge (kg 1.30, k6 1.05, 10 us, rate 0.90, 50 ms)", z(kg=1.30 * 1.05 / 0.90, L=0.010, per=edge["per"]))
    line("the same, without E6 (kg 1.30, 10 us, rate 0.90, 50 ms)", z(idx=4.0, **edge))
    line("centre cells, without E6, token-1 excess 50 ms", z(idx=4.0, per=edge["per"]))
    print("   kill A, GPU strip kernel closed: GPU on dense rows of masked inputs, CPU on strips (AS + KS + F + PD), per subject at its share:")
    r = []
    for i in range(3):
        P23.IDXN[0] = 2.75; t = P23.touched(D[i]); P23.IDXN[0] = 4.0
        o = P23.price(dict(Z5, cbytes=t, head_dense=True), sp=None, kg=1.0, kc=M.KC * D[i], sel=M.SEL)
        r.append({s: (o[s][0][i], o[s][1][i]) for s in ST})
    line("AS + KS + F + PD", {s: ([x[s][0] for x in r], [x[s][1] for x in r]) for s in ST})
    print("\n== 5. lines for 12 at 2,150, one cell moved (nominal; bisection, 2,150 start state) ==")
    tk = lambda ms: dict(tok1=tuple(ms / t for t in TOK1_MS))
    for i in (1, 2):
        print(f"  {B.M[i]:9s} under 12 above: kg {cross(i, lambda k: dict(kg=k), 1.0, 3.0):.2f} (E6) / {cross(i, lambda k: dict(kg=k, idx=4.0), 1.0, 3.0):.2f} (no E6);"
              f" F join {cross(i, lambda L: dict(L=L / 1e3), 4.7, 200):.1f} us; token-1 excess {cross(i, lambda ms: dict(per=tk(ms)), 0, 300):.0f} ms (E6) /"
              f" {cross(i, lambda ms: dict(idx=4.0, per=tk(ms)), 0, 300):.0f} ms (no E6); kc {cross(i, lambda k: dict(kc=k), 1.6, 4.0):.2f}")
    print("\n== 6. kept share each MHA subject needs for 12 on Z5 at 2,150 (k, v dense); measured 0.65 / 0.62 ==")
    for lab, kw in (("E6", {}), ("no E6", dict(idx=4.0)), ("E6, kg 1.5", dict(kg=1.5))):
        print(f"  {lab:<12s} " + " / ".join(f"{cross(i, lambda d: dict(kw, d=tuple(d if j == i else D[j] for j in range(3))), 0.40, 0.90):.3f}" for i in (1, 2)))

    print("\n== 7. PD's own start state: lane prefill from a cool start through R76's trajectory (TRAJ_COOL, *device* steps), then the decode ==")
    for lab, idx in (("E6", 2.75), ("no E6", 4.0)):
        P23.IDXN[0] = idx; P23.SP[0] = M.fac(D); P23.KA[0] = 1 / M.KC
        c = dict(Z5, Ag=Z5["Ag"] / M.KG, per_token_launch=Z5["per_token_launch"] + M.SEL)
        for i in range(3):
            dsg = B.design(i, "U", 1, c); t = 0.0
            for _ in range((188, 188, 156)[i] - 1):                       # prompt positions without logits: a pass without the head
                p = B.pass_parts(i, B.state_at(B.TRAJ_COOL, t / 1e3), 1, c, dsg); t += p["pass"] - p["head"]
            traj = tuple((max(0.0, t0 - t / 1e3), s_) for t0, s_ in B.TRAJ_COOL if t0 > t / 1e3 or s_ == B.state_at(B.TRAJ_COOL, t / 1e3))
            r = B.decode(i, c, traj, 32, 1, design_state="U")
            print(f"  {lab:<6s} {B.M[i]:9s} prefill {t / 1e3:5.2f} s, decode starts in state {traj[0][1]:>4s}, {r['toks']:5.2f} tok/s, margin {B.GOAL - r['metric']:6.2f} ms, tokens by state {r['by_state']}")
        P23.SP[0] = None; P23.KA[0] = 1.0; P23.IDXN[0] = 4.0

    print("\n== 8. build stages as stacks (nominal shares): what each first device round would be priced at ==")
    C1 = dict(P23.L1, tok1=0.0)
    line("stage LG: launched lane, column rule, PD (C1 + PD), fp16 scales", z(C1, idx=4.0))
    line("stage LG with the head on the CPU (no B4)", z(dict(C1, head="cpu"), idx=4.0))
    line("stage LG + E6 strips", z(C1))
    line("stage LG + E6 + KS, o cold / o warm bracket: cold", z(NOF))
    line("   ... warm", z(dict(NOF, cold=())))
    line("stage F: + F (C2 + PD + E6), no KS", z(C2PD))
    line("stage Z5 with the head on the CPU (no B4)", z(dict(Z5, head="cpu")))
    line("stage Z5 (all pieces)", z())
    for i in range(3): assert z(C1, idx=4.0)["2,150"][0][i] < z(C1)["2,150"][0][i] < z(C2PD)["2,150"][0][i] <= z()["2,150"][0][i] + 1e-9

    print("\n== 9. the bus sum (R83 A2; the reference assumes 45.2 GB/s of touched bytes, GPU share 24.5) ==")
    for S in (43.0, 41.3, 38.0):
        line(f"Z5 at bus sum {S}, both shares scaled", z(dict(Z5, S=S, gbus=24.5 * S / 45.2)), margin=False)
        line(f"Z5 at bus sum {S}, the CPU's share takes the loss", z(dict(Z5, S=S)), margin=False)
    for lab, mk in (("both shares scaled", lambda S: dict(S=S, gbus=24.5 * S / 45.2)), ("the CPU's share takes the loss", lambda S: dict(S=S))):
        out = []
        for i in (1, 2):
            lo, hi = 30.0, 45.2                                           # smallest sum that still reaches 12 at 2,150
            for _ in range(12):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if z(dict(Z5, **mk(mid)))["2,150"][1][i] <= 0 else (mid, hi)
            out.append(f"{B.M[i]} {hi:.1f}")
        print(f"  bus sum needed for 12 at 2,150 ({lab}): " + ", ".join(out) + " GB/s")
    line("for scale: kg 1.5 and kc 2.1 together", z(kg=1.5, kc=2.1), margin=False)

if __name__ == "__main__":
    main()
