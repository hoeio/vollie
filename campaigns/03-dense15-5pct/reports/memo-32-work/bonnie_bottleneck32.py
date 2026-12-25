#!/usr/bin/env python3
"""memo-32 lane A (Bonnie): what 12 tok/s needs by term, and which stack of levers comes closest.
Loads memo-31's bonnie_lane31.py UNCHANGED (-> memo-30 -> memo-28 -> ... -> memo-18) and replaces two functions of its own instance:
  rates()  separate keep for the GPU's rows (dg) and the CPU's rows (d); width w with a cost per extra column on each engine
           (a on the CPU, cg on the GPU); bytes per Q4_0 byte of the GPU copy (gbytes: a lower-bit derived copy);
           the kept columns of w positions are a union; the share of the bus a slower GPU frees that the CPU really gets (free_x)
  layer()  the same join arithmetic, plus: attention per extra position, one join per FFN ('ff', 3 joins per layer)
and adds pass32(): head form (HS), lazy head and guess cost at width w, tokens per pass tau.
Every tok/s, ms and GB printed is *estimated*; inputs are *device* (R72 to R86) or *host* (tau, perplexity ratios) as marked.
Order Yi / Llama-2 / DeepSeek. No model is loaded.
Run:  taskpolicy -b nice -n 19 python3 -I -B bonnie_bottleneck32.py > bonnie-bottleneck32-out.txt     (about 3 minutes)
Band: memo-31's delta method on the ms of one pass (each uncertain input alone at its 10 % and 90 % value, changes added over 20,000
seeded draws), then tau is drawn and divides the pass, then memo-31's two judgement factors (model error, share of the gain realised)."""
import importlib.util, os, random
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("b31", os.path.join(_h, "..", "memo-31-work", "bonnie_lane31.py")); L31 = importlib.util.module_from_spec(_s); _s.loader.exec_module(L31)
A, B, P = L31.A, L31.B, L31.P
P23 = A.P23
f2 = A.f2; f1 = A.f1
TODAY, KEPT = L31.TODAY, A.KEPT
Z10 = 1.2816

# ---- inputs new in this memo ---------------------------------------------------------------------------------------------
A_C, CG_C = 1.65, 1.70      # cost of 2 columns / 1: CPU 1.65 (*host*, memo-20 T1, no-sub kernel); GPU never measured (judgement; memo-19 assumed 1.49, upstream _mc3 3.3 on *device* R75)
TAU = {"scored": (1.524, 1.333, 1.391), "set": (1.359, 1.450, 1.472)}        # *host*, memo-21 V1 (rule T). The claim is scored on the scored prompt (31 pairs)
TAU_SD = 0.085              # 1 sd of tau: 31 pairs at acceptance about 0.4 gives 0.088 (binomial); judgement that the phone's text is no better
GUESS_MS = B.GUESS_MS       # one small-head evaluation per extra position, ms at 1,555 (memo-18)
K1G = (12.7, 16.2, 20.1)    # K1g beside the GPU, GB/s touched: Ebony's prediction 1.25 x K1 (0.98 to 1.55), memo-31; unmeasured
K1G_ALONE = 19.4            # K1's arithmetic bound at 2,150 from R86 Z (16.95 at 1,881 scaled by clock): *estimated*
SF_US = (0.200, 0.090, 0.050)   # single-submission join, all-in ms per join: formula 78 us at a 100 us pad + 3.3 % misses (R86 J) = about 90; bad end = no better than launched p50
N3_BYTES, N3_ARITH = 14.0 / 18.0, (1.30, 1.10, 1.00)     # 3-bit fields + the block scale: 14 of 18 bytes; arithmetic penalty of a 3-bit kernel: unbuilt, judgement
P_SF = 0.25                 # judgement: a queued kernel inside one submission really starts within the pad (R76: 14 us; R86 J's chain, flushed per join, did not). Ebony: 0.05
HS_SHARE = (55 / 215, 39 / 108, 75 / 344)                # bytes the shortlist head reads / the head's bytes (*host* form sizes, memo-30 ebony-night 9.x)
HS_TABLE = (0.033, 0.016, 0.052)                         # GB, int8 table per subject (memo-30)
# perplexity ratios to stock, the worse of -b 512 and -ub 1 (*host*, 40-chunk screens unless said):
Q = dict(lane=(1.0000, 1.0010, 1.0000),                  # emulated lane, -ub 1 (memo-31): 0.9982 / 1.0010 / 0.9995, floored at 1
         gd50=(1.0124, 1.0248, 1.0152), gd65=(1.0167, 1.0284, 1.0155),      # E31-3 (memo-31 section 7)
         full=(1.0390, 1.0335, 1.0386),                  # P1 gates, the rule on every row
         hs=(1.0198, 1.0159, 1.0140),                    # E30-3, form chosen on train
         n3=(1.032, 1.020, 1.016),                       # NOT measured: half of E5's L8 on all weights (1.064 / 1.040 / 1.031, 2 chunks, error 1 to 5 %)
         c8=(1.030, 1.0225, 1.0225),                     # NOT measured: Ebony's memo-32 estimate for a whole-body companded 3-bit copy, +1.5 to +3 %, Yi at the upper end
         ff=(1.000, 1.000, 1.000))                       # NOT measured: down's sum split in two; expected at rounding level
SHAPE, ROW, S2R, MB = L31.SHAPE, L31.ROW, L31.S2R, L31.MB

def union(d, w, rho):
    """kept share of columns when w positions share one pass: rho = 0 independent masks, 1 identical masks. Never measured."""
    if d >= 1.0 or w == 1: return d
    u = d
    for _ in range(w - 1): u = u + (1 - rho) * d * (1 - u)
    return u

def rates(i, st, c):
    w = c.get("w", 1); aw = 1 + (c.get("a", A_C) - 1) * (w - 1); cgw = 1 + (c.get("cg", CG_C) - 1) * (w - 1)
    f, gm, m = B.STATES[st]; rho = c.get("rho", 0.0)
    dc, dg = union(c["d"][i], w, rho), union(c.get("dg", c["d"])[i], w, rho)
    gby = c.get("gbytes", 1.0); gar = c.get("g_arith_x", 1.0) * cgw
    P23.KA[0] = c.get("ka", 1.0)
    en0 = B.engines(i, st, 1, dict(c, gbytes=1.0))                                               # memo-31's engines: the GPU draws its full bus share
    en = B.engines(i, st, 2, dict(c, e=aw - 1, gmode="kernel", Ag2=2 * c["Ag"] / gar)) if (w > 1 or gby != 1.0 or gar != 1.0) else en0
    P23.KA[0] = 1.0
    if en is not en0:                                                                            # the CPU gets free_x of the bus the GPU no longer draws
        rb = en0["rb"] + c.get("free_x", 0.5) * (en["rb"] - en0["rb"])
        en = dict(en, rb=rb, cb=B.inv_couple(rb, en["A"], c["alpha"]))
    t = A.touched(dc); s2 = dict(c.get("s2") or ()); grp = {}
    for name, sh in SHAPE.items():
        rows = min(c.get("g_plain", c["gbus"]) / gby, ROW[sh] * gm / 840.0 / gar); g, is2 = rows, False
        if sh in s2 and dg < 1.0:
            v = min(c["gbus"] / A.touched(dg), s2[sh] * gm / 840.0 * 0.6 / dg / cgw)             # S2 is arithmetic-bound (R86 P cell 3)
            if v > rows: g, is2 = v, True
        if c["cpu"] == "dense":
            sb, sa = min(en["ca"], en["cb"] * (c.get("cb_s2x", 1.0) if is2 else 1.0)), en["ca"]
        else:
            cap = 1e9 if w == 1 else K1G_ALONE * f / 2207.75 / aw                                # K1's arithmetic, per extra column
            sb = min(en["rb"], c["k1b"] * (L31.K1_S2 / L31.K1_BESIDE if is2 else 1.0), cap) / t; sa = min(c["k1a"], cap) / t
        grp[name] = (g, rows, sb, sa)
    return dict(g=en["g"], grow=en["g"], cb=en["cb"], ca=en["ca"], sb=en["cb"], sa=en["ca"], grp=grp)

def layer(i, r, c, asg):
    w = c.get("w", 1)
    att = 0.0 if c.get("att0") else P.FA[i] * c["_cl"] / B.LAYERS[i] * (1 + c.get("par_attn32", 1.0) * (w - 1))
    tot = idle = 0.0; ts_all = A.tensors(i); j = 0
    while j < len(ts_all):
        name, ts = ts_all[j]; gd, ge = asg[j]; pg, pe = asg[j - 1]
        d = sum(b for _, b, e in ts if not e); e = sum(b for _, b, e in ts if e)
        g, grow, sb, sa = r["grp"][name]; rj = dict(r, g=g)
        cold = (pg + pe <= 0) or (name in c["cold"])
        if name == "o":
            left = att - (min(att, idle) if c.get("ks") else 0.0); tot += left
            if c.get("ks"): cold = (pg + pe <= 0) or left > A.COLD_GAP
        if c.get("b1") and name == "qkv":                                    # one join per attention block (heads split; needs a GPU attention kernel, unpriced:
            n2, t2 = ts_all[j + 1]; gd2, ge2 = asg[j + 1]; g2, grow2, sb2, sa2 = r["grp"][n2]      # attention is charged in full to the CPU and not hidden)
            e2 = sum(b for _, b, el in t2 if el)
            if gd + ge > 0 and ge2 > 0:
                ms, idle = A.stage(ge + gd * g / grow + ge2 * g / g2, ((e - ge, sb, sa), (d - gd, r["cb"], r["ca"]), (e2 - ge2, sb2, sa2)), rj, c, cold)
                tot += ms + att; j += 2; continue
        if c.get("ff") and name == "gate|up":                                # one join per FFN: each engine runs its neurons through gate, up, SwiGLU and down
            n2, t2 = ts_all[j + 1]; gd2, ge2 = asg[j + 1]; g2, grow2, sb2, sa2 = r["grp"][n2]
            e2 = sum(b for _, b, el in t2 if el)
            if ge + ge2 > 0:
                Bg = ge + ge2 * g / g2                                       # the GPU's `down` bytes in units of the gate|up rate
                ms, idle = A.stage(Bg, ((e - ge, sb, sa), (e2 - ge2, sb2, sa2)), rj, c, cold); tot += ms; j += 2; continue
        if c.get("joins7") and len(ts) > 1 and gd + ge > 0:
            for n, (_, b, el) in enumerate(ts):
                sh = (ge / e if el else gd / d) if (e if el else d) > 0 else 0.0
                ms, idle = A.stage(b * sh * (1.0 if el else g / grow), ((b * (1 - sh), sb if el else r["cb"], sa if el else r["ca"]),), rj, c, cold and n == 0)
                tot += ms
        else:
            ms, idle = A.stage(ge + gd * g / grow, ((e - ge, sb, sa), (d - gd, r["cb"], r["ca"])), rj, c, cold); tot += ms
        j += 1
    return tot
A.rates, A.layer = rates, layer

JOIN0 = dict(Lwarm=0.0, Lcold=0.0, Eg=0.0, H=0.0, slack=0.0, launch_extra=0.0, cold=())
def sf(ms): return dict(Lwarm=ms, Lcold=ms, Eg=0.0, H=0.0, slack=0.0, launch_extra=0.0, cold=())

def stack(kind="b", **kw):
    """memo-31's stack() plus this memo's keys. kind 'gd' = dense CPU rows, S2 under the rule on the GPU's rows."""
    if kind == "gd":
        c = L31.stack("d"); c.update(cpu="dense", dg=KEPT, d=(1.0,) * 3, cb_s2x=1.11)
    else: c = L31.stack(kind)
    if kw.pop("k1g", False): c.update(k1b=K1G[1], k1a=K1G_ALONE)
    if kw.pop("n3", False): c.update(gbytes=N3_BYTES, g_arith_x=N3_ARITH[1])
    if kw.pop("c8", False): c.update(gbytes=N3_BYTES, cbytes=N3_BYTES, g_arith_x=N3_ARITH[1], ka=1 / N3_ARITH[1])     # both engines read a 3-bit copy; arithmetic x 1.1 on both
    if kw.pop("sfj", False): c.update(sf(SF_US[1]))
    if kw.pop("hs", False): c.update(head_x32=HS_SHARE)
    w = kw.get("w", 1)
    if w > 1 and "tau" not in kw: c["tau"] = TAU["scored"] if w == 2 else tuple(1 + (t - 1) + 0.6 * (t - 1) ** 2 for t in TAU["scored"])   # width 3: ASSUMED, no host count
    c.update(kw); return c

def parts(i, st, c, dsg=None):
    """one pass of width w by term, and the ms per metric token (steady state: pass / tau + one unused width-1 graph per 32 + spread)."""
    w = c.get("w", 1); tau = c.get("tau", (1.0,) * 3)[i] if w > 1 else 1.0
    cl = 1555.0 / B.STATES[st][0]
    if dsg is None: dsg = A.design(i, st, 1, c)
    p = A.pass_parts(i, st, 1, c, dsg)
    hx = c.get("head_x32", (1.0,) * 3)[i]
    head = p["head"] * hx * (tau if w > 1 else 1.0)                          # lazy head: an extra position's head only when its guess held
    other = p["other"] * w; guess = GUESS_MS * cl * (w - 1)
    ps = p["body"] + head + other + guess + c["per_token_launch"] + A.SEL
    if w > 1:
        c1 = dict(c, w=1); q = A.pass_parts(i, st, 1, c1, dsg); last = q["body"] + q["head"] * hx + q["other"] + A.SEL
    else: last = ps
    out = last / 32 + B.SPREAD[i]
    return dict(body=p["body"], head=head, other=other + guess + A.SEL, **{"pass": ps}, tau=tau, outside=out, metric=ps / tau + out, dsg=dsg)
def ms3(c, st): return [parts(i, st, c)["metric"] for i in range(3)]
def toks(c, st): return [1e3 / x for x in ms3(c, st)]
def split(i, st, c):
    """the pass by term: read (bytes at the engines' rates, no join cost, no attention), joins, attention left visible, head, other."""
    p = parts(i, st, c); dsg = p["dsg"]; cc = dict(c, _cl=1555.0 / B.STATES[st][0]); r = A.rates(i, st, cc); L = B.LAYERS[i]
    full = L * A.layer(i, r, cc, dsg); nj = L * A.layer(i, r, dict(cc, **JOIN0), dsg); rd = L * A.layer(i, r, dict(cc, att0=True, **JOIN0), dsg)
    gb = L * sum(a + b for a, b in dsg) / 1e3
    return dict(read=rd, joins=full - nj, attn=nj - rd, head=p["head"], other=p["other"], outside=p["outside"], metric=p["metric"], gpu_gb=gb, rate=P.BQ[i] / rd * 1e3,
                njoin=L * sum(1 for a, b in dsg if a + b > 0) - (L if c.get("ff") else 0) - (L if c.get("b1") else 0), tau=p["tau"], pass_=p["pass"])

def cpu_today(i, st):
    """today's CPU path by term: memo-18's terms (R81 base arm, *device* at 1,555) scaled by the clock, + H1, PD start, b1s as x 1.03 on the mat-vecs."""
    cl = 1555.0 / B.STATES[st][0]
    q = P.couple(P.BQ[i] / P.R_CPU * 1e3, P.KQ[i] * cl) / 1.03; h = P.couple(P.BH[i] / P.R_CPU * 1e3, P.KH[i] * cl) * A.H1
    at, ot = P.FA[i] * cl, P.OTH[i] * cl; ps = q + h + at + ot
    return dict(read=q, joins=0.0, attn=at, head=h, other=ot, outside=ps / 32 + B.SPREAD[i], metric=ps * 33 / 32 + B.SPREAD[i])

def selftest():
    for kind, want in (("b", (8.24, 7.41, 7.47)), ("d", (9.30, 8.15, 8.05)), ("c", (8.51, 7.60, 7.59))):          # memo-31's centre rows, 2,150
        got = toks(stack(kind), "2150"); assert all(abs(a - b) < 0.006 for a, b in zip(got, want)), (kind, got)
    got = toks(stack("d"), "1555"); assert all(abs(a - b) < 0.006 for a, b in zip(got, (8.96, 7.89, 7.72))), got
    got = toks(stack("b", joins7=True, launch_extra=0.0), "2150"); assert all(abs(a - b) < 0.006 for a, b in zip(got, (7.62, 6.50, 6.61))), got
    assert abs(union(0.6, 2, 0.0) - 0.84) < 1e-9 and union(0.6, 2, 1.0) == 0.6 and union(1.0, 3, 0.0) == 1.0
    # limits: a free second column with tau 2 nearly halves the graph time; width 1 ignores a, cg and tau
    c = stack("b"); a = ms3(c, "2150"); b = ms3(dict(c, a=9.0, cg=9.0, tau=(2.0,) * 3), "2150"); assert all(abs(x - y) < 1e-9 for x, y in zip(a, b))
    s = split(0, "2150", c); assert abs(s["read"] + s["joins"] + s["attn"] - parts(0, "2150", c)["body"]) < 1e-6

# ---- band ------------------------------------------------------------------------------------------------------------------
def s2set(v): return dict(s2=(("tall", S2R["tall"] * (0.93, 1.0, 1.05)[v]), ("sq", MB / ((1.801, 1.614, 1.428)[v] * 0.6 * 895.11) * 1e3)))
PARAMS = {   # name: (10 % value [bad], centre, 90 % value [good]), how it enters, which stacks use it
    "tail":   ((0.160, L31.TAIL, 0.030), lambda v: dict(slack=A.MEAS["slack"] + v), lambda c: c["Eg"] > 0),
    "sfj":    (SF_US, lambda v: sf(v), lambda c: c["Eg"] == 0 and c["Lwarm"] > 0),
    "gbus":   ((22.5, L31.GBUS, 25.5), lambda v: dict(gbus=v), lambda c: True),
    "S":      ((41.3, 45.2, 46.5), lambda v: dict(S=v), lambda c: True),
    "k1b":    ((11.5, L31.K1_BESIDE, 14.5), lambda v: dict(k1b=v), lambda c: c["cpu"] == "k1" and c["k1b"] == L31.K1_BESIDE),
    "k1g":    (K1G, lambda v: dict(k1b=v), lambda c: c["cpu"] == "k1" and c["k1b"] != L31.K1_BESIDE),
    "s2":     ((0, 1, 2), s2set, lambda c: bool(c.get("s2"))),
    "cb_s2x": ((1.00, 1.11, 1.25), lambda v: dict(cb_s2x=v), lambda c: bool(c.get("s2")) and c["cpu"] == "dense"),
    "a":      ((1.85, A_C, 1.50), lambda v: dict(a=v), lambda c: c.get("w", 1) > 1),
    "cg":     ((2.10, CG_C, 1.40), lambda v: dict(cg=v), lambda c: c.get("w", 1) > 1),
    "free_x": ((0.0, 0.5, 1.0), lambda v: dict(free_x=v), lambda c: c.get("w", 1) > 1 or c.get("gbytes", 1.0) != 1.0),
    "rho":    ((0.0, 0.0, 0.5), lambda v: dict(rho=v), lambda c: c.get("w", 1) > 1 and bool(c.get("s2"))),
    "n3ar":   (N3_ARITH, lambda v: dict(g_arith_x=v), lambda c: c.get("gbytes", 1.0) != 1.0 and c.get("cbytes", 1.0) == 1.0),
    "c8ar":   (N3_ARITH, lambda v: dict(g_arith_x=v, ka=1 / v), lambda c: c.get("cbytes", 1.0) != 1.0),
}
GPU_MIX, P_JOINS7, PHI, MF = L31.GPU_MIX, L31.P_JOINS7, L31.PHI, L31.MF
REF = {"2150": TODAY, "1555": tuple(L31.cpu_only(i, "1555", b1s=1.0)[1] * 1.03 for i in range(3))}

def band(c0, st, n=20000, seed=32, tau_sd=TAU_SD):
    """-> centre tok/s, samples (triples), the deltas in ms of one pass. The pass is what the inputs move; tau then divides it."""
    w = c0.get("w", 1)
    def pm(c, s=st): return [(lambda p: (p["pass"], p["outside"]))(parts(i, s, c)) for i in range(3)]
    base = pm(c0); used = [p for p, (_, _, use) in PARAMS.items() if use(c0)]
    dl = {}
    for p in used:
        (lo, _, hi), mk, _u = PARAMS[p]
        dl[p] = tuple([x[0] - y[0] for x, y in zip(pm(dict(c0, **mk(v))), base)] for v in (lo, hi))
    d7 = [x[0] - y[0] for x, y in zip(pm(dict(c0, joins7=True, ff=False, b1=False)), base)] if c0["Eg"] > 0 else [0.0] * 3
    dg = [(wt, [x[0] - y[0] for x, y in zip(pm(c0, gs), base)]) for gs, wt in GPU_MIX[st]]
    tau0 = [parts(i, st, c0)["tau"] for i in range(3)]
    rnd = random.Random(seed); out = []; ref = REF[st]
    for _ in range(n):
        ps = [b[0] for b in base]
        for p in used:
            z = rnd.gauss(0, 1)
            for i in range(3): ps[i] += L31.interp(z, dl[p][0][i], dl[p][1][i])
        if rnd.random() < P_JOINS7: ps = [m + x for m, x in zip(ps, d7)]
        u = rnd.random(); acc = 0.0
        for wt, d in dg:
            acc += wt
            if u <= acc: ps = [m + x for m, x in zip(ps, d)]; break
        z = max(-2.0, min(2.0, rnd.gauss(0, 1))); mf = 1.0 + (MF[0] - 1.0) * (-z if z < 0 else 0) / Z10 + (MF[2] - 1.0) * (z if z > 0 else 0) / Z10
        z = max(-2.0, min(2.0, rnd.gauss(0, 1))); phi = min(1.1, PHI[1] + ((PHI[1] - PHI[0]) * z if z < 0 else (PHI[2] - PHI[1]) * z) / Z10)
        zt = max(-2.0, min(2.0, rnd.gauss(0, 1)))                              # one draw for the three subjects: the text is shared
        row = []
        for i in range(3):
            tau = max(1.0, tau0[i] + tau_sd * zt) if w > 1 else 1.0
            ms = ps[i] * mf / tau + base[i][1]
            row.append(ref[i] + phi * (1e3 / ms - ref[i]))
        out.append(tuple(row))
    return [1e3 / (b[0] / t + b[1]) for b, t in zip(base, tau0)], out, dict(dl=dl, d7=d7, dg=dg, base=base, tau0=tau0)
def qn(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]

def quality(keys):
    r = [1.0] * 3
    for k in keys: r = [x * y for x, y in zip(r, Q[k])]
    return r
def memory(c, st, strips, extra=(0.0,) * 3):
    """GB: GPU copy as kgsl pages (x 1.167, R75 x4r), CPU strips (anonymous), served pages still read, extra tables -> total, pinned or anonymous."""
    res_today = (3.331, 3.752, 3.765); KG = 1.75 / 1.50; out = []
    for i in range(3):
        gb = B.LAYERS[i] * sum(a + b for a, b in A.design(i, st, 1, c)) / 1e3
        gpu = gb * c.get("gbytes", 1.0) * KG
        cby = c.get("cbytes", 1.0)
        anon = (P.BQ[i] - gb) * cby if (strips or cby != 1.0) else 0.0          # strips, or the CPU's lower-bit copy
        served = res_today[i] - (P.BQ[i] if (strips or cby != 1.0) else gb)
        out.append((gpu, anon, served, extra[i], gpu + anon + served + extra[i], gpu + anon + extra[i], gb / P.BQ[i]))
    return out

# ---- the stacks ---------------------------------------------------------------------------------------------------------------
# name: (label, config, perplexity keys, CPU strips?, extra GB, draft-type?, P(the levers exist and pass their own gates) [judgement], note)
def STACKS():
    hs = HS_TABLE; w2x = tuple(0.04 for _ in range(3))    # width 2: small head + second-position buffers, about 0.04 GB (memo-21: 36 MB for V4's form): *estimated*
    add = lambda a, b: tuple(x + y for x, y in zip(a, b))
    return [
        ("b",        "(b) lane, dense rows, 4 launched joins [first build]", stack("b"), ("lane",), False, (0,) * 3, False, 0.90),
        ("d",        "(d) memo-31: full rule, K1 strips as measured + S2", stack("d"), ("lane", "full"), True, (0,) * 3, False, 0.75),
        ("GD",       "GD = b + rule on the GPU's rows (S2), CPU dense", stack("gd"), ("lane", "gd50"), False, (0,) * 3, False, 0.75),
        ("GD+K1g",   "GD + K1g strips on the CPU (= d with K1g; full rule)", stack("d", k1g=True), ("lane", "full"), True, (0,) * 3, False, 0.75 * 0.35),
        ("GD+FF",    "GD + one join per FFN (3 joins)", stack("gd", ff=True), ("lane", "gd65", "ff"), False, (0,) * 3, False, 0.75 * 0.6),
        ("GD+SF",    "GD + single-submission joins", stack("gd", sfj=True), ("lane", "gd65"), False, (0,) * 3, False, 0.75 * P_SF),
        ("GD+HS",    "GD + shortlist head", stack("gd", hs=True), ("lane", "gd50", "hs"), False, hs, False, 0.75 * 0.7),
        ("b+N3",     "b + GPU copy at 3 bits (14 of 18 bytes)", stack("b", n3=True), ("lane", "n3"), False, (0,) * 3, False, 0.90 * 0.3),
        ("C8",       "b on a whole-body 3-bit copy (both engines)", stack("b", c8=True), ("lane", "c8"), False, (0,) * 3, False, 0.90 * 0.2),
        ("C8+FF",    "C8 + one join per FFN", stack("b", c8=True, ff=True), ("lane", "c8", "ff"), False, (0,) * 3, False, 0.90 * 0.2 * 0.6),
        ("C8+FF+HS", "C8 + FF + shortlist head", stack("b", c8=True, ff=True, hs=True), ("lane", "c8", "ff", "hs"), False, hs, False, 0.90 * 0.2 * 0.6 * 0.7),
        ("C8+FF+B1+HS", "C8 + FF + B1 (2 joins) + HS [Ebony's N0c]", stack("b", c8=True, ff=True, b1=True, hs=True), ("lane", "c8", "ff", "hs"), False, hs, False, 0.90 * 0.2 * 0.6 * 0.3 * 0.7),
        ("NS+B1",    "GD + FF + B1 (2 joins) + HS, no SF", stack("gd", ff=True, b1=True, hs=True), ("lane", "gd65", "ff", "hs"), False, hs, False, 0.75 * 0.6 * 0.3 * 0.7),
        ("NS2+B1",   "GD + K1g + FF + B1 (full rule), no SF", stack("d", k1g=True, ff=True, b1=True), ("lane", "full", "ff"), True, (0,) * 3, False, 0.75 * 0.35 * 0.6 * 0.3),
        ("NS",       "no SF, no strips: GD + FF + HS", stack("gd", ff=True, hs=True), ("lane", "gd65", "ff", "hs"), False, hs, False, 0.75 * 0.6 * 0.7),
        ("NS2",      "no SF: GD + K1g + FF (full rule)", stack("d", k1g=True, ff=True), ("lane", "full", "ff"), True, (0,) * 3, False, 0.75 * 0.35 * 0.6),
        ("ND",       "best without draft: GD + K1g + FF + SF + HS", stack("d", k1g=True, ff=True, sfj=True, hs=True), ("lane", "full", "ff", "hs"), True, hs, False, 0.75 * 0.35 * 0.6 * P_SF * 0.7),
        ("ND-",      "without K1g: GD + FF + SF + HS", stack("gd", ff=True, sfj=True, hs=True), ("lane", "gd65", "ff", "hs"), False, hs, False, 0.75 * 0.6 * P_SF * 0.7),
        ("ND2",      "without HS: GD + K1g + FF + SF (full rule)", stack("d", k1g=True, ff=True, sfj=True), ("lane", "full", "ff"), True, (0,) * 3, False, 0.75 * 0.35 * 0.6 * P_SF),
        ("b+W2",     "b + width 2 [owner]", stack("b", w=2), ("lane",), False, w2x, True, 0.90 * 0.6),
        ("b+W2+FF+HS", "b + width 2 + FF + HS, no SF [owner]", stack("b", w=2, ff=True, hs=True), ("lane", "ff", "hs"), False, add(w2x, hs), True, 0.90 * 0.6 * 0.6 * 0.7),
        ("b+W2+FF+B1+HS", "b + width 2 + FF + B1 + HS, no SF [owner]", stack("b", w=2, ff=True, b1=True, hs=True), ("lane", "ff", "hs"), False, add(w2x, hs), True, 0.90 * 0.6 * 0.6 * 0.3 * 0.7),
        ("b+W2+SF",  "b + width 2 + single-submission joins [owner]", stack("b", w=2, sfj=True), ("lane",), False, w2x, True, 0.90 * 0.6 * P_SF),
        ("b+W2+FF+SF+HS", "b + width 2 + FF + SF + HS [owner]", stack("b", w=2, ff=True, sfj=True, hs=True), ("lane", "ff", "hs"), False, add(w2x, hs), True, 0.90 * 0.6 * 0.6 * P_SF * 0.7),
        ("b+W3+FF+SF+HS", "b + width 3 + FF + SF + HS [owner; tau assumed]", stack("b", w=3, ff=True, sfj=True, hs=True), ("lane", "ff", "hs"), False, add(w2x, hs), True, 0.90 * 0.4 * 0.6 * P_SF * 0.7),
    ]

def main():
    selftest()
    print("memo-32, Bonnie: what 12 tok/s needs, and the nearest stack. All tok/s, ms, GB *estimated*; inputs *device* / *host* as the memo says. Yi / Llama-2 / DeepSeek.")
    print("self-test passed: memo-31's centre rows (b) 8.24 / 7.41 / 7.47, (c), (d) 9.30 / 8.15 / 8.05 at 2,150, (d) at 1,555, (b) with one launch per tensor")

    print("\n== 0. the byte bound (arithmetic on *device* numbers) ==")
    res = (3.331, 3.752, 3.765)
    for lab, S in (("bus sum 45.2 GB/s (R76, *device*)", 45.2), ("41.3 (R74)", 41.3), ("46.5 (memo-19 top)", 46.5), ("LPDDR5-6400 x 4 channels x 16 bit: 51.2 GB/s, the interface's nominal peak (*published*)", 51.2)):
        print(f"  {lab:<88s} body only {f2([S / P.BQ[i] for i in range(3)])} | body + head {f2([S / (P.BQ[i] + P.BH[i]) for i in range(3)])} | resident file {f2([S / r for r in res])} tok/s")
    print("  body bytes per token (Q4_0 mat-vecs) " + f2(P.BQ) + " GB, head " + f2(P.BH) + " GB; nothing else is in these rows: no join, no attention, no other op, no spread")

    print("\n== 1. requirements by term, ms per metric token (pass x 33/32 + spread; the 33rd graph and the spread are 'outside') ==")
    for st in ("2150", "1555"):
        print(f"  -- state {st} --")
        for i in range(3):
            t = cpu_today(i, st); s = split(i, st, stack("b")); goal = B.GOAL
            print(f"  {B.M[i]:<9s} {'term':<34s} {'CPU today':>10s} {'lane (b)':>10s} {'for 12':>22s}")
            fixed = s["attn"] + s["head"] + s["other"]
            pass_max = (goal - B.SPREAD[i]) * 32 / 33
            for k, lab in (("read", "bytes / rate (mat-vec time)"), ("joins", "joins"), ("attn", "attention (visible)"), ("head", "head"), ("other", "other ops + compare")):
                print(f"            {lab:<34s} {t[k]:10.1f} {s[k]:10.1f}")
            print(f"            {'outside (33rd graph + spread)':<34s} {t['outside']:10.1f} {s['outside']:10.1f}")
            print(f"            {'total = ms per token (tok/s)':<34s} {t['metric']:6.1f} ({1e3 / t['metric']:.2f}) {s['metric']:5.1f} ({1e3 / s['metric']:.2f}) {goal:14.1f} (12.00)")
            if st == "2150": print(f"            measured today, b1s, gated start (*device*, R86): {1e3 / TODAY[i]:.1f} ms ({TODAY[i]:.2f}); the model's CPU path is {t['metric'] / (1e3 / TODAY[i]):.3f} x that")
            print(f"            lane (b): {s['njoin']} joins at {s['joins'] / s['njoin'] * 1e3:.0f} us; achieved rate over the body {s['rate']:.1f} GB/s of 45.2; GPU copy {s['gpu_gb']:.2f} GB")
            # single terms
            need_pass = pass_max; gap = s["pass_"] - need_pass
            print(f"            12 allows a pass of {need_pass:.1f} ms; (b)'s pass is {s['pass_']:.1f}: {gap:.1f} ms too long")
            r1 = need_pass - s["joins"] - fixed
            print(f"            alone, each term would have to become:  read {r1:.1f} ms (x {r1 / s['read']:.2f}) = rate {P.BQ[i] / r1 * 1e3:.1f} GB/s, or bytes x {r1 / s['read']:.2f} at today's rate"
                  f" | joins {s['joins'] - gap:.1f} ms ({'impossible' if s['joins'] < gap else 'x %.2f' % ((s['joins'] - gap) / s['joins'])})"
                  f" | attention + head + other {fixed - gap:.1f} ms ({'impossible' if fixed < gap else 'x %.2f' % ((fixed - gap) / fixed)})")
            tau_need = s["pass_"] / ((goal - s["outside"]))
            print(f"            alone, tokens per pass (extra columns free): {tau_need:.2f}  | with joins 0 as well: {(s['pass_'] - s['joins']) / (goal - s['outside']):.2f}"
                  f" | joins 0 and every byte at 45.2 GB/s: pass {P.BQ[i] / 45.2 * 1e3 + fixed:.1f} ms -> {1e3 / ((P.BQ[i] / 45.2 * 1e3 + fixed) * 33 / 32 + B.SPREAD[i]):.2f} tok/s")
    print("\n  what pairs of (bytes x, tokens per pass) give 12 on the lane (b)'s rates, 2,150; x = share of the body's read time left (fewer bytes or a faster bus, the same thing here);")
    print("  CAUTION (Ebony's review): this table has no arithmetic bound. x under about 0.66 at 2,150 (0.88 at 1,555) can come only from skipped weights, not from fewer bits per weight.")
    print("  extra columns cost: read x (1 + 0.15 (w-1)) [memo-32 centre: a 1.65, cg 1.7, free_x 0.5 gives +11 to +19 %], attention and other ops x w, head x tau, guess 1.8 ms; cells = largest x that still gives 12; '-' = none")
    for jl, jx in (("launched joins, 4 per layer (GPU gap 293 us; about 197 us of pass time each)", 1.0), ("launched, 3 per layer", 0.75), ("single submission, 3 per layer (90 us each)", 0.75 * 90 / 197), ("free joins", 0.0)):
        print(f"    {jl}")
        for tau in (1.0, 1.2, 1.33, 1.45, 1.6, 1.8, 2.0):
            row = []
            for i in range(3):
                s = split(i, "2150", stack("b")); w = 1 if tau == 1.0 else 2
                ser = s["attn"] * w + s["head"] * (tau if w > 1 else 1) + s["other"] * w + (1.8 if w > 1 else 0)
                out = s["outside"]; x = ((B.GOAL - out) * tau - ser - s["joins"] * jx) / (s["read"] * (1 + 0.15 * (w - 1)))
                row.append("  -  " if x <= 0 else f"{x:5.2f}")
            print(f"      tau {tau:4.2f}: x <= " + " / ".join(row))

    print("\n== 2. the new model: centre rows (GPU 840, grouped joins, tail in), tok/s at 2,150 | 1,555 ==")
    stacks = STACKS()
    for key, lab, c, qk, strips, extra, draft, pex in stacks:
        print(f"  {key:<17s} {lab:<62s} {f2(toks(c, '2150'))} | {f2(toks(c, '1555'))}")
    print("  single inputs on GD (2,150):")
    gd = stack("gd")
    for lab, kw in (("CPU dense rows keep their rate beside S2 (cb_s2x 1.00)", dict(cb_s2x=1.0)), ("x 1.25", dict(cb_s2x=1.25)), ("GD at keep 0.5 on the GPU's rows (deeper; perplexity not measured)", dict(dg=(0.5,) * 3)),
                    ("free joins (bound)", JOIN0), ("free joins + FF + HS (bound)", dict(JOIN0, ff=True, head_x32=HS_SHARE))):
        print(f"    {lab:<70s} {f2(toks(dict(gd, **kw), '2150'))}")
    kgx = lambda kg: dict(s2=(("tall", MB / (kg * 0.6 * 895.11) * 1e3), ("sq", MB / (kg * 0.6 * 895.11) * 1e3), ("wide", MB / (kg * 0.6 * 965.50) * 1e3)))
    print(f"    {'a GPU column kernel at kg 1.15 on every shape (Ebony E32-3s pass line)':<70s} {f2(toks(dict(gd, **kgx(1.15)), '2150'))}")
    real = dict(stack("d"), k1b=K1G_ALONE, k1a=K1G_ALONE, **kgx(1.0))
    print(f"    {'the rule real on both engines (kg 1.0; strips at K1 arithmetic, 19.4)':<70s} {f2(toks(real, '2150'))}   + FF {f2(toks(dict(real, ff=True), '2150'))}   + FF + SF {f2(toks(dict(real, ff=True, **sf(SF_US[1])), '2150'))}")
    print("  width 2 on (b), 2,150, by its inputs (tau scored prompt 1.524 / 1.333 / 1.391; set 1.359 / 1.450 / 1.472):")
    for a, cg, fx in ((1.5, 1.4, 1.0), (1.65, 1.5, 0.5), (1.65, 1.7, 0.5), (1.65, 1.7, 0.0), (1.85, 2.1, 0.0)):
        c = stack("b", w=2, a=a, cg=cg, free_x=fx)
        print(f"    a {a:.2f} cg {cg:.2f} free_x {fx:.1f}: scored {f2(toks(c, '2150'))} | set {f2(toks(dict(c, tau=TAU['set']), '2150'))} | pass / width-1 pass "
              + f2([parts(i, '2150', c)['pass'] / parts(i, '2150', stack('b'))['pass'] for i in range(3)]))
    print("  tokens per pass that 12 needs, 2,150 (centre a, cg): on b+W2 " + f2([need_tau(stack("b", w=2), i) for i in range(3)])
          + " | on b+W2+FF+SF+HS " + f2([need_tau(stack("b", w=2, ff=True, sfj=True, hs=True), i) for i in range(3)])
          + " | on b+W2+FF+HS (no SF) " + f2([need_tau(stack("b", w=2, ff=True, hs=True), i) for i in range(3)]))
    print("  GD + width 2 (S2 under the rule with the union of two masks, keep 0.84): " + f2(toks(stack("gd", w=2), "2150")) + " = b + width 2: the rule and width 2 do not stack unless the masks overlap (rho 1: "
          + f2(toks(stack("gd", w=2, rho=1.0), "2150")) + ")")

    print("\n== 2b. whole-body 3-bit copy (C8) by kernel cost and bytes; centre rows 2,150 | 1,555 ==")
    for by in (N3_BYTES, 0.806):
        for kx in (1.0, 1.1, 1.2, 1.3):
            cc = stack("b", c8=True, gbytes=by, cbytes=by, g_arith_x=kx, ka=1 / kx)
            print(f"    bytes x {by:.3f}, kernel {kx:.1f} x on both engines: {f2(toks(cc, '2150'))} | {f2(toks(cc, '1555'))}    + FF: {f2(toks(dict(cc, ff=True), '2150'))} | {f2(toks(dict(cc, ff=True), '1555'))}")
    print("\n== 2c. the arithmetic bound: body bytes set to (nearly) zero on both engines, weights unchanged; lane (b)'s joins and serial terms ==")
    print("  CPU arithmetic in this model: memo-18's fit of the no-sub kernel (R81, *device*), GB/s of Q4_0 bytes at 2,150 / 1,555: "
          + " | ".join(f2([B.cpu_arith(i, B.STATES[st][0], 1, 0.65) for i in range(3)]) for st in ("2150", "1555")) + "; x 1 / 0.819 with b1s (R85, hot)")
    print("  GPU arithmetic: the row kernel alone, 28.33 (tall) and 26.27 (wide) GB/s at 840 MHz (R86 K, *device*); it may itself be load-bound, so the row is also given at 2 x")
    for lab, kw in (("GPU bound as measured alone, CPU no-sub", dict()), ("GPU bound as measured, CPU with b1s (ka 1.22)", dict(ka=1 / 0.819)), ("GPU bound x 2, CPU no-sub", dict(g_arith_x=0.5)), ("GPU bound x 2, CPU with b1s", dict(g_arith_x=0.5, ka=1 / 0.819)), ("GPU bound x 2, GPU at 676 MHz, b1s", dict(g_arith_x=0.5, ka=1 / 0.819, _st="676"))):
        st6 = kw.pop("_st", None); z = stack("b", **dict(dict(gbytes=1e-3, cbytes=1e-3, g_arith_x=1.0, free_x=1.0, S=1e4, gbus=1e4), **kw))
        s1, s2_ = ("2150/676", "1555/676") if st6 else ("2150", "1555")
        print(f"    {lab:<48s} {f2(toks(z, s1))} | {f2(toks(z, s2_))}   + FF {f2(toks(dict(z, ff=True), s1))}   + FF + B1 {f2(toks(dict(z, ff=True, b1=True), s1))}   free joins {f2(toks(dict(z, **JOIN0), s1))} | {f2(toks(dict(z, **JOIN0), s2_))}")
    print("\n== 3. bands (median; 80 %), perplexity product, P(12) ==")
    print("  P(12 | built) = share of draws with all three at or above 12, given every lever of the row exists and is resident; P(exist) and P(resident) are judgement and multiply it")
    summary = []
    for key, lab, c, qk, strips, extra, draft, pex in stacks:
        qr = quality(qk); ok = all(x <= 1.05 for x in qr)
        print(f"\n  {key}: {lab}" + ("   [draft-type: needs the owner's word]" if draft else ""))
        for st in ("2150", "1555"):
            cen, smp, pr = band(c, st)
            md = [qn([s[i] for s in smp], 0.5) for i in range(3)]; lo = [qn([s[i] for s in smp], 0.1) for i in range(3)]; hi = [qn([s[i] for s in smp], 0.9) for i in range(3)]
            mn = [min(s) for s in smp]; pp = {x: sum(v >= x for v in mn) / len(mn) for x in (8.0, 9.0, 10.0, 11.0, 12.0)}
            print(f"    {st}: centre {f2(cen)} | median " + " / ".join(f"{m:.2f} ({a:.2f} to {b:.2f})" for m, a, b in zip(md, lo, hi))
                  + f" | slowest: median {qn(mn, 0.5):.2f}, 90 % value {qn(mn, 0.9):.2f}, 99 % value {qn(mn, 0.99):.2f} | P(slowest >= 8 / 9 / 10 / 11 / 12) " + " / ".join(f"{pp[x]:.3f}" for x in pp))
            if st == "2150":
                summary.append((key, md, qn(mn, 0.5), qn(mn, 0.9), pp[12.0], pex, qr, ok, draft, pr))
                sens = sorted(((max(abs(x) for x in pr["dl"][p][0] + pr["dl"][p][1]), p) for p in pr["dl"]), reverse=True)
                print("       sensitivity, ms of one pass at the 10 % | 90 % value: " + "; ".join(f"{p} {f1(pr['dl'][p][0])} | {f1(pr['dl'][p][1])}" for _, p in sens))
                if c.get("w", 1) > 1:
                    t0 = pr["tau0"]; print("       tau -/+ 1 sd (0.085): tok/s " + f2([1e3 / (b[0] / (t - TAU_SD) + b[1]) for b, t in zip(pr["base"], t0)]) + " | " + f2([1e3 / (b[0] / (t + TAU_SD) + b[1]) for b, t in zip(pr["base"], t0)]))
        mem = memory(c, "2150", strips, extra)
        print(f"    perplexity ratio (product, never measured together): {' / '.join(f'{x:.4f}' for x in qr)}  {'inside 1.05' if ok else 'OVER 1.05 on ' + ', '.join(B.M[i] for i in range(3) if qr[i] > 1.05)}")
        print(f"    memory GB: GPU copy (kgsl) {f2([m[0] for m in mem])} | strips {f2([m[1] for m in mem])} | served pages read {f2([m[2] for m in mem])} | tables {f2([m[3] for m in mem])}"
              f" | total {f2([m[4] for m in mem])} | pinned or anonymous {f2([m[5] for m in mem])} | GPU share {f2([m[6] for m in mem])}")
        print(f"    P(levers exist and pass their own gates) {pex:.3f} (judgement)")
    print("\n  summary, 2,150 state (gated start), P(resident on all three) 0.5 without strips or tables above 4.1 GB, see the memo:")
    for key, md, m50, m90, p12, pex, qr, ok, draft, pr in summary:
        print(f"    {key:<17s} median {f2(md)} | slowest median {m50:5.2f}, 90 % value {m90:5.2f} | P(12 | built) {p12:.4f} x P(exist) {pex:.3f} x P(resident) 0.5 = {p12 * pex * 0.5:.5f}"
              + ("" if ok else " | OVER BUDGET") + (" | owner" if draft else ""))

    print("\n== 4. the optimistic corner: every input of the row at its 90 % value at once, GPU 840, tau + 1 sd (not a forecast: the top of the paper) ==")
    for key, lab, c, qk, strips, extra, draft, pex in stacks:
        if key not in ("NS", "NS2", "NS+B1", "NS2+B1", "C8+FF+B1+HS", "b+W2+FF+B1+HS", "C8+FF+HS", "ND", "ND-", "ND2", "b+W2+FF+SF+HS", "b+W3+FF+SF+HS"): continue
        cc = dict(c)
        for p, ((lo, _, hi), mk, use) in PARAMS.items():
            if use(c): cc.update(mk(hi))
        if c.get("w", 1) > 1: cc["tau"] = tuple(t + TAU_SD for t in c["tau"])
        print(f"  {key:<17s} 2,150 {f2(toks(cc, '2150'))} | 1,555 {f2(toks(cc, '1555'))}    and x 1 / 0.95 for the model's error: {f2([x / 0.95 for x in toks(cc, '2150')])}")

def need_tau(c, i, st="2150"):
    p = parts(i, st, c); return p["pass"] / (B.GOAL - p["outside"])

if __name__ == "__main__":
    main()
