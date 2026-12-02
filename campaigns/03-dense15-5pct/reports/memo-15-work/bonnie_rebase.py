#!/usr/bin/env python3
"""memo-15 (Bonnie): the choice-A token re-based on R78 and R73 *device* readings.
Run from this folder: python3 -I -B bonnie_rebase.py
Inputs are *device* (the three JSONs). Every fitted constant, every price and every rate off the 1,555 cap is *estimated*.

Model (per subject; f = (3 x cur4 + cur7) / 4 in MHz, the mean clock of cpus 4-7):
  body(f)  = max(B, K/f) + A x min(B, K/f)      B = body GB / R (R 29.9 GB/s, memo-10), K = compute constant (ms x MHz)
  head(f)  = the same form on the head's bytes
  other(f) = other_1555 x 1555 / f              attention, KV, graph: taken as pure compute
  token(f) = body + head + other + wait + ext   wait = barrier wait inside MUL_MAT; ext = run-level ms per token - profiled us
A comes from Yi's two profiled clock states (1,555 and 1,881/1,785); it is then used for all three subjects.
K, Kh, other, wait, ext come from each subject's clean tokens at the 1,555 cap. Nothing else is fitted.
"""
import importlib.util, json, math, os, re, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.join(D, "..", "device")
FILES = ("vollie-research-r40-2026-12-01T1426.json", "vollie-research-r40-2026-12-01T1759.json", "vollie-residency-r41-2026-12-02T2124.json")
S = ("yi15-6b", "llama2-7b", "deepseek7b")
R = 29.9                                   # GB/s, bus rate of the packed fit (memo-10; *device*-derived)
GB = (3.11, 3.64, 3.42)                    # body bytes per token (*device*, R72 section 5)
HGB = (0.215, 0.1075, 0.344)               # head bytes, Q6_K (count: vocab x 4096 x 6.5625 bits)
FD = tuple(x / 3 for x in (0.7818, 0.6684, 0.6684))   # `down` share of body bytes (*host*, memo-13)
PACKED = (120.6, 140.6, 130.8)             # packed body ms (*device*, R72), reference only: choice B/C, not adopted
TAU = ((1.455, 1.0), (1.333, 1.0), (32 / 27, 6 / 27))  # tokens per pass, share of width-2 passes (*host*, r24, E-T23)
# Goal: 12 tok/s on the kit's timer = 83.3 ms per token at run level (ext is inside it). memo-13's 79.2 ms was graph time x 0.95.
PROF = re.compile(r"tok=(\d+) us/token=(\d+) head=(\d+) router=\d+ majflt=(\d+) minflt=\d+ mhz=(\d+)/(\d+) .*MUL_MAT \d+:(\d+)\+(\d+)")
fmean = lambda c4, c7: (3 * c4 + c7) / 4
F1555, F1420, F1785, F2150, FFULL = fmean(1555, 1555), fmean(1440, 1420), fmean(1881, 1785), fmean(2227, 2150), fmean(2419, 2841)

def load():
    runs = []
    for fn in FILES:
        for r in json.load(open(os.path.join(DEV, fn)))["runs"]:
            if r.get("decode_tps"): r["_file"] = fn; runs.append(r)
    return runs

def window(r):
    """Clock samples inside the decode window: list of (cur4, cur7)."""
    t0, t1 = r.get("first_chunk_ms") or r["ttft_ms"], r["duration_ms"]
    return [(c[2], c[3]) for c in r["clk_1hz"] if t0 <= c[0] <= t1] or [tuple(r["clk_1hz"][-1][2:4])]

def decode_mb(r): return ((r.get("inblock_read_bytes") or 0) - (r.get("inblock_read_bytes_to_first_chunk") or 0)) / 1e6
def ms_tok(r): return r["decode_ms"] / (r["tokens"] - 1)          # the kit's decode_tps = (tokens - 1) / decode time

def clean_tokens(r):
    """Profiled tokens after the first with at most 8 major faults: (us, head, mhz4, mhz7, mul_mat comp, mul_mat wait)."""
    out = []
    for l in r["prof"]:
        tok, us, head, maj, m4, m7, mm, w = map(int, PROF.search(l).groups())
        if tok > 1 and maj <= 8: out.append((us, head, m4, m7, mm, w))
    return out

def prof_state(runs, model, c4, c7):
    """Median clean-token parts (ms) over every profiled token of a model at one printed clock pair."""
    t = [x for r in runs if r["model"] == model and r.get("prof") for x in clean_tokens(r) if (x[2], x[3]) == (c4, c7)]
    if not t: return None
    md = lambda fn: st.median(fn(x) for x in t) / 1e3
    return dict(n=len(t), us=md(lambda x: x[0]), head=md(lambda x: x[1]), body=md(lambda x: x[4] - x[1]), wait=md(lambda x: x[5]),
                other=md(lambda x: x[0] - x[4] - x[5]))

def two(Bv, Kf, A): return max(Bv, Kf) + A * min(Bv, Kf)

class Subj:
    def __init__(s, i, p, A, ext):
        s.i, s.A = i, A
        s.B, s.Bh = 1000 * GB[i] / R, 1000 * HGB[i] / R
        s.K = (p["body"] - A * s.B) * F1555            # compute-bound at the cap (asserted below)
        s.Kh = (p["head"] - A * s.Bh) * F1555
        s.other, s.wait, s.ext = p["other"], p["wait"], ext
        assert s.K / F1555 > s.B and s.Kh / F1555 > s.Bh
    def body(s, f, b=1.0, k=1.0): return two(s.B * b, s.K * k / f, s.A)
    def head(s, f, k=1.0): return two(s.Bh, s.Kh * k / f, s.A)
    def tok(s, f, b=1.0, k=1.0, hk=1.0, add=0.0):
        return s.body(f, b, k) + s.head(f, hk) + s.other * F1555 / f + s.wait + s.ext + add
    def w2(s, f, e, b=1.0, k=1.0, hk=1.0):
        """Width 2 on plain rows: a second position costs e x the body compute, r15's extra attention and a guess."""
        tau, s2 = TAU[s.i]
        o = s.other * F1555 / f
        p1 = s.body(f, b, k) + o
        p2 = s.body(f, b, k * (1 + e)) + o * 1.64 + 2.6 * F1555 / f
        return ((1 - s2) * p1 + s2 * p2) / tau + s.head(f, hk) + s.wait + s.ext

tps = lambda ms: 1000 / ms                 # run-level ms per token already holds everything the kit's timer sees
tri = lambda v, n=2: " / ".join(f"{x:.{n}f}" for x in v)

def main():
    runs = load()
    r78 = [r for r in runs if "r41" in r["_file"]]
    # ---- 1. device readings -------------------------------------------------------------------------------------------
    print("## 1. R78 device readings (kit r41), per cap state; clean = under 2 MB read in the decode window")
    med, P = {}, {}
    for i, m in enumerate(S):
        for cap in ((1555, 1555), (1440, 1420)):
            rr = [r for r in r78 if r["model"] == m and not r.get("prof") and decode_mb(r) < 2 and set(window(r)) == {cap}]
            if rr:
                v = sorted(ms_tok(r) for r in rr); med[m, cap] = st.median(v)
                print(f"  {m:11} cap {cap[0]}/{cap[1]}: n {len(v)}, ms/token median {st.median(v):6.1f} (min {v[0]:.1f}, max {v[-1]:.1f}) -> {tps(st.median(v)):.2f} tok/s, best {tps(v[0]):.2f}")
        P[m] = prof_state(r78, m, 1555, 1555)
        p = P[m]; print(f"  {m:11} profiled clean token at 1555/1555 (n {p['n']}): us {p['us']:.1f} = body {p['body']:.1f} + head {p['head']:.1f} + wait {p['wait']:.1f} + other {p['other']:.1f}")
    yi_hi = prof_state(runs, S[0], 1881, 1785)
    print(f"  yi15-6b     profiled clean token at 1881/1785 (R73 run 1, n {yi_hi['n']}): us {yi_hi['us']:.1f} = body {yi_hi['body']:.1f} + head {yi_hi['head']:.1f} + wait {yi_hi['wait']:.1f} + other {yi_hi['other']:.1f}")
    for m in S[1:]:
        p = prof_state(r78, m, 1440, 1420)
        print(f"  {m:11} profiled clean token at 1440/1420 (n {p['n']}): us {p['us']:.1f} = body {p['body']:.1f} + head {p['head']:.1f} + wait {p['wait']:.1f} + other {p['other']:.1f}")
    hi = [r["pos"] for r in r78 if max(c[0] for c in window(r)) > 1555]
    print(f"  R78 decodes with any clock sample above 1,555 MHz: positions {hi} (read in that decode: {[round(decode_mb(r)) for r in r78 if r['pos'] in hi]} MB)")
    assert all(decode_mb(r) > 100 for r in r78 if r["pos"] in hi), "a clean R78 decode ran above the 1,555 cap"
    assert all(r["cap_before"] in ("cap=1555/1555", "cap=1420/1420") for r in r78)

    # ---- 2. fit ---------------------------------------------------------------------------------------------------------
    # A from Yi: compute-bound at 1555 (K/f + A B = b1), bus-bound at 1857 (B + A K/f = b2). If no root, both compute-bound.
    b1, b2, B0 = P[S[0]]["body"], yi_hi["body"], 1000 * GB[0] / R
    # A (b1 - A B) F1555 / F1785 = b2 - B  ->  B A^2 - b1 A + (b2 - B) F1785 / F1555 = 0
    q = (b2 - B0) * F1785 / F1555
    A = (b1 - math.sqrt(b1 * b1 - 4 * B0 * q)) / (2 * B0)
    Kadd = (b1 - b2) / (1 / F1555 - 1 / F1785)                         # the both-compute-bound reading, for the band
    print(f"\n## 2. fit: A {A:.3f} (Yi, two clock states); both-compute-bound reading: K/1555 {Kadd / F1555:.1f} ms, rest {b1 - Kadd / F1555:.1f} ms")
    X = []
    for i, m in enumerate(S):
        ext = med[m, (1555, 1555)] - sum(P[m][k] for k in ("body", "head", "other", "wait"))   # medians of parts; within 0.3 ms of median us
        x = Subj(i, P[m], A, ext); X.append(x)
        print(f"  {m:11} B {x.B:6.1f} ms  K/1555 {x.K / F1555:6.1f} ms  plain compute rate at the cap {GB[i] / (x.K / F1555) * 1000:5.1f} GB/s  crossover (K/f = B) at {x.K / x.B:5.0f} MHz"
              f"  head {x.head(F1555):.1f}  other {x.other:.1f}  wait {x.wait:.1f}  ext {x.ext:.1f}")
        assert abs(x.tok(F1555) - med[m, (1555, 1555)]) < 0.05
    assert X[0].K / F1785 < X[0].B, "Yi at 1857 MHz must be on the bus side for the root used"
    assert abs(X[0].body(F1785) - b2) < 0.05

    # ---- 3. split at the cap --------------------------------------------------------------------------------------------
    print("\n## 3. split of the run-level token at the 1,555 cap, ms (compute scales with 1/f; bus does not; stall = wait + ext)")
    for x, m in zip(X, S):
        comp = x.K / F1555 + x.Kh / F1555 + x.other; bus = x.A * (x.B + x.Bh); stall = x.wait + x.ext; t = x.tok(F1555)
        print(f"  {m:11} token {t:6.1f} = compute {comp:6.1f} ({comp / t:.0%}) + bus {bus:5.1f} ({bus / t:.0%}) + stall {stall:5.1f} ({stall / t:.0%});  goal 83.3 ms -> x {t / (1000 / 12):.2f}")

    # ---- 4. validation on points not used in the fit -------------------------------------------------------------------
    print("\n## 4. checks on runs not used in the fit (clean decode, mixed or other clock): measured ms/token against the model")
    errs = []
    for i, m in enumerate(S):
        for r in runs:
            if r["model"] != m or r.get("prof") or decode_mb(r) >= 10: continue
            w = window(r)
            if set(w) == {(1555, 1555)}: continue
            if "r40" in r["_file"] and m != S[0]: continue          # R73 Llama-2 / DeepSeek decodes carry the in-run transient
            mod = st.mean(X[i].tok(fmean(*c)) for c in w)
            errs.append(ms_tok(r) / mod - 1)
            print(f"  {m:11} {r['_file'][-22:-5]} pos {r['pos']:2} f {st.mean(fmean(*c) for c in w):5.0f} MHz  measured {ms_tok(r):6.1f}  model {mod:6.1f}  ({ms_tok(r) / mod - 1:+.1%})")
    print(f"  n {len(errs)}, median error {st.median(errs):+.1%}, worst {max(errs, key=abs):+.1%}")

    # ---- 5. old model against the phone ---------------------------------------------------------------------------------
    sp = importlib.util.spec_from_file_location("L", os.path.join(D, "..", "memo-13-work", "bonnie_cpu_ladder.py")); L = importlib.util.module_from_spec(sp); sp.loader.exec_module(L)
    old33 = [950 / L.ms(i, 2.2, 2.2, 33, L.HEAD["plain"][i], 8) for i in range(3)]
    old50 = [950 / L.ms(i, 2.2, 2.2, 50, L.HEAD["plain"][i], 8) for i in range(3)]
    now = [tps(x.tok(F1555)) for x in X]
    print(f"\n## 5. memo-13 A0 (one-thread ratio 2.2): C 33 {tri(old33)}, C 50 {tri(old50)}; phone at the 1,555 cap {tri(now)}; ratio to C 33 {tri([a / b for a, b in zip(now, old33)])}")
    print("   effective plain cost per weight in packed units (C 33 at the cap): " + tri([33 / (GB[i] / (x.K / F1555) * 1000) for i, x in enumerate(X)]) + "  (memo-13 used 2.2; R77 one thread 1.83 to 1.94)")

    # ---- 6. clocks --------------------------------------------------------------------------------------------------------
    print("\n## 6. stock choice A by clock state, tok/s (run level; *estimated* except the 1555 column, which is the fit point)")
    states = (("1420 cap", F1420), ("1555 cap", F1555), ("1785 cap", F1785), ("2150 cap", F2150), ("uncapped", FFULL))
    for x, m in zip(X, S): print(f"  {m:11} " + "  ".join(f"{n} {tps(x.tok(f)):.2f}" for n, f in states) + f"   | uncapped band {tps(x.tok(FFULL) - x.body(FFULL) + max(x.body(F1785), 0)):.2f} (no gain above 1785) to {tps(x.tok(FFULL) - x.body(FFULL) + PACKED[x.i]):.2f} (packed body)")
    print("  share of the ms gap to 12 tok/s that the cap explains: " + tri([(x.tok(F1555) - x.tok(FFULL)) / (x.tok(F1555) - 1000 / 12) for x in X]))
    on = [next((c[0] for c in r["clk_1hz"] if c[5] < 2419 or c[6] < 2841), None) for r in runs if r["clk_1hz"][0][5] >= 2419 and r["clk_1hz"][0][6] >= 2841]
    on = sorted(o / 1000 for o in on if o is not None)
    n40 = [r for r in runs if "r40" in r["_file"]]
    print(f"  uncapped starts: R73 {sum(r['cap_before'] == 'cap=2419/2841' for r in n40)} of {len(n40)}, R78 0 of {len(r78)}; first cap after an uncapped start: n {len(on)}, median {st.median(on):.0f} s, min {on[0]:.0f}, max {on[-1]:.0f}; at or after 6 s: {sum(o >= 6 for o in on)} of {len(on)}")
    print("  zero-compute limit, uncapped (body = B): " + tri([tps(x.B + x.Bh + x.wait + x.ext) for x in X]) + "; B alone, ms: " + tri([x.B for x in X], 1))

    # ---- 7. levers --------------------------------------------------------------------------------------------------------
    def r3(x, f, kk):      # K1 `down` at keep 0.5: bytes x 0.5556 on down; compute on down x 0.5 x kk (kk = K1 per touched weight / plain per weight); one top-k 0.5 ms
        fd = FD[x.i]; return dict(b=1 - fd * (1 - 0.5556), k=1 - fd * (1 - 0.5 * kk), add=0.5 * F1555 / f)
    KK = (2.54 / 1.87, 2.1)                        # R77 cpu 4: K1 2.54 / ggml plain 1.83 to 1.94 (clean, one thread); void four-thread cells 1.97 to 2.83 over 0.89 to 1.02
    HK = 0.7                                       # head in the repack type against the plain Q6_K head, compute only (judgement; no four-thread reading)
    print("\n## 7. levers on the new base: ms per token against stock in the same state (Yi / Llama-2 / DeepSeek), then tok/s")
    for n, f in (("1555 cap", F1555), ("uncapped", FFULL)):
        base = [x.tok(f) for x in X]
        print(f" {n}: stock {tri(base, 1)} ms = {tri([tps(v) for v in base])} tok/s")
        def row(lab, fn):
            v = [fn(x) for x in X]; print(f"   {lab:66} {' / '.join(f'{a - b:+6.1f}' for a, b in zip(v, base))}   {tri([tps(a) for a in v])}")
            return v
        row("A′ head copy, repack type (compute x 0.7)", lambda x: x.tok(f, hk=HK))
        row("A′ R3 K1 down keep 0.5, K1 / plain 1.36 (R77 one thread)", lambda x: x.tok(f, **r3(x, f, KK[0])))
        row("A′ R3, K1 / plain 2.1 (R77 void four-thread cells)", lambda x: x.tok(f, **r3(x, f, KK[1])))
        row("A  width 2 in place, second position e 0.7 (rule T; DS lookup)", lambda x: x.w2(f, 0.7))
        row("A  width 2, e 0.45 / e 1.0 (band)", lambda x: x.w2(f, 0.45)); row("", lambda x: x.w2(f, 1.0))
        row("A  A55 helpers add 15 % compute on the body (try; R18 lost)", lambda x: x.tok(f, k=1 / 1.15))
        row("-- reference: packed body (choice B/C, not adopted)", lambda x: x.tok(f) - x.body(f) + PACKED[x.i])
        row("-- A′ stack: head + R3 (1.36)", lambda x: x.tok(f, hk=HK, **r3(x, f, KK[0])))
        row("-- A′ stack: head + better of R3 (1.36) and width 2 (0.7)", lambda x: min(x.tok(f, hk=HK, **r3(x, f, KK[0])), x.w2(f, 0.7, hk=HK)))
    print("\n## 7b. R3 break-even: K1 per touched weight over plain per weight (four threads) at which R3 is worth 0 / -5 ms at the cap; R3 uncapped at kk 1.0 and 2.5")
    for x, m in zip(X, S):
        d = lambda f, kk: x.tok(f, **r3(x, f, kk)) - x.tok(f)
        z = lambda tgt: next(k / 100 for k in range(100, 400) if d(F1555, k / 100) >= tgt)
        print(f"  {m:11} cap: 0 ms at {z(0):.2f}, -5 ms at {z(-5):.2f};  uncapped: {d(FFULL, 1.0):+.1f} ms at 1.0, {d(FFULL, 2.5):+.1f} ms at 2.5")
    print("\n## 7c. ms over the goal (83.3 ms per token on the kit's timer): stock cap / stock uncapped / A stack uncapped / A' stack uncapped")
    for x, m in zip(X, S):
        a = min(x.tok(FFULL), x.w2(FFULL, 0.7)); ap = min(x.tok(FFULL, hk=HK, **r3(x, FFULL, KK[0])), x.w2(FFULL, 0.7, hk=HK))
        print(f"  {m:11} {x.tok(F1555) - 1000 / 12:+6.1f} / {x.tok(FFULL) - 1000 / 12:+6.1f} / {a - 1000 / 12:+6.1f} ({tps(a):.2f}) / {ap - 1000 / 12:+6.1f} ({tps(ap):.2f})")
    print("\n## 8. what 12 tok/s needs at the uncapped clock: largest share of body bytes and compute together (b = k)")
    for x, m in zip(X, S):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if x.tok(FFULL, mid, mid) <= 1000 / 12 else (lo, mid)
        print(f"  {m:11} b = k = {lo:.2f}")

if __name__ == "__main__":
    main()
