#!/usr/bin/env python3
"""memo-20 T16 (ET6), Tom: B7 ("own inputs first") as a discrete-event run on R76's per-join distributions. No build.

Every output is *estimated* (a model); its stochastic inputs are *device* percentiles from R76's x4sg block
(reports/device/vollie-c3probe-r37-2026-11-26T1953.json, read here, not copied): per host gap (0 to 5 ms) the p10 / p50 / p90
of lf_us (launch + flush) and e2s_us (GPU END to seen). Everything else (rates, MB per group, attention, `other`, H, slack,
the head's work) is Bonnie's memo-19/20 model (joint20.py -> bonnie_base19.py, loaded unchanged), at k = 2.

Layer chain per pass: qkv, (attention on the CPU), o, gate|up, down; L layers; `other` spread evenly over the four gaps.
  base  each group one join: the lead launches (lf; cold or warm), CPU and GPU run their rows, the host waits to see the GPU's END
        (e2s), writes (H), slack, next launch. A launch is cold with P(cold | host gap since seen), read off R76's lf rows.
  B7    the GPU's kernel for group B on its own columns (B1, share = the GPU's row share of the group before) is queued behind
        A's kernel and starts qgap after A's END; the CPU, when its rows of A are done, writes them (H) and launches B2 (the
        other columns, accumulating; lf + 14 us enqueue); B2 starts after B1 and after its launch; the CPU starts B's rows when
        it has seen A's GPU rows. `o` has no own input: it is launched after attention (cold by the same rule).
  B7+chunks  N7's exact head runs on the GPU in chunks of c ms from qkv's END while the CPU attends; `o` waits for the running
        chunk; head work per layer = Bonnie's `need` / L (any left over stays where her model charges it).
  B7+own-term-last  the CPU owns q rows first; attention for the heads whose q it owns runs before the GPU's k, v rows are seen;
        the current token's own term is merged after seen (5 us), then `o` is launched.
Unknown inputs are swept, not fixed: qgap (start gap of a queued kernel; never measured: ED1) and the cold rule's point at
0.1 ms (R76: p50 warm, p90 cold, so 0.1 to 0.5 of launches cold).
Shares are re-chosen per arm by coordinate search on the median-valued run; price = (mean pass, arm - base) / tokens per pass
(T3's prompt set: 1.306 / 1.402 / 1.426), ms per metric token. The kill (memo-20 T16): B7 under 3 ms per token at 2,150.
Run: python3 -I -B tom_t16_des.py <repo root>
"""
import importlib.util, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("joint20", os.path.join(HERE, "joint20.py"))
J = importlib.util.module_from_spec(_s); _s.loader.exec_module(J)
B, P = J.B, J.B.P
TAU = (1.306, 1.402, 1.426)
NAMES = ("qkv", "o", "gate|up", "down")
ENQ = 0.014                      # ms, one further enqueue (R76, Bonnie's launch_extra)


def r76(root):
    j = json.load(open(os.path.join(root, "campaigns/03-dense15-5pct/reports/device/vollie-c3probe-r37-2026-11-26T1953.json")))
    lines = next(b for b in j["blocks"] if b["block"] == "x4sg")["lines"]
    rows = []
    for l in lines:
        if " x4 sg gap " not in l:
            continue
        f = dict(re.findall(r"(\w+)=([\d./]+)", l))
        rows.append((float(f["gap_ms"]),) + tuple(tuple(float(x) / 1e3 for x in f[k].split("/")) for k in ("lf_us", "e2s_us")))
    assert len(rows) == 8 and rows[0][0] == 0.0
    return rows


def quantile(p, q, u):
    """piecewise-linear quantile through (0.1, p10), (0.5, p50), (0.9, p90), tails extended with the next slope, floor 0"""
    x = np.interp(u, (0.1, 0.5, 0.9), q)
    lo = q[0] - (0.1 - u) * (q[1] - q[0]) / 0.4
    hi = q[2] + (u - 0.9) * (q[2] - q[1]) / 0.4
    return np.maximum(0.0, np.where(u < 0.1, lo, np.where(u > 0.9, hi, x)))


class Const:
    """Bonnie's constants: lf 34 us warm, 206 us cold only where the host gap is long (in her base: after attention), e2s 111 us"""
    warm = (0.034,) * 3
    def u(self): return 0.5
    def launch(self, h): return (0.206, True) if h > 0.15 else (0.034, False)
    def e2s(self, h): return 0.111


class Join:
    """R76's launch and END-to-seen, as functions of the host gap since the GPU's last END was seen"""
    def __init__(self, rows, rng, const=False, p01=0.3):
        self.rows, self.rng, self.const, self.p01 = rows, rng, const, p01
        self.warm = rows[0][1]; self.cold = rows[2][1]                 # lf at gap 0 (warm) and 0.2 ms (cold)

    def u(self):
        return 0.5 if self.const else self.rng.random()

    def launch(self, h):
        pc = float(np.interp(h, (0.0, 0.1, 0.2), (0.0, self.p01, 1.0)))
        cold = (pc >= 0.5) if self.const else (self.rng.random() < pc)
        return float(quantile(None, self.cold if cold else self.warm, self.u())), cold

    def e2s(self, h):
        g = [r[0] for r in self.rows]
        k = max(0, int(np.searchsorted(g, h, side="right")) - 1)
        return float(quantile(None, self.rows[k][2], self.u()))


def cpu_time(bc, cb, ca, overlap):
    return bc / cb if bc <= cb * overlap else overlap + (bc - cb * overlap) / ca


class Model:
    def __init__(self, i, st, rows):
        c = dict(B.CEN); en = B.engines(i, st, 2, c); p = B.pass_parts(i, st, 2, c, B.design(i, st, 2, c))
        self.i, self.L = i, B.LAYERS[i]
        self.MB = dict(B.stages(i)); self.cb, self.ca, self.g = en["cb"], en["ca"], en["g"]
        self.attn = p["attn"] / self.L; self.other = p["other"] / self.L / 4
        f, gm, _ = B.STATES[st]
        self.head = P.BH[i] / 27.0 * 1e3 * 1.45 * (840.0 / gm) / self.L      # N7's exact head, ms of GPU per layer (Bonnie's need)
        self.qfrac = B.D * B.D / (B.D * B.D + 2 * B.KVD[i] * B.D)               # q rows' share of the qkv bytes
        self.H, self.rows = c["H"], rows
        self.cfg = c

    # ---- base: Bonnie's join with distributions ----
    def run_base(self, sig, jn, n_layers):
        t = seen = gend = 0.0; idle_o = []; colds = 0
        ready = 0.0
        for _ in range(n_layers):
            for n in NAMES:
                call = ready + self.other + (self.attn if n == "o" else 0.0)
                lf, cold = jn.launch(call - seen); colds += cold
                if n == "o": idle_o.append(call - gend)
                h = call - seen
                tg = sig[n] * self.MB[n] / self.g
                tc = cpu_time((1 - sig[n]) * self.MB[n], self.cb, self.ca, tg)
                gend = call + lf + tg; e = jn.e2s(h); seen = gend + e
                ready = call + lf + self.H + max(tc, tg + e) + self.cfg["slack"]
        return ready, colds / (4 * n_layers), float(np.mean(idle_o))

    # ---- B7 and its variants ----
    def run_b7(self, sig, jn, n_layers, qgap, chunk=None, own_last=False, slack=0.02):
        gend = seen = 0.0; cpu_done = 0.0; colds = 0; idle_o = []; odelay = []
        prev = "down"
        for _ in range(n_layers):
            for n in NAMES:
                tg = sig[n] * self.MB[n] / self.g
                if n == "o":
                    q_ready = cpu_done                                   # CPU's own qkv rows done
                    if own_last:
                        early = min(1.0, (1 - sig["qkv"]) / self.qfrac) * self.attn
                        a_end = max(q_ready + self.other + early, seen) + (self.attn - early) + 0.005
                    else:
                        a_end = max(q_ready, seen) + self.other + self.attn
                    call = a_end + self.H
                    gfree = gend
                    if chunk:                                            # head chunks from qkv's END while the CPU attends
                        work, tq = self.head, gend + qgap
                        nch = 0
                        while work > 1e-9 and tq < call:
                            d = min(chunk, work); work -= d; gfree = tq + d; tq = gfree + qgap; nch += 1
                        call += nch * ENQ / 4                            # each chunk's enqueue on the lead thread delays attention by 1/4 of it
                    u = call - gfree
                    lf, cold = jn.launch(u - 0.121); colds += cold
                    start = max(call + lf, gfree + qgap)
                    idle_o.append(max(0.0, start - gfree)); odelay.append(max(0.0, gfree + qgap - (call + lf)))
                    gend_new = start + tg
                    e = jn.e2s(max(0.0, u - 0.121))
                    cstart = call + lf
                else:
                    own = sig[prev]                                      # the GPU's own share of this group's input
                    b1_end = gend + qgap + own * tg
                    call = cpu_done + self.H + self.other
                    lf, cold = jn.launch(call - b1_end - 0.121)
                    colds += cold
                    start2 = max(b1_end + qgap, call + lf + ENQ)
                    gend_new = start2 + (1 - own) * tg
                    e = jn.e2s(max(0.0, start2 - b1_end - qgap - 0.121))
                    cstart = max(call + lf + ENQ, seen) + slack
                tc = cpu_time((1 - sig[n]) * self.MB[n], self.cb, self.ca, max(0.0, gend_new - cstart))
                cpu_done = cstart + tc
                gend, seen, prev = gend_new, gend_new + e, n
        end = max(cpu_done, seen) + self.H
        return end, colds / (4 * n_layers), float(np.mean(idle_o)), float(np.mean(odelay))

    def design(self, fn):
        """coordinate search of the four shares on the median-valued run (rows are fixed at load)"""
        sig = {"qkv": 0.4, "o": 0.35, "gate|up": 0.45, "down": 0.42}
        jn = Join(self.rows, None, const=True)
        for _ in range(3):
            for n in NAMES:
                best = None
                for s in np.arange(0.05, 0.86, 0.01):
                    sg = dict(sig, **{n: float(s)}); t = fn(sg, jn, 4)[0]
                    if best is None or t < best[0] - 1e-12: best = (t, float(s))
                sig[n] = best[1]
        return sig


def demo(rows):
    # the constant-valued base reproduces Bonnie's stage_ms when e2s and lf are set to her constants
    m = Model(1, "U", rows)
    sig = B.design(1, "U", 2, m.cfg)
    class K:
        def launch(self, h): return 0.034, False
        def e2s(self, h): return 0.111
    t = m.run_base(sig, K(), 1)[0]
    c = dict(m.cfg); en = B.engines(1, "U", 2, c)
    want = B.body_ms(1, en, dict(c, cold=()), 2, sig) + 4 * m.other + m.attn
    assert abs(t - want) < 1e-9, (t, want)
    assert abs(quantile(None, (1.0, 2.0, 3.0), np.array(0.5)) - 2.0) < 1e-12
    assert quantile(None, (1.0, 2.0, 3.0), np.array(0.95)) > 3.0


def main(root):
    rows = r76(root)
    demo(rows)
    print("T16: B7 as a discrete-event run on R76's x4sg percentiles. All outputs *estimated*; inputs *device* (R76) and Bonnie's model.")
    print("R76 rows (gap ms: lf p10/p50/p90 | e2s p10/p50/p90, ms):")
    for g, lf, e in rows:
        print(f"  {g:>4}: {lf[0]:.3f}/{lf[1]:.3f}/{lf[2]:.3f} | {e[0]:.3f}/{e[1]:.3f}/{e[2]:.3f}")
    SEEDS = 20
    res = {}
    for st, stn in (("U", "cool"), ("2150", "2,150")):
        print(f"\n== state {stn} (k = 2) ==")
        for i in range(3):
            m = Model(i, st, rows); L = m.L
            sb = m.design(m.run_base)
            base = np.mean([m.run_base(sb, Join(rows, np.random.default_rng(s), p01=0.3), L) for s in range(SEEDS)], 0)
            print(f"  {B.M[i]}: base pass chain {base[0]:.2f} ms (cold share {base[1]:.3f}, GPU idle before o {base[2] * 1e3:.0f} us); shares {sb}")
            for lab, kw in (("B7, qgap 0.00", dict(qgap=0.0)), ("B7, qgap 0.02", dict(qgap=0.02)), ("B7, qgap 0.06", dict(qgap=0.06)),
                            ("B7, qgap 0.148 (= R76's relaunch gap)", dict(qgap=0.148)),
                            ("B7 + head chunks 0.025, qgap 0.02", dict(qgap=0.02, chunk=0.025)), ("B7 + head chunks 0.05, qgap 0.02", dict(qgap=0.02, chunk=0.05)),
                            ("B7 + head chunks 0.10, qgap 0.02", dict(qgap=0.02, chunk=0.10)), ("B7 + head chunks 0.20, qgap 0.02", dict(qgap=0.02, chunk=0.20)),
                            ("B7 + own term last, qgap 0.02", dict(qgap=0.02, own_last=True)),
                            ("B7 + own term last + chunks 0.05, qgap 0.02", dict(qgap=0.02, own_last=True, chunk=0.05))):
                fn = lambda sg, jn, nl, kw=kw: m.run_b7(sg, jn, nl, **kw)
                s7 = m.design(fn)
                for p01 in (0.1, 0.3, 0.5):
                    r = [fn(s7, Join(rows, np.random.default_rng(s), p01=p01), L) for s in range(SEEDS)]
                    rb = [m.run_base(sb, Join(rows, np.random.default_rng(s), p01=p01), L) for s in range(SEEDS)]
                    a = np.mean([x[:4] for x in r], 0); bb = np.mean([x[0] for x in rb])
                    d = (a[0] - bb) / TAU[i]
                    res[(st, i, lab, p01)] = d
                    if p01 == 0.3 or lab == "B7, qgap 0.02":
                        print(f"    {lab:<44s} P(cold at 0.1 ms) {p01}: pass {a[0]:.2f} ms, {d:+.2f} ms per token; cold share {a[1]:.3f}; "
                              f"GPU idle before o {a[2] * 1e3:.0f} us; o waits on a chunk {a[3] * 1e3:.0f} us")
            sk = m.design(m.run_base); kb = m.run_base(sk, Const(), L)[0]
            print(f"    reference: base with Bonnie's constants (only o cold) {kb:.2f} ms; DES base - that = {base[0] - kb:+.2f} ms per pass")
            for q in (0.0, 0.02, 0.06, 0.148):
                fn = lambda sg, jn, nl, q=q: m.run_b7(sg, jn, nl, qgap=q)
                s7 = m.design(fn); a = np.mean([fn(s7, Join(rows, np.random.default_rng(s), p01=0.3), L)[0] for s in range(SEEDS)])
                res[(st, i, "vsconst", q)] = (a - kb) / TAU[i]
                print(f"      B7 (R76 distributions) qgap {q}: {(a - kb) / TAU[i]:+.2f} ms per token against the constant-valued base")
            # Bonnie's analytic B7 (o cold) for comparison
            c0 = dict(B.CEN); c7 = dict(B.CEN, **J.B7C)
            d0 = B.pass_parts(i, st, 2, c0, B.design(i, st, 2, c0))["pass"]; d7 = B.pass_parts(i, st, 2, c7, B.design(i, st, 2, c7))["pass"]
            print(f"    analytic (joint20 B7, o cold), steady pass: {(d7 - d0) / TAU[i]:+.2f} ms per token")
    print("\n== kill (memo-20 T16): B7 under 3 ms per token on any subject at 2,150 ==")
    for lab in ("B7, qgap 0.00", "B7, qgap 0.02", "B7, qgap 0.06", "B7, qgap 0.148 (= R76's relaunch gap)"):
        v = [-res[("2150", i, lab, 0.3)] for i in range(3)]
        print(f"  {lab:<40s} gain {' / '.join(f'{x:.2f}' for x in v)} ms per token -> {'kill met' if min(v) < 3.0 else 'not met'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "../../../..")))
