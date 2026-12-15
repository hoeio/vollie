#!/usr/bin/env python3
"""memo-24 T38 (a), Tom: KS (k and v in attention's shadow) as a discrete-event run, one position per pass. No build.

Every output is *estimated* (a model). Stochastic inputs are *device* percentiles from R76's x4sg block (read by memo-20's
tom_t16_des.r76, unchanged); everything else is Bonnie's memo-23 model (bonnie_price23.py -> joint20 -> ... , loaded unchanged)
at width 1 with C2's settings: L1F (B7, B4, F), column rule at the measured frontier 0.58 / 0.60 / 0.60 with k, v dense on
Llama-2 and DeepSeek, E6 strips (2.75 nibbles of scale per strip), kg 1.15, kc 1.6.

Arms (per layer: qkv, attention, o, gate|up, down; `other` spread over the four gaps, as T16):
  C2  T16's B7 schedule unchanged (row split of every group; the GPU starts a group on its own inputs; `o` has no own input
      and is launched after attention).
  KS  qkv split by function: the GPU runs all k, v rows (the dense row kernel on the MHA subjects: GPU rate without kg), B7
      style (own inputs first); the CPU computes all q rows on strips, then attends over the earlier positions beside the
      GPU; after it has seen k, v it adds the position's own term (5 us) and launches `o`. o, gate|up, down as C2.
Joins, two regimes:
  R76  launch and END-to-seen drawn from R76's distributions (T16's Join, P(cold at 0.1 ms) 0.3), B7's slack 0.02 and 14 us
       per extra enqueue; qgap (start gap of a queued kernel, never measured) swept 0.02 / 0.06 / 0.148. This is "F absent".
  F    Bonnie's F constants: launch 4.7 us, END seen at once (Eg 0), slack 0, 14 us per extra enqueue (L1F keeps B7's); qgap
       0 and 0.02. Deterministic. This is C2's own join.
Shares re-chosen per arm by coordinate search on the median-valued run (KS: qkv fixed by function). Price = mean pass
difference (layer chain; the head, sel and launch terms are the same in both arms), ms per token at one position per pass.
Lines (memo-24 bonnie.md T38 (a)): pass >= 2.5 ms per token on Llama-2 and DeepSeek against C2's schedule, and GPU idle
before `o` <= 0.1 ms in 90 % of layers; kill < 1.5 ms on either.
Run: python3 -I -B tom_t38a_des.py <repo root>
"""
import importlib.util, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
def load(name, rel):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
P23 = load("p23", "../memo-23-work/bonnie_price23.py")
T16 = load("t16", "../memo-20-work/tom_t16_des.py")          # only r76, Join, cpu_time are used (pure functions)
B = P23.B
KG, KC = 1.15, 1.6
ENQ, OWN = 0.014, 0.005
NAMES = ("qkv", "o", "gate|up", "down")
cpu_time = T16.cpu_time


class FJoin:
    """Bonnie's F: 4.7 us launch, END seen at once"""
    def u(self): return 0.5
    def launch(self, h): return 0.0047, False
    def e2s(self, h): return 0.0


class Model:
    def __init__(self, i, st):
        P23.IDXN[0] = 2.75
        P23.SP[0] = P23.factors(P23.D_C, P23.KV); P23.KA[0] = 1.0 / KC
        c = dict(P23.L1F, Ag=P23.L1F["Ag"] / KG)
        en = B.engines(i, st, 1, c); p = B.pass_parts(i, st, 1, c, B.design(i, st, 1, c))
        enr = B.engines(i, st, 1, dict(c, Ag=P23.L1F["Ag"]))             # the row kernel (no kg) for KS's dense k, v
        self.MB = dict(B.stages(i)); self.cb, self.ca, self.g, self.gr = en["cb"], en["ca"], en["g"], enr["g"]
        self.L, self.H = B.LAYERS[i], c["H"]
        self.attn = p["attn"] / self.L; self.other = p["other"] / self.L / 4
        pk = B.pass_parts(i, st, 1, dict(c, attn_lane=True), B.design(i, st, 1, dict(c, attn_lane=True)))
        self.analytic = p["pass"] - pk["pass"]                            # Bonnie's KS (attn_lane) on C2, ms per pass
        mb = lambda r, k: r * k * B.BPW / 1e6
        t = P23.touched(P23.D_C[i])
        self.MBq = mb(B.D, B.D) * t
        self.MBkv = 2 * mb(B.KVD[i], B.D) * (1.0 if P23.KV[i] else t)
        assert abs(self.MBq + self.MBkv - self.MB["qkv"]) < 1e-9
        self.gr_kv = self.gr if P23.KV[i] else self.g                     # Yi's k, v are on the strip kernel
        P23.SP[0] = None; P23.KA[0] = 1.0; P23.IDXN[0] = 4.0

    def _group(self, n, sig, jn, st, qgap, slack, prev):
        """T16's non-o branch of run_b7 (B7: the GPU's kernel on its own inputs first, the rest after the CPU's launch)"""
        gend, seen, cpu_done = st
        tg = sig[n] * self.MB[n] / self.g
        own = sig[prev]
        b1_end = gend + qgap + own * tg
        call = cpu_done + self.H + self.other
        lf, cold = jn.launch(call - b1_end - 0.121)
        start2 = max(b1_end + qgap, call + lf + ENQ)
        gend_new = start2 + (1 - own) * tg
        e = jn.e2s(max(0.0, start2 - b1_end - qgap - 0.121))
        cstart = max(call + lf + ENQ, seen) + slack
        tc = cpu_time((1 - sig[n]) * self.MB[n], self.cb, self.ca, max(0.0, gend_new - cstart))
        return gend_new, gend_new + e, cstart + tc

    def _o(self, sig, jn, a_end, gend, qgap):
        """T16's o branch: launched after attention, no own input"""
        call = a_end + self.H
        u = call - gend
        lf, cold = jn.launch(u - 0.121)
        start = max(call + lf, gend + qgap)
        tg = sig["o"] * self.MB["o"] / self.g
        gend_new = start + tg; e = jn.e2s(max(0.0, u - 0.121)); cstart = call + lf
        tc = cpu_time((1 - sig["o"]) * self.MB["o"], self.cb, self.ca, max(0.0, gend_new - cstart))
        return gend_new, gend_new + e, cstart + tc, max(0.0, start - gend)

    def run(self, ks, sig, jn, n_layers, qgap, slack):
        gend = seen = cpu_done = 0.0; idle = []
        for _ in range(n_layers):
            if ks:
                tg = self.MBkv / self.gr_kv; own = sig["down"]
                b1_end = gend + qgap + own * tg
                call = cpu_done + self.H + self.other
                lf, cold = jn.launch(call - b1_end - 0.121)
                start2 = max(b1_end + qgap, call + lf + ENQ)
                gkv = start2 + (1 - own) * tg
                e = jn.e2s(max(0.0, start2 - b1_end - qgap - 0.121))
                cstart = max(call + lf + ENQ, seen) + slack                 # q needs the GPU's down rows
                q_done = cstart + cpu_time(self.MBq, self.cb, self.ca, max(0.0, gkv - cstart))
                a_end = max(q_done + self.other + self.attn, gkv + e) + OWN  # earlier positions beside k, v; own term after seen
                gend, seen, cpu_done, idl = self._o(sig, jn, a_end, gkv, qgap)
            else:
                gend, seen, cpu_done = self._group("qkv", sig, jn, (gend, seen, cpu_done), qgap, slack, "down")
                a_end = max(cpu_done, seen) + self.other + self.attn
                gend, seen, cpu_done, idl = self._o(sig, jn, a_end, gend, qgap)
            idle.append(idl)
            gend, seen, cpu_done = self._group("gate|up", sig, jn, (gend, seen, cpu_done), qgap, slack, "o")
            gend, seen, cpu_done = self._group("down", sig, jn, (gend, seen, cpu_done), qgap, slack, "gate|up")
        return max(cpu_done, seen) + self.H, idle

    def design(self, ks, jn, qgap, slack):
        sig = {"qkv": 0.4, "o": 0.35, "gate|up": 0.45, "down": 0.42}
        names = NAMES[1:] if ks else NAMES
        for _ in range(3):
            for n in names:
                best = None
                for s in np.arange(0.05, 0.86, 0.01):
                    t = self.run(ks, dict(sig, **{n: float(s)}), jn, 4, qgap, slack)[0]
                    if best is None or t < best[0] - 1e-12: best = (t, float(s))
                sig[n] = best[1]
        return sig


def demo(rows):
    """attention that fits under the GPU's k, v work costs KS nothing and C2 all of it (const joins, Llama-2 at 2,150)"""
    jc = T16.Join(rows, None, const=True); sig = {"qkv": 0.4, "o": 0.35, "gate|up": 0.45, "down": 0.42}
    t = []
    for mult in (0.5, 1.0):
        m = Model(1, "2150"); m.attn *= mult
        t.append([m.run(k, sig, jc, 4, 0.02, 0.02)[0] for k in (0, 1)])
    dc, dk = t[1][0] - t[0][0], t[1][1] - t[0][1]
    assert abs(dc - 4 * 0.5 * m.attn) < 1e-9 and abs(dk) < 1e-9, (dc, dk)
    assert m.gr_kv >= m.g


def main(root):
    rows = T16.r76(root); demo(rows)
    SEEDS = 20
    print("T38 (a): KS against C2's schedule, one position per pass. All outputs *estimated*; joins R76 (*device*) or F (Bonnie's constants).")
    verdict = {}
    for st, stn in (("U", "cool"), ("2150", "2,150")):
        print(f"\n== state {stn} ==")
        for i in range(3):
            m = Model(i, st)
            print(f"  {B.M[i]}: q {m.MBq:.2f} MB, k|v {m.MBkv:.2f} MB per layer; attention {m.attn * 1e3:.0f} us per layer; "
                  f"g {m.g:.1f}, g(row) {m.gr_kv:.1f} GB/s; analytic KS on C2 (attn_lane) {m.analytic:.2f} ms per pass")
            arms = [("F, qgap 0", "F", 0.0), ("F, qgap 0.02", "F", 0.02)] + [(f"R76, qgap {q}", "R76", q) for q in (0.02, 0.06, 0.148)]
            for lab, reg, q in arms:
                slack = 0.0 if reg == "F" else 0.02
                jd = FJoin() if reg == "F" else T16.Join(rows, None, const=True)
                sc, sk = m.design(False, jd, q, slack), m.design(True, jd, q, slack)
                seeds = [0] if reg == "F" else range(SEEDS)
                jn = (lambda s: FJoin()) if reg == "F" else (lambda s: T16.Join(rows, np.random.default_rng(s), p01=0.3))
                rc = [m.run(False, sc, jn(s), m.L, q, slack) for s in seeds]
                rk = [m.run(True, sk, jn(s), m.L, q, slack) for s in seeds]
                tc, tk = np.mean([r[0] for r in rc]), np.mean([r[0] for r in rk])
                ic, ik = np.concatenate([r[1] for r in rc]), np.concatenate([r[1] for r in rk])
                gain = tc - tk
                print(f"    {lab:<16s} C2 {tc:7.2f} ms  KS {tk:7.2f} ms  gain {gain:+.2f} ms per token | idle before o p90: C2 {np.percentile(ic, 90) * 1e3:4.0f} us, "
                      f"KS {np.percentile(ik, 90) * 1e3:4.0f} us; KS layers <= 0.1 ms {np.mean(ik <= 0.1):.2f} | shares C2 {fmtsig(sc)} KS {fmtsig(sk, True)}")
                verdict[(st, i, lab)] = (gain, float(np.mean(ik <= 0.1)))
    print("\n== lines at 2,150 (pass: >= 2.5 ms on Llama-2 and DeepSeek and idle <= 0.1 ms in >= 90 % of layers; kill: < 1.5 ms on either) ==")
    for lab in ("F, qgap 0", "F, qgap 0.02", "R76, qgap 0.02", "R76, qgap 0.06", "R76, qgap 0.148"):
        g = [verdict[("2150", i, lab)] for i in range(3)]
        mha = g[1:]
        ok = all(x[0] >= 2.5 and x[1] >= 0.9 for x in mha); kill = any(x[0] < 1.5 for x in mha)
        print(f"  {lab:<16s} gain {' / '.join(f'{x[0]:.2f}' for x in g)} ms; idle-ok share {' / '.join(f'{x[1]:.2f}' for x in g)} -> "
              f"{'PASS' if ok else 'KILL' if kill else 'neither'}")


def fmtsig(s, ks=False):
    return "/".join(f"{s[n]:.2f}" for n in (NAMES[1:] if ks else NAMES))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "../../../..")))
