#!/usr/bin/env python3
"""memo-20 (Ebony): prices of E1 to E6 and of my stacks, in Bonnie's model (bonnie_inv20.py -> memo-19-work/bonnie_base19.py,
both loaded unchanged; her knobs cbytes, gbytes, att_skip, head_shadow are used as she wrote them).
Every output is *estimated*. 32-token metric, tok/s Yi / Llama-2 / DeepSeek, (delta ms per metric token against the row's base),
three start states: cool | 2,150 at the first token | the 1,555 cap.
One knob is added here: KA = the CPU's arithmetic rate per weight against the no-sub Q4_0 kernel (E2's integer rows).
The first version of this file priced on my own memo-19 part C table (steady state, no ramp); it gave the same deltas within
0.5 ms and is replaced so that both researchers price on one model.
Run: python3 -I -B ebony_inv20.py"""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("bonnie_inv20", os.path.join(_h, "bonnie_inv20.py"))
J = importlib.util.module_from_spec(_s); _s.loader.exec_module(J)
B, I, fmt = J.B, J.I, J.fmt

KA = [1.0]
_ca = B.cpu_arith
B.cpu_arith = lambda i, f, k, e: _ca(i, f, k, e) * KA[0]

def row(label, kw, base, ka=1.0):
    """kw may hold per-model values as 3-tuples under the key 'per' -> {knob: (yi, llama2, deepseek)}"""
    out = []
    for traj in (J.COOL, J.T2150, J.CAP):
        r, b0 = [], []
        for i in range(3):
            c = dict(base); c.update({k: v for k, v in kw.items() if k != "per"})
            c.update({k: v[i] for k, v in kw.get("per", {}).items()})
            KA[0] = ka; r.append(B.decode(i, c, traj, 32, 2)); KA[0] = 1.0
            b0.append(B.decode(i, base, traj, 32, 2))
        out.append(fmt([x["toks"] for x in r], 2) + " (" + fmt([x["metric"] - y["metric"] for x, y in zip(r, b0)]) + ")")
    print(f"  {label:<60s} cool {out[0]} | 2,150 {out[1]} | cap {out[2]}")

ESC_B = (0.009, 0.023)                           # escaped share for B2, B4 (*host*, six chunks, three subjects: 0.8 to 1.0 % and 2.1 to 2.6 %)
SF4, SF6 = 16.5 / 18, 16.75 / 18
SF0 = (16 + 4 * 0.03) / 18                      # no scale at all, 3 % of the blocks escaped at 4 bytes each (*host*: 2.6 % on Llama-2)
SF1 = (16.125 + 4 * 0.041) / 18                # sign bit kept, 4.1 % escaped (*host*)
B2, B4, B8 = ((16 + 2 / n + 4 * esc) / 18 for n, esc in ((2, ESC_B[0]), (4, ESC_B[1]), (8, 0.047)))   # one scale per n blocks, escapes *host*
IDX = (16 + 11 / 8) / 18                        # E6: an 11-bit index into the tensor's own table of fp16 scales (*host*: at most 2,017 distinct)
N3 = 0.778
PLANE = [v * 4096 / 54.4e9 * 1e3 * 1.625 for v in (64000, 32000, 102400)]            # Bonnie's B9 cost, ms per pass at 1,555
PLANE_S = [p * 1.25 for p in PLANE]            # with the Q6_K sub-block scales it reads (6-bit scale per 16 weights: + 0.375 bit on 2)
# T3 partial (*host*, lab/c3/head/m19/*/n7-only.txt, basis wikitext-2 train, prompt-set rows): share of rows whose exact token is
# NOT in the sketch's top 256
EPS256 = (0.0435, 0.0072, 0.0670); EPS512 = (0.0114, 0.0014, 0.0183)

def demo():
    J.demo()
    cen = B.CEN
    a = [B.decode(i, cen, J.COOL, 32, 2)["toks"] for i in range(3)]
    assert all(abs(x - y) < 0.006 for x, y in zip(a, (9.73, 9.43, 8.81))), a                 # her centre line
    KA[0] = 4 / 3; b = [B.decode(i, cen, J.CAP, 32, 2)["toks"] for i in range(3)]; KA[0] = 1.0
    c = [B.decode(i, cen, J.CAP, 32, 2)["toks"] for i in range(3)]
    assert all(x > y for x, y in zip(b, c))                                                 # cheaper arithmetic helps at the cap
    assert abs(IDX - 0.9653) < 1e-4 and abs(SF4 - 0.9167) < 1e-4

def main():
    demo()
    cen = B.CEN
    print("All outputs *estimated*; Bonnie's model. tok/s Yi / Llama-2 / DeepSeek (delta ms per metric token against the base of the block).")
    print("\n== on the centre base ==")
    row("centre base", {}, cen)
    row("T1 correction alone: e 0.65 at k 2 (Tom, *host*)", dict(e=0.65), cen)
    row("E1 SF4 on both shards (bytes x 0.917)", dict(cbytes=SF4, gbytes=SF4), cen)
    row("E1 SF6 on both shards (bytes x 0.931)", dict(cbytes=SF6, gbytes=SF6), cen)
    row("E1 SF6 on the GPU shard only", dict(gbytes=SF6), cen)
    row("E2 SF0 both shards, CPU kernel as today", dict(cbytes=SF0, gbytes=SF0), cen)
    row("E2 SF0 both shards, CPU kernel 6 of 8 ops, e 4/6", dict(cbytes=SF0, gbytes=SF0, e=4 / 6), cen, ka=8 / 6)
    row("E2 + E4 integer rows: 4 of 8 ops, e 2/4 (E4 not inside budget)", dict(cbytes=SF0, gbytes=SF0, e=0.5), cen, ka=2.0)
    # E2 kernel forms by operation count per 32 weights (0017's no-sub kernel = 8; T1's method, not yet counted in a build):
    #   SF1: AND, USHR, 2 SDOT, SCVTF, FMLA with the activation block's scale x c_b, sign = 7; an extra position repeats 5
    #   B<n> (one scale per n blocks, activation scale per n blocks too): 4 per block + 4 float steps per group
    row("E2 SF1 both shards (x 0.905), CPU kernel 7 of 8 ops, e 5/7", dict(cbytes=SF1, gbytes=SF1, e=5 / 7), cen, ka=8 / 7)
    for n, by in ((2, B2), (4, B4), (8, B8)):
        ops = (4 * n + 4) / n; ex = (2 * n + 3) / (4 * n + 4)
        row(f"E2 G{n} both shards (x {by:.3f}), kernel {ops:.1f} of 8 ops, e {ex:.2f}", dict(cbytes=by, gbytes=by, e=ex), cen, ka=8 / ops)
    row("E2 G2 on the CPU shard only, GPU shard as served", dict(cbytes=B2, e=7 / 12), cen, ka=8 / 6)
    row("E6 lossless 11-bit scale index, both shards (x 0.965)", dict(cbytes=IDX, gbytes=IDX), cen)
    row("E6 with a CPU kernel 10 % dearer", dict(cbytes=IDX, gbytes=IDX), cen, ka=1 / 1.1)
    row("E6 on the GPU shard only", dict(gbytes=IDX), cen)
    row("N3 3.5-bit GPU shard (memo-19, for scale)", dict(gbytes=N3), cen)
    row("N3 on the GPU shard + E6 on the CPU shard", dict(gbytes=N3, cbytes=IDX), cen)
    row("N3 on the GPU shard + E1 SF6 on the CPU shard", dict(gbytes=N3, cbytes=SF6), cen)
    for n in (2, 4, 8):
        row(f"E3 skip {n} attention sublayers", dict(att_skip=n), cen)
    print("\n== the head proposer inside N7, after T3's partial sketch numbers (redo share = exact token outside the rescored rows) ==")
    row("N7 as memo-19 priced it (rank 256, 1 % redone)", I.N7, cen)
    row("N7 rank 256, 256 rescored, T3 partial 4.4 / 0.7 / 6.7 %", dict(cold=(), per=dict(head_shadow=tuple((2.0, 27.0, e) for e in EPS256))), cen)
    row("N7 rank 512 (4 ms), 256 rescored, 1.1 / 0.1 / 1.8 %", dict(cold=(), per=dict(head_shadow=tuple((4.0, 27.0, e) for e in EPS512))), cen)
    row("N7 + B9 planes as Bonnie priced them, 0.2 %", dict(cold=(), per=dict(head_shadow=tuple((p, 27.0, 0.002) for p in PLANE))), cen)
    row("N7 + B9 planes with their sub-block scales (x 1.25), 0.2 %", dict(cold=(), per=dict(head_shadow=tuple((p, 27.0, 0.002) for p in PLANE_S))), cen)
    row("B4 head at the lane's rate (for scale)", dict(head="lane"), cen)
    print("\n== B7 on the centre base, with and without a warm o launch ==")
    row("B7 centre (Bonnie)", J.B7, cen)
    row("B7 with the o launch cold", dict(J.B7, cold=("o",)), cen)
    row("B7 with o cold on Yi only", dict(J.B7, per=dict(cold=(("o",), (), ()))), cen)

    print("\n== stacks; delta against Bonnie's R1 = B7 + B4 + N4 ==")
    R1 = dict(cen); R1.update(J.B7); R1.update(head="lane", par_attn=0.7, par_oth=0.3)
    row("R1 = B7 + B4 + N4 (Bonnie)", {}, R1)
    row("R1 with e 0.65 (T1)", dict(e=0.65), R1)
    row("R1 with B7 at its low end", J.B7L, R1)
    row("R1 with the o launch cold (B7 step 5 fails)", dict(cold=("o",)), R1)
    # Tom's T3 files, unreviewed (lab/c3/head/m19/*/t3-report.txt, *host*): tokens per pass on the prompt set 1.306 / 1.402 / 1.426,
    # on the official prompt (31 pairs each) 1.391 / 1.185 / 1.333; the base assumes 1.326 / 1.448 / 1.385
    row("R1 at T3's tokens per pass, prompt set", dict(per=dict(tau_add=(-0.020, -0.046, 0.041))), R1)
    row("R1 at T3's tokens per pass, official prompt (n 31)", dict(per=dict(tau_add=(0.065, -0.263, -0.052))), R1)
    row("X1 = R1 + T1 + E6 (output identical; lane numerics only)", dict(e=0.65, cbytes=IDX, gbytes=IDX), R1)
    row("X1 with B7 at its low end", dict(J.B7L, e=0.65, cbytes=IDX, gbytes=IDX), R1)
    row("X1n = X1 with N7 + B9 planes (x 1.25) instead of B4", dict(e=0.65, cbytes=IDX, gbytes=IDX, head="cpu", cold=(),
        per=dict(head_shadow=tuple((p, 27.0, 0.002) for p in PLANE_S))), R1)
    row("X2 = X1 + N3 on the GPU shard (budget: N3)", dict(e=0.65, cbytes=IDX, gbytes=N3), R1)
    row("X2b = X1 + E1 SF6 on both shards (budget: +0.5 to +1.4 %)", dict(e=0.65, cbytes=SF6, gbytes=SF6), R1)
    E2B = dict(e=7 / 12, cbytes=B2, gbytes=B2)
    row("X2e = R1 + E2 G2 on both shards, kernel 6 of 8 (budget: E2)", E2B, R1, ka=8 / 6)
    row("X3e = X2e + E3 two attention sublayers (budget: E2 + E3)", dict(E2B, att_skip=2), R1, ka=8 / 6)
    row("X4e = X3e + persistent kernel F", dict(J.F, **E2B, att_skip=2), R1, ka=8 / 6)
    row("X2e with B7 at its low end", dict(J.B7L, **E2B), R1, ka=8 / 6)
    row("X3 = X2 + E3 two attention sublayers (budget: N3 + E3)", dict(e=0.65, cbytes=IDX, gbytes=N3, att_skip=2), R1)
    row("X3b = X2b + E3 two attention sublayers", dict(e=0.65, cbytes=SF6, gbytes=SF6, att_skip=2), R1)
    row("X4 = X3 + persistent kernel F", dict(J.F, e=0.65, cbytes=IDX, gbytes=N3, att_skip=2), R1)
    row("X4 + acceptance +0.10", dict(J.F, e=0.65, cbytes=IDX, gbytes=N3, att_skip=2, tau_add=0.10), R1)
    print("\n== gap to 12 (ms per metric token) ==")
    for lab, kw, ka in (("R1", {}, 1.0), ("X1", dict(e=0.65, cbytes=IDX, gbytes=IDX), 1.0), ("X2", dict(e=0.65, cbytes=IDX, gbytes=N3), 1.0),
                        ("X3", dict(e=0.65, cbytes=IDX, gbytes=N3, att_skip=2), 1.0), ("X4", dict(J.F, e=0.65, cbytes=IDX, gbytes=N3, att_skip=2), 1.0),
                        ("X2e", E2B, 8 / 6), ("X3e", dict(E2B, att_skip=2), 8 / 6), ("X4e", dict(J.F, **E2B, att_skip=2), 8 / 6)):
        c = dict(R1); c.update(kw); KA[0] = ka
        print(f"  {lab:<4s} " + " | ".join(fmt([B.decode(i, c, traj, 32, 2)["metric"] - B.GOAL for i in range(3)]) for traj in (J.COOL, J.T2150, J.CAP)))
        KA[0] = 1.0

if __name__ == "__main__":
    main()
