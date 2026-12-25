#!/usr/bin/env python3
"""memo-32, Ebony: a ceiling model for stacks toward 12 tok/s. Every output is *estimated*.
Base terms (ms per token of lane stack (b), dense GPU rows + dense CPU rows, 4 joins per layer) are copied from
Bonnie's memo-32 output (bonnie-bottleneck32-out.txt, section 1; her model, *estimated* from *device* inputs).
What this adds to her terms: an arithmetic bound next to the byte bound.
  body time = max( byte time x f ,  weights x s x k / (CPU cap / a + GPU cap / cg) / eff )
  CPU cap: b1s 4.14 cycles per 32 weights (*device*, R85), 4.2 core-equivalents (assumed, as in memo-31)
  GPU cap: the row kernel alone, 28.86 GB/s at 840 MHz (*device*, R84) taken as its arithmetic bound (a lower bound)
  eff: the share of the bus sum the lane's body achieves in her model (40.1 of 45.2), applied to both bounds
This is a ceiling model: it assumes perfect balance between the engines. Read differences, not second decimals.
Run: taskpolicy -b nice -n 19 python3 -I -B ebony_bottleneck32.py"""
N = ("Yi", "Llama-2", "DeepSeek")
BODY_GB = (3.11, 3.64, 3.42)
#            body  joins att  head other outside        (Bonnie, lane (b))
TERMS = {2150: ((77.9, 25.2, 3.4, 6.8, 3.0, 5.1), (90.9, 25.6, 3.0, 3.4, 3.7, 8.3), (84.5, 23.5, 3.7, 10.9, 3.8, 7.3)),
         1555: ((80.1, 25.2, 3.3, 8.7, 4.1, 5.2), (92.9, 25.0, 4.2, 4.3, 5.1, 8.4), (87.0, 23.9, 2.9, 13.9, 5.3, 7.5))}
GPU_MHZ = {2150: 840, 1555: 676}
ACC = (0.359, 0.450, 0.472)                      # second-column acceptance on the set (*host*, memo-21 V1)
cap_c = lambda mhz: 4.2 * mhz * 1e6 / 4.14 * 32 / 1e9          # G weights per second
cap_g = lambda mhz: 28.86 / (18 / 32) * GPU_MHZ[mhz] / 840
f3 = lambda v: " / ".join(f"{x:5.2f}" for x in v)

def tok(i, mhz, f=1.0, s=1.0, k=1.0, jf=1.0, hf=1.0, w2=None, parts=False):
    body, joins, att, head, other, out = TERMS[mhz][i]
    eff = BODY_GB[i] / body * 1e3 / 45.2                        # achieved share of the bus sum
    a, cg = w2 if w2 else (1.0, 1.0)
    arith = BODY_GB[i] / (18 / 32) * s * k / (cap_c(mhz) / a + cap_g(mhz) / cg) / eff * 1e3
    byt = body * f * (1.15 if w2 else 1.0)                      # Bonnie's 15 % read surcharge for a second column
    tau = 1 + ACC[i] if w2 else 1.0
    p = max(byt, arith) + joins * jf + (att * 1.55 if w2 else att) + other + head * hf * tau
    t = p / tau + out
    return (1e3 / t, byt, arith) if parts else 1e3 / t

# self-check: the base row must reproduce Bonnie's centre for stack (b)
for mhz, ref in ((2150, (8.24, 7.41, 7.47)), (1555, (7.90, 7.15, 7.12))):
    got = [tok(i, mhz) for i in range(3)]
    assert all(abs(g - r) < 0.02 for g, r in zip(got, ref)), (mhz, got)

print("capacities, G weights/s: CPU %.1f (2,150) %.1f (1,555); GPU >= %.1f (840 MHz) %.1f (676)" % (cap_c(2150), cap_c(1555), cap_g(2150), cap_g(1555)))
print("needed for one dense pass per token at 12 tok/s, G weights/s: " + f3([g / (18 / 32) * 12 for g in BODY_GB]))
for mhz in (2150, 1555):
    r = [tok(i, mhz, parts=True) for i in range(3)]
    print(f"state {mhz}: dense body, byte time {f3([x[1] for x in r])} ms; arithmetic time at full balance {f3([x[2] for x in r])} ms")

RULE = dict(f=0.644, s=0.6, k=1.06)              # column rule, keep 0.6, every skipped byte saved (touched share: memo-05 T7; ops: T32)
HALF = dict(f=0.822, s=0.6, k=1.06)              # the same with half of the skipped bytes still drawn from the bus
MEAS = dict(f=0.95, s=0.6, k=1.06)               # about what R86 measured: 15 % of the skipped bytes returned
GRAD = dict(f=0.556, s=0.65, k=1.10)             # rule + a 2-bit tier (0.35 at 4 bits, 0.30 at 2 bits), all real; unscreened
C8 = dict(f=0.778, k=1.1)                        # 8 companded levels + the block scale, dense, whole body (section 2 of the memo)
MIX = dict(f=0.711, s=0.8, k=1.08)               # C8 on the CPU's rows, the rule (real) on the GPU's rows, half each
W = (1.65, 1.5); WBAD = (1.65, 2.0)
ROWS = [
 ("base: lane (b), dense rows, 4 joins per layer", {}),
 ("-- single levers --", None),
 ("zero body bytes (no method; the arithmetic floor)", dict(f=0.0)),
 ("lossless coded copy, free decoder (bytes x 0.90)", dict(f=0.90)),
 ("lossless coded copy, decoder at 1 x the dot's cost", dict(f=0.90, k=2.0)),
 ("C8: 3 bits + scale on the whole body (x 0.778), kernel 1.1", C8),
 ("C8 with a kernel at 1.3", dict(f=0.778, k=1.3)),
 ("column rule as R86 measured it (15 % returned)", MEAS),
 ("column rule, half of the skipped bytes real", HALF),
 ("column rule, fully real on both engines", RULE),
 ("2 joins per layer (FF + B1)", dict(jf=0.5)),
 ("3 joins per layer (FF only)", dict(jf=0.75)),
 ("shortlist head (head x 0.25)", dict(hf=0.25)),
 ("-- stacks without draft-type methods --", None),
 ("N0 C8 + FF", dict(C8, jf=0.75)),
 ("N0b C8 + FF + B1", dict(C8, jf=0.5)),
 ("N0c C8 + FF + B1 + shortlist head", dict(C8, jf=0.5, hf=0.25)),
 ("N1 rule half real + FF", dict(HALF, jf=0.75)),
 ("N5 C8 on CPU rows + rule real on GPU rows + FF + B1", dict(MIX, jf=0.5)),
 ("N2 rule real + FF + B1", dict(RULE, jf=0.5)),
 ("N3 rule real + FF + B1 + shortlist head", dict(RULE, jf=0.5, hf=0.25)),
 ("N4 N3 + 2-bit tier (graded precision), all real", dict(GRAD, jf=0.5, hf=0.25)),
 ("-- stacks with width 2 (owner's word needed) --", None),
 ("W1 width 2 alone, a 1.65 cg 1.5", dict(w2=W)),
 ("W1 at cg 2.0", dict(w2=WBAD)),
 ("W2 width 2 + FF", dict(w2=W, jf=0.75)),
 ("W6 width 2 + C8 + FF", dict(C8, w2=W, jf=0.75)),
 ("W7 width 2 + C8 + FF + B1 + shortlist head", dict(C8, w2=W, jf=0.5, hf=0.25)),
 ("W3 width 2 + rule half real + FF", dict(HALF, w2=W, jf=0.75)),
 ("W4 width 2 + rule real + FF + B1", dict(RULE, w2=W, jf=0.5)),
 ("W4 at cg 2.0", dict(RULE, w2=WBAD, jf=0.5)),
 ("W5 W4 + shortlist head", dict(RULE, w2=W, jf=0.5, hf=0.25)),
]
for mhz in (2150, 1555):
    print(f"\n== tok/s, A78 at {mhz} MHz, GPU at {GPU_MHZ[mhz]} MHz; Yi / Llama-2 / DeepSeek; * = 12 or more on all three ==")
    for lab, kw in ROWS:
        if kw is None: print(lab); continue
        r = [tok(i, mhz, **kw) for i in range(3)]
        bound = "".join("a" if tok(i, mhz, parts=True, **kw)[2] > tok(i, mhz, parts=True, **kw)[1] else "b" for i in range(3))
        print(f"  {lab:58s} {f3(r)}  bound {bound} {'*' if min(r) >= 12 else ''}")
print("\nbound: b = the bus (bytes) limits the body, a = arithmetic limits it, per subject")
