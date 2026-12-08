#!/usr/bin/env python3
"""memo-19 (Ebony): prices of the inventions on top of the whole-SoC lane + width-2 base.
Every output is *estimated*. Model and inputs: ../memo-18-work/bonnie_price18.py (unchanged, imported).
Run: python3 -I -B ebony_inv19.py      Order: Yi / Llama-2 / DeepSeek."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "memo-18-work"))
import bonnie_price18 as B

TAU2 = (1.326, 1.448, 1.385)     # tokens per pass, width 2, trained heads (*host*, tom-head.md; DeepSeek est.)
HEAD_MS = 2.6                    # guess-head evaluation per width-2 pass (Bonnie section5)
S2150 = (3 * 2227 + 2150) / 4.0
STATES = (("cap 1,555", B.F_CAP), ("2,150 state", S2150), ("uncapped", B.F_FREE))

def lane(i, k=1, Rb=41.3, g_bus=21.5, G=21.5, eg=1.0, joins=10.4, f=B.F_CAP, e=0.625,
         gbytes=1.0, par=1.0, extra=0.0):
    """CPU + GPU on disjoint rows, k positions, one sweep. Rates in GB/s of Q4_0-equivalent rows.
    G      GPU arithmetic for one position; eg = arithmetic of an extra GPU position / the first
    gbytes bytes of the GPU shard per Q4_0 byte (two-precision lane); the GPU's bus draw is rows x gbytes
    par    share of the per-position serial phase (attention + other) that repeats per extra position
    extra  a third reader's rate (Hexagon), added to bus and to arithmetic alike
    Same form as Bonnie's soc_pass (no coupling term, no heat term): optimistic."""
    cl = B.F_CAP / f
    g_rows = min(g_bus / gbytes, G / (1 + eg * (k - 1)))
    g_real = g_rows * gbytes
    cpu = min(Rb - g_real, B.R_CPU, B.BQ[i] / B.KQ[i] * 1e3 / cl / (1 + e * (k - 1)))
    rate = cpu + g_rows + extra
    ms = (B.BQ[i] + B.BH[i]) / rate * 1e3 + joins + (B.FA[i] + B.OTH[i]) * cl * (1 + par * (k - 1))
    return ms + (HEAD_MS if k == 2 else 0.0)

def tps(i, k, **kw):
    return B.toks(i, lane(i, k, **kw) / (TAU2[i] if k == 2 else 1.0))

def row(label, k, **kw):
    print(f"  {label:<74s} {B.fmt([tps(i, k, **kw) for i in range(3)], 2)}")

def gated(i, q, a_hi, **kw):
    """width 2 only on a share q of passes where the guess is right with probability a_hi; width 1 otherwise"""
    p1, p2 = lane(i, 1, **kw), lane(i, 2, **kw)
    return B.toks(i, ((1 - q) * p1 + q * p2) / (1 + q * a_hi))

def demo():
    # reproduce memo-18's three width-2 lane bands (bonnie_price18.section5) before pricing anything new
    for kw, want in ((dict(), (8.6, 8.1, 8.0)), (dict(G=40.3), (10.4, 9.7, 9.6)),
                     (dict(Rb=46.5, g_bus=26.0, G=40.3, joins=0.3), (11.3, 10.5, 10.4))):
        got = [tps(i, 2, **kw) for i in range(3)]
        assert all(abs(a - b) < 0.06 for a, b in zip(got, want)), (got, want)
    assert abs(lane(0, 1, joins=0.0) - B.soc_pass(0, 1, 41.3, 21.5, 21.5, 1.0, 0.0)) < 1e-9
    # packed-position bound: 32 products of a signed nibble and an int8 fit a signed 16-bit field
    assert 32 * 8 * 127 < 2 ** 15 and 127 * 65536 + 127 < 2 ** 23
    # exactness of the packed multiply on the worst case and a mixed case
    for ws, y1, y2 in (([-8] * 32, [127] * 32, [-127] * 32), (list(range(-8, 8)) * 2, list(range(-64, 64, 4)), list(range(63, -65, -4)))):
        acc = sum(w * (a + (b << 16)) for w, a, b in zip(ws, y1, y2))
        lo = ((acc & 0xFFFF) ^ 0x8000) - 0x8000
        assert lo == sum(w * a for w, a in zip(ws, y1)) and (acc - lo) >> 16 == sum(w * b for w, b in zip(ws, y2))

# --- part C: deltas on Bonnie's centre budget table (bonnie-base.md section 2 as corrected 2026-12-08 22:49: the launch after
# a CPU-only group is cold; her values typed in, ms per width-2 pass, steady state) ---
CEN = {  # state: (bus + CPU arithmetic, joins, head, attention, other, guess, outside per metric token)
    "cool": ((73.9, 86.4, 80.9), (23.7, 23.6, 22.2), (12.9, 6.4, 20.7), (7.9, 10.0, 8.1), (4.7, 5.9, 6.2), 1.6, (6.66, 11.43, 10.71)),
    "cap":  ((84.7, 98.6, 91.9), (25.9, 25.7, 24.2), (19.6, 9.7, 31.3), (12.8, 16.2, 13.2), (7.6, 9.6, 10.0), 2.6, (7.06, 11.65, 11.12)),
}
CEN_METRIC = {"cool": (100.7, 103.9, 111.5), "cap": (122.6, 123.8, 136.1)}

def centre(i, st, n7=False, warm=False, n3=False, n4=False, g6=27.0, sketch=2.0, eps=0.005, F=False):
    """ms per metric token on Bonnie's centre. n7 = head in the GPU's shadow; warm = its chunks end each idle slot, so the
    launch after attention is warm (-172 us per layer); n3 = GPU shard x 0.778 (cool only);
    n4 = second position's attention x 0.7 and other x 0.3 (Bonnie's reading)."""
    body, joins, head, attn, oth, guess, outside = (x[i] if isinstance(x, tuple) else x for x in CEN[st])
    L = (32, 32, 30)[i]
    if n7 and warm: joins -= L * 0.172
    if F: joins = 2.6
    if n3 and st == "cool": body -= (7.1, 8.2, 7.7)[i] - 1.0      # the CPU takes the bus the GPU shard no longer draws; 1 ms of coupling kept
    if n4: attn, oth = attn * (1 + 0.7) / 2, oth * (1 + 0.3) / 2
    if n7:
        cl = 0.616 if st == "cool" else 1.0
        need = B.BH[i] / g6 * 1e3 * 1.45                          # exact head, two columns, on the GPU (Q6_K rate g6 unmeasured)
        room = attn + oth + guess - 64 * 0.034                    # the GPU's idle inside the pass, less 64 warm launches
        head = sketch * cl + max(0.0, need - room) * 0.6          # what does not fit is read at the lane's rate instead
    p = body + joins + head + attn + oth + guess
    if n7: p *= 1 + eps                                           # a wrong sketch argmax redoes a pass
    return p / TAU2[i] + outside + (B.BH[i] / 27.0 * 1e3 / 32 if n7 else 0.0)   # the last token's exact head is inside the timed window

def democ():
    for st in CEN:                                               # the typed-in parts reproduce her metric line
        assert all(abs(centre(i, st) - CEN_METRIC[st][i]) < 0.15 for i in range(3)), [centre(i, st) for i in range(3)]

def part_c():
    democ()
    print("\n== part C: on Bonnie's corrected centre, steady state (ms per metric token -> tok/s); cool = decode before the cap (N2) ==")
    def r(label, **kw):
        for st in ("cap", "cool"):
            ms = [centre(i, st, **kw) for i in range(3)]
            print(f"  {label:<58s} {st:4s} {B.fmt(ms)} -> {B.fmt([1e3 / m for m in ms], 2)}")
    r("centre as printed")
    r("+ N7 head in the GPU's shadow", n7=True)
    r("+ N7, Q6_K GPU kernel at 20 GB/s", n7=True, g6=20.0)
    r("+ N7, chunks keep the launch after attention warm", n7=True, warm=True)
    r("+ N7 warm + N4", n7=True, warm=True, n4=True)
    r("+ N7 warm + N4 + N3", n7=True, warm=True, n4=True, n3=True)
    r("+ N7 + N4 + N3 + persistent kernel F (known design)", n7=True, n4=True, n3=True, F=True)

if __name__ == "__main__":
    demo()
    print("CPU arithmetic, GB/s of Q4_0 for one position (cap / 2,150 / uncapped):",
          " | ".join(B.fmt([B.BQ[i] / B.KQ[i] * 1e3 * f / B.F_CAP for i in range(3)]) for _, f in STATES))
    print("\n== base (memo-18 paradigm 1), width 1 and width 2, measured heads ==")
    row("W1 upstream kernel, 64 joins", 1)
    row("W1 upstream kernel, one launch per token", 1, joins=0.3)
    row("W2 low: upstream kernel, two launches, 64 joins", 2)
    row("W2 centre: GPU arithmetic x 2.2, two launches, 64 joins", 2, G=40.3)
    row("W2 top: + one launch per token, bus 46.5", 2, Rb=46.5, g_bus=26.0, G=40.3, joins=0.3)

    X2 = dict(G=28.0, eg=0.45)                 # N1 centre: shared unpack, integer dot per position
    print("\n== N1 shared-unpack integer kernel (G 28, eg 0.45; band eg 0.35 / 0.60; G 40 if BitLLM's ratio held) ==")
    for eg in (0.35, 0.45, 0.60):
        row(f"W2, eg {eg}, 64 joins at 162 us, cap", 2, G=28.0, eg=eg)
    row("W2, eg 0.45, 64 joins at 35 us (warm launches, R76), cap", 2, joins=2.2, **X2)
    row("W2, G 40, eg 0.45, 64 joins at 35 us, cap", 2, G=40.0, eg=0.45, joins=2.2)

    print("\n== N2 one thermal window (the decode runs before the cap): base low and N1 by clock state ==")
    for sn, f in STATES:
        row(f"W1 upstream, 64 joins, {sn}", 1, f=f)
        row(f"W2 base low, {sn} (memo-18 form: ignores that two launches read the shard twice)", 2, f=f)
        row(f"W2 + N1 (eg 0.45, joins 2.2), {sn}", 2, joins=2.2, f=f, **X2)

    print("\n== N3 two-precision lane (GPU shard at 3.5 bpw: bytes x 0.778) ==")
    for sn, f in (STATES[0], STATES[2]):
        row(f"W1 upstream, 64 joins, {sn}, GPU byte-bound (rows 27.6)", 1, f=f, gbytes=0.778, G=28.0)
        row(f"W1 upstream, 64 joins, {sn}, GPU weight-bound (rows 21.5)", 1, f=f, gbytes=0.778, G=21.5)
        row(f"W2 + N1 + N3, joins 2.2, {sn}", 2, joins=2.2, f=f, gbytes=0.778, **X2)

    print("\n== N4 serial phase once per pass (par 0.3) ==")
    for sn, f in (STATES[0], STATES[2]):
        row(f"W2 base low + N4, {sn}", 2, f=f, par=0.3)
        row(f"W2 + N1 + N4, joins 2.2, {sn}", 2, joins=2.2, f=f, par=0.3, **X2)

    print("\n== N5 agreement-gated width: width 2 only when two guess sources agree (share q, acceptance a_hi; memo-11 exotic 3.1,"
          " *host*: Yi 0.258 / 0.795, Llama-2 0.376 / 0.839; DeepSeek has no data, the mean is used) ==")
    GQ, GA = (0.258, 0.376, 0.32), (0.795, 0.839, 0.82)
    for lab, kw in (("base low, cap", dict()), ("base low, uncapped", dict(f=B.F_FREE)), ("N1, joins 2.2, cap", dict(joins=2.2, **X2)),
                    ("N1, joins 2.2, uncapped", dict(joins=2.2, f=B.F_FREE, **X2))):
        print(f"  {lab}: gated " + B.fmt([gated(i, GQ[i], GA[i], **kw) for i in range(3)], 2)
              + " | always W1 " + B.fmt([tps(i, 1, **kw) for i in range(3)], 2) + " | always W2 " + B.fmt([tps(i, 2, **kw) for i in range(3)], 2))

    print("\n== N6 Hexagon as a third reader (+4.7 GB/s of bus and arithmetic) ==")
    row("W1 upstream, 64 joins, cap", 1, extra=4.7)
    row("W2 + N1, joins 2.2, cap", 2, joins=2.2, extra=4.7, **X2)

    print("\n== stacks ==")
    for sn, f in STATES:
        row(f"N1+N4, joins 2.2, {sn}", 2, joins=2.2, f=f, par=0.3, **X2)
        row(f"N1+N3+N4, joins 2.2, {sn}", 2, joins=2.2, f=f, par=0.3, gbytes=0.778, **X2)
        row(f"N1+N3+N4, one launch per token, bus 46.5, {sn}", 2, Rb=46.5, g_bus=26.0, joins=0.3, f=f, par=0.3, gbytes=0.778, **X2)
    print("  acceptance needed for 12 (chain a at k 2), stack N1+N3+N4, joins 2.2:")
    for sn, f in STATES:
        p = [lane(i, 2, joins=2.2, f=f, par=0.3, gbytes=0.778, **X2) for i in range(3)]
        print(f"    {sn}: pass {B.fmt(p)} | a needed {B.fmt([B.need_a(p[i] / B.budget(i), 2) for i in range(3)], 2)}"
              f" | measured per-pass {B.fmt([t - 1 for t in TAU2], 2)}")
    print("\n== prefill inside the window: GB x positions and seconds at a batched rate ==")
    NTOK = (156, 186, 156)
    work = [(B.BQ[i] + B.BH[i] * 0) * NTOK[i] for i in range(3)]
    for lab, rate in (("CPU batched kernel, cap (31 / 0.625)", 49.6), ("CPU batched, uncapped (50 / 0.625)", 80.0),
                      ("CPU uncapped + GPU shared-unpack (28 / 0.45)", 80.0 + 62.0)):
        print(f"  {lab}: {B.fmt([w / rate for w in work])} s   (device TTFT today 18.2-23.2 / 32.5-33.2 / 20.9-26.8 s)")
    part_c()
