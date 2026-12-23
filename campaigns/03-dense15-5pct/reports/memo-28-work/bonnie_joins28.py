#!/usr/bin/env python3
"""memo-28 lane C (Bonnie): join arrangements that do not need the persistent kernel F. Arithmetic only: every output is *estimated*.
Run: python3 -I -B campaigns/03-dense15-5pct/reports/memo-28-work/bonnie_joins28.py
Inputs (*device*, p50): R76 x4sg (kit r37): launch+flush 34.3 us into a GPU idle under 0.25 ms, 206.1 us over 0.5 ms; enqueue-to-start 121.4 us;
GPU idle gap between two launched kernels 148.0 us; R75 (kits r35, r36): a kernel queued behind a running one starts 1.0 us after it (batch8, cpu 4,
max 2.0); activation write 13.3 us (handoff mode=write); svm_c11 flag round trip 0.9 us (one work item).
Model terms carried from memo-19 bonnie_base19.py: slack 50 us, F join 4.7 us + 0.3 ms per token. Order: Yi / Llama-2 / DeepSeek."""
LAYERS = (32, 32, 30)
LF_W, LF_C, E2S, H, SLACK, END_LAG, QGAP = 34.3, 206.1, 121.4, 13.3, 50.0, 148.0 - 121.4, 1.0
Z5_F = (12.99, 10.32, 10.17)          # Z5 with F at the measured kg 3.16, 2,150 MHz (STATUS 2026-12-22, *estimated*)

def a0(s, cold):   # R76's form as memo-19 prices it: launch and flush serial, GPU start late by e2s (the split absorbs it at the GPU's rate share s), slack
    return (LF_C if cold else LF_W) + H + 111.0 * s + SLACK     # 111 us = memo-19's Eg (wait - dev, R76 x4sg)
def a1(s, cold):   # same kernels; only the lead thread stalls for the launch (1 of 4), no slack term, end seen END_LAG late on the GPU side
    return (LF_C if cold else LF_W) / 4 + H + (E2S + END_LAG) * s
def a2(s, margin, miss):   # padded chain: kernel n+1 is queued behind kernel n and a pad kernel; a sequence check re-launches on a miss
    return LF_W / 4 + H + (margin + QGAP) * s + miss * (LF_W + E2S)
def f():
    return 4.7

print('per join, us (GPU rate share s = 0.34 is R84 A2 (8.60 of 25.21 GB/s, *device*); 0.50 is a bus-bound GPU)')
rows = []
for s in (0.34, 0.50):
    rows += [('A0 R76 form, warm', s, a0(s, False)), ('A0 R76 form, cold launch', s, a0(s, True)),
             ('A1 lead-only stall, warm', s, a1(s, False)), ('A1 lead-only stall, cold launch', s, a1(s, True)),
             ('A2 padded chain, margin 30 us, miss 1 %', s, a2(s, 30, 0.01)), ('A2 padded chain, margin 60 us, miss 1 %', s, a2(s, 60, 0.01)),
             ('A2 padded chain, margin 60 us, miss 10 %', s, a2(s, 60, 0.10)), ('F (modelled, never completed on the phone)', s, f())]
for n, s, v in rows: print('  s=%.2f  %-46s %6.1f' % (s, n, v))

print('\nper layer (us) and per token (ms) by joins per layer; then tok/s on Z5 at the measured kg (with F: %s), F swapped for the arrangement' % (' / '.join('%.2f' % x for x in Z5_F)))
print('  arrangement | joins/layer | us per layer | ms per token Yi/Llama-2/DeepSeek | ms above F | tok/s without F')
def tok(per_join_fn, jl, cold_per_layer=0, per_token=0.0):
    out = []
    for L in LAYERS:
        out.append((L * (jl * per_join_fn(False) + cold_per_layer * (per_join_fn(True) - per_join_fn(False))) + per_token * 1e3) / 1e3)
    return out
for s in (0.34, 0.50):
    print('  -- s = %.2f' % s)
    Fm = [L * 4 * f() / 1e3 + 0.3 for L in LAYERS]
    table = [('F, 4 joins', 4, Fm, None)]
    for jl in (4, 3, 2):
        table.append(('A0 warm, `o` cold', jl, tok(lambda c: a0(s, c), jl, 1), None))
        table.append(('A0 all warm', jl, tok(lambda c: a0(s, c), jl, 0), None))
        table.append(('A1 all warm', jl, tok(lambda c: a1(s, c), jl, 0), None))
        table.append(('A2 margin 30, miss 1 %, first join of a token cold', jl, [x + (a1(s, True) - a2(s, 30, 0.01)) / 1e3 for x in tok(lambda c: a2(s, 30, 0.01), jl)], None))
        table.append(('A2 margin 60, miss 10 %', jl, [x + (a1(s, True) - a2(s, 60, 0.10)) / 1e3 for x in tok(lambda c: a2(s, 60, 0.10), jl)], None))
    for n, jl, ms, _ in table:
        d = [a - b for a, b in zip(ms, Fm)]
        # fewer joins per layer need a column kernel on the GPU; the tok/s column only swaps the join term, it does not re-price the kernel
        tps = [1000 / (1000 / z + x) for z, x in zip(Z5_F, d)]
        print('  %-52s | %d | %6.0f | %5.2f / %5.2f / %5.2f | %5.2f / %5.2f / %5.2f | %5.2f / %5.2f / %5.2f' % (n, jl, ms[1] * 1e3 / 32, *ms, *d, *tps))

print('\nself-check: A0 warm at s = 0.5 equals memo-19\'s warm stage overhead with the GPU last (34 + 13.3 + 111 x 0.5 + 50):', round(a0(0.5, False), 1))
assert abs(a0(0.5, False) - (34.3 + 13.3 + 55.5 + 50)) < 1e-9
