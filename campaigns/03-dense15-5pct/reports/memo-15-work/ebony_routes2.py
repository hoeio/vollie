#!/usr/bin/env python3
"""memo-15 (Ebony): prices on Bonnie's re-based model (bonnie-rebase.md section 2). Every output is *estimated*.
body(f) = max(B, K/f) + A*min(B, K/f). A lever cuts body bytes by sb and body arithmetic by sk (shares of the body):
  at the 1,555 cap (compute side):  d = -(sk*Kc + A*sb*B);   uncapped (bus side):  d = -(sb*B + A*sk*Ku)."""
A = 0.32
B  = (104.0, 121.7, 114.4)            # body bytes / 29.9 GB/s, ms (Bonnie; memo-13)
Kc = (122.5, 143.2, 136.1)            # K / 1,555 MHz, ms (Bonnie section 2)
FU = (3 * 2419 + 2841) / 4            # uncapped mean clock, MHz
Ku = tuple(k * 1555 / FU for k in Kc)
R73B = tuple(1000 / x for x in (6.239, 4.666, 4.748))   # R73b claim medians (*device*): 160.3 / 214.3 / 210.6 ms, mostly at the 1,555 cap (Yi 1,555 to 1,785)
TOK = {'cap': (185.6, 212.8, 214.3), 'unc': (151.8, 174.6, 174.7)}   # stock run-level token (cap *device*, uncapped *estimated*)
d, ff, L, nkv = 4096, 11008, (32, 32, 30), (4, 32, 32)
def shares(i):                         # shares of the body's weights: q, k (= v), o, one FFN matrix
    q, kv, f = d * d, nkv[i] * 128 * d, d * ff; tot = 2 * q + 2 * kv + 3 * f
    return q / tot, kv / tot, q / tot, f / tot
assert abs(Kc[0] + A * B[0] - 155.9) < 1.0          # Yi's profiled body at the cap (*device*, Bonnie section 1)
def price(sb, sk): return [(-(sk[i] * Kc[i] + A * sb[i] * B[i]), -(sb[i] * B[i] + A * sk[i] * Ku[i])) for i in range(3)]
def show(name, sb, sk, extra=0.0):
    p = price(sb, sk)
    cap, unc = [x[0] + extra for x in p], [x[1] + extra for x in p]
    f = lambda v: ' / '.join(f'{x:+.1f}' for x in v)
    t = lambda v, key: ' / '.join(f'{1000 / (TOK[key][i] + v[i]):.2f}' for i in range(3))
    print(f'{name:58s} cap {f(cap)} ms -> {t(cap, "cap")} tok/s | uncapped {f(unc)} ms -> {t(unc, "unc")}')
    print(f'{"":58s} on R73b: ' + ' / '.join(f'{1000 / (R73B[i] + cap[i]):.2f}' for i in range(3)) + ' tok/s (cap delta)')
S = [shares(i) for i in range(3)]
g = [s[3] for s in S]
print('shares q, k, o, one FFN matrix:', [tuple(round(x, 4) for x in s) for s in S])
# R1 on the stock plain row loop: 30 % of gate rows; arithmetic falls in full, 85 % of the bytes (prefetch overshoot, judgement); 0.5 ms selection
show('R1 on the plain row loop (30 % of gate rows)', [0.85 * 0.3 * x for x in g], [0.3 * x for x in g], 0.5)
show('  the same, skipped rows save no bus bytes', [0, 0, 0], [0.3 * x for x in g], 0.5)
show('  the same, scattered rows cost 1.2 per touched weight', [0.85 * 0.3 * x for x in g], [(1 - 0.7 * 1.2) * x for x in g], 0.5)
# constant heads (closed today): q rows, plus k and v rows on the MHA subjects (Yi: only whole kv groups, taken as none)
for fr in (0.05, 0.10, 0.20):
    s = [fr * (S[i][0] + (2 * S[i][1] if nkv[i] == 32 else 0)) for i in range(3)]
    show(f'constant heads, {fr:.0%} of heads (had it held)', s, s)
# K1 down deeper: keep 0.35 instead of 0.5, bytes (4 + 32 keep) / 36; arithmetic of the dropped columns at K1/plain 1.7
show('down keep 0.50 -> 0.35 (on top of R3)', [x * 32 * 0.15 / 36 for x in g], [x * 0.15 * 1.7 for x in g])
# one whole layer skipped (reference: the contiguous rule of memo-11-bytes)
show('one layer skipped (reference)', [1 / L[i] for i in range(3)], [1 / L[i] for i in range(3)])
# self-speculation by layer skip: 4 drafts at skip 0.45, chain acceptance 0.9, verify 5 positions (extra position 0.7 of a pass)
acc = sum(0.9 ** k for k in range(1, 5)) + 1
show('layer-skip self-draft (acceptance 0.9, closed)', [1 - (4 * 0.55 + 1) / acc] * 3, [1 - (4 * 0.55 + 1 + 4 * 0.7) / acc] * 3)
# input-column rule on q, k, v, gate, up through K1 (keep 0.6 / 0.8 / 0.8, memo-06), K1/plain 1.36 and 2.1
for r in (1.36, 2.1):
    keep = (0.6, 0.8, 0.8); sh = [S[i][0] + 2 * S[i][1] + 2 * S[i][3] for i in range(3)]
    show(f'input columns on five matrices, K1/plain {r}', [sh[i] * 32 * (1 - keep[i]) / 36 for i in range(3)], [sh[i] * (1 - keep[i] * r) for i in range(3)])
