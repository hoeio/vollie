#!/usr/bin/env python3
"""R92 moving share (patch 0044): the control rule of vl_sample / vl_share_set on a simple model of the lane. Everything here is *estimated*.
Usage: python3 -I tom_share_sim.py
GPU time of a product: load-time projection (R90 device lines "plan p4..p7", one product per kind) scaled by the clock, by work-groups of
128 rows, plus 57 us join cost (R88). CPU time: set so that the full share gives R90's lateness at 443 MHz; at 840 MHz it is 0.78 of that
(from out and down, whose lateness R90 measured at both clocks). qkv: the CPU ends last at 443 MHz too (margin assumed 60 us)."""
import random
WG, JOIN, CPU_FAST = 128, 57.0, 0.78
MAX, DEAD = 4, 75            # VOLLIE_C3_LANE_ADAPT_MAX, _ADAPT_DEAD (defaults)
# subject: layers, clock of the projections, kind -> (M, M at the lower limit, all rows, projection us, GPU late at 443 MHz us)
S = {'Yi': (32, 840, {'qkv': (2240, 1728, 5120, 209, -60), 'out': (1856, 1472, 4096, 203, 126.5), 'gu': (10112, 7808, 22016, 833, 149), 'down': (1856, 1472, 4096, 532, 315)}),
     'Llama-2': (32, 491, {'qkv': (5760, 4608, 12288, 823, -60), 'out': (1920, 1536, 4096, 365, 150), 'gu': (10496, 8320, 22016, 1469, 183), 'down': (1920, 1536, 4096, 958, 344)}),
     'DeepSeek': (30, 491, {'qkv': (5376, 4224, 12288, 762, -60), 'out': (1792, 1408, 4096, 364, 143), 'gu': (9856, 7680, 22016, 1370, 20), 'down': (1792, 1408, 4096, 961, 295)})}

def rows(M, lo, st):
    lo = max(WG, -(-lo // WG) * WG); top = (M - 1) // WG * WG
    mx = 0 if top < lo else (top - lo) // WG + 1
    st = max(0, min(st, mx)); return (top - (st - 1) * WG if st else M), mx

def times(k, st, mhz, f0):
    M, lo, n, proj, late = k; Mr, _ = rows(M, lo, st)
    wg = lambda r: -(-r // WG)
    g = lambda f, r: JOIN + proj * f0 / f * wg(r) / wg(M)
    c443 = g(443, M) - late
    return g(mhz, Mr), c443 * (1 if mhz < 600 else CPU_FAST) * (n - Mr) / (n - M), Mr

def run(clock, k, f0, layers, known, rnd, ntok=31, adapt=True):
    st, steps, wait = 0, [], []
    for t in range(ntok):
        x = u = m = 0; w = 0
        for _ in range(layers):
            g, c, Mr = times(k, st, clock(t), f0)
            g *= rnd.gauss(1, .04); c *= rnd.gauss(1, .06)
            if rnd.random() < .01: c += 4000                     # a descheduled thread or a stall (R90: some qkv joins 3 to 4 ms late)
            late = g - c; w += min(max(g, c), 3000); mx = MAX / 2
            e = WG * (g / Mr + c / (k[2] - Mr))
            if late > 0 or known: x += max(-mx, min(mx, late / e)); m += 1
            else: u += 1
        steps.append(st); wait.append(w / 1e3)
        if not adapt: continue
        if u > 3 * m: st -= 1
        elif m:
            x = x / m * (m - u) / (m + u)
            if abs(x) * 100 >= DEAD: st += max(-(MAX // 2), min(MAX // 2, int(abs(x) + .5) * (1 if x > 0 else -1)))
        st = max(0, min(st, rows(k[0], k[1], 0)[1]))
    return steps, wait

if __name__ == '__main__':
    clocks = {'443': lambda t: 443, '840': lambda t: 840, '443>840@11': lambda t: 443 if t < 11 else 840, '840>443@11': lambda t: 840 if t < 11 else 443}
    worst = 0
    for known in (True, False):
        print(f'\n== CPU lateness {"read" if known else "NOT readable (count rule)"}: steps cut (of 128 rows) at decode token 1.. ; ms per token in the four products (the later engine of each, stalls cut at 3 ms), fixed > moving, last 10 tokens')
        for s, (L, f0, ks) in S.items():
            for cn, cf in clocks.items():
                tot0 = tot1 = 0
                for kn, k in ks.items():
                    rnd = random.Random(1); st, w1 = run(cf, k, f0, L, known, rnd)
                    rnd = random.Random(1); _, w0 = run(cf, k, f0, L, known, rnd, adapt=False)
                    tot0 += sum(w0[-10:]) / 10; tot1 += sum(w1[-10:]) / 10
                    seg = [st[7:11], st[-10:]] if '>' in cn else [st[-20:]]
                    osc = max(max(x) - min(x) for x in seg); worst = max(worst, osc)
                    lastseg = st[11:] if '>' in cn else st
                    settle = next(i for i in range(len(lastseg)) if all(abs(v - lastseg[-1]) <= 1 for v in lastseg[i:]))
                    print(f'{s:9} {cn:11} {kn:5} max {rows(k[0], k[1], 0)[1]:2} settled after {settle} swing {osc}  ' + ' '.join(map(str, st)))
                print(f'{s:9} {cn:11} all   {tot0:5.1f} > {tot1:5.1f} ms per token, {tot0 - tot1:4.1f} saved')
    print('\nlargest swing after settling:', worst, 'step(s)')
    assert worst <= 1
