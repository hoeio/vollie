#!/usr/bin/env python3
"""R89 part 2, *device*: where F's time goes, from the per-token profile lines. usage: lead_r89_tokens.py <research-r56 json>"""
import json, re, statistics as st, sys
p = json.load(open(sys.argv[1]))
med = lambda v: st.median(v) if v else float('nan')
print('per run: tok 1 ms | sum over tok 2+ ms | median tok 2+ | clean = tok 2+ without major faults: n, median | median MHz A78/X1 | gate, up, down, head ms (median tok 2+) | GPU MHz not recorded')
agg = {}
for r in p['runs']:
    if '_r89_' not in r['id'] or 'primer' in r['id']: continue
    T = []
    for l in r['prof']:
        m = re.search(r'tok=(\d+) us/token=(\d+) head=(\d+).*?majflt=(\d+).*?mhz=(\d+)/(\d+).*?MUL_MAT \d+:(\d+)\+(\d+).*?gate \d+:(\d+)\+(\d+) up \d+:(\d+)\+(\d+) down \d+:(\d+)\+(\d+)', l)
        if m: T.append([int(x) for x in m.groups()])
    if not T: print(r['id'], 'no profile'); continue
    a = [t for t in T if t[0] >= 2]; c = [t for t in a if t[3] == 0]
    f = lambda i, v=a: med([t[i] for t in v]) / 1000
    m, arm = r['id'].split('_r89_')
    print('%-16s %d tps %.2f | %6.0f | %5.0f | %5.1f | %2d %5.1f | %4d/%4d | %4.1f %4.1f %4.1f %4.1f | majflt tok1 %d, tok2+ %d | slowest %s' % (r['id'], r.get('rep', 0), r['decode_tps'], T[0][1] / 1000,
          sum(t[1] for t in a) / 1000, f(1), len(c), f(1, c) if c else float('nan'), med([t[4] for t in a]), med([t[5] for t in a]), f(8), f(10), f(12), f(2), T[0][3], sum(t[3] for t in a),
          ' '.join('%d:%.0f' % (t[0], t[1] / 1000) for t in sorted(a, key=lambda t: -t[1])[:4])))
    agg.setdefault((m, arm), []).append((f(1), min(t[1] for t in a) / 1000))
for (m, arm), v in agg.items(): print('%-12s %s median of run medians %.1f ms/token = %.2f tok/s; best run median %.1f' % (m, arm, med([x[0] for x in v]), 1000 / med([x[0] for x in v]), min(x[0] for x in v)))

# median ms/token (tok 2+) against misses per token, F runs, least squares per subject and end clock; intercept = no misses (*estimated*)
print('\nmiss cost: ms/token = a + b * misses per token, F runs that decoded at 1555 MHz (all graphs / 32 tokens)')
for m in ('yi15-6b', 'llama2-7b', 'deepseek7b'):
    xy, ref = [], {'T': [], 'J': []}
    for r in p['runs']:
        g = re.match(m + r'_r89_([TFJ])$', r['id'])
        if not g: continue
        pr = [(int(a), int(b), int(c)) for l in r['prof'] for a, b, c in re.findall(r'tok=(\d+) us/token=(\d+).*?mhz=(\d+)/', l)][1:]
        ms, mhz = med([b for _, b, _ in pr]) / 1000, med([c for _, _, c in pr])
        if g[1] != 'F': ref[g[1]].append('%.1f@%d' % (ms, mhz)); continue
        l = [x for x in r['c2'] if 'vollie lane run=' in x][0]
        if mhz == 1555: xy.append((int(re.search(r'misses=(\d+)', l)[1]) / 32, ms))
    n = len(xy); mx = sum(x for x, _ in xy) / n; my = sum(y for _, y in xy) / n
    b = sum((x - mx) * (y - my) for x, y in xy) / sum((x - mx) ** 2 for x, _ in xy)
    print('%-11s n=%d a=%.1f ms b=%.1f ms/miss points=%s | T %s | J %s' % (m, n, my - b * mx, b, ' '.join('%.1f:%.0f' % q for q in xy), ' '.join(ref['T']), ' '.join(ref['J'])))
