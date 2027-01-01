#!/usr/bin/env python3
"""R93, descriptive only: what the main thread (w0, pinned to core 4) loses to the run queue, against misses and token time.
c2-sched fields: us on the CPU : us waiting in the run queue : voluntary : involuntary switches (patch 0010).
usage: lead_wait.py <r57 report (R90)> <r59 report (R93)>"""
import json, re, statistics as st, sys
med = st.median
rows = []
for f in sys.argv[1:]:
    d = json.load(open(f))
    for r in d['runs']:
        t = re.search(r'_(r9[03])_([TFG])\.\d+$', r['run_tag'])
        if not t: continue
        l = next(l for l in r['c2'] if l.startswith('c2-sched') and 'phase=decode' in l)
        w0 = list(map(int, re.search(r'w0=(\S+)', l)[1].split(':')))
        tk = [(int(m[1]) / 1e3, int(m[2])) for m in (re.search(r'us/token=(\d+).*? mhz=(\d+)/', x) for x in r['prof']) if m]
        c = ' '.join(r['c2']); ms = re.search(r' misses=(\d+)', c); g = re.search(r'gpu_mhz_mean=(\d+)', c)
        rows.append(dict(round=t[1], m=r['model'], a=t[2], ms=med(x[0] for x in tk[1:]), mhz=med(x[1] for x in tk), q=w0[1] / 32e3, inv=w0[3], miss=int(ms[1]) if ms else None, gpu=int(g[1]) if g else None,
                         swap=int(re.search(r'swapfree=(\d+)', r['mem_before'])[1])))
print('A78 at 1,555 MHz, GPU at most 500 MHz; medians of runs: n | ms/token 2-32 | w0 queue wait ms/token | w0 pushed off the core, times per run | misses | free swap MB before')
ok = [x for x in rows if x['mhz'] == 1555 and (x['a'] == 'T' or x['gpu'] <= 500)]
for m in ('yi15-6b', 'llama2-7b', 'deepseek7b'):
    for rd in ('r90', 'r93'):
        for a in 'TFG':
            v = [x for x in ok if (x['m'], x['round'], x['a']) == (m, rd, a)]
            if v: print(m, rd, a, len(v), *('%.1f' % med(x[k] for x in v) for k in ('ms', 'q', 'inv')), '-' if a == 'T' else '%.0f' % med(x['miss'] for x in v), '%.0f' % med(x['swap'] for x in v), sep=' | ')
print('\nF runs of both rounds in that state: line ms = a + b x; r, n')
for m in ('llama2-7b', 'deepseek7b'):
    v = [x for x in ok if x['m'] == m and x['a'] == 'F']
    for k, s in (('q', 1), ('miss', 32)):
        X, Y = [x[k] / s for x in v], [x['ms'] for x in v]
        mx, my = st.mean(X), st.mean(Y)
        sxy, sxx, syy = (sum((x - p) * (y - q) for x, y, p, q in zip(A, B, [ma] * len(A), [mb] * len(A))) for A, B, ma, mb in ((X, Y, mx, my), (X, X, mx, mx), (Y, Y, my, my)))
        b = sxy / sxx; a = my - b * mx
        print(m, 'queue wait ms/token' if k == 'q' else 'misses per token', 'a %.1f b %.2f r %.2f n %d' % (a, b, sxy / (sxx * syy) ** .5, len(v)))
