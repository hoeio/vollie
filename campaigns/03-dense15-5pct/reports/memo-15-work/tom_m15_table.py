#!/usr/bin/env python3
"""memo-15 (Tom): ratio table for E-T30 / T3 / E-T31 / E-T32 from lab/c3/logs/m15. Every value is *host*.
usage: python3 -I tom_m15_table.py <repo root>
Stock references (repack freeze build, same config): -b 512 full and chunk 40 = freeze b512 log, -ub 1 chunk 40 = freeze ub1
log, -ub 32 chunk 40 = E-T25 R-stock-ub32-40 log."""
import re, sys, os
root = sys.argv[1] + '/lab/'
def vals(p):
    try: t = open(p).read()
    except OSError: return None, None
    run = [float(x) for x in re.findall(r'\[\d+\](\d+\.\d+)', t)]
    f = re.search(r'Final estimate: PPL = (\d+\.\d+)', t)
    return run, (float(f.group(1)) if f else None)
def at40(p):
    run, _ = vals(p); return run[39] if run and len(run) >= 40 else None
def full(p): return vals(p)[1]
M = ['yi15-6b', 'llama2-7b', 'deepseek7b']
stock = {m: {'b512': full(f'{root}logs/p/ppl-c3f-{m}-q4_0-b512-wiki.log'), 'b512-40': at40(f'{root}logs/p/ppl-c3f-{m}-q4_0-b512-wiki.log'),
             'ub1-40': at40(f'{root}logs/p/ppl-c3f-{m}-q4_0-ub1-wiki.log'), 'ub32-40': at40(f'{root}c3/logs/et25/{m}-R-stock-ub32-40.log')} for m in M}
L = root + 'c3/logs/m15/'
kill = {'up': 1.035, 'down': 1.05, 'downw': 1.05, 'heads': 1.015}
name = {'up': 'E-T30 R1 alone', 'down': 'T3 R3 alone', 'downw': 'E-T31 weighted down', 'heads': 'E-T32 2 const heads/layer'}
print('| test | subject | setting | stock | test | ratio | kill |')
print('|---|---|---|---|---|---|---|')
R = {}
for t in kill:
    for m in M:
        for s in ('b512', 'b512-40', 'ub1-40', 'ub32-40'):
            v = full(f'{L}{m}-{t}-b512.log') if s == 'b512' else at40(f'{L}{m}-{t}-{s}.log')
            if v is None and s == 'b512-40': v = at40(f'{L}{m}-{t}-b512.log')
            if v is None: continue
            r = v / stock[m][s]; R[t, m, s] = r
            print(f'| {name[t]} | {m} | {s} | {stock[m][s]:.4f} | {v:.4f} | {r:.4f} | {"KILL" if r > kill[t] else "no"} |')
print('\nE-T31 gain over T3 (budget points = 100 x (ratio T3 - ratio weighted)); kill if under 0.2 on two subjects')
for s in ('b512', 'ub1-40', 'ub32-40'):
    g = [(m, 100 * (R[('down', m, s)] - R[('downw', m, s)])) for m in M if ('down', m, s) in R and ('downw', m, s) in R]
    print(s, ' '.join(f'{m} {x:+.2f}' for m, x in g), '-> KILL' if len(g) == 3 and sum(x < 0.2 for _, x in g) >= 2 else '')
# identity: knobs unset must print the same running PPL as stock
def first(p, n): r, _ = vals(p); return r[:n] if r else None
idp = [('id-llama2-b512', f'{root}c3/logs/et25/id-R-stock-b512.log', 4), ('id-llama2-ub32', f'{root}c3/logs/et25/id-R-stock-ub32.log', 4),
       ('id-llama2-ub1', f'{root}c3/logs/et25/id-R-stock-ub1.log', 2), ('id-yi-b512', f'{root}logs/p/ppl-c3f-yi15-6b-q4_0-b512-wiki.log', 4),
       ('id-deepseek-b512', f'{root}logs/p/ppl-c3f-deepseek7b-q4_0-b512-wiki.log', 4),
       ('reg-llama2-ud-ub32', f'{root}c3/logs/et25/llama2-7b-R-ud-ub32-40.log', 4)]
print('\nidentity (0014 build, knobs unset) and 0010 regression (VOLLIE_UD=1, no mode):')
for tag, ref, n in idp:
    a, b = first(f'{L}{tag}.log', n), first(ref, n)
    print(f'{tag}: {a} vs {b} -> {"IDENTICAL" if a and a == b else "DIFFERENT/MISSING"}')
