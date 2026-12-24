#!/usr/bin/env python3
"""T48 scorer (lead). Points = 100 * (PPL ratio to stock) differences on the same 40 chunks. Run from the repository root."""
import json, math, glob, os, re, sys
def cells(p):
    out = {}
    if os.path.exists(p):
        for l in open(p):
            if l.startswith('PERCHUNK'):
                j = json.loads(l[9:]); out[j['tag']] = j['nll']
    return out
ppl = lambda a: math.exp(sum(a) / len(a))
STOCK = {('llama2-7b', '512'): 7.4071, ('llama2-7b', '1'): 7.4075, ('deepseek7b', '512'): 8.2231, ('deepseek7b', '1'): 8.2192}  # tom-split.md section 1
# references: k, v dense, run in the same build as the arms (memo-07's u1 logs are another build and differ per chunk)
ref = {k: next(iter(cells(f'lab/c3/t48/{k[0]}-ub{k[1]}-ref.log').values()), None) for k in STOCK}
if None in ref.values(): sys.exit('a -ref cell is missing: do not score')
i = cells('lab/c3/t48/id-llama2.log')
if not i or next(iter(i.values())) != ref[('llama2-7b', '512')][:4]: sys.exit('identity, 4 chunks: DIFFERENT: do not score')
print('identity, 4 chunks: equal')
add = {}
for (m, u), st in STOCK.items():
    r = ref[(m, u)]; print(f'{m} ub {u}: k, v dense {ppl(r):.4f} = {100 * (ppl(r) / st - 1):+.2f} %')
    for a in 'vk':
        c = cells(f'lab/c3/t48/{m}-ub{u}-{a}sparse.log')
        if not c: continue
        n = next(iter(c.values())); assert len(n) == 40
        d = 100 * (ppl(n) - ppl(r)) / st; add[(m, u, a)] = d
        e = [x - y for x, y in zip(n, r)]; mu = sum(e) / 40; se = 100 * math.sqrt(sum((x - mu) ** 2 for x in e) / 39 / 40)
        print(f'   {a} under the rule too: {ppl(n):.4f} = {100 * (ppl(n) / st - 1):+.2f} %, adds {d:+.2f} points (SE about {se:.2f})')
if len(add) == 8:
    ok = [a for a in 'vk' if all(add[(m, u, a)] <= 0.5 for m, u in STOCK)]
    kill = any(all(add[(m, u, a)] > 1.5 for u in ('512', '1') for a in 'vk') for m in ('llama2-7b', 'deepseek7b'))
    print('T48:', f'PASS ({",".join(ok)})' if ok else 'KILL' if kill else 'between')
