#!/usr/bin/env python3
"""memo-23 (Bonnie): what the token-time spread in R81's base arm is made of. *device* data, read on the host; no run.
Run from the repository root: python3 -I -B campaigns/03-dense15-5pct/reports/memo-23-work/bonnie_spread23.py
Uses the parser's own token reader (tools/c3_decode_parse.py, toks81). Tokens 2 to 32 of each valid base run.
A token is "slow" when it is more than 1.10 x its run's median."""
import json, statistics as S, importlib.util
sp = importlib.util.spec_from_file_location('p', 'tools/c3_decode_parse.py'); P = importlib.util.module_from_spec(sp); sp.loader.exec_module(P)
d = json.load(open('reports/device/vollie-research-r45-2026-12-08T1445.json'))
runs = [r for r in d['runs'] if r.get('arm') == 'base' and r.get('phase') != 'warmup' and r.get('decode_tps')]
assert len(runs) == 18, len(runs)
print('thp field: %r   kernel %s' % (d.get('thp'), d.get('kernel_release')))
tot = {}
for r in runs:
    t = [x for x in P.toks81(r) if 2 <= x['tok'] <= 32]
    med = S.median(x['us'] for x in t)
    slow = [x for x in t if x['us'] > 1.10 * med]
    fast = [x for x in t if x['us'] <= 1.10 * med]
    runs_of = sum(1 for j, x in enumerate(slow) if j == 0 or x['tok'] != slow[j - 1]['tok'] + 1)       # clusters of consecutive slow tokens
    a = tot.setdefault(r['model'], dict(n=0, slow=0, clusters=0, excess=0.0, mm=0.0, flt_slow=0, flt_fast=0, nfast=0, flt_tok_slow=0, runs_with=0))
    a['n'] += len(t); a['slow'] += len(slow); a['clusters'] += runs_of; a['runs_with'] += bool(slow)
    a['excess'] += sum(x['us'] - med for x in slow) / 1e3
    a['mm'] += sum(x['mm'] - S.median(y['mm'] for y in t) for x in slow) / 1e3
    a['flt_slow'] += sum(x['majflt'] for x in slow); a['flt_fast'] += sum(x['majflt'] for x in fast); a['nfast'] += len(fast)
    a['flt_tok_slow'] += sum(1 for x in slow if x['majflt'] > 0)
print('model       tokens slow clusters runs_with_slow | excess of slow tokens, ms per metric token (/32 per run) | share in MUL_MAT | majflt per slow / per other token | slow tokens with a major fault')
for m, a in tot.items():
    nr = a['n'] / 31
    print('%-11s %5d %4d %5d %8d/6 | %6.2f | %4.2f | %6.1f / %4.1f | %d of %d' % (m, a['n'], a['slow'], a['clusters'], a['runs_with'],
          a['excess'] / nr / 32, a['mm'] / a['excess'] if a['excess'] else 0, a['flt_slow'] / max(1, a['slow']), a['flt_fast'] / a['nfast'], a['flt_tok_slow'], a['slow']))

# price of one major fault: slope of token time on the token's major faults, inside runs (run medians removed), not-slow tokens only
print('\nmodel       majflt per token (mean, tokens 2-32) | ms per major fault (least squares, within run, not-slow tokens) | ms per token that implies')
for m in tot:
    xs, ys, allf, n = [], [], 0, 0
    for r in runs:
        if r['model'] != m: continue
        t = [x for x in P.toks81(r) if 2 <= x['tok'] <= 32]
        med = S.median(x['us'] for x in t); allf += sum(x['majflt'] for x in t); n += len(t)
        ok = [x for x in t if x['us'] <= 1.10 * med]
        mf, mu = S.mean(x['majflt'] for x in ok), S.mean(x['us'] for x in ok)
        xs += [x['majflt'] - mf for x in ok]; ys += [(x['us'] - mu) / 1e3 for x in ok]
    slope = sum(a * b for a, b in zip(xs, ys)) / sum(a * a for a in xs)
    print('%-11s %5.1f | %6.3f | %5.2f' % (m, allf / n, slope, slope * allf / n))
