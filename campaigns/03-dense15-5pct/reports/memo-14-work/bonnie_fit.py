#!/usr/bin/env python3 -I
"""Fits for memo-14 (Bonnie). Inputs: the two R73 device JSONs (kit r40). Every output is *estimated* from *device* inputs.
Usage: python3 -I bonnie_fit.py"""
import json, os, re, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
from bonnie_runs import rows, FILES, D

def ols(x, y):  # y = a + b x ; returns a, b, r, n
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x); sxy = sum((u - mx) * (v - my) for u, v in zip(x, y)); syy = sum((v - my) ** 2 for v in y)
    b = sxy / sxx if sxx else 0.0
    return my - b * mx, b, (sxy / (sxx * syy) ** .5 if sxx and syy else 0.0), n

assert abs(ols([0, 1, 2], [1, 3, 5])[1] - 2) < 1e-9 and abs(ols([0, 1, 2], [1, 3, 5])[0] - 1) < 1e-9

R = list(rows())
G = [r for r in R if r['gated']]
M = ['yi15-6b', 'llama2-7b', 'deepseek7b']
med = lambda v: round(st.median(v), 1) if v else None

print('## 1. per-token fit, profiled runs: us = a + b*majflt (tok_fields_c1: us idx 2, majflt idx 5)')
TOK = {}
for sess, fn in FILES.items():
    d = json.load(open(os.path.join(D, fn)))
    for r in d['runs']:
        if r['tok']:
            us = [t[2] for t in r['tok']]; mj = [t[5] for t in r['tok']]; mhz = [t[7] for t in r['tok']]
            a, b, rr, n = ols(mj, us)
            clean = sorted(u for u, m in zip(us, mj) if m <= 2)
            TOK[(sess, r['model'])] = st.median(us)
            print(f"{sess} {r['model']:11s} n={n} med_us={st.median(us):.0f} clean(maj<=2) n={len(clean)} med={st.median(clean) if clean else 0:.0f} "
                  f"sum_maj={sum(mj)} a={a:.0f} b={b:.1f} us/fault r={rr:.2f} mhz4 med={st.median(mhz)} sum_us={sum(us)/1e3:.0f}ms decode_ms={r['decode_ms']:.0f}")

print('\n## 2. per-run fit, gated runs: decode_ms = a + b*dec_read_mb ; and = a + b*dec_maj')
for sess in FILES:
    for m in M:
        g = [r for r in G if r['sess'] == sess and r['model'] == m and r['decode_ms'] < 100000]
        a, b, rr, n = ols([r['dec_read_mb'] for r in g], [r['decode_ms'] for r in g])
        a2, b2, r2, _ = ols([r['dec_maj'] for r in g], [r['decode_ms'] for r in g])
        print(f"{sess} {m:11s} n={n} a={a:.0f} ms ({32000/a:.2f} tok/s at 0 read; {a/32:.0f} ms/tok) b={b:.2f} ms/MB ({1000/b:.0f} MB/s) r={rr:.3f} | maj: a={a2:.0f} b={b2*1000:.0f} us/fault r={r2:.3f} "
              f"| KB/fault med={med([r['dec_read_mb']*1024/max(1,r['dec_maj']) for r in g])}")

print('\n## 3. medians per subject and session (gated runs, n=11: 10 claim + 1 profiled)')
print('sess model tps decode_ms dec_read dec_maj pf_read ttft wait_lost res_b short_first(want-fi_f) av_b sf_b sf_f ca_a')
for sess in FILES:
    for m in M:
        g = [r for r in G if r['sess'] == sess and r['model'] == m]
        f = lambda k: med([r[k] for r in g])
        print(sess, m, f('tps'), f('decode_ms'), f('dec_read_mb'), f('dec_maj'), f('pf_read_mb'), f('ttft_ms'), f('wait_lost'), f('res_b'),
              med([r['want'] - r['fi_f'] for r in g]), f('av_b'), f('sf_b'), f('sf_f'), f('ca_a'))

print('\n## 4. what predicts the decode read? r of dec_read_mb with: wait_lost, want-res_b, want-fi_f, pf_read, sf_f, av_b')
for sess in FILES:
    for m in M:
        g = [r for r in G if r['sess'] == sess and r['model'] == m and r['decode_ms'] < 100000]
        y = [r['dec_read_mb'] for r in g]
        c = lambda xs: round(ols(xs, y)[2], 2)
        print(sess, m, 'lost', c([r['wait_lost'] for r in g]), 'start_short', c([r['want'] - r['res_b'] for r in g]),
              'first_short', c([r['want'] - r['fi_f'] for r in g]), 'pf_read', c([r['pf_read_mb'] for r in g]),
              'sf_f', c([r['sf_f'] for r in g]), 'av_b', c([r['av_b'] for r in g]), 'cap_a_1555', sum(r['cap_a'].startswith('1555') for r in g))
print('prefill re-read vs start shortfall (pf_read_mb - (want-res_b)), median per cell = pages read twice in the prefill:')
for sess in FILES:
    print(sess, {m[:2]: med([r['pf_read_mb'] - (r['want'] - r['res_b']) for r in G if r['sess'] == sess and r['model'] == m]) for m in M})

print('\n## 5. the wait: previous run end -> this run start (gated runs whose predecessor is the same model)')
print('sess model n  d_model_cache(before hold: lost)  d_cached  other_file_growth(lost_net-d_cached)  d_avail  d_swapfree  d_zram_orig  mapped_loss(fi_a_prev-fi_b)')
for sess in FILES:
    for m in M:
        rs = [r for r in R if r['sess'] == sess and r['model'] == m]
        out = []
        for p, r in zip(rs, rs[1:]):
            if not r['gated']: continue
            lost_net = p['res_a'] - r['res_b']  # after the hold
            out.append((r['wait_lost'], p['ca_a'] - r['ca_b'], lost_net - (p['ca_a'] - r['ca_b']), p['av_a'] - r['av_b'], r['sf_b'] - p['sf_a'],
                        r['zr_orig_b'] - p['zr_orig_a'], p['fi_a'] - r['fi_b'], lost_net))
        print(sess, m, len(out), *[med([o[i] for o in out]) for i in range(7)], 'lost_net', med([o[7] for o in out]))

print('\n## 6. hold: MB read per advise call vs MB advised per call (per pass)')
pts = []
for sess, fn in FILES.items():
    d = json.load(open(os.path.join(D, fn)))
    for r in d['runs']:
        for p in (r.get('hold_stats') or {}).get('per_pass', []):
            if p['calls']:
                pts.append((p['advised_mb'] * 1024 / p['calls'], p['inblock_mb'] * 1024 / p['calls']))
for lo, hi in [(0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 1 << 30)]:
    b = [y for x, y in pts if lo <= x < hi]
    if b: print(f"advised {lo}-{hi} KB/call: n={len(b)} read KB/call median={st.median(b):.0f} max={max(b):.0f}")
print('all passes: max read KB/call =', round(max(y for _, y in pts)), 'n =', len(pts))
hs = [(r['hold_back'], r['hold_stop'], r['hold_ms'], r['want']) for r in G]
print('hold stop reasons:', {k: sum(1 for h in hs if h[1] == k) for k in set(h[1] for h in hs)}, 'final_ms med', med([h[2] for h in hs]),
      'back/want med', round(st.median(h[0] / h[3] for h in hs), 2))

print('\n## 7. gate: heat series per gated wait')
for sess, fn in FILES.items():
    d = json.load(open(os.path.join(D, fn)))
    ws = [r['heat_series'] for r in d['runs'] if r.get('heat_series') and r.get('gate_rule') == 'r16']
    at = lambda s, t: min(s, key=lambda h: abs(h[0] - t))[1]
    for t in (0, 15000, 30000, 45000, 60000, 90000):
        v = sorted(at(s, t) for s in ws); print(sess, f't={t//1000:2d}s n={len(v)} min={v[0]:.3f} med={st.median(v):.3f} max={v[-1]:.3f}')
    mins = sorted(min(h[1] for h in s) for s in ws)
    print(sess, 'min of wait: min/med/max', mins[0], st.median(mins), mins[-1], '| waits with any poll <', {x: sum(m < x for m in mins) for x in (0.65, 0.70, 0.75, 0.80, 0.85)})
    for T in (30000, 45000, 60000):
        for x in (0.75, 0.80, 0.85, 0.90):
            ok = sum(any(h[1] < x for h in s if h[0] <= T + 500) for s in ws)
            print(f"   gate '<{x} within {T//1000}s': {ok}/{len(ws)}", end='')
        print()
    # plateau: first time the series is within 0.02 of its final minimum
    tp = sorted(next(h[0] for h in s if h[1] <= min(x[1] for x in s) + 0.03) for s in ws)
    print(sess, 'time to within 0.03 of the wait minimum: med', st.median(tp), 'p90', tp[int(.9 * len(tp))])
    cb = {}
    for r in d['runs']:
        if r.get('gate_rule') == 'r16': cb[r['cap_before'][4:]] = cb.get(r['cap_before'][4:], 0) + 1
    print(sess, 'cap_before at gate end:', cb, '| idle baseline:', [s[1] for s in d['idle_baseline']['samples']])
    # heat at gate vs cap
    for r in d['runs']:
        pass
print('heat at gate by cap_before (both sessions):')
by = {}
for r in G: by.setdefault(r['cap_b'], []).append(r['heat'])
for k, v in by.items(): print('  ', k, len(v), min(v), med(v), max(v))

print('\n## 8. clock cap inside the decode window (clk_1hz max4, rows with ttft <= ms <= ttft+decode), gated runs')
for sess, fn in FILES.items():
    d = json.load(open(os.path.join(D, fn)))
    for m in M:
        cls = {}; mins = []
        for r in d['runs']:
            if r['model'] != m or r.get('gate_rule') != 'r16': continue
            w = [c[5] for c in r['clk_1hz'] if r['ttft_ms'] <= c[0] <= r['ttft_ms'] + r['decode_ms']] or [r['clk_1hz'][-1][5]]
            mins.append(min(w))
            for v in w: cls[v] = cls.get(v, 0) + 1
        tot = sum(cls.values())
        print(sess, m, 'share of decode seconds by cap:', {k: round(v / tot, 2) for k, v in sorted(cls.items())}, '| runs with min cap >=1555:', sum(x >= 1555 for x in mins), '/', len(mins),
              '| runs whose whole decode is at 1555:', sum(x == 1555 for x in mins))

print('\n## 9. loss inside the wait: lost MB at the 45 s pass and at the 90 s pass (hold per_pass), and previous-run-end heat')
for sess, fn in FILES.items():
    d = json.load(open(os.path.join(D, fn)))
    for m in M:
        a = []; b = []
        for r in d['runs']:
            pp = (r.get('hold_stats') or {}).get('per_pass') or []
            if r['model'] == m and len(pp) >= 2: a.append(pp[0]['lost_mb']); b.append(pp[1]['lost_mb'])
        print(sess, m, 'n', len(a), 'lost@45s med', med(a), f'({min(a)}-{max(a)})', 'lost@90s med', med(b), f'({min(b)}-{max(b)})', 'ratio med', round(st.median(x / y for x, y in zip(a, b)), 2),
              'MB/s first 45 s med', round(st.median(a) / 45, 1))
    print(sess, 'wait_end:', {k: sum(1 for r in d['runs'] if r.get('wait_end') == k) for k in set(r.get('wait_end') for r in d['runs'])},
          'thermal status before run:', sorted(set((r.get('power') or {}).get('status') for r in d['runs'])))

print('\n## 10. runs without a wait (second warm-up, 100 % resident at start): the transient is there without a wait')
for r in R:
    if r['phase'] == 'warmup' and r['rep'] == 1:
        print(r['sess'], r['model'], 'res_b', r['res_b'], 'want', r['want'], 'pf_read', r['pf_read_mb'], 'dec_read', r['dec_read_mb'], 'tps', r['tps'], 'anon_b', r['an_b'], 'sf_b', r['sf_b'], 'heat', r['heat'])

print('\n## 11. app anon (RssAnon MB from the mem strings) before -> after the run, and zram')
for sess in FILES:
    for m in M:
        g = [r for r in G if r['sess'] == sess and r['model'] == m]
        print(sess, m, 'anon before med', med([r['an_b'] for r in g]), 'zram orig MB before med', med([r['zr_orig_b'] for r in g]), 'after', med([r['zr_orig_a'] for r in g]),
              'zram used MB', med([r['zr_used_b'] for r in g]), med([r['zr_used_a'] for r in g]))

print('\n## 12. transient size: decode_ms - 32 x clean token (profiled median of the session), gated claim runs')
for sess in FILES:
    for m in M:
        g = [r for r in G if r['sess'] == sess and r['model'] == m and r['phase'] == 'on']
        t = TOK[(sess, m)] / 1000
        tr = [r['decode_ms'] - 32 * t for r in g]
        print(sess, m, f'clean token {t:.0f} ms ({1000/t:.2f} tok/s); run median {st.median(r["tps"] for r in g):.2f} tok/s; transient ms med {st.median(tr):.0f} ({min(tr):.0f} to {max(tr):.0f}); '
              f'share of decode time med {st.median(x / r["decode_ms"] for x, r in zip(tr, g)):.2f}')

print('\n## 13. decode read against the shortfall at run start (want - res_b), gated runs, both sessions pooled per subject')
for m in M:
    g = [r for r in G if r['model'] == m and r['decode_ms'] < 100000]
    a, b, rr, n = ols([r['want'] - r['res_b'] for r in g], [r['dec_read_mb'] for r in g])
    lo = [r for r in g if r['want'] - r['res_b'] <= 1300]; hi = [r for r in g if r['want'] - r['res_b'] > 1300]
    print(m, f'n={n} dec_read = {a:.0f} + {b:.2f} x start_short, r={rr:.2f} | start_short<=1300 MB: n={len(lo)} tps med {med([r["tps"] for r in lo])} dec_read med {med([r["dec_read_mb"] for r in lo])}'
          f' | >1300: n={len(hi)} tps med {med([r["tps"] for r in hi])} dec_read med {med([r["dec_read_mb"] for r in hi])}')

print('\n## 14. lever prices (*estimated*): tok/s = 32000 / (32 x clean + (1 - f) x transient); f = share of the transient removed (judgement bands, memo section 3)')
LEV = [  # name, (f_lo, f_hi) per subject Yi / Llama-2 / DeepSeek
    ('L1 touch in the wait', [(0.7, 1.0), (0.3, 0.9), (0.0, 0.5)]),
    ('L2 settle passes before token 1', [(0.6, 0.95)] * 3),
    ('L3 hold with chunked advice', [(0.2, 0.6), (0.1, 0.5), (0.0, 0.2)]),
    ('L4 mlock 64 MiB', [(0.0, 0.02)] * 3),
    ('L5 KV kept, no per-run refault', [(0.0, 0.0), (0.0, 0.5), (0.0, 0.5)]),
    ('L6 rest 45 s instead of 90 s', [(0.2, 0.5), (0.05, 0.25), (0.0, 0.2)]),
    ('L7 layer-ahead read in decode', [(0.0, 0.3)] * 3),
    ('L8 ring-aware eviction', [(0.0, 0.5), (0.3, 0.85), (0.3, 0.85)]),
    ('L10 whole-model anon copy (owner)', [(0.9, 1.0)] * 3),
]
for sess in FILES:
    base = []
    for m in M:
        g = [r for r in G if r['sess'] == sess and r['model'] == m and r['phase'] == 'on']
        t = TOK[(sess, m)] / 1000
        base.append((t, st.median(r['decode_ms'] - 32 * t for r in g)))
    print(sess, 'now:', ' / '.join(f'{32000/(32*t+T):.2f}' for t, T in base), '| clean:', ' / '.join(f'{1000/t:.2f}' for t, T in base),
          '| transient ms per token:', ' / '.join(f'{T/32:.0f}' for t, T in base))
    for name, fs in LEV:
        cells = []
        for (t, T), (lo, hi) in zip(base, fs):
            T = max(T, 0)
            cells.append(f'{32000/(32*t+(1-lo)*T):.1f}-{32000/(32*t+(1-hi)*T):.1f} ({-lo*T/32:+.0f}..{-hi*T/32:+.0f} ms)')
        print(f'  {name:34s}', ' / '.join(cells))
