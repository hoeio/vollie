#!/usr/bin/env python3
"""R93, descriptive only: what the process does beside the pool's four threads, lane runs against today's (medians per subject and arm).
process CPU and switches: getrusage from the first streamed chunk to the end; pool: c2-sched over the whole decode, so the difference is rough.
Also: threads named DartWorker that are not the pool's and live through 10 runs or more (a driver thread that kept its maker's name would).
usage: lead_threads.py <vollie-research-r59-*.json>"""
import collections, json, re, statistics as st, sys
d = json.load(open(sys.argv[1])); agg, seen, pool = {}, collections.Counter(), set()
for r in d['runs']:
    for w in r.get('workers_after') or []: seen[w[0]] += 1
    l = next((l for l in r.get('c2') or [] if l.startswith('c2-pool')), ''); pool |= {int(x) for x in re.findall(r'w\d=(\d+):', l)}
    if r['phase'] != 'on': continue
    l = next(l for l in r['c2'] if l.startswith('c2-sched') and 'phase=decode' in l)
    w = [list(map(int, x.split(':'))) for x in re.findall(r'w\d=(\S+)', l)]; us = sum(int(re.search(r'us/token=(\d+)', x)[1]) for x in r['prof'] if 'us/token' in x)
    q = {k: b - a for k, a, b in zip(r['ru']['fields'], r['ru']['first'], r['ru']['end'])}; win = (r['duration_ms'] - r['first_chunk_ms']) * 1e3
    agg.setdefault((r['model'], r['arm']), []).append((q['cpu_us'] / win, sum(x[0] for x in w) / us, q['cpu_us'] / win - sum(x[0] for x in w) / us, q['nvcsw'] / win * 1e6, q['nivcsw'] / win * 1e6, sum(x[3] for x in w) / us * 1e6, w[0][1] / us))
print('model arm | process, cores | pool, cores | difference | process: voluntary switches/s | involuntary/s | pool: involuntary/s | w0 waits, share of time')
for k, v in agg.items(): print(*k, *('%.3f' % st.median(x[i] for x in v) if i in (0, 1, 2, 6) else '%.0f' % st.median(x[i] for x in v) for i in range(7)), sep=' | ')
print('not the pool, in 10 runs or more:', {t: n for t, n in seen.items() if n >= 10 and t not in pool} or 'none')
