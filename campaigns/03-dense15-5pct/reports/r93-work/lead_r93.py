#!/usr/bin/env python3
"""R93, descriptive only (no line is scored here): equal-clock token times from the raw per-token lines, and medians of the lane's counters.
usage: lead_r93.py <vollie-research-r59-*.json>"""
import json, re, statistics as st, sys
med = st.median
d = json.load(open(sys.argv[1]))
on = [r for r in d['runs'] if r['phase'] == 'on']
toks = lambda r: [(int(m[1]) / 1e3, int(m[2]), int(m[3])) for m in (re.search(r'us/token=(\d+).*?majflt=(\d+).*? mhz=(\d+)/', l) for l in r['prof']) if m]
def line(r, head):
    l = next((l for l in r.get('c2') or [] if l.startswith(head)), '')
    return lambda k: float((re.search(r'\b%s=([\d.]+)' % k, l) or [0, 'nan'])[1])
print('tokens 2 to 32 pooled over all runs, median ms by A78 clock (n >= 10)')
for m in d['models']:
    for c in sorted({t[2] for r in on for t in toks(r)}):
        v = {a: [t[0] for r in on if r['model'] == m and r['arm'] == a for t in toks(r)[1:] if t[2] == c] for a in 'TFG'}
        if sum(len(x) >= 10 for x in v.values()) >= 2:
            q = {a: med(x) for a, x in v.items() if len(x) >= 10}
            print(m, c, {a: (round(x, 1), len(v[a])) for a, x in q.items()}, 'T/F %.3f' % (q['T'] / q['F']) if 'T' in q and 'F' in q else '', 'T/G %.3f' % (q['T'] / q['G']) if 'T' in q and 'G' in q else '', 'F/G %.3f' % (q['F'] / q['G']) if 'F' in q and 'G' in q else '')
print('\nmedian of runs: tok/s (best) | token 1 ms | token 1 faults | faults tokens 2-32 | decode GB read | MemAvailable MB before | battery C | CPU wait ms/token | misses per run | CPU pages start, end | ttft ms')
for m in d['models']:
    for a in 'TFG':
        R = [r for r in on if r['model'] == m and r['arm'] == a]
        f = lambda g: med(map(g, R))
        av = lambda r: int(re.search(r'avail=(\d+)', r['mem_before'])[1])
        w = lambda r: line(r, 'vollie lane run=')
        print(m, a, '%.2f (%.2f)' % (f(lambda r: r['decode_tps']), max(r['decode_tps'] for r in R)), '%.0f' % f(lambda r: toks(r)[0][0]), f(lambda r: toks(r)[0][1]), f(lambda r: sum(t[1] for t in toks(r)[1:])),
              '%.2f' % f(lambda r: r['inblock_read_bytes'] / 1e9), f(av), '%.1f' % f(lambda r: r['batt_c_before']), '-' if a == 'T' else '%.1f' % f(lambda r: w(r)('host_wait_us') / 32e3), '-' if a == 'T' else f(lambda r: w(r)('misses')),
              '%.3f %.3f' % (f(lambda r: float(r['cpu_res_start'])), f(lambda r: float(r['cpu_res_end']))), '%.0f' % f(lambda r: r['ttft_ms']), sep=' | ')
print('\nbattery', on[0]['power']['level'], 'to', on[-1]['power']['level'], '%; thermal status seen', sorted({r['power']['status'] for r in d['runs']}), '; battery C', min(r['batt_c_before'] for r in d['runs']), 'to', max(r['batt_c_before'] for r in d['runs']))
T = lambda m, a: {json.dumps(r['text_ids']) for r in on if r['model'] == m and r['arm'] == a}
for m in d['models']:
    print(m, 'distinct outputs', {a: len(T(m, a)) for a in 'TFG'}, 'F = T', T(m, 'F') == T(m, 'T'), 'G = F', T(m, 'G') == T(m, 'F'), 'hash ok', d['models'][m]['sha256_end'] == d['models'][m]['expected_sha256'])
