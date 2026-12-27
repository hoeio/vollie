#!/usr/bin/env python3
"""R90, lead's own reading of the raw JSON, independent of tools/c3_r90_parse.py. Usage: python3 -I lead_r90.py <report.json>"""
import json, sys, re
from statistics import median as med
d = json.load(open(sys.argv[1])); rs = [r for r in d['runs'] if re.search(r'_r90_[TFJ]\.\d+$', r['run_tag'])]
print('build', d['build']); print('power', d['power_start'], d['power_end'], d['session_power'], '| files ok', {m: v.get('sha256_end') == v.get('expected_sha256') for m, v in d['models'].items()})
print('run | tok/s | battery %/C | cap before>after | headroom | tok1 ms | median ms tok 2-32 by A78 MHz | inblock MB decode')
cells = {}
for r in rs:
    t = r['tok']; by = {}
    for x in t[1:]: by.setdefault(x[7], []).append(x[2] / 1e3)
    for k, v in by.items(): cells.setdefault((r['model'], r['arm'], k), []).extend(v)
    print(r['run_tag'], '|', round(r['decode_tps'], 3), '|', r['power']['level'], r['batt_c_before'], '|', r['cap_before'][4:], '>', r['cap_after'][4:], '|', round(r['heat'], 3), '|', round(t[0][2] / 1e3), '|', ', '.join(f'{k}: {med(v):.0f} (n{len(v)})' for k, v in sorted(by.items())), '| plugged', r['plugged_run'], r['wait_end'])
print('\npooled median ms/token, tokens 2-32, by A78 clock: model arm MHz ms n')
for k, v in sorted(cells.items()):
    if len(v) >= 10: print(*k, round(med(v), 1), len(v))
print('\nquads (order by pos): F/T tok/s, clock of each run (median of tokens)')
for m in d['models']:
    q = [r for r in rs if r['model'] == m and r['arm'] in 'TF']
    q.sort(key=lambda r: r['pos'])
    for i in range(0, len(q), 4):
        g = q[i:i + 4]; F = [r['decode_tps'] for r in g if r['arm'] == 'F']; T = [r['decode_tps'] for r in g if r['arm'] == 'T']
        print(m, ''.join(r['arm'] for r in g), round(sum(F) / sum(T), 3), [f"{r['arm']}@{med(x[7] for x in r['tok']):.0f}" for r in g])
