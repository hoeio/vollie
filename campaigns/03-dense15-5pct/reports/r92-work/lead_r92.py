#!/usr/bin/env python3
"""R92, descriptive only (no line is scored here): phone state per run, and Yi's runs before the collapse at equal A78 clock.
usage: lead_r92.py <vollie-research-r58-*.json>"""
import json, re, statistics as st, sys
d = json.load(open(sys.argv[1]))
toks = lambda r: [(int(m[1]) / 1e3, int(m[2])) for m in (re.search(r'us/token=(\d+).*? mhz=(\d+)/', l) for l in r['prof'][1:])]
mem = lambda s: ' '.join(re.findall(r'(?:avail|swapfree)=(\d+)', s or ''))
print('run | tok/s | thermal status, level | battery C | A78 MHz | CPU pages start, end | GB read | avail, free swap MB before | GPU | copy MB held')
for r in d['runs']:
    lane = next((l for l in r.get('c2') or [] if l.startswith('vollie lane run=')), '')
    f = lambda k: (re.search(k + r'=(\S+)', lane) or [0, '-'])[1]
    print(r['run_tag'], '%.2f' % r['decode_tps'], r['power']['status'], r['power']['level'], r['batt_c_before'], st.median(x[1] for x in toks(r)) if len(r['prof']) > 1 else '-',
          r.get('cpu_res_start'), r.get('cpu_res_end'), '%.2f' % (r['inblock_read_bytes'] / 1e9), mem(r['mem_before']), f('gpu'), f('copy_mb'), sep=' | ')
print('\nYi before the collapse, median ms per token (2 to 32), by A78 clock')
ok = [r for r in d['runs'] if r['model'] == 'yi15-6b' and r['phase'] == 'on' and r['decode_tps'] > 1]
for c in sorted({st.median(x[1] for x in toks(r)) for r in ok}):
    print(c, {a: [round(st.median(x[0] for x in toks(r)), 1) for r in ok if r['arm'] == a and st.median(x[1] for x in toks(r)) == c] for a in 'TFG'})
