#!/usr/bin/env python3
"""R81 token-1 stall table (Tom, 2026-12-08). Reads the device JSON only; prints one row per gated run.

usage: python3 -I tom_r81_stall.py reports/device/vollie-research-r45-2026-12-08T1445.json
Columns: pos model arm prev-arm | token-1 ms, majflt, minflt (cpu-prof tok=1) | prefill and token-1..32 storage reads
(c2-io-blk inblock start/prompt-end/end x 512 B) | last rest sample of /proc/meminfo (MemFree, SwapFree, Mlocked MB) |
app anon rss / swap before the run (smaps, MB) | hold: wanted MB lost before the hold | kvlock bytes (MB) of this run.
"""
import json, re, sys

kv = lambda s: dict(re.findall(r'([\w/]+)=(\S+)', s))
d = json.load(open(sys.argv[1]))
lock = {}
for r in d['runs']:
    for l in r.get('c2', []):
        if l.startswith('c3-kvlock'):
            k = kv(l); lock[k['run']] = int(k['bytes']) / 1e6
print('pos model  arm  prev | t1_ms  t1maj  t1min | preMB  t1MB | free swapF mlck | anonRss anonSw | lost | lockMB')
prev = '-'
for r in d['runs']:
    if not r.get('tok'):
        prev = r['arm']; continue
    c2 = r['c2']
    a, b, c = map(int, kv([l for l in c2 if l.startswith('c2-io-blk')][0])['inblock'].split('/'))
    p = kv(r['prof'][0]); assert p['tok'] == '1'
    m = r['rest_meminfo'][-1]; sb = r['smaps_before']['anon']
    print(f"{r['pos']:3d} {r['model'][:5]:5s} {r['arm']:4s} {prev:4s} | {int(p['us/token'])/1e3:6.0f} {p['majflt']:>6s} {p['minflt']:>6s} |"
          f" {(b-a)*512/1e6:5.0f} {(c-b)*512/1e6:5.0f} | {m['MemFree']>>10:4d} {m['SwapFree']>>10:5d} {m['Mlocked']>>10:4d} |"
          f" {sb[1]>>10:7d} {sb[3]>>10:6d} | {r.get('wait_lost_mb', 0):4d} | {lock.get(r['run_tag'], 0):5.1f}")
    prev = r['arm']
