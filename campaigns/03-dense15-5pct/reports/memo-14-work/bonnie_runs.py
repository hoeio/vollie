#!/usr/bin/env python3 -I
"""Per-run residency table from the two R73 device JSONs (kit r40). Reads only; prints TSV.
Usage: python3 -I bonnie_runs.py > bonnie_runs.tsv"""
import json, re, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'device')
FILES = {'run1': 'vollie-research-r40-2026-12-01T1426.json', 'run2': 'vollie-research-r40-2026-12-01T1759.json'}

def mem(s):
    return {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)MB', s or '')}

def c2(r, tag, key):
    for l in r.get('c2') or []:
        if l.startswith(tag + ' '):
            m = re.search(key + r'=([\d/\-]+)', l)
            if m:
                return [int(x) for x in m.group(1).split('/')]
    return None

def zram(r, k):
    s = ((r.get(k) or {}).get('zram0_mm_stat') or '').split()
    return [int(x) for x in s] if s else [0] * 8

def rows():
    for sess, fn in FILES.items():
        d = json.load(open(os.path.join(D, fn)))
        for r in d['runs']:
            mj, ib, us = c2(r, 'c2-io', 'majflt'), c2(r, 'c2-io-blk', 'inblock'), c2(r, 'c2-io', 'us')
            mb, mf, ma = mem(r.get('mem_before')), mem(r.get('mem_first')), mem(r.get('mem_after'))
            hs = r.get('hold_stats') or {}
            zb, za = zram(r, 'mem_sys_before'), zram(r, 'mem_sys_after')
            toks = sorted(t[2] for t in r.get('tok') or [])  # tok_fields_c1: us is index 2
            hsr = r.get('heat_series') or []
            yield dict(
                sess=sess, pos=r['pos'], model=r['model'], phase=r['phase'], rep=r['rep'],
                gated=int(bool(r.get('gate_rule') and r.get('gate_rule') != 'none')),
                tps=round(r['decode_tps'], 2) if r.get('decode_tps') else '',
                decode_ms=round(r.get('decode_ms') or 0), ttft_ms=round(r.get('ttft_ms') or 0),
                pf_maj=mj[1] - mj[0] if mj else '', dec_maj=mj[2] - mj[1] if mj else '',
                pf_read_mb=round((ib[1] - ib[0]) * 512 / 2**20) if ib else '',
                dec_read_mb=round((ib[2] - ib[1]) * 512 / 2**20) if ib else '',
                wait_lost=r.get('wait_lost_mb', ''), want=r.get('want_mb', ''),
                res_b=(r.get('res_before') or {}).get('total_mb', ''), res_a=(r.get('res_after') or {}).get('total_mb', ''),
                hold_back=hs.get('back_mb', ''), hold_stop=hs.get('stop', ''), hold_ms=hs.get('final_ms', ''),
                hold_read_mb=round(hs.get('inblock', 0) * 512 / 2**20) if hs else '',
                av_b=mb.get('avail', ''), ca_b=mb.get('cached', ''), sf_b=mb.get('swapfree', ''), an_b=mb.get('anon', ''), fi_b=mb.get('file', ''),
                av_f=mf.get('avail', ''), ca_f=mf.get('cached', ''), sf_f=mf.get('swapfree', ''), fi_f=mf.get('file', ''),
                av_a=ma.get('avail', ''), ca_a=ma.get('cached', ''), sf_a=ma.get('swapfree', ''), fi_a=ma.get('file', ''),
                zr_orig_b=zb[0] >> 20, zr_used_b=zb[2] >> 20, zr_orig_a=za[0] >> 20, zr_used_a=za[2] >> 20,
                heat=round(r['heat'], 3) if r.get('heat') else '', heat_min=min((h[1] for h in hsr), default=''),
                heat_first=hsr[0][1] if hsr else '', wait_ms=r.get('wait_ms', ''), wait_end=r.get('wait_end', ''),
                cap_b=(r.get('cap_before') or '')[4:], cap_a=(r.get('cap_after') or '')[4:], batt=r.get('batt_c_before', ''),
                tok_med_us=toks[len(toks) // 2] if toks else '', ntok=len(toks),
                run_cpu_ms=r.get('run_cpu_ms', ''), wall_ms=r.get('wall_ms', ''))

if __name__ == '__main__':
    rs = list(rows())
    assert len(rs) == 78 and all(r['model'] for r in rs), len(rs)  # 39 runs per session
    print('\t'.join(rs[0].keys()))
    for r in rs:
        print('\t'.join(str(v) for v in r.values()))
