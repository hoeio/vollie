#!/usr/bin/env python3
"""R90 (kit r57, kind c3_decode_r90; campaigns/03-dense15-5pct/prereg/R90-lane-repair.md): lines L, M, P. T = today b1s, F = repaired
CPU + GPU lane, J = launched joins (descriptive). Every number is *device* on a phone report. usage: c3_r90_parse.py <report.json> | --selftest
complete = no fault, charger, power saving, lost pin or emulated product; gated = complete and resident (F). L's kill, M and P use complete
runs, L's pass uses gated runs. Major faults are counted from the first decode graph (tok 1)."""
import json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3_decode_parse as dp
from c3_r89_parse import SUBJ, fmt, kv, lane, num, why_void

KINDS = ('qkv', 'out', 'gu', 'down')


def kinds(r):
    return next((kv(l) for l in r.get('c2') or [] if l.startswith('vollie lane kinds run=')), {})


def broken(r):
    """reasons a run is not complete; [] = complete (resident or not)"""
    w = [x for x in why_void(r) if not x.startswith('not resident')]
    if r.get('arm') != 'T' and 'no lane counters' not in w:
        k = kinds(r)
        if not num(k.get('b_prod')) or num(k.get('b_emu')) or num(k.get('b_faults')):
            w.append('prompt not on the GPU (b_prod %s b_emu %s b_faults %s)' % (k.get('b_prod'), k.get('b_emu'), k.get('b_faults')))
    return w


def faults(r):
    """major faults of the decode graphs, tok 1 included, the sampled check's taken out"""
    return max(0, sum(x['majflt'] for x in dp.toks81(r)) - int(num(lane(r).get('check_majflt')) or 0))


def nonres(r):
    """why an F run misses the residency gate; [] = resident (T has no gate)"""
    if r.get('arm') == 'T':
        return []
    s, e, f = r.get('cpu_res_start'), r.get('cpu_res_end'), faults(r)
    ok = r.get('want_from') == 'lane' and s is not None and e is not None and s >= 0.99 and e >= 0.99 and f <= 200
    return [] if ok else ['not resident (start %s end %s faults %d)' % (s, e, f)]


def quads(on, bad, val):
    """F / T of val (means over the arm's two runs) for every quad with no run excluded by bad"""
    q = []
    for i in range(0, len(on) - 3, 4):
        g = on[i:i + 4]
        if sorted(r['arm'] for r in g) == ['F', 'F', 'T', 'T'] and not any(bad(r) for r in g):
            t, f = (statistics.mean(val(r) for r in g if r['arm'] == a) for a in 'TF')
            q.append(f / t)
    return q


med2 = lambda q: statistics.median(q) if len(q) >= 2 else None


def report(rep):
    L = ['# R90 (kit %s, started %s, stopped early %s)' % (rep.get('kit'), rep.get('started'), rep.get('stopped_early'))]
    ungated, gated, miss, ttft = {}, {}, {}, {}
    for m in SUBJ:
        runs = [r for r in rep.get('runs', []) if r.get('model') == m]
        L += ['', '## %s' % m]
        d = (rep.get('models') or {}).get(m) or {}
        if not runs or not d.get('sha256_end') or d.get('sha256_end') != d.get('expected_sha256'):
            L.append('not measured (no run, or the file hash at the end is missing or differs)')
            continue
        for r in runs:
            L += ['- `%s` %s' % (r.get('run_tag'), re.sub(r'/data/\S*/', '', l)[:230]) for l in r.get('c2') or []
                  if l.startswith('vollie lane:') and not l.startswith('vollie lane: plan')]
        seq = [r for r in runs if r.get('phase') in ('on', 'extra')]
        L += ['', '| run | tok/s | complete | resident | decode faults (tok 1 / all) | misses | host wait ms | prompt: products / GPU ms / wait ms | MHz A78 / X1 | GPU MHz | TTFT ms |', '|' + '---|' * 11]
        for r in seq:
            k, b, t = lane(r), kinds(r), dp.toks81(r)
            ms = lambda c, key: fmt(num(c[key]) / 1e3, 1) if key in c else '-'
            L.append('| %s | %s | %s | %s | %s / %d | %s | %s | %s / %s / %s | %s / %s | %s | %s |' % (
                r.get('run_tag'), fmt(r.get('decode_tps')), 'NO: ' + '; '.join(broken(r)) if broken(r) else 'yes', '; '.join(nonres(r)) or ('-' if r.get('arm') == 'T' else 'yes'),
                t[0]['majflt'] if t else '-', faults(r), k.get('misses', '-'), ms(k, 'host_wait_us'), b.get('b_prod', '-'), ms(b, 'b_gpu_us'), ms(b, 'b_wait_us'),
                fmt(dp.med([x['mhz4'] for x in t]), 0), fmt(dp.med([x['mhz7'] for x in t]), 0), b.get('gpu_mhz_mean', '-'), fmt(r.get('ttft_ms'), 0)))
        L += ['', 'per kind: misses, products the GPU / the CPU ended last, by how many us', '| run | ' + ' | '.join(KINDS) + ' |', '|' + '---|' * 5]
        for r in seq:
            b = kinds(r)
            if b:
                L.append('| %s | %s |' % (r.get('run_tag'), ' | '.join('%s, %s / %s, %s / %s' % tuple(b.get(x + s, '-') for s in ('_miss', '_gpu_last', '_cpu_last', '_gpu_late_us', '_cpu_late_us')) for x in KINDS)))
        on = [r for r in seq if r['phase'] == 'on']
        F = [r for r in on if r['arm'] == 'F' and not r.get('error') and r.get('text') is not None]
        same = len({json.dumps(r.get('text_ids')) for r in F}) <= 1 and len({r['text'] for r in F}) <= 1
        mism = [r['run_tag'] for r in runs if num(lane(r).get('check_mis')) or num(kinds(r).get('b_check_mis')) or lane(r).get('void') == 'check']
        launched = [r['run_tag'] for r in F if lane(r) and lane(r).get('join') != 'flag']
        L += ['', 'F tokens equal over all F runs: %s; F equals T: %s' % ('yes' if same else 'NO', bool(F) and F[0]['text'] in {r.get('text') for r in on if r['arm'] == 'T'})]
        bad = 'VOID (check mismatch in %s)' % mism if mism else 'VOID (F runs gave different tokens)' if not same else 'not measured (launched joins in %s)' % launched if launched else None
        if bad:
            L.append('**%s: %s**' % (m, bad))
            continue
        tpt = lambda r: r['decode_tps'] ** -1   # time per token; F / T in tok/s is the inverse of its ratio
        qa, qg = ([1 / x for x in quads(on, b, tpt)] for b in (broken, lambda r: broken(r) + nonres(r)))
        qp = quads(on, lambda r: broken(r) or not r.get('ttft_ms'), lambda r: r['ttft_ms'])
        ungated[m], gated[m], ttft[m] = med2(qa), med2(qg), med2(qp)
        if len(qa) >= 2:
            miss[m] = dp.med([num(lane(r)['misses']) / len(dp.toks81(r)) for r in on if r['arm'] == 'F' and not broken(r)])
        tm = {a: dp.med([r['decode_tps'] for r in on if r['arm'] == a and not broken(r)]) for a in 'TF'}
        L.append('**%s: T %s, F %s tok/s (medians of complete runs); F / T quads: all complete %s, gated %s; TTFT %s; misses per token %s**' % (
            m, fmt(tm['T'], 2), fmt(tm['F'], 2), *(' '.join(fmt(x) for x in q) or '-' for q in (qa, qg, qp)), fmt(miss.get(m), 2)))
    row = lambda d: [d.get(m) for m in SUBJ]
    show = lambda v, n=3: ' / '.join(fmt(x, n) for x in v)
    u, g, mi, p = map(row, (ungated, gated, miss, ttft))
    lost = lambda v: 'not measured on %d subject(s)' % v.count(None)
    # a pass needs the gated median; a subject without two gated quads can still count for the kill
    vl = 'KILL' if sum(x is not None and x < 1.0 for x in u) >= 2 else lost(u) if None in u else 'PASS' if None not in g and min(g) >= 1.10 else \
        'between' if None not in g else 'no pass (fewer than 2 gated quads on %d subject(s)), no kill' % g.count(None)
    line = lambda v, ok: lost(v) if None in v else 'PASS' if ok(max(v)) else 'FAIL'
    L += ['', '**L, F / T: all complete quads %s; gated quads %s -> %s** (pass: gated >= 1.10 on all three; kill: all complete < 1.00 on two or more)' % (show(u), show(g), vl),
          '**M, misses per token: %s -> %s** (pass: <= 0.5 on all three)' % (show(mi, 2), line(mi, lambda x: x <= 0.5)),
          '**P, TTFT F / T: %s -> %s** (pass: <= 0.90 on all three)' % (show(p), line(p, lambda x: x <= 0.90))]
    return '\n'.join(L)


def selftest():
    prof = ['cpu-prof ab=A tok=%d us/token=127046 head=10150 router=0 majflt=%%d minflt=0 mhz=1881/1785 nodes=677 barriers=577 kern=1 fuse=1 chunk2=1 | MUL_MAT 353:118468+1381 GLU 32:782+6 '
            '| ffn gate 32:27874+334 up 32:27944+188 down 32:28546+327 ud 0:0+0 r1sel=0 q4ns=2 h1=0 kv1=0 fa=4543+285' % t for t in range(1, 5)]
    def run(m, a, i, tps, flt=(0, 0, 0, 0), res=1.0, ttft=800, misses=0, b_emu=0, b_mis=0):
        return {'model': m, 'arm': a, 'phase': 'on', 'run_tag': '%s_%s.%d' % (m, a, i), 'decode_tps': tps, 'text': a, 'text_ids': [1], 'thread_samples': [[1, 2, 4, 7]],
                'prof': [l % n for l, n in zip(prof, flt)], 'cpu_res_start': 1.0, 'cpu_res_end': res, 'want_from': 'lane', 'ttft_ms': 1000 if a == 'T' else ttft,
                'c2': [] if a == 'T' else ['vollie lane run=x end=tag mode=gpu join=flag gpu=up products=10 gpu_products=10 misses=%d host_wait_us=1 check_mis=0 check_majflt=0 void=0' % misses,
                                           'vollie lane kinds run=x end=tag qkv_miss=1 b_prod=9 b_emu=%d b_faults=0 b_check_mis=%d' % (b_emu, b_mis)]}
    def rep(f=8.81, at=(), subj=SUBJ, **k):   # F runs sit at 1 2 | 4 7 | 9 10 of each subject
        rs = [run(m, c, i, 8.0 if c == 'T' else f, **(k if c == 'F' and i in at and m in subj else {})) for m in SUBJ for i, c in enumerate('TFFTFTTFTFFT')]
        return report({'runs': rs, 'models': {m: {'sha256_end': 'a', 'expected_sha256': 'a'} for m in SUBJ}})
    ALL = (1, 2, 4, 7, 9, 10)
    ok = rep()
    assert ok.count('-> PASS') == 3 and '1.101 / 1.101 / 1.101; gated quads 1.101 / 1.101 / 1.101 -> PASS' in ok
    assert 'gated quads 1.050 / 1.050 / 1.050 -> between' in rep(8.4) and '-> KILL' in rep(7.9)
    x = rep(7.9, ALL, flt=(9000, 0, 0, 0))   # faults in tok 1 close the gate; the kill still counts
    assert 'gated quads - / - / - -> KILL' in x
    assert 'no pass (fewer than 2 gated quads on 1' in rep(8.81, ALL, SUBJ[:1], res=0.9) and '-> PASS' in rep(8.81, (1,), res=0.9).split('**L,')[1].split('\n')[0]
    assert 'L, F / T: all complete quads - / 1.101 / 1.101' in rep(8.81, (1, 4), SUBJ[:1], b_emu=3)
    assert 'misses per token: 0.75 / 0.75 / 0.75 -> FAIL' in rep(8.81, ALL, misses=3) and '0.50 / 0.50 / 0.50 -> PASS' in rep(8.81, ALL, misses=2)
    assert 'TTFT F / T: 0.950 / 0.800 / 0.800 -> FAIL' in rep(8.81, ALL, SUBJ[:1], ttft=950) and 'VOID (check mismatch' in rep(8.81, (1,), b_mis=1)
    assert '-> not measured on 3' in report({})
    print('selftest r90 ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        print(report(json.load(open(sys.argv[1]))))
