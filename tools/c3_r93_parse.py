#!/usr/bin/env python3
"""R93 (kit r59, kind c3_decode_r93; campaigns/03-dense15-5pct/prereg/R93-lane-decode-repeat.md section 3): T = today, F = R90's lane, G = F + band,
moving share and KV lock; lines S (F / G), K (first token), LF (F / T), LG (G / T). Numbers are *device* on a phone report. What R92's lines share
comes from c3_r92_parse.py. usage: c3_r93_parse.py [--libs <sha256 llama>,<sha256 cpu module>] <report.json> ... | --selftest
Several reports: per subject the earliest valid one (by 'started') with its 18 runs is scored, else the earliest with any."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3_decode_parse as dp
import c3_r92_parse as q
from c3_r89_parse import SUBJ, fmt, kv, lane, num
from c3_r90_parse import broken, faults, kinds, nonres

med, tok1, ms232, cpu_mhz, gpu_cls = q.med, q.tok1, q.ms232, q.cpu_mhz, q.gpu_cls
HOT = 1500
cpu_cls = lambda r: 'hot' if cpu_mhz(r) < HOT else q.cpu_cls(r)
used_s = lambda c: 'hot' not in c and ('GPU-slow' in c or 'GPU-fast' in c)   # hot, mixed and unread GPU clocks are out
tps = lambda v: med(r['decode_tps'] for r in v)


def subject(rep, m, L):
    """{'S': (value, class), 'K': (n, over), 'LF' / 'LG': (kill value, pass value or None, class), 'stall': {F, G}}; absent keys: not measured"""
    out = {'stall': {'F': 0, 'G': 0}}
    runs = [r for r in rep.get('runs', []) if r.get('model') == m]
    L += ['', '## %s (report started %s)' % (m, rep.get('started'))]
    d = (rep.get('models') or {}).get(m) or {}
    if not d.get('sha256_end') or d.get('sha256_end') != d.get('expected_sha256'):
        L.append('**not measured: the file hash at the end is missing or differs**')
        return out
    on = [r for r in runs if r.get('phase') == 'on']
    L += ['| run | tok/s | usable | resident | class | A78 / GPU MHz | tok 1: faults / ms | ms/token 2-32 | faults | slow (max us) | share last qkv out gu down | KV lock |', '|' + '---|' * 12]
    for r in on:
        k, t, b = kinds(r), tok1(r), broken(r)
        lk = next((kv(l) for l in r.get('c2') or [] if l.startswith('c3-kvlock run=')), {})
        L.append('| %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s (%s) | %s | %s |' % (
            r.get('run_tag'), fmt(r.get('decode_tps'), 2), 'NO: ' + '; '.join(b) if b else 'yes', '-' if r['arm'] == 'T' else '; '.join(nonres(r)) or 'yes',
            (cpu_cls(r) if t else '-') + (' ' + gpu_cls(r) if r['arm'] != 'T' else ''), fmt(cpu_mhz(r), 0) if t else '-', k.get('gpu_mhz_mean', '-'),
            '%d / %.0f' % (t[0], t[2]) if t else '-', fmt(ms232(r), 1) if len(dp.toks81(r)) > 1 else '-', faults(r), k.get('slow', '-'), k.get('slow_max_us', '-'),
            ' '.join(k.get(x + '_share_last', '-') for x in ('qkv', 'out', 'gu', 'down')), 'bytes %s fails %s' % (lk.get('bytes', '-'), lk.get('fails', '-')) if lk else '-'))
    void = {}
    for a in 'FG':
        bad = [r['run_tag'] for r in runs if r['arm'] == a and (num(lane(r).get('check_mis')) or num(kinds(r).get('b_check_mis')) or lane(r).get('void') == 'check')]
        if bad:
            void[a] = 'sampled product differs in %s' % ' '.join(bad)
    F = [r for r in on if r['arm'] == 'F' and not r.get('error') and r.get('text') is not None]
    if len({json.dumps([r.get('text_ids'), r['text']]) for r in F}) > 1:
        void.setdefault('F', 'F runs gave different tokens')
    L += [''] + ['**arm %s VOID: %s**' % x for x in void.items()]
    use = {a: [r for r in on if r['arm'] == a and a not in void and not broken(r)] for a in 'TFG'}
    c, d = q.pick(use['F'], use['G'], lambda r: cpu_cls(r) + ' ' + gpu_cls(r), used_s)
    val = lambda v: med(map(ms232, v[0])) / med(map(ms232, v[1]))
    for x, v in d.items():
        L.append('S class %s: F %d, G %d runs%s%s' % (x, len(v[0]), len(v[1]), ', F / G %.3f' % val(v) if all(v) else '', ' <- scored' if x == c else ''))
    if c:
        out['S'] = (val(d[c]), c)
    g = [tok1(r) for r in use['G']]
    out['K'] = (len(g), sum(t[0] > 200 for t in g))
    L.append('K: %d usable G runs, %d with more than 200 faults in token 1' % out['K'])
    for a in 'FG':
        out['stall'][a] = sum(tok1(r)[2] > 600 for r in use[a])
        c, d = q.pick(use[a], use['T'], cpu_cls, lambda c: c != 'hot')
        for x, (g, t) in d.items():
            gg = [r for r in g if not nonres(r)]
            L.append('L%s class %s: %s %d (gated %d), T %d runs%s%s' % (a, x, a, len(g), len(gg), len(t), ', %.2f / %.2f = %.3f' % (tps(g), tps(t), tps(g) / tps(t)) if g and t else '', ' <- scored' if x == c else ''))
            if x == c:
                out['L' + a] = (tps(g) / tps(t), tps(gg) / tps(t) if len(gg) >= q.MIN_CLASS else None, x)
    return out


def lines(res):
    v = lambda k: [res.get(m, {}).get(k) for m in SUBJ]
    lost = lambda x: 'not measured on %d subject(s)' % x.count(None)
    j = lambda x, f: ' / '.join('-' if y is None else f(y) for y in x)
    S, K = v('S'), v('K')
    slow = [x for x in S if x and 'GPU-slow' in x[1]]
    s = 'KILL' if sum(x[0] < 1.01 for x in slow) >= 2 else lost(S) if None in S else 'no pass, no kill (scored in a GPU-fast class on %d subject(s))' % (3 - len(slow)) if len(slow) < 3 \
        else 'PASS' if min(x[0] for x in S) >= 1.04 else 'between'
    st = {a: sum(res.get(m, {}).get('stall', {}).get(a, 0) for m in SUBJ) for a in 'FG'}
    few = [x for x in K if not x or x[0] < 4]
    k = 'KILL' if st['G'] >= 2 and st['G'] > st['F'] else 'not measured on %d subject(s) (fewer than 4 usable G runs)' % len(few) if few else 'PASS' if all(x[1] <= 1 for x in K) else 'no pass, no kill'
    out = ['', '**S, F / G in ms per token: %s -> %s** (pass >= 1.04 on all three in a GPU-slow class; kill < 1.01 on two or more)' % (j(S, lambda x: '%.3f [%s]' % x), s),
           '**K, G runs over 200 faults in token 1: %s; runs with token 1 above 600 ms: G %d, F %d -> %s** (pass: at most 1 per subject; kill: G >= 2 and more than F)' % (j(K, lambda x: '%d of %d' % (x[1], x[0])), st['G'], st['F'], k)]
    for a in 'FG':
        X = v('L' + a)
        g = [x and x[1] for x in X]
        l = 'KILL' if sum(x is not None and x[0] < 1.0 for x in X) >= 2 else lost(X) if None in X else 'no pass (fewer than 2 gated runs in the class on %d subject(s)), no kill' % g.count(None) if None in g \
            else 'PASS' if min(g) >= 1.10 else 'between'
        out.append('**L%s, %s / T in tok/s: usable %s; gated %s -> %s** (pass: gated >= 1.10 on all three; kill: usable < 1.00 on two or more)' % (a, a, j(X, lambda x: '%.3f [%s]' % (x[0], x[2])), j(g, lambda x: '%.3f' % x), l))
    return out


def report(reps, libs=()):
    L, dec = ['# R93, decode'], []
    for r in sorted(reps, key=lambda r: r.get('started') or ''):
        w = q.round_void(r, libs)
        L.append('%s kit %s started %s stopped early %s libs %s%s%s' % (r.get('kind'), r.get('kit'), r.get('started'), r.get('stopped_early'), json.dumps((r.get('build') or {}).get('libs')),
                 ' **STOPPED BY THE KIT: %s**' % r['kit_stop'] if r.get('kit_stop') else '', ' **ROUND VOID: %s**' % ', '.join(w) if w else ''))
        g = ((r.get('r93') or {}).get('start_gate') or {}).get('series') or []
        if g:
            L.append('  start: waited %.0f min, battery %s C, thermal status %s' % (g[-1][0] / 6e4, g[-1][1], g[-1][2]))
        if not w and r.get('kind') == 'c3_decode_r93':
            dec.append(r)
    n = lambda r, m: sum(x.get('model') == m and x.get('phase') == 'on' for x in r.get('runs', []))
    res = {}
    for m in SUBJ:
        rep = next((r for r in dec if n(r, m) == 18), next((r for r in dec if n(r, m)), None))
        if rep:
            res[m] = subject(rep, m, L)
        else:
            L.append('%s: no runs' % m)
    return '\n'.join(L + lines(res))


def selftest():
    pl = ('cpu-prof ab=A tok=%d us/token=%d head=10150 router=0 majflt=%d minflt=0 mhz=%d/1785 nodes=677 barriers=577 kern=1 fuse=1 chunk2=1 | MUL_MAT 353:118468+1381 GLU 32:782+6 '
          '| ffn gate 32:27874+334 up 32:27944+188 down 32:28546+327 ud 0:0+0 r1sel=0 q4ns=2 h1=0 kv1=0 fa=4543+285')

    def run(m, a, i, ms, a78=1555, gpu=443, f1=0, us1=None, res=1.0, emu=0, mis=0, ids=1, slow=0, plugged=False):
        return {'model': m, 'arm': a, 'phase': 'on', 'run_tag': '%s_r93_%s.%d' % (m, a, i), 'decode_tps': 1e3 / ms, 'text': str(ids), 'text_ids': [ids], 'thread_samples': [[1, 2, 4, 7]], 'plugged_run': plugged,
                'prof': [pl % (t, us1 or ms * 1000 if t == 1 else ms * 1000, f1 if t == 1 else 0, a78) for t in range(1, 5)], 'cpu_res_start': 1.0, 'cpu_res_end': res, 'want_from': 'lane', 'ttft_ms': 1000,
                'c2': [] if a == 'T' else ['vollie lane run=x end=tag mode=gpu join=flag gpu=up products=10 gpu_products=%d misses=0 host_wait_us=1 trips=%d check_mis=%d check_majflt=0 void=0' % (10 - emu, slow, mis),
                                           'vollie lane kinds run=x end=tag b_prod=9 b_emu=0 b_faults=0 b_check_mis=0 gpu_mhz_mean=%s slow=%d slow_max_us=21582' % (gpu, slow)]}

    def rep(ms=dict(T=140, F=125, G=118), kw=lambda m, a, i: {}, started='2026-12-28T10:00:00', **top):
        rs = []
        for m in SUBJ:
            n = dict(T=0, F=0, G=0)
            for a in 'TFGGFT' * 3:
                k = dict(kw(m, a, n[a]) or {})
                if not k.pop('skip', False):
                    rs.append(run(m, a, n[a], k.pop('ms', ms[a]), **k))
                n[a] += 1
        return {'kind': 'c3_decode_r93', 'started': started, 'runs': rs, 'models': {m: {'sha256_end': 'a', 'expected_sha256': 'a'} for m in SUBJ}, **top}

    def go(*r, libs=()):
        t = report(list(r), libs)
        return (t, *(next(x for x in t.split('\n') if x.startswith('**%s, ' % c)) for c in ('S', 'K', 'LF', 'LG')))
    t, *v = go(rep())
    assert all('-> PASS' in x for x in v) and '1.059 [CPU-slow GPU-slow]' in v[0] and '1.120' in v[2] and '1.186' in v[3], t
    assert '-> between' in go(rep(dict(T=140, F=125, G=122)))[1] and '-> KILL' in go(rep(dict(T=140, F=125, G=124.5)))[1]
    y = go(rep(dict(T=140, F=141, G=130)))
    assert '-> KILL' in y[3] and '-> between' in y[4]   # LF and LG are scored apart
    # hot runs: the edges, out of S and of both L lines
    assert [cpu_cls(run('m', 'T', 0, 100, a78=x)) for x in (1499, 1500, 1899, 1900)] == ['hot', 'CPU-slow', 'CPU-slow', 'CPU-fast']
    y = go(rep(kw=lambda m, a, i: {'a78': 1440} if m == SUBJ[0] else {}))
    assert all('not measured on 1' in x for x in (y[1], y[3], y[4])) and '-> PASS' in y[2]
    y = go(rep(kw=lambda m, a, i: {'a78': 1440} if i < 4 else {}))   # two cool runs per arm count, four hot ones do not
    assert y[1].count('[CPU-slow GPU-slow]') == 3 and y[4].count('[CPU-slow]') == 3
    assert 'not measured on 1' in go(rep(kw=lambda m, a, i: {'gpu': 570} if a == 'F' and m == SUBJ[0] else {}))[1]   # mixed GPU clock
    assert 'no pass, no kill (scored in a GPU-fast class on 1' in go(rep(kw=lambda m, a, i: {'gpu': 778} if m == SUBJ[1] else {}))[1]
    assert go(rep(kw=lambda m, a, i: {'gpu': 443 if i < 2 else 778}))[1].count('[CPU-slow GPU-slow]') == 3   # a GPU-slow class first
    # slow submissions leave a run usable; an emulated product does not
    y = go(rep(kw=lambda m, a, i: {'slow': 3} if a != 'T' else {}))
    assert all('-> PASS' in x for x in y[1:]) and '| 3 (21582) |' in y[0]
    assert 'not measured on 3' in go(rep(kw=lambda m, a, i: {'emu': 1} if a == 'F' else {}))[3]
    # K
    o = lambda n, **z: lambda m, a, i: z if a == 'G' and m == SUBJ[1] and i < n else {}
    assert '-> PASS' in go(rep(kw=o(1, f1=5000)))[2] and '-> no pass, no kill' in go(rep(kw=o(2, f1=201)))[2]
    assert '-> KILL' in go(rep(kw=o(2, us1=700000)))[2] and 'not measured on 1' in go(rep(kw=o(3, emu=3)))[2]
    # residency gate, per arm
    y = go(rep(kw=lambda m, a, i: {'res': 0.9} if a == 'F' else {}))
    assert 'no pass (fewer than 2 gated runs in the class on 3' in y[3] and '-> PASS' in y[4]
    # voids, hashes, stop, several reports
    y = go(rep(kw=lambda m, a, i: {'mis': 1} if (m, a, i) == (SUBJ[0], 'F', 2) else {}))
    assert 'arm F VOID: sampled' in y[0] and 'not measured on 1' in y[3] and '-> PASS' in y[4]
    assert 'F runs gave different tokens' in go(rep(kw=lambda m, a, i: {'ids': 2} if (a, i) == ('F', 1) else {}))[0]
    assert 'ROUND VOID' in go(rep(kw=lambda m, a, i: {'plugged': (a, i) == ('T', 1)}))[0]
    b = {'build': {'libs': {'a': {'sha256': 'x'}, 'b': {'sha256': 'y'}}}}
    assert 'ROUND VOID' in go(rep(**b), libs=('x', 'z'))[0] and 'ROUND VOID' not in go(rep(**b), libs=('x', 'y'))[0]
    y = rep()
    y['models'][SUBJ[0]]['sha256_end'] = None
    assert all('not measured on 1' in x for x in go(y)[1:])
    y = go(rep(kw=lambda m, a, i: {'skip': m != SUBJ[0]}, kit_stop='x.0: the GPU went off', r93={'start_gate': {'series': [[0, 31, 0, 0.7], [600000, 30.0, 0, 0.7]]}}))
    assert 'STOPPED BY THE KIT: x.0' in y[0] and 'waited 10 min, battery 30.0 C' in y[0] and 'not measured on 2' in y[4]
    y = go(rep(kw=lambda m, a, i: {'skip': m == SUBJ[2]}), rep(started='2026-12-28T15:00:00', kw=lambda m, a, i: {'ms': 100} if a == 'G' else {}))
    assert '1.059 [CPU-slow GPU-slow] / 1.059 [CPU-slow GPU-slow] / 1.250' in y[1]
    assert 'not measured on 3' in report([])
    print('selftest r93 ok')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']:
        selftest()
    else:
        libs = a[a.index('--libs') + 1].split(',') if '--libs' in a else ()
        print(report([json.load(open(f)) for f in a if f.endswith('.json')], libs))
