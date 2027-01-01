#!/usr/bin/env python3
"""R94 (kit r60, kind c3_decode_r94; campaigns/03-dense15-5pct/prereg/R94-helper-threads.md sections 3 and 6): T = today, K = R93's F + KV lock,
H = K + the OpenCL driver's threads on cpus 0-3; lines H (K / H), W (the main thread's wait), KL (first token), LK and LH (lane / T), and the
thread record (no line). Numbers are *device* on a phone report. Classes, usable, gate and class choice come from R93's and R92's scorers.
usage: c3_r94_parse.py [--libs <sha256 llama>,<sha256 cpu module>] <report.json> ... | --selftest
Several reports: per subject the earliest valid one (by 'started') with its 18 runs is scored, else the earliest with any."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3_decode_parse as dp
import c3_r92_parse as q
from c3_r89_parse import SUBJ, fmt, kv, lane, num
from c3_r90_parse import broken, faults, kinds, nonres
from c3_r93_parse import cpu_cls, tps, used_s

med, tok1, ms232, cpu_mhz, gpu_cls = q.med, q.tok1, q.ms232, q.cpu_mhz, q.gpu_cls
RECORD_TOKENS = 30
c2 = lambda r, head: [l for l in r.get('c2') or [] if l.startswith(head)]


def wait(r):
    """the main thread's wait in the run queue, ms per token over the decode (c2-sched: on the cpu : waiting : switches); None: no record"""
    m = next((re.search(r' w0=\d+:(\d+):', l) for l in c2(r, 'c2-sched run=') if 'phase=decode' in l), None)
    n = len(dp.toks81(r))
    return int(m[1]) / 1e3 / n if m and n else None


def helpers(rep):
    """{id(run): None or why an H run did not have its helpers moved}. The runtime prints a line only when the mask changes, so it is carried over"""
    out, now = {}, None
    for r in rep.get('runs', []):
        for l in c2(r, "vollie lane: driver threads' mask"):
            m = re.search(r'mask (0x[0-9a-f]+) .*?set=(\d+) gone=\d+ failed=(\d+)', l)
            now = (int(m[1], 16), int(m[2]), int(m[3])) if m else None
        out[id(r)] = None if r.get('arm') != 'H' or (now and now[0] == 0x0f and now[1] > 0 and now[2] == 0) else 'helpers not moved (%s)' % (now and 'mask %#x set %d failed %d' % now)
    return out


def record(use, L):
    """per arm: the threads that are not compute threads, by role, name and mask: median over the arm's runs of their sums, per token"""
    L += ['', 'Thread record (decides nothing), tokens 1 to %d, medians of usable runs, per token: ' % RECORD_TOKENS, '| arm | role | name | allowed cores | runs seen | on the cpu us | waiting us | times run |', '|' + '---|' * 8]
    for a, rs in use.items():
        t = {}
        for i, r in enumerate(rs):
            for l in c2(r, 'c2-thr-t run='):
                k = kv(l)
                if not k.get('role', '').startswith('w'):
                    s = t.setdefault((k.get('role'), k.get('name'), k.get('mask')), {}).setdefault(i, [0, 0, 0])
                    for j, f in enumerate(('ex_us', 'wq_us', 'slices')):
                        s[j] += int(k.get(f, 0))
        rows = sorted(((key, len(v), [med(v[i][j] if i in v else 0 for i in range(len(rs))) / RECORD_TOKENS for j in range(3)]) for key, v in t.items()), key=lambda x: -x[2][0])
        L += ['| %s | %s | %s | %s | %d of %d | %.0f | %.0f | %.1f |' % (a, *key, n, len(rs), *v) for key, n, v in rows[:12]]
        for w in ('compute', 'driver', 'other'):
            v = [list(map(int, kv(l)[w].split(':'))) for r in rs for l in c2(r, 'c2-thr run=') if w in kv(l)]
            if v:
                L.append('| %s | all %s | | | %d | %.0f | %.0f | %.1f |' % (a, w, len(v), *(med(x[j] for x in v) / RECORD_TOKENS for j in range(3))))


def subject(rep, m, L):
    """{'H': (value, class), 'W': (K - T wait, share gone or None), 'KL': (n, over), 'LK' / 'LH': (kill value, pass value or None, class), 'stall': {T, KH}}; absent: not measured"""
    out = {'stall': {'T': 0, 'KH': 0}}
    hw = helpers(rep)
    runs = [r for r in rep.get('runs', []) if r.get('model') == m]
    L += ['', '## %s (report started %s)' % (m, rep.get('started'))]
    d = (rep.get('models') or {}).get(m) or {}
    if not d.get('sha256_end') or d.get('sha256_end') != d.get('expected_sha256'):
        L.append('**not measured: the file hash at the end is missing or differs**')
        return out
    on = [r for r in runs if r.get('phase') == 'on']
    why = {id(r): broken(r) + ([hw[id(r)]] if hw[id(r)] else []) for r in on}
    L += ['| run | tok/s | usable | resident | class | A78 / GPU MHz | tok 1: faults / ms | ms/token 2-32 | main thread waits ms/token | misses | faults | slow (max us) | KV lock |', '|' + '---|' * 13]
    for r in on:
        k, t, b = kinds(r), tok1(r), why[id(r)]
        lk = next((kv(l) for l in c2(r, 'c3-kvlock run=')), {})
        L.append('| %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s | %s (%s) | %s |' % (
            r.get('run_tag'), fmt(r.get('decode_tps'), 2), 'NO: ' + '; '.join(b) if b else 'yes', '-' if r['arm'] == 'T' else '; '.join(nonres(r)) or 'yes',
            (cpu_cls(r) if t else '-') + (' ' + gpu_cls(r) if r['arm'] != 'T' else ''), fmt(cpu_mhz(r), 0) if t else '-', k.get('gpu_mhz_mean', '-'),
            '%d / %.0f' % (t[0], t[2]) if t else '-', fmt(ms232(r), 1) if len(dp.toks81(r)) > 1 else '-', fmt(wait(r), 1) if wait(r) is not None else '-', lane(r).get('misses', '-'),
            faults(r), k.get('slow', '-'), k.get('slow_max_us', '-'), 'bytes %s fails %s' % (lk.get('bytes', '-'), lk.get('fails', '-')) if lk else '-'))
    void, toks = {}, {}
    for a in 'KH':
        bad = [r['run_tag'] for r in runs if r['arm'] == a and (num(lane(r).get('check_mis')) or num(kinds(r).get('b_check_mis')) or lane(r).get('void') == 'check')]
        if bad:
            void[a] = 'sampled product differs in %s' % ' '.join(bad)
        toks[a] = {json.dumps([r.get('text_ids'), r['text']]) for r in on if r['arm'] == a and not r.get('error') and r.get('text') is not None}
        if len(toks[a]) > 1:
            void.setdefault(a, '%s runs gave different tokens' % a)
    if all(len(x) == 1 for x in toks.values()) and toks['K'] != toks['H']:
        for a in 'KH':
            void.setdefault(a, 'K and H gave different tokens')
    L += [''] + ['**arm %s VOID: %s**' % x for x in void.items()]
    use = {a: [r for r in on if r['arm'] == a and a not in void and not why[id(r)]] for a in 'TKH'}
    c, d = q.pick(use['K'], use['H'], lambda r: cpu_cls(r) + ' ' + gpu_cls(r), used_s)
    val = lambda v: med(map(ms232, v[0])) / med(map(ms232, v[1]))
    for x, v in d.items():
        L.append('H class %s: K %d, H %d runs%s%s' % (x, len(v[0]), len(v[1]), ', K / H %.3f' % val(v) if all(v) else '', ' <- scored' if x == c else ''))
    if c:
        out['H'] = (val(d[c]), c)
    w = {a: [wait(r) for r in use[a] if wait(r) is not None] for a in 'TKH'}
    if min(map(len, w.values())) >= 2:
        t, k, h = (med(w[a]) for a in 'TKH')
        out['W'] = (k - t, (k - h) / (k - t) if k - t >= 4 else None)
        L.append('W: the main thread waits T %.1f, K %.1f, H %.1f ms per token; extra %.1f%s' % (t, k, h, k - t, ', gone in H %.2f' % out['W'][1] if out['W'][1] is not None else ' (below 4: nothing to explain)'))
    g = [tok1(r) for a in 'KH' for r in use[a]]
    out['KL'] = (len(g), sum(t[0] > 200 for t in g))
    L.append('KL: %d usable lane runs, %d with more than 200 faults in token 1' % out['KL'])
    out['stall'] = {'T': sum(tok1(r)[2] > 600 for r in use['T']), 'KH': sum(t[2] > 600 for t in g)}
    for a in 'KH':
        c, d = q.pick(use[a], use['T'], cpu_cls, lambda c: c != 'hot')
        for x, (g, t) in d.items():
            gg = [r for r in g if not nonres(r)]
            L.append('L%s class %s: %s %d (gated %d), T %d runs%s%s' % (a, x, a, len(g), len(gg), len(t), ', %.2f / %.2f = %.3f' % (tps(g), tps(t), tps(g) / tps(t)) if g and t else '', ' <- scored' if x == c else ''))
            if x == c:
                out['L' + a] = (tps(g) / tps(t), tps(gg) / tps(t) if len(gg) >= q.MIN_CLASS else None, x)
    record(use, L)
    return out


def lines(res):
    v = lambda k: [res.get(m, {}).get(k) for m in SUBJ]
    lost = lambda x: 'not measured on %d subject(s)' % x.count(None)
    j = lambda x, f: ' / '.join('-' if y is None else f(y) for y in x)
    H, W, K = v('H'), v('W')[1:], v('KL')
    x = [y[0] for y in H if y]
    h = 'KILL' if sum(y < 1.01 for y in x) >= 2 else lost(H) if None in H else 'PASS' if sum(y >= 1.03 for y in x) >= 2 and min(x) >= 0.99 else 'between'
    s = [y[1] for y in W if y and y[1] is not None]
    w = lost(W) if None in W else 'not measured (nothing to explain on either)' if not s else 'PASS' if min(s) >= 0.5 else 'KILL' if max(s) < 0.2 else 'between'
    st = {a: sum(res.get(m, {}).get('stall', {}).get(a, 0) for m in SUBJ) for a in ('T', 'KH')}
    few = [y for y in K if not y or y[0] < 8]
    k = 'KILL' if st['KH'] >= 2 and st['KH'] > st['T'] else 'not measured on %d subject(s) (fewer than 8 usable lane runs)' % len(few) if few else 'PASS' if all(y[1] * 6 <= y[0] for y in K) else 'no pass, no kill'
    out = ['', '**H, K / H in ms per token: %s -> %s** (pass >= 1.03 on two or more and >= 0.99 on the third; kill < 1.01 on two or more)' % (j(H, lambda x: '%.3f [%s]' % x), h),
           '**W, share of the main thread\'s extra wait gone in H, Llama-2 / DeepSeek: %s -> %s** (pass >= 0.50 on both; kill < 0.20 on both; an extra wait under 4 ms per token does not count)' % (
               j(W, lambda x: 'nothing to explain (%.1f ms)' % x[0] if x[1] is None else '%.2f of %.1f ms' % (x[1], x[0])), w),
           '**KL, lane runs over 200 faults in token 1: %s; runs with token 1 above 600 ms: K and H %d, T %d -> %s** (pass: at most 2 of 12 per subject; kill: two or more and more than T)' % (
               j(K, lambda x: '%d of %d' % (x[1], x[0])), st['KH'], st['T'], k)]
    for a in 'KH':
        X = v('L' + a)
        g = [x and x[1] for x in X]
        l = 'KILL' if sum(x is not None and x[0] < 1.0 for x in X) >= 2 else lost(X) if None in X else 'no pass (fewer than 2 gated runs in the class on %d subject(s)), no kill' % g.count(None) if None in g \
            else 'PASS' if min(g) >= 1.10 else 'between'
        out.append('**L%s, %s / T in tok/s: usable %s; gated %s -> %s** (pass: gated >= 1.10 on all three; kill: usable < 1.00 on two or more)' % (a, a, j(X, lambda x: '%.3f [%s]' % (x[0], x[2])), j(g, lambda x: '%.3f' % x), l))
    return out


def report(reps, libs=()):
    L, dec = ['# R94, decode'], []
    for r in sorted(reps, key=lambda r: r.get('started') or ''):
        w = q.round_void(r, libs)
        L.append('%s kit %s started %s stopped early %s libs %s%s%s' % (r.get('kind'), r.get('kit'), r.get('started'), r.get('stopped_early'), json.dumps((r.get('build') or {}).get('libs')),
                 ' **STOPPED BY THE KIT: %s**' % r['kit_stop'] if r.get('kit_stop') else '', ' **ROUND VOID: %s**' % ', '.join(w) if w else ''))
        g = ((r.get('r94') or {}).get('start_gate') or {}).get('series') or []
        if g:
            L.append('  start: waited %.0f min, battery %s C, thermal status %s' % (g[-1][0] / 6e4, g[-1][1], g[-1][2]))
        L += ['  ' + l for x in r.get('runs', []) for l in c2(x, 'vollie lane: driver thread') if not l.startswith("vollie lane: driver threads' mask")]
        if not w and r.get('kind') == 'c3_decode_r94':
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
    MASK = "vollie lane: driver threads' mask 0x%x (0: as noted): noted=3 set=%d gone=0 failed=%d"

    def run(m, a, i, ms, a78=1555, gpu=443, f1=0, us1=None, res=1.0, emu=0, mis=0, ids=1, wq=None, mask=None, plugged=False):
        wq = dict(T=1, K=13, H=3)[a] if wq is None else wq
        c = ['c2-sched run=x phase=decode w0=1000:%d:5:6 w1=1:1:1:1' % (wq * 4000), 'c2-thr run=x graphs=1-30 span_us=9 threads=9 compute=3000:300:30 driver=600:30:90 other=30:0:3 scan_us=900']
        if a != 'T':
            c += ['vollie lane run=x end=tag mode=gpu join=flag gpu=up products=10 gpu_products=%d misses=0 host_wait_us=1 trips=0 check_mis=%d check_majflt=0 void=0' % (10 - emu, mis),
                  'vollie lane kinds run=x end=tag b_prod=9 b_emu=0 b_faults=0 b_check_mis=0 gpu_mhz_mean=%s slow=0 slow_max_us=0' % gpu,
                  'c2-thr-t run=x tid=5 role=d name=kgsl mask=%s nice=0 cpu=4 ex_us=600 wq_us=30 slices=90' % ('0xf' if a == 'H' else '0x10')]
        return {'model': m, 'arm': a, 'phase': 'on', 'run_tag': '%s_r94_%s.%d' % (m, a, i), 'decode_tps': 1e3 / ms, 'text': str(ids), 'text_ids': [ids], 'thread_samples': [[1, 2, 4, 7]], 'plugged_run': plugged,
                'prof': [pl % (t, us1 or ms * 1000 if t == 1 else ms * 1000, f1 if t == 1 else 0, a78) for t in range(1, 5)], 'cpu_res_start': 1.0, 'cpu_res_end': res, 'want_from': 'lane', 'ttft_ms': 1000,
                'c2': c + ([mask] if mask else [])}

    def rep(ms=dict(T=140, K=125, H=118), kw=lambda m, a, i: {}, started='2027-01-02T10:00:00', hm=MASK % (15, 3, 0), **top):
        rs = []
        for m in SUBJ:
            n, last = dict(T=0, K=0, H=0), 'T'
            for a in 'TKHHKT' * 3:
                if a != last:   # the primer prints the mask's line
                    p = run(m, a, 90, ms[a], mask=hm if a == 'H' else MASK % (0, 3, 0) if last == 'H' else None)
                    rs.append({**p, 'phase': 'primer'})
                last = a
                k = dict(kw(m, a, n[a]) or {})
                if not k.pop('skip', False):
                    rs.append(run(m, a, n[a], k.pop('ms', ms[a]), **k))
                n[a] += 1
        return {'kind': 'c3_decode_r94', 'started': started, 'runs': rs, 'models': {m: {'sha256_end': 'a', 'expected_sha256': 'a'} for m in SUBJ}, **top}

    def go(*r, libs=()):
        t = report(list(r), libs)
        return (t, *(next(x for x in t.split('\n') if x.startswith('**%s, ' % c)) for c in ('H', 'W', 'KL', 'LK', 'LH')))
    y = go(rep())
    assert all('-> PASS' in x for x in y[1:]) and '1.059 [CPU-slow GPU-slow]' in y[1] and '0.83 of 12.0 ms' in y[2] and '1.120' in y[4] and '1.186' in y[5], y[0]
    assert '| K | d | kgsl | 0x10 | 6 of 6 | 20 | 1 | 3.0 |' in y[0] and '| H | d | kgsl | 0xf |' in y[0] and '| T | all compute |' in y[0], y[0]
    # H: a third subject may be flat, two may not
    one = lambda m, **z: lambda s, a, i: z if s == m and a == 'H' else {}
    assert '-> PASS' in go(rep(kw=one(SUBJ[0], ms=126)))[1] and '-> between' in go(rep(kw=one(SUBJ[0], ms=127)))[1]
    assert '-> KILL' in go(rep(kw=lambda m, a, i: {'ms': 124} if a == 'H' and m != SUBJ[0] else {}))[1] and '-> between' in go(rep(dict(T=140, K=125, H=122)))[1]
    assert '-> PASS' in go(rep(kw=lambda m, a, i: {'gpu': 778}))[1]   # a GPU-fast class counts here
    # the helpers did not move, moved on none, or no line: H runs are out
    for hm in (MASK % (15, 2, 1), MASK % (15, 0, 0), None):
        y = go(rep(hm=hm))
        assert all('not measured on' in y[i] for i in (1, 2, 5)) and '-> PASS' in y[4] and 'helpers not moved' in y[0], y[0]
    # W
    wq = lambda **w: lambda m, a, i: {'wq': w[a]} if a in w and m == SUBJ[1] else {}
    assert '-> between' in go(rep(kw=wq(H=9)))[2] and '-> KILL' in go(rep(kw=lambda m, a, i: {'wq': 12} if a == 'H' else {}))[2]
    y = go(rep(kw=wq(K=4, H=4)))
    assert 'nothing to explain (3.0 ms) / 0.83' in y[2] and '-> PASS' in y[2]
    assert 'nothing to explain on either' in go(rep(kw=lambda m, a, i: {'wq': 2}))[2]
    # KL
    o = lambda n, **z: lambda m, a, i: z if a == 'K' and m == SUBJ[1] and i < n else {}
    assert '-> PASS' in go(rep(kw=o(2, f1=5000)))[3] and '-> no pass, no kill' in go(rep(kw=o(3, f1=201)))[3]
    assert '-> KILL' in go(rep(kw=o(2, us1=700000)))[3] and 'not measured on 1' in go(rep(kw=o(5, emu=3)))[3] and '-> PASS' in go(rep(kw=o(4, emu=3)))[3]
    assert '-> PASS' in go(rep(kw=lambda m, a, i: {'us1': 700000} if i < 2 and m == SUBJ[1] and a in 'TK' else {}))[3]   # as many in T
    # LK and LH apart; gate; hot runs
    y = go(rep(dict(T=140, K=141, H=130)))
    assert '-> KILL' in y[4] and '-> between' in y[5]
    y = go(rep(kw=lambda m, a, i: {'res': 0.9} if a == 'K' else {}))
    assert 'no pass (fewer than 2 gated runs in the class on 3' in y[4] and '-> PASS' in y[5]
    y = go(rep(kw=lambda m, a, i: {'a78': 1440} if m == SUBJ[0] else {}))
    assert all('not measured on 1' in y[i] for i in (1, 4, 5)) and '-> PASS' in y[3]
    # voids, hashes, stop, several reports
    y = go(rep(kw=lambda m, a, i: {'mis': 1} if (m, a, i) == (SUBJ[0], 'H', 2) else {}))
    assert 'arm H VOID: sampled' in y[0] and 'not measured on 1' in y[5] and '-> PASS' in y[4]
    y = go(rep(kw=lambda m, a, i: {'ids': 2} if (a, i) == ('K', 1) else {}))
    assert 'arm K VOID: K runs gave different tokens' in y[0] and 'arm H VOID' not in y[0]
    y = go(rep(kw=lambda m, a, i: {'ids': 2} if a == 'H' else {}))
    assert y[0].count('K and H gave different tokens') == 6
    assert 'ROUND VOID' in go(rep(kw=lambda m, a, i: {'plugged': (a, i) == ('T', 1)}))[0]
    b = {'build': {'libs': {'a': {'sha256': 'x'}, 'b': {'sha256': 'y'}}}}
    assert 'ROUND VOID' in go(rep(**b), libs=('x', 'z'))[0] and 'ROUND VOID' not in go(rep(**b), libs=('x', 'y'))[0]
    y = rep()
    y['models'][SUBJ[0]]['sha256_end'] = None
    y = go(y)
    assert all('not measured on 1' in y[i] for i in (1, 3, 4, 5)) and '-> PASS' in y[2]
    y = go(rep(kw=lambda m, a, i: {'skip': m != SUBJ[0]}, kit_stop='x.0: the GPU went off', r94={'start_gate': {'series': [[0, 31, 0, 0.7], [600000, 30.0, 0, 0.7]]}}))
    assert 'STOPPED BY THE KIT: x.0' in y[0] and 'waited 10 min, battery 30.0 C' in y[0] and 'not measured on 2' in y[5]
    y = go(rep(kw=lambda m, a, i: {'skip': m == SUBJ[2]}), rep(started='2027-01-02T15:00:00', kw=lambda m, a, i: {'ms': 100} if a == 'H' else {}))
    assert '1.059 [CPU-slow GPU-slow] / 1.059 [CPU-slow GPU-slow] / 1.250' in y[1]
    assert 'not measured on 3' in report([])
    print('selftest r94 ok')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']:
        selftest()
    else:
        libs = a[a.index('--libs') + 1].split(',') if '--libs' in a else ()
        print(report([json.load(open(f)) for f in a if f.endswith('.json')], libs))
