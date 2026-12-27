#!/usr/bin/env python3
"""R92 (kit r58; campaigns/03-dense15-5pct/prereg/R92-share-and-kv.md section 3): part 1 (kind c3_probe, block r92p: lines U, U2) and part 2
(kind c3_decode_r92: T = today, F = R90's lane with the band kept, G = F + moving share + KV lock: lines S, K, L). Numbers are *device* on a
phone report. usage: c3_r92_parse.py [--libs <sha256 llama>,<sha256 cpu module>] <report.json> ... | --selftest
Several reports: per subject and for the probe the earliest valid one by 'started' is scored. Readings the pre-registration left open, and
how the lead settled them, are in reports/r92-work/tom-probe-app.md section 3."""
import json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3_decode_parse as dp
from c3_r89_parse import SUBJ, fmt, kv, lane, num
from c3_r90_parse import broken, faults, kinds, nonres

med = statistics.median
CPU_SLOW, GPU_SLOW, GPU_FAST, MIN_CLASS, MIN_PAIRS = 1900, 500, 650, 2, 2   # MIN_PAIRS: of the probe's three ABBA pairs


def tok1(r):
    """decode token 1: (major faults without the sampled check's, raw, ms). The check's faults are a run total, so this is a lower bound"""
    x = next((x for x in dp.toks81(r) if x['tok'] == 1), None)
    return (max(0, x['majflt'] - int(num(lane(r).get('check_majflt')) or 0)), x['majflt'], x['us'] / 1e3) if x else None


ms232 = lambda r: med([x['us'] / 1e3 for x in dp.toks81(r) if 2 <= x['tok'] <= 32])
cpu_mhz = lambda r: med([x['mhz4'] for x in dp.toks81(r)])
cpu_cls = lambda r: 'CPU-slow' if cpu_mhz(r) < CPU_SLOW else 'CPU-fast'


def gpu_cls(r):
    v = num(kinds(r).get('gpu_mhz_mean'))
    return 'GPU-none' if v is None or v <= 0 else 'GPU-slow' if v <= GPU_SLOW else 'GPU-fast' if v >= GPU_FAST else 'GPU-mixed'


def pick(a, b, cls, ok=lambda c: True):
    """(scored class or None, {class: (runs of a, runs of b)}): counts with two usable runs in both arms. A GPU-slow class comes
    before any GPU-fast one (S only: L's classes name no GPU), then most runs in the smaller arm, then the slower CPU class"""
    d = {c: ([r for r in a if cls(r) == c], [r for r in b if cls(r) == c]) for c in sorted({cls(r) for r in a + b}) if ok(c)}
    n = {c: min(map(len, v)) for c, v in d.items() if min(map(len, v)) >= MIN_CLASS}
    return (min(n, key=lambda c: ('GPU-slow' not in c, -n[c], 'CPU-slow' not in c)) if n else None), d


def seen(x):
    """charger or power saving anywhere in a report's part x, as the set of the two words"""
    if isinstance(x, list):
        return set().union(*map(seen, x))
    if not isinstance(x, dict):
        return set()
    w = {'charger in'} if x.get('plug_pauses') or any(k.startswith('plugged') and v is True for k, v in x.items()) else set()
    w |= {'power saving on'} if x.get('powerSave') is True else set()
    if any(len(q) > 5 and q[5] is True for q in x.get('rest_samples') or []):   # rest_fields: column 5 = plugged
        w.add('charger in')
    if any(len(q) > 3 and q[3] is True for q in (x.get('idle_baseline') or {}).get('samples') or []):   # its fields: column 3 = plugged
        w.add('charger in')
    return w.union(*map(seen, x.values()))


def round_void(rep, libs):
    """the pre-registration's Void line, as written: charger or power saving seen once voids this report (each part on its own)"""
    w = sorted(seen(rep))
    got = [x.get('sha256') if isinstance(x, dict) else x for x in (((rep.get('build') or {}).get('libs')) or {}).values()]
    if libs and 'runs' in rep and not set(libs) <= set(got):
        w.append('native library hash')
    return w


def subject(rep, m, L):
    """{'S': (value, class), 'K': (n, over, over by the raw count), 'L': (kill value, pass value, class), 'stall': {F, G}}; absent keys: not measured"""
    out = {'stall': {'F': 0, 'G': 0}}
    runs = [r for r in rep.get('runs', []) if r.get('model') == m]
    L += ['', '## %s (report started %s)' % (m, rep.get('started'))]
    d = (rep.get('models') or {}).get(m) or {}
    if not d.get('sha256_end') or d.get('sha256_end') != d.get('expected_sha256'):
        L.append('**not measured: the file hash at the end is missing or differs**')
        return out
    on = [r for r in runs if r.get('phase') == 'on']
    L += ['| run | tok/s | usable | G: resident | class | A78 / GPU MHz | tok 1: faults (raw) / ms | ms/token 2-32 | faults | share last qkv out gu down | GPU last / CPU last us | KV lock |', '|' + '---|' * 12]
    for r in on:
        k, t = kinds(r), tok1(r)
        lk = next((kv(l) for l in r.get('c2') or [] if l.startswith('c3-kvlock run=')), {})
        L.append('| %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s | %s | %s |' % (
            r.get('run_tag'), fmt(r.get('decode_tps'), 2), 'NO: ' + '; '.join(broken(r)) if broken(r) else 'yes', '-' if r['arm'] != 'G' else '; '.join(nonres(r)) or 'yes',
            (cpu_cls(r) if t else '-') + (' ' + gpu_cls(r) if r['arm'] != 'T' else ''), fmt(cpu_mhz(r), 0) if t else '-', k.get('gpu_mhz_mean', '-'), '%d (%d) / %.0f' % t if t else '-', fmt(ms232(r), 1) if len(dp.toks81(r)) > 1 else '-', faults(r),
            ' '.join(k.get(x + '_share_last', '-') for x in ('qkv', 'out', 'gu', 'down')), ' '.join('%s/%s' % (k.get(x + '_gpu_late_us', '-'), k.get(x + '_cpu_late_us', '-')) for x in ('qkv', 'out', 'gu', 'down')),
            'bytes %s fails %s' % (lk.get('bytes', '-'), lk.get('fails', '-')) if lk else '-'))
    void = {}
    for a in 'FG':
        bad = [r['run_tag'] for r in runs if r['arm'] == a and (num(lane(r).get('check_mis')) or num(kinds(r).get('b_check_mis')) or lane(r).get('void') == 'check')]
        if bad:
            void[a] = 'sampled product differs in %s' % ' '.join(bad)
    F = [r for r in on if r['arm'] == 'F' and not r.get('error') and r.get('text') is not None]
    if len({json.dumps([r.get('text_ids'), r['text']]) for r in F}) > 1:
        void.setdefault('F', 'F runs gave different tokens')
    nG = len({json.dumps(r.get('text_ids')) for r in on if r['arm'] == 'G' and r.get('text') is not None})
    L += ['', 'F tokens equal over all F runs: %s; different G outputs: %d (allowed)' % ('NO' if void.get('F', '').startswith('F runs') else 'yes' if F else '-', nG)] + ['**arm %s VOID: %s**' % x for x in void.items()]
    use = {a: [r for r in on if r['arm'] == a and a not in void and not broken(r)] for a in 'TFG'}
    # S
    c, d = pick(use['F'], use['G'], lambda r: cpu_cls(r) + ' ' + gpu_cls(r), lambda c: 'GPU-slow' in c or 'GPU-fast' in c)
    val = lambda v: med(map(ms232, v[0])) / med(map(ms232, v[1]))
    for x, v in d.items():
        L.append('S class %s: F %d, G %d runs%s%s' % (x, len(v[0]), len(v[1]), ', F / G %.3f' % val(v) if all(v) else '', ' <- scored' if x == c else ''))
    if c:
        out['S'] = (val(d[c]), c)
    # K
    g = [tok1(r) for r in use['G']]
    raw = sum(t[1] > 200 for t in g)
    out['K'] = (len(g), sum(t[0] > 200 for t in g), raw)
    L.append('K: %d usable G runs, %d with more than 200 faults in token 1%s' % (*out['K'][:2], '' if raw == out['K'][1] else ' (%d without subtracting the check\'s)' % raw))
    for a in 'FG':
        out['stall'][a] = sum(tok1(r)[2] > 600 for r in use[a])
    # L
    c, d = pick(use['G'], use['T'], cpu_cls)
    tp = lambda v: med(r['decode_tps'] for r in v)
    for x, (g, t) in d.items():
        gg = [r for r in g if not nonres(r)]
        L.append('L class %s: G %d (gated %d), T %d runs%s%s' % (x, len(g), len(gg), len(t), ', G %.2f / T %.2f = %.3f' % (tp(g), tp(t), tp(g) / tp(t)) if g and t else '', ' <- scored' if x == c else ''))
        if x == c:
            out['L'] = (tp(g) / tp(t), tp(gg) / tp(t) if len(gg) >= MIN_CLASS else None, x)
    f, t = use['F'], use['T']   # not a line: R90's own comparison again
    c, d = pick(f, t, cpu_cls)
    if c:
        L.append('F / T (reported, no line), %s: %.3f' % (c, tp(d[c][0]) / tp(d[c][1])))
    return out


def decode_lines(res):
    v = lambda k: [res.get(m, {}).get(k) for m in SUBJ]
    lost = lambda x: 'not measured on %d subject(s)' % x.count(None)
    S, K, Ln = v('S'), v('K'), v('L')
    slow = [x for x in S if x and 'GPU-slow' in x[1]]
    s = 'KILL' if sum(x[0] < 1.01 for x in slow) >= 2 else lost(S) if None in S else 'no pass, no kill (scored in a GPU-fast class on %d subject(s))' % (3 - len(slow)) if len(slow) < 3 \
        else 'PASS' if min(x[0] for x in S) >= 1.04 else 'between'
    st = {a: sum(res.get(m, {}).get('stall', {}).get(a, 0) for m in SUBJ) for a in 'FG'}
    few = [x for x in K if not x or x[0] < 4]
    kline = lambda i: 'KILL' if st['G'] >= 2 and st['G'] > st['F'] else 'not measured on %d subject(s) (fewer than 4 usable G runs)' % len(few) if few else 'PASS' if all(x[i] <= 1 for x in K) else 'no pass, no kill'
    k, kraw = kline(1), kline(2)
    g = [x and x[1] for x in Ln]
    l = 'KILL' if sum(x is not None and x[0] < 1.0 for x in Ln) >= 2 else lost(Ln) if None in Ln else 'no pass (fewer than 2 gated G runs in the class on %d subject(s)), no kill' % g.count(None) if None in g \
        else 'PASS' if min(g) >= 1.10 else 'between'
    j = lambda x, f: ' / '.join('-' if y is None else f(y) for y in x)
    return ['', '**S, F / G in ms per token: %s -> %s** (pass >= 1.04 on all three in a GPU-slow class; kill < 1.01 on two or more)' % (j(S, lambda x: '%.3f [%s]' % x), s),
            '**K, G runs over 200 faults in token 1: %s; runs with token 1 above 600 ms: G %d, F %d -> %s** (pass: at most 1 per subject; kill: G >= 2 and more than F)' % (j(K, lambda x: '%d of %d' % (x[1], x[0])), st['G'], st['F'], k),
            '**L, G / T in tok/s: usable %s; gated %s -> %s** (pass: gated >= 1.10 on all three; kill: usable < 1.00 on two or more)' % (j(Ln, lambda x: '%.3f [%s]' % (x[0], x[2])), j(g, lambda x: '%.3f' % x), l)] + (
                ['**NOTE, K: the raw fault count gives another verdict: %s (raw, runs over 200: %s) against %s (the check\'s faults taken out, scored)**' % (kraw, j(K, lambda x: '%d of %d' % (x[2], x[0])), k)] if kraw != k else [])


def probe(p):
    L = ['# R92 part 1, kernel probe (kit %s, started %s)' % (p.get('kit'), p.get('started'))]
    b = next((b for b in p.get('blocks', []) if b.get('block') == 'r92p'), None)
    if not b:
        return L + ['no r92p block', '**U -> not measured**', '**U2 -> not measured**']
    L.append('block: %s ms, gate timeout %s%s' % (b.get('ms'), (b.get('gate') or {}).get('timeout'), ''.join(', %s: %s' % (k, b[k]) for k in ('error', 'hang', 'crash', 'skipped') if b.get(k))))
    lines = [l.split('c3-probe: ')[-1] for l in b.get('lines') or [] if 'r92 p' in l]
    L += ['  ' + l[:330] for l in lines if re.match(r'r92 p (id|image|gpu|shape|error|hang)', l)]
    last = {}   # the last attempt of a cell is the one that ended it
    for l in lines:
        if l.startswith('r92 p cell '):
            f = kv(l)
            last[tuple(f.get(k) for k in ('part', 'shape', 'round', 'pos'))] = f
    ok = [f for f in last.values() if f.get('void') == '0']
    bad = [f for f in last.values() if f.get('void') != '0']
    L.append('cells: %d, valid %d%s' % (len(last), len(ok), ''.join('; %s/%s %s r%s p%s void=%s' % tuple(f.get(k) for k in ('part', 'shape', 'kern', 'round', 'pos', 'void')) for f in bad)))
    L += ['| part | shape | kernel | cells | matrix GB/s | touched GB/s | GPU GB/s | A78 MHz | X1 MHz | GPU MHz |', '|' + '---|' * 10]
    groups = {}
    for f in ok:
        groups.setdefault((f['part'], f['shape'], f['kern']), []).append(f)
    for key in sorted(groups):
        g = groups[key]
        L.append('| %s | %s | %s | %d | %s |' % (*key, len(g), ' | '.join(fmt(med(float(f[k]) for f in g), n) for k, n in (('deq_gbs', 2), ('gbs', 2), ('gpu_gbs', 2), ('mhz4_mean', 0), ('mhz7_mean', 0), ('gmhz_mean', 0)))))
    for l in lines:
        if l.startswith('r92 p hot '):
            f = kv(l)
            L.append('  hot cpu %s %s: %s ns per block and column, %s cycles, void=%s' % tuple(f.get(k) for k in ('cpu', 'kern', 'ns_blk_col', 'cyc_blk_col', 'void')))

    def ratio(shape, a, base, part):
        """per ABBA pair (one round): mean of the two cells of a / mean of the two of base; the median pair, None below MIN_PAIRS"""
        v = []
        for r in '012':
            c = {k: [float(f['deq_gbs']) for f in ok if (f['part'], f['shape'], f['round'], f['kern']) == (part, shape, r, k)] for k in (a, base)}
            if all(len(x) == 2 for x in c.values()):
                v.append(sum(c[a]) / sum(c[base]))
        return med(v) if len(v) >= MIN_PAIRS else None

    def score(name, cands, base, part):
        d = {a: [ratio(s, a, base, part) for s in ('tall', 'wide')] for a in cands}
        full = {a: min(v) for a, v in d.items() if None not in v}
        # one candidate below the line does not kill while the other is unmeasured; a measured shape below the line does count
        low = all(any(x is not None and x < 1.20 for x in v) for v in d.values())
        r = 'PASS' if full and max(full.values()) >= 1.20 else 'KILL' if low else 'not measured'
        g64 = r == 'PASS' and [a for a, x in full.items() if x >= 1.20] == ['k1s64']
        return '**%s, %s -> %s** (pass: >= 1.20 in both shapes, tall / wide)%s' % (name, '; '.join('%s / %s: %s' % (a, base, ' / '.join(map(fmt, v))) for a, v in d.items()), r, '\n**NOTE, U: the pass comes only from G 64: not usable in decode as it is**' if g64 else '')
    for a in ('b1s', 'k1pf4', 'kread16', 'read'):
        L.append('reported: %s / k1 %s' % (a, ' / '.join(fmt(ratio(s, a, 'k1', 'b')) for s in ('tall', 'wide'))))
    return L + [score('U', ('k1s16', 'k1s64'), 'k1', 'b'), score('U2', ('k1zm2',), 'b1s2', 'c')]


def report(reps, libs=()):
    L, good = [], []
    for r in sorted(reps, key=lambda r: r.get('started') or ''):
        w = round_void(r, libs)
        L.append('%s kit %s started %s stopped early %s libs %s%s' % (r.get('kind'), r.get('kit'), r.get('started'), r.get('stopped_early'), json.dumps((r.get('build') or {}).get('libs')), ' **ROUND VOID: %s**' % ', '.join(w) if w else ''))
        if r.get('kind') == 'c3_probe' and r.get('plugged_end') is None:
            L.append('  charger at the probe\'s end: not recorded')
        if r.get('kind') == 'c3_probe' and not r.get('power_end'):
            L.append('  power saving at the probe\'s end: not recorded')
        if not w:
            good.append(r)
    p1 = [r for r in good if r.get('kind') == 'c3_probe']
    scored = lambda p: any(b.get('block') == 'r92p' and any('r92 p sum' in l for l in b.get('lines') or []) for b in p.get('blocks', []))
    p = next((r for r in p1 if scored(r)), p1[0] if p1 else {})
    L += [''] + probe(p)
    dec = [r for r in good if r.get('kind') == 'c3_decode_r92']
    n = lambda r, m: sum(x.get('model') == m and x.get('phase') == 'on' for x in r.get('runs', []))
    res = {}
    L += ['', '# R92 part 2, decode']
    hung = [r.get('started') for r in reps if r.get('kind') == 'c3_probe' and any(b.get('hang') for b in r.get('blocks', []))]   # void or not
    if hung:
        L.append('**NOTE: the probe hung (started %s): its threads may have run during the decode; check the speeds below before using them**' % ', '.join(map(str, hung)))
    for m in SUBJ:   # the earliest report with the subject's 18 runs; else the earliest with any
        rep = next((r for r in dec if n(r, m) == 18), next((r for r in dec if n(r, m)), None))
        if rep:
            res[m] = subject(rep, m, L)
        else:
            L.append('%s: no runs' % m)
    return '\n'.join(L + decode_lines(res))


def selftest():
    pl = ('cpu-prof ab=A tok=%d us/token=%d head=10150 router=0 majflt=%d minflt=0 mhz=%d/1785 nodes=677 barriers=577 kern=1 fuse=1 chunk2=1 | MUL_MAT 353:118468+1381 GLU 32:782+6 '
          '| ffn gate 32:27874+334 up 32:27944+188 down 32:28546+327 ud 0:0+0 r1sel=0 q4ns=2 h1=0 kv1=0 fa=4543+285')

    def run(m, a, i, ms, a78=1555, gpu=443, f1=0, chk=0, us1=None, res=1.0, emu=0, mis=0, ids=1, plugged=False, save=False):
        return {'model': m, 'arm': a, 'phase': 'on', 'run_tag': '%s_r92_%s.%d' % (m, a, i), 'decode_tps': 1e3 / ms, 'text': str(ids), 'text_ids': [ids], 'thread_samples': [[1, 2, 4, 7]], 'plugged_run': plugged, 'power': {'powerSave': save},
                'prof': [pl % (t, us1 or ms * 1000 if t == 1 else ms * 1000, f1 if t == 1 else 0, a78) for t in range(1, 5)], 'cpu_res_start': 1.0, 'cpu_res_end': res, 'want_from': 'lane', 'ttft_ms': 1000,
                'c2': [] if a == 'T' else ['vollie lane run=x end=tag mode=gpu join=flag gpu=up products=10 gpu_products=%d misses=0 host_wait_us=1 check_mis=%d check_majflt=%d void=0' % (10 - emu, mis, chk),
                                           'vollie lane kinds run=x end=tag b_prod=9 b_emu=0 b_faults=0 b_check_mis=0 gpu_mhz_mean=%s' % gpu]}

    def rep(ms=dict(T=140, F=125, G=118), kw=lambda m, a, i: {}, started='2026-12-28T10:00:00', **top):
        rs = []
        for m in SUBJ:
            n = dict(T=0, F=0, G=0)
            for a in 'TFGGFT' * 3:
                k = dict(kw(m, a, n[a]) or {})
                if not k.pop('skip', False):
                    rs.append(run(m, a, n[a], k.pop('ms', ms[a]), **k))
                n[a] += 1
        return {'kind': 'c3_decode_r92', 'started': started, 'runs': rs, 'models': {m: {'sha256_end': 'a', 'expected_sha256': 'a'} for m in SUBJ}, **top}

    def lines(*r, libs=()):
        t = report(list(r), libs)
        return t, *(next(x for x in t.split('\n') if x.startswith('**%s, ' % c)) for c in 'SKL')
    t, s, k, l = lines(rep())
    assert '1.059 [CPU-slow GPU-slow]' in s and all('-> PASS' in x for x in (s, k, l)) and '1.186' in l, t
    # S: between, kill, one missing, GPU-fast, tie, GPU-slow first, mixed clock unused
    assert '-> between' in lines(rep(dict(T=140, F=125, G=122)))[1] and '-> KILL' in lines(rep(dict(T=140, F=125, G=124.5)))[1]
    assert '-> KILL' in lines(rep(kw=lambda m, a, i: {'ms': 130} if a == 'G' and m != SUBJ[0] else {}))[1]
    assert 'not measured on 1' in lines(rep(kw=lambda m, a, i: {'gpu': 570} if a == 'F' and m == SUBJ[0] else {}))[1]
    x = lines(rep(kw=lambda m, a, i: {'gpu': 778} if m == SUBJ[1] else {}))[1]
    assert 'no pass, no kill (scored in a GPU-fast class on 1' in x and '[CPU-slow GPU-fast]' in x
    assert 'no pass, no kill' in lines(rep(dict(T=140, F=118, G=125), kw=lambda m, a, i: {'gpu': 778}))[1]   # GPU-fast cannot kill
    assert '- / 1.059' not in x
    tie = lambda m, a, i: {'gpu': 443 if i < 3 else 778, 'ms': None or ({'F': 126, 'G': 120} if i < 3 else {'F': 110, 'G': 109}).get(a, 140)}
    assert '1.050 [CPU-slow GPU-slow]' in lines(rep(kw=tie))[1]
    tie2 = lambda m, a, i: {'a78': 1555 if i < 3 else 2227}
    assert '[CPU-slow GPU-slow]' in lines(rep(kw=tie2))[1] and '[CPU-slow]' in lines(rep(kw=tie2))[3]
    tie3 = lambda m, a, i: dict(a78=1555, gpu=778) if i < 3 else dict(a78=2227, gpu=443)   # the GPU's clock decides
    assert '[CPU-fast GPU-slow]' in lines(rep(kw=tie3))[1]
    more = lambda m, a, i: {'gpu': 443 if i < 2 else 778}   # a GPU-slow class that counts wins with fewer runs (2 against 4) ...
    assert lines(rep(kw=more))[1].count('[CPU-slow GPU-slow]') == 3
    assert lines(rep(kw=lambda m, a, i: {'gpu': 443 if i < 1 else 778}))[1].count('[CPU-slow GPU-fast]') == 3   # ... one run does not count
    more2 = lambda m, a, i: dict(a78=1555 if i < 2 else 2227)   # among GPU-slow classes more runs win
    assert lines(rep(kw=more2))[1].count('[CPU-fast GPU-slow]') == 3 and lines(rep(kw=more2))[3].count('[CPU-fast]') == 3
    assert 'not measured on 3' in lines(rep(kw=lambda m, a, i: {'a78': 1555 if a == 'F' else 2227}))[1]
    assert [cpu_cls(run('m', 'T', 0, 100, a78=v)) for v in (1899, 1900)] == ['CPU-slow', 'CPU-fast']
    assert [gpu_cls(run('m', 'F', 0, 100, gpu=v)) for v in (500, 501, 649, 650, -1)] == ['GPU-slow', 'GPU-mixed', 'GPU-mixed', 'GPU-fast', 'GPU-none']
    # K: one over is a pass, two are not; the check's faults come off; five usable; three usable; kill needs 2 and more than F
    o = lambda n, **q: lambda m, a, i: q if a == 'G' and m == SUBJ[1] and i < n else {}
    assert '-> PASS' in lines(rep(kw=o(1, f1=5000)))[2] and '-> no pass, no kill' in lines(rep(kw=o(2, f1=201)))[2] and '-> PASS' in lines(rep(kw=o(6, f1=200)))[2]
    y = lines(rep(kw=o(6, f1=210, chk=14)))
    assert '-> PASS' in y[2] and "(6 without subtracting the check's)" in y[0] and 'NOTE, K: the raw fault count gives another verdict: no pass, no kill' in y[0]
    y = lines(rep(kw=o(1, f1=210, chk=14)))   # the counts differ, the verdict does not
    assert "(1 without subtracting the check's)" in y[0] and 'NOTE, K' not in y[0]
    assert '-> PASS' in lines(rep(kw=o(2, emu=3)))[2] and 'not measured on 1' in lines(rep(kw=o(3, emu=3)))[2]
    assert '-> KILL' in lines(rep(kw=o(2, us1=700000)))[2] and '-> KILL' not in lines(rep(kw=o(1, us1=700000)))[2]
    assert '-> KILL' not in lines(rep(kw=lambda m, a, i: {'us1': 700000} if a in 'FG' and i < 1 else {}))[2]
    assert '-> KILL' not in lines(rep(kw=o(2, us1=700000, emu=1)))[2]   # only usable runs kill
    # L: between, kill, gate, kill with ungated runs, class
    assert '-> between' in lines(rep(dict(T=140, F=135, G=130)))[3] and '-> KILL' in lines(rep(dict(T=140, F=135, G=141)))[3]
    assert 'no pass (fewer than 2 gated G runs in the class on 1' in lines(rep(kw=o(6, res=0.98)))[3] and '-> PASS' in lines(rep(kw=o(4, res=0.98)))[3]
    assert '-> KILL' in lines(rep(dict(T=140, F=135, G=141), kw=lambda m, a, i: {'res': 0.5}))[3]
    assert 'not measured on 3' in lines(rep(kw=lambda m, a, i: {'a78': 2227 if a == 'T' else 1555}))[3]
    # voids
    y = lines(rep(kw=lambda m, a, i: {'mis': 1} if (m, a, i) == (SUBJ[0], 'F', 2) else {}))
    assert 'arm F VOID: sampled' in y[0] and 'not measured on 1' in y[1] and '-> PASS' in y[2] and '-> PASS' in y[3]
    y = lines(rep(kw=lambda m, a, i: {'mis': 1} if (m, a, i) == (SUBJ[0], 'G', 2) else {}))
    assert all('not measured on 1' in x for x in y[1:])
    assert 'F runs gave different tokens' in lines(rep(kw=lambda m, a, i: {'ids': 2} if (a, i) == ('F', 1) else {}))[0] and '-> PASS' in lines(rep(kw=lambda m, a, i: {'ids': i} if a == 'G' else {}))[1]
    on, y = {'powerSave': True}, lambda d: {**rep(), **d}
    row = lambda d: (lambda x: x['runs'][20].update(d) or x)(rep())
    for q in (rep(kw=lambda m, a, i: {'plugged': (m, a, i) == (SUBJ[0], 'T', 1)}), rep(kw=lambda m, a, i: {'save': (m, a, i) == (SUBJ[0], 'T', 1)}), y({'power_start': on}), y({'power_end': on}),
              row({'plugged': True}), row({'plug_pauses': [[0, 5000]]}), row({'rest_samples': [[0, 0.9, 1, 1, 27.5, True, 1]]}), y({'idle_baseline': {'samples': [[0, 0.9, 28.4, True, 0]]}})):
        z = lines(q)   # seen once anywhere voids the whole decode report
        assert 'ROUND VOID' in z[0] and 'not measured on 3' in z[1]
    assert 'ROUND VOID' not in lines(row({'plugged': False, 'plug_pauses': [], 'power': {'powerSave': False}, 'rest_samples': [[0, 0.9, 1, 1, 27.5, False, 1]]}))[0]
    pb = lambda b={}, **k: {'kind': 'c3_probe', 'started': '2026-12-28T09:00:00', 'blocks': [{'block': 'r92p', **b}], **k}
    for q in (pb(plugged_start=True), pb(plugged_end=True), pb(power_start=on), pb(power_end=on), pb({'plugged_before': True}), pb({'power_before': on})):
        assert 'ROUND VOID' in report([q]) and '-> PASS' in lines(q, rep())[1]   # the probe's void leaves the decode alone
    y = report([pb(plugged_end=False, power_end={'powerSave': False})])
    assert 'ROUND VOID' not in y and 'not recorded' not in y and 'probe hung' not in y and report([pb(plugged_end=None)]).count('not recorded') == 2
    assert 'NOTE: the probe hung' in lines(pb({'hang': True}), rep())[0] and 'NOTE: the probe hung' in report([pb({'hang': True}, plugged_start=True)])
    b = {'build': {'libs': {'a': {'sha256': 'x'}, 'b': {'sha256': 'y'}}}}
    assert 'ROUND VOID' in lines(rep(**b), libs=('x', 'z'))[0] and 'ROUND VOID' not in lines(rep(**b), libs=('x', 'y'))[0]
    y = lines(rep(kw=lambda m, a, i: {'skip': m == SUBJ[2]}), rep(started='2026-12-28T15:00:00', kw=lambda m, a, i: {'ms': 100} if a == 'G' else {}))   # stopped round, then a full one
    assert '1.059 [CPU-slow GPU-slow] / 1.059 [CPU-slow GPU-slow] / 1.250' in y[1]
    y = rep()
    y['models'][SUBJ[0]]['sha256_end'] = 'b'
    assert 'not measured on 1' in lines(y)[1]

    def pr(v={}, void={}, drop=()):   # v: kernel -> rate per shape; void: (part, shape, round, pos)
        ls = []
        for part, order, base in (('b', ['read', 'b1s', 'k1', 'k1s16', 'k1s64', 'k1pf4', 'kread16'], 10), ('c', ['b1s2', 'k1zm2'], 10)):
            for r in range(3):
                for sh in ('tall', 'wide'):
                    for pos, kn in enumerate(order + order[::-1]):
                        if (part, sh, r) not in drop:
                            q = v.get(kn, (base, base))[sh == 'wide'] * (3 if r == 2 else 1)   # a clock change between rounds cancels in the pair
                            ls.append('c3-probe: r92 p cell part=%s shape=%s round=%d pos=%d kern=%s deq_gbs=%s gbs=1 gpu_gbs=1 mhz4_mean=1 mhz7_mean=1 gmhz_mean=1 void=%s' % (part, sh, r, pos, kn, q, void.get((part, sh, r, pos), '0')))
        x = '\n'.join(probe({'blocks': [{'block': 'r92p', 'lines': ls}]}))
        return re.search(r'\*\*U, .*(\n\*\*NOTE, U.*)?', x)[0], re.search(r'\*\*U2, .*', x)[0]
    u, u2 = pr({'k1s16': (12, 12.5), 'k1zm2': (13, 11.9)})
    assert '-> PASS' in u and '1.200 / 1.250' in u and '-> KILL' in u2
    assert '-> KILL' in pr({'k1s16': (13, 11), 'k1s64': (11, 13)})[0]   # not the same G in both shapes
    assert '-> PASS' in pr({'k1s64': (13, 13), 'k1zm2': (12, 12)})[0] and '-> PASS' in pr({'k1zm2': (12, 12)})[1]
    assert 'not usable in decode as it is' in pr({'k1s64': (13, 13), 'k1s16': (13, 11)})[0]
    assert all('NOTE' not in pr(v)[0] for v in ({'k1s16': (13, 13)}, {'k1s16': (13, 13), 'k1s64': (14, 14)}, {}))
    assert '-> PASS' in pr({'k1s16': (13, 13)}, {('b', 'tall', 0, 3): 'identity'})[0]   # two pairs left
    two = {('b', 'tall', 0, 3): 'identity', ('b', 'tall', 1, 3): 'cap'}
    assert '-> not measured' in pr({'k1s16': (13, 13)}, two)[0] and '-> PASS' in pr({'k1s16': (13, 13), 'k1s64': (13, 13)}, two)[0]
    assert '-> KILL' in pr({'k1s16': (13, 11)}, two)[0]
    assert all('-> not measured' in x for x in pr(drop=[(p, s, r) for p in 'bc' for s in ('tall', 'wide') for r in (0, 1)]))
    assert '**U -> not measured**' in report([]) and 'not measured on 3' in report([])
    print('selftest r92 ok')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']:
        selftest()
    else:
        libs = a[a.index('--libs') + 1].split(',') if '--libs' in a else ()
        print(report([json.load(open(f)) for f in a if f.endswith('.json')], libs))
