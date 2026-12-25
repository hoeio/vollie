#!/usr/bin/env python3
"""R89 (kit r56; campaigns/03-dense15-5pct/prereg/R89-lane-decode-flag-joins.md): part 1 (kind c3_probe: r89s, line S) and part 2
(kind c3_decode_r89: T = today b1s, F = CPU + GPU lane with flag joins, J descriptive; line L). Every number is *device* on a phone report.
usage: c3_r89_parse.py <report.json> | --selftest. Block r88w of part 1 is read by c3_probe_parse.py, printed after the S line."""
import json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3_decode_parse as dp

KV = re.compile(r'(\w+)=("[^"]*"|\S+)')
kv = lambda l: dict(KV.findall(l))
num = lambda x: float(x) if x not in (None, '-', '') else None
fmt = lambda v, d=3: '-' if v is None else '%.*f' % (d, v)
SUBJ = ['yi15-6b', 'llama2-7b', 'deepseek7b']


def part1(p):
    L = ['# R89 part 1 (kit %s, started %s)' % (p.get('kit'), p.get('started'))]
    for b in p.get('blocks', []):
        void = [k for k in ('plugged_before', 'error', 'hang', 'skipped') if b.get(k)]
        if (b.get('power_before') or {}).get('powerSave') is True:
            void.append('power saving')
        L.append('block %s: %s, gate timeout %s, %s ms' % (b.get('block'), 'VOID (%s)' % ', '.join(void) if void else 'valid', (b.get('gate') or {}).get('timeout'), b.get('ms')))
        if b.get('block') != 'r89s':
            continue
        lines = [l for l in b.get('lines') or [] if 'r89 s' in l]
        spin = {}
        for l in lines:
            if ' s setup ' in l or ' error=' in l or ' s spin cal ' in l or ' s net ' in l or ' s line ' in l:
                L.append('  ' + l.split('c3-probe: ')[-1])
            if ' s net wait=spin' in l:
                f = kv(l)
                spin[int(f['delay_us'])] = f   # the last attempt per delay is the one that ended the cell
        ok = {d: f for d, f in spin.items() if f.get('void') == '0'}
        g, m = [num(ok[d].get('gap_net_mean')) for d in sorted(ok)], [num(ok[d].get('miss_pct')) for d in sorted(ok)]
        wrong = sum(int(num(f.get('wrong')) or 0) for f in ok.values())
        if void or not ok:
            v = 'not measured'
        elif max(g) > 200 or max(m) > 20:
            v = 'KILL'
        elif sorted(ok) != [0, 60, 200]:
            v = 'not measured (valid delays: %s)' % sorted(ok)
        else:
            v = 'PASS' if max(g) <= 80 and max(m) <= 1 and wrong == 0 else 'between'
        L.append('**S (spin join): net gap %s us at delays %s, misses %s %%, wrong %d -> %s**' % (
            ' / '.join(fmt(x, 1) for x in g), sorted(ok), ' / '.join(fmt(x, 2) for x in m), wrong, v))
    try:
        import c3_probe_parse as pp
        L.append(pp.report(pp.parse(p)))
    except Exception as e:   # the S line above must survive a fault in the older parser
        L.append('c3_probe_parse failed: %r' % e)
    return '\n'.join(L)


def lane(r):
    """the lane's counter line of this run, as a dict ({} if none)"""
    for l in r.get('c2') or []:
        if l.startswith('vollie lane run='):
            return kv(l)
    return {}


def why_void(r):
    """reasons a scored run gives no speed; [] = counts"""
    w = []
    if r.get('error') or not r.get('decode_tps'):
        w.append('error or no decode')
    if r.get('plugged_run'):
        w.append('charger')
    if (r.get('power') or {}).get('powerSave') is True:
        w.append('power saving')
    cpus = [c for s in r.get('thread_samples') or [] for c in s[2:]]
    if any(c < 4 for c in cpus):
        w.append('lost pin')
    t = dp.toks81(r)
    if not t or any(x['q4ns'] != 2 for x in t):
        w.append('b1s marker')
    if r.get('arm') != 'T':
        k = lane(r)
        if not k:
            return w + ['no lane counters']
        if k.get('mode') != 'gpu' or k.get('gpu') != 'up' or k.get('void') != '0' or k.get('gpu_products') != k.get('products') or k.get('products') == '0':
            w.append('lane fault or emulated (gpu=%s void=%s %s/%s)' % (k.get('gpu'), k.get('void'), k.get('gpu_products'), k.get('products')))
        flt = faults(r)
        s, e = r.get('cpu_res_start'), r.get('cpu_res_end')
        if r.get('want_from') != 'lane' or s is None or e is None or s < 0.99 or e < 0.99 or flt > 200:
            w.append('not resident (start %s end %s faults %d)' % (s, e, flt))
    return w


def faults(r):
    """major faults of the decode graphs (token 1 is the prompt), the sampled check's taken out"""
    return max(0, sum(x['majflt'] for x in dp.toks81(r) if x['tok'] >= 2) - int(num(lane(r).get('check_majflt')) or 0))


def part2(rep):
    L = ['# R89 part 2 (kit %s, started %s, stopped early %s)' % (rep.get('kit'), rep.get('started'), rep.get('stopped_early'))]
    r89 = rep.get('r89') or {}
    L.append('part 1 skipped: %s; gate timeout: %s' % (r89.get('part1_skipped'), (r89.get('part_gate') or {}).get('timeout')))
    res = {}
    for m in SUBJ:
        runs = [r for r in rep.get('runs', []) if r.get('model') == m]
        L += ['', '## %s' % m]
        d = (rep.get('models') or {}).get(m) or {}
        if not runs or not d.get('sha256_end') or d.get('sha256_end') != d.get('expected_sha256'):
            L.append('not measured (no run, or the file hash at the end is missing or differs)')
            continue
        for r in runs:
            for l in r.get('c2') or []:
                if l.startswith('vollie lane:') and not l.startswith('vollie lane: plan'):
                    L.append('- `%s` %s' % (r.get('run_tag'), re.sub(r'/data/\S*/', '', l)[:230]))
        L += ['', '| run | tok/s | valid | cpu resident start / end | decode faults | check faults | misses | host wait ms | GPU spin ms | tail joins | join | MHz A78 / X1 | TTFT ms |', '|' + '---|' * 13]
        seq = [r for r in runs if r.get('phase') in ('on', 'extra')]
        for r in seq:
            k, t, v = lane(r), [x for x in dp.toks81(r) if x['tok'] >= 2], why_void(r)
            ms = lambda key: fmt(num(k[key]) / 1e3, 1) if key in k else '-'
            L.append('| %s | %s | %s | %s / %s | %d | %s | %s | %s | %s | %s | %s | %s / %s | %s |' % (
                r.get('run_tag'), fmt(r.get('decode_tps')), 'yes' if not v else 'NO: ' + '; '.join(v), r.get('cpu_res_start'), r.get('cpu_res_end'), faults(r),
                k.get('check_majflt', '-'), k.get('misses', '-'), ms('host_wait_us'), ms('gpu_spin_us'), k.get('cpu_tail', '-'), k.get('join', '-'),
                fmt(dp.med([x['mhz4'] for x in t]), 0), fmt(dp.med([x['mhz7'] for x in t]), 0), fmt(r.get('ttft_ms'), 0)))
        on = [r for r in seq if r['phase'] == 'on']
        F = [r for r in on if r['arm'] == 'F' and not r.get('error') and r.get('text') is not None]
        same = len({json.dumps(r.get('text_ids')) for r in F}) <= 1 and len({r['text'] for r in F}) <= 1
        mism = [r['run_tag'] for r in runs if num(lane(r).get('check_mis')) or lane(r).get('void') == 'check']
        launched = [r['run_tag'] for r in F if lane(r) and lane(r).get('join') != 'flag']
        q = []
        for i in range(0, len(on) - 3, 4):
            g = on[i:i + 4]
            if sorted(r['arm'] for r in g) == ['F', 'F', 'T', 'T'] and not any(why_void(r) for r in g):
                a, b = ([1 / r['decode_tps'] for r in g if r['arm'] == x] for x in 'TF')
                q.append(statistics.mean(a) / statistics.mean(b))   # F / T in tok/s, as time per token
        med = {a: dp.med([r['decode_tps'] for r in on if r['arm'] == a and not why_void(r)]) for a in 'TF'}
        bad = 'VOID (check mismatch in %s)' % mism if mism else 'VOID (F runs gave different tokens)' if not same else 'not measured (launched joins in %s)' % launched if launched \
            else 'not measured (%d complete quads)' % len(q) if len(q) < 2 else None
        res[m] = None if bad else statistics.median(q)
        L += ['', 'F tokens equal over all F runs: %s; F equals T: %s' % ('yes' if same else 'NO', F[:1] and F[0]['text'] in {r.get('text') for r in on if r['arm'] == 'T'}),
              '**%s: T %s, F %s tok/s (medians of valid runs); quad ratios F / T %s -> %s**' % (m, fmt(med['T'], 2), fmt(med['F'], 2), ' '.join(fmt(x) for x in q) or '-', bad or fmt(res[m]))]
    v = [res.get(m) for m in SUBJ]
    kills = sum(x is not None and x < 1.0 for x in v)
    L += ['', '**L (lane decode), F / T: %s -> %s** (pass: >= 1.10 on all three; kill: < 1.00 on two or more)' % (
        ' / '.join(fmt(x) for x in v), 'KILL' if kills >= 2 else 'not measured on %d subject(s)' % v.count(None) if None in v else 'PASS' if min(v) >= 1.10 else 'between')]
    return '\n'.join(L)


def selftest():
    prof = ['cpu-prof ab=A tok=%d us/token=127046 head=10150 router=0 majflt=%%d minflt=0 mhz=1881/1785 nodes=677 barriers=577 kern=1 fuse=1 chunk2=1 | MUL_MAT 353:118468+1381 GLU 32:782+6 '
            '| ffn gate 32:27874+334 up 32:27944+188 down 32:28546+327 ud 0:0+0 r1sel=0 q4ns=2 h1=0 kv1=0 fa=4543+285' % t for t in range(1, 5)]
    def run(m, a, i, tps, flt=0, res=1.0, **k):
        c = dict(join='flag', check_mis=0, void='0', gpu='up'); c.update(k)
        return {'model': m, 'arm': a, 'phase': 'on', 'run_tag': '%s_%s.%d' % (m, a, i), 'decode_tps': tps, 'text': a, 'text_ids': [1], 'thread_samples': [[1, 2, 4, 7]],
                'prof': [l % flt for l in prof], 'cpu_res_start': 1.0, 'cpu_res_end': res, 'want_from': 'lane', 'ttft_ms': 1000,
                'c2': [] if a == 'T' else ['vollie lane run=x end=tag mode=gpu join=%(join)s gpu=%(gpu)s products=10 gpu_products=10 misses=0 host_wait_us=1 gpu_spin_us=1 cpu_tail=1 check_mis=%(check_mis)d check_majflt=0 void=%(void)s' % c]}
    def rep(f=8.8, edit=None):
        rs = [run(m, 'T' if c == 'S' else 'F', i, 8.0 if c == 'S' else f) for m in SUBJ for i, c in enumerate('SRRSRSSRSRRS')]
        if edit:
            edit(rs)
        return part2({'runs': rs, 'models': {m: {'sha256_end': 'a', 'expected_sha256': 'a'} for m in SUBJ}})
    assert '1.100 / 1.100 / 1.100 -> PASS' in rep(8.80001)
    assert '-> between**' in rep(8.4) and '-> KILL**' in rep(7.9)
    def put(i, **k):
        def e(rs):
            for j in (i if isinstance(i, list) else [i]):
                a = rs[j]; rs[j] = run(a['model'], a['arm'], j, a['decode_tps'], **k)
        return e
    assert '- / 1.100 / 1.100 -> not measured on 1' in rep(8.80001, put([1, 4], res=0.98)) and '1.100 / 1.100 / 1.100 -> PASS' in rep(8.80001, put(1, flt=100))   # one lost quad leaves two
    assert 'VOID (check mismatch' in rep(8.8, put(1, check_mis=1, void='check')) and 'launched joins in' in rep(8.8, put(1, join='launched'))
    assert 'lane fault' in rep(8.8, put(1, void='fault', gpu='dead')) and 'NO: not resident' in rep(8.8, put(1, flt=100))
    net = 'c3-probe: r89 s net wait=spin delay_us=%d attempt=0 gap_net_mean=%.2f miss_pct=%.2f wrong=0 void=0'
    p1 = lambda v: part1({'blocks': [{'block': 'r89s', 'lines': [net % x for x in v]}]})
    assert '-> PASS' in p1([(0, 60, 0), (60, 70, .5), (200, 80, 1)]) and '-> between' in p1([(0, 60, 0), (60, 90, 0), (200, 80, 0)])
    assert '-> KILL' in p1([(0, 60, 0), (60, 70, 21), (200, 80, 0)]) and 'not measured (valid delays' in p1([(0, 60, 0)]) and '-> not measured**' in p1([])
    print('selftest r89 ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        d = json.load(open(sys.argv[1]))
        print(part1(d) if d.get('kind') == 'c3_probe' else part2(d))
