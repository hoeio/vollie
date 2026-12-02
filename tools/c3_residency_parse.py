# Campaign 3: tabulates a kit r41 residency report (R78, unscored probe: "Save residency R78 results to Downloads" ->
# vollie-residency-r41-<time>.json). Per model: B1 (rest curves, meminfo / zram over the rest, per-token reads in the
# profiled runs), B2 (touch on against off: loss in the rest, MB missing at run start, decode reads, touch passes), B3
# (recovery arms: MB back per second, start share, advice calls), B4 (mlock probe, once), B5 (both gates' pass rates),
# and the try items (process count, token_embd MB left out, 15 s and 30 s rests).
# usage: python3 -I tools/c3_residency_parse.py <report.json>      python3 -I tools/c3_residency_parse.py --selftest
# Every number printed is *device* (from the phone's report); medians, shares and rates are arithmetic on them.
# Step / slope (memo-14 E-T1): a rest's loss is a "step" when one 5 s interval holds more than STEP of the rest's loss of
# the wanted set; LOSS_MIN MB or less lost = "none". Calibration knobs; a pre-registration that uses them copies them.
import json, re, statistics, sys

STEP, LOSS_MIN = 0.5, 50
F = ['ms', 'headroom', 'max4_mhz', 'max7_mhz', 'batt_c', 'plugged', 'model_rss_kb', 'file_res_mb', 'want_res_mb',
     'smaps_ms', 'mincore_ms']
I = {k: i for i, k in enumerate(F)}


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def f(x, d=0):
    return '-' if x is None else ('%.' + str(d) + 'f') % x


def table(L, cols, rows):
    L.append('| ' + ' | '.join(cols) + ' |')
    L.append('|' + '---|' * len(cols))
    for r in rows:
        L.append('| ' + ' | '.join(str(x) for x in r) + ' |')


def kind(row):
    """b2on / b2off / prof / profnw / r15 / r30 / wu / mlock from the run id <model>_r78_<kind>[_arm]"""
    return row['id'].split('_r78_')[-1].split('_')[0]


def dec_read_mb(row):
    for l in row.get('c2', []):
        m = re.match(r'c2-io-blk .*inblock=(\d+)/(\d+)/(\d+)', l)
        if m:
            return (int(m.group(3)) - int(m.group(2))) * 512 / 1e6
    ru = row.get('ru') or {}
    if ru.get('first') and ru.get('end'):
        return (ru['end'][5] - ru['first'][5]) * 512 / 1e6
    return None


def curve(row):
    """(want MB at the rest's start, at its end, largest 5 s drop share, step|slope|none) of the wanted set"""
    s = row.get('rest_samples') or []
    w = [x[I['want_res_mb']] for x in s if x[I['want_res_mb']] is not None]
    if len(w) < 2:
        return None, None, None, '-'
    lost = w[0] - w[-1]
    drops = [a - b for a, b in zip(w, w[1:])]
    share = max(drops) / lost if lost > 0 else None
    cls = 'none' if lost <= LOSS_MIN else 'step' if share > STEP else 'slope'
    return w[0], w[-1], share, cls


def at(row, sec, key):
    for x in row.get('rest_samples') or []:
        if x[0] >= sec * 1000 - 1500:
            return x[I[key]]
    return None


def touch_passes(row):
    """(passes, ms total, MB touched, major faults) from the c2-touch lines"""
    n = ms = pages = mj = 0
    for l in row.get('c2', []):
        if l.startswith('c2-touch '):
            d = dict(re.findall(r' (\w+)=(\S+)', l))
            n += 1
            ms += float(d.get('ms', 0))
            pages += int(d.get('pages', 0))
            mj += int(d.get('majflt', 0))
    return n, ms, pages * 4096 / 1e6, mj


def mem_delta(row, key):
    m = row.get('rest_meminfo') or []
    if len(m) < 2 or key not in m[0] or key not in m[-1]:
        return None
    return (m[-1][key] - m[0][key]) / 1024


def zram_orig(row, i):
    z = row.get('rest_zram') or []
    try:
        return int(z[i].split()[0]) / 1e6
    except (IndexError, ValueError):
        return None


def report(rep):
    L = []
    L.append('# R78 residency report: kit %s, app %s, started %s, finished %s, stopped early %s' % (
        rep.get('kit'), rep.get('app'), rep.get('started'), rep.get('finished'), rep.get('stopped_early')))
    L.append('session: %s, %s; mem at start: %s; memlock rlimit %s' % (
        rep.get('session_label'), rep.get('session_power'), rep.get('mem_start'), rep.get('memlock_rlimit')))
    ib = (rep.get('idle_baseline') or {}).get('samples') or []
    if ib:
        L.append('idle baseline headroom %s -> %s, battery %s C' % (ib[0][1], ib[-1][1], ib[0][2]))
    rows = [r for r in rep.get('runs', []) if 'error' not in r]
    errs = [r['id'] for r in rep.get('runs', []) if 'error' in r]
    if errs:
        L.append('runs with an error: %s' % ', '.join(errs))
    models = []
    for r in rows:
        if r['model'] not in models:
            models.append(r['model'])
    gates = {}
    for m in models:
        mr = [r for r in rows if r['model'] == m]
        mi = (rep.get('models') or {}).get(m) or {}
        sha_ok = mi.get('sha256_end') == mi.get('expected_sha256')
        L.append('')
        L.append('## %s (file sha256 at end %s)' % (m, 'equal' if sha_ok else 'NOT EQUAL: void'))
        gated = [r for r in mr if r.get('rest_samples')]
        # B1
        L.append('')
        L.append('### B1 rest curves (wanted set MB resident; model Rss MB; meminfo and zram over the rest)')
        tab = []
        for r in gated:
            w0, w1, sh, cls = curve(r)
            tab.append([r['id'].split('_r78_')[-1], r.get('rest_s'), f(w0), f(at(r, 15, 'want_res_mb')),
                        f(at(r, 30, 'want_res_mb')), f(w1),
                        f((at(r, 0, 'model_rss_kb') or 0) / 1024), f((at(r, r.get('rest_s', 60), 'model_rss_kb') or 0) / 1024),
                        f(sh, 2), cls, f(mem_delta(r, 'Cached')), f(mem_delta(r, 'MemAvailable')), f(mem_delta(r, 'SwapFree')),
                        f(zram_orig(r, -1)), max([x[I['mincore_ms']] or 0 for x in r['rest_samples']] or [0])])
        table(L, ['run', 'rest s', 'want 0 s', '15 s', '30 s', 'end', 'Rss 0 s', 'Rss end', 'max 5 s drop share', 'shape',
                  'd Cached', 'd MemAvail', 'd SwapFree', 'zram orig MB end', 'max mincore ms'], tab)
        shapes = [curve(r)[3] for r in gated]
        L.append('shapes: step %d, slope %d, none %d' % (shapes.count('step'), shapes.count('slope'), shapes.count('none')))
        for r in [x for x in mr if x.get('tok_io')]:
            t = r['tok_io']
            rd = [(b[1] - a[1]) * 512 / 1e6 for a, b in zip(t, t[1:]) if a[1] is not None and b[1] is not None]
            mj = [b[2] - a[2] for a, b in zip(t, t[1:]) if a[2] is not None and b[2] is not None]
            hot = [i + 1 for i, x in enumerate(rd) if x > 10]
            span = (t[hot[-1] + 0][0] - t[0][0]) / 1000 if hot else 0
            mc = [x for x in t if len(x) > 3]
            L.append('profiled %s: tokens %d, MB read per token median %s max %s, tokens with > 10 MB read: %s (%s s from '
                     'token 0 to the last), major faults per token max %s; mincore at tokens 0/8/16/24: file %s, want %s, '
                     'ms %s; decode read %s MB, tok/s %s, ttft %s ms' % (
                         r['id'].split('_r78_')[-1], len(t), f(med(rd), 1), f(max(rd) if rd else None, 1), hot or 'none',
                         f(span, 1), max(mj) if mj else '-', [x[3] for x in mc], [x[4] for x in mc], [x[5] for x in mc],
                         f(dec_read_mb(r)), f(r.get('decode_tps'), 2), f(r.get('ttft_ms'))))
        # B2
        L.append('')
        L.append('### B2 touch on / off (rests of 60 s)')
        tab = []
        arm_rows = {'on': [r for r in mr if kind(r) == 'b2on'], 'off': [r for r in mr if kind(r) == 'b2off']}
        res = {}
        for a, rr in arm_rows.items():
            lost = [r.get('wait_lost_mb') for r in rr]
            miss = [(r['recover']['want_mb'] - r['recover']['after_mb']) for r in rr
                    if r.get('recover') and r['recover'].get('after_mb') is not None and r['recover'].get('want_mb') is not None]
            dr = [dec_read_mb(r) for r in rr]
            tp = [touch_passes(r) for r in rr]
            res[a] = (med(lost), med(miss), med(dr))
            tab.append([a, len(rr), f(med(lost)), f(med(miss)), f(med(dr)), f(med([r.get('decode_tps') for r in rr]), 2),
                        f(med([r.get('ttft_ms') for r in rr])), f(med([p[0] for p in tp])), f(med([p[1] for p in tp])),
                        f(med([p[2] for p in tp])), f(med([p[3] for p in tp]))])
        table(L, ['arm', 'n', 'wait_lost_mb', 'MB missing at start', 'decode read MB', 'decode tok/s', 'ttft ms',
                  'touch passes', 'pass ms total', 'MB touched', 'pass majflt'], tab)
        on, off = res.get('on', (None,) * 3), res.get('off', (None,) * 3)
        kills = []
        if on[0] is not None and on[0] > 300:
            kills.append('wait_lost_mb median %s > 300' % f(on[0]))
        if on[1] is not None and off[1] is not None and off[1] > 0 and on[1] > off[1] / 2:
            kills.append('MB missing at start fell by less than half (%s against %s)' % (f(on[1]), f(off[1])))
        if on[2] is not None and on[2] > 200:
            kills.append('decode reads median %s MB > 200' % f(on[2]))
        L.append('B2 kill lines (memo-14 §4) met: %s' % ('; '.join(kills) if kills else 'none'))
        # B3
        L.append('')
        L.append('### B3 recovery arms')
        tab = []
        for a in ['hold', 'chunk', 'tpass', 'touch', 'none']:
            rr = [r for r in mr if (r.get('recover') or {}).get('arm') == a]
            if not rr:
                continue
            hs = [r.get('hold_stats') or {} for r in rr]
            calls = [h.get('advise_calls') for h in hs if h.get('advise_calls')]
            kb = [h['inblock'] * 512 / 1024 / h['advise_calls'] for h in hs if h.get('advise_calls') and 'inblock' in h]
            tab.append([a, len(rr), f(med([r['recover'].get('before_mb') for r in rr])),
                        f(med([r['recover'].get('after_mb') for r in rr])), f(med([r['recover'].get('ms') for r in rr])),
                        f(med([r['recover'].get('mb_per_s') for r in rr])), f(med([r['recover'].get('start_share') for r in rr]), 3),
                        f(med(calls)), f(med(kb))])
        table(L, ['arm', 'n', 'want MB at rest end', 'after', 'ms', 'MB back per s', 'start share', 'advice calls',
                  'KB read per call'], tab)
        # B5
        L.append('')
        L.append('### B5 gates (recorded, not applied)')
        r60 = [r for r in gated if r.get('rest_s') == 60]
        b = [r for r in r60 if (r.get('gate_bonnie') or {}).get('valid')]
        cls = {}
        for r in r60:
            c = (r.get('gate_ebony') or {}).get('class')
            cls[c] = cls.get(c, 0) + 1
        gates[m] = (len(b), cls.get('ok', 0), len(r60))
        L.append('60 s rests %d; Bonnie valid %d (%s); Ebony classes %s; ok %d' % (
            len(r60), len(b), f(len(b) / len(r60), 2) if r60 else '-', cls, cls.get('ok', 0)))
        L.append('gate wrong by memo-14 (> 2 of 10 runs fail, scaled to %d): Bonnie %s, Ebony %s' % (
            len(r60), len(r60) - len(b) > 2 * len(r60) / 10, len(r60) - cls.get('ok', 0) > 2 * len(r60) / 10))
        # try items
        L.append('')
        L.append('### Try items')
        L.append('process count at run start (pids visible): %s' % [(r.get('proc_count') or {}).get('pids') for r in mr
                                                                    if 'proc_count' in r])
        L.append('token_embd MB left out of the wanted set (median): %s' % f(med([r.get('want_embd_mb') for r in mr])))
        for r in mr:
            if kind(r) in ('r15', 'r30'):
                L.append('%s: wait_lost_mb %s, decode read %s MB, decode tok/s %s, ttft %s ms' % (
                    kind(r), r.get('wait_lost_mb'), f(dec_read_mb(r)), f(r.get('decode_tps'), 2), f(r.get('ttft_ms'))))
    # B4
    L.append('')
    L.append('## B4 mlock probe')
    for r in [x for x in rep.get('runs', []) if x.get('mlock')]:
        mk = r['mlock']
        s = mk.get('samples') or []
        L.append('%s: lock %s, VmLck kB before %s / locked %s / after unlock %s, rlimit %s' % (
            r['model'], mk.get('lock'), mk.get('vmlck_kb_before'), mk.get('vmlck_kb_locked'), mk.get('vmlck_kb_after'),
            mk.get('rlimit_memlock')))
        if s:
            L.append('  at %s ms: before %s MB, slice %s MB, after %s MB (of 67.1 MB each); at %s ms: %s / %s / %s' % (
                s[0][0], s[0][2], s[0][3], s[0][4], s[-1][0], s[-1][2], s[-1][3], s[-1][4]))
        sl = s[-1][3] if s else None
        L.append('  L6 dies (memo-14): %s' % ('yes: lock failed' if (mk.get('lock') or {}).get('rc') != 0
                                            else 'yes: slice lost' if sl is not None and sl < 60 else 'no'))
    L.append('')
    L.append('## Gate pass rates over all models (60 s rests)')
    tb = sum(g[0] for g in gates.values())
    te = sum(g[1] for g in gates.values())
    tn = sum(g[2] for g in gates.values())
    L.append('Bonnie %d of %d (%s); Ebony %d of %d (%s)' % (tb, tn, f(tb / tn, 2) if tn else '-', te, tn,
                                                         f(te / tn, 2) if tn else '-'))
    return '\n'.join(L)


def selftest():
    def samples(want, rss_kb, h=0.85, cap=(2419, 2841), plugged=False):
        return [[5000 * k, h, cap[0], cap[1], 30.0, plugged, rss_kb[k], 3000, want[k], 40, 30] for k in range(len(want))]
    mem = [{'Cached': 4000000, 'MemAvailable': 3000000, 'SwapFree': 0}, {'Cached': 3000000, 'MemAvailable': 2500000, 'SwapFree': 300000}]
    flat = [3300] * 13
    slope = [3300 - 100 * k for k in range(13)]
    step = [3300] * 6 + [2000] * 7
    def run(i, k, want, rss, **kw):
        r = {'id': 'yi15-6b_r78_%s' % k, 'model': 'yi15-6b', 'rest_s': 60, 'rest_samples': samples(want, rss),
             'rest_meminfo': mem, 'rest_zram': ['4000000000 1000000000', '4100000000 1000000000'],
             'decode_tps': 5.0 + i, 'ttft_ms': 20000, 'wait_lost_mb': 3300 - want[-1], 'proc_count': {'pids': 3},
             'want_embd_mb': 2, 'c2': ['c2-io-blk run=x inblock=0/0/%d' % (400000 if 'off' in k else 0)],
             'gate_bonnie': {'valid': True}, 'gate_ebony': {'class': 'ok' if 'on' in k else 'not_resident'}}
        r.update(kw)
        return r
    rows = [
        run(0, 'b2on', flat, [3300 * 1024] * 13, recover={'arm': 'touch', 'want_mb': 3300, 'before_mb': 3300, 'after_mb': 3300,
                                                         'ms': 300, 'mb_per_s': 0.0, 'start_share': 1.0},
            c2=['c2-io-blk run=x inblock=0/0/0', 'c2-touch run=x pass=1 final=0 src=want at_ms=3000 set=1 pages=800000 ms=200.0 cpu=1 majflt=0 minflt=1 sum=0',
                'c2-touch run=x pass=2 final=1 src=want at_ms=6000 set=1 pages=800000 ms=100.0 cpu=1 majflt=5 minflt=1 sum=0']),
        run(1, 'b2off_hold', slope, [0] * 13, recover={'arm': 'hold', 'want_mb': 3300, 'before_mb': 2100, 'after_mb': 2600,
                                                       'ms': 5000, 'mb_per_s': 100.0, 'start_share': 0.79},
            hold_stats={'advise_calls': 100, 'inblock': 100000}),
        run(2, 'b2off_chunk', step, [0] * 13, recover={'arm': 'chunk', 'want_mb': 3300, 'before_mb': 2000, 'after_mb': 3200,
                                                       'ms': 1200, 'mb_per_s': 1000.0, 'start_share': 0.97},
            hold_stats={'advise_calls': 10000, 'inblock': 2400000}),
        run(3, 'b2on', flat, [3300 * 1024] * 13, recover={'arm': 'touch', 'want_mb': 3300, 'before_mb': 3300, 'after_mb': 3300,
                                                         'ms': 300, 'mb_per_s': 0.0, 'start_share': 1.0}),
        {'id': 'yi15-6b_r78_profnw', 'model': 'yi15-6b', 'decode_tps': 4.0, 'ttft_ms': 21000,
         'tok_io': [[0, 0, 0, 3300, 3300, 50], [300, 100000, 400], [600, 100100, 401]] + [[900 + 160 * k, 100100, 401] for k in range(6)]
                   + [[2000, 100100, 401, 3300, 3300, 60]], 'c2': []},
        {'id': 'yi15-6b_r78_r15', 'model': 'yi15-6b', 'rest_s': 15, 'rest_samples': samples([3300, 3200, 3100, 3000], [0] * 4),
         'wait_lost_mb': 300, 'decode_tps': 4.5, 'ttft_ms': 22000, 'c2': [], 'gate_bonnie': {'valid': True}, 'gate_ebony': {'class': 'short'}},
        {'id': 'yi15-6b_r78_mlock', 'model': 'yi15-6b', 'mlock': {'lock': {'addr': 1, 'rc': 0, 'errno': 0}, 'vmlck_kb_before': 0,
         'vmlck_kb_locked': 65536, 'vmlck_kb_after': 0, 'rlimit_memlock': {'soft': 67108864, 'hard': 67108864},
         'samples': [[0, 65536, 67, 67, 67, 3300, 0.9], [90000, 65536, 10, 67, 12, 2500, 0.8]]}},
    ]
    rep = {'kit': 'r41', 'app': '1.41.0+41', 'runs': rows,
           'models': {'yi15-6b': {'sha256_end': 'a', 'expected_sha256': 'a'}}}
    out = report(rep)
    assert curve(rows[1])[3] == 'slope' and curve(rows[2])[3] == 'step' and curve(rows[0])[3] == 'none', out
    assert 'shapes: step 1, slope 2, none 2' in out, out
    assert touch_passes(rows[0]) == (2, 300.0, 6553.6, 5), touch_passes(rows[0])
    assert dec_read_mb(rows[1]) == 204.8
    assert '| on | 2 | 0 | 0 | 0 |' in out and '| off | 2 | 1250 | 400 | 205 |' in out, out
    assert 'B2 kill lines (memo-14 §4) met: none' in out, out
    assert '| chunk | 1 | 2000 | 3200 | 1200 | 1000 | 0.970 | 10000 | 120 |' in out, out
    assert 'tokens with > 10 MB read: [1] (0.3 s' in out, out
    assert 'Bonnie valid 4 (1.00)' in out and "Ebony classes {'ok': 2, 'not_resident': 2}" in out, out
    assert 'L6 dies (memo-14): no' in out and 'Bonnie 4 of 4 (1.00); Ebony 2 of 4 (0.50)' in out, out
    assert 'r15: wait_lost_mb 300' in out, out
    print('selftest r78 ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        print(report(json.load(open(sys.argv[1]))))
