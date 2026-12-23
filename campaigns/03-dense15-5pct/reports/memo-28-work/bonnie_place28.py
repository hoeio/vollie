#!/usr/bin/env python3
"""memo-28 lane C (Bonnie): placement evidence in every device report. *device* data read on the host; no run, no model.
Run from the repository root: python3 -I -B campaigns/03-dense15-5pct/reports/memo-28-work/bonnie_place28.py
Part A: decode runs (research kits): core_ctl state before/after each run, c2-pool (mask sets, failures, sched_getcpu
        histogram at graph starts), c2-sched (run-queue wait), thread_samples, clk_1hz; joined with decode_tps.
Part B: probe kits: pinned=, cpu_ok=, thr= (off/checks@cpu), canary spin*_pin / spin*_at, d_thr, off_reps.
Big cores: A78 = cpus 4-6, X1 = cpu 7."""
import json, re, glob, os, statistics as S, collections as C
DIRS = ['reports/device', 'campaigns/02-25toks-5pct/reports/device', 'campaigns/03-dense15-5pct/reports/device']
files = sorted(f for d in DIRS for f in glob.glob(d + '/*.json'))

def lines(o, out):
    if isinstance(o, str): out.extend(o.split('\n'))
    elif isinstance(o, dict):
        for v in o.values(): lines(v, out)
    elif isinstance(o, list):
        for v in o: lines(v, out)
    return out

def isolated(core):                      # cpus with "Isolated: 1" in core_ctl global_state (same text under every policy)
    if not core: return None
    for k in ('core_ctl0', 'core_ctl4', 'core_ctl7'):
        g = core.get(k)
        if isinstance(g, dict) and 'global_state' in g:
            return [int(c) for c, i in re.findall(r'CPU: (\d+)\n\tOnline: \d+\n\tIsolated: (\d)', g['global_state']) if i == '1']
    return None

def pool(c2):                            # last c2-pool line of the run: per worker (mask, sets, errs, {cpu: graphs})
    for l in reversed(c2 or []):
        if l.startswith('c2-pool'):
            w = []
            for tid, m, s, e, h in re.findall(r'w\d+=(\d+):0x([0-9a-f]+):s(\d+):e(\d+):(\S*)', l):
                w.append((int(m, 16), int(s), int(e), {int(a): int(b) for a, b in re.findall(r'c(\d+)=(\d+)', h)}))
            g = re.search(r'graphs=(\d+)/(\d+)', l)
            return w, (int(g.group(1)), int(g.group(2))) if g else (0, 0)
    return None, None

def sched(c2, phase='decode'):           # per worker (cpu us, run-queue wait us, voluntary, involuntary)
    for l in reversed(c2 or []):
        if l.startswith('c2-sched') and 'phase=' + phase in l:
            return [tuple(map(int, x)) for x in re.findall(r'w\d+=(-?\d+):(-?\d+):(-?\d+):(-?\d+)', l)]
    return None

def med(x): return S.median(x) if x else float('nan')

print('=' * 20, 'PART A: decode runs (research kits)')
allrows = []
for f in files:
    try: j = json.load(open(f))
    except Exception as e: print('unreadable', f, e); continue
    if not isinstance(j, dict) or not isinstance(j.get('runs'), list): continue
    rows = []
    for r in j['runs']:
        if not isinstance(r, dict): continue
        w, g = pool(r.get('c2'))
        if w is None and 'core_before' not in r: continue
        d = dict(file=os.path.basename(f), kit=j.get('kit'), pos=r.get('pos'), id=r.get('id'), model=r.get('model'), arm=r.get('arm'), phase=r.get('phase'),
                 tps=r.get('decode_tps'), heat=r.get('heat'), cap=r.get('cap_before'), batt=r.get('batt_c_before'), gate=r.get('gate_rule'),
                 iso_b=isolated(r.get('core_before')), iso_a=isolated(r.get('core_after')), w=w, g=g, sd=sched(r.get('c2')), sp=sched(r.get('c2'), 'prefill'))
        if w:
            d['errs'] = sum(x[2] for x in w)
            d['err_cpus'] = [c for x in w if x[2] for c in range(8) if x[0] == 1 << c]
            d['off'] = sum(n for x in w for c, n in x[3].items() if not x[0] >> c & 1)          # graph starts off the thread's mask
            d['small'] = sum(n for x in w for c, n in x[3].items() if c < 4)                   # graph starts on an A55
            d['dup'] = 0                                                                      # two workers seen mostly on the same cpu
            top = [max(x[3], key=x[3].get) for x in w if x[3]]
            d['dup'] = len(top) - len(set(top))
        ts = r.get('thread_samples') or []
        d['ts_small'] = sum(1 for s in ts for c in s[2:] if c < 4); d['ts_n'] = sum(len(s) - 2 for s in ts)
        d['ts_run'] = [s[1] for s in ts]
        ck = r.get('clk_1hz') or []
        d['x1_idle_s'] = sum(1 for s in ck[2:-1] if len(s) >= 7 and s[3] and s[3] <= 1000 and s[2] >= 1400)   # policy 7 at <= 1,000 MHz while policy 4 works
        d['clk_n'] = max(0, len(ck) - 3)
        rows.append(d)
    if not rows: continue
    allrows += rows
    n = len(rows); haspool = [d for d in rows if d['w']]; hascore = [d for d in rows if d['iso_b'] is not None]
    print('\n--', os.path.basename(f), 'kit', j.get('kit'), 'started', j.get('started'), '| runs', n, '| with c2-pool', len(haspool), '| with core_ctl', len(hascore))
    if hascore:
        big_b = [d for d in hascore if any(c >= 4 for c in d['iso_b'])]
        print('   core_ctl before the run: a big core isolated in %d of %d runs; which cpu: %s' % (len(big_b), len(hascore), dict(C.Counter(c for d in hascore for c in d['iso_b']))))
        print('   core_ctl after the run : %s' % dict(C.Counter(c for d in hascore for c in (d['iso_a'] or []))))
    if haspool:
        masks = C.Counter(','.join('%x' % x[0] for x in d['w']) for d in haspool)
        print('   masks:', dict(masks))
        e = [d for d in haspool if d['errs']]
        print('   runs with a failed sched_setaffinity (e>0): %d of %d; refused cpu: %s' % (len(e), len(haspool), dict(C.Counter(c for d in e for c in d['err_cpus']))))
        both = [d for d in e if d['iso_b'] is not None]
        if both:
            pc = [(c, c in d['iso_b']) for d in both for c in d['err_cpus']]
            print('     refusals by cpu, and how many of them had that cpu isolated in the sample before the run: %s' % {c: '%d of %d' % (sum(1 for a, b in pc if a == c and b), sum(1 for a, b in pc if a == c)) for c in sorted(set(a for a, _ in pc))})
        ne = [d for d in haspool if d['iso_b'] and any(c >= 4 for c in d['iso_b']) and not d['errs']]
        print('     runs with a big core isolated before and no failure: %d' % len(ne))
        print('   graph starts off the mask: %d of %d (runs with any: %d; with more than 1: %d); on an A55: %d; runs with two workers on one cpu: %d' % (
            sum(d['off'] for d in haspool), sum(sum(x[3].values()) for d in haspool for x in d['w']), sum(1 for d in haspool if d['off']),
            sum(1 for d in haspool if d['off'] > 1), sum(d['small'] for d in haspool), sum(1 for d in haspool if d['dup'])))
    print('   thread_samples (decode, running DartWorker threads): %d of %d on an A55; clk_1hz seconds with policy 7 <= 1,000 MHz while policy 4 >= 1,400: %d of %d' % (
        sum(d['ts_small'] for d in rows), sum(d['ts_n'] for d in rows), sum(d['x1_idle_s'] for d in rows), sum(d['clk_n'] for d in rows)))

print('\n' + '=' * 20, 'PART A2: does it reach decode? per kit and model, scored-phase runs with c2-pool')
def grp(d): return (d['kit'], d['file'][-21:-5], d['model'], d['arm'])
G = C.defaultdict(list)
for d in allrows:
    if d['w'] and d['tps'] and d['phase'] != 'warmup': G[grp(d)].append(d)
print('kit file model arm | n | tps median min max | runs off>1 | tps median clean / off>1 | corr(tps, decode max run-queue wait ms/token) | wait ms/token median, max | x1 idle s')
tot = C.Counter()
for k, v in sorted(G.items(), key=lambda kv: str(kv[0])):
    if len(v) < 4: continue
    t = [d['tps'] for d in v]; cl = [d['tps'] for d in v if d['off'] <= 1]; of = [d['tps'] for d in v if d['off'] > 1]
    wq = []
    for d in v:
        sd, g = d['sd'], d['g']
        wq.append(max(x[1] for x in sd) / 1e3 / max(1, g[1]) if sd and g and all(x[1] >= 0 for x in sd) else float('nan'))
    ok = [(a, b) for a, b in zip(t, wq) if b == b]
    cor = float('nan')
    if len(ok) >= 4 and S.pstdev([a for a, _ in ok]) > 0 and S.pstdev([b for _, b in ok]) > 0:
        ma, mb = S.mean(a for a, _ in ok), S.mean(b for _, b in ok)
        cor = sum((a - ma) * (b - mb) for a, b in ok) / (len(ok) * S.pstdev([a for a, _ in ok]) * S.pstdev([b for _, b in ok]))
    tot['runs'] += len(v); tot['off'] += len(of)
    print('%s %s %-10s %-6s | %2d | %6.2f %6.2f %6.2f | %2d | %6.2f / %6.2f | %5.2f | %5.2f %5.2f | %d' % (k[0], k[1], k[2], k[3], len(v), med(t), min(t), max(t), len(of), med(cl), med(of), cor,
          med([b for _, b in ok]), max([b for _, b in ok] or [float('nan')]), sum(d['x1_idle_s'] for d in v)))
print('scored-phase runs with c2-pool: %d; with more than one graph start off the mask: %d' % (tot['runs'], tot['off']))

print('\n' + '=' * 20, 'PART A3: the failed pin in decode runs: where does the refused thread run, and what does it cost?')
for d in allrows:
    if d['w'] and d['errs']:
        print('%s pos=%s %s tps=%s iso_before=%s iso_after=%s refused=%s hist=%s prefill_wq_ms=%s' % (d['kit'], d['pos'], d['id'], '%.2f' % d['tps'] if d['tps'] else None, d['iso_b'], d['iso_a'], d['err_cpus'],
              ' '.join('%x:s%d:e%d:%s' % (x[0], x[1], x[2], ','.join('c%d=%d' % kv for kv in sorted(x[3].items()))) for x in d['w']),
              '/'.join('%.0f' % (x[1] / 1e3) for x in d['sp']) if d['sp'] else None))

print('\n' + '=' * 20, 'PART A5: R73 to R81 (single-cpu masks 0x10,0x20,0x40,0x80): decode time against run-queue wait, within model and arm')
# ms per token = 1000 / decode_tps; wait = c2-sched decode run-queue wait per token (largest thread, and the sum over the four); niv = involuntary switches per token (sum)
import importlib.util
def ols(x, y):
    mx, my = S.mean(x), S.mean(y); sxx = sum((a - mx) ** 2 for a in x)
    return (sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx if sxx else float('nan'))
for kits in (('r42',), ('r43',), ('r44',), ('r45',), ('r42', 'r43', 'r44', 'r45'), ('r28', 'r30', 'r31')):
    dx, dy, ds, dn, waits, share = [], [], [], [], [], []
    for k, v in G.items():
        if k[0] not in kits or len(v) < 4: continue
        pts = []
        for d in v:
            sd, g = d['sd'], d['g']
            if not sd or not g or not g[1] or any(x[1] < 0 for x in sd): continue
            pts.append((1000 / d['tps'], max(x[1] for x in sd) / 1e3 / g[1], sum(x[1] for x in sd) / 1e3 / g[1], sum(x[3] for x in sd) / g[1]))
        if len(pts) < 4: continue
        m = [S.median(p[i] for p in pts) for i in range(4)]
        for p in pts:
            dy.append(p[0] - m[0]); dx.append(p[1] - m[1]); ds.append(p[2] - m[2]); dn.append(p[3] - m[3]); waits.append(p[1]); share.append(p[1] / p[0])
    if len(dx) < 8: continue
    print('kits %-16s runs %3d | max-thread wait ms/token: median %.2f mean %.2f p90 %.2f max %.2f | wait / token time: median %.4f mean %.4f | slope of ms/token on max-thread wait %.2f, on summed wait %.2f | ms/token per involuntary switch %.3f'
          % ('+'.join(kits), len(dx), med(waits), S.mean(waits), sorted(waits)[int(0.9 * len(waits))], max(waits), med(share), S.mean(share), ols(dx, dy), ols(ds, dy), ols(dn, dy)))

print('\n' + '=' * 20, 'PART A6: R81 base arm, memo-23 slow tokens (> 1.10 x the run median, tokens 2 to 32) against the run\'s placement fields')
try:
    sp = importlib.util.spec_from_file_location('p', 'tools/c3_decode_parse.py'); P = importlib.util.module_from_spec(sp); sp.loader.exec_module(P)
    j = json.load(open('reports/device/vollie-research-r45-2026-12-08T1445.json'))
    print('run | tps | slow tokens | their excess ms per metric token | wait ms/token max-thread, sum | involuntary switches per token | graph starts off mask | refused pins | isolated before | per-token fields available: %s' % j.get('tok_fields'))
    xs, ys = [], []
    for r in j['runs']:
        if r.get('phase') == 'warmup' or not r.get('decode_tps') or r.get('arm') not in ('base', 'm17'): continue
        t = [x for x in P.toks81(r) if 2 <= x['tok'] <= 32]
        m = S.median(x['us'] for x in t); slow = [x for x in t if x['us'] > 1.10 * m]
        ex = sum(x['us'] - m for x in slow) / 1e3 / 32
        w, g = pool(r.get('c2')); sd = sched(r.get('c2'))
        wm = max(x[1] for x in sd) / 1e3 / g[1]; ws = sum(x[1] for x in sd) / 1e3 / g[1]
        xs.append(wm); ys.append(ex)
        print('%-22s %5.2f | %2d | %5.2f | %5.2f %5.2f | %5.1f | %d | %d | %s' % (r['id'] + '.' + str(r.get('rep')), r['decode_tps'], len(slow), ex, wm, ws, sum(x[3] for x in sd) / g[1],
              sum(n for x in w for c, n in x[3].items() if not x[0] >> c & 1), sum(x[2] for x in w), isolated(r.get('core_before'))))
    mx, my = S.mean(xs), S.mean(ys)
    print('36 runs: corr(slow-token excess, max-thread wait) = %.2f; slope %.2f ms of excess per ms of wait; mean excess %.2f, mean wait %.2f ms per token'
          % (sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / (len(xs) * S.pstdev(xs) * S.pstdev(ys)), ols(xs, ys), my, mx))
except Exception as e:
    print('skipped:', repr(e))

print('\n' + '=' * 20, 'PART A4: core_ctl settings seen (policy 4 = A78 x3, policy 7 = X1)')
seen = C.Counter()
for f in files:
    try: j = json.load(open(f))
    except Exception: continue
    for r in (j.get('runs') or []) if isinstance(j, dict) else []:
        cb = r.get('core_before') if isinstance(r, dict) else None
        if cb:
            for p in ('core_ctl4', 'core_ctl7'):
                c = cb.get(p)
                if isinstance(c, dict):
                    seen[(p, 'enable=%s min=%s max=%s up=%s down=%s task_thres=%s offline_delay_ms=%s' % tuple(c.get(k) for k in ('enable', 'min_cpus', 'max_cpus', 'busy_up_thres', 'busy_down_thres', 'task_thres', 'offline_delay_ms')))] += 1
            seen[('sysfs isolated', repr(cb.get('isolated')))] += 1; seen[('online', repr(cb.get('online')))] += 1
            for p in ('core_ctl4', 'core_ctl7'):
                c = cb.get(p)
                if isinstance(c, dict): seen[(p + ' need/active before', '%s/%s' % (c.get('need_cpus'), c.get('active_cpus')))] += 1
for k, n in sorted(seen.items()): print('  %5d  %s: %s' % (n, k[0], k[1]))

print('\n' + '=' * 20, 'PART B: probe kits')
for f in files:
    try: j = json.load(open(f))
    except Exception: continue
    L = [l for l in lines(j, []) if 'c3-probe:' in l or 'cpu-bench' in l]
    if not L: continue
    st = C.Counter(); who = C.Counter(); ex = []
    for l in L:
        blk = ' '.join(l.split()[1:3]) if 'c3-probe:' in l else 'cpu-bench'
        m = re.search(r'cpu_ok=(\d+)/(\d+)', l)
        if m:
            st['cpu_ok cells'] += 1
            if m.group(1) != m.group(2): st['cpu_ok cells with a worker off'] += 1; who[blk] += 1
        m = re.search(r' thr=(\S+)', l)
        if m and m.group(1) != 'none':
            for cpu, off, chk, oth in re.findall(r'(\d+):[\d.\-]+:-?\d+:-?\d+:(-?\d+)/(-?\d+)@(-?\d+)', m.group(1)):
                st['thr threads'] += 1
                if int(off) > 0:
                    st['thr threads with off-core checks'] += 1; st['thr off cpu=%s' % cpu] += 1
                    st['thr off, all checks off'] += int(off) == int(chk); st['thr off, last seen on an A55'] += 0 <= int(oth) < 4
        for name, p, a in re.findall(r'(spin7|spin4|c5)_pin=(\d) \1_at=(-?\d+)', l):
            want = {'spin7': 7, 'spin4': 4, 'c5': 5}[name]
            st[name + ' canaries'] += 1
            if p == '0': st[name + ' pin refused'] += 1
            elif int(a) != want: st[name + ' pin accepted, thread elsewhere'] += 1
            if int(a) != want: st[name + ' at an A55'] += 0 <= int(a) < 4
        for cpu, p in re.findall(r'cpu=(\d) pinned=(\d)', l):
            st['pinned= lines'] += 1
            if p == '0': st['pinned=0 cpu=%s' % cpu] += 1
        m = re.search(r'd_thr=(\S+)', l)
        if m and 'r84d cold' in l:
            st['d_cold cells'] += 1
            pr = [tuple(map(int, x.split('>'))) for x in m.group(1).split(',')]
            if any(a != 4 + i or b != 4 + i for i, (a, b) in enumerate(pr)): st['d_cold cells off 4,5,6,7'] += 1; ex.append(m.group(1))
        m = re.search(r'off_reps=(\d+)', l)
        if m: st['d_hot cells'] += 1; st['d_hot cells with off reps'] += int(m.group(1)) > 0
    if st:
        print('\n--', os.path.basename(f), j.get('kit'), j.get('started'))
        for k, n in st.items(): print('   %-45s %d' % (k, n))
        if who: print('   cells with cpu_ok short, by block:', dict(who))
        if ex: print('   d_cold placements (start>end per thread):', dict(C.Counter(ex)))

print('\n' + '=' * 20, 'PART A7: who waits? decode run-queue wait by worker index (w0 = the calling Dart thread, cpu 4), R78 to R81, scored runs; and the other DartWorker threads')
agg = C.defaultdict(lambda: [0.0, 0.0, 0, 0.0]); top = C.Counter()
for d in allrows:
    if d['kit'] in ('r42', 'r43', 'r44', 'r45') and d['sd'] and d['g'] and d['g'][1] and d['tps'] and d['phase'] != 'warmup' and len(d['sd']) == 4:
        for i, x in enumerate(d['sd']):
            a = agg[i]; a[0] += x[1] / 1e3 / d['g'][1]; a[1] += x[3] / d['g'][1]; a[2] += 1; a[3] += x[0] / 1e3 / d['g'][1]
        top[max(range(4), key=lambda i: d['sd'][i][1])] += 1
for i in sorted(agg):
    a = agg[i]; print('  w%d (cpu %d): mean wait %.2f ms/token, involuntary switches %.1f per token, on-cpu %.1f ms/token, runs %d, the run\'s largest waiter in %d' % (i, 4 + i, a[0] / a[2], a[1] / a[2], a[3] / a[2], a[2], top[i]))
oth = C.Counter(); nice = C.Counter(); nr = 0
for f in files:
    try: j = json.load(open(f))
    except Exception: continue
    if not isinstance(j, dict) or j.get('kit') not in ('r42', 'r43', 'r44', 'r45'): continue
    for r in j.get('runs') or []:
        w, _ = pool(r.get('c2')); wa = r.get('workers_after')
        if not w or not wa: continue
        tids = set(int(t) for t in re.findall(r'w\d+=(\d+):', [l for l in r['c2'] if l.startswith('c2-pool')][-1])); nr += 1
        for t in wa:
            if t[0] not in tids: oth['cpu %d' % t[4]] += 1; nice[t[1]] += 1
print('  DartWorker threads that are not pool threads, sampled after each of %d runs: last cpu %s; nice %s' % (nr, dict(sorted(oth.items())), dict(nice)))
