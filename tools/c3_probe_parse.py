# Campaign 3: tabulates a c3 probe report (kit r29, "Save c3 probe to Downloads"; patches/llama.cpp-c3/0001-probe; and
# 0002-d-rows: the per-block "hdr" lines (D3) and the "p2d" rows (D2); kit r32, 0003-r72-rows: the R72 rows a, l1, l4,
# l2/l3, l5, l6, l7, anon and x2r / x2info, under "R72 rows"; per-thread labels M / U / P / C on l1-l4, see thr_labels; kit r34,
# 0005-x3-gpu-probe: the R74 x3 blocks x3b / x3g / x3c / x3r under "R74 x3 GPU lane", see x3report; kit r35, 0007-x4-join-probe:
# the R75 x4 blocks x4i / x4a / x4b / x4f / x4c / x4d / x4e / x4s / x4r under "R75 x4 GPU join", see x4report; x3-tagged lines
# printed inside an x4 block (build, load, identity, alone, cond) are reported there, not under R74); kit r36, 0008-x4f-fix:
# x4 la dl= / stopped_at= / flush_recovered=, the x4f no-flush check (x4 la nf), x4 dl per block, x4 pin (x4i), x4 hang and the
# block's 'hang' flag (the app's per-block timeout); kit r37, 0009-r37-cells: the R76 blocks x4sc / x4sg / x4sh under "R76", see r37report;
# kit r38, 0012-r38-cells: the R77 blocks udk1 / udr1 / y1bd (the 'ud' lines and their 'x4 <blk> can' canaries) under "R77", see r38report.
# kit r46, 0027-r46-lane-probe: the R83 blocks r46a / r46b / r46c0-9 (the 'r46' lines) under "R83", see r46report.
# kit r48, 0029-r84-strip-fix + 0030: R84 (v2 kernels, r83 / r83m attribution, per-dispatch cap; no block C) under "R84", see r48report.
# kit r50, 0031-r84-q6k-head: R84 amendment 2's block C (block r84c, the 'r84' lines, the Q6_K output head) under "R84 C", see r84report;
# a report without block r84c prints exactly what it printed before.
# kit r51, 0033-r84d-b1s: R84 amendment 3's block D (block r84d, the 'r84d' lines, the CPU b1s microbench: D-ID, D-HOT, D-COLD) under
# "R84 D", see r84dreport; a report without block r84d prints exactly what it printed before.
# kit r52, 0036-r86-lane-parts: R86 part 1's blocks r86k / r86z / r86p / r86j (the 'r86' lines: K GPU column kernels, Z CPU strips, P GPU and
# CPU together, J padded join chain) under "R86", see r86report; data only, it scores nothing; a report without them prints as before.
# kit r54, 0039-r87-probe (+ 0038): R87's blocks r87s / r87g / r87z and the lane cell l31 (one block per subject, its 'subject' field) under
# "R87", see r87report; void rules are columns of its tables; a report without them prints as before.
# kit r55, 0040-r88-probe: R88's blocks r88j (done-flag join) and r88w (two-column kernels) under "R88", see r88report; the lines of
# prereg/R88-done-flag-join-two-column-kernels.md are applied as printed beside them; a report without them prints as before.
# usage: python3 -I tools/c3_probe_parse.py <vollie-c3probe-r29-*.json>      python3 -I tools/c3_probe_parse.py --selftest
# Every number it prints is *device* (from the phone's lines); the ratios are arithmetic on them. A cell whose workers did
# not all stay on their cpu (cpu_ok < n) is marked '*' and should not be used for a claim.
import json, os, re, statistics, sys


def kv(line):
    """'c3-probe: p2 kern=read cores=4-6 gbs=1.0 ...' -> ('p2', {'kern': 'read', ...})"""
    body = line.split('c3-probe:', 1)[1].split()
    return body[0], dict(t.split('=', 1) for t in body[1:] if '=' in t)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse(rep):
    out = {'p2': [], 'p2hot': [], 'p2col': [], 'p2col_id': None, 'x1': [], 'x2': [], 'x1gpu': [], 'p1': [], 'p1_info': {},
           'p2d': [], 'p2d_id': None, 'hdr': [], 'r32': {t: [] for t in R32}, 'x3': [], 'x4': [], 'ud': [], 'r46': [], 'blk46': [], 'r84': [], 'blk84': [], 'r84d': [], 'blk84d': [], 'r86': [], 'blk86': [], 'r87': [], 'blk87': [], 'r88': [], 'blk88': [],
           'gates': [], 'errors': [], 'meta': {k: rep.get(k) for k in ('kit', 'app', 'started', 'label', 'session_label',
                                                                          'deep_sleeping_list', 'stopped_early', 'model_unloaded')}}
    for b in rep.get('blocks', []):
        g = b.get('gate', {})
        out['gates'].append((b.get('block'), g.get('timeout'), (g.get('series') or [[None, None]])[-1], b.get('ms'), b.get('rc')))
        if 'error' in b:
            out['errors'].append('%s: %s' % (b.get('block'), b['error']))
        if b.get('hang'):   # kit r36: the app's per-block timeout; lines are what the block wrote to x4-live-<blk>.txt
            out['errors'].append('%s: hung (block did not return; lines from the live file)' % b.get('block'))
        if str(b.get('block', '')).startswith('r46'):   # kit r46: per-block power state for R83's voids
            pw = b.get('power_before') or {}
            out['blk46'].append({'block': b.get('block'), 'plugged': b.get('plugged_before'), 'power_save': pw.get('powerSave') is True or (isinstance(pw.get('lowPower'), int) and pw['lowPower'] > 0),
                                 'gate_timeout': g.get('timeout'), 'error': b.get('error'), 'hang': b.get('hang'), 'lines': len(b.get('lines', []))})
        if b.get('block') == 'r84c':   # kit r50: block C of R84 amendment 2
            pw = b.get('power_before') or {}
            out['blk84'].append({'block': 'r84c', 'plugged': b.get('plugged_before'), 'power_save': pw.get('powerSave') is True or (isinstance(pw.get('lowPower'), int) and pw['lowPower'] > 0),
                                 'gate_timeout': g.get('timeout'), 'error': b.get('error'), 'hang': b.get('hang'), 'lines': len(b.get('lines', []))})
        if b.get('block') == 'r84d':   # kit r51: block D of R84 amendment 3
            pw = b.get('power_before') or {}
            out['blk84d'].append({'block': 'r84d', 'plugged': b.get('plugged_before'), 'power_save': pw.get('powerSave') is True or (isinstance(pw.get('lowPower'), int) and pw['lowPower'] > 0),
                                  'gate_timeout': g.get('timeout'), 'error': b.get('error'), 'hang': b.get('hang'), 'lines': len(b.get('lines', []))})
        if str(b.get('block', '')).startswith('r86'):   # kit r52: R86 part 1
            pw = b.get('power_before') or {}
            out['blk86'].append({'block': b.get('block'), 'plugged': b.get('plugged_before'), 'power_save': pw.get('powerSave') is True or (isinstance(pw.get('lowPower'), int) and pw['lowPower'] > 0),
                                 'gate_timeout': g.get('timeout'), 'error': b.get('error'), 'hang': b.get('hang'), 'lines': len(b.get('lines', []))})
        b88 = str(b.get('block', '')).startswith('r88')   # kit r55: R88 blocks, same line form as R87's, kept apart
        b87 = b88 or str(b.get('block', '')).startswith('r87') or b.get('block') == 'l31'   # kit r54: R87 blocks; l31 once per subject
        n87 = 'l31:%s' % b['subject'] if b.get('block') == 'l31' and b.get('subject') else b.get('block')
        k87 = 'r88' if b88 else 'r87'
        if b87:
            pw = b.get('power_before') or {}
            out['blk' + k87[1:]].append({'block': b.get('block'), 'name': n87, 'plugged': b.get('plugged_before'), 'power_save': pw.get('powerSave') is True or (isinstance(pw.get('lowPower'), int) and pw['lowPower'] > 0),
                                 'gate_timeout': g.get('timeout'), 'error': b.get('error'), 'hang': b.get('hang'), 'lines': len(b.get('lines', [])), 'skipped': b.get('skipped')})
        for line in b.get('lines', []):
            if 'c3-probe:' not in line:
                continue
            tag, f = kv(line)
            if b87 and tag != 'hdr' and line.split('c3-probe:', 1)[1].split()[1:2] != ['end']:   # 'r87 s cell ...' -> 's_cell'; 'l31 mem ...' -> 'l31_mem'
                w = line.split('c3-probe:', 1)[1].split(); n = 1
                while n < len(w) and '=' not in w[n]:
                    n += 1
                out[k87].append(('_'.join(w[1:n]) if tag == k87 else '_'.join(w[0:n]), f, n87))
                if 'error' in f:
                    out['errors'].append(' '.join(w))
                continue
            if line.split('c3-probe:', 1)[1].split()[1:2] == ['end']:
                out['meta']['%s_s' % tag] = f.get('s')
            elif str(b.get('block', '')).startswith('r86') and tag != 'hdr':   # kit r52: 'r86 z cold image ...' -> 'z_cold_image'; 'r46 therm' -> 'r46_therm'
                w = line.split('c3-probe:', 1)[1].split(); n = 1
                while n < len(w) and '=' not in w[n]:
                    n += 1
                out['r86'].append(('_'.join(w[1:n]) if tag == 'r86' else '_'.join(w[0:n]), f, b.get('block')))
                if 'error' in f:
                    out['errors'].append(' '.join(w))
            elif b.get('block') == 'r84d' and tag != 'hdr':   # kit r51: 'r84d hot sum ...' -> 'hot_sum'; 'r46 therm' -> 'therm'
                w = line.split('c3-probe:', 1)[1].split()
                out['r84d'].append((w[1] + ('_' + w[2] if len(w) > 2 and '=' not in w[2] else ''), f))
                if 'error' in f:
                    out['errors'].append(' '.join(w))
            elif 'error' in f:
                out['errors'].append(' '.join(line.split('c3-probe:', 1)[1].split()))
            elif tag == 'r84' or (tag == 'r46' and b.get('block') == 'r84c'):   # kit r50: 'r84 c cell ...' -> 'cell'; r46 build / therm lines of r84c
                w = line.split('c3-probe:', 1)[1].split()
                out['r84'].append((w[2] if tag == 'r84' and len(w) > 2 and w[1] == 'c' and '=' not in w[2] else w[1], f))
            elif tag == 'r46':   # kit r46: 'r46 a cell ...' -> ('a_cell', f, block); 'r46 b rep=0 ...' -> ('b', ...)
                w = line.split('c3-probe:', 1)[1].split()
                out['r46'].append((w[1] + ('_' + w[2] if len(w) > 2 and '=' not in w[2] else ''), f, b.get('block')))
            elif tag == 'hdr':
                out['hdr'].append((b.get('block'), line.split('c3-probe:', 1)[1].split()[1], f))
            elif tag == 'p2d' and 'k1_keep100' in f:
                out['p2d_id'] = f
            elif tag == 'p2col' and 'col_exact' in f:
                out['p2col_id'] = f
            elif tag == 'p1' and 'pass' in f:
                out['p1'].append(f)
            elif tag == 'p1':
                out['p1_info'].update(f)
            elif tag == 'ud' or (tag == 'x4' and line.split('c3-probe:', 1)[1].split()[1:3] in (['udk1', 'can'], ['udr1', 'can'], ['y1bd', 'can'])):   # kit r38
                w = line.split('c3-probe:', 1)[1].split()
                out['ud'].append(('can' if tag == 'x4' else w[1], f, b.get('block')))
            elif tag in ('x4', 'x4d') or (tag == 'x3' and str(b.get('block', '')).startswith('x4')):
                w = line.split('c3-probe:', 1)[1].split()
                kind = 'x4d_' + w[1] if tag == 'x4d' else w[1]
                if tag == 'x4' and kind in ('sc', 'sg', 'sh') and len(w) > 2 and '=' not in w[2]:   # kit r37: 'x4 sc arm ...' -> 'sc_arm'
                    kind += '_' + w[2]
                out['x4'].append((kind, f, b.get('block')))
            elif tag == 'x3':
                out['x3'].append((line.split('c3-probe:', 1)[1].split()[1], f, b.get('block')))
            elif tag in R32:
                out['r32'][tag].append((line.split('c3-probe:', 1)[1].split()[1], f))
            elif tag in out and isinstance(out[tag], list):
                out[tag].append(f)
    return out


R32 = ('a', 'l1', 'l4', 'l4sum', 'l2', 'l3', 'l5', 'l6', 'l7', 'anon', 'x2r', 'x2info')

# Four-way per-thread label (Ebony, R72 §11; replaces CPU / wall as the only check). One letter per condition met, in
# this order; the first is the thread's label, none = C:
#   M misplaced     on its pinned cpu in < 0.9 of the sched_getcpu checks (an affinity read-back is not in r33's lines)
#   U under-clocked the pinned cpu's policy sampled below 0.9 x its hardware maximum (lowest sample of mhz_range against
#                   cpuinfo_max_freq from max_mhz, else HW_MHZ); a lowered scaling_max_freq counts as under-clocked
#   P pre-empted    involuntary switches > NIV_HI in the cell, or CPU / wall < 0.9
#   C compute       none of the above
# The thresholds are this parser's defaults (calibration knobs, not pre-registered): change them here and say so.
HW_MHZ = {0: 1804, 4: 2419, 7: 2841}   # SD888 policies 0 / 4 / 7 (A55 / A78 / X1)
ON_MIN, CLK_MIN, CW_MIN, NIV_HI = 0.9, 0.9, 0.9, 50


def policy(cpu):
    return 7 if cpu >= 7 else 4 if cpu >= 4 else 0


def thr_labels(f):
    """[(cpu, flags, cpu_over_wall, nivcsw, on_share or None)] for a line with thr=cpu:cw:niv:nv[:off/chk@last],..."""
    hw = dict(HW_MHZ)
    for t in (f.get('max_mhz') or '').split(','):
        if t.startswith('p') and ':' in t:
            p, v = t[1:].split(':', 1)
            hw[int(p)] = int(v.split('/')[-1])
    lo = {}
    rng = f.get('mhz_range') or ''
    if '..' in rng:
        lo = dict(zip((0, 4, 7), (int(v) for v in rng.split('..')[0].split('/'))))
    out = []
    for t in f.get('thr', '').split(','):
        x = t.split(':')
        if len(x) < 4:
            continue
        cpu, cw, niv = int(x[0]), float(x[1]), int(x[2])
        on = None
        if len(x) >= 5 and '/' in x[4]:
            off, chk = (int(v) for v in x[4].split('@')[0].split('/'))
            on = (chk - off) / chk if chk > 0 else None
        flags = ''
        if on is not None and on < ON_MIN:
            flags += 'M'
        p = policy(cpu)
        if p in lo and hw.get(p, 0) > 0 and lo[p] < CLK_MIN * hw[p]:
            flags += 'U'
        if niv > NIV_HI or 0 <= cw < CW_MIN:
            flags += 'P'
        out.append((cpu, flags, cw, niv, on))
    return out


def labelstr(f):
    """'4:C,5:M,7:MU' (cpu:flags, C = compute)"""
    return ','.join('%d:%s' % (c, fl or 'C') for c, fl, *_ in thr_labels(f))


def labelled(rows):
    return [dict(f, labels=labelstr(f)) if 'thr' in f else f for f in rows]


def labelreport(r):
    """thread counts by tag, pinned cpu and label; the l3 per-thread rates against a clean single-thread reference"""
    cnt = {}
    for tag in ('l1', 'l2', 'l3', 'l4'):
        for k, f in r[tag]:
            for c, fl, *_ in thr_labels(f):
                key = (tag, c)
                cnt.setdefault(key, {'M': 0, 'U': 0, 'P': 0, 'C': 0, 'n': 0})
                cnt[key][(fl or 'C')[0]] += 1
                cnt[key]['n'] += 1
    if not cnt:
        return []
    L = ['\nPer-thread labels (first condition met: M misplaced, U under-clocked, P pre-empted, C compute; thresholds in the parser)',
         '| tag | pinned cpu | threads | M | U | P | C |', '|---|---|---|---|---|---|---|']
    for (tag, c), d in sorted(cnt.items()):
        L.append('| %s | %d | %d | %d | %d | %d | %d |' % (tag, c, d['n'], d['M'], d['U'], d['P'], d['C']))
    ref = {}
    for k, f in r['l3']:
        lab = thr_labels(f)
        if len(lab) == 1 and not lab[0][1]:
            ref.setdefault(policy(lab[0][0]), num(f['per_thread_gw_per_s'].split(':')[1]))
    rows = []
    for k, f in r['l3']:
        lab = {c: fl or 'C' for c, fl, *_ in thr_labels(f)}
        for t in f.get('per_thread_gw_per_s', '').split(','):
            c, v = int(t.split(':')[0]), num(t.split(':')[1])
            rf = ref.get(policy(c))
            rows.append('| %s | %d | %s | %.3f | %s | %s |' % (f['set'], c, lab.get(c, '-'), v, '%.3f' % rf if rf else '-', '%.3f' % (v / rf) if rf else '-'))
    if rows:
        L += ['\nL3 per thread against its cluster reference (the first single-thread l3 cell labelled C on that cluster; - = none)',
              '| set | cpu | label | G weights/s | reference | ratio |', '|---|---|---|---|---|---|'] + rows
    return L


def table(L, rows, cols):
    """markdown table of the given fields; '*' after a cell whose workers left their cpu"""
    L.append('| ' + ' | '.join(cols) + ' |'); L.append('|' + '---|' * len(cols))
    for f in rows:
        L.append('| ' + ' | '.join(str(f.get(c, '')) for c in cols) + ' |' + (' *' if 'cpu_ok' in f and okmark(f) else ''))


def r32report(r):
    """kit r32 (R72): every row as printed by the phone, plus the ratios the plan reads (k1m4 / k1 = L1x; type / Q4_0)"""
    if not any(r.values()):
        return []
    L = ['\nR72 rows (kit r32; numbers *device*, ratios arithmetic on them)']
    for f in [f for k, f in r['x2info']]:
        L.append('  x2info: ' + ', '.join('%s=%s' % kv_ for kv_ in f.items()))
    for k, f in r['x2r']:
        L.append('  x2r (-cl-opt-disable) kern %s: %s GB/s' % (f.get('kern'), f.get('gbs')))
    if r['a']:
        L.append('\nanchors (R69 code)'); table(L, [f for k, f in r['a']], ['kern', 'cores', 'gbs', 'ns_per_w', 'cpu_ok', 'mhz'])
    ids = [f for k, f in r['l1'] if k == 'identity']
    for f in ids:
        L.append('  l1 identity k_in=%s keep=%s: k1=%s k1m=%s k1m4=%s' % (f['k_in'], f['keep'], f['k1'], f['k1m'], f['k1m4']))
    cells = [f for k, f in r['l1'] if k != 'identity' and 'kern' in f]
    if cells:
        L.append('\nL1: k = ns per touched weight / stock (mean of before and after), same shape, regime and cpu')
        table(L, labelled(cells), ['k_in', 'regime', 'cpu', 'kern', 'keep', 'd', 'k', 't_vs_stock', 'gbs', 'drift', 'cpu_ok', 'labels', 'mhz_range'])
        by = {}
        for f in cells:
            by[(f['k_in'], f['regime'], f['cpu'], f['keep'], f['kern'])] = num(f['k'])
        L.append('\nL1x = k1m4 / k1 and k1m / k1, same cell')
        L.append('| k_in | regime | cpu | keep | k1m / k1 | k1m4 / k1 |'); L.append('|---|---|---|---|---|---|')
        for (ki, rg, cp, kp, kn), v in by.items():
            if kn == 'k1' and v:
                a, b = by.get((ki, rg, cp, kp, 'k1m')), by.get((ki, rg, cp, kp, 'k1m4'))
                L.append('| %s | %s | %s | %s | %s | %s |' % (ki, rg, cp, kp, '%.3f' % (a / v) if a else '-', '%.3f' % (b / v) if b else '-'))
    for f in [f for k, f in r['l4'] if k == 'identity']:
        L.append('  l4 identity %s keep %s: k1=%s k1m=%s (layer %s MB, rule reads %s MB)' % (f['subj'], f['keep'], f['k1'], f['k1m'], f['layer_mb'], f['rule_layer_mb']))
    if r['l4sum']:
        L.append('\nL4 (ABBA means; body_ms = ms per layer x layers)')
        table(L, labelled([f for k, f in r['l4'] if 'arm' in f and f.get('arm') != 'ggml_stock']), ['subj', 'arm', 'pos', 'set', 'ms_per_layer', 'cpu_ok', 'labels', 'mhz_range', 'max_mhz'])
        table(L, [f for k, f in r['l4sum']], ['subj', 'set', 't_stock', 't_k1', 't_k1m', 'k1_vs_stock', 'k1m_vs_stock', 'body_ms_stock', 'body_ms_k1', 'body_ms_k1m'])
        table(L, [f for k, f in r['l4'] if f.get('arm') == 'ggml_stock'], ['subj', 'arm', 'buft', 'set', 'ms_per_layer', 'body_ms', 'gbs', 'proc_cpu_over_wall', 'proc_nivcsw'])
    if r['l2'] or r['l3']:
        L.append('\nL2 read rate and L3 compute ceiling (thr = cpu:cpu_time/wall:involuntary:voluntary switches)')
        table(L, labelled([f for k, f in r['l2']]), ['kern', 'set', 'gbs', 'ns_per_w', 'cpu_ok', 'labels', 'thr', 'proc_cpu_over_wall', 'mhz_range'])
        table(L, labelled([f for k, f in r['l3']]), ['set', 'gw_per_s', 'per_thread_gw_per_s', 'cpu_ok', 'labels', 'thr', 'mhz_range'])
    if r['l5']:
        L.append('\nL5 per-type gemv (ratio = ns per weight / Q4_0 pass 1, same k_in, regime and set)')
        q = {(f['k_in'], f['regime'], f['set']): num(f['ns_per_w']) for k, f in r['l5'] if f.get('type') == 'q4_0' and f.get('pass') == '1'}
        rows = []
        for k, f in r['l5']:
            if 'type' not in f:
                continue
            b = q.get((f['k_in'], f['regime'], f['set'])); v = num(f['ns_per_w'])
            rows.append(dict(f, ratio='%.3f' % (v / b) if b and v else '-'))
        table(L, rows, ['type', 'pass', 'k_in', 'regime', 'set', 'rows', 'buft', 'ns_per_w', 'ratio', 'gbs', 'proc_cpu_over_wall', 'mhz_range'])
    if r['l6']:
        L.append('\nL6 barriers per token'); table(L, [f for k, f in r['l6'] if 'kind' in f], ['kind', 'nodes', 'barriers', 'set', 'ms_per_token', 'us_per_node', 'us_per_barrier'])
    if r['l7']:
        L.append('\nL7 head gemv, cold'); table(L, [f for k, f in r['l7'] if 'type' in f], ['type', 'vocab', 'set', 'buft', 'ms_per_call', 'gbs', 'proc_cpu_over_wall'])
    passes = [f for k, f in r['anon'] if 'pass' in f]
    if r['anon']:
        L.append('\nanonymous-memory arms')
        for f in [f for k, f in r['anon'] if 'pass' not in f]:
            L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items()))
        steps = {}
        for f in passes:
            steps.setdefault(f['n'], []).append(f)
        L.append('| GB | passes | median GB/s | last 5 GB/s (median) | majflt total | majflt last 5 | vmrss kB (last) | vmswap kB (last) | swapfree kB (last) |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for n, fs in steps.items():
            g = [num(f['gbs']) for f in fs]; mf = [int(f['majflt']) for f in fs]
            L.append('| %s | %d | %.2f | %.2f | %d | %d | %s | %s | %s |' % (n, len(fs), statistics.median(g), statistics.median(g[-5:]), sum(mf), sum(mf[-5:]),
                     fs[-1]['vmrss'], fs[-1]['vmswap'], fs[-1]['swapfree']))
    L += labelreport(r)
    return L


def okmark(f):
    ok, n = (f.get('cpu_ok') or '0/0').split('/')
    return '' if ok == '-1' or ok == n else '*'


def report(p):
    L = []
    L.append('meta: ' + ', '.join('%s=%s' % kv_ for kv_ in p['meta'].items()))
    for g in p['gates']:
        L.append('gate %s: timeout=%s last=%s block_ms=%s rc=%s' % g)
    for e in p['errors']:
        L.append('ERROR ' + e)
    L.append('\nP2 dense read rate (GB/s, device)')
    L.append('| cores | read | q4x4 gemv | q4x4 ns/w | mhz (0/4/7) before->after |')
    L.append('|---|---|---|---|---|')
    rd = {f['cores']: f for f in p['p2'] if f.get('kern') == 'read'}
    q4 = {f['cores']: f for f in p['p2'] if f.get('kern') == 'q4x4'}
    for c in list(dict.fromkeys(list(rd) + list(q4))):
        a, b = rd.get(c, {}), q4.get(c, {})
        L.append('| %s | %s%s | %s%s | %s | %s |' % (c, a.get('gbs', '-'), okmark(a) if a else '', b.get('gbs', '-'), okmark(b) if b else '',
                                                   b.get('ns_per_w', '-'), b.get('mhz', a.get('mhz', '-'))))
    L.append('\nP2 hot sdot ceiling (one pinned thread, L2-resident)')
    for f in p['p2hot']:
        L.append('  %s (cpu %s, %s KB): %s ns/weight%s' % (f['core'], f['cpu'], f['ws_kb'], f['ns_per_w'], okmark(f)))
    if p['p2col_id']:
        i = p['p2col_id']
        L.append('\nP2 column and skip-list kernels at keep %s: identity col_exact=%s skip_exact=%s (1 = bit-identical to the stock kernel); '
                 'kept columns %s, kept blocks %s' % (i['keep'], i['col_exact'], i['skip_exact'], i['kept_cols'], i['kept_blocks']))
    cols = {}
    for f in p['p2col']:
        cols.setdefault(f['cores'], {})[f['kern']] = f
    for c, d in cols.items():
        st = num(d.get('stock', {}).get('ns_per_touched_w'))
        for k in ('col', 'skip'):
            v = num(d.get(k, {}).get('ns_per_touched_w'))
            if st and v:
                L.append('  cores %s: %s / stock per touched weight = %.2f x (GB/s %s vs %s)%s' % (c, k, v / st, d[k]['gbs'], d['stock']['gbs'], okmark(d[k])))
    if p['p2d_id']:
        i = p['p2d_id']
        L.append('\nD2 rows on one pinned A78 (cpu 4): identity k1 keep 1.0=%s, k1 keep 0.6=%s, y1b=%s, y1b_rows=%s (1 = bit-identical to stock)'
                 % (i['k1_keep100'], i['k1_keep060'], i['y1b'], i['y1b_rows']))
    if p['p2d']:
        L.append('k = ns per touched weight / stock ns per weight (mean of stock before and after, same shape and regime); '
                 't = k x d = time against dense stock')
        L.append('| inputs | rows | regime | kern | keep | d | k | t vs stock | GB/s | drift | mhz (0/4/7) |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for f in p['p2d']:
            L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s%s | %s | %s |' % (f['k_in'], f['rows'], f['regime'], f['kern'], f['keep'], f['d'], f['k'],
                     f['t_vs_stock'], f['gbs'], okmark(f), f.get('drift', ''), f.get('mhz', '')))
    L.append('\nX1 multi-stream, 3 A78')
    for f in p['x1']:
        L.append('  streams %s: %s GB/s%s' % (f['streams'], f['gbs'], okmark(f)))
    L.append('\nX2 GPU and CPU + GPU')
    for f in p['x2']:
        L.append('  GPU alone, kern %s (%s): %s GB/s' % (f['kern'], f.get('device'), f['gbs']))
    for f in p['x1gpu']:
        L.append('  together, gpu_kern %s + cpu_kern %s on %s: cpu %s + gpu %s = %s GB/s%s' % (f['gpu_kern'], f['cpu_kern'], f['cores'], f['cpu_gbs'], f['gpu_gbs'], f['sum_gbs'], okmark(f)))
    L.append('\nP1 resident capacity (%s)' % ', '.join('%s=%s' % kv_ for kv_ in p['p1_info'].items()))
    L.append('| GB | map | passes | median s | median GB/s | last 5 GB/s (median) | majflt total | majflt last 5 | cached kB (last) | swapfree kB (last) | vmswap kB (last) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    steps = {}
    for f in p['p1']:
        steps.setdefault((f['n'], f['map']), []).append(f)
    for (n, m), fs in steps.items():
        s = [num(f['s']) for f in fs]; g = [num(f['gbs']) for f in fs]; mf = [int(f['majflt']) for f in fs]
        L.append('| %s | %s | %d | %.3f | %.2f | %.2f | %d | %d | %s | %s | %s |' % (n, m, len(fs), statistics.median(s), statistics.median(g),
                 statistics.median(g[-5:]), sum(mf), sum(mf[-5:]), fs[-1]['cached'], fs[-1]['swapfree'], fs[-1]['vmswap']))
    L += r32report(p['r32'])
    L += x3report(p['x3'])
    L += x4report(p['x4'])
    L += r37report(p['x4'])
    L += r38report(p['ud'])
    L += r48report(p) if p['meta'].get('kit') == 'r48' or any(k in ('a_v2', 'b_v2') for k, f, b in p.get('r46', [])) else r46report(p)
    L += r84report(p)
    L += r84dreport(p)
    L += r86report(p)
    L += r87report(p)
    L += r88report(p)
    L += header(p['hdr'])
    return '\n'.join(L)


def x3report(x3):
    """kit r34 (R74): the x3 GPU lane rows as printed by the phone (*device*); ratios are arithmetic on them. The kill lines
    of tom-host.md §1.5 item 9 are echoed as numbers for the lead, not scored here."""
    if not x3:
        return []
    by = {}
    for kind, f, blk in x3:
        by.setdefault(kind, []).append(dict(f, block=blk))
    L = ['\nR74 x3 GPU lane (kit r34; numbers *device*, ratios arithmetic on them)']
    for f in by.get('info', [])[:1]:
        L.append('  info: ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    for f in by.get('src', []):
        L.append('  src %s: %s bytes, sha256 %s' % (f['file'], f['bytes'], f['sha256']))
    for f in by.get('cond', []):   # read once per block (T6 rider, descriptive)
        L.append('  cond (%s): %s' % (f['block'], ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block')))
    if 'build' in by:
        L.append('\nbuild (child process libvollie_clc.so: rc 0 ok, 3 only -cl-opt-disable, 1 failed, -n signal, -1001 timeout)')
        table(L, by['build'], ['block', 'kern', 'try', 'rc', 'how', 's', 'opts', 'bin_bytes', 'log_bytes'])
    for f in by.get('buildlog', []) + by.get('loadlog', []):
        L.append('  log %s: %s' % (f['kern'], f['text'][:600]))
    if 'load' in by:
        L.append('\nload (binary into the app process)'); table(L, by['load'], ['block', 'kern', 'how', 'bin_bytes', 'create_err', 'bin_status', 'build_err', 'kernel_err', 'wg_max', 'ok'])
    if 'identity' in by:
        L.append('\nidentity against float64 (functional pass: max_rel_err < 1e-2, no bad rows)')
        table(L, by['identity'], ['kern', 'm', 'k', 'err', 'max_rel_err', 'max_abs', 'rows_bad', 'nonfinite', 'ok'])
    if 'alone' in by:
        L.append('\nGPU alone (gbs = q + d bytes per wall second; dev_gbs from profiling events)')
        table(L, by['alone'], ['kern', 'm', 'k', 'regime', 'copies', 'gbs', 'gw_per_s', 'us_per_gemv', 'dev_gbs', 'gpu_mhz', 'gpu_max_mhz', 'hr', 'ramp_ok', 'err'])
    if 'rt' in by:
        L.append('\ndispatch round trip (launch + clFinish per call, plain queue; dev_us from the profiling queue)')
        table(L, by['rt'], ['kern', 'm', 'k', 'calls', 'wall_us', 'p50_us', 'p90_us', 'dev_us', 'ovh_us', 'queued_to_start_us', 'err'])
    if 'layer' in by:
        L.append('\none layer per subject, 4-layer ring (sync1: one clFinish per layer; sync7: one per launch)')
        table(L, by['layer'], ['subj', 'mode', 'layer_mb', 'ms_per_layer', 'body_ms', 'gbs', 'gpu_mhz', 'hr', 'err'])
        table(L, by.get('layersum', []), ['subj', 'ms_sync1', 'ms_sync7', 'dev_ms', 'rt_us_per_dispatch', 'ovh_us_per_dispatch', 'body_ms_sync1', 'body_ms_dev'])
    if 'tog' in by:
        L.append('\nCPU (ggml Q4_0, 4-7) and GPU (11008 x 4096 cold) alone and together, ABBA (labels on the CPU threads)')
        table(L, labelled([f for f in by['tog'] if 'pos' in f]), ['pos', 'arm', 'cpu_gbs', 'gpu_gbs', 'sum_gbs', 'labels', 'feeder', 'mhz_range', 'gpu_mhz', 'hr', 'err'])
        table(L, by.get('togsum', []), ['cpu_alone_gbs', 'gpu_alone_gbs', 'both_cpu_gbs', 'both_gpu_gbs', 'sum_gbs', 'sum_vs_cpu_alone', 'cpu_loss_gbs', 'gpu_loss_gbs'])
    if 'split' in by:
        L.append('\nrow split of one 11008 x 4096 matrix (CPU rows through ggml on 4-7, GPU rows by the general kernel; sync per matrix)')
        table(L, labelled([f for f in by['split'] if 'pos' in f]), ['pos', 'share', 'gpu_rows', 'ms_per_mat', 'cpu_ms', 'wait_ms', 'gpu_ms', 'labels', 'mhz_range', 'gpu_mhz', 'hr', 'err'])
        table(L, by.get('splitsum', []), ['share', 'gpu_rows', 't_split_ms', 't_cpu_alone_ms', 'ratio', 'feeder_cpu_over_wall', 'feeder_cpus'])
    if 'res' in by:
        L.append('\nresidency with GPU buffers held (x3r)')
        for f in by['res']:
            if 'pass' not in f:
                L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        ps = [f for f in by['res'] if 'pass' in f]
        if ps:
            g = [num(f['gbs']) for f in ps]
            L.append('  passes %d: CPU GB/s median %.2f, last 5 median %.2f, majflt total %d, memavail first %s last %s' % (len(ps), statistics.median(g), statistics.median(g[-5:]),
                     sum(int(f['majflt']) for f in ps), ps[0]['memavail'], ps[-1]['memavail']))
    cold = [f for f in by.get('alone', []) if f.get('kern') == 's11008_1_4096' and f.get('regime') == 'cold']
    ts = by.get('togsum', [])
    L.append('\ndraft kill-line inputs (tom-host.md 1.5 item 9; for the lead, not scored here): build general %s; GPU alone cold 11008 x 4096 %s GB/s '
             '(line 7); sum / CPU alone %s (line 1.15)' % (','.join(f['how'] for f in by.get('build', []) if f.get('kern') == 'general' and 'how' in f) or '-',
                                                          cold[0]['gbs'] if cold else '-', ts[0]['sum_vs_cpu_alone'] if ts else '-'))
    return L


def x4report(x4):
    """kit r35 (R75): the x4 GPU join rows as printed by the phone (*device*); ratios are arithmetic on them. The kill lines of
    memo-12 work (ebony-joins.md 7.1 X4-a..f, bonnie-joins.md 5) are echoed as inputs for the lead, not scored here."""
    if not x4:
        return []
    by = {}
    for kind, f, blk in x4:
        by.setdefault(kind, []).append(dict(f, block=blk))
    L = ['\nR75 x4 GPU join (kit r35; numbers *device*, ratios arithmetic on them)']
    for k in ('info', 'dev', 'recq', 'entry'):
        for f in by.get(k, [])[:1]:
            L.append('  %s: ' % k + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    for f in by.get('ext', [])[:1]:
        L.append('  extensions (%s): %s' % (f.get('n'), f.get('text')))
    for f in by.get('pin', []):   # kit r36: can the x4i thread pin to each big cpu at idle (ok@<cpu seen> or e<errno>)
        L.append('  pin (x4i, idle): ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    for f in by.get('kai', []):
        L.append('  kleidiai (x4k child): ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    if 'therm' in by:
        L.append('\nthermal status (AThermal, 0 none .. 6 shutdown) and kgsl thermal_pwrlevel before / after each block')
        table(L, by['therm'], ['blk', 'when', 'status', 'thermal_pwrlevel', 'gpu_max_mhz', 'gpu_mhz'])
    for f in by.get('cond', []):   # x3-tagged cond lines of each x4 block (GPU devfreq, THP)
        L.append('  cond (%s): %s' % (f['block'], ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block')))
    if 'build' in by:
        L.append('\nbuild (x4i, clc child)'); table(L, by['build'], ['block', 'kern', 'try', 'rc', 'how', 's', 'bin_bytes'])
    if 'load' in by:
        L.append('\nload'); table(L, by['load'], ['block', 'kern', 'how', 'build_err', 'kernel_err', 'wg_max', 'ok'])
    if 'identity' in by:
        L.append('\nidentity against float64 (x4i: 2816 rows; x4c: stacked 22016 and 12288 rows)')
        table(L, by['identity'], ['block', 'kern', 'm', 'k', 'err', 'max_rel_err', 'rows_bad', 'nonfinite', 'ok'])
    tail = ['lcpu_us', 'lcpu_over_wall', 'lplace', 'labels', 'mhz_range', 'gpu_mhz', 'gpu_max_mhz', 'ramp_s', 'ramp_ok']
    if 'tlsum' in by:
        L.append('\nx4a launch timeline (profiling queue; us; gap = START(i) - END(i-1), i >= 1; busy = device time / span)')
        table(L, labelled(by['tlsum']), ['case', 'lcpu', 'reps', 'wall_us', 'enq_us', 'q2s_first_us', 's2b_first_us', 'q2s_rest_p50_us', 's2b_rest_p50_us', 'gap_p50_us',
                                         'gap_max_us', 'busy', 'err'] + tail)
    if 'rt' in by:
        L.append('\nx4b round trip at 2816 rows: launcher cpu x wait mode (rep 1 = the 0-3 finish cell again at the end)')
        table(L, labelled(by['rt']), ['rep', 'lcpu', 'wait', 'calls', 'wall_us', 'p50_us', 'p90_us', 'enq_us', 'dev_us', 'ovh_us', 'queued_to_start_us',
                                      'submit_to_start_us', 'queued_to_submit_us', 'err'] + tail)
    if 'la' in by:
        las = [f for f in by['la'] if 'try' not in f]; nf = [f for f in by['la'] if 'try' in f]
        L.append('\nx4f launch-ahead (gate: behind a user event set ahead_us after the enqueue; set_to_start = set_to_done - dev, host clock;'
                 ' r36: dl = 2 s event-wait deadlines, stopped_at = iteration where the mode stopped, -1 none)')
        table(L, labelled(las), ['mode', 'n', 'ahead_us', 'set_to_done_p50_us', 'dev_us', 'set_to_start_p50_us', 'set_to_start_p90_us', 'queued_to_submit_p50_us',
                                 'submit_to_start_p50_us', 'enq_us', 'err', 'dl', 'stopped_at', 'flush_recovered'] + tail)
        if nf:
            L.append('\nx4f no-flush check (r36: gate released without a clFlush after it; 2 s wait, then clFlush and 2 s more)')
            table(L, nf, ['try', 'done_without_flush', 'wait_us', 'done_after_flush', 'after_flush_us', 'ok', 'err'])
    if 'dl' in by:
        L.append('\nevent-wait deadlines per block (r36; 2 s each)'); table(L, by['dl'], ['blk', 'n'])
    for f in by.get('hang', []):
        L.append('\nHANG: block %s did not return within %s s (%s lines kept from the live file)' % (f.get('blk'), f.get('s'), f.get('lines')))
    if 'rtargs' in by:
        L.append('\nx4f SetKernelArg: all 15 per call against the 2 that change (wait spin, cpu 4)')
        table(L, labelled(by['rtargs']), ['pos', 'args', 'calls', 'wall_us', 'p50_us', 'enq_us', 'dev_us', 'ovh_us', 'err'] + tail)
    if 'alone' in by:
        L.append('\nx4c cold rates, general kernel (stacked 22016 = gate||up, 12288 = q||k||v)')
        table(L, by['alone'], ['kern', 'm', 'k', 'regime', 'copies', 'gbs', 'us_per_gemv', 'dev_gbs', 'gpu_mhz', 'ramp_ok', 'err'])
        table(L, by.get('stacksum', []), ['gate_up_gbs', 'm11008_gbs', 'gate_up_vs_11008', 'qkv_gbs', 'm4096_gbs', 'qkv_vs_4096'])
    for f in by.get('x4d_skip', []):
        L.append('\nx4d skipped: reason=%s %s' % (f.get('reason'), f.get('err', '')))
    if 'rec' in by:
        L.append('\nx4d recordable queue (Llama-2 layer, 4-layer ring; replay against sync1, feeder on 0-3)')
        for f in by['rec']:
            if 'pos' not in f:
                L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        table(L, [f for f in by['rec'] if 'pos' in f], ['pos', 'mode', 'layers', 'ms_per_layer', 'gbs', 'gpu_mhz', 'ramp_ok', 'err'])
        table(L, by.get('recsum', []), ['ms_sync1', 'ms_replay', 'dev_ms', 'ovh_us_per_launch_sync1', 'ovh_us_per_launch_replay', 'replay_vs_sync1'])
    if 'child' in by:
        L.append('\nchild processes (rc 0 ok; -1001 killed at the timeout; -n signal)'); table(L, by['child'], ['block', 'blk', 'rc', 's', 'timeout', 'lines', 'reason'])
    for f in by.get('childlog', []):
        L.append('  childlog %s: %s' % (f.get('blk'), f.get('text', '')[:600]))
    if 'pk' in by:
        L.append('\nx4e persistent kernel')
        fl = [f for f in by['pk'] if f.get('test') == 'flag' and 'mode' in f]; ct = [f for f in by['pk'] if f.get('test') == 'counter' and 'mode' in f]
        gm = [f for f in by['pk'] if f.get('test') == 'gemv']
        other = [f for f in by['pk'] if f.get('test') not in ('flag', 'counter', 'gemv') or (f.get('test') != 'gemv' and 'mode' not in f)]   # incl. the c11 build lines
        if fl:
            table(L, fl, ['mode', 'n', 'seen', 'timeout_at', 'first_us', 'rtt_p50_us', 'rtt_p90_us', 'rtt_min_us', 'kernel_exit', 'dev_ms', 'ok', 'reason', 'opt', 'err'])
        if ct:
            table(L, ct, ['mode', 'first_change_us', 'changes', 'iv_p50_us', 'step_p50', 'last_seen', 'kernel_exit', 'final', 'stop_seen_us', 'dev_ms', 'visible_during_run', 'reason', 'opt', 'err'])
        if gm:
            table(L, gm, ['kern', 'groups', 'mb', 'launches', 'gbs', 'err'])
        for f in other:
            L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        table(L, by.get('pksum', []), ['q4n_gbs', 'q4p48_gbs', 'q4p192_gbs', 'q4p48_vs_q4n', 'q4p192_vs_q4n', 'same_rows'])
    for f in by.get('mc', []):
        if 'pos' not in f:
            L.append('\nx4m multi-column gemv (_mc3): ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    if 'mcid' in by:
        L.append('\nx4m identity per column against float64'); table(L, by['mcid'], ['n_cols', 'col', 'err', 'max_rel_err', 'rows_bad', 'nonfinite', 'ok'])
    if any('pos' in f for f in by.get('mc', [])):
        L.append('\nx4m cold rates, 11008 x 4096, ABBA (gbs = weight bytes per wall second; dev_us per launch)')
        table(L, [f for f in by['mc'] if 'pos' in f], ['pos', 'n_cols', 'kern', 'gbs', 'us_per_gemv', 'dev_us', 'dev_gbs', 'gpu_mhz', 'ramp_ok', 'err'])
        table(L, by.get('mcsum', []), ['n_cols', 'dev_us_1', 'dev_us_n', 'dev_ratio', 'wall_us_1', 'wall_us_n', 'wall_ratio', 'reason'])
    if 'tog' in by or 'tog2' in by or 'togmix' in by:
        L.append('\nx4m together: CPU ggml Q4_0 (4-7, x [4096, n]) and GPU 11008 x 4096 cold (mc3 at n 2, general at n 1), ABBA; GB/s = weight bytes')
        for f in by.get('tog2', []) + [f for f in by.get('tog', []) if 'pos' not in f]:
            L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        table(L, labelled([f for f in by.get('tog', []) if 'pos' in f]), ['n_cols', 'pos', 'arm', 'cpu_gbs', 'gpu_gbs', 'sum_gbs', 'cpu_ms_per_graph', 'gpu_dev_us', 'gpu_dev_gbs',
                                                                        'labels', 'feeder', 'mhz_range', 'gpu_mhz', 'hr', 'err'])
        for f in by.get('togmix', []):
            if 'pos' not in f:
                L.append('  mixed: ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        mx = [f for f in by.get('togmix', []) if 'pos' in f]
        if mx:
            L.append('  mixed arm: CPU at 1 column beside GPU mc3 at gpu_n_cols')
            table(L, labelled(mx), ['gpu_n_cols', 'pos', 'arm', 'cpu_gbs', 'gpu_gbs', 'sum_gbs', 'cpu_ms_per_graph', 'gpu_dev_us', 'gpu_dev_gbs', 'labels', 'mhz_range', 'gpu_mhz', 'hr', 'err'])
        table(L, by.get('togmixsum', []), ['gpu_n_cols', 'cpu_alone_gbs', 'gpu_alone_gbs', 'both_cpu_gbs', 'both_gpu_gbs', 'both_cpu_vs_tog1_both_cpu', 'sum_gbs', 'sum_vs_cpu_alone',
                                           'cpu_alone_ms', 'both_cpu_ms', 'gpu_alone_dev_us', 'both_gpu_dev_us', 'err'])
        sums = [dict(f, n_cols=k[3]) for k in ('tog2sum', 'tog1sum') for f in by.get(k, [])]
        table(L, sums, ['n_cols', 'cpu_alone_gbs', 'gpu_alone_gbs', 'both_cpu_gbs', 'both_gpu_gbs', 'sum_gbs', 'sum_vs_cpu_alone', 'cpu_loss_gbs', 'gpu_loss_gbs',
                        'cpu_alone_ms', 'both_cpu_ms', 'gpu_alone_dev_us', 'both_gpu_dev_us', 'err'])
    if 'split' in by:
        L.append('\nx4s row split of fused [gate;up] 22016 x 4096, batch 1 (lead: cpu 4 launches, clFlush, CPU rows, event spin; feeder: R74 mode)')
        table(L, labelled([f for f in by['split'] if 'pos' in f]), ['pos', 'share', 'mode', 'gpu_rows', 'ms_per_mat', 'cpu_ms', 'wait_ms', 'gpu_ms', 'gpu_dev_ms', 'enq_us',
                                                                    'labels', 'mhz_range', 'gpu_mhz', 'hr', 'err'])
        table(L, by.get('splitsum', []), ['share', 'mode', 'gpu_rows', 'arms', 't_split_ms', 't_cpu_alone_ms', 'ratio', 'wait_ms', 'gpu_ms'])
    if 'handoff' in by or 'handoffarm' in by:
        L.append('\nx4s hand-off per GPU join at 6656 rows (cpu 4 alone: input in, launch, spin, output out; extra_us = wall - none\'s wall)')
        hs = [f for f in by.get('handoff', []) if 'mode' not in f]
        for f in hs:
            L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        table(L, labelled(by.get('handoffarm', [])), ['pos', 'mode', 'joins', 'joins_per_s', 'write_us', 'read_us', 'wall_us', 'checked', 'matched', 'labels', 'mhz_range', 'err'])
        table(L, [f for f in by.get('handoff', []) if 'mode' in f], ['mode', 'write_us', 'read_us', 'wall_us', 'extra_us', 'checked', 'matched', 'match', 'arms', 'reason'])
    if 'res' in by:
        L.append('\nx4r residency with 1.5 GB of GPU buffers held')
        for f in by['res']:
            if 'pass' not in f:
                L.append('  ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
        ps = [f for f in by['res'] if 'pass' in f]
        if ps:
            g = [num(f['gbs']) for f in ps]
            L.append('  passes %d: CPU GB/s median %.2f, passes 5+ median %s, last 5 median %.2f, majflt total %d, memavail first %s last %s' % (
                len(ps), statistics.median(g), '%.2f' % statistics.median(g[5:]) if len(g) > 5 else '-', statistics.median(g[-5:]),
                sum(int(f['majflt']) for f in ps), ps[0]['memavail'], ps[-1]['memavail']))
            mm = sorted({f.get('gpu_max_mhz', '-') for f in ps})
            L.append('  gpu_max_mhz over the passes: %s' % ','.join(mm))
    # inputs to the memo-12 kill lines (descriptive; the pre-registration scores them)
    def pick(rows, **kw):
        return [f for f in rows if all(f.get(k) == v for k, v in kw.items())]
    def g(rows, k):
        return rows[0].get(k, '-') if rows else '-'
    rts = [f for f in by.get('rt', []) if num(f.get('ovh_us')) is not None]
    best = min(rts, key=lambda f: num(f['ovh_us'])) if rts else None
    ss = [f for f in by.get('splitsum', []) if f.get('mode') == 'lead' and num(f.get('ratio')) is not None and num(f['ratio']) > 0]
    bs = min(ss, key=lambda f: num(f['ratio'])) if ss else None
    idn = {f.get('m'): f.get('ok') for f in by.get('identity', []) if f.get('block') == 'x4c'}
    pks = by.get('pksum', [{}])[0] if by.get('pksum') else {}
    L.append('\nkill-line inputs (memo-12 work; for the lead, not scored here):')
    L.append('  X4-a gap_p50_us at lcpu 4: batch8 %s, layer7 %s, batch8flush %s (0-3: %s / %s / %s)' % tuple(
        g(pick(by.get('tlsum', []), case=c, lcpu=l), 'gap_p50_us') for l in ('4', '0-3') for c in ('batch8', 'layer7', 'batch8flush')))
    L.append('  X4-b best ovh_us %s (lcpu %s, wait %s); queued_to_submit_us there %s' % (best['ovh_us'], best['lcpu'], best['wait'], best.get('queued_to_submit_us')) if best else '  X4-b -')
    L.append('  X4-c identity 22016 ok=%s, 12288 ok=%s; gate_up_vs_11008 %s, qkv_vs_4096 %s' % (idn.get('22016', '-'), idn.get('12288', '-'),
             g(by.get('stacksum', []), 'gate_up_vs_11008'), g(by.get('stacksum', []), 'qkv_vs_4096')))
    L.append('  X4-d replay_vs_sync1 %s%s' % (g(by.get('recsum', []), 'replay_vs_sync1'), (' (skip: %s)' % by['x4d_skip'][0].get('reason')) if by.get('x4d_skip') else ''))
    L.append('  X4-e flag rtt_p50_us %s, counter visible_during_run %s, q4p48_vs_q4n %s' % (
        '/'.join('%s:%s' % (f.get('mode'), f.get('rtt_p50_us', f.get('reason'))) for f in by.get('pk', []) if f.get('test') == 'flag' and 'mode' in f) or '-',
        '/'.join('%s:%s' % (f.get('mode'), f.get('visible_during_run', f.get('reason'))) for f in by.get('pk', []) if f.get('test') == 'counter' and 'mode' in f) or '-',
        pks.get('q4p48_vs_q4n', '-')))
    L.append('  X4-f gate set_to_start_p50_us %s (plain %s)' % (g(pick(by.get('la', []), mode='gate'), 'set_to_start_p50_us'), g(pick(by.get('la', []), mode='plain'), 'set_to_start_p50_us')))
    nf = [f for f in by.get('la', []) if 'try' in f]
    if nf:
        L.append('  X4-f no-flush check done_without_flush %s, done_after_flush %s' % ('/'.join(f.get('done_without_flush', '-') for f in nf), '/'.join(f.get('done_after_flush', '-') for f in nf)))
    L.append('  cg (x4m dev_ratio) n_cols 2 %s, 3 %s, 4 %s' % tuple(g([f for f in by.get('mcsum', []) if f.get('n_cols') == str(n)], 'dev_ratio') for n in (2, 3, 4)))
    L.append('  together sum_vs_cpu_alone n_cols 2 %s%s, n_cols 1 %s' % (g(by.get('tog2sum', []), 'sum_vs_cpu_alone'),
             (' (skip: %s)' % by['tog2'][0].get('reason')) if by.get('tog2') else '', g(by.get('tog1sum', []), 'sum_vs_cpu_alone')))
    L.append('  mixed (CPU 1 col, GPU %s cols) both_cpu_vs_tog1_both_cpu %s, sum_vs_cpu_alone %s' % (g(by.get('togmixsum', []), 'gpu_n_cols'),
             g(by.get('togmixsum', []), 'both_cpu_vs_tog1_both_cpu'), g(by.get('togmixsum', []), 'sum_vs_cpu_alone')))
    L.append('  kleidiai q4 kernel %s (features %s, q4_buft %s)' % (g(by.get('kai', [])[:1], 'kernel'), g(by.get('kai', [])[:1], 'features'), g(by.get('kai', [])[:1], 'q4_buft')))
    L.append('  hand-off extra_us %s' % ('/'.join('%s:%s' % (f['mode'], f.get('extra_us', f.get('reason'))) for f in by.get('handoff', []) if 'mode' in f) or '-'))
    L.append('  X4-s best lead ratio %s at share %s (feeder 0.25: %s)' % (((bs['ratio'], bs['share']) if bs else ('-', '-')) + (g(pick(by.get('splitsum', []), mode='feeder'), 'ratio'),)))
    return L


def r37report(x4):
    """kit r37 (R76): cool pass x4sc, gap sweep x4sg, heat pass x4sh, as printed by the phone (*device*); ratios are the phone's
    own arithmetic. Void checks of bonnie-joins-r35.md 4.3 are echoed for the lead, not scored here."""
    by = {}
    for kind, f, blk in x4:
        by.setdefault(kind, []).append(dict(f, block=blk))
    if not any(k.split('_')[0] in ('sc', 'sg', 'sh') for k in by):
        return []
    L = ['\nR76 (kit r37; numbers *device*; t_ms = ms since the load of the block began)']
    for k in ('sc_setup', 'sg_setup', 'sh_setup'):
        for f in by.get(k, []):
            L.append('  %s: ' % k + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    if 'sc_trip' in by:
        L.append('\nx4sc triplets (ratio = split ms per matrix / mean of the two cpu arms; stall: excess_us = stall arm - cpu - 200 us)')
        table(L, by['sc_trip'], ['pos', 't_ms', 'mode', 'share', 'order', 'cpu1_ms', 'split_ms', 'cpu2_ms', 'cpu_diff', 'ratio', 'excess_us'])
    if 'sc_sum' in by:
        L.append('\nx4sc per share (median of the two orders = their mean)'); table(L, by['sc_sum'], ['share', 'ratio_asc', 'ratio_desc', 'ratio_med', 'd_ratio'])
    arms = by.get('sc_arm', []) + by.get('sg_arm', []) + by.get('sh_arm', [])
    if arms:
        L.append('\narms (p10/p50/p90 over the measured window; clk = basis of e2s and slack: mono = profiling clock is the monotonic clock)')
        table(L, labelled(arms), ['block', 'pos', 't_ms', 'mode', 'share', 'mats', 'ms_per_mat', 'launch_us', 'flush_us', 'cpu_ms', 'wait_us', 'e2s_us', 'slack_us',
                                  'clk', 'err', 'dl', 'labels', 'max_mhz', 'gpu_max_mhz', 'hr'])
    cans = by.get('sc_can', []) + by.get('sg_can', []) + by.get('sh_can', [])
    if cans:
        L.append('\ncanary after each arm (cpu 5 hot sdot ns per weight; register spins as MHz; cur = scaling_cur / cpuinfo_cur kHz)')
        table(L, cans, ['block', 'pos', 't_ms', 'c5_ns_per_w', 'c5_at', 'spin7_mhz', 'spin7_at', 'spin7_cur', 'spin4_mhz', 'spin4_at', 'spin4_cur', 'dcvsh', 'isolated', 'thermal_pwrlevel'])
    if 'sg_gap' in by:
        L.append('\nx4sg launch + flush against the idle gap (dgap = START - previous END on the device clock)')
        table(L, by['sg_gap'], ['gap_ms', 'n', 'launch_us', 'flush_us', 'lf_us', 'wait_us', 'e2s_us', 'dgap_us', 'dev_us', 'clk'])
    steps = [f for f in by.get('sh_samp', []) if f.get('cpu_step') == '1' or f.get('gpu_step') == '1']
    if 'sh_samp' in by:
        L.append('\nx4sh 1 Hz samples where a cap stepped (%d of %d samples)' % (len(steps), len(by['sh_samp'])))
        table(L, steps, ['t_ms', 'caps', 'gpu_max_mhz', 'thermal_pwrlevel', 'hr', 'cpu_step', 'gpu_step'])
    for f in by.get('sh_sum', []):
        L.append('  heat pass: ' + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    # inputs for the lead (descriptive)
    p50 = lambda v: num(str(v).split('/')[1]) if v and '/' in str(v) else None
    best = by.get('sc_best', [{}])[0]
    L.append('\nR76 inputs (for the lead, not scored here):')
    L.append('  C1 best ratio_med %s at share %s' % (best.get('ratio_med', '-'), best.get('share', '-')))
    bad = [f['pos'] for f in by.get('sc_trip', []) if (num(f.get('cpu_diff')) or 0) > 0.03]
    L.append('  triplets with cpu arms more than 3 %% apart: %s' % (','.join(bad) or 'none'))
    capped = sorted({f['block'] for f in by.get('sc_can', []) + by.get('sg_can', []) if f.get('thermal_pwrlevel') not in ('0', None) and not str(f.get('thermal_pwrlevel', '')).startswith('e')})
    L.append('  thermal_pwrlevel above 0 in C or G: %s' % (','.join(capped) or 'none'))
    gp = {f['gap_ms']: p50(f.get('lf_us')) for f in by.get('sg_gap', [])}
    if gp:
        d = lambda a, b: '%.1f' % (gp[a] - gp[b]) if gp.get(a) is not None and gp.get(b) is not None else '-'
        L.append('  G1 lf p50 at 0.5 ms - at 0.2 ms: %s us; G4 at 5 ms - at 1 ms: %s us' % (d('0.5', '0.2'), d('5.0', '1.0')))
    return L



R38_VOID = 0.03   # stock_diff above this voids a triplet (r37's 3 % cpu_diff rule; the prereg decides, this only marks it)


def r38report(ud):
    """kit r38 (R77): CPU kernel costs of UD's A' half and Y1b, as printed by the phone (*device*). k = lever ns per touched weight
    / mean stock ns per weight of the two stock arms beside it (same shape, same cores); t_vs_stock = lever ms per matrix / that
    mean. Void marks are echoed for the lead, not scored here."""
    if not ud:
        return []
    by = {}
    for kind, f, blk in ud:
        by.setdefault(kind, []).append(dict(f, block=blk))
    L = ['\nR77 (kit r38; numbers *device*; probe = kernels in the probe, ggml_* = the ggml mat-vec through a graph)']
    for k in ('therm', 'identity', 'setup', 'backend', 'ggml', 'skip'):
        for f in by.get(k, []):
            L.append('  %s: ' % k + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] != 'block'))
    ms = by.get('mask', [])
    if ms:
        L.append('\nreal UD masks embedded (%d)' % len(ms))
        table(L, ms, ['subj', 't', 'l', 'ok', 'rows_kept', 'rows_list', 'in_kept', 'in_blk_min', 'in_blk_mean', 'in_blk_max', 'k1_bytes_share'])
    trips = [dict(f, void='v' if (num(f.get('stock_diff')) or 0) > R38_VOID else '') for f in by.get('trip', [])]
    if trips:
        L.append('\ntriplets (v = stock arms more than %d %% apart)' % round(R38_VOID * 100))
        table(L, trips, ['block', 'pos', 'cores', 'kern', 'subj', 'rows', 'k_in', 'd', 'st1_ms', 'lever_ms', 'st2_ms', 'stock_diff', 't_vs_stock', 'k', 'void'])
    arms = labelled(by.get('arm', []))
    if arms:
        L.append('\narms (ms_p = p10/p50/p90 of the per-matrix times; labels as l1-l4)')
        table(L, arms, ['block', 'pos', 't_ms', 'cores', 'kern', 'subj', 'rows', 'k_in', 'mats', 'ms_per_mat', 'ms_p', 'ns_per_touched_w', 'gbs', 'buft', 'labels',
                        'ramp_ok', 'max_mhz', 'hr'])
    cans = by.get('can', [])
    if cans:
        L.append('\ncanary after each arm')
        table(L, cans, ['block', 'pos', 't_ms', 'c5_ns_per_w', 'c5_at', 'spin7_mhz', 'spin7_at', 'spin4_mhz', 'spin4_at', 'dcvsh', 'thermal_pwrlevel'])
    # inputs for the lead (descriptive): per block and core set
    T = {(f['block'], f['cores'], f['kern'], f['subj'], f['rows'], f['k_in']): f for f in trips}
    g = lambda blk, cores, kern, rows, kin, fld, subj='-': num(T.get((blk, cores, kern, subj, rows, kin), {}).get(fld))
    fm = lambda v: '-' if v is None else '%.3f' % v
    L.append('\nR77 inputs (for the lead, not scored here):')
    for cores in sorted({f['cores'] for f in trips}, key=len, reverse=True):
        L.append('  cores %s:' % cores)
        k1 = [g('udk1', cores, 'k1', '4096', '11008', 'k', s_) for s_ in R38_SUBJ]
        L.append('    udk1 K1 `down` keep 0.5, k per touched weight (Yi / Llama-2 / DeepSeek): %s' % ' / '.join(map(fm, k1)))
        yb = g('udr1', cores, 'y1b', '11008', '4096', 'k')
        rk = [g('udr1', cores, 'rows', '11008', '4096', 'k', s_) for s_ in R38_SUBJ]
        rt = [g('udr1', cores, 'rows', '11008', '4096', 'lever_ms', s_) for s_ in R38_SUBJ]
        ym = g('udr1', cores, 'y1b', '11008', '4096', 'lever_ms')
        L.append('    udr1 `gate` dense Y1b k %s; rows k (Yi / Llama-2 / DeepSeek) %s; rows ms / dense Y1b ms %s' % (
            fm(yb), ' / '.join(map(fm, rk)), ' / '.join(fm(v / ym) if v and ym else '-' for v in rt)))
        for rows, kin in (('4096', '4096'), ('11008', '4096'), ('4096', '11008')):
            v = {k: g('y1bd', cores, k, rows, kin, 't_vs_stock') for k in ('y1b', 'ggml_plain', 'ggml_repack', 'ggml_kai')}
            L.append('    y1bd %sx%s t_vs_stock: y1b %s, ggml_plain %s, ggml_repack %s, ggml_kai %s; y1b / ggml_kai %s' % (
                rows, kin, fm(v['y1b']), fm(v['ggml_plain']), fm(v['ggml_repack']), fm(v['ggml_kai']),
                fm(v['y1b'] / v['ggml_kai']) if v['y1b'] and v['ggml_kai'] else '-'))
        kai = g('y1bd', cores, 'ggml_kai', '4096', '11008', 't_vs_stock')
        L.append('    K1 `down` time / ggml_kai `down` time (two blocks, through their stock arms): %s' % ' / '.join(
            fm(g('udk1', cores, 'k1', '4096', '11008', 't_vs_stock', s_) / kai) if kai and g('udk1', cores, 'k1', '4096', '11008', 't_vs_stock', s_) else '-' for s_ in R38_SUBJ))
    L.append('  void marks: triplets %s; arms with ramp_ok=0: %s; arms off-core (*): %s; canaries with thermal_pwrlevel > 0: %s' % (
        ','.join('%s:%s' % (f['block'], f['pos']) for f in trips if f['void']) or 'none',
        ','.join('%s:%s' % (f['block'], f['pos']) for f in arms if f.get('ramp_ok') == '0') or 'none',
        ','.join('%s:%s' % (f['block'], f['pos']) for f in arms if 'cpu_ok' in f and okmark(f)) or 'none',
        ','.join('%s:%s' % (f['block'], f['pos']) for f in cans if (num(f.get('thermal_pwrlevel')) or 0) > 0) or 'none'))
    bad = [f['block'] for f in by.get('identity', []) if any(v.split('/')[0] != v.split('/')[-1] if '/' in v else v != '1'
                                                            for k, v in f.items() if k in ('k1_real', 'y1b', 'y1b_rows_real'))]
    L.append('  identity not all equal: %s' % (','.join(bad) or 'none'))
    return L


# ---- kit r46 (R83, prereg/R83-probe-lane.md): the lines are scored here as the pre-registration writes them; every input is *device*,
# every ratio arithmetic on them. The verdict words repeat the written lines; the lead scores the round.
E6_BYTES = 0.9461   # prereg §4: touched bytes with the 11-bit index / with fp16 scales at keep 0.6 (k6's divisor, as written)


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def fmt(v, f='%.3f'):
    return '-' if v is None else f % v


def r46report(p):
    R = p.get('r46') or []
    if not R and not p.get('blk46'):
        return []
    by = {}
    for kind, f, blk in R:
        by.setdefault(kind, []).append(dict(f, block=blk))
    L = ['\nR83 (kit r46; numbers *device*; ratios arithmetic on them)']
    for b in p.get('blk46', []):
        L.append('  block %(block)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b)
    void_blk = {b['block'] for b in p.get('blk46', []) if b['plugged'] or b['power_save'] or b['error'] or b['hang']}
    for k in ('therm', 'build', 'info', 'a_setup', 'a_shape', 'b_setup', 'b_alloc'):
        for f in by.get(k, []):
            L.append('  %s: ' % k + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] not in ('text',)))
    # A and A-E6
    cells = {}
    for f in by.get('a_cell', []):
        cells.setdefault((f['m'], f['k'], f['seed'], f['kern'], f['keep']), []).append(num(f['dev_us_p50']))
    t = {k: med([x for x in v if x and x > 0]) for k, v in cells.items()}
    nums = by.get('a_num', [])
    bad = {(f['kern'], f['keep']) for f in nums if f.get('ok') != '1'}
    if by.get('a_cell'):
        L.append('\nA cells (device time per launch, median of the 200 timed, mean of the two passes)')
        table(L, by['a_cell'], ['m', 'k', 'seed', 'pass', 'kern', 'keep', 'kept', 'touched_mb', 'dev_us_p50', 'wall_us', 'gbs', 'wall_gbs', 'err', 'gpu_mhz', 'thermal_pwrlevel'])
    if nums:
        L.append('\nA numerics (pass 1; ok = largest error <= 1e-3 of the reference RMS)')
        table(L, nums, ['m', 'k', 'seed', 'kern', 'keep', 'kept', 'nonempty', 'diff_vs_row', 'diff_vs_strip', 'max_err_rms', 'max_err_hw_rms', 'ok'])
    kg6, kg1, k6 = [], [], []
    for (m_, k_, s_, kern, keep), v in t.items():
        if kern != 'row' or v is None:
            continue
        s6, s1, e6 = t.get((m_, k_, s_, 'strip', '0.6')), t.get((m_, k_, s_, 'strip', '1.0')), t.get((m_, k_, s_, 'e6', '0.6'))
        kg6.append(s6 / v / 0.6 if s6 else None); kg1.append(s1 / v if s1 else None)
    for (m_, k_, s_, kern, keep), v in t.items():
        if kern == 'strip' and keep == '0.6' and v and t.get((m_, k_, s_, 'e6', '0.6')):
            k6.append(t[(m_, k_, s_, 'e6', '0.6')] / v / E6_BYTES)
    rowg = med([num(f['gbs']) for f in by.get('a_cell', []) if f['kern'] == 'row'])
    a2 = by.get('a2', [])
    a2s = num(a2[0]['sum_gbs']) if a2 else None
    KG, KG1, K6 = med(kg6), med(kg1), med(k6)
    strip_void = ('strip', '0.6') in bad or ('strip', '1.0') in bad or ('row', '1.0') in bad
    e6_void = strip_void or ('e6', '0.6') in bad or ('e6', '1.0') in bad
    a_void = 'r46a' in void_blk
    L.append('\nR83 A: row GB/s (median) %s; kg at keep 0.6 (median of %d) %s; kg at keep 1.0 %s; A2 sum %s GB/s (gpu %s, cpu %s)' % (
        fmt(rowg, '%.2f'), len([x for x in kg6 if x]), fmt(KG), fmt(KG1), fmt(a2s, '%.2f'), a2[0].get('gpu_gbs', '-') if a2 else '-', a2[0].get('cpu_gbs', '-') if a2 else '-'))
    d1 = [int(f['diff_vs_row']) for f in nums if f['kern'] == 'strip' and f['keep'] == '1.0' and f.get('diff_vs_row', '-1') != '-1']
    de = [int(f['diff_vs_strip']) for f in nums if f['kern'] == 'e6' and f.get('diff_vs_strip', '-1') != '-1']
    L.append('  elements strip 1.0 vs row: %s; E6 vs strip: %s; faulty kernels (void): %s' % (d1 or '-', de or '-', sorted(bad) or 'none'))
    if a_void or strip_void or KG is None or a2s is None:
        va = 'VOID or not measured' + (' (block void)' if a_void else '') + (' (strip / row faulty)' if strip_void else '')
    elif KG > 2.0 or a2s < 38:
        va = 'KILL (kg > 2.0 or A2 sum < 38)'
    elif KG <= 1.30:
        va = 'PASS (kg <= 1.30 and A2 sum >= 38)'
    else:
        va = 'OPEN (1.30 < kg <= 2.0; re-price; Llama-2 under 12 above kg 1.40)'
    L.append('  A as written: ' + va)
    L.append('R83 A-E6: k6 = (t_E6 / t_strip at keep 0.6) / %.4f, median of %d: %s' % (E6_BYTES, len(k6), fmt(K6)))
    if a_void or e6_void or K6 is None:
        ve = 'VOID or not measured'
    elif K6 > 1.10:
        ve = 'KILL (k6 > 1.10)'
    elif K6 <= 1.05:
        ve = 'PASS (k6 <= 1.05)'
    else:
        ve = 'OPEN (1.05 < k6 <= 1.10)'
    L.append('  A-E6 as written: ' + ve)
    # B
    reps = by.get('b', [])
    if reps:
        L.append('\nB repeats')
        table(L, reps, ['rep', 'order', 'launched_dev_us', 'launched_wall_us', 'pers_dev_us', 'nowait_dev_us', 'jf_us', 'rf', 'join_seen_p50_us', 'diff_pers', 'diff_nowait',
                        'wd_pers', 'wd_nowait', 'exit_pers', 'exit_nowait', 'err'])
    ch = [f for k, f, blk in p.get('x4', []) if k == 'child' and f.get('blk') == 'r46b_c']
    wd = any(f.get('wd_pers') == '1' or f.get('wd_nowait') == '1' for f in reps)
    ok = [f for f in reps if f.get('wd_pers') == '0' and f.get('wd_nowait') == '0' and (num(f.get('pers_dev_us')) or 0) > 0 and (num(f.get('nowait_dev_us')) or 0) > 0]
    JF, RF = med([num(f['jf_us']) for f in ok]), med([num(f['rf']) for f in ok])
    diff = sum(1 for f in reps if f.get('diff_pers') != '0' or f.get('diff_nowait') != '0')
    L.append('R83 B: J_F (median of %d) %s us; r_F %s; watchdog %s; repeats with differing elements %d; child %s' % (
        len(ok), fmt(JF, '%.2f'), fmt(RF, '%.4f'), int(wd), diff, ', '.join('rc=%s timeout=%s' % (f.get('rc'), f.get('timeout')) for f in ch) or '-'))
    if wd or 'r46b' in void_blk or any(f.get('timeout') == '1' for f in ch) or JF is None:
        vb = 'VOID (watchdog, hang, block void or not measured)'
    elif JF > 18 or RF < 0.80:
        vb = 'KILL (J_F > 18 us or r_F < 0.80)'
    elif JF <= 10 and RF >= 0.90:
        vb = 'PASS (J_F <= 10 us and r_F >= 0.90)'
    else:
        vb = 'OPEN (re-price at the measured J_F and r_F)'
    L.append('  B as written: ' + vb)
    # C
    runs = {}
    for f in by.get('c_pass', []):
        runs.setdefault(f['run'], []).append(f)
    samp = {}
    for f in by.get('c_samp', []):
        samp.setdefault(f['run'], []).append(f)
    gto = {b['block'][4:]: b['gate_timeout'] for b in p.get('blk46', []) if b['block'].startswith('r46c')}
    rows = []
    for f in by.get('c_sum', []):
        r = f['run']; dec = [num(x['ms']) for x in runs.get(r, []) if x['ph'] == 'dec']
        d1 = [x for x in runs.get(r, []) if x['ph'] == 'dec'][:1]
        exc = dec[0] - statistics.median(dec[1:]) if len(dec) > 1 else None
        w = [s for s in samp.get(r, []) if 12900 <= num(s['t_ms']) <= 16000]
        caps = [c for c in (int(s['caps'].split(',')[1].split(':')[1]) for s in w) if c > 0]   # -1: cap not readable, not a reading
        cmin = min(caps) if caps else None
        cls = '-' if cmin is None else 'ok' if cmin >= 2150 else 'kill' if cmin <= 1555 else 'mid'
        rows.append(dict(run=r, arm=f['arm'], load_passes=f['load_passes'], frac=f['frac'], t1_ms=fmt(dec[0] if dec else None, '%.2f'), rest_p50_ms=fmt(statistics.median(dec[1:]) if len(dec) > 1 else None, '%.2f'),
                         excess_ms=fmt(exc, '%.2f'), probe_excess=f['excess_ms'], t1_majflt=d1[0]['majflt'] if d1 else '-', win_samples=len(w), cap_p4_min=cmin, clock=cls,
                         gate_timeout=gto.get(r), void='v' if 'r46c' + r in void_blk else '', _exc=exc, _mf=num(d1[0]['majflt']) if d1 else None))
    if rows:
        L.append('\nC runs (excess = decode pass 1 - median of decode passes 2-32; cap_p4_min = lowest policy-4 cap sampled 12.9-16.0 s after the load starts)')
        table(L, rows, ['run', 'arm', 'load_passes', 'frac', 't1_ms', 'rest_p50_ms', 'excess_ms', 'probe_excess', 't1_majflt', 'win_samples', 'cap_p4_min', 'clock', 'gate_timeout', 'void'])
    good = [r for r in rows if not r['void']]
    for arm in ('P', 'W'):
        a = [r for r in good if r['arm'] == arm]
        E, MF = med([r['_exc'] for r in a]), med([r['_mf'] for r in a])
        if not a or E is None:
            vc = 'not measured'
        elif E > 107 or (MF is not None and MF > 5000):
            vc = 'KILL (median excess > 107 ms or median major faults > 5,000)'
        elif E <= 50 and (MF is not None and MF <= 1000):
            vc = 'PASS (median excess <= 50 ms and median major faults <= 1,000)'
        else:
            vc = 'OPEN'
        L.append('R83 C token 1, arm %s: runs %d, median excess %s ms, median major faults at token 1 %s; %s%s' % (
            arm, len(a), fmt(E, '%.2f'), fmt(MF, '%.0f'), 'as written: ' if arm == 'P' else 'reported, not scored: ', vc if arm == 'P' else
            ('"PD not needed for the token-1 term (proxy)"' if E is not None and E <= 50 else 'excess above 50 ms' if E is not None else '-')))
    cl = [r for r in good if not r['gate_timeout'] and r['cap_p4_min'] is not None]
    nok, nkill, nmid = sum(r['clock'] == 'ok' for r in cl), sum(r['clock'] == 'kill' for r in cl), sum(r['clock'] == 'mid' for r in cl)
    vk = 'KILL (a cap at 1,555 or below in >= 3 runs)' if nkill >= 3 else 'PASS (no step below 2,150 in >= 8 of 10 runs)' if nok >= 8 else 'neither line met'
    L.append('R83 C clock: runs scored %d (gate timed out or void excluded); no step below 2,150: %d; at 1,555 or below: %d; in between (1,785 class): %d; as written: %s' % (
        len(cl), nok, nkill, nmid, vk if cl else 'not measured'))
    return L


# kit r48 (R84, prereg/R84-probe-lane-v2.md): the kernel source hashes of §0 (a device build line printing another hash voids the cell)
R84_SHA = {'strip2': '51abc9a9e84c1000238fdeee5420be0c1148b2e808f932a5a2d0ee1173f99d7b', 'e62': '9cb14aeba179eacf9c4672b815a15227f4732ac7125450d180ac29069c9b95d1',
           'pers2': 'a1986e635ba4bbbd867dfd51164202b01f983c0ce0682c9b63abb1c0aeadd0bb', 'r83m': '061d3661196f39de5b34ed7bf3747049231d6a283c86f5658121e11f28a9ea1a',
           'strip': '4f83a0a913c7bc2f9e21dc5a5fb223aa4d5c8135b75bdb962bcd631f0d717b9c'}
R84_HW = 1e-4      # §5 A correctness: max_err_hw_rms above 1e-4 of the output RMS -> the kernel is faulty, its cells void
R84_CAP_US = 16000.0


def r48report(p):
    """R84 as written in prereg/R84-probe-lane-v2.md §5. In kit r48 the cell names 'strip' and 'e6' are the v2 kernels (build tags
    strip2 / e62); 'r83' is R83's strip source unchanged (build tag 'strip'), 'r83m' R83's with fma( -> mad(. Every number is *device*."""
    R = p.get('r46') or []
    if not R and not p.get('blk46'):
        return []
    by = {}
    for kind, f, blk in R:
        by.setdefault(kind, []).append(dict(f, block=blk))
    L = ['\nR84 (kit r48; numbers *device*; ratios arithmetic on them)']
    for b in p.get('blk46', []):
        L.append('  block %(block)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b)
    void_blk = {b['block'] for b in p.get('blk46', []) if b['plugged'] or b['power_save'] or b['error'] or b['hang']}
    c_blocks = [b['block'] for b in p.get('blk46', []) if b['block'].startswith('r46c')] + [k for k in by if k.startswith('c_')]
    L.append('  block C: ' + ('not run (prereg §5 C)' if not c_blocks else 'PRESENT, not in R84: %s' % sorted(set(c_blocks))))
    for k in ('therm', 'info', 'a_setup', 'a_v2', 'a_kinfo', 'a_shape', 'b_setup', 'b_alloc', 'b_v2', 'a_hang', 'b_hang', 'b_cap'):
        for f in by.get(k, []):
            L.append('  %s: ' % k + ', '.join('%s=%s' % kv_ for kv_ in f.items() if kv_[0] not in ('text',)))
    badsha = sorted({'%s:%s' % (f.get('kern'), f.get('sha256', '')[:8]) for f in by.get('build', []) if f.get('kern') in R84_SHA and f.get('sha256') != R84_SHA[f['kern']]})
    built = {f.get('kern') for f in by.get('build', [])}
    L.append('  kernel source hashes vs §0: %s; built: %s' % ('MISMATCH ' + ', '.join(badsha) if badsha else 'all match', ' '.join(sorted(built)) or '-'))
    sha_void = {{'strip2': 'strip', 'e62': 'e6', 'strip': 'r83', 'r83m': 'r83m', 'pers2': 'pers'}[x.split(':')[0]] for x in badsha}
    v2 = (by.get('a_v2') or [{}])[0]
    kinfo = {f['kern']: f for f in by.get('a_kinfo', [])}
    L.append('  fp_fma=%s single_fp_config=%s cap_us=%s; private_b: %s' % (v2.get('fp_fma', '-'), v2.get('single_fp_config', '-'), v2.get('cap_us', '-'),
             ', '.join('%s=%s' % (k, kinfo[k].get('private_b')) for k in ('strip2', 'e62', 'r83', 'r83m') if k in kinfo) or '-'))
    # A: cells, void per cell (cap line void=1 in any pass), faulty kernels (hw rule), hang
    a_hang = bool(by.get('a_hang')) or 'r46a' in void_blk
    capv = {}
    for f in by.get('a_cap', []):
        key = (f['m'], f['k'], f['seed'], f['kern'], f['keep'])
        capv[key] = capv.get(key, False) or f.get('void') == '1' or f.get('trip') == '1' or f.get('hang') == '1'
    nums = by.get('a_num', [])
    faulty = {f['kern'] for f in nums if f.get('err') not in (None, '0') or num(f.get('max_err_hw_rms')) is None or num(f['max_err_hw_rms']) > R84_HW} | sha_void
    cells = {}
    for f in by.get('a_cell', []):
        cells.setdefault((f['m'], f['k'], f['seed'], f['kern'], f['keep']), []).append(num(f['dev_us_p50']) if f.get('err') == '0' else None)
    t = {}
    for k, v in cells.items():
        good = [x for x in v if x and x > 0]
        t[k] = None if capv.get(k) or k[3] in faulty or len(good) < len(v) else med(good)
    pf = {(f['m'], f['k'], f['seed'], f['kern'], f['keep']): f for f in by.get('a_pf', [])}
    if by.get('a_pf'):
        L.append('\nA pre-flight (stage 2 only when stage 1 projects between the cap and 16 x the cap)')
        table(L, by['a_pf'], ['m', 'k', 'seed', 'kern', 'keep', 'stage', 'pf_cols', 'kept', 'pf_us', 'proj_us', 'cap_us', 'trip', 'hang', 'err'])
    if by.get('a_cell'):
        L.append('\nA cells (device time per launch, median of the 200 timed)')
        table(L, by['a_cell'], ['m', 'k', 'seed', 'pass', 'kern', 'keep', 'kept', 'touched_mb', 'dev_us_p50', 'wall_us', 'gbs', 'err', 'gpu_mhz', 'thermal_pwrlevel'])
    if by.get('a_cap'):
        L.append('\nA cap (batch = launches per host wait; void = trip or hang)')
        table(L, by['a_cap'], ['m', 'k', 'seed', 'pass', 'kern', 'keep', 'proj_us', 'batch', 'max_us', 'trip', 'hang', 'void'])
    if nums:
        L.append('\nA numerics (pass 1; faulty = max_err_hw_rms > 1e-4 of the output RMS; max_err_rms is the float64 figure, reported)')
        table(L, nums, ['m', 'k', 'seed', 'kern', 'keep', 'kept', 'nonempty', 'diff_vs_row', 'diff_vs_strip', 'max_err_rms', 'max_err_hw_rms', 'err'])
    seeds = {(m_, k_, s_) for (m_, k_, s_, kern, keep) in cells}
    shapes = sorted({(m_, k_) for m_, k_, s_ in seeds})
    def kgs(keep, kern='strip'):
        out = {}
        for m_, k_, s_ in seeds:
            r, x = t.get((m_, k_, s_, 'row', '1.0')), t.get((m_, k_, s_, kern, keep))
            if r and x:
                out[(m_, k_, s_)] = x / r / float(keep)
        return out
    kg6, kg1 = kgs('0.6'), kgs('1.0')
    per_shape = {sh: [v for (m_, k_, s_), v in kg6.items() if (m_, k_) == sh] for sh in shapes}
    enough = bool(shapes) and all(len(per_shape[sh]) >= 2 for sh in shapes)
    KG = med(list(kg6.values())) if enough and not a_hang and 'strip' not in faulty and 'row' not in faulty else None
    KG1 = med(list(kg1.values()))
    rowg = med([num(f['gbs']) for f in by.get('a_cell', []) if f['kern'] == 'row'])
    a2 = [f for f in by.get('a2', []) if 'sum_gbs' in f]
    a2skip = [f for f in by.get('a2', []) if f.get('skipped') == 'cap']
    a2s = num(a2[0]['sum_gbs']) if a2 else None
    L.append('\nR84 A: row GB/s (median) %s; kg at keep 0.6 (median of %d) %s; per shape %s; kg at keep 1.0 %s; A2 sum %s GB/s (gpu %s, cpu %s)%s; 12-line on the bus (memo-25, not a pass line) 42.4 to 44.0' % (
        fmt(rowg, '%.2f'), len(kg6), fmt(KG), ', '.join('%sx%s %s' % (sh[0], sh[1], fmt(med(per_shape[sh]))) for sh in shapes) or '-', fmt(KG1), fmt(a2s, '%.2f'),
        a2[0].get('gpu_gbs', '-') if a2 else '-', a2[0].get('cpu_gbs', '-') if a2 else '-', ' (skipped=cap, max_us %s)' % a2skip[0].get('max_us') if a2skip else ''))
    d1 = [int(f['diff_vs_row']) for f in nums if f['kern'] == 'strip' and f['keep'] == '1.0' and f.get('diff_vs_row', '-1') != '-1']
    de = [int(f['diff_vs_strip']) for f in nums if f['kern'] == 'e6' and f.get('diff_vs_strip', '-1') != '-1']
    L.append('  elements strip v2 1.0 vs row: %s; E6 v2 vs strip v2: %s; faulty kernels (void): %s; void cells (cap): %d' % (
        d1 or '-', de or '-', sorted(faulty) or 'none', sum(1 for v in capv.values() if v)))
    if KG is None and not a_hang:
        pj = {}
        for m_, k_, s_ in seeds:
            r, f = t.get((m_, k_, s_, 'row', '1.0')), pf.get((m_, k_, s_, 'strip', '0.6'))
            if r and f and (num(f.get('proj_us')) or 0) > 0:
                pj[(m_, k_, s_)] = num(f['proj_us']) / r / 0.6
        L.append('  kg void (fewer than 2 of 3 seeds per shape, or faulty); projected kg from proj_us (unscored): %s' % fmt(med(list(pj.values()))))
    if a_hang:
        va = 'VOID (block A: hang, missed deadline or block void)'
    elif KG is None:
        va = 'VOID (kg not scorable)'
    elif KG > 2.0 or (a2s is not None and a2s < 38):
        va = 'KILL (kg > 2.0 or A2 sum < 38)'
    elif KG <= 1.30 and a2s is not None:
        va = 'PASS (kg <= 1.30 and A2 sum >= 38)'
    elif KG <= 1.30:
        va = 'kg pass, A2 not measured' + (' (skipped by the cap)' if a2skip else '')
    else:
        va = 'OPEN (1.30 < kg <= 2.0; re-price with clyde_r84_z5.py; DeepSeek under 12 at kg >= 1.63, Llama-2 at >= 1.89)'
    L.append('  A as written: ' + va)
    # A-E6
    k6 = []
    for m_, k_, s_ in seeds:
        x, e = t.get((m_, k_, s_, 'strip', '0.6')), t.get((m_, k_, s_, 'e6', '0.6'))
        if x and e:
            k6.append(e / x / E6_BYTES)
    K6 = med(k6) if KG is not None and 'e6' not in faulty and not a_hang else None
    L.append('R84 A-E6: k6 = (t_E6v2 / t_stripv2 at keep 0.6) / %.4f, median of %d: %s' % (E6_BYTES, len(k6), fmt(K6)))
    ve = ('VOID or not measured' if K6 is None else 'KILL (k6 > 1.10)' if K6 > 1.10 else 'PASS (k6 <= 1.05)' if K6 <= 1.05 else 'OPEN (1.05 < k6 <= 1.10; re-price)')
    L.append('  A-E6 as written: ' + ve)
    # A-ATT: same method for both terms: dev_us_p50 when both ran at full size, else proj_us for both
    def att(num_k, den_k):
        out = {}
        for m_, k_, s_ in seeds:
            a, b = t.get((m_, k_, s_, num_k, '0.6')), t.get((m_, k_, s_, den_k, '0.6'))
            if a and b:
                out[(m_, k_, s_)] = (a / b, a, b, 'dev')
                continue
            fa, fb = pf.get((m_, k_, s_, num_k, '0.6')), pf.get((m_, k_, s_, den_k, '0.6'))
            pa, pb = num((fa or {}).get('proj_us')), num((fb or {}).get('proj_us'))
            if pa and pb and pa > 0 and pb > 0:
                out[(m_, k_, s_)] = (pa / pb, pa, pb, 'proj')
        return out
    rho = att('r83m', 'r83')
    ran83 = [v for (m_, k_, s_, kern, keep), v in t.items() if kern == 'r83' and v and v <= R84_CAP_US]
    v83 = med([b for (m_, k_, s_), (r_, a, b, how) in rho.items() if (m_, k_) == ('11008', '4096')])
    RHO = med([r_ for r_, a, b, how in rho.values()])
    U = med([r_ for r_, a, b, how in att('strip', 'r83m').values()])
    L.append('R84 A-ATT: rho = t(r83m) / t(r83) at keep 0.6, median of %d (%s): %s; r83 on 11008x4096 %s us (R83: 97,000; method band 48,500 to 194,000); u = t(strip v2) / t(r83m) %s' % (
        len(rho), '/'.join(sorted({how for r_, a, b, how in rho.values()})) or '-', fmt(RHO, '%.4f'), fmt(v83, '%.0f'), fmt(U, '%.4f')))
    if 'r83' in faulty or 'r83m' in faulty or a_hang:
        vt = 'not read (faulty kernel or block A void)'
    elif ran83:
        vt = 'R83 defect did not reproduce (r83 ran inside the cap); rho not read'
    elif RHO is None or v83 is None:
        vt = 'not measured'
    elif not 48500 <= v83 <= 194000:
        vt = 'method in doubt (rho reported, no conclusion on fma())'
    elif RHO <= 0.10:
        vt = 'rho <= 0.10: strict fma() is the main cause' + (' (software fma(), fp_fma=0)' if v2.get('fp_fma') == '0' else ' (slow fma() although the driver reports a fused unit, fp_fma=1)' if v2.get('fp_fma') == '1' else '')
    elif RHO <= 0.50:
        vt = '0.10 < rho <= 0.50: fma() a large part, not all (read private_b and u)'
    else:
        vt = 'rho > 0.50: fma() not the main cause' + ('; r83 private_b > 0: spills next' if num(kinfo.get('r83', {}).get('private_b')) else '; cause open')
    L.append('  A-ATT (diagnosis, not scored): ' + vt)
    # B
    reps = [f for f in by.get('b', []) if 'rep' in f]
    bvoidcap = any(f.get('void') == 'cap' for f in by.get('b', []))
    if by.get('b_pf'):
        L.append('\nB pre-flight and sizing')
        table(L, by['b_pf'], ['shape', 'stage', 'pf_cols', 'kept', 'pf_us', 'proj_us', 'launch_us', 'cap_us', 'trip', 'err'])
    if reps:
        L.append('\nB repeats')
        table(L, reps, ['rep', 'order', 'launched_dev_us', 'launched_wall_us', 'pers_dev_us', 'nowait_dev_us', 'jf_us', 'rf', 'join_seen_p50_us', 'diff_pers', 'diff_nowait',
                        'wd_pers', 'wd_nowait', 'exit_pers', 'exit_nowait', 'err'])
    ch = [f for k, f, blk in p.get('x4', []) if k == 'child' and f.get('blk') == 'r46b_c']
    ngr = int(num((by.get('b_v2') or [{}])[0].get('ngroups')) or 0)
    wd = any(f.get('wd_pers') == '1' or f.get('wd_nowait') == '1' for f in reps)
    ok = [f for f in reps if f.get('wd_pers') == '0' and f.get('wd_nowait') == '0' and (num(f.get('pers_dev_us')) or 0) > 0 and (num(f.get('nowait_dev_us')) or 0) > 0]
    JF, RF = med([num(f['jf_us']) for f in ok]), med([num(f['rf']) for f in ok])
    diff = sum(1 for f in reps if f.get('diff_pers') != '0' or f.get('diff_nowait') != '0')
    L.append('R84 B: ngroups %d; J_F (median of %d) %s us; r_F %s; watchdog %d; repeats with differing elements %d; cap trips %d; hang lines %d; child %s' % (
        ngr, len(ok), fmt(JF, '%.2f'), fmt(RF, '%.4f'), int(wd), diff, len(by.get('b_cap', [])), len(by.get('b_hang', [])),
        ', '.join('rc=%s timeout=%s' % (f.get('rc'), f.get('timeout')) for f in ch) or '-'))
    if bvoidcap:
        vb = 'VOID (void=cap: fewer than 2 groups fit the cap)'
    elif (wd or by.get('b_hang') or by.get('b_cap') or diff or 'r46b' in void_blk or 'pers' in sha_void or 'strip' in sha_void
          or any(f.get('timeout') == '1' or f.get('rc') == '4' for f in ch) or JF is None):
        vb = 'VOID (hang, missed deadline, child exit or timeout, cap trip, differing elements, block void or not measured)'
    elif ngr < 4:
        vb = 'not scored (ngroups %d < 4); J_F %s us, r_F %s reported' % (ngr, fmt(JF, '%.2f'), fmt(RF, '%.4f'))
    elif JF > 18 or RF < 0.80:
        vb = 'KILL (J_F > 18 us or r_F < 0.80; DeepSeek under 12 at J_F >= 32 us or r_F <= 0.69)'
    elif JF <= 10 and RF >= 0.90:
        vb = 'PASS (J_F <= 10 us and r_F >= 0.90)'
    else:
        vb = 'OPEN (re-price at the measured J_F and r_F)'
    L.append('  B as written: ' + vb)
    return L


R84C_SHA = {'q6k2': '359d4fe434287a7fda550100335a1a178a32a64d5562df5c8f306519f2187b0f',    # upstream gemv_noshuffle_q6_k_f32.cl at 620d2225c
            'q6k4g': 'b3d9b60f6673072ff5bbe9c5dfa5b1232bb33beb4ae714d5e89d34755cf12c43'}   # gemv_noshuffle_q6_k_f32_o4.cl (built with -DQ6K_O4_GLOBAL)


def r84report(p):
    """R84 amendment 2, block C (kit r50, block r84c): the Q6_K output head per cell. Data only; the pass / kill lines are the
    amendment's. A cell is void on: its kernel not built or a source hash other than upstream's, a pre-flight or in-run cap trip,
    a hang, the block void (charger, power saving, error, app timeout); 'wrong' when the numerics line is not ok (nbad > 0 or a
    launch error). Every number is *device* on a phone report."""
    R = p.get('r84') or []
    if not R and not p.get('blk84'):
        return []
    by = {}
    for kind, f in R:
        by.setdefault(kind, []).append(f)
    L = ['\nR84 C: Q6_K output head (kit r50, block r84c; numbers *device*; GB/s = Q6_K bytes of the rows read / device time)']
    for b in p.get('blk84', []):
        L.append('  block %(block)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b)
    bvoid = any(b['plugged'] or b['power_save'] or b['error'] or b['hang'] for b in p.get('blk84', []))
    for k in ('info', 'setup'):
        for f in by.get(k, []):
            L.append('  %s: ' % k + ', '.join('%s=%s' % kv_ for kv_ in f.items()))
    src = {f.get('kern'): f.get('sha256') for f in by.get('src', [])}
    bsha = {f.get('kern'): f.get('sha256') for f in by.get('build', [])}
    built = {f.get('kern'): f.get('built') == '1' for f in by.get('kinfo', [])}
    badk = {k for k in R84C_SHA if src.get(k) != R84C_SHA[k] or bsha.get(k) != R84C_SHA[k] or not built.get(k)}
    for k in sorted(R84C_SHA):
        ki = next((f for f in by.get('kinfo', []) if f.get('kern') == k), {})
        L.append('  kernel %s: source hash %s, built=%s, private_b=%s, wg_max=%s%s' % (k, 'upstream' if src.get(k) == R84C_SHA[k] == bsha.get(k) else 'MISMATCH or missing',
                 ki.get('built', '-'), ki.get('private_b', '-'), ki.get('wg_max', '-'), '; VOID' if k in badk else ''))
    hang = bool(by.get('hang')) or bvoid
    key = lambda f: (f.get('v'), f.get('rows'), f.get('kern'))
    pf = {key(f): f for f in by.get('pf', [])}
    nm = {key(f): f for f in by.get('num', [])}
    sd = {key(f): f for f in by.get('side', [])}
    share = {(f.get('v'), f.get('rows')): f.get('share') for f in by.get('rows', [])}
    rows = []
    for f in by.get('cell', []):
        k = key(f); n = nm.get(k, {}); s_ = sd.get(k, {})
        st = ('VOID (block)' if bvoid else 'VOID (kernel)' if k[2] in badk else 'VOID (cap)' if f.get('void') == '1' or f.get('trip') == '1'
              else 'VOID (hang)' if f.get('hang') == '1' else 'WRONG (numerics)' if n.get('ok') != '1' else 'ok')
        rows.append({'v': k[0], 'rows': k[1], 'share': share.get(k[:2], ''), 'kern': k[2], 'route': f.get('route'), 'proj_us': pf.get(k, {}).get('proj_us', ''),
                     'nbad': n.get('nbad', ''), 'max_rel_rms': n.get('max_rel_rms', ''), 'dev_us_p50': f.get('dev_us_p50'), 'gbs': f.get('gbs') if st == 'ok' else '-',
                     'batch': f.get('batch'), 'max_us': f.get('max_us'), 'side_gpu_gbs': s_.get('gpu_gbs', s_.get('skipped', '')), 'side_gpu_dev_gbs': s_.get('gpu_dev_gbs', ''),
                     'side_cpu_gbs': s_.get('cpu_gbs', ''), 'side_sum_gbs': s_.get('sum_gbs', ''), 'side_void': s_.get('void', ''), 'status': st})
    if rows:
        L.append('\nR84 C cells (route=1: the kernel upstream would pick for this many rows; side_* = beside four CPU K1 threads, 10 s)')
        table(L, rows, ['v', 'rows', 'share', 'kern', 'route', 'proj_us', 'nbad', 'max_rel_rms', 'dev_us_p50', 'gbs', 'batch', 'max_us',
                        'side_gpu_gbs', 'side_gpu_dev_gbs', 'side_cpu_gbs', 'side_sum_gbs', 'side_void', 'status'])
    for v in ('yi', 'llama2', 'deepseek'):
        sh = [r for r in rows if r['v'] == v and r['share'] not in ('', '1.0000') and r['status'] == 'ok' and r['route'] == '1']
        if sh:
            r = sh[0]
            L.append('  %s at the GPU share (rows %s, upstream route %s): alone %s GB/s, beside the CPU %s GB/s (device time %s GB/s), CPU %s, sum %s' % (
                v, r['rows'], r['kern'], r['gbs'], r['side_gpu_gbs'] or '-', r['side_gpu_dev_gbs'] or '-', r['side_cpu_gbs'] or '-', r['side_sum_gbs'] or '-'))
        else:
            L.append('  %s at the GPU share: no valid cell on the upstream route' % v)
    L.append('  block C: ' + ('STOPPED (hang or block void); lines before it are reported, unscored' if hang else 'returned'))
    return L


def r84dreport(p):
    """R84 amendment 3, block D (kit r51, block r84d): the CPU plain Q4_0 dot, stock / nosub / b1s. Data only; the pass / kill lines are the
    amendment's. Field names are the probe's (d_id_*, d_hot_ns_blk, d_cold_gbs, d_thr). A D-HOT position is 'off-core' when its thread was
    not on its cpu at the start or the end (d_thr) or at any timed rep (off_reps > 0); a D-COLD cell when any thread i was not on cpu 4 + i
    at the start or the end. The block is void on charger, power saving, an error line or a hang. Every number is *device* on a phone
    report; cyc_blk = ns x MHz / 1000 is arithmetic on them (the mean of the cpu's cur freq before / after both positions)."""
    R = p.get('r84d') or []
    if not R and not p.get('blk84d'):
        return []
    by = {}
    for kind, f in R:
        by.setdefault(kind, []).append(f)
    L = ['\nR84 D: CPU plain Q4_0 dot, stock / nosub / b1s (kit r51, block r84d; numbers *device*)']
    for b in p.get('blk84d', []):
        L.append('  block %(block)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b)
    bvoid = any(b['plugged'] or b['power_save'] or b['error'] or b['hang'] for b in p.get('blk84d', [])) or any('error' in f for k, f in R)
    for f in by.get('id', []):
        L.append('  D-ID: d_id_rows=%s d_id_mis_nosub=%s d_id_mis_b1s=%s (controls bad_m %s, bad_o %s, must be > 0; max_lane %s; magic_mis %s; '
                 'rows at 4096 %s, at 11008 %s; d_thr %s; ok=%s) -> %s' % (f.get('d_id_rows'), f.get('d_id_mis_nosub'), f.get('d_id_mis_b1s'), f.get('mis_bad_m'),
                 f.get('mis_bad_o'), f.get('max_lane'), f.get('magic_mis'), f.get('rows_4096'), f.get('rows_11008'), f.get('d_thr'), f.get('ok'),
                 'IDENTICAL' if f.get('ok') == '1' and f.get('d_id_mis_nosub') == '0' and f.get('d_id_mis_b1s') == '0' and (num(f.get('d_id_rows')) or 0) >= 100000 else 'NOT SHOWN'))
    if not by.get('id'):
        L.append('  D-ID: no line')
    def oncpu(thr, cpus):   # 'a>b,c>d' against the cpu each thread should be on
        try:
            ps = [t.split('>') for t in thr.split(',')]
            return len(ps) == len(cpus) and all(int(a) == c and int(b) == c for (a, b), c in zip(ps, cpus))
        except (AttributeError, ValueError):
            return False
    rows = []
    for cpu in ('4', '7'):
        pos = [f for f in by.get('hot', []) if f.get('cpu') == cpu]
        for k in ('stock', 'nosub', 'b1s'):
            ps = [f for f in pos if f.get('kern') == k]
            if not ps:
                continue
            reps = [num(v) for f in ps for v in f.get('ns_reps', '').split('/') if num(v) is not None]
            mh = [num(f.get(x)) for f in ps for x in ('mhz_before', 'mhz_after') if num(f.get(x)) is not None]
            off = [f for f in ps if not oncpu(f.get('d_thr'), [int(cpu)]) or f.get('off_reps') != '0']
            ns = statistics.median(reps) if reps else None; mhz = sum(mh) / len(mh) if mh else None
            rows.append({'cpu': cpu, 'kern': k, 'positions': '/'.join(f.get('pos', '') for f in ps), 'd_hot_ns_blk': fmt(ns, '%.4f'),
                         'pos_medians': '/'.join(f.get('d_hot_ns_blk', '') for f in ps), 'reps': len(reps), 'mhz_before_after': ' '.join('%s>%s' % (f.get('mhz_before'), f.get('mhz_after')) for f in ps), 'mhz_range': ' '.join(f.get('mhz_range', '-') for f in ps),
                         'cell_s': '/'.join(f.get('cell_s', '-') for f in ps),
                         'cap': ' '.join('%s>%s' % (f.get('cap_before'), f.get('cap_after')) for f in ps), 'cyc_blk': fmt(ns * mhz / 1000 if ns and mhz and mhz > 0 else None),
                         'd_thr': ' '.join(f.get('d_thr', '') for f in ps), 'status': 'VOID (block)' if bvoid else 'VOID (off-core)' if off else 'ok', '_ns': ns})
    if rows:
        L.append('\nR84 D-HOT (one thread, 64 x 4096 L2-resident; d_hot_ns_blk = median of every timed rep of both ABBA positions, ns per 32-weight block)')
        table(L, rows, ['cpu', 'kern', 'positions', 'd_hot_ns_blk', 'pos_medians', 'reps', 'cell_s', 'mhz_before_after', 'mhz_range', 'cap', 'cyc_blk', 'd_thr', 'status'])
        for cpu in ('4', '7'):
            r = {x['kern']: x for x in rows if x['cpu'] == cpu}
            okr = lambda a, b: a in r and b in r and r[a]['status'] == r[b]['status'] == 'ok' and r[a]['_ns'] and r[b]['_ns']
            L.append('  cpu %s ratios (time): b1s / nosub %s, b1s / stock %s, nosub / stock %s; outputs identical across kernels: %s' % (cpu,
                     fmt(r['b1s']['_ns'] / r['nosub']['_ns']) if okr('b1s', 'nosub') else '-', fmt(r['b1s']['_ns'] / r['stock']['_ns']) if okr('b1s', 'stock') else '-',
                     fmt(r['nosub']['_ns'] / r['stock']['_ns']) if okr('nosub', 'stock') else '-',
                     ','.join(f.get('id', '?') for f in by.get('hot_sum', []) if f.get('cpu') == cpu) or '-'))
    for f in by.get('cold_image', []):
        L.append('\nR84 D-COLD image: ' + ', '.join('%s=%s' % kv_ for kv_ in f.items()))
    for f in by.get('cold_first', []):
        L.append('  cold-ish first pass (read, page cache dropped after the write): d_cold_first_gbs=%s secs=%s majflt=%s d_thr=%s' % (f.get('d_cold_first_gbs'), f.get('secs'), f.get('majflt'), f.get('d_thr')))
    cells = []
    for f in by.get('cold', []):
        off = not oncpu(f.get('d_thr'), [4, 5, 6, 7])
        cells.append({'pos': f.get('pos'), 'kern': f.get('kern'), 'd_cold_gbs': f.get('d_cold_gbs'), 'passes': f.get('passes'), 'cap4_s': f.get('cap4_s'), 'cap7_s': f.get('cap7_s'),
                      'cur4_s': f.get('cur4_s'), 'cur7_s': f.get('cur7_s'), 'ddr_cur_freq': f.get('ddr_cur_freq'), 'majflt': f.get('majflt'), 'id_vs_stock': f.get('id_vs_stock'),
                      'd_thr': f.get('d_thr'), 'status': 'VOID (block)' if bvoid else 'VOID (off-core)' if off else 'WRONG (identity)' if f.get('id_vs_stock') == '0' else 'ok'})
    if cells:
        L.append('R84 D-COLD cells (threads on cpus 4-7, ABBA read / stock / nosub / b1s; GB/s = Q4_0 bytes read / wall; caps and cur in MHz once a second)')
        table(L, cells, ['pos', 'kern', 'd_cold_gbs', 'passes', 'cap4_s', 'cap7_s', 'cur4_s', 'cur7_s', 'ddr_cur_freq', 'majflt', 'id_vs_stock', 'd_thr', 'status'])
        g = {}
        for c in cells:
            if c['status'] == 'ok' and num(c['d_cold_gbs']) is not None:
                g.setdefault(c['kern'], []).append(num(c['d_cold_gbs']))
        L.append('  d_cold_gbs, mean of the valid ABBA cells: ' + ', '.join('%s %s (n=%d)' % (k, fmt(sum(g[k]) / len(g[k])), len(g[k])) if k in g else '%s -' % k
                                                                     for k in ('read', 'stock', 'nosub', 'b1s')))
    L.append('  block D: ' + ('VOID (charger, power saving, error or hang); lines are reported, unscored' if bvoid else 'returned'))
    return L


def r86retry(fs, key):
    """the probe retries a cell once after void=placement: an attempt=1 line replaces the attempt=0 line of the same key before it"""
    out = []
    for f in fs:
        if f.get('attempt', '0') != '0' and out and key(out[-1]) == key(f):
            out[-1] = dict(f, retried='1')
        else:
            out.append(f)
    return out


def r86report(p):
    """R86 part 1 (kit r52, blocks r86k / r86z / r86p / r86j): data only; the pass / kill lines are the pre-registration's. Field names are
    the probe's. kg = (median dev_us_p50 of the kernel / median dev_us_p50 of the dense row kernel) / keep, per shape, over the cells with
    void=0; a kernel is void on any identity mismatch (S2 also when its sub-group is not 64); a cell stopped by the cap, a hang or an error
    is dropped. A block is void on charger, power saving, an error or a hang. Every number is *device* on a phone report."""
    R = p.get('r86') or []
    if not R and not p.get('blk86'):
        return []
    by = {}
    for kind, f, blk in R:
        by.setdefault(kind, []).append(f)
    L = ['\nR86 part 1: lane parts (kit r52, blocks r86k / r86z / r86p / r86j; numbers *device*)']
    bv = {}
    for b in p.get('blk86', []):
        L.append('  block %(block)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b)
        bv[b['block']] = bool(b['plugged'] or b['power_save'] or b['error'] or b['hang'])
    for kind, f, blk in R:
        if 'error' in f:
            bv[blk] = True
    vb = lambda blk: 'VOID (block)' if bv.get(blk) else ''
    # K
    sg = by.get('k_sg', [])
    ids = by.get('k_id', [])
    if sg or ids or by.get('k_cell'):
        s2sg = sg[-1].get('s2_sg') if sg else None
        for f in sg:
            L.append('  K sub-group of S2: query %s, count %s, in-kernel %s (%s), s2_sg=%s -> %s' % (f.get('sg_query'), f.get('sg_count'), f.get('kernel_size'), f.get('src'), f.get('s2_sg'),
                     'ok' if f.get('void') == '0' and f.get('s2_sg') == '64' else 'S2 VOID (sub-group)'))
        for f in by.get('k_kinfo', []):
            L.append('  K kinfo %s: built=%s wg_max=%s private_b=%s local_b=%s' % (f.get('kern'), f.get('built'), f.get('wg_max'), f.get('private_b'), f.get('local_b')))
        idok_s2 = bool(ids) and all(f.get('ok_s2') == '1' and f.get('s2_vs_strip2') == '0' and (num(f.get('s2bad_vs_strip2')) or 0) > 0 for f in ids)
        idok_m = bool(ids) and all(f.get('ok_m') == '1' and f.get('m_vs_row_x0') == '0' for f in ids) and \
            all((num(f.get('mbad_vs_row_x0')) or 0) > 0 for f in ids if f.get('keep') != '1.0')
        L.append('  K identity: S2 vs strip2 %s (%d lines), M vs row on x0 %s' % ('IDENTICAL' if idok_s2 else 'NOT SHOWN', len(ids), 'IDENTICAL' if idok_m else 'NOT SHOWN'))
        void = {'s2': not idok_s2 or s2sg != '64' or bool(sg and sg[-1].get('void') != '0'), 'm': not idok_m}
        void['s2load'] = void['s2arith'] = void['s2']
        t = {}; drop = {}
        for f in by.get('k_cell', []):
            k = f.get('kern'); sh = '%sx%s' % (f.get('m'), f.get('k'))
            if f.get('void') != '0':
                drop[k] = drop.get(k, 0) + 1
                continue
            v = num(f.get('dev_us_p50'))
            if v is not None and v > 0:
                t.setdefault((sh, k), []).append((v, num(f.get('keep')) or 1.0))
        shapes = sorted({sh for sh, k in t}); rows = []
        kg = {}
        for k in ('row', 'r83m', 's2', 'm', 's2load', 's2arith'):
            if not any(kk == k for sh, kk in t) and k not in drop:
                continue
            r = {'kern': k, 'dropped_cells': drop.get(k, 0)}
            gs = []
            for sh in shapes:
                c = t.get((sh, k)); c0 = t.get((sh, 'row'))
                tk = statistics.median(v for v, kp in c) if c else None; tr = statistics.median(v for v, kp in c0) if c0 else None
                r['t_us ' + sh] = fmt(tk, '%.2f'); r['n ' + sh] = len(c) if c else 0
                if tk and tr and k != 'row':
                    g = tk / tr / c[0][1]; gs.append(g); r['kg ' + sh] = fmt(g)
            r['kg'] = fmt(statistics.median(gs)) if len(gs) == 2 and len(shapes) == 2 else '-'
            r['status'] = vb('r86k') or ('VOID (identity or sub-group)' if void.get(k) else 'ok' if k == 'row' or r['kg'] != '-' else 'not measured (needs both shapes)')
            if r['status'] == 'ok' and r['kg'] != '-':
                kg[k] = num(r['kg'])
            rows.append(r)
        if rows:
            L.append('R86 K cells (dev_us_p50 medians over seeds and both passes; kg = (t / t_row) / keep; row is dense)')
            table(L, rows, ['kern'] + ['t_us ' + sh for sh in shapes] + ['n ' + sh for sh in shapes] + ['kg ' + sh for sh in shapes] + ['kg', 'dropped_cells', 'status'])
            best = min((kg[k], k) for k in ('s2', 'm') if k in kg) if any(k in kg for k in ('s2', 'm')) else None
            L.append('  K: better of S2 and M: %s' % ('%s kg %.3f' % (best[1], best[0]) if best else '-'))
            for k in ('s2load', 's2arith'):
                a = [x for x in rows if x['kern'] == k]; b = [x for x in rows if x['kern'] == 's2']
                if a and b:
                    L.append('  K attribution %s / s2 (time): ' % k + ', '.join('%s %s' % (sh, fmt(num(a[0]['t_us ' + sh]) / num(b[0]['t_us ' + sh])) if num(a[0].get('t_us ' + sh)) and num(b[0].get('t_us ' + sh)) else '%s -' % sh) for sh in shapes))
    # Z
    for f in by.get('z_id', []):
        okz = f.get('ok') == '1' and f.get('mis_k1zm_k1') == '0' and f.get('mis_k1_stock') == '0' and (num(f.get('mis_bad1')) or 0) > 0 and (num(f.get('mis_bad2')) or 0) > 0
        L.append('  Z-ID: rows=%s mis_k1zm_k1=%s mis_k1_stock=%s (controls bad1 %s, bad2 %s, must be > 0; e128 k1 %s, k1zm %s; magic_mis %s; pin %s; void %s) -> %s' % (f.get('rows'), f.get('mis_k1zm_k1'),
                 f.get('mis_k1_stock'), f.get('mis_bad1'), f.get('mis_bad2'), f.get('e128_k1'), f.get('e128_k1zm'), f.get('magic_mis'), f.get('pin'), f.get('void'),
                 'IDENTICAL' if okz and f.get('void') == '0' else 'NOT SHOWN'))
    for f in by.get('z_cold_first', []):
        L.append('  Z cold first pass (read): gbs=%s secs=%s majflt=%s pins=%s void=%s' % (f.get('gbs'), f.get('secs'), f.get('majflt'), f.get('pins'), f.get('void')))
    zc = r86retry(by.get('z_cold', []), lambda f: f.get('pos'))
    if zc:
        cells = [{'pos': f.get('pos'), 'kern': f.get('kern'), 'attempt': f.get('attempt'), 'gbs': f.get('gbs'), 'passes': f.get('passes'), 'cap4_s': f.get('cap4_s'), 'cap7_s': f.get('cap7_s'),
                  'cur4_s': f.get('cur4_s'), 'cur7_s': f.get('cur7_s'), 'majflt': f.get('majflt'), 'id_vs_k1': f.get('id_vs_k1'), 'pins': f.get('pins'), 'off_passes': f.get('off_passes'),
                  'status': vb('r86z') or ('ok' if f.get('void') == '0' else 'VOID (%s)' % f.get('void'))} for f in zc]
        L.append('R86 Z cells (threads on cpus 4-7, ABBA; gbs = touched bytes / wall; a retried cell shows attempt 1)')
        table(L, cells, ['pos', 'kern', 'attempt', 'gbs', 'passes', 'cap4_s', 'cap7_s', 'cur4_s', 'cur7_s', 'majflt', 'id_vs_k1', 'pins', 'off_passes', 'status'])
        g = {}
        for c in cells:
            if c['status'] == 'ok' and num(c['gbs']) is not None:
                g.setdefault(c['kern'], []).append(num(c['gbs']))
        mean = lambda k: sum(g[k]) / len(g[k]) if k in g else None
        L.append('  Z gbs, mean of the valid ABBA cells: ' + ', '.join('%s %s (n=%d)' % (k, fmt(mean(k)), len(g[k])) if k in g else '%s -' % k for k in ('read', 'k1', 'k1zm', 'b1s')))
        L.append('  Z: k1zm / K1 (touched GB/s) %s' % (fmt(mean('k1zm') / mean('k1')) if mean('k1zm') and mean('k1') else '-'))
    # P
    pc = r86retry(by.get('p_cell', []), lambda f: (f.get('gpu'), f.get('cpu')))
    if pc:
        cells = [dict({k: f.get(k) for k in ('gpu', 'cpu', 'attempt', 'secs', 'cpu_gbs', 'cpu_gbs_thr', 'gpu_gbs', 'gpu_dev_gbs', 'gpu_busy', 'gpu_launches', 'batch', 'max_us', 'pins', 'off_calls')},
                      status=vb('r86p') or ('ok' if f.get('void') == '0' else 'VOID (%s)' % f.get('void'))) for f in pc]
        L.append('R86 P cells (GPU feeder on cpus 0-3, four CPU threads on 4-7; cpu_gbs touched, gpu_gbs bytes / wall)')
        table(L, cells, ['gpu', 'cpu', 'attempt', 'secs', 'cpu_gbs', 'cpu_gbs_thr', 'gpu_gbs', 'gpu_dev_gbs', 'gpu_busy', 'gpu_launches', 'batch', 'max_us', 'pins', 'off_calls', 'status'])
        r = [c for c in cells if c['gpu'] == 'row' and c['cpu'] == 'k1']
        L.append('  P: row beside K1: ' + ('cpu_gbs %s, gpu_gbs %s (%s)' % (r[0]['cpu_gbs'], r[0]['gpu_gbs'], r[0]['status']) if r else '-'))
    # J
    for f in by.get('j_pad_cal', []):
        L.append('  J pad calibration: n=%s us=%s us_per_iter=%s icpt_us=%s trip=%s' % (f.get('n'), f.get('us'), f.get('us_per_iter'), f.get('icpt_us'), f.get('trip')))
    jc = r86retry(by.get('j_cell', []), lambda f: (f.get('form'), f.get('margin_us')))
    if jc:
        ref = [num(f.get('join_us_p50')) for f in jc if f.get('form') == 'launched' and f.get('void') == '0' and num(f.get('join_us_p50')) is not None]
        ref = statistics.median(ref) if ref else None
        cells = []
        for f in jc:
            seen = f.get('wrong_hit') == '0' and f.get('stale') == '0' and f.get('seen_disagree') == '0'
            cells.append(dict({k: f.get(k) for k in ('form', 'margin_us', 'attempt', 'joins', 'checked', 'misses', 'miss_pct', 'injected', 'wrong', 'wrong_hit', 'stale', 'seen_disagree',
                                                     'join_us_p50', 'join_us_p90', 'after_pad_us_p50', 'after_pad_us_p90', 'pad_us_p50', 'cpu_gbs', 'pins')},
                              join_vs_launched=fmt(num(f.get('join_us_p50')) / ref) if ref and num(f.get('join_us_p50')) is not None else '-',
                              late_write_seen='yes' if seen else 'NO', status=vb('r86j') or ('ok' if f.get('void') == '0' else 'VOID (%s)' % f.get('void'))))
        L.append('R86 J cells (600 joins each; a miss relaunches; launched = the reference join; after_pad = copy start - pad end)')
        table(L, cells, ['form', 'margin_us', 'attempt', 'joins', 'checked', 'misses', 'miss_pct', 'injected', 'wrong', 'wrong_hit', 'stale', 'seen_disagree', 'late_write_seen',
                         'join_us_p50', 'join_us_p90', 'join_vs_launched', 'after_pad_us_p50', 'after_pad_us_p90', 'pad_us_p50', 'cpu_gbs', 'pins', 'status'])
        L.append('  J: launched join_us_p50 (reference) %s; outputs wrong in any cell: %s' % (fmt(ref, '%.2f'), 'YES' if any(c['wrong'] not in ('0', None) for c in cells) else 'no'))
    for blk in ('r86k', 'r86z', 'r86p', 'r86j'):
        if blk in bv:
            L.append('  block %s: %s' % (blk, 'VOID (charger, power saving, error or hang); lines are reported, unscored' if bv[blk] else 'returned'))
    return L


def r87report(p):
    """R87 (kit r54): blocks r87s (D2, single-submission chain), r87g (D4 / E31-2 K1g, and D3 b1s beside the GPU), r87z (E32-3 zigzag GPU
    column kernel) and l31 (0038: Adreno identity, the GPU copy at the design size, CPU rows beside the GPU, residency), one l31 block per
    subject. Data only: the pass and kill columns apply the lines of the R87 brief as printed beside them; the pre-registration's lines
    decide. A cell is VOID when its own void field is not 0 (identity, cap, cap_sub, hang, err, wrong, placement, nogpu); a block is VOID
    on charger, power saving, an error or a hang, and its cells are listed but not used. Every number is *device* on a phone report."""
    R = p.get('r87') or []
    if not R and not p.get('blk87'):
        return []
    L = ['\nR87: single-submission joins, K1g, zigzag column kernel, lane cell l31 (kit r54; numbers *device*)']
    bv = {}
    for b in p.get('blk87', []):
        L.append('  block %(name)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b
                 + (' SKIPPED (%s): not run, no data' % b['skipped'] if b.get('skipped') else ''))
        bv[b['name']] = bool(b['plugged'] or b['power_save'] or b['error'] or b['hang'])
    for kind, f, blk in R:
        if 'error' in f:
            bv[blk] = True
    by = {}
    for kind, f, blk in R:
        by.setdefault((blk, kind), []).append(f)
    st = lambda f, blk: 'VOID (block)' if bv.get(blk) else 'ok' if f.get('void', '0') == '0' else 'VOID (%s)' % f.get('void')
    # r87s (D2)
    sc = r86retry(by.get(('r87s', 's_cell'), []), lambda f: (f.get('form'), f.get('margin_us')))
    if sc:
        rows = []
        for f in sc:
            s = st(f, 'r87s'); r = {k: f.get(k) for k in ('form', 'd', 'margin_us', 'attempt', 'subs', 'discarded', 'miss_pct', 'miss_in_pct', 'miss_b_pct', 'wrong', 'wrong_hit', 'stale',
                                                         'gap_in_mean', 'gap_in_p50', 'gap_in_p90', 'n_in', 'gap_b_mean', 'gap_b_p50', 'gap_b_p90', 'n_b', 'gap_all_mean', 'gap_all_p50', 'gap_all_p90')}
            ok = s == 'ok' and f.get('form') == 'sub'
            r['pass_line'] = ('yes' if f.get('ln_pass') == '1' else 'no') if ok else '-'
            r['kill_line'] = ('YES' if f.get('ln_kill') == '1' else 'no') if ok else '-'
            r['status'] = s; rows.append(r)
        L.append('R87 S cells (D2; gap = START(gemv n) - END(gemv n-1), device profiling clock, us; in = inside one submission, b = at a pre-fed submission start; '
                 'misses relaunch; launched = the reference, its gaps in gap_all)')
        table(L, rows, ['form', 'd', 'margin_us', 'attempt', 'subs', 'discarded', 'miss_pct', 'miss_in_pct', 'miss_b_pct', 'wrong', 'wrong_hit', 'stale', 'gap_in_mean', 'gap_in_p50',
                        'gap_in_p90', 'n_in', 'gap_b_mean', 'gap_b_p50', 'gap_b_p90', 'n_b', 'gap_all_mean', 'gap_all_p50', 'gap_all_p90', 'pass_line', 'kill_line', 'status'])
        ref = [f for f in sc if f.get('form') == 'launched' and st(f, 'r87s') == 'ok']
        L.append('  S launched reference: ' + ('; '.join('mean %s p50 %s p90 %s' % (f.get('gap_all_mean'), f.get('gap_all_p50'), f.get('gap_all_p90')) for f in ref) or '-'))
        L.append('  S lines (brief): pass = gap_in_mean <= 100 and miss_pct <= 5 (cells: %s); kill = gap_in_mean >= 180, or miss_pct > 20 at margin 100 (cells: %s)'
                 % (', '.join(r['margin_us'] for r in rows if r['pass_line'] == 'yes') or 'none', ', '.join(r['margin_us'] for r in rows if r['kill_line'] == 'YES') or 'none'))
        L.append('  S outputs wrong in any cell: %s' % ('YES' if any(f.get('wrong') not in ('0', None) or f.get('wrong_hit') not in ('0', None) for f in sc) else 'no'))
    # r87g (D4, D3)
    for f in by.get(('r87g', 'g_id'), []):
        L.append('  G identity: K1g = K1 in %s cells (mis %s), broken address caught %s of %s -> %s' % (f.get('cells'), f.get('mis_k1g_k1'), f.get('bad_caught'), f.get('bad_cells'),
                 'IDENTICAL' if f.get('ok') == '1' else 'NOT SHOWN (K1g cells VOID)'))
    gc = r86retry(by.get(('r87g', 'g_cell'), []), lambda f: (f.get('shape'), f.get('cond'), f.get('pos')))
    if gc:
        rows = [dict({k: f.get(k) for k in ('shape', 'cond', 'pos', 'kern', 'attempt', 'G', 'gbs', 'gpu_gbs', 'gpu_dev_gbs', 'cap4_s', 'cur4_s', 'majflt', 'off_passes')}, status=st(f, 'r87g')) for f in gc]
        L.append('R87 G cells (cpus 4-7, ABBA; gbs = touched bytes / wall: dense bytes for read and b1s, kept bytes for k1 / k1g / k1gpf)')
        table(L, rows, ['shape', 'cond', 'pos', 'kern', 'attempt', 'G', 'gbs', 'gpu_gbs', 'gpu_dev_gbs', 'cap4_s', 'cur4_s', 'majflt', 'off_passes', 'status'])
        frac = {(f.get('id'), f.get('cond')): num(f.get('frac')) for f in by.get(('r87g', 'g_shape'), [])}
        sums = []
        for (sh, cd) in dict.fromkeys((r['shape'], r['cond']) for r in rows):
            g = {}
            for r in rows:
                if (r['shape'], r['cond']) == (sh, cd) and r['status'] == 'ok' and num(r['gbs']) is not None:
                    g.setdefault(r['kern'], []).append(num(r['gbs']))
            m = {k: sum(v) / len(v) for k, v in g.items()}; fr = frac.get((sh, cd))
            best = max((m[k], k) for k in ('k1g', 'k1gpf') if k in m) if any(k in m for k in ('k1g', 'k1gpf')) else None
            s = {'shape': sh, 'cond': cd, 'frac': fmt(fr, '%.4f'), 'ideal': fmt(1 / fr if fr else None), 'b1s': fmt(m.get('b1s')), 'k1': fmt(m.get('k1')), 'k1g': fmt(m.get('k1g')),
                 'k1gpf': fmt(m.get('k1gpf')), 'n': '/'.join(str(len(g.get(k, []))) for k in ('read', 'b1s', 'k1', 'k1g', 'k1gpf'))}
            ratio = best[0] / m['k1'] if best and m.get('k1') else None
            spd = best[0] / m['b1s'] / fr if best and m.get('b1s') and fr else None
            s.update(best=best[1] if best else '-', best_over_k1=fmt(ratio), speedup_vs_b1s=fmt(spd), ret_rate=fmt(best[0] / m['b1s'] if best and m.get('b1s') else None),
                     ret_skip=fmt((1 - 1 / spd) / (1 - fr) if spd and fr else None))
            if cd == 'gpu':
                s['line'] = '-' if ratio is None else 'pass part (>= 1.30)' if ratio >= 1.30 else 'KILL (< 1.08)' if ratio < 1.08 else 'between'
                s['d3_b1s'] = '-' if m.get('b1s') is None else 'pass (>= 20.0)' if m['b1s'] >= 20.0 else 'KILL (< 17.0)' if m['b1s'] < 17.0 else 'between'
            else:
                s['line'] = '-' if ratio is None else 'pass part (>= 1.10)' if ratio >= 1.10 else 'below 1.10'
                s['d3_b1s'] = '-'
            if bv.get('r87g'):
                s['line'] = s['d3_b1s'] = 'VOID (block)'
            sums.append(s)
        L.append('R87 G sums (means of the valid ABBA cells; returned share: ret_rate = K1g touched rate / b1s dense rate, ideal 1; speedup_vs_b1s = t_b1s / t_K1g, ideal 1 / frac; '
                 'ret_skip = (1 - t_K1g / t_b1s) / (1 - frac), ideal 1)')
        table(L, sums, ['shape', 'cond', 'n', 'b1s', 'k1', 'k1g', 'k1gpf', 'best', 'best_over_k1', 'frac', 'ideal', 'speedup_vs_b1s', 'ret_rate', 'ret_skip', 'line', 'd3_b1s'])
        L.append('  G lines (brief, D4): pass = best K1g / K1 >= 1.30 beside the GPU and >= 1.10 alone; kill = < 1.08 beside the GPU. D3: b1s beside the GPU row kernel >= 20.0 GB/s, kill < 17.0')
    # r87z (E32-3)
    zi = by.get(('r87z', 'z_id'), [])
    if zi:
        rows = [{k: f.get(k) for k in ('m', 'k', 'seed', 'kern', 'keep', 'kept', 'mis_mode2', 'mis_mode1', 'match', 'caught', 'err_vs_s2', 'err_vs_f64')} for f in zi]
        L.append('R87 Z identity (zz against a CPU emulation of its own order, bit for bit; error against S2 and float64; zz1bad must be caught)')
        table(L, rows, ['m', 'k', 'seed', 'kern', 'keep', 'kept', 'mis_mode2', 'mis_mode1', 'match', 'caught', 'err_vs_s2', 'err_vs_f64'])
    zs = by.get(('r87z', 'z_sum'), [])
    zc = by.get(('r87z', 'z_cell'), [])
    if zc:
        t, drop, mhz = {}, {}, {}
        for f in zc:
            k = f.get('kern'); sh = '%sx%s' % (f.get('m'), f.get('k'))
            if st(f, 'r87z') != 'ok':
                drop[k] = drop.get(k, 0) + 1; continue
            v = num(f.get('dev_us_p50'))
            if v and v > 0:
                t.setdefault((sh, k), []).append(v); mhz.setdefault(k, set()).add(f.get('gpu_mhz', '-'))
        shapes = sorted({sh for sh, k in t}, key=lambda s: -int(s.split('x')[0])); rows = []
        for k in ('row', 's2', 'zz1', 'zz4'):
            r = {'kern': k, 'dropped_cells': drop.get(k, 0), 'gpu_mhz': ' '.join(sorted(mhz.get(k, []))) or '-'}; gs = []
            for sh in shapes:
                c, c0 = t.get((sh, k)), t.get((sh, 'row'))
                tk = statistics.median(c) if c else None; tr = statistics.median(c0) if c0 else None
                r['t_us ' + sh] = fmt(tk, '%.2f'); r['n ' + sh] = len(c) if c else 0
                if tk and tr and k != 'row':
                    gs.append(tk / tr / 0.6); r['kg ' + sh] = fmt(gs[-1])
            if k != 'row':
                r['line'] = 'VOID (block)' if bv.get('r87z') else '-' if len(gs) < 2 else 'PASS (<= 1.15 both)' if max(gs) <= 1.15 else 'KILL (> 1.40 either)' if max(gs) > 1.40 else 'between'
            rows.append(r)
        L.append('R87 Z cells (dev_us_p50 medians over seeds and both passes; kg = (t / t_row) / 0.6; row is dense; zz1 = one work-group per 256 rows, zz4 = four plus an ordered reduce)')
        table(L, rows, ['kern'] + ['t_us ' + sh for sh in shapes] + ['n ' + sh for sh in shapes] + ['kg ' + sh for sh in shapes] + ['dropped_cells', 'gpu_mhz', 'line'])
        L.append('  Z lines (brief): kg <= 1.15 at keep 0.6 on both shapes at 840 MHz; kill kg > 1.40 on either (check gpu_mhz). Identity: %s'
                 % (', '.join('id_ok=%s hang=%s' % (f.get('id_ok'), f.get('hang')) for f in zs) or '-'))
    # l31, per subject
    for b in [x for x in p.get('blk87', []) if x['name'].startswith('l31')]:
        n = b['name']; sub = n.split(':', 1)[1] if ':' in n else '-'
        L.append('\nl31 lane cell, subject %s (0038)' % sub)
        ids = by.get((n, 'l31_id_cell'), [])
        if ids:
            mt = {}
            for f in ids:
                if f.get('kern') == 'bad':
                    mt.setdefault('bad', []).append(f.get('caught'))
                elif 'match' in f:
                    mt.setdefault(f.get('kern'), []).append(f.get('match'))
            L.append('  id (Adreno re-laid row kernel against 0006 emulation, %d lines): ' % len(ids) + '; '.join(
                '%s %s' % (k, ', '.join('%s %d/%d' % (m, v.count(m), len(v)) for m in sorted(set(v)))) if k != 'bad' else 'bad caught %d/%d' % (v.count('1'), len(v)) for k, v in mt.items()))
            bad = mt.get('bad', [])
            L.append('  id status: %s' % ('ok' if bad and all(c == '1' for c in bad) else 'VOID (broken control not caught in every configuration)'))
        for key, lab in (('l31_src', 'src'), ('l31_copy', 'copy'), ('l31_drop', 'drop'), ('l31_pf', 'pre-flight'), ('l31_rate', 'rate')):
            for f in by.get((n, key), []):
                L.append('  %s: %s' % (lab, ' '.join('%s=%s' % kv_ for kv_ in f.items())))
                if key == 'l31_copy' and (f.get('stopped') != 'no' or f.get('err') != '0'):
                    L.append('  copy status: SHORT (stopped=%s err=%s): the design size was not reached; rate and res are not at the design size' % (f.get('stopped'), f.get('err')))
        cells = by.get((n, 'l31_cell'), [])
        if cells:
            rows = [dict({k: f.get(k) for k in ('id', 'gpu', 'cpu', 'secs', 'gpu_gbs', 'gpu_dev_gbs', 'gpu_busy', 'cpu_gbs', 'majflt', 'batch', 'max_us')}, status=st(f, n)) for f in cells]
            table(L, rows, ['id', 'gpu', 'cpu', 'secs', 'gpu_gbs', 'gpu_dev_gbs', 'gpu_busy', 'cpu_gbs', 'majflt', 'batch', 'max_us', 'status'])
            g = {}
            for r in rows:
                if r['status'] == 'ok' and r['id'] != 'res':
                    g.setdefault(r['id'], []).append(r)
            mean = lambda id_, k: (lambda v: sum(v) / len(v) if v else None)([num(r[k]) for r in g.get(id_, []) if num(r[k]) is not None])
            pb = mean('Pb', 'cpu_gbs')
            L.append('  rate means: G gpu %s; Cn cpu %s; Cb cpu %s; Pn cpu %s gpu %s; Pb cpu %s gpu %s; Gnm gpu %s' % (fmt(mean('G', 'gpu_gbs')), fmt(mean('Cn', 'cpu_gbs')), fmt(mean('Cb', 'cpu_gbs')),
                     fmt(mean('Pn', 'cpu_gbs')), fmt(mean('Pn', 'gpu_gbs')), fmt(pb), fmt(mean('Pb', 'gpu_gbs')), fmt(mean('Gnm', 'gpu_gbs'))))
            L.append('  D3 on the served file (b1s rows beside the GPU row kernel, brief lines >= 20.0 / < 17.0): %s' % (
                'VOID (block)' if bv.get(n) else '-' if pb is None else 'pass' if pb >= 20.0 else 'KILL' if pb < 17.0 else 'between'))
        mem = by.get((n, 'l31_mem'), [])
        if mem:
            rows = [{k: f.get(k) for k in ('when', 'rss_anon_kb', 'rss_file_kb', 'vm_swap_kb', 'mem_avail_kb', 'majflt', 'cpu_resident', 'gpu_served_resident', 'kgsl_page_alloc', 'zram_mm_stat')} for f in mem]
            table(L, rows, ['when', 'rss_anon_kb', 'rss_file_kb', 'vm_swap_kb', 'mem_avail_kb', 'majflt', 'cpu_resident', 'gpu_served_resident', 'kgsl_page_alloc', 'zram_mm_stat'])
            res = [f for f in mem if f.get('when', '').startswith('res_') or f.get('when') == 'end']
            cr = [num(f.get('cpu_resident')) for f in res if num(f.get('cpu_resident')) is not None and num(f.get('cpu_resident')) >= 0]
            kg = [num(f.get('kgsl_page_alloc')) for f in mem if f.get('when', '').startswith('res_') and num(f.get('kgsl_page_alloc')) is not None]
            rc = [f for f in cells if f.get('id') == 'res']
            L.append('  residency (thresholds are the pre-registration\'s; parser default 0.99 shown): cpu_resident min over res %s (%s); majflt in the res cell %s; kgsl page_alloc %s; res cell %s'
                     % (fmt(min(cr) if cr else None, '%.4f'), '-' if not cr else 'ok' if min(cr) >= 0.99 else 'NOT RESIDENT', rc[0].get('majflt') if rc else '-',
                        '-' if len(kg) < 2 else 'fell' if min(kg) < kg[0] else 'held', st(rc[0], n) if rc else '-'))
    return L


def r88report(p):
    """R88 (kit r55): blocks r88j (A, done-flag join) and r88w (B-GPU, B-CPU, two-column kernels). The lines are the pre-registration's
    (prereg/R88-done-flag-join-two-column-kernels.md) as printed beside them. A cell is VOID when its void field is not 0; a block is VOID on
    charger, power saving, an error or a hang. A: per flag cell (wait pad or spin), gap_all_mean (all joins, misses included) and miss_pct;
    the best valid cell = the lowest gap_all_mean. B: per shape and ABBA half, GPU t = gpu_us_p50 of the alone cell, cg = t(width 2) / t(width 1)
    in that half if both cells are valid and their gmhz_mean are within 5 %; cg = mean of the two halves, none unless both halves have one.
    B-CPU the same on cpu_pass_ms; the worse shape counts. Every number is *device* on a phone report."""
    R = [x for x in p.get('r88') or [] if not isinstance(x, dict)]  # kit r56 prints an 'r88 info' line, kept as a dict
    if not R and not p.get('blk88'):
        return []
    L = ['\nR88: done-flag join, two-column kernels (kit r55; numbers *device*)']
    bv = {}
    for b in p.get('blk88', []):
        L.append('  block %(name)s: plugged=%(plugged)s power_save=%(power_save)s gate_timeout=%(gate_timeout)s error=%(error)s hang=%(hang)s lines=%(lines)s' % b
                 + (' SKIPPED (%s): not measured' % b['skipped'] if b.get('skipped') else ''))
        bv[b['name']] = bool(b['plugged'] or b['power_save'] or b['error'] or b['hang'])
    for kind, f, blk in R:
        if 'error' in f:
            bv[blk] = True
    by = {}
    for kind, f, blk in R:
        by.setdefault((blk, kind), []).append(f)
    st = lambda f, blk: 'VOID (block)' if bv.get(blk) else 'ok' if f.get('void', '0') == '0' else 'VOID (%s)' % f.get('void')
    # r88j (A)
    for key in ('j_svm', 'j_setup'):
        for f in by.get(('r88j', key), []):
            L.append('  J %s: %s' % (key[2:], ' '.join('%s=%s' % kv_ for kv_ in f.items())))
    jc = r86retry(by.get(('r88j', 'j_cell'), []), lambda f: (f.get('wait'), f.get('out'), f.get('margin_us')))
    if jc:
        cols = ['wait', 'out', 'margin_us', 'attempt', 'joins', 'subs', 'miss_pct', 'miss_in_pct', 'spin_gaveup', 'gaveup_seen', 'wrong', 'wrong_hit', 'wrong_at_flag', 'stale', 'lost',
                'gap_all_mean', 'gap_all_p50', 'gap_all_p90', 'n_all', 'gap_in_mean', 'n_in', 'gap_m_mean', 'n_m', 'fe_b_p50', 'fe_b_gt500', 'flag_before_subend', 'flag_after_subend',
                'flag_before_subend_r', 'flag_after_subend_r', 'flag_after_own_event', 'gpu_mhz']
        rows = [dict({k: f.get(k) for k in cols}, status=st(f, 'r88j')) for f in jc]
        L.append('R88 J cells (gap = START(next product) - END(previous product), device profiling clock, us; gap_all = all joins, misses included; '
                 'fe = host time flag seen -> event seen; flag_after_subend = in / b joins whose flag was first seen only after their submission had ended; _r = the same for relaunches, one product each)')
        table(L, rows, cols + ['status'])
        flag = [r for r in rows if r['wait'] in ('pad', 'spin')]
        ok = [r for r in flag if r['status'] == 'ok' and num(r['gap_all_mean']) is not None and num(r['gap_all_mean']) >= 0]
        best = min(ok, key=lambda r: num(r['gap_all_mean'])) if ok else None
        meets = [r for r in ok if num(r['gap_all_mean']) <= 60 and num(r['miss_pct']) is not None and 0 <= num(r['miss_pct']) <= 5 and r['wrong'] == '0' and r['wrong_hit'] == '0']
        allmiss = bool(ok) and all(num(r['miss_pct']) is not None and num(r['miss_pct']) > 20 for r in ok)
        nm = lambda r: '%s/%s/%s' % (r['wait'], r['out'], r['margin_us'])
        ref = [r for r in rows if r['wait'] == 'launched']
        L.append('  J launched reference (first, last): ' + ('; '.join('mean %s p50 %s p90 %s %s' % (r['gap_all_mean'], r['gap_all_p50'], r['gap_all_p90'], r['status']) for r in ref) or '-'))
        L.append('  J best valid flag cell: %s' % ('%s mean %s misses %s %%' % (nm(best), best['gap_all_mean'], best['miss_pct']) if best else 'none'))
        L.append('  J cells meeting the pass line (mean <= 60 us, misses <= 5 %%, no wrong): %s' % (', '.join(nm(r) for r in meets) or 'none'))
        a = ('VOID (block)' if bv.get('r88j') else 'not measured (no valid flag cell)' if not best else
             'PASS' if best in meets else 'KILL' if num(best['gap_all_mean']) >= 150 or allmiss else 'between')
        L.append('  A line (prereg): pass = best valid cell mean <= 60 us and misses <= 5 %% and no wrong; kill = best mean >= 150 us or misses > 20 %% in every flag cell -> %s' % a)
        fb = sum(int(num(r['flag_before_subend']) or 0) for r in flag); fa = sum(int(num(r['flag_after_subend']) or 0) for r in flag)
        L.append('  J visibility (in / b joins of chained submissions): flags first seen before their submission ended %d, only after it ended %d; %s' % (fb, fa,
                 'no chained flag was seen (every chained join missed) -> "flag never seen before submission end"' if fb + fa == 0 else
                 'flags are seen mid-submission -> a long gap is a slow join, not invisibility' if fb > fa else
                 'flags mostly appear only when the submission retires -> "flag never seen before submission end"'))
        L.append('  J outputs wrong in any flag cell: %s' % ('YES' if any(r['wrong'] not in ('0', None) or r['wrong_hit'] not in ('0', None) for r in flag) else 'no'))
    # r88w (B)
    for f in by.get(('r88w', 'w_id'), []):
        L.append('  W id: %s' % ' '.join('%s=%s' % kv_ for kv_ in f.items()))
    for f in by.get(('r88w', 'w_gpu'), []):
        L.append('  W gpu: %s' % ' '.join('%s=%s' % kv_ for kv_ in f.items()))
    wc = r86retry(by.get(('r88w', 'w_cell'), []), lambda f: (f.get('shape'), f.get('mode'), f.get('pos')))
    if wc:
        cols = ['shape', 'mode', 'pos', 'half', 'width', 'attempt', 'gkern', 'gpu_us_p50', 'gpu_n', 'gpu_gbs', 'cpu_pass_ms', 'cpu_gbs', 'gmhz_mean', 'gmhz_lo', 'gmhz_hi', 'gmhz_n']
        rows = [dict({k: f.get(k) for k in cols}, status=st(f, 'r88w')) for f in wc]
        L.append('R88 W cells (alone: mode gpu or cpu; both: the two engines side by side; t = gpu_us_p50 device us, cpu_pass_ms wall ms per pass on cpus 4-7)')
        table(L, rows, cols + ['status'])

        def ratio(shape, mode, key, w, clock):
            hs = []
            for h in ('0', '1'):
                c = {r['width']: r for r in rows if (r['shape'], r['mode'], r['half']) == (shape, mode, h) and r['status'] == 'ok'}
                a, b = c.get('1'), c.get(w)
                if not a or not b or not num(a[key]) or not num(b[key]) or num(a[key]) <= 0 or num(b[key]) <= 0:
                    hs.append((None, 'no valid pair')); continue
                if clock:
                    m1, m2 = num(a['gmhz_mean']), num(b['gmhz_mean'])
                    if not m1 or not m2 or m1 <= 0 or m2 <= 0:
                        hs.append((None, 'clock unread')); continue
                    if abs(m1 - m2) / max(m1, m2) > 0.05:
                        hs.append((None, 'clocks %s / %s differ > 5 %%' % (a['gmhz_mean'], b['gmhz_mean']))); continue
                hs.append((num(b[key]) / num(a[key]), 'ok'))
            v = [x for x, _ in hs]
            return (sum(v) / 2 if None not in v else None), '; '.join('half %d %s' % (i, fmt(x) if x is not None else why) for i, (x, why) in enumerate(hs))
        sums = []
        for sh in dict.fromkeys(r['shape'] for r in rows):
            for lab, mode, key, clock in (('gpu', 'gpu', 'gpu_us_p50', True), ('cpu', 'cpu', 'cpu_pass_ms', False), ('both gpu', 'both', 'gpu_us_p50', True), ('both cpu', 'both', 'cpu_pass_ms', False)):
                for w in ('2', '3'):
                    v, why = ratio(sh, mode, key, w, clock)
                    sums.append({'shape': sh, 'engine': lab, 'ratio': 'w%s/w1' % w, 'value': fmt(v), 'halves': why})
        L.append('R88 W ratios (time of width w / width 1 in the same ABBA half; GPU pairs need gmhz_mean within 5 %; value = mean of both halves; '
                 'w3 and side-by-side are descriptive)')
        table(L, sums, ['shape', 'engine', 'ratio', 'value', 'halves'])
        g = [num(s_['value']) if s_['value'] != '-' else None for s_ in sums if s_['engine'] == 'gpu' and s_['ratio'] == 'w2/w1']
        c = [num(s_['value']) if s_['value'] != '-' else None for s_ in sums if s_['engine'] == 'cpu' and s_['ratio'] == 'w2/w1']
        two = len(g) == 2 and None not in g
        bg = ('VOID (block)' if bv.get('r88w') else 'KILL' if any(x is not None and x > 1.70 for x in g) else 'not measured (a shape has no valid ratio)' if not two else
              'PASS' if max(g) <= 1.35 else 'between')
        bc = 'VOID (block)' if bv.get('r88w') else 'not measured (a shape has no valid ratio)' if len(c) != 2 or None in c else 'PASS' if max(c) <= 1.75 else 'above 1.75'
        L.append('  B-GPU line (prereg): cg <= 1.35 on both shapes; kill > 1.70 on either -> %s (cg %s)' % (bg, ' / '.join(fmt(x) for x in g) or '-'))
        L.append('  B-CPU line (prereg): worse shape <= 1.75; no kill -> %s (%s)' % (bc, ' / '.join(fmt(x) for x in c) or '-'))
    return L


R38_SUBJ = ('yi15-6b', 'llama2-7b', 'deepseek7b')


MM_STAT = ('orig_data_size', 'compr_data_size', 'mem_used_total', 'mem_limit', 'mem_used_max', 'same_pages', 'pages_compacted',
           'huge_pages', 'huge_pages_since')


def header(hdr):
    """D3: lmk properties, zram, memory and vm once (first block), PSI per block. 'e<n>' = the source gave errno n."""
    if not hdr:
        return []
    L = ['\nD3 header (first block %s)' % hdr[0][0]]
    first = [h for h in hdr if h[0] == hdr[0][0]]
    for _, kind, f in first:
        if kind == 'zram':
            mm = f.get('mm_stat', '')
            if mm and not mm.startswith('e') and mm != 'empty':
                f = dict(f, **dict(zip(MM_STAT, mm.split(','))))
            L.append('  zram: ' + ', '.join('%s=%s' % kv_ for kv_ in f.items()))
        elif kind != 'psi':
            L.append('  %s: %s' % (kind, ', '.join('%s=%s' % kv_ for kv_ in f.items())))
    L.append('| block | psi | kind | avg10 | avg60 | avg300 | total (us) |')
    L.append('|---|---|---|---|---|---|---|')
    for blk, kind, f in hdr:
        if kind == 'psi':
            L.append('| %s | %s | %s | %s | %s | %s | %s |' % (blk, f.get('res'), f.get('kind', 'e%s' % f.get('errno')), f.get('avg10', '-'),
                     f.get('avg60', '-'), f.get('avg300', '-'), f.get('total', '-')))
    return L


SELFTEST = {'kit': 'r29', 'label': 'power-save off', 'blocks': [
    {'block': 'p2', 'rc': 100, 'ms': 70000, 'gate': {'timeout': False, 'series': [[0, 0.5]]}, 'lines': [
        'c3-probe: p2 kern=read cores=4-6 gbs=20.50 cpu_ok=3/3 mhz=1804/2419/2841->1804/2419/2841',
        'c3-probe: p2 kern=q4x4 cores=4-6 gbs=18.00 ns_per_w=0.1000 cpu_ok=2/3 mhz=1/2/3->1/2/3',
        'c3-probe: p2hot core=a55 cpu=0 ws_kb=63 ns_per_w=0.9000 cpu_ok=1/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2col identity keep=0.60 col_exact=1 skip_exact=1 kept_cols=0.608 kept_blocks=0.547',
        'c3-probe: p2col kern=stock keep=0.60 cores=4 gbs=10.00 ns_per_touched_w=0.0500 cpu_ok=1/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2col kern=col keep=0.60 cores=4 gbs=4.00 ns_per_touched_w=0.1300 cpu_ok=1/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2col kern=skip keep=0.60 cores=4 gbs=8.00 ns_per_touched_w=0.0550 cpu_ok=1/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2 end s=70.1']},
    {'block': 'p2d', 'rc': 100, 'ms': 80000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: hdr props n=2 ro.lmk.low=1001 ro.lmk.use_minfree_levels=true',
        'c3-probe: hdr zram disksize=4294967296 mm_stat=100,40,50,0,60,1,0,0 mem_used_total=e2 swaps=/dev/block/zram0,partition,4194300,1000,-2',
        'c3-probe: hdr psi res=memory kind=some avg10=1.50 avg60=0.80 avg300=0.20 total=12345',
        'c3-probe: hdr psi res=cpu errno=13',
        'c3-probe: hdr mem memtotal_kb=7700000 memavail_kb=3000000 cached_kb=1000000 swaptotal_kb=4194300 swapfree_kb=4000000',
        'c3-probe: p2d identity k1_keep100=1 k1_keep060=1 y1b=1 y1b_rows=0',
        'c3-probe: p2d kern=stock_before k_in=4096 rows=1024 row_b=2304 regime=cold keep=1.00 d=1.000 cpu=4 ns_per_touched_w=0.1000 '
        'stock_ns_per_w=0.1000 k=1.000 t_vs_stock=1.000 gbs=5.62 cpu_ok=1/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2d kern=k1 k_in=4096 rows=1024 row_b=2304 regime=cold keep=0.60 d=0.601 cpu=4 ns_per_touched_w=0.1800 '
        'stock_ns_per_w=0.1000 k=1.800 t_vs_stock=1.082 gbs=3.00 cpu_ok=0/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2d kern=stock_after k_in=4096 rows=1024 row_b=2304 regime=cold keep=1.00 d=1.000 cpu=4 ns_per_touched_w=0.1000 '
        'stock_ns_per_w=0.1000 k=1.000 t_vs_stock=1.000 drift=1.000000 gbs=5.62 cpu_ok=1/1 mhz=1/2/3->1/2/3',
        'c3-probe: p2d end s=80.0']},
    {'block': 'x2', 'rc': -1, 'ms': 5, 'gate': {'timeout': True, 'series': [[90000, 0.8]]}, 'lines': ['c3-probe: x2 error=no_opencl']},
    {'block': 'p1', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: p1 free_gb=20.00 top_gb=4.6',
        'c3-probe: p1 n=2.7 map=r pass=0 s=3.000 gbs=0.90 majflt=600000 cached=100 swapfree=5 vmswap=0',
        'c3-probe: p1 n=2.7 map=r pass=1 s=0.150 gbs=18.00 majflt=0 cached=200 swapfree=5 vmswap=0']},
    {'block': 'l1', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: l1 identity k_in=4096 keep=0.60 rows=256 k1=1 k1m=1 k1m4=1',
        'c3-probe: l1 kern=k1 k_in=4096 rows=128 regime=hot ws_kb=288 keep=0.600 d=0.600 cpu=4 ns_per_touched_w=0.2 stock_ns_per_w=0.1 k=2.000 t_vs_stock=1.2 gbs=1 cpu_ok=1/1 thr=4:1.000:0:0',
        'c3-probe: l1 kern=k1m4 k_in=4096 rows=128 regime=hot ws_kb=288 keep=0.600 d=0.600 cpu=4 ns_per_touched_w=0.16 stock_ns_per_w=0.1 k=1.600 t_vs_stock=0.96 gbs=1 cpu_ok=1/1 thr=4:1.000:0:0']},
    {'block': 'l5', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: l5 type=q4_0 pass=1 k_in=4096 rows=112 copies=1 row_b=2304 regime=hot buft=CPU_REPACK ns_per_w=0.1000 gbs=5 set=4 threads=1',
        'c3-probe: l5 type=q6_K pass=1 k_in=4096 rows=64 copies=1 row_b=3360 regime=hot buft=CPU ns_per_w=0.1500 gbs=5 set=4 threads=1']},
    {'block': 'anon34', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: anon n=3.4 pass=0 s=0.2 gbs=17.00 majflt=0 minflt=0 cached=1 swapfree=2 vmswap=0 vmrss=3400000',
        'c3-probe: anon n=3.4 pass=1 s=0.2 gbs=19.00 majflt=5 minflt=0 cached=1 swapfree=2 vmswap=0 vmrss=3400000']}]}


def selftest():
    p = parse(SELFTEST)
    assert p['p2'][0]['gbs'] == '20.50' and okmark(p['p2'][0]) == '' and okmark(p['p2'][1]) == '*'
    assert p['p2col_id']['col_exact'] == '1' and len(p['p2col']) == 3
    assert p['errors'] == ['x2 error=no_opencl'] and p['meta']['p2_s'] == '70.1' and p['gates'][2][1] is True
    r = report(p)
    assert 'col / stock per touched weight = 2.60 x' in r and 'skip / stock per touched weight = 1.10 x' in r, r
    assert '| 2.7 | r | 2 | 1.575 | 9.45 |' in r and '| 600000 | 600000 |' in r, r
    assert 'a55 (cpu 0, 63 KB): 0.9000 ns/weight' in r
    assert p['p2d_id']['y1b_rows'] == '0' and len(p['p2d']) == 3 and len(p['hdr']) == 5 and p['meta']['p2d_s'] == '80.0'
    assert '| 4096 | 1024 | cold | k1 | 0.60 | 0.601 | 1.800 | 1.082 | 3.00* |  |' in r, r
    assert '| 4096 | 1024 | cold | stock_after | 1.00 | 1.000 | 1.000 | 1.000 | 5.62 | 1.000000 |' in r, r
    assert 'mem_used_total=50' in r and 'mem_used_max=60' in r and 'ro.lmk.low=1001' in r, r
    assert '| p2d | memory | some | 1.50 | 0.80 | 0.20 | 12345 |' in r and '| p2d | cpu | e13 |' in r, r
    assert '| 4096 | hot | 4 | 0.600 | - | 0.800 |' in r and '| q6_K | 1 | 4096 | hot | 4 | 64 | CPU | 0.1500 | 1.500 |' in r, r
    assert '| 3.4 | 2 | 18.00 | 18.00 | 5 | 5 | 3400000 | 0 | 2 |' in r and 'l1 identity k_in=4096 keep=0.60: k1=1 k1m=1 k1m4=1' in r, r
    # four-way label: 4 clean; 7 off-core, X1 at its floor, 60 involuntary switches; 5 CPU / wall 0.85; old 4-field thr
    t = {'thr': '4:0.995:2:0:0/100@-1,7:0.990:60:0:100/100@2,5:0.850:0:0:0/10@-1', 'max_mhz': 'p4:2419/2419,p7:2841/2841',
         'mhz_range': '1804/2419/844..1804/2419/844,n=3'}
    assert labelstr(t) == '4:C,7:MUP,5:P', labelstr(t)
    assert labelstr({'thr': '4:1.000:0:0', 'max_mhz': 'p4:1555/2419', 'mhz_range': '1/1555/1..1/1555/1,n=1'}) == '4:U'
    assert '| l1 | 4 | 2 | 0 | 0 | 0 | 2 |' in r, r
    # against the R72 device file (R72-result.md §2): 67 of 84 L1 cells on cpu 7 off-core, 17 clean; the cpu-7 thread
    # off-core in all 18 L4 arms on 7,4,5 and in the pos 0 stock arm of 4-7 for each subject (21 of 36); every L3 cell with
    # cpu 7; the L1 11008 hot stock_before cell on cpu 4
    j = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'campaigns', '03-dense15-5pct', 'reports', 'device',
                     'r72-c3probe-r33-2026-11-22T1759.json')
    if os.path.exists(j):
        q = parse(json.load(open(j)))['r32']
        def first(tag, cpu, kern=None):
            return [lab for k, f in q[tag] if 'thr' in f and (kern is None or f.get('kern') == kern)
                    for c, fl, *_ in thr_labels(f) if c == cpu for lab in [(fl or 'C')[0]]]
        l1_7, l4_7, l1_4 = first('l1', 7), first('l4', 7), first('l1', 4)
        assert (len(l1_7), l1_7.count('M'), l1_7.count('C')) == (84, 67, 17), (len(l1_7), l1_7.count('M'))
        assert (len(l4_7), l4_7.count('M')) == (36, 21) and l1_4.count('M') == 1 and set(first('l3', 7)) == {'M'}
        arms = [f for k, f in q['l4'] if 'thr' in f and f.get('set') == '7,4,5']
        assert len(arms) == 18 and all('M' in dict((c, fl) for c, fl, *_ in thr_labels(f))[7] for f in arms)
        print('selftest r72 ok')
    x3selftest()
    x4selftest()
    x4r36selftest()
    x4r37selftest()
    r38selftest()
    r46selftest()
    r48selftest()
    r50selftest()
    r51selftest()
    r86selftest()
    r87selftest()
    r88selftest()
    print('selftest ok')


X3TEST = {'kit': 'r34', 'blocks': [
    {'block': 'x3b', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x3 cond thp_enabled=always,[madvise],never thp_defrag=e13',
        'c3-probe: x3 cond devfreq=soc:qcom,cpu-cpu-llcc-bw cur=7980 min=762 max=7980 gov=e13 avail=e13',
        'c3-probe: x3 info device=QUALCOMM_Adreno(TM) version=OpenCL,2.0,Adreno(TM),660 cstd=CL2.0 a6x=1 vsgb=0 e031=38',
        'c3-probe: x3 src file=gemv_noshuffle_q4_0_f32.cl bytes=22301 sha256=636126fd',
        'c3-probe: x3 build kern=general try=1 rc=-11 s=3.10 opts=-cl-std=CL2.0,-cl-mad-enable bin_bytes=0 log_bytes=0',
        'c3-probe: x3 build kern=general try=2 rc=0 s=2.00 opts=-cl-std=CL2.0,-cl-mad-enable,-cl-opt-disable bin_bytes=9000 log_bytes=12',
        'c3-probe: x3 buildlog kern=general try=2 text=warning:_x',
        'c3-probe: x3 build kern=general rc=0 how=noopt s=5.10',
        'c3-probe: x3 load kern=general how=noopt bin_bytes=9000 create_err=0 bin_status=0 build_err=0 kernel_err=0 wg_max=1024 ok=1',
        'c3-probe: x3 build kern=s11008_1_4096 rc=1 how=fail s=4.00',
        'c3-probe: x3 identity kern=general m=512 k=4096 err=0 max_rel_err=4.1e-04 max_abs=1e-3 rms_ref=3.7 rows_bad=0 nonfinite=0 ok=1',
        'c3-probe: x3b end s=12.0']},
    {'block': 'x3g', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x3 alone kern=general m=11008 k=4096 regime=cold copies=21 gbs=8.50 gw_per_s=15.1 us_per_gemv=2984 dev_gbs=9.0 err=0 thr=none gpu_mhz=840..840,n=20 gpu_max_mhz=840 hr=0.41 ramp_ok=1',
        'c3-probe: x3 rt kern=general m=512 k=4096 calls=900 wall_us=180.0 p50_us=170 p90_us=220 dev_us=60 ovh_us=120 queued_to_start_us=40 err=0',
        'c3-probe: x3 layer subj=yi15-6b mode=sync1 layer_mb=92.8 ms_per_layer=11.5 body_ms=368 gbs=8.4 err=0 thr=none',
        'c3-probe: x3 layersum subj=yi15-6b ms_sync1=11.5 ms_sync7=12.4 dev_ms=10.9 rt_us_per_dispatch=128.6 ovh_us_per_dispatch=85.7']},
    {'block': 'x3c', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x3 tog pos=0 arm=cpu cpu_gbs=20.00 gpu_gbs=0.00 sum_gbs=20.00 err=0 thr=4:0.990:2:0:0/30@-1,7:0.990:1:0:30/30@3 mhz_range=1804/2419/2841..1804/2419/2841,n=30 max_mhz=p0:1804/1804,p4:2419/2419,p7:2841/2841',
        'c3-probe: x3 togsum cpu_alone_gbs=20.00 gpu_alone_gbs=8.50 both_cpu_gbs=18.00 both_gpu_gbs=6.00 sum_gbs=24.00 sum_vs_cpu_alone=1.200 cpu_loss_gbs=2.00 gpu_loss_gbs=2.50',
        'c3-probe: x3 split pos=1 share=0.25 gpu_rows=2816 ms_per_mat=1.100 cpu_ms=0.900 wait_ms=0.200 gpu_ms=1.050 err=0 thr=4:0.95:0:0:0/30@-1 mhz_range=1/1555/1..1/1555/1,n=3 max_mhz=p4:2419/2419',
        'c3-probe: x3 splitsum share=0.25 gpu_rows=2816 t_split_ms=1.100 t_cpu_alone_ms=1.300 ratio=0.846 feeder_cpu_over_wall=0.990 feeder_cpus=f',
        'c3-probe: x3 tog error=cpu_alloc']},
    {'block': 'x3r', 'rc': 100, 'ms': 9000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x3 res stage=gpu_alloc kern=s11008_1_4096 copies=35 gpu_mb=847 alloc_s=1.0 err=0',
        'c3-probe: x3 res pass=0 s=0.130 gbs=20.00 gpu_gbs=5.0 majflt=3 minflt=0 memavail=900000 cached=1 swapfree=2 vmswap=0 vmrss=3',
        'c3-probe: x3 res pass=1 s=0.140 gbs=18.00 gpu_gbs=5.0 majflt=4 minflt=0 memavail=800000 cached=1 swapfree=2 vmswap=0 vmrss=3',
        'c3-probe: x3 res sum passes=2 secs=0.3 cpu_gbs_median=19.00 cpu_gbs_min=18.00 gpu_gbs=5.00 majflt=7']}]}


def x3selftest():
    p = parse(X3TEST)
    assert len(p['x3']) == 23 and p['meta']['x3b_s'] == '12.0' and p['errors'] == ['x3 tog error=cpu_alloc'], (len(p['x3']), p['errors'])
    r = report(p)
    assert '| x3b | general | 1 | -11 |  |' in r and '| x3b | general |  | 0 | noopt | 5.10 |' in r and '| x3b | s11008_1_4096 |  | 1 | fail |' in r, r
    assert '| general | 512 | 4096 | 0 | 4.1e-04 | 1e-3 | 0 | 0 | 1 |' in r, r
    assert '| general | 11008 | 4096 | cold | 21 | 8.50 | 15.1 | 2984 | 9.0 | 840..840,n=20 | 840 | 0.41 | 1 | 0 |' in r, r
    assert '| 0 | cpu | 20.00 | 0.00 | 20.00 | 4:C,7:M |' in r and '| 1 | 0.25 | 2816 | 1.100 | 0.900 | 0.200 | 1.050 | 4:U |' in r, r
    assert '| yi15-6b | 11.5 | 12.4 | 10.9 | 128.6 | 85.7 |' in r and '| 0.25 | 2816 | 1.100 | 1.300 | 0.846 |' in r, r
    assert 'passes 2: CPU GB/s median 19.00, last 5 median 19.00, majflt total 7, memavail first 900000 last 800000' in r, r
    assert 'build general noopt; GPU alone cold 11008 x 4096 - GB/s (line 7); sum / CPU alone 1.200 (line 1.15)' in r, r
    assert 'src gemv_noshuffle_q4_0_f32.cl: 22301 bytes, sha256 636126fd' in r and 'cond (x3b): devfreq=soc:qcom,cpu-cpu-llcc-bw' in r, r
    print('selftest x3 ok')


X4T = ' lcpu=4 lcpu_us=150.0 lcpu_over_wall=0.300 lplace=0/50@-1 thr=4:0.300:2:50:0/20@-1 mhz_range=1804/2419/2841..1804/2419/2841,n=20 max_mhz=p0:1804/1804,p4:2419/2419,p7:2841/2841 gpu_mhz=315..840,n=20,src=devfreq/cur_freq hr=0.5 ramp_s=0.60 ramp_ok=1'
X4TEST = {'kit': 'r35', 'blocks': [
    {'block': 'x4i', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x3 cond kgsl gpuclk=e13 max_gpuclk=840000000 devfreq_cur=315000000',
        'c3-probe: x4 therm blk=x4i when=before status=0 thermal_pwrlevel=0 gpu_max_mhz=840 gpu_mhz=-1',
        'c3-probe: x4 kai kernel=DOTPROD features=dotprod+fp16 q4_buft=CPU_KLEIDIAI backend=load_all:CPU:CPU_KLEIDIAI| cpu_ok=1',
        'c3-probe: x4 kai log text=kleidiai:_primary_q4_kernel_feature_DOTPROD',
        'c3-probe: x4 child blk=x4k_c rc=0 s=0.30 timeout=0 lines=2',
        'c3-probe: x4 therm blk=x4i when=after status=1 thermal_pwrlevel=1 gpu_max_mhz=840 gpu_mhz=-1',
        'c3-probe: x4 info device=QUALCOMM,Adreno(TM) cstd=CL2.0 e031=38',
        'c3-probe: x4 ext n=3 text=cl_khr_fp16,cl_qcom_recordable_queues,cl_khr_subgroups',
        'c3-probe: x4 dev svm_err=0 svm_caps=0x3 svm_coarse=1 svm_fine_buffer=1 svm_fine_system=0 svm_atomics=0',
        'c3-probe: x4 recq present=1 max_size=8192 ret_bytes=8 err=0 entry=extaddr',
        'c3-probe: x3 build kern=general rc=0 how=opt s=0.29',
        'c3-probe: x3 load kern=general how=opt bin_bytes=22288 create_err=0 bin_status=0 build_err=0 kernel_err=0 wg_max=512 ok=1',
        'c3-probe: x3 identity kern=general m=2816 k=4096 err=0 max_rel_err=6.5e-04 max_abs=1e-3 rms_ref=3.9 rows_bad=0 nonfinite=0 ok=1',
        'c3-probe: x4i end s=1.5']},
    {'block': 'x4a', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 tl case=batch8 lcpu=4 rep=0 i=1 m=2816 k=4096 enq_us=90.0 queued_us=100.0 submit_us=150.0 start_us=420.0 end_us=660.0 dev_us=240.0 gap_us=20.0',
        'c3-probe: x4 tlsum case=batch8 lcpu=4 reps=5 launches=8 wall_us=2400.0 enq_us=95.0 q2s_first_us=120.0 s2b_first_us=190.0 q2s_rest_p50_us=5.0 s2b_rest_p50_us=30.0 gap_p50_us=18.0 gap_mean_us=20.0 gap_max_us=60.0 dev_sum_us=1900.0 span_us=2300.0 busy=0.826 err=0' + X4T,
        'c3-probe: x4 tlsum case=layer7 lcpu=0-3 reps=5 launches=7 wall_us=6000.0 enq_us=150.0 q2s_first_us=200.0 s2b_first_us=190.0 q2s_rest_p50_us=150.0 s2b_rest_p50_us=180.0 gap_p50_us=250.0 gap_mean_us=260.0 gap_max_us=400.0 dev_sum_us=4200.0 span_us=5900.0 busy=0.712 err=0' + X4T.replace('lcpu=4 ', 'lcpu=0-3 ')]},
    {'block': 'x4b', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 rt rep=0 wait=finish kern=general m=2816 k=4096 calls=900 wall_us=690.0 p50_us=700.0 p90_us=860.0 enq_us=110.0 dev_us=240.0 ovh_us=450.0 queued_to_start_us=395.0 submit_to_start_us=199.0 queued_to_submit_us=196.0 err=0' + X4T.replace('lcpu=4 ', 'lcpu=0-3 '),
        'c3-probe: x4 rt rep=0 wait=spin kern=general m=2816 k=4096 calls=1900 wall_us=380.0 p50_us=370.0 p90_us=420.0 enq_us=60.0 dev_us=240.0 ovh_us=140.0 queued_to_start_us=120.0 submit_to_start_us=90.0 queued_to_submit_us=30.0 err=0' + X4T.replace('lcpu=4 ', 'lcpu=7 ').replace('thr=4:', 'thr=7:')]},
    {'block': 'x4f', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 la mode=gate n=50 ahead_us=1000.0 set_to_done_p50_us=400.0 set_to_done_p90_us=450.0 dev_us=240.0 set_to_start_p50_us=160.0 set_to_start_p90_us=200.0 queued_to_submit_p50_us=1050.0 submit_to_start_p50_us=150.0 enq_us=80.0 err=0' + X4T,
        'c3-probe: x4 la mode=plain n=50 ahead_us=0.0 set_to_done_p50_us=640.0 set_to_done_p90_us=700.0 dev_us=240.0 set_to_start_p50_us=400.0 set_to_start_p90_us=460.0 queued_to_submit_p50_us=190.0 submit_to_start_p50_us=195.0 enq_us=100.0 err=0' + X4T,
        'c3-probe: x4 rtargs pos=1 args=2 wait=spin kern=general m=2816 k=4096 calls=1500 wall_us=500.0 p50_us=490.0 p90_us=600.0 enq_us=50.0 dev_us=240.0 ovh_us=260.0 queued_to_start_us=200.0 submit_to_start_us=150.0 queued_to_submit_us=50.0 err=0' + X4T]},
    {'block': 'x4c', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x3 identity kern=general m=22016 k=4096 err=0 max_rel_err=7.0e-04 max_abs=1e-3 rms_ref=3.9 rows_bad=0 nonfinite=0 ok=1',
        'c3-probe: x3 alone kern=general m=22016 k=4096 regime=cold copies=11 gbs=21.50 us_per_gemv=2300 dev_gbs=25 err=0 gpu_mhz=840..840,n=20 ramp_ok=1',
        'c3-probe: x4 stacksum gate_up_gbs=21.50 m11008_gbs=21.00 gate_up_vs_11008=1.024 qkv_gbs=19.00 m4096_gbs=15.00 qkv_vs_4096=1.267']},
    {'block': 'x4d', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 rec setup subj=llama2-7b layers_in_ring=4 layer_mb=101.0 new_err=0 end_err=0 launch_err=0 replay_plain_err=0 replay_recq_err=0 replay_queue=plain entry=extaddr ok=1',
        'c3-probe: x4 rec pos=0 mode=sync1 layers=700 ms_per_layer=1.400 gbs=20.0 err=0 thr=none gpu_mhz=840..840,n=20 ramp_ok=1',
        'c3-probe: x4 recsum ms_sync1=1.400 ms_replay=1.000 dev_ms=0.600 ovh_us_per_launch_sync1=114.3 ovh_us_per_launch_replay=57.1 replay_vs_sync1=0.500',
        'c3-probe: x4 child blk=x4d_c rc=0 s=9.10 timeout=0 lines=7']},
    {'block': 'x4e', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 pk test=flag mode=hostptr n=200 seen=200 timeout_at=0 first_us=900.0 rtt_p50_us=12.0 rtt_p90_us=20.0 rtt_min_us=8.0 kernel_exit=5000 dev_ms=3.000 queued_to_start_us=300.0 err=0 ok=1',
        'c3-probe: x4 pk test=flag mode=svm ok=0 reason=no_fine_grain_buffer_caps_0x1 err=0',
        'c3-probe: x4 pk c11 test=flag opt=-cl-std=CL2.0 err=-11 svm_caps=0x1 svm_atomics=0',
        'c3-probe: x4 pk test=flag mode=svm_c11 ok=0 reason=build_c11 opt=-cl-std=CL3.0 err=-11 log=error:_memory_scope',
        'c3-probe: x4 child blk=x4e1_c rc=-1001 s=5.00 timeout=1 lines=1',
        'c3-probe: x4 childlog blk=x4e1_c text=kgsl:_fault',
        'c3-probe: x4 pk test=counter mode=hostptr n=50000 spin=16 first_change_us=300.0 changes=5 iv_p50_us=50.00 iv_p90_us=60.00 step_p50=900 last_seen=4500 kernel_exit=50000 final=50000 stop_seen_us=-1.0 dev_ms=1.000 visible_during_run=1 err=0',
        'c3-probe: x4 pksum test=gemv q4n_gbs=9.00 q4p48_gbs=8.10 q4p192_gbs=8.50 q4p48_vs_q4n=0.900 q4p192_vs_q4n=0.944 same_rows=1']},
    {'block': 'x4m', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 mc setup m=11008 k=4096 kern1=general kernmc=kernel_gemv_noshuffle_q4_0_f32_mc3 wg_max=512 copies=22 mb=532 nsg=4',
        'c3-probe: x4 mcid n_cols=2 col=1 err=0 max_rel_err=7.1e-04 rms_ref=3.9 rows_bad=0 nonfinite=0 ok=1',
        'c3-probe: x4 mc pos=1 n_cols=2 kern=mc3 m=11008 k=4096 gemvs=900 gbs=20.10 us_per_gemv=1260.0 dev_us=1080.0 dev_gbs=23.50 err=0 thr=none gpu_mhz=840..840,n=20 ramp_ok=1',
        'c3-probe: x4 mcsum n_cols=2 dev_us_1=900.0 dev_us_n=1080.0 dev_ratio=1.200 wall_us_1=1200.0 wall_us_n=1260.0 wall_ratio=1.050',
        'c3-probe: x4 mcsum n_cols=4 ok=0 reason=identity',
        'c3-probe: x4 tog setup n_cols=2 cpu=ggml_q4_0 cpu_buft=CPU_REPACK cpu_mb=576 gpu_kern=mc3 gpu_m=11008 gpu_k=4096 gpu_copies=22 gpu_mb=532 set=4,5,6,7 feeder=0-3 queue=profiling backend=x',
        'c3-probe: x4 tog pos=2 n_cols=2 arm=both set=4,5,6,7 cpu_gbs=17.00 gpu_gbs=9.00 sum_gbs=26.00 cpu_ms_per_graph=35.000 gpu_dev_us=1100.0 gpu_dev_gbs=22.00 cpu_calls=40 gpu_batches=100 err=0 thr=4:0.990:2:0:0/30@-1 mhz_range=1804/2419/2841..1804/2419/2841,n=30 gpu_mhz=840..840,n=20 hr=0.5',
        'c3-probe: x4 tog2sum cpu_alone_gbs=20.00 gpu_alone_gbs=12.00 both_cpu_gbs=17.00 both_gpu_gbs=9.00 sum_gbs=26.00 sum_vs_cpu_alone=1.300 cpu_loss_gbs=3.00 gpu_loss_gbs=3.00 cpu_alone_ms=30.000 both_cpu_ms=35.000 gpu_alone_dev_us=900.0 both_gpu_dev_us=1100.0 err=0',
        'c3-probe: x4 togmix choice gpu_n_cols=3 n4_ok=0 n3_ok=1',
        'c3-probe: x4 togmix pos=2 cpu_n_cols=1 gpu_n_cols=3 arm=both set=4,5,6,7 cpu_gbs=16.00 gpu_gbs=8.00 sum_gbs=24.00 cpu_ms_per_graph=37.000 gpu_dev_us=1200.0 gpu_dev_gbs=21.00 cpu_calls=40 gpu_batches=90 err=0 thr=4:0.990:2:0:0/30@-1',
        'c3-probe: x4 togmixsum cpu_n_cols=1 gpu_n_cols=3 cpu_alone_gbs=20.00 gpu_alone_gbs=11.00 both_cpu_gbs=16.00 both_gpu_gbs=8.00 both_cpu_vs_tog1_both_cpu=0.914 sum_gbs=24.00 sum_vs_cpu_alone=1.200 cpu_alone_ms=30.000 both_cpu_ms=37.000 gpu_alone_dev_us=1000.0 both_gpu_dev_us=1200.0 err=0',
        'c3-probe: x4 tog1sum cpu_alone_gbs=20.00 gpu_alone_gbs=10.00 both_cpu_gbs=17.50 both_gpu_gbs=6.50 sum_gbs=24.00 sum_vs_cpu_alone=1.200 cpu_loss_gbs=2.50 gpu_loss_gbs=3.50 cpu_alone_ms=30.000 both_cpu_ms=34.000 gpu_alone_dev_us=800.0 both_gpu_dev_us=1000.0 err=0']},
    {'block': 'x4s', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 split pos=3 share=0.30 mode=lead gpu_rows=6656 cpu_rows=15360 mats=900 ms_per_mat=1.600 cpu_ms=1.300 wait_ms=0.050 gpu_ms=1.200 gpu_dev_ms=0.600 enq_us=90.0 gbs=30.0 err=0 thr=4:0.990:2:0:0/30@-1 mhz_range=1804/2419/2841..1804/2419/2841,n=30 max_mhz=p4:2419/2419',
        'c3-probe: x4 splitsum share=0.30 mode=lead gpu_rows=6656 arms=2 t_split_ms=1.600 t_cpu_alone_ms=1.900 ratio=0.842 wait_ms=0.050 gpu_ms=1.200',
        'c3-probe: x4 splitsum share=0.25 mode=feeder gpu_rows=5504 arms=2 t_split_ms=1.750 t_cpu_alone_ms=1.900 ratio=0.921 wait_ms=0.040 gpu_ms=1.500',
        'c3-probe: x4 handoff setup gpu_rows=6656 k=4096 copies=4 in_bytes=16384 out_bytes=26624 kern=general lead=cpu4_flush_spin_profiling cpu_rows=0',
        'c3-probe: x4 handoffarm pos=4 mode=ahp_persist joins=2000 joins_per_s=2000 write_us=2.0 read_us=4.0 wall_us=480.0 checked=2400 matched=0 err=0 thr=4:0.990:2:0:0/20@-1 mhz_range=1804/2419/2841..1804/2419/2841,n=20',
        'c3-probe: x4 handoff mode=none write_us=0.0 read_us=0.1 wall_us=470.0 extra_us=0.0 checked=0 matched=0 match=-1 arms=2',
        'c3-probe: x4 handoff mode=write write_us=40.0 read_us=60.0 wall_us=575.0 extra_us=105.0 checked=4000 matched=4000 match=1 arms=2',
        'c3-probe: x4 handoff mode=ahp_persist write_us=2.0 read_us=4.0 wall_us=478.0 extra_us=8.0 checked=4800 matched=0 match=0 arms=2']},
    {'block': 'x4r', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 res stage=gpu_alloc kern=s11008_1_4096 copies=59 gpu_mb=1430 alloc_s=1.0 err=0',
        'c3-probe: x4 res pass=0 s=0.130 gbs=20.00 gpu_gbs=5.0 majflt=3 minflt=0 memavail=900000 cached=1 swapfree=2 vmswap=0 vmrss=3',
        'c3-probe: x4 res pass=1 s=0.140 gbs=18.00 gpu_gbs=5.0 majflt=4 minflt=0 memavail=800000 cached=1 swapfree=2 vmswap=0 vmrss=3 gpu_max_mhz=840',
        'c3-probe: x4 res sum passes=2 secs=0.3 cpu_gbs_median=19.00 cpu_gbs_min=18.00 gpu_gbs=5.00 majflt=7',
        'c3-probe: x4d skip reason=no_extension']}]}


def x4selftest():
    p = parse(X4TEST)
    assert not p['x3'] and len(p['x4']) == 61 and p['meta']['x4i_s'] == '1.5' and not p['errors'], (len(p['x3']), len(p['x4']), p['errors'])
    r = report(p)
    assert 'R74 x3 GPU lane' not in r and 'R75 x4 GPU join' in r, r
    assert 'extensions (3): cl_khr_fp16,cl_qcom_recordable_queues,cl_khr_subgroups' in r and 'recq: present=1, max_size=8192' in r, r
    assert '| x4i | general | 2816 | 4096 | 0 | 6.5e-04 | 0 | 0 | 1 |' in r, r
    assert '| batch8 | 4 | 5 | 2400.0 | 95.0 | 120.0 | 190.0 | 5.0 | 30.0 | 18.0 | 60.0 | 0.826 | 0 | 150.0 | 0.300 | 0/50@-1 | 4:P |' in r, r
    assert '| 0 | 7 | spin | 1900 | 380.0 | 370.0 | 420.0 | 60.0 | 240.0 | 140.0 | 120.0 | 90.0 | 30.0 | 0 | 150.0 | 0.300 | 0/50@-1 | 7:P |' in r, r
    assert '| gate | 50 | 1000.0 | 400.0 | 240.0 | 160.0 | 200.0 | 1050.0 | 150.0 | 80.0 | 0 |' in r, r
    assert '| 1.400 | 1.000 | 0.600 | 114.3 | 57.1 | 0.500 |' in r and '| x4e | x4e1_c | -1001 | 5.00 | 1 | 1 |' in r and 'childlog x4e1_c: kgsl:_fault' in r, r
    assert '| svm |  |  |  |  |  |  |  |  |  | 0 | no_fine_grain_buffer_caps_0x1 |  | 0 |' in r and '| 9.00 | 8.10 | 8.50 | 0.900 | 0.944 | 1 |' in r, r
    assert '| 0.30 | lead | 6656 | 2 | 1.600 | 1.900 | 0.842 | 0.050 | 1.200 |' in r and 'x4d skipped: reason=no_extension' in r, r
    assert 'passes 2: CPU GB/s median 19.00, passes 5+ median -, last 5 median 19.00, majflt total 7' in r, r
    assert '  X4-a gap_p50_us at lcpu 4: batch8 18.0, layer7 -, batch8flush - (0-3: - / 250.0 / -)' in r, r
    assert '  X4-b best ovh_us 140.0 (lcpu 7, wait spin); queued_to_submit_us there 30.0' in r, r
    assert '  X4-c identity 22016 ok=1, 12288 ok=-; gate_up_vs_11008 1.024, qkv_vs_4096 1.267' in r and '  X4-d replay_vs_sync1 0.500 (skip: no_extension)' in r, r
    assert '  X4-e flag rtt_p50_us hostptr:12.0/svm:no_fine_grain_buffer_caps_0x1/svm_c11:build_c11, counter visible_during_run hostptr:1, q4p48_vs_q4n 0.900' in r, r
    assert '  X4-f gate set_to_start_p50_us 160.0 (plain 400.0)' in r and '  X4-s best lead ratio 0.842 at share 0.30 (feeder 0.25: 0.921)' in r, r
    assert '| 2 | 1 | 0 | 7.1e-04 | 0 | 0 | 1 |' in r and '| 1 | 2 | mc3 | 20.10 | 1260.0 | 1080.0 | 23.50 | 840..840,n=20 | 1 | 0 |' in r, r
    assert '| 2 | 900.0 | 1080.0 | 1.200 | 1200.0 | 1260.0 | 1.050 |  |' in r and '| 4 |  |  |  |  |  |  | identity |' in r, r
    assert 'x4m multi-column gemv (_mc3): m=11008' in r and '  cg (x4m dev_ratio) n_cols 2 1.200, 3 -, 4 -' in r, r
    assert '| svm_c11 |  |  |  |  |  |  |  |  |  | 0 | build_c11 | -cl-std=CL3.0 | -11 |' in r and '  test=flag, opt=-cl-std=CL2.0, err=-11, svm_caps=0x1, svm_atomics=0' in r, r
    assert '  X4-e flag rtt_p50_us hostptr:12.0/svm:no_fine_grain_buffer_caps_0x1/svm_c11:build_c11,' in r, r
    assert '| 2 | 2 | both | 17.00 | 9.00 | 26.00 | 35.000 | 1100.0 | 22.00 | 4:C |' in r, r
    assert '| 2 | 20.00 | 12.00 | 17.00 | 9.00 | 26.00 | 1.300 | 3.00 | 3.00 | 30.000 | 35.000 | 900.0 | 1100.0 | 0 |' in r and '| 1 | 20.00 | 10.00 | 17.50 |' in r, r
    assert '  together sum_vs_cpu_alone n_cols 2 1.300, n_cols 1 1.200' in r, r
    assert '| 4 | ahp_persist | 2000 | 2000 | 2.0 | 4.0 | 480.0 | 2400 | 0 | 4:C |' in r and '| write | 40.0 | 60.0 | 575.0 | 105.0 | 4000 | 4000 | 1 | 2 |  |' in r, r
    assert '  hand-off extra_us none:0.0/write:105.0/ahp_persist:8.0' in r and 'gpu_rows=6656, k=4096' in r, r
    assert '| x4i | before | 0 | 0 | 840 | -1 |' in r and '  kleidiai (x4k child): kernel=DOTPROD, features=dotprod+fp16' in r, r
    assert '| 3 | 2 | both | 16.00 | 8.00 | 24.00 | 37.000 | 1200.0 | 21.00 | 4:C |' in r and '| 3 | 20.00 | 11.00 | 16.00 | 8.00 | 0.914 | 24.00 | 1.200 |' in r, r
    assert '  mixed (CPU 1 col, GPU 3 cols) both_cpu_vs_tog1_both_cpu 0.914, sum_vs_cpu_alone 1.200' in r and '  kleidiai q4 kernel DOTPROD (features dotprod+fp16, q4_buft CPU_KLEIDIAI)' in r, r
    assert '  gpu_max_mhz over the passes: -,840' in r and 'mixed: choice=' not in r and 'gpu_n_cols=3, n4_ok=0, n3_ok=1' in r, r
    print('selftest x4 ok')


X4T36 = ' lcpu=4 lcpu_us=150.0 lcpu_over_wall=0.300 lplace=0/50@-1 thr=4:0.95:10:0:0/5@-1 mhz_range=1804/2419/2841..1804/2419/2841,n=5 max_mhz=p0:1804/1804,p4:2419/2419,p7:2841/2841 gpu_mhz=840..840,n=5,src=devfreq/cur_freq gpu_max_mhz=840 hr=0.6 ramp_s=0.5 ramp_ok=1'
X4TEST36 = {'kit': 'r36', 'blocks': [
    {'block': 'x4i', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 pin cpu4=ok@4 cpu5=ok@5 cpu6=ok@6 cpu7=e22',
        'c3-probe: x4 dl blk=x4i n=0', 'c3-probe: x4i end s=1.0']},
    {'block': 'x4f', 'rc': 100, 'ms': 900, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 la mode=gate n=3 ahead_us=1000.0 set_to_done_p50_us=400.0 set_to_done_p90_us=450.0 dev_us=240.0 set_to_start_p50_us=160.0 set_to_start_p90_us=200.0 queued_to_submit_p50_us=1050.0 submit_to_start_p50_us=150.0 enq_us=80.0 err=-2001 dl=1 stopped_at=7 flush_recovered=1' + X4T36,
        'c3-probe: x4 la mode=plain n=50 ahead_us=0.0 set_to_done_p50_us=640.0 set_to_done_p90_us=700.0 dev_us=240.0 set_to_start_p50_us=400.0 set_to_start_p90_us=460.0 queued_to_submit_p50_us=190.0 submit_to_start_p50_us=195.0 enq_us=100.0 err=-2001 dl=0 stopped_at=-1 flush_recovered=-1' + X4T36,
        'c3-probe: x4 la nf try=0 done_without_flush=0 wait_us=2000100.0 done_after_flush=1 after_flush_us=300.0 err=0',
        'c3-probe: x4 la nf try=1 done_without_flush=1 wait_us=500.0 done_after_flush=-1 after_flush_us=-1.0 err=0',
        'c3-probe: x4 dl blk=x4f n=1']},
    {'block': 'x4c', 'hang': True, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 therm blk=x4c when=before status=0 thermal_pwrlevel=0 gpu_max_mhz=840 gpu_mhz=-1',
        'c3-probe: x4 hang blk=x4c s=600 lines=1']}]}


def x4r36selftest():
    p = parse(X4TEST36)
    assert p['errors'] == ['x4c: hung (block did not return; lines from the live file)'], p['errors']
    r = report(p)
    assert '| gate | 3 | 1000.0 | 400.0 | 240.0 | 160.0 | 200.0 | 1050.0 | 150.0 | 80.0 | -2001 | 1 | 7 | 1 |' in r, r
    assert '| 0 | 0 | 2000100.0 | 1 | 300.0 |  | 0 |' in r and '| x4f | 1 |' in r and 'pin (x4i, idle): cpu4=ok@4, cpu5=ok@5, cpu6=ok@6, cpu7=e22' in r, r
    assert 'HANG: block x4c did not return within 600 s (1 lines kept from the live file)' in r, r
    assert '  X4-f no-flush check done_without_flush 0/1, done_after_flush 1/-1' in r, r
    print('selftest r36 ok')



X4TEST37 = {'kit': 'r37', 'blocks': [
    {'block': 'x4sc', 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 sc arm pos=1 t_ms=852 mode=lead share=0.40 gpu_rows=8832 cpu_rows=13184 mats=123 ms_per_mat=1.632 launch_us=57.5/65.5/78.2 flush_us=20.0/30.0/40.1 '
        'lf_us=77.6/95.6/118.2 cpu_ms=1.227/1.265/1.366 wait_us=10.2/80.5/266.9 e2s_us=3.8/90.7/300.0 slack_us=-200.5/-51.9/400.0 e2q_us=2.9/4.4/17.8 qoff_us=20.5/21.8/23.0 '
        'dev_us=1597.1/1683.7/1741.2 clk=mono stamps=123 gbs=31.0 err=0 dl=0 thr=4:0.990:2:0:0/30@-1 max_mhz=p4:2419/2419 gpu_max_mhz=840 hr=0.41',
        'c3-probe: x4 sc can pos=1 t_ms=2056 c5_ns_per_w=0.0310 c5_pin=1 c5_at=5 c5_cur=2419200/2419200 spin7_mhz=2830 spin7_pin=1 spin7_at=7 spin7_cur=2841600/e13 '
        'spin4_mhz=2410 spin4_pin=1 spin4_at=4 spin4_cur=2419200/e13 dcvsh=cpu0:e2,cpu4:2419200,cpu7:2841600 isolated=empty thermal_pwrlevel=0',
        'c3-probe: x4 sc trip pos=0 t_ms=0 mode=lead share=0.40 order=asc cpu1_ms=1.954 split_ms=1.632 cpu2_ms=1.900 cpu_diff=0.0281 ratio=0.847 excess_us=-1.0',
        'c3-probe: x4 sc trip pos=15 t_ms=45526 mode=stall share=0.00 order=mid cpu1_ms=1.900 split_ms=2.180 cpu2_ms=2.000 cpu_diff=0.0513 ratio=1.118 excess_us=30.0',
        'c3-probe: x4 sc sum share=0.40 ratio_asc=0.847 ratio_desc=0.861 ratio_med=0.854 d_ratio=0.014',
        'c3-probe: x4 sc best share=0.40 ratio_med=0.854']},
    {'block': 'x4sg', 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 sg gap gap_ms=0.2 n=72 launch_us=61.8/69.8/79.9 flush_us=50.0/60.0/70.0 lf_us=111.8/130.0/150.2 wait_us=1858.6/1900.0/1950.1 e2s_us=10/20/30 '
        'e2q_us=4.0/16.5/23.4 dgap_us=275.4/286.0/312.7 dev_us=1834.2/1850.3/1901.7 clk=mono',
        'c3-probe: x4 sg gap gap_ms=0.5 n=72 launch_us=62.1/70.0/81.5 flush_us=120.0/140.0/160.0 lf_us=182.2/210.0/241.5 wait_us=1866.4/1890.4/1921.9 e2s_us=10/20/30 '
        'e2q_us=3.0/9.6/21.0 dgap_us=575.9/593.5/623.1 dev_us=1859.0/1857.1/1869.6 clk=mono']},
    {'block': 'x4sh', 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: x4 sh samp t_ms=0 caps=p0:1804,p4:2419,p7:2841 gpu_max_mhz=840 thermal_pwrlevel=0 hr=0.40 cpu_step=0 gpu_step=0',
        'c3-probe: x4 sh samp t_ms=17002 caps=p0:1804,p4:2112,p7:2841 gpu_max_mhz=840 thermal_pwrlevel=0 hr=0.85 cpu_step=1 gpu_step=0',
        'c3-probe: x4 sh sum t_s=29.1 arms=24 first_cap_s=17.0 first_cpu_step_s=17.0 second_cpu_step_s=19.0 first_gpu_step_s=-1.0 cpu_steps=2 gpu_steps=0 stop=second_cpu_step+10s']}]}


def x4r37selftest():
    p = parse(X4TEST37)
    kinds = {k for k, f, b in p['x4']}
    assert {'sc_arm', 'sc_can', 'sc_trip', 'sc_sum', 'sc_best', 'sg_gap', 'sh_samp', 'sh_sum'} <= kinds, kinds
    r = report(p)
    assert '| x4sc | 1 | 852 | lead | 0.40 | 123 | 1.632 | 57.5/65.5/78.2 | 20.0/30.0/40.1 | 1.265'[:60] in r, r
    assert '  C1 best ratio_med 0.854 at share 0.40' in r and 'more than 3 % apart: 15' in r, r
    assert 'G1 lf p50 at 0.5 ms - at 0.2 ms: 80.0 us' in r and '(1 of 2 samples)' in r and 'stop=second_cpu_step+10s' in r, r
    assert 'thermal_pwrlevel above 0 in C or G: none' in r and '| x4sc | 1 | 2056 | 0.0310 |' in r, r
    print('selftest r37 ok')


R38A = ' cpu_ok=4/4 thr=4:1.000:4:0:0/386@-1,5:1.000:1:0:0/386@-1,6:1.000:0:0:0/386@-1,7:1.000:0:0:0/386@-1 mhz=1804/2419/2841->1804/2419/2841 mhz_range=1804/2419/2841..1804/2419/2841,n=10 ramp_s=0.31 ramp_ok=1 max_mhz=p4:2419/2419,p7:2841/2841'
R38CAN = 'c3-probe: x4 %s can pos=%d t_ms=1331 c5_ns_per_w=0.0420 c5_pin=1 c5_at=5 c5_cur=2419200/2419200 spin7_mhz=2840 spin7_pin=1 spin7_at=7 spin7_cur=-/- spin4_mhz=2419 spin4_pin=1 spin4_at=4 spin4_cur=-/- dcvsh=cpu0:e2,cpu4:e2,cpu7:e2 isolated=empty thermal_pwrlevel=%d'
def r38arm(blk, pos, kern, subj, rows, kin, d, ms, extra=R38A, buft='probe'):
    return ('c3-probe: ud arm blk=%s pos=%d t_ms=%d cores=4,5,6,7 threads=4 kern=%s subj=%s rows=%d k_in=%d d=%.4f mats=600 ms_per_mat=%.4f ms_p=1/2/3 '
            'ns_per_touched_w=0.1 bytes_per_mat=1 gbs=20.00 buft=%s hr=0.400 status=0' % (blk, pos, 1000 * pos, kern, subj, rows, kin, d, ms, buft)) + extra
def r38trip(blk, pos, kern, subj, rows, kin, d, s1, lv, s2):
    sm = (s1 + s2) / 2
    return ('c3-probe: ud trip blk=%s pos=%d cores=4,5,6,7 kern=%s subj=%s rows=%d k_in=%d d=%.4f st1_ms=%.4f lever_ms=%.4f st2_ms=%.4f stock_diff=%.4f t_vs_stock=%.4f k=%.4f'
            % (blk, pos, kern, subj, rows, kin, d, s1, lv, s2, abs(s1 - s2) / sm, lv / sm, lv / sm / d))
R38TEST = {'kit': 'r38', 'blocks': [
    {'block': 'udk1', 'rc': 100, 'ms': 30000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: ud therm blk=udk1 when=before status=0 hr=0.410 thermal_pwrlevel=0 max_mhz=p0:1804/1804,p4:2419/2419,p7:2841/2841',
        'c3-probe: ud mask subj=yi15-6b t=2 l=4 file16=8c24c3f415b585af ok=1 rows_kept=0.7000 rows_list=7704 in_kept=0.5000 in_blk_min=8 in_blk_mean=16.00 in_blk_max=23 k1_bytes_share=0.5556',
        'c3-probe: ud identity blk=udk1 rows=256 k_in=11008 k1_real=12/12',
        'c3-probe: ud setup blk=udk1 shape=4096x11008 arena_mb=256 copies=10 warm_s=0.3 meas_s=1.0 sets=4-7|4 setup_s=0.4',
        r38arm('udk1', 0, 'stock', '-', 4096, 11008, 1, 2.0), R38CAN % ('udk1', 0, 0),
        r38arm('udk1', 1, 'k1', 'yi15-6b', 4096, 11008, 0.5, 2.1), R38CAN % ('udk1', 1, 0),
        r38arm('udk1', 2, 'stock', '-', 4096, 11008, 1, 2.0), R38CAN % ('udk1', 2, 1),
        r38trip('udk1', 1, 'k1', 'yi15-6b', 4096, 11008, 0.5, 2.0, 2.1, 2.0),
        'c3-probe: udk1 end s=30.0']},
    {'block': 'udr1', 'rc': 100, 'ms': 30000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: ud identity blk=udr1 rows=256 k_in=4096 y1b=1 y1b_rows_real=11/12',
        r38arm('udr1', 1, 'y1b', '-', 11008, 4096, 1, 3.0, R38A.replace('ramp_ok=1', 'ramp_ok=0')),
        r38trip('udr1', 1, 'y1b', '-', 11008, 4096, 1, 2.0, 3.0, 2.2),
        r38trip('udr1', 3, 'rows', 'yi15-6b', 11008, 4096, 0.6999, 2.0, 3.6, 2.0)]},
    {'block': 'y1bd', 'rc': 100, 'ms': 30000, 'gate': {'timeout': False, 'series': []}, 'lines': [
        'c3-probe: ud skip blk=y1bd kern=ggml_kai rows=4096 k_in=4096 buft=CPU_KLEIDIAI got=none',
        r38arm('y1bd', 5, 'ggml_kai', '-', 4096, 11008, 1, 2.5, ' set=4,5,6,7 threads=4 calls=100 cpu0_ok=1 ramp_ok=1', 'CPU_KLEIDIAI'),
        r38trip('y1bd', 1, 'y1b', '-', 4096, 11008, 1, 2.0, 5.0, 2.0),
        r38trip('y1bd', 5, 'ggml_kai', '-', 4096, 11008, 1, 2.0, 2.5, 2.0)]}]}


def r38selftest():
    p = parse(R38TEST)
    assert len(p['ud']) == 19 and p['meta']['udk1_s'] == '30.0' and not p['x4'] and not p['errors'], (len(p['ud']), p['x4'], p['errors'])
    r = report(p)
    assert '| udk1 | 1 | 4,5,6,7 | k1 | yi15-6b | 4096 | 11008 | 0.5000 | 2.0000 | 2.1000 | 2.0000 | 0.0000 | 1.0500 | 2.1000 |  |' in r, r
    assert '| udr1 | 1 | 4,5,6,7 | y1b | - | 11008 | 4096 | 1.0000 | 2.0000 | 3.0000 | 2.2000 | 0.0952 | 1.4286 | 1.4286 | v |' in r, r
    assert 'udk1 K1 `down` keep 0.5, k per touched weight (Yi / Llama-2 / DeepSeek): 2.100 / - / -' in r, r
    assert 'udr1 `gate` dense Y1b k 1.429; rows k (Yi / Llama-2 / DeepSeek) 2.572 / - / -; rows ms / dense Y1b ms 1.200 / - / -' in r, r
    assert 'y1bd 4096x11008 t_vs_stock: y1b 2.500, ggml_plain -, ggml_repack -, ggml_kai 1.250; y1b / ggml_kai 2.000' in r, r
    assert 'K1 `down` time / ggml_kai `down` time (two blocks, through their stock arms): 0.840 / - / -' in r, r
    assert 'void marks: triplets udr1:1; arms with ramp_ok=0: udr1:1; arms off-core (*): none; canaries with thermal_pwrlevel > 0: udk1:2' in r, r
    assert 'identity not all equal: udr1' in r and '| udk1 | 1 | 1000 | 4,5,6,7 | k1 | yi15-6b | 4096 | 11008 | 600 | 2.1000 | 1/2/3 |' in r, r
    assert 'skip: blk=y1bd, kern=ggml_kai, rows=4096, k_in=4096, buft=CPU_KLEIDIAI, got=none' in r and '4:C,5:C,6:C,7:C' in r, r
    print('selftest r38 ok')



def r46lines():
    P = 'c3-probe: r46 '
    a = []
    for ps in (1, 2):
        for kern, keep, us in (('row', '1.0', 10.0), ('strip', '1.0', 10.5), ('strip', '0.6', 7.2), ('e6', '1.0', 11.0), ('e6', '0.6', 7.0)):
            a.append(P + 'a cell m=11008 k=4096 seed=1 pass=%d kern=%s keep=%s kept=1 touched_mb=1 dev_us_p50=%.2f wall_us=1 gbs=%s wall_gbs=1 err=0' % (
                ps, kern, keep, us, '30.0' if kern == 'row' else '1'))
    a += [P + 'a num m=11008 k=4096 seed=1 kern=strip keep=1.0 kept=4096 nonempty=128 diff_vs_row=0 diff_vs_strip=-1 max_err_rms=7e-04 max_err_hw_rms=3e-06 ok=1 err=0',
          P + 'a num m=11008 k=4096 seed=1 kern=e6 keep=0.6 kept=2458 nonempty=128 diff_vs_row=-1 diff_vs_strip=0 max_err_rms=7e-04 max_err_hw_rms=3e-06 ok=1 err=0',
          P + 'a2 shape=11008x4096 keep=0.6 secs=10.0 gpu_gbs=20.00 cpu_gbs=20.50 sum_gbs=40.50 err=0']
    b = ['c3-probe: x4 child blk=r46b_c rc=0 s=9.00 timeout=0 lines=5']
    for i, (jf, rf) in enumerate(((4, 0.95), (6, 0.92), (12, 0.85))):
        b.append(P + 'b rep=%d order=LPN launched_dev_us=1 pers_dev_us=1 nowait_dev_us=1 jf_us=%d rf=%.2f diff_pers=0 diff_nowait=0 wd_pers=0 wd_nowait=0 exit_pers=32 exit_nowait=32 err=0' % (i, jf, rf))
    c = {}
    for run, arm, dec, mf, samp in (('0', 'W', (40, 30, 31, 32), 7, ((13000, 2419), (15000, 2150))), ('1', 'P', (100, 30, 30, 30), 1200, ((11000, 1000), (14000, 1785))),
                                    ('2', 'P', (500, 30, 30, 30), 9000, ((14000, 1000),)), ('3', 'W', (30, 30, 30, 30), 0, ((14000, -1),))):
        L = [P + 'c pass run=%s arm=%s ph=load p=%d ms=60 majflt=0 err=0' % (run, arm, q) for q in (0, 1)]
        L += [P + 'c pass run=%s arm=%s ph=dec p=%d ms=%d majflt=%d err=0' % (run, arm, 2 + q, ms, mf if q == 0 else 0) for q, ms in enumerate(dec)]
        L += [P + 'c samp run=%s arm=%s t_ms=%d caps=p0:1804,p4:%d,p7:2841' % (run, arm, t, cap) for t, cap in samp]
        L.append(P + 'c sum run=%s arm=%s load_passes=2 frac=0.600 excess_ms=0 t1_majflt=%d' % (run, arm, mf))
        c[run] = L
    blk = lambda name, lines, plugged=False: {'block': name, 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False},
                                              'plugged_before': plugged, 'ms': 1, 'lines': lines}
    return {'kit': 'r46', 'blocks': [blk('r46a', a), blk('r46b', b), blk('r46c0', c['0']), blk('r46c1', c['1']), blk('r46c2', c['2'], plugged=True), blk('r46c3', c['3'])]}


def r46selftest():
    p = parse(r46lines())
    assert not p['errors'], p['errors']
    r = report(p)
    for want in ('kg at keep 0.6 (median of 1) 1.200; kg at keep 1.0 1.050; A2 sum 40.50 GB/s (gpu 20.00, cpu 20.50)',
                 'row GB/s (median) 30.00', 'elements strip 1.0 vs row: [0]; E6 vs strip: [0]; faulty kernels (void): none',
                 'A as written: PASS', 'median of 1: 1.028', 'A-E6 as written: PASS (k6 <= 1.05)',
                 'J_F (median of 3) 6.00 us; r_F 0.9200; watchdog 0; repeats with differing elements 0; child rc=0 timeout=0', 'B as written: PASS',
                 'arm P: runs 1, median excess 70.00 ms, median major faults at token 1 1200; as written: OPEN',
                 'arm W: runs 2, median excess 4.50 ms, median major faults at token 1 4; reported, not scored: "PD not needed',
                 'runs scored 2 (gate timed out or void excluded); no step below 2,150: 1; at 1,555 or below: 0; in between (1,785 class): 1; as written: neither line met',
                 'block r46c2: plugged=True'):
        assert want in r, (want, r)
    print('selftest r46 ok')


def r48lines(b_variant='pass'):
    P = 'c3-probe: r46 '
    a = [P + 'build kern=%s how=clc sha256=%s' % (k, v) for k, v in R84_SHA.items() if k != 'pers2']
    a += [P + 'a v2 cap_us=16000 single_fp_config=0x6 fp_fma=0 r83=1 r83m=1'] + [P + 'a kinfo kern=%s wg_max=256 private_b=0 local_b=6144' % k for k in ('strip2', 'e62', 'r83', 'r83m')]
    # 2 shapes x 3 seeds; row 1000 us; strip v2 0.6 at 840 us (kg 1.4); seed 3 of 4096x11008 trips in pass 2 (void, 2 of 3 seeds stay)
    for m, k in (('11008', '4096'), ('4096', '11008')):
        for seed in ('1', '2', '3'):
            for kern, keep, pf_us, proj in (('strip', '1.0', 40, 1300), ('strip', '0.6', 30, 840), ('e6', '1.0', 40, 1300), ('e6', '0.6', 30, 860),
                                            ('r83m', '0.6', 300, 4800), ('r83', '0.6', 3000, 97000 if m == '11008' else 90000)):
                a.append(P + 'a pf m=%s k=%s seed=%s kern=%s keep=%s stage=1 pf_cols=23 kept=2458 pf_us=%d proj_us=%.1f cap_us=16000 trip=%d hang=0 err=0' % (
                    m, k, seed, kern, keep, pf_us, proj, 1 if proj > 16000 else 0))
            for kern, keep in (('strip', '1.0'), ('e6', '0.6')):
                a.append(P + 'a num m=%s k=%s seed=%s kern=%s keep=%s kept=1 nonempty=128 diff_vs_row=%s diff_vs_strip=%s max_err_rms=7e-04 max_err_hw_rms=3e-06 ok=1 err=0' % (
                    m, k, seed, kern, keep, '0' if kern == 'strip' else '-1', '0' if kern == 'e6' else '-1'))
            for ps in ('1', '2'):
                for kern, keep, us in (('row', '1.0', 1000.0), ('strip', '1.0', 1350.0), ('strip', '0.6', 840.0), ('e6', '1.0', 1360.0), ('e6', '0.6', 0.97 * 840 * 1.04),
                                       ('r83m', '0.6', 4700.0)):
                    trip = m == '4096' and seed == '3' and ps == '2' and kern == 'strip' and keep == '0.6'
                    a.append(P + 'a cell m=%s k=%s seed=%s pass=%s kern=%s keep=%s kept=1 touched_mb=1 dev_us_p50=%.2f wall_us=1 gbs=%s err=0' % (
                        m, k, seed, ps, kern, keep, us, '28.8' if kern == 'row' else '1'))
                    a.append(P + 'a cap m=%s k=%s seed=%s pass=%s kern=%s keep=%s pf_us=1 proj_us=1 cap_us=16000 batch=10 max_us=%.1f trip=%d hang=0 void=%d' % (
                        m, k, seed, ps, kern, keep, 17000.0 if trip else us, int(trip), int(trip)))
                a.append(P + 'a cap m=%s k=%s seed=%s pass=%s kern=r83 keep=0.6 pf_us=3000 proj_us=97000 cap_us=16000 batch=0 max_us=-1 trip=1 hang=0 void=1' % (m, k, seed, ps))
    a.append(P + 'a2 shape=11008x4096 keep=0.6 secs=10.0 gpu_gbs=20.00 cpu_gbs=20.50 sum_gbs=40.50 err=0')
    b = [P + 'build kern=strip2 how=clc sha256=' + R84_SHA['strip2'], P + 'build kern=pers2 how=clc sha256=' + R84_SHA['pers2'],
         P + 'b pf shape=11008x4096 stage=1 pf_cols=23 kept=2458 pf_us=30 proj_us=840 launch_us=850 cap_us=16000 trip=0 err=0',
         P + 'b v2 cap_us=16000 launch_max_us=1400 ngroups=%d poll_cap=65536 watchdog_s=0.10 trip=0' % (8 if b_variant != 'small' else 2)]
    if b_variant == 'voidcap':
        b += [P + 'b void=cap']
    else:
        for i, (jf, rf) in enumerate(((4, 0.95), (6, 0.92), (12, 0.85))):
            b.append(P + 'b rep=%d order=LPN launched_dev_us=1 pers_dev_us=1 nowait_dev_us=1 jf_us=%d rf=%.2f diff_pers=0 diff_nowait=0 wd_pers=0 wd_nowait=0 exit_pers=8 exit_nowait=8 err=0' % (i, jf, rf))
        if b_variant == 'hang':
            b.append(P + 'b hang at=pers exit=4')
    b.append('c3-probe: x4 child blk=r46b_c rc=%d s=9.00 timeout=0 lines=5' % (4 if b_variant == 'hang' else 0))
    blk = lambda name, lines: {'block': name, 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False}, 'plugged_before': False, 'ms': 1, 'lines': lines}
    return {'kit': 'r48', 'blocks': [blk('r46a', a), blk('r46b', b)]}


def r48selftest():
    p = parse(r48lines())
    assert not p['errors'], p['errors']
    r = report(p)
    for want in ('block C: not run (prereg §5 C)', 'kernel source hashes vs §0: all match',
                 'fp_fma=0 single_fp_config=0x6 cap_us=16000; private_b: strip2=0, e62=0, r83=0, r83m=0',
                 'kg at keep 0.6 (median of 5) 1.400; per shape 11008x4096 1.400, 4096x11008 1.400; kg at keep 1.0 1.350; A2 sum 40.50 GB/s',
                 'void cells (cap): 7', 'A as written: OPEN (1.30 < kg <= 2.0',
                 'median of 5: 1.066', 'A-E6 as written: OPEN',
                 'rho = t(r83m) / t(r83) at keep 0.6, median of 6 (proj): 0.0514; r83 on 11008x4096 97000 us', 'u = t(strip v2) / t(r83m) 0.1787',
                 'rho <= 0.10: strict fma() is the main cause (software fma(), fp_fma=0)',
                 'R84 B: ngroups 8; J_F (median of 3) 6.00 us; r_F 0.9200', 'B as written: PASS'):
        assert want in r, (want, r)
    assert 'R83 A' not in r
    r = report(parse(r48lines('voidcap')))
    assert 'B as written: VOID (void=cap' in r, r
    r = report(parse(r48lines('hang')))
    assert 'hang lines 1; child rc=4' in r and 'B as written: VOID (hang' in r, r
    r = report(parse(r48lines('small')))
    assert 'B as written: not scored (ngroups 2 < 4)' in r, r
    bad = r48lines(); bad['blocks'][0]['lines'] = [l.replace('max_err_hw_rms=3e-06', 'max_err_hw_rms=2e-04') if 'kern=strip ' in l else l for l in bad['blocks'][0]['lines']]
    r = report(parse(bad))
    assert "faulty kernels (void): ['strip']" in r and 'A as written: VOID (kg not scorable)' in r and 'A-E6 as written: VOID' in r, r
    bad = r48lines(); bad['blocks'][0]['lines'].append('c3-probe: r46 a hang block_stopped=1 m=11008 k=4096 seed=1')
    assert 'A as written: VOID (block A: hang' in report(parse(bad))
    print('selftest r48 ok')


def r50lines(variant='pass'):
    """r48lines() plus a block r84c: Llama-2 and DeepSeek cells; the DeepSeek full head trips at pre-flight"""
    rep = r48lines()
    P = 'c3-probe: r84 c '
    c = ['c3-probe: r46 therm blk=r84c when=before status=0 thermal_pwrlevel=0 gpu_max_mhz=840 max_mhz=p0:1804/1804',
         'c3-probe: r84 info device=QUALCOMM,Adreno(TM) cstd=CL2.0 vsgb=0',
         P + 'src kern=q6k2 file=gemv_noshuffle_q6_k_f32.cl bytes=31082 sha256=' + R84C_SHA['q6k2'],
         P + 'src kern=q6k4g file=gemv_noshuffle_q6_k_f32_o4.cl bytes=27042 sha256=' + R84C_SHA['q6k4g'],
         'c3-probe: r46 build kern=q6k2 how=clc sha256=' + R84C_SHA['q6k2'], 'c3-probe: r46 build kern=q6k4g how=clc sha256=' + R84C_SHA['q6k4g'],
         P + 'kinfo kern=q6k2 built=1 wg_max=256 private_b=0 local_b=1536', P + 'kinfo kern=q6k4g built=1 wg_max=256 private_b=0 local_b=3072',
         P + 'setup cap_us=16000 share=0.58 warm=20 timed=200 side_s=10 seed=1 tol_rms=4.883e-04 kernels=2']
    for v, V, R in (('llama2', 32000, 18560), ('deepseek', 102400, 59392)):
        for rows in (V, R):
            c.append(P + 'rows v=%s rows=%d share=%.4f q6_mb=1 setup_s=1 err=0' % (v, rows, rows / V))
            for kern in ('q6k2', 'q6k4g'):
                route = int((kern == 'q6k4g') == (rows >= 32768))
                i = 'v=%s rows=%d kern=%s route=%d' % (v, rows, kern, route)
                trip = rows == 102400
                c.append(P + 'pf %s stage=2 pf_k=256 pf_us=1000 proj_us=%d cap_us=16000 trip=%d hang=0 err=0' % (i, 17000 if trip else 8000, int(trip)))
                if trip:
                    c.append(P + 'cell %s q6_mb=328 dev_us_p50=-1 batch=0 max_us=-1 trip=1 hang=0 void=1 err=0' % i)
                    continue
                bad = variant == 'wrong' and kern == 'q6k4g'
                c.append(P + 'num %s ref_rms=87 max_abs=1e-4 max_rel_rms=1.2e-06 tol_rms=4.883e-04 nbad=%d nnan=0 diff_vs_q6k2=0 ok=%d err=0' % (i, 7 if bad else 0, 0 if bad else 1))
                c.append(P + 'cell %s q6_mb=190 dev_us_p50=8000 dev_us_mean=8010 wall_us=8100 gbs=24.94 batch=2 max_us=8100 trip=0 hang=0 void=0 err=0' % i)
                if rows == R:
                    c.append(P + 'side %s secs=10.00 batch=2 gpu_launches=1200 gpu_gbs=22.10 gpu_dev_us_p50=8800 gpu_dev_gbs=22.68 cpu_gbs=19.00 sum_gbs=41.10 max_us=9000 trip=0 hang=0 void=0 err=0' % i)
    if variant == 'hang':
        c.append(P + 'hang at=side v=deepseek rows=59392 kern=q6k4g route=1')
    rep['kit'] = 'r50'
    rep['blocks'].append({'block': 'r84c', 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False}, 'plugged_before': False, 'ms': 1, 'lines': c})
    return rep


def r50selftest():
    base = report(parse(r48lines()))
    assert 'R84 C' not in base
    r = report(parse(r50lines()))
    c0 = r.index('\n\nR84 C:'); e0 = r.find('\n', r.index('  block C: ', c0) + 1); c1 = e0 if e0 >= 0 else len(r)
    keep = lambda t: [l for l in t.split('\n') if not l.startswith(('meta:', 'gate '))]
    assert keep(r[:c0] + r[c1:]) == keep(base), 'block r84c must not change any other line of the report'
    for want in ('kernel q6k2: source hash upstream, built=1', 'kernel q6k4g: source hash upstream, built=1',
                 '| deepseek | 102400 | 1.0000 | q6k4g | 1 | 17000 |', 'VOID (cap)',
                 'deepseek at the GPU share (rows 59392, upstream route q6k4g): alone 24.94 GB/s, beside the CPU 22.10 GB/s (device time 22.68 GB/s), CPU 19.00, sum 41.10',
                 'llama2 at the GPU share (rows 18560, upstream route q6k2): alone 24.94', 'yi at the GPU share: no valid cell', 'block C: returned'):
        assert want in r, (want, r)
    r = report(parse(r50lines('wrong')))
    assert 'WRONG (numerics)' in r and 'deepseek at the GPU share: no valid cell' in r, r
    r = report(parse(r50lines('hang')))
    assert 'block C: STOPPED' in r, r
    print('selftest r50 ok')


def r51lines(variant='pass'):
    """r50lines() plus a block r84d (D-ID, D-HOT on 4 and 7, D-COLD 8 cells); variants: off-core (cpu 7 nosub pos 4), wrong (b1s mismatch)"""
    rep = r50lines()
    P = 'c3-probe: r84d '
    mis = 3 if variant == 'wrong' else 0
    c = ['c3-probe: r46 therm blk=r84d when=before status=0 thermal_pwrlevel=0 gpu_max_mhz=840 max_mhz=p0:1804/1804',
         P + 'id cpu=4 pinned=1 d_thr=4>4 d_id_rows=100000 d_id_mis_nosub=0 d_id_mis_b1s=%d mis_bad_m=42902 mis_bad_o=30488 rows_4096=2167 rows_11008=2196 max_lane=8192 '
             'magic_mis=0 magic_edge_fails=1 ok=%d secs=9.0' % (mis, int(not mis))]
    ns = {'stock': 2.7, 'nosub': 2.0, 'b1s': 1.5}
    for cpu in (4, 7):
        c.append(P + 'hot setup cpu=%d pinned=1 at=%d rows=64 k=4096 passes=200 warm=2 reps=11 l2_kb=148.2 ramp_s=0.50 ramp_ok=1 max_mhz=p4:2419/2419' % (cpu, cpu))
        for pos, k in enumerate(('stock', 'nosub', 'b1s', 'b1s', 'nosub', 'stock')):
            v = ns[k] * (1 if cpu == 4 else 0.8); thr = '%d>%d' % (cpu, 4 if variant == 'offcore' and cpu == 7 and pos == 4 else cpu)
            c.append(P + 'hot cpu=%d pos=%d kern=%s d_hot_ns_blk=%.4f ns_min=%.4f ns_max=%.4f mhz_before=2400 mhz_after=2400 mhz_range=2400..2400,n=30 cap_before=2419 cap_after=2419 cell_s=1.50 passes=9000 d_thr=%s off_reps=0 ns_reps=%s'
                     % (cpu, pos, k, v, v, v, thr, '/'.join(['%.4f' % v] * 11)))
        for k in ('stock', 'nosub', 'b1s'):
            c.append(P + 'hot sum cpu=%d kern=%s d_hot_ns_blk=1 mhz_mean=2400 cyc_blk=1 reps=22 id=1' % (cpu, k))
    c.append(P + 'cold image bytes=557973504 copies=22 rows=242176 k=4096 chunk=16 threads=4-7 write_s=2.0 fsync=0 fadvise_dontneed=0 free_gb=40 ddr_node=none')
    c.append(P + 'cold first kern=read d_cold_first_gbs=0.900 secs=0.62 majflt=4000 minflt=1 d_thr=4>4,5>5,6>6,7>7 mhz=1804/2419/2841')
    gb = {'read': 14.0, 'stock': 9.0, 'nosub': 10.0, 'b1s': 11.0}
    for pos, k in enumerate(('read', 'stock', 'nosub', 'b1s', 'b1s', 'nosub', 'stock', 'read')):
        c.append(P + 'cold pos=%d kern=%s d_cold_gbs=%.3f passes=50 secs=3.0 bytes_per_pass=557973504 cap4_s=2419/2419/2419/2419 cap7_s=2841/2841/2841/2841 cur4_s=2419/2419/2419/2419 '
                     'cur7_s=2841/2841/2841/2841 ddr_cur_freq=null mhz_range=1/2/3..1/2/3,n=50 majflt=0 minflt=0 d_thr=4>4,5>5,6>6,7>7 id_vs_stock=%d' % (pos, k, gb[k], -1 if k == 'read' else 1))
    c.append('c3-probe: r84d end s=80.0')
    rep['kit'] = 'r51'
    rep['blocks'].append({'block': 'r84d', 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False}, 'plugged_before': False, 'ms': 1, 'lines': c})
    return rep


def r51selftest():
    base = report(parse(r50lines()))
    assert 'R84 D' not in base
    r = report(parse(r51lines()))
    c0 = r.index('\n\nR84 D:'); e0 = r.find('\n', r.index('  block D: ', c0) + 1); c1 = e0 if e0 >= 0 else len(r)
    keep = lambda t: [l for l in t.split('\n') if not l.startswith(('meta:', 'gate '))]
    assert keep(r[:c0] + r[c1:]) == keep(base), 'block r84d must not change any other line of the report'
    for want in ('d_id_rows=100000 d_id_mis_nosub=0 d_id_mis_b1s=0', '-> IDENTICAL', '| 4 | stock | 0/5 | 2.7000 |', '| 7 | b1s | 2/3 | 1.2000 |',
                 'cpu 4 ratios (time): b1s / nosub 0.750, b1s / stock 0.556, nosub / stock 0.741', 'd_cold_first_gbs=0.900',
                 'd_cold_gbs, mean of the valid ABBA cells: read 14.000 (n=2), stock 9.000 (n=2), nosub 10.000 (n=2), b1s 11.000 (n=2)', 'block D: returned',
                 '| 4 | stock | 0/5 | 2.7000 | 2.7000/2.7000 | 22 | 1.50/1.50 | 2400>2400 2400>2400 | 2400..2400,n=30 2400..2400,n=30 | 2419>2419 2419>2419 | 6.480 |'):
        assert want in r, (want, r[c0:])
    r = report(parse(r51lines('offcore')))
    assert '| 7 | nosub | 1/4 |' in r and 'VOID (off-core)' in r and 'cpu 7 ratios (time): b1s / nosub -' in r, r
    r = report(parse(r51lines('wrong')))
    assert '-> NOT SHOWN' in r, r
    print('selftest r51 ok')



def r52lines(variant='pass'):
    """r51lines() plus blocks r86k / r86z / r86p / r86j as the probe prints them (host shapes); variants: sg32 (S2 sub-group 32), retry (Z pos 0
    refused a pin, retried), late (J chain at 60 us: a hit with a wrong output)"""
    rep = r51lines()
    T = ' thr=none mhz_range=1..1,n=3 max_mhz=p0:1804/1804 gpu_mhz=840 gpu_max_mhz=840 thermal_pwrlevel=0 hr=na'
    k = ['c3-probe: r46 therm blk=r86k when=before status=0 thermal_pwrlevel=0 gpu_max_mhz=840 max_mhz=p0:1804/1804',
         'c3-probe: r86 k kinfo kern=s2 built=1 wg_max=1024 private_b=0 local_b=2048 sg_query=%d sg_count=4' % (32 if variant == 'sg32' else 64),
         'c3-probe: r86 k sg kern=s2 sg_query=%d sg_count=4 kernel_max=1024 kernel_size=%d kernel_groups=4 lane_mismatch=0 src=query s2_sg=%d void=%s'
         % ((32, 32, 32, 'subgroup') if variant == 'sg32' else (64, 64, 64, '0'))]
    for m, kk in ((11008, 4096), (4096, 11008)):
        for seed in (1, 2, 3):
            for keep in ('1.0', '0.6'):
                k.append('c3-probe: r86 k id m=%d k=%d seed=%d keep=%s kept=2458 s2_vs_strip2=0 s2bad_vs_strip2=4000 s2_err_rms=7e-04 ok_s2=1 m_vs_row_x0=0 mbad_vs_row_x0=%d m_err_rms=7e-04 ok_m=1'
                         % (m, kk, seed, keep, 0 if keep == '1.0' else 4096))
        us = {'row': 400.0, 'r83m': 500.0, 's2': 300.0, 'm': 330.0, 's2load': 150.0, 's2arith': 120.0}
        for seed in (1, 2, 3):
            for ps in (1, 2):
                for kern in ('row', 'r83m', 's2', 'm', 's2load', 's2arith'):
                    v = us[kern] * (1 if m == 11008 else 1.1)
                    k.append('c3-probe: r86 k cell m=%d k=%d seed=%d pass=%d kern=%s keep=%s kept=2458 touched_mb=15.6 dev_us_p50=%.2f dev_us_mean=%.2f wall_us=1.0 gbs=1.0 pf_us=1 proj_us=1 batch=20 max_us=%s trip=%d hang=0 err=0 id_ok=1 void=%s'
                             % (m, kk, seed, ps, kern, '1.0' if kern == 'row' else '0.6', v, v, '20000' if kern == 'm' and seed == 3 else '400', kern == 'm' and seed == 3,
                                'cap' if kern == 'm' and seed == 3 else 'subgroup' if variant == 'sg32' and kern.startswith('s2') else '0') + T)
    k += ['c3-probe: r86 k sum id_ok_s2=1 id_ok_m=1 s2_sg=64 hang=0', 'c3-probe: r86k end s=90.0']
    z = ['c3-probe: r86 z id cpu=4 pin=ok d_thr=4>4 off_calls=0 calls=552 rows=608256 mis_k1zm_k1=0 mis_k1_stock=0 mis_k1zm_stock=0 mis_bad1=202903 mis_bad2=421151 max_p=32512 '
         'e128_rows=768 e128_k1=512 e128_k1zm=0 magic_mis=0 magic_edge_fails=1 ok=1 void=0 secs=9.0',
         'c3-probe: r86 z cold first kern=read gbs=0.900 secs=0.62 majflt=4000 minflt=1 pins=4:ok,5:ok,6:ok,7:ok d_thr=4>4,5>5,6>6,7>7 mhz=1/2/3 void=0']
    gb = {'read': 14.0, 'k1': 16.0, 'k1zm': 20.0, 'b1s': 11.0}
    for pos, kern in enumerate(('read', 'k1', 'k1zm', 'b1s', 'b1s', 'k1zm', 'k1', 'read')):
        atts = (0, 1) if variant == 'retry' and pos == 0 else (0,)
        for a in atts:
            bad = variant == 'retry' and pos == 0 and a == 0
            z.append('c3-probe: r86 z cold pos=%d kern=%s attempt=%d gbs=%.3f passes=50 secs=3.0 bytes_per_pass=360236800 cap4_s=2419 cap7_s=2841 cur4_s=2419 cur7_s=2841 ddr_cur_freq=null '
                     'mhz_range=1..1,n=3 majflt=0 minflt=0 pins=4:ok,5:ok,6:%s,7:ok d_thr=4>4,5>5,6>6,7>7 off_passes=0/0/0/0 id_vs_k1=%d void=%s'
                     % (pos, kern, a, 99.0 if bad else gb[kern], 'fail:e22:f0:iso=' if bad else 'ok', 1 if kern == 'k1zm' else -1, 'placement' if bad else '0'))
    z.append('c3-probe: r86z end s=100.0')
    pp = ['c3-probe: r86 p cell gpu=%s cpu=%s attempt=0 secs=10.0 gpu_launches=1000 gpu_gbs=%s gpu_dev_gbs=30 gpu_busy=0.9 cpu_gbs=%s cpu_gbs_thr=4/4/4/4 pins=4:ok,5:ok,6:ok,7:ok off_calls=0 '
          'batch=4 max_us=900 trip=0 hang=0 err=0 void=0' % (g_, c_, gg, cg) + T for g_, c_, gg, cg in (('row', 'k1', '25.00', '16.00'), ('row', 'k1zm', '24.00', '19.00'), ('s2', 'k1zm', '20.00', '19.50'))]
    pp.append('c3-probe: r86p end s=40.0')
    j = ['c3-probe: r86 j pad cal n=256/65536 us=1.0/90.0 us_per_iter=0.0014 icpt_us=0.6 trip=0']
    for form, mg, mp, ap in (('launched', -1, '0.00', '-1.00'), ('chain', 0, '50.00', '3.00'), ('chain', 30, '5.00', '2.00'), ('chain', 60, '0.50', '1.50'),
                             ('chain', 100, '0.17', '1.00'), ('launched', -1, '0.00', '-1.00')):
        wh = 1 if variant == 'late' and mg == 60 else 0
        j.append('c3-probe: r86 j cell form=%s margin_us=%d pad_iter=0 attempt=0 joins=600 checked=600 misses=%d miss_pct=%s injected=0 wrong=%d wrong_hit=%d stale=0 seen_disagree=0 '
                 'join_us_p50=%s join_us_p90=1 hit_join_us_p50=1 after_pad_us_p50=%s after_pad_us_p90=%s pad_us_p50=%d max_us=500 wall_s=3 cpu_gbs=12 pins=4:ok,5:ok,6:ok,7:ok off_calls=0 '
                 'trip=0 hang=0 err=0 void=0' % (form, mg, int(float(mp) * 6), mp, wh, wh, '400.00' if form == 'launched' else '%.2f' % (380 + mg), ap, ap, max(mg, 0)) + T)
    j.append('c3-probe: r86j end s=20.0')
    rep['kit'] = 'r52'
    for blk, c in (('r86k', k), ('r86z', z), ('r86p', pp), ('r86j', j)):
        rep['blocks'].append({'block': blk, 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False}, 'plugged_before': False, 'ms': 1, 'lines': c})
    return rep


def r86selftest():
    base = report(parse(r51lines()))
    assert 'R86' not in base
    r = report(parse(r52lines()))
    c0 = r.index('\n\nR86 part 1:'); e0 = r.find('\n', r.index('  block r86j: returned', c0) + 1); c1 = e0 if e0 >= 0 else len(r)
    keep = lambda t: [l for l in t.split('\n') if not l.startswith(('meta:', 'gate '))]
    assert keep(r[:c0] + r[c1:]) == keep(base), 'blocks r86* must not change any other line of the report'
    sec = r[c0:c1]
    for want in ('K sub-group of S2: query 64, count 4, in-kernel 64 (query), s2_sg=64 -> ok', 'K identity: S2 vs strip2 IDENTICAL (12 lines), M vs row on x0 IDENTICAL',
                 '| s2 | 300.00 | 330.00 | 6 | 6 | 1.250 | 1.250 | 1.250 | 0 | ok |', '| m | 330.00 | 363.00 | 4 | 4 | 1.375 | 1.375 | 1.375 | 4 | ok |',
                 'K: better of S2 and M: s2 kg 1.250', 'K attribution s2load / s2 (time): 11008x4096 0.500, 4096x11008 0.500',
                 'Z-ID: rows=608256 mis_k1zm_k1=0', '-> IDENTICAL', 'Z gbs, mean of the valid ABBA cells: read 14.000 (n=2), k1 16.000 (n=2), k1zm 20.000 (n=2), b1s 11.000 (n=2)',
                 'Z: k1zm / K1 (touched GB/s) 1.250', 'P: row beside K1: cpu_gbs 16.00, gpu_gbs 25.00 (ok)', 'J: launched join_us_p50 (reference) 400.00; outputs wrong in any cell: no',
                 '| chain | 60 | 0 | 600 | 600 | 3 | 0.50 | 0 | 0 | 0 | 0 | 0 | yes | 440.00 |', 'block r86k: returned', 'block r86z: returned'):
        assert want in sec, (want, sec)
    r = report(parse(r52lines('sg32')))
    assert 'S2 VOID (sub-group)' in r and '| s2 | - | - | 0 | 0 |' in r and 'K: better of S2 and M: m kg 1.375' in r, r
    r = report(parse(r52lines('retry')))
    assert '| 0 | read | 1 | 14.000 |' in r and 'read 14.000 (n=2)' in r and '99.000' not in r, r
    r = report(parse(r52lines('late')))
    assert '| chain | 60 | 0 | 600 | 600 | 3 | 0.50 | 0 | 1 | 1 | 0 | 0 | NO |' in r and 'outputs wrong in any cell: YES' in r, r
    print('selftest r86 ok')


def r54lines(variant='pass'):
    """r52lines() plus blocks r87s / r87g / r87z / l31 (one subject) as the probe prints them; variants: wronghit (a hit with a wrong output at
    margin 30), lowmem (l31 copy stopped early), k1gbad (K1g identity fails)"""
    rep = r52lines()
    T = ' thr=none mhz_range=1..1,n=3 max_mhz=p0:1804/1804 gpu_mhz=840..840,n=9,src=gpuclk gpu_max_mhz=840 thermal_pwrlevel=0 hr=na'
    s = ['c3-probe: r87 s setup m=11008 k=4096 joins=600 d=4 cap_us=16000 shm=svm_fg pad=1 copy=1 row=1 arena_mb=512 err=0 test=none fakehit=0']
    for form, mg, mp, gin in (('launched', -1, '-1.00', '-1.00'), ('sub', 0, '40.00', '60.00'), ('sub', 30, '4.00', '90.00'), ('sub', 60, '1.00', '120.00'), ('sub', 100, '25.00', '150.00'),
                              ('launched', -1, '-1.00', '-1.00')):
        wh = 1 if variant == 'wronghit' and mg == 30 else 0
        s.append('c3-probe: r87 s cell form=%s d=4 margin_us=%d pad_iter=0 attempt=0 joins=600 checked=600 subs=150 discarded=0 att_in=450 att_b=149 att_r=1 mis_in=0 mis_b=0 mis_r=0 '
                 'miss_pct=%s miss_in_pct=%s miss_b_pct=%s injected=0 fake_hits=0 wrong=%d wrong_hit=%d stale=0 gap_in_mean=%s gap_in_p50=%s gap_in_p90=1 n_in=450 gap_b_mean=210.00 gap_b_p50=200 '
                 'gap_b_p90=260 n_b=149 gap_r_mean=1 n_r=1 gap_m_mean=1 gap_m_p50=1 n_m=0 gap_all_mean=%s gap_all_p50=1 gap_all_p90=1 pad_us_p50=1 copy_us_p50=1 after_pad_us_p50=1 max_us=900 '
                 'wall_s=1 cpu_gbs=12 pins=4:ok,5:ok,6:ok,7:ok off_calls=0 ln_pass=%d ln_kill=%d trip=0 hang=0 err=0 void=%s' % (form, mg, mp, mp, mp, wh, wh, gin, gin,
                 '293.00' if form == 'launched' else gin, mg >= 0 and float(gin) <= 100 and float(mp) <= 5, mg == 100 and float(mp) > 20, 'wrong' if wh else '0') + T)
    s.append('c3-probe: r87s end s=30.0')
    g = ['c3-probe: r87 g id cells=60 rows_per_cell=1408 mis_k1g_k1=%d bad_cells=30 bad_caught=30 ok=%d test=none' % ((5, 0) if variant == 'k1gbad' else (0, 1)),
         'c3-probe: r87 g cold image bytes=557973504 write_s=9.0 fsync=0 fadvise_dontneed=0 free_gb=20.00 ddr_node=none id_ok=%d gpu=1 test=none' % (0 if variant == 'k1gbad' else 1)]
    gb = {'alone': {'read': 22.0, 'b1s': 25.0, 'k1': 17.0, 'k1g': 19.0, 'k1gpf': 20.0}, 'gpu': {'read': 15.0, 'b1s': 18.0, 'k1': 13.0, 'k1g': 16.0, 'k1gpf': 17.0}}
    for cd in ('alone', 'gpu'):
        g.append('c3-probe: r87 g shape id=tall k=4096 rows=242176 tiles=1892 G=8 kept=2463 keep=0.6013 touched_strip=360236800 frac=0.6456 ideal=1.5489 cond=%s' % cd)
        for pos, k in enumerate(('read', 'b1s', 'k1', 'k1g', 'k1gpf', 'k1gpf', 'k1g', 'k1', 'b1s', 'read')):
            bad = variant == 'k1gbad' and k.startswith('k1g')
            g.append('c3-probe: r87 g cell shape=tall cond=%s pos=%d kern=%s attempt=0 G=8 gbs=%.3f passes=9 secs=3.0 bytes_per_pass=1 gpu_gbs=%s gpu_dev_gbs=1 gpu_launches=1 gpu_max_us=900 '
                     'cap4_s=2419 cap7_s=2841 cur4_s=2419 cur7_s=2841 ddr_cur_freq=null mhz_range=1..1,n=3 majflt=0 minflt=0 pins=4:ok,5:ok,6:ok,7:ok d_thr=4>4 off_passes=0/0/0/0 id_ok=%d trip=0 '
                     'hang=0 void=%s' % (cd, pos, k, gb[cd][k], '24.00' if cd == 'gpu' else '-1.00', -1 if not k.startswith('k1g') else 0 if bad else 1, 'identity' if bad else '0') + T)
    g.append('c3-probe: r87g end s=200.0')
    z = ['c3-probe: r87 z setup cap_us=16000 copies=20 warm=20 timed=200 keep=0.6 s2_sg=64 row=1 test=none']
    for m, kk in ((11008, 4096), (4096, 11008)):
        for kern in ('zz1', 'zz4', 'zz1bad'):
            z.append('c3-probe: r87 z id m=%d k=%d seed=1 kern=%s keep=0.6 kept=2458 mis_mode2=0 mis_mode1=900 %s err_vs_s2=3e-06 err_vs_f64=7e-04' % (m, kk, kern, 'caught=1' if 'bad' in kern else 'match=mode2'))
        us = {'row': 1000.0, 's2': 1000.0 * 0.6 * (1.43 if m == 11008 else 1.8), 'zz1': 1000.0 * 0.6 * 1.10, 'zz4': 1000.0 * 0.6 * (1.2 if m == 11008 else 1.5)}
        for seed in (1, 2):
            for ps in (1, 2):
                for kern in ('row', 's2', 'zz1', 'zz4'):
                    z.append('c3-probe: r87 z cell m=%d k=%d seed=%d pass=%d kern=%s keep=%s kept=2458 touched_mb=1 dev_us_p50=%.2f dev_us_mean=1 gbs=1 proj_us=1 batch=8 max_us=1 trip=0 hang=0 err=0 '
                             'id_ok=1 void=0' % (m, kk, seed, ps, kern, '1.0' if kern == 'row' else '0.6', us[kern]) + T)
    z += ['c3-probe: r87 z sum id_ok=1 s2_sg=64 hang=0', 'c3-probe: r87z end s=40.0']
    l = []
    for cfg in ('file_normal', 'subnormal_normal'):
        for kern, tail in (('up', 'match=mode1'), ('nm', 'match=mode2'), ('bad', 'caught=1')):
            l.append('c3-probe: l31 id cell k=4096 m=512 cfg=%s kern=%s mis_mode2=1 mis_mode1=0 nan_both=0 nan_ref=0 pf_us=1 %s' % (cfg, kern, tail))
    l += ['c3-probe: l31 src file=llama-2-7b-chat.Q4_0.gguf bytes=3825807040 span=3825807040 chunks=150 chunk_b=25362432 split=0.500 gpu_rows=5504 cpu_rows=5504 gpu_mb=1902.2 cpu_mb=1902.2 drop=cold minavail_mb=400 test=none',
          'c3-probe: l31 copy chunks=%s of=150 gpu_copy_mb=1902.2 secs=4.00 stopped=%s err=0' % (('90', 'lowmem') if variant == 'lowmem' else ('150', 'no'))]
    for i, (id_, gg, cg) in enumerate((('G', 24.0, -1), ('Cn', -1, 23.0), ('Cb', -1, 24.0), ('Pn', 21.0, 16.0), ('Pb', 21.0, 18.0), ('Pb', 21.0, 18.4), ('Pn', 21.0, 16.0), ('Cb', -1, 24.0), ('Cn', -1, 23.0),
                                      ('G', 24.0, -1), ('Gnm', 23.0, -1), ('res', 21.0, 16.0))):
        l.append('c3-probe: l31 cell id=%s gpu=%s cpu=%s secs=10.00 gpu_launches=1 gpu_gbs=%.2f gpu_dev_gbs=1 gpu_busy=0.9 cpu_gbs=%.2f cpu_gbs_thr=1/1/1/1 pins=4:ok off_calls=0 batch=8 max_us=900 '
                 'majflt=%d minflt=0 trip=0 hang=0 err=0 void=0' % (id_, 'up' if gg > 0 else '-', 'b1s' if id_ in ('Cb', 'Pb') else 'nosub' if cg > 0 else '-', gg, cg, 3 if id_ == 'res' else 0) + T)
    for w, cr in (('start', -1), ('res_start', 1.0), ('res_t5', 0.999), ('res_t30', 0.985), ('end', 0.99)):
        l.append('c3-probe: l31 mem when=%s rss_anon_kb=1 rss_file_kb=1 vm_swap_kb=0 mem_avail_kb=900000 swap_free_kb=1 majflt=1 minflt=1 cpu_resident=%.4f gpu_served_resident=0.1000 '
                 'kgsl_page_alloc=%d kgsl_proc=e13 zram_mm_stat=1' % (w, cr, 2000000000 if w != 'res_t30' else 1900000000))
    l.append('c3-probe: l31 end s=200.0')
    rep['kit'] = 'r54'
    for blk, c in (('r87s', s), ('r87g', g), ('r87z', z), ('l31', l)):
        e = {'block': blk, 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False}, 'plugged_before': False, 'ms': 1, 'lines': c}
        if blk == 'l31':
            e['subject'] = 'llama2-7b'
        rep['blocks'].append(e)
    return rep


def r87selftest():
    base = report(parse(r52lines()))
    assert 'R87' not in base
    r = report(parse(r54lines()))
    c0 = r.index('\n\nR87:'); c1 = r.find('\n\nhdr', c0) if '\n\nhdr' in r[c0:] else r.find('\nD3 header', c0)
    sec = r[c0:c1] if c1 > 0 else r[c0:]
    keep = lambda t: [x for x in t.split('\n') if not x.startswith(('meta:', 'gate '))]
    assert keep(r[:c0] + (r[c1:] if c1 > 0 else '')) == keep(base), 'blocks r87* / l31 must not change any other line of the report'
    for want in ('| sub | 4 | 30 | 0 | 150 | 0 | 4.00 |', '| yes | no | ok |', 'S lines (brief): pass = gap_in_mean <= 100 and miss_pct <= 5 (cells: 30); kill = gap_in_mean >= 180, or miss_pct > 20 at margin 100 (cells: 100)',
                 'S launched reference: mean 293.00', 'S outputs wrong in any cell: no', 'G identity: K1g = K1 in 60 cells (mis 0), broken address caught 30 of 30 -> IDENTICAL',
                 '| tall | gpu | 2/2/2/2/2 | 18.000 | 13.000 | 16.000 | 17.000 | k1gpf | 1.308 |', 'pass part (>= 1.30) | between |', '| tall | alone | 2/2/2/2/2 | 25.000 | 17.000 | 19.000 | 20.000 | k1gpf | 1.176 |',
                 '| zz1 | 660.00 | 660.00 | 4 | 4 | 1.100 | 1.100 | 0 | 840..840,n=9,src=gpuclk | PASS (<= 1.15 both) |', '| zz4 |', 'between |', '| s2 |', 'KILL (> 1.40 either) |',
                 'l31 lane cell, subject llama2-7b (0038)', 'up mode1 2/2', 'nm mode2 2/2', 'bad caught 2/2', 'id status: ok', 'D3 on the served file (b1s rows beside the GPU row kernel, brief lines >= 20.0 / < 17.0): between',
                 'cpu_resident min over res 0.9850 (NOT RESIDENT); majflt in the res cell 3; kgsl page_alloc fell; res cell ok'):
        assert want in sec, (want, sec)
    r = report(parse(r54lines('wronghit')))
    assert '| sub | 4 | 30 | 0 | 150 | 0 | 4.00 | 4.00 | 4.00 | 1 | 1 |' in r and '| - | - | VOID (wrong) |' in r and 'S outputs wrong in any cell: YES' in r and '(cells: none); kill' in r, r
    r = report(parse(r54lines('lowmem')))
    assert 'copy status: SHORT (stopped=lowmem err=0)' in r, r
    r = report(parse(r54lines('k1gbad')))
    assert 'NOT SHOWN (K1g cells VOID)' in r and '| 2/2/2/0/0 |' in r and 'VOID (identity)' in r, r
    print('selftest r87 ok')


def r55lines(variant=''):
    """r52lines() plus blocks r88j / r88w in the probe's line form (fields trimmed to the ones the report reads); variants: clock (half 1's
    width-2 GPU cell at another clock), wrong (the best spin cell has void=wrong), nosee (no chained flag seen, every chained join missed)."""
    rep = r52lines(); rep['kit'] = 'r55'
    j = ['c3-probe: r88 j svm caps_err=0 caps=0xf coarse=1 fine_buffer=1 fine_system=0 atomics=1 svm_alloc=1 svm_arg=1',
         'c3-probe: r88 j setup m=11008 k=4096 joins=600 d=4 cap_us=16000 spin_us=1000 out=both watch=1 form=svm_c11 err=0 test=none']
    T = ' trip=0 hang=0 err=0 void=%s gpu_mhz=840'
    cells = [('launched', '-', -1, 300.0, -1.0, 0)] + [('pad', 'copy', m, 200.0 + m, 30.0, 0) for m in (0, 30, 60, 100)] + [('spin', 'copy', -2, 45.0, 2.0, 0), ('spin', 'direct', -2, 55.0, 4.0, 0)] \
        + [('pad', 'direct', m, 210.0 + m, 25.0, 0) for m in (100, 60, 30, 0)] + [('launched', '-', -1, 310.0, -1.0, 0)]
    for w, o, m, g, mp, _ in cells:
        bad = variant == 'wrong' and (w, o) == ('spin', 'copy')
        fb, fa = (0, 0) if variant == 'nosee' or w == 'launched' else (450, 0)
        j.append('c3-probe: r88 j cell wait=%s out=%s margin_us=%d attempt=0 joins=600 subs=150 miss_pct=%.2f miss_in_pct=0 spin_gaveup=0 gaveup_seen=0 wrong=%d wrong_hit=%d '
                 'wrong_at_flag=0 stale=0 lost=0 gap_all_mean=%.2f gap_all_p50=1 gap_all_p90=1 n_all=600 gap_in_mean=1 n_in=450 gap_m_mean=1 n_m=1 fe_b_p50=1 fe_b_gt500=0 '
                 'flag_before_subend=%d flag_after_subend=%d flag_before_subend_r=0 flag_after_subend_r=0 flag_after_own_event=0' % (w, o, m, mp, int(bad), int(bad), g, fb, fa)
                 + T % ('wrong' if bad else '0'))
    j.append('c3-probe: r88j end s=90.0')
    wl = ['c3-probe: r88 w id eng=cpu rows=2048 cfgs=8 mis_w2=0 mis_w3=0 bad_caught=8/8 ok=1 test=none test88=none']
    tg = {'tall': {'1': 600.0, '2': 780.0, '3': 960.0}, 'wide': {'1': 600.0, '2': 840.0, '3': 1000.0}}
    tc = {'tall': {'1': 20.0, '2': 32.0, '3': 44.0}, 'wide': {'1': 20.0, '2': 36.0, '3': 50.0}}
    for sh in ('tall', 'wide'):
        wl.append('c3-probe: r88 w gpu shape=%s m=1 k=1 err=0 control_caught=1 timed_w2=w2 timed_w3=w3' % sh)
        for mode in ('gpu', 'cpu', 'both'):
            for pos, wd in enumerate(('1', '2', '3', '3', '2', '1')):
                h = '0' if pos < 3 else '1'
                mhz = 700.0 if variant == 'clock' and (sh, mode, h, wd) == ('tall', 'gpu', '1', '2') else 840.0
                g = tg[sh][wd] * (1.1 if mode == 'both' else 1) if mode != 'cpu' else -1
                c = tc[sh][wd] * (1.5 if mode == 'both' else 1) if mode != 'gpu' else -1
                wl.append('c3-probe: r88 w cell shape=%s m=1 k=1 pos=%d half=%s width=%s mode=%s attempt=0 gkern=- gpu_us_p50=%.2f gpu_n=100 gpu_gbs=1 cpu_pass_ms=%.3f cpu_gbs=1 '
                          'gmhz_mean=%.1f gmhz_lo=840 gmhz_hi=840 gmhz_n=9 trip=0 hang=0 err=0 void=0' % (sh, pos, h, wd, mode, g, c, mhz if mode != 'cpu' else -1))
    wl.append('c3-probe: r88w end s=240.0')
    for blk, c in (('r88j', j), ('r88w', wl)):
        rep['blocks'].append({'block': blk, 'gate': {'timeout': False, 'series': [[0, 0.3]]}, 'power_before': {'powerSave': False}, 'plugged_before': False, 'ms': 1, 'lines': c})
    return rep


def r88selftest():
    base = report(parse(r52lines()))
    assert 'R88' not in base
    r = report(parse(r55lines()))
    c0 = r.index('\n\nR88:'); c1 = r.find('\nD3 header', c0)
    sec = r[c0:c1] if c1 > 0 else r[c0:]
    keep = lambda t: [x for x in t.split('\n') if not x.startswith(('meta:', 'gate '))]
    assert keep(r[:c0] + (r[c1:] if c1 > 0 else '')) == keep(base), 'blocks r88* must not change any other line of the report'
    for want in ('J best valid flag cell: spin/copy/-2 mean 45.00 misses 2.00 %', 'pass line (mean <= 60 us, misses <= 5 %, no wrong): spin/copy/-2, spin/direct/-2',
                 '-> PASS', 'J launched reference (first, last): mean 300.00', 'flags are seen mid-submission', 'J outputs wrong in any flag cell: no',
                 '| tall | gpu | w2/w1 | 1.300 | half 0 1.300; half 1 1.300 |', '| wide | gpu | w2/w1 | 1.400 |', '| wide | cpu | w2/w1 | 1.800 |', '| tall | both gpu | w2/w1 | 1.300 |',
                 'B-GPU line (prereg): cg <= 1.35 on both shapes; kill > 1.70 on either -> between (cg 1.300 / 1.400)', 'B-CPU line (prereg): worse shape <= 1.75; no kill -> above 1.75 (1.600 / 1.800)'):
        assert want in sec, (want, sec)
    r = report(parse(r55lines('clock')))
    assert 'half 0 1.300; half 1 clocks 840.0 / 700.0 differ > 5 %' in r and '-> not measured (a shape has no valid ratio) (cg - / 1.400)' in r, r
    r = report(parse(r55lines('wrong')))
    assert 'J best valid flag cell: spin/direct/-2 mean 55.00' in r and 'VOID (wrong)' in r and 'J outputs wrong in any flag cell: YES' in r and '-> PASS' in r, r
    r = report(parse(r55lines('nosee')))
    assert 'no chained flag was seen' in r, r
    print('selftest r88 ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        print(report(parse(json.load(open(sys.argv[1])))))
