# Campaign 3: tabulates a kit r39 research report (R73, the first real decode: "Save to Downloads" ->
# vollie-research-r39-<time>.json). Sections: conditions, files, load path per model (choice A: the app's rule and the
# buffer types llama.cpp printed), runs (decode tok/s, prompt tokens, gate, residency, clocks, per-worker labels),
# "R73 inputs" per model (median of the scored runs, identity, voids), and the profiled run's per-token split.
# Kit r42 (R73 amendment 2, "c3 decode R73b" -> the same research file name): a fixed 60 s rest replaces r16's gate, touch
# two-speed in the rest, then the chunked hold and touch_end's pass. Added: the valid-run line per model (no error, charger
# out, power saving off, no gate timeout; Bonnie's rest flag is printed, never applied) and the "Rest, touch and hold" table.
# Kit r43 (R79, memo-15-work/tom-r43-build.md): "c3 decode R79" (kind c3_decode_r79, the same research file name) adds the
# "R79" section: per model the valid-run medians of stock and R1, R1 / stock, the ABBA quad ratios, the per-op FFN times from
# 0015's "| ffn gate .. up .. down .. ud .. r1sel=" split (E-T29: R1 gate / stock gate, kill above 0.85), and the reply texts.
# The kit's c3 probe report (vollie-c3probe-r43-*.json, block t1) gets the "R79 T1" section: K1 `down` / ggml plain per trip
# (T1), the per-thread rates of the K1 arms and the placement labels (reported, not a void).
# Kit r44 (R80, memo-16-work/tom-r44-build.md): "c3 decode R80" (kind c3_decode_r80) adds the "R80" section: stock against
# no-sub (c3 0017) in R79's design; per model the quad ratios no-sub / stock of decode time and tok/s, gate/up/down op ratios,
# TTFT ratio, the A78 cap per run, the identity of the replies (text and text_ids) and 0018's q4ns= marker per arm.
# Kit r45 (R81, memo-17-work/tom-r45-build.md): "c3 decode R81" (kind c3_decode_r81) adds the "R81" section: base (no-sub on)
# against m17 (base + c3 0019 H1, 0020 K1, 0021 KV1) in R80's design; per model the quad ratios m17 / base of decode time and
# tok/s, per-op ratios (gate, up, down, head, FLASH_ATTN_EXT from 0022's fa=, other = token - MUL_MAT - GLU - fa, MUL_MAT rest =
# MUL_MAT - gate - up - down - head) per A78 clock state (the per-token mhz= field) with each arm's share of tokens per clock,
# token-1 graph time and major faults, TTFT, 0020's c3-kvlock lines, the q4ns / h1 / kv1 markers, identity, and the A78 cap
# (clk_1hz[5], policy 4 max) per run. The R80 section is unchanged.
# Kit r52 (R86 part 2, memo-28-work/tom-kit-r52.md): "Run R86" part 2 (kind c3_decode_r86) adds the "R86" section: nosub (c3 0017)
# against b1s (nosub + c3 0035) in R80's design; per model D = the median of the quad ratios b1s / nosub of decode time per token,
# per-op ratios per A78 clock state and per X1 clock state (per-token mhz=), the arm marker (q4ns= 1 nosub, 2 b1s, in every
# per-token line; a mismatch voids the run), token equality (text and text_ids), TTFT, and the A78 / X1 caps (clk_1hz[5] / [6]).
# Data only: the lines are the pre-registration's. The R80 and R81 sections are unchanged.
# usage: python3 -I tools/c3_decode_parse.py <report.json>      python3 -I tools/c3_decode_parse.py --selftest
# Every number printed is *device* (from the phone's report); medians and ratios are arithmetic on them.
import json, re, statistics, sys

# Per-worker labels, as tools/c3_probe_parse.py (thr_labels) defines them, applied to the decode's own lines. One letter
# per condition met, none = C:
#   M misplaced     graph starts on the worker's own cpu (4 + i, from c2-pool's histogram) < ON_MIN of all its starts
#   U under-clocked lowest 1 Hz scaling_cur_freq of the worker's policy during the run < CLK_MIN x cpuinfo_max_freq
#   P pre-empted    decode-phase involuntary switches (c2-sched) > NIV_HI, or time on cpu / (on cpu + run queue) < CW_MIN
# The thresholds are this parser's defaults (calibration knobs): a pre-registration that uses them copies them.
ON_MIN, CLK_MIN, CW_MIN, NIV_HI = 0.9, 0.9, 0.9, 50
HW_MHZ = {0: 1804, 4: 2419, 7: 2841}   # SD888 policies, used only when the report has no cpuinfo_max_freq
MASK = re.compile(r'0x([0-9a-f]+)')


def policy(cpu):
    return 7 if cpu >= 7 else 4 if cpu >= 4 else 0


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def f3(x, d=3):
    return '-' if x is None else ('%.' + str(d) + 'f') % x


def line_of(row, head):
    for l in row.get('c2', []):
        if l.startswith(head):
            return l
    return None


def workers(row, hw):
    """[(i, cpu wanted, on share, min MHz of its policy, nivcsw, on-cpu share, label)] from c2-pool / c2-sched / clk_1hz"""
    pool = line_of(row, 'c2-pool ')
    if not pool:
        return []
    masks = (re.search(r' mask=(\S+)', pool).group(1)).split(',')
    sched = {}
    s = next((l for l in row.get('c2', []) if l.startswith('c2-sched ') and ' phase=decode ' in l), None)
    if s:
        for m in re.finditer(r' w(\d+)=(\d+):(\d+):(\d+):(\d+)', s):
            sched[int(m.group(1))] = tuple(int(x) for x in m.groups()[1:])
    clk = row.get('clk_1hz') or []
    lo = {}
    for k, p in ((1, 0), (2, 4), (3, 7)):
        v = [c[k] for c in clk[1:] if isinstance(c[k], int) and c[k] > 0]
        lo[p] = min(v) if v else None
    out = []
    for m in re.finditer(r' w(\d+)=(\d+):0x([0-9a-f]+):s(\d+):e(\d+):(\S*)', pool):
        i = int(m.group(1))
        mk = MASK.match(masks[min(i, len(masks) - 1)])
        want = int(mk.group(1), 16) if mk else 0
        hist = {int(c): int(n) for c, n in re.findall(r'c(\d+)=(\d+)', m.group(6))}
        tot = sum(hist.values())
        on = sum(n for c, n in hist.items() if want >> c & 1) / tot if tot else None
        cpu = (want & -want).bit_length() - 1 if want else -1
        p = policy(cpu)
        ex, wq, nv, ni = sched.get(i, (0, 0, 0, 0))
        cw = ex / (ex + wq) if ex + wq > 0 else None
        fl = ''
        if on is not None and on < ON_MIN:
            fl += 'M'
        if lo.get(p) is not None and lo[p] < CLK_MIN * hw.get(p, HW_MHZ[p]):
            fl += 'U'
        if ni > NIV_HI or (cw is not None and cw < CW_MIN):
            fl += 'P'
        out.append((i, cpu, on, lo.get(p), ni, cw, fl or 'C'))
    return out


def hwmax(rep):
    c = ((rep.get('r73') or {}).get('clk') or {}).get('cpuinfo_max_mhz') or {}
    hw = dict(HW_MHZ)
    for k, v in c.items():
        if isinstance(v, int) and v > 0:
            hw[int(k)] = v
    return hw


def dec_read_mb(row):
    """MB read from storage in the decode: c2-io-blk inblock end - first token, else getrusage first -> end"""
    for l in row.get('c2', []):
        m = re.match(r'c2-io-blk .*inblock=(\d+)/(\d+)/(\d+)', l)
        if m:
            return (int(m.group(3)) - int(m.group(2))) * 512 / 1e6
    ru = row.get('ru') or {}
    if ru.get('first') and ru.get('end'):
        return (ru['end'][5] - ru['first'][5]) * 512 / 1e6
    return None


def valid(r):
    """a claim run the prereg's voids leave: phase on, no error, charger out, power saving not on, no gate timeout"""
    return (r.get('phase') == 'on' and not r.get('error') and not r.get('plugged_run')
            and (r.get('power') or {}).get('powerSave') is not True and not r.get('gate_timeout'))


def buffers(lines):
    """the buffer types named in the load's 'model buffer size' lines, e.g. 'CPU_Mapped' (choice A) or 'CPU_REPACK'"""
    t = set()
    for l in lines or []:
        m = re.search(r'(\S+) model buffer size', l)
        if m:
            t.add(m.group(1))
    return ','.join(sorted(t)) or '-'


def table(L, cols, rows):
    L.append('| ' + ' | '.join(cols) + ' |')
    L.append('|' + '---|' * len(cols))
    for r in rows:
        L.append('| ' + ' | '.join(str(x) for x in r) + ' |')


def report(rep):
    L = []
    hw = hwmax(rep)
    L.append('# R73 decode report: kit %s, app %s, started %s, finished %s, stopped early %s' % (
        rep.get('kit'), rep.get('app'), rep.get('started'), rep.get('finished'), rep.get('stopped_early')))
    st = rep.get('storage') or {}
    L.append('conditions: %s; %s; storage %s, exec %s; cpuinfo_max_mhz %s' % (
        rep.get('session_power'), rep.get('session_label'), st.get('used'), st.get('exec_factor'),
        '/'.join(str(hw[p]) for p in (0, 4, 7))))
    runs = rep.get('runs', [])
    plugged = [r['pos'] for r in runs if r.get('plugged_run')]
    psave = [r['pos'] for r in runs if (r.get('power') or {}).get('powerSave') is True]
    L.append('void echoes: charger in runs %s; power saving on in runs %s' % (plugged or 'none', psave or 'none'))
    if rep.get('kind') == 'c3_decode_r73b':
        L.append('r73b (amendment 2): mem at start %s; process count at run start (pids visible) %s' % (
            rep.get('mem_start'), sorted({(r.get('proc_count') or {}).get('pids') for r in runs if 'proc_count' in r}, key=str)))
    L.append('')
    L.append('## Files and load path (choice A)')
    rows, bad = [], []
    for m, d in (rep.get('models') or {}).items():
        ok = d.get('sha256_end') == d.get('expected_sha256')
        if not ok:
            bad.append(m)
        first = next((r for r in runs if r.get('model') == m and r.get('load_rule')), {})
        lr = first.get('load_rule') or {}
        tp = (rep.get('templates') or {}).get(m) or {}
        rows.append((m, d.get('bytes'), (d.get('sha256_end') or '-')[:16], 'yes' if ok else 'NO', lr.get('can_copy_weights'),
                     lr.get('use_extra_buffers'), buffers(first.get('load_lines')), tp.get('rendered_tokens', '-')))
    table(L, ['model', 'bytes', 'sha256_end', 'sha ok', 'canCopyWeights', 'extra buffers', 'buffer types', 'rendered tokens'], rows)
    L.append('files whose end sha256 differs (void that subject): %s' % (', '.join(bad) or 'none'))
    L.append('')
    L.append('## Runs')
    rows = []
    for r in runs:
        w = workers(r, hw)
        clk = r.get('clk_1hz') or []
        caps = [c[6] for c in clk if isinstance(c[6], int) and c[6] > 0]
        rows.append((r.get('pos'), r.get('id'), r.get('phase'), f3(r.get('decode_tps')), r.get('prompt_tokens'),
                     f3(r.get('ttft_ms'), 0), r.get('wait_end', '-'), r.get('gate_timeout', '-'), f3(r.get('heat')),
                     r.get('majflt'), r.get('wait_lost_mb', '-'), (r.get('res_after') or {}).get('total_mb', '-'),
                     min(caps) if caps else '-', ','.join('%d:%s' % (c, fl) for _, c, _, _, _, _, fl in w) or '-',
                     'error' if r.get('error') else ''))
    table(L, ['pos', 'id', 'phase', 'decode tok/s', 'prompt tok', 'ttft ms', 'gate', 'timeout', 'heat', 'majflt',
              'wait lost MB', 'res MB', 'min cap7 MHz', 'labels', ''], rows)
    L.append('')
    L.append('## R73 inputs (per model; scored = phase on)')
    for m in (rep.get('models') or {}):
        sc = [r for r in runs if r.get('model') == m and r.get('phase') == 'on' and not r.get('error')]
        tps = [r.get('decode_tps') for r in sc]
        texts = {r.get('text') for r in sc}
        clean = [r.get('decode_tps') for r in sc if workers(r, hw) and all(x[6] == 'C' for x in workers(r, hw))]
        offc = sum(1 for r in sc if any('M' in x[6] for x in workers(r, hw)))
        L.append('%s: scored %d, median decode %s tok/s (min %s, max %s); all-C subset %d runs, median %s; runs with an '
                 'off-core worker %d; distinct reply texts %d; prompt tokens %s; gate timeouts %d' % (
                     m, len(sc), f3(med(tps)), f3(min(tps) if tps else None), f3(max(tps) if tps else None), len(clean),
                     f3(med(clean)), offc, len(texts), sorted({r.get('prompt_tokens') for r in sc}, key=str),
                     sum(1 for r in sc if r.get('gate_timeout'))))
        va = [r for r in runs if r.get('model') == m and valid(r)]
        vt = [r.get('decode_tps') for r in va if r.get('decode_tps') is not None]
        vc = [r.get('decode_tps') for r in va if r.get('decode_tps') is not None and workers(r, hw)
              and all(x[6] == 'C' for x in workers(r, hw))]
        L.append('%s valid: %d runs, median %s tok/s, spread (max / min - 1) %s; C-only %d runs, median %s%s; Bonnie rest flag '
                 'false in %d (recorded, not applied)' % (
                     m, len(vt), f3(med(vt)), f3(max(vt) / min(vt) - 1 if vt and min(vt) > 0 else None), len(vc), f3(med(vc)),
                     '' if len(vc) >= 3 else ' (fewer than 3: not reported)',
                     sum(1 for r in va if (r.get('gate_bonnie') or {}).get('valid') is False)))
        pr = [r for r in runs if r.get('model') == m and r.get('phase') == 'prof']
        for r in pr:
            t = [x for x in r.get('tok', []) if len(x) > 4]
            if t and r.get('tok_format') == 'c1':   # ab tok us head router majflt minflt mhz4 mhz7 ...
                L.append('  profiled %s: %d tokens, median us/token %s, head %s, rest %s, min mhz4/mhz7 %s/%s' % (
                    r.get('id'), len(t), f3(med([x[2] for x in t]), 0), f3(med([x[3] for x in t]), 0),
                    f3(med([x[2] - x[3] for x in t]), 0), min(x[7] for x in t), min(x[8] for x in t)))
            else:
                L.append('  profiled %s: no per-token lines' % r.get('id'))
    rest = [r for r in runs if r.get('rest_samples')]
    if rest:
        L.append('')
        L.append('## Rest, touch and hold (r42; MB, ms; rest = %s s polls)' % sorted({r.get('rest_s') for r in rest}))
        rows = []
        for r in rest:
            rc, gb = r.get('recover') or {}, r.get('gate_bonnie') or {}
            sm = r['rest_samples']
            miss = rc['want_mb'] - rc['after_mb'] if rc.get('want_mb') is not None and rc.get('after_mb') is not None else None
            ch = rc['after_chunk_mb'] - rc['before_mb'] if rc.get('after_chunk_mb') is not None and rc.get('before_mb') is not None else None
            tp = rc['after_mb'] - rc['after_chunk_mb'] if rc.get('after_mb') is not None and rc.get('after_chunk_mb') is not None else None
            caps = [x[3] for x in sm if isinstance(x[3], int) and x[3] > 0]
            bt = [x[4] for x in sm if isinstance(x[4], (int, float))]
            npass = sum(1 for l in r.get('c2', []) if l.startswith('c2-touch '))
            rows.append((r.get('pos'), r.get('id'), gb.get('valid', '-'), gb.get('min_headroom', '-'), gb.get('charger_out', '-'),
                         r.get('wait_lost_mb', '-'), '-' if miss is None else miss, f3(dec_read_mb(r), 0),
                         '%s/%s' % ('-' if ch is None else ch, rc.get('chunk_ms', '-')),
                         '%s/%s' % ('-' if tp is None else tp, rc.get('tpass_ms', '-')), f3(rc.get('start_share')), npass,
                         min(caps) if caps else '-', max(bt) if bt else '-', f3(r.get('decode_tps'))))
        table(L, ['pos', 'id', 'rest valid (Bonnie)', 'min headroom', 'charger out', 'wait_lost_mb', 'MB missing at start',
                  'decode read MB', 'chunk MB/ms', 'tpass MB/ms', 'start share', 'touch passes', 'min cap7 MHz', 'max batt C',
                  'decode tok/s'], rows)
    return '\n'.join(L)


FFN = re.compile(r'\| ffn gate (\d+):(\d+)\+(\d+) up (\d+):(\d+)\+(\d+) down (\d+):(\d+)\+(\d+) ud (\d+):(\d+)\+(\d+) r1sel=(\d+)')


def ffn_of(row):
    """median per token over the run's per-token lines: us (compute + wait, thread 0) of gate, up, down, ud, and r1sel"""
    t = []
    for l in row.get('prof') or []:
        m = FFN.search(l)
        if m:
            v = [int(x) for x in m.groups()]
            t.append((v[1] + v[2], v[4] + v[5], v[7] + v[8], v[10] + v[11], v[12]))
    return [med([x[k] for x in t]) for k in range(5)] if t else None


def r79report(rep):
    L = ['', '## R79: stock against R1 (choice A; valid runs; every number *device*, ratios arithmetic)']
    runs = rep.get('runs', [])
    for m in (rep.get('models') or {}):
        va = [r for r in runs if r.get('model') == m and valid(r) and r.get('arm') in ('stock', 'r1')]
        arm = {a: [r for r in va if r.get('arm') == a] for a in ('stock', 'r1')}
        tps = {a: [r.get('decode_tps') for r in arm[a] if r.get('decode_tps') is not None] for a in arm}
        ms, mr = med(tps['stock']), med(tps['r1'])
        L.append('%s: valid stock %d, R1 %d; median decode stock %s, R1 %s tok/s; R1 / stock %s' % (
            m, len(tps['stock']), len(tps['r1']), f3(ms), f3(mr), f3(mr / ms if ms and mr else None)))
        seq = [r for r in runs if r.get('model') == m and r.get('arm') in ('stock', 'r1')]
        q = []
        for i in range(0, len(seq) - 3, 4):
            g = [r for r in seq[i:i + 4] if valid(r) and r.get('decode_tps')]
            s_ = [r['decode_tps'] for r in g if r['arm'] == 'stock']
            r_ = [r['decode_tps'] for r in g if r['arm'] == 'r1']
            q.append(f3(statistics.mean(r_) / statistics.mean(s_)) if s_ and r_ else '-')
        L.append('  quad ratios R1 / stock (mean of the valid runs of each quad of four): %s' % ', '.join(q))
        f = {a: [x for x in (ffn_of(r) for r in arm[a]) if x] for a in arm}
        fm = {a: [med([x[k] for x in f[a]]) for k in range(5)] if f[a] else None for a in f}
        for a in ('stock', 'r1'):
            if fm[a]:
                L.append('  %s per-op us/token (median of run medians, %d runs): gate %s, up %s, down %s, ud %s, r1sel %s' % (
                    a, len(f[a]), *(f3(x, 0) for x in fm[a])))
        if fm['stock'] and fm['r1'] and fm['stock'][0]:
            g = fm['r1'][0] / fm['stock'][0]
            L.append('  E-T29: R1 gate / stock gate %s (kill line: above 0.85 -> %s); (R1 gate + ud) / stock gate %s; '
                     'down R1 / stock %s' % (f3(g), 'killed' if g > 0.85 else 'not killed',
                                             f3((fm['r1'][0] + fm['r1'][3]) / fm['stock'][0]),
                                             f3(fm['r1'][2] / fm['stock'][2] if fm['stock'][2] else None)))
        tx = {a: sorted({r.get('text') for r in arm[a]}, key=str) for a in arm}
        L.append('  reply texts: stock %d distinct, R1 %d distinct; R1 text equal to a stock text: %s (R1 changes numerics, '
                 'reported only)' % (len(tx['stock']), len(tx['r1']), 'yes' if set(tx['r1']) & set(tx['stock']) else 'no'))
    return '\n'.join(L)


Q4NS = re.compile(r' q4ns=(\d)')


def r80report(rep):
    """R80: stock against no-sub. Voids as R79: power saving on, charger, error or no decode (killed), file sha at end (model)."""
    L = ['', '## R80: stock against no-sub (choice A; valid runs; every number *device*, ratios arithmetic)']
    runs = rep.get('runs', [])
    for m, d in (rep.get('models') or {}).items():
        if d.get('sha256_end') != d.get('expected_sha256'):
            L.append('%s: VOID (file sha256 at end differs)' % m)
            continue
        seq = [r for r in runs if r.get('model') == m and r.get('arm') in ('stock', 'nosub')]
        ok = lambda r: valid(r) and r.get('decode_tps')
        quads, qt, qs = 0, [], []
        for i in range(0, len(seq) - 3, 4):
            g = [r for r in seq[i:i + 4] if ok(r)]
            s_ = [r['decode_tps'] for r in g if r['arm'] == 'stock']
            n_ = [r['decode_tps'] for r in g if r['arm'] == 'nosub']
            if len(g) == 4:
                quads += 1
            if s_ and n_:
                qs.append(statistics.mean(n_) / statistics.mean(s_))
                qt.append(statistics.mean(1 / x for x in n_) / statistics.mean(1 / x for x in s_))
        arm = {a: [r for r in seq if ok(r) and r['arm'] == a] for a in ('stock', 'nosub')}
        tps = {a: [r['decode_tps'] for r in arm[a]] for a in arm}
        L.append('%s: valid stock %d, no-sub %d, complete quads %d%s; median decode stock %s, no-sub %s tok/s' % (
            m, len(tps['stock']), len(tps['nosub']), quads, ' (fewer than 2: NOT MEASURED)' if quads < 2 else '',
            f3(med(tps['stock'])), f3(med(tps['nosub']))))
        L.append('  quad ratios no-sub / stock, decode time per token: %s -> median %s (kill line: above 0.95); tok/s: %s -> median %s' % (
            ', '.join(f3(x) for x in qt), f3(med(qt)), ', '.join(f3(x) for x in qs), f3(med(qs))))
        f = {a: [x for x in (ffn_of(r) for r in arm[a]) if x] for a in arm}
        fm = {a: [med([x[k] for x in f[a]]) for k in range(3)] if f[a] else None for a in f}
        for a in arm:
            if fm[a]:
                L.append('  %s per-op us/token (median of run medians, %d runs): gate %s, up %s, down %s' % (
                    a, len(f[a]), *(f3(x, 0) for x in fm[a])))
        if fm['stock'] and fm['nosub']:
            L.append('  op ratios no-sub / stock: gate %s, up %s, down %s' % tuple(
                f3(fm['nosub'][k] / fm['stock'][k] if fm['stock'][k] else None) for k in range(3)))
        tt = {a: med([r.get('ttft_ms') for r in arm[a]]) for a in arm}
        L.append('  TTFT median stock %s ms, no-sub %s ms; no-sub / stock %s' % (
            f3(tt['stock'], 0), f3(tt['nosub'], 0), f3(tt['nosub'] / tt['stock'] if tt['stock'] and tt['nosub'] else None)))
        caps = []
        for r in seq:
            c = [x[6] for x in (r.get('clk_1hz') or []) if isinstance(x[6], int) and x[6] > 0]
            caps.append('%s:%s:%s%s' % (r.get('pos'), 'N' if r['arm'] == 'nosub' else 'S', min(c) if c else '-',
                                        '' if ok(r) else '(void)'))
        L.append('  min A78 cap per run (pos:arm:MHz): %s' % ' '.join(caps))
        done = [r for r in seq if not r.get('error') and r.get('decode_tps')]
        tx = {a: {r.get('text') for r in done if r['arm'] == a} for a in arm}
        ids = {a: {json.dumps(r.get('text_ids')) for r in done if r['arm'] == a} for a in arm}
        same = bool(tx['stock']) and tx['nosub'] == tx['stock'] and ids['nosub'] == ids['stock']
        L.append('  identity (every completed run): stock %d distinct texts, no-sub %d; no-sub text and text_ids equal stock\'s: %s' % (
            len(tx['stock']), len(tx['nosub']), 'yes' if same else 'NO'))
        mk = {a: sorted({x for r in arm[a] for l in (r.get('prof') or []) for x in Q4NS.findall(l)}) for a in arm}
        L.append('  q4ns marker in the per-token lines: stock %s, no-sub %s (expected 0 and 1)' % (
            ','.join(mk['stock']) or '-', ','.join(mk['nosub']) or '-'))
    return '\n'.join(L)



MK81 = re.compile(r' q4ns=(\d+) h1=(\d+) kv1=(\d+) fa=(\d+)\+(\d+)')
TOK81 = re.compile(r'cpu-prof ab=\S tok=(\d+) us/token=(\d+) head=(\d+) router=\d+ majflt=(\d+) minflt=\d+ mhz=(-?\d+)/(-?\d+) ')
OP81 = lambda name: re.compile(r' %s (\d+):(\d+)\+(\d+)' % name)
MM81, GLU81 = OP81('MUL_MAT'), OP81('GLU')
KVL81 = re.compile(r'c3-kvlock run=(\S+) rows=(\d+) bytes=(\d+) calls=(\d+) fails=(\d+) rc=(-?\d+) errno=(\d+) unlock_rc=(-?\d+) '
                   r'unlock_errno=(\d+) lock_us=(\d+) unlock_us=(\d+)')
OPS81 = ('gate', 'up', 'down', 'head', 'fa', 'other', 'mmrest', 'us')


def toks81(row):
    """per-token dicts from 0015 / 0018 / 0022's profile lines: us, head, majflt, mhz4, ops (c+w, thread 0), markers"""
    out = []
    for l in row.get('prof') or []:
        t, f, k = TOK81.search(l), FFN.search(l), MK81.search(l)
        if not (t and f and k):
            continue
        mm, gl = MM81.search(l), GLU81.search(l)
        v = [int(x) for x in f.groups()]
        d = {'tok': int(t.group(1)), 'us': int(t.group(2)), 'head': int(t.group(3)), 'majflt': int(t.group(4)),
             'mhz4': int(t.group(5)), 'mhz7': int(t.group(6)), 'gate': v[1] + v[2], 'up': v[4] + v[5], 'down': v[7] + v[8],
             'q4ns': int(k.group(1)), 'h1': int(k.group(2)), 'kv1': int(k.group(3)), 'fa': int(k.group(4)) + int(k.group(5)),
             'mm': int(mm.group(2)) + int(mm.group(3)) if mm else 0, 'glu': int(gl.group(2)) + int(gl.group(3)) if gl else 0}
        d['other'] = d['us'] - d['mm'] - d['glu'] - d['fa']
        d['mmrest'] = d['mm'] - d['gate'] - d['up'] - d['down'] - d['head']
        out.append(d)
    return out


def marks81(row, arm):
    """True when every per-token line shows the arm's kernels: q4ns=1 both; base h1=0 kv1=0; m17 h1=1 kv1>0"""
    t = toks81(row)
    want = (lambda d: d['h1'] == 1 and d['kv1'] > 0) if arm == 'm17' else (lambda d: d['h1'] == 0 and d['kv1'] == 0)
    return bool(t) and all(d['q4ns'] == 1 and want(d) for d in t)


def r81report(rep, share_max=0.15):
    """R81: base (no-sub) against m17. Voids as R80: power saving on, charger, error or no decode (killed), file sha at end (model),
    and a run whose markers do not match its arm (q4ns / h1 / kv1 in its per-token lines)."""
    L = ['', '## R81: base (no-sub) against m17 (+ 0019 H1, 0020 K1, 0021 KV1) (choice A; valid runs; every number *device*, ratios '
             'arithmetic)']
    runs = rep.get('runs', [])
    for m, d in (rep.get('models') or {}).items():
        if d.get('sha256_end') != d.get('expected_sha256'):
            L.append('%s: VOID (file sha256 at end differs)' % m)
            continue
        seq = [r for r in runs if r.get('model') == m and r.get('arm') in ('base', 'm17')]
        bad = [r.get('pos') for r in seq if valid(r) and r.get('decode_tps') and not marks81(r, r['arm'])]
        ok = lambda r: valid(r) and r.get('decode_tps') and marks81(r, r['arm'])
        quads, qt, qs = 0, [], []
        for i in range(0, len(seq) - 3, 4):
            g = [r for r in seq[i:i + 4] if ok(r)]
            b_ = [r['decode_tps'] for r in g if r['arm'] == 'base']
            n_ = [r['decode_tps'] for r in g if r['arm'] == 'm17']
            if len(g) == 4:
                quads += 1
            if b_ and n_:
                qs.append(statistics.mean(n_) / statistics.mean(b_))
                qt.append(statistics.mean(1 / x for x in n_) / statistics.mean(1 / x for x in b_))
        arm = {a: [r for r in seq if ok(r) and r['arm'] == a] for a in ('base', 'm17')}
        tps = {a: [r['decode_tps'] for r in arm[a]] for a in arm}
        L.append('%s: valid base %d, m17 %d, complete quads %d%s; median decode base %s, m17 %s tok/s; marker mismatch (void) in runs %s' % (
            m, len(tps['base']), len(tps['m17']), quads, ' (fewer than 2: NOT MEASURED)' if quads < 2 else '',
            f3(med(tps['base'])), f3(med(tps['m17'])), bad or 'none'))
        L.append('  quad ratios m17 / base, decode time per token: %s -> median %s (line: 0.95); tok/s: %s -> median %s' % (
            ', '.join(f3(x) for x in qt), f3(med(qt)), ', '.join(f3(x) for x in qs), f3(med(qs))))
        # per-op ratios per A78 clock state (per-token mhz=), decode tokens 2..32 of the valid runs, ratio of per-token medians
        tk = {a: [x for r in arm[a] for x in toks81(r) if x['tok'] >= 2] for a in arm}
        clocks = sorted({x['mhz4'] for a in tk for x in tk[a]})
        share = {a: {c: (sum(1 for x in tk[a] if x['mhz4'] == c) / len(tk[a]) if tk[a] else 0.0) for c in clocks} for a in tk}
        flag = [c for c in clocks if abs(share['base'][c] - share['m17'][c]) > share_max]
        L.append('  A78 clock share of decode tokens 2-32 (MHz: base / m17): %s%s' % (
            ', '.join('%d: %.2f / %.2f' % (c, share['base'][c], share['m17'][c]) for c in clocks) or '-',
            ('; FLAG: arms differ by more than %.2f at %s (read the per-clock rows, not the pooled one)' % (
                share_max, ', '.join(str(c) for c in flag))) if flag else ''))
        rows = []
        for c in clocks + [None]:
            b_ = [x for x in tk['base'] if c is None or x['mhz4'] == c]
            n_ = [x for x in tk['m17'] if c is None or x['mhz4'] == c]
            if not b_ or not n_:
                rows.append(('pooled' if c is None else c, len(b_), len(n_)) + ('-',) * len(OPS81) + ('-',))
                continue
            rt = []
            for k in OPS81:
                bm, nm = med([x[k] for x in b_]), med([x[k] for x in n_])
                rt.append(f3(nm / bm) if bm else '-')
            rows.append(('pooled' if c is None else c, len(b_), len(n_)) + tuple(rt) +
                        ('%s / %s' % (f3(med([x['us'] for x in b_]) / 1e3, 1), f3(med([x['us'] for x in n_]) / 1e3, 1)),))
        table(L, ['A78 MHz', 'tokens base', 'tokens m17'] + ['%s m17/base' % k for k in OPS81[:-1]] + ['token m17/base',
                                                                                                    'token ms base / m17'], rows)
        for a in arm:
            if tk[a]:
                L.append('  %s per-op us/token (median over tokens, all clocks): %s' % (
                    a, ', '.join('%s %s' % (k, f3(med([x[k] for x in tk[a]]), 0)) for k in OPS81)))
        # token 1 (the first decode graph): graph time and major faults, K1's target
        t1 = {a: [next((x for x in toks81(r) if x['tok'] == 1), None) for r in arm[a]] for a in arm}
        L.append('  token 1 (first decode graph), median base / m17: graph %s / %s ms, majflt %s / %s; per run (pos:arm:ms:majflt): %s' % (
            f3(med([x['us'] / 1e3 for x in t1['base'] if x]), 1), f3(med([x['us'] / 1e3 for x in t1['m17'] if x]), 1),
            f3(med([x['majflt'] for x in t1['base'] if x]), 0), f3(med([x['majflt'] for x in t1['m17'] if x]), 0),
            ' '.join('%s:%s:%s:%s' % (r.get('pos'), 'M' if r['arm'] == 'm17' else 'B', f3(x['us'] / 1e3, 1) if x else '-',
                                      x['majflt'] if x else '-') for r in seq for x in [next((y for y in toks81(r) if y['tok'] == 1), None)])))
        tt = {a: med([r.get('ttft_ms') for r in arm[a]]) for a in arm}
        L.append('  TTFT median base %s ms, m17 %s ms; m17 / base %s' % (
            f3(tt['base'], 0), f3(tt['m17'], 0), f3(tt['m17'] / tt['base'] if tt['base'] and tt['m17'] else None)))
        # K1: one c3-kvlock line per locked run, filed to its run by run=
        kl, miss, extra = [], [], []
        for r in seq:
            ls = [KVL81.search(l) for l in r.get('c2', [])]
            ls = [x for x in ls if x]
            if r['arm'] == 'm17' and not ls and not r.get('error'):
                miss.append(r.get('pos'))
            if r['arm'] == 'base' and ls:
                extra.append(r.get('pos'))
            for x in ls:
                kl.append('%s:%s rows=%s bytes=%s fails=%s errno=%s unlock_rc=%s lock_us=%s' % (
                    r.get('pos'), 'M' if r['arm'] == 'm17' else 'B', x.group(2), x.group(3), x.group(5), x.group(7), x.group(8),
                    x.group(10)))
        L.append('  K1 lock lines (pos:arm): %s; m17 runs without a line %s; base runs with a line %s' % (
            '; '.join(kl) or 'none', miss or 'none', extra or 'none'))
        caps = []
        for r in seq:
            c = [x for x in (r.get('clk_1hz') or []) if isinstance(x[5], int) and x[5] > 0]
            dw = [x[5] for x in c if r.get('ttft_ms') is not None and x[0] >= r['ttft_ms']]
            caps.append('%s:%s:%s/%s%s' % (r.get('pos'), 'M' if r['arm'] == 'm17' else 'B', min(x[5] for x in c) if c else '-',
                                           min(dw) if dw else '-', '' if ok(r) else '(void)'))
        L.append('  A78 cap clk_1hz[5] per run (pos:arm:min over run/min over decode window, MHz): %s' % ' '.join(caps))
        done = [r for r in seq if not r.get('error') and r.get('decode_tps')]
        tx = {a: {r.get('text') for r in done if r['arm'] == a} for a in arm}
        ids = {a: {json.dumps(r.get('text_ids')) for r in done if r['arm'] == a} for a in arm}
        same = bool(tx['base']) and tx['m17'] == tx['base'] and ids['m17'] == ids['base']
        L.append('  identity (every completed run): base %d distinct texts, m17 %d; m17 text and text_ids equal base\'s: %s' % (
            len(tx['base']), len(tx['m17']), 'yes' if same else 'NO'))
        mk = {a: {k: sorted({x[k] for r in arm[a] for x in toks81(r)}) for k in ('q4ns', 'h1', 'kv1')} for a in arm}
        L.append('  markers in the valid runs\' per-token lines: base q4ns %s h1 %s kv1 %s; m17 q4ns %s h1 %s kv1 %s (expected 1 0 0; 1 1 >0)' % (
            mk['base']['q4ns'], mk['base']['h1'], mk['base']['kv1'], mk['m17']['q4ns'], mk['m17']['h1'], mk['m17']['kv1']))
    return '\n'.join(L)

OPS86 = ('gate', 'up', 'down', 'head', 'mmrest', 'fa', 'other', 'us')


def r86report(rep, share_max=0.15):
    """R86 part 2: nosub against b1s. Voids as R81: power saving on, charger, error or no decode (killed), file sha at end (model), and
    a run whose per-token lines do not all carry its arm's marker (q4ns=1 nosub, q4ns=2 b1s). D = median of the quad ratios of decode
    time per token, b1s / nosub; fewer than 2 complete quads: not measured. Clock-matched op ratios are reported beside D."""
    L = ['', '## R86: nosub against b1s (+ c3 0035) (choice A; valid runs; every number *device*, ratios arithmetic)']
    runs = rep.get('runs', [])
    want = {'nosub': 1, 'b1s': 2}
    marks = lambda r: bool(toks81(r)) and all(x['q4ns'] == want[r['arm']] for x in toks81(r))
    for m, d in (rep.get('models') or {}).items():
        if d.get('sha256_end') != d.get('expected_sha256'):
            L.append('%s: VOID (file sha256 at end differs)' % m)
            continue
        seq = [r for r in runs if r.get('model') == m and r.get('arm') in want]
        bad = [r.get('pos') for r in seq if valid(r) and r.get('decode_tps') and not marks(r)]
        ok = lambda r: valid(r) and r.get('decode_tps') and marks(r)
        quads, qt = 0, []
        for i in range(0, len(seq) - 3, 4):
            g = [r for r in seq[i:i + 4] if ok(r)]
            a_ = [r['decode_tps'] for r in g if r['arm'] == 'nosub']
            b_ = [r['decode_tps'] for r in g if r['arm'] == 'b1s']
            if len(g) == 4:
                quads += 1
                qt.append(statistics.mean(1 / x for x in b_) / statistics.mean(1 / x for x in a_))
        arm = {a: [r for r in seq if ok(r) and r['arm'] == a] for a in want}
        tps = {a: [r['decode_tps'] for r in arm[a]] for a in arm}
        L.append('%s: valid nosub %d, b1s %d, complete quads %d%s; median decode nosub %s, b1s %s tok/s; marker mismatch (void) in runs %s' % (
            m, len(tps['nosub']), len(tps['b1s']), quads, ' (fewer than 2: NOT MEASURED)' if quads < 2 else '',
            f3(med(tps['nosub'])), f3(med(tps['b1s'])), bad or 'none'))
        L.append('  D: quad ratios b1s / nosub, decode time per token (complete quads): %s -> median %s%s' % (
            ', '.join(f3(x) for x in qt), f3(med(qt)) if quads >= 2 else '-', '' if quads >= 2 else ' (not measured)'))
        tk = {a: [x for r in arm[a] for x in toks81(r) if x['tok'] >= 2] for a in arm}
        for key, name in (('mhz4', 'A78'), ('mhz7', 'X1')):
            clocks = sorted({x[key] for a in tk for x in tk[a]})
            share = {a: {c: (sum(1 for x in tk[a] if x[key] == c) / len(tk[a]) if tk[a] else 0.0) for c in clocks} for a in tk}
            flag = [c for c in clocks if abs(share['nosub'][c] - share['b1s'][c]) > share_max]
            L.append('  %s clock share of decode tokens 2-32 (MHz: nosub / b1s): %s%s' % (name,
                ', '.join('%d: %.2f / %.2f' % (c, share['nosub'][c], share['b1s'][c]) for c in clocks) or '-',
                ('; FLAG: arms differ by more than %.2f at %s (read the per-clock rows, not the pooled one)' % (
                    share_max, ', '.join(str(c) for c in flag))) if flag else ''))
            rows = []
            for c in clocks + [None]:
                a_ = [x for x in tk['nosub'] if c is None or x[key] == c]
                b_ = [x for x in tk['b1s'] if c is None or x[key] == c]
                if not a_ or not b_:
                    rows.append(('pooled' if c is None else c, len(a_), len(b_)) + ('-',) * len(OPS86) + ('-',))
                    continue
                rt = []
                for k in OPS86:
                    am, bm = med([x[k] for x in a_]), med([x[k] for x in b_])
                    rt.append(f3(bm / am) if am else '-')
                rows.append(('pooled' if c is None else c, len(a_), len(b_)) + tuple(rt) +
                            ('%s / %s' % (f3(med([x['us'] for x in a_]) / 1e3, 1), f3(med([x['us'] for x in b_]) / 1e3, 1)),))
            table(L, ['%s MHz' % name, 'tokens nosub', 'tokens b1s'] + ['%s b1s/nosub' % k for k in OPS86[:-1]] + ['token b1s/nosub',
                                                                                                       'token ms nosub / b1s'], rows)
        for a in arm:
            if tk[a]:
                L.append('  %s per-op us/token (median over tokens, all clocks): %s' % (
                    a, ', '.join('%s %s' % (k, f3(med([x[k] for x in tk[a]]), 0)) for k in OPS86)))
        tt = {a: med([r.get('ttft_ms') for r in arm[a]]) for a in arm}
        L.append('  TTFT median nosub %s ms, b1s %s ms; b1s / nosub %s' % (
            f3(tt['nosub'], 0), f3(tt['b1s'], 0), f3(tt['b1s'] / tt['nosub'] if tt['nosub'] and tt['b1s'] else None)))
        caps = []
        for r in seq:
            c = [x for x in (r.get('clk_1hz') or []) if len(x) > 6 and isinstance(x[5], int) and x[5] > 0]
            caps.append('%s:%s:%s/%s%s' % (r.get('pos'), 'B' if r['arm'] == 'b1s' else 'N', min(x[5] for x in c) if c else '-',
                                           min(x[6] for x in c) if c else '-', '' if ok(r) else '(void)'))
        L.append('  caps per run, min over the run (pos:arm:A78 clk_1hz[5]/X1 clk_1hz[6], MHz): %s' % ' '.join(caps))
        done = [r for r in seq if not r.get('error') and r.get('decode_tps')]
        tx = {a: {r.get('text') for r in done if r['arm'] == a} for a in arm}
        ids = {a: {json.dumps(r.get('text_ids')) for r in done if r['arm'] == a} for a in arm}
        same = bool(tx['nosub']) and tx['b1s'] == tx['nosub'] and ids['b1s'] == ids['nosub']
        L.append('  tokens (every completed run): nosub %d distinct texts, b1s %d; b1s text and text_ids equal nosub\'s: %s' % (
            len(tx['nosub']), len(tx['b1s']), 'yes' if same else 'NO'))
        mk = {a: sorted({x['q4ns'] for r in seq if r['arm'] == a for x in toks81(r)}) for a in want}
        L.append('  q4ns markers in the per-token lines (all runs): nosub %s, b1s %s (expected [1] and [2])' % (mk['nosub'], mk['b1s']))
    return '\n'.join(L)


def r86selftest(run, l81):
    rep = {'kind': 'c3_decode_r86', 'models': {'yi15-6b': {'expected_sha256': 'a', 'sha256_end': 'a'},
                                               'llama2-7b': {'expected_sha256': 'b', 'sha256_end': 'x'}}}
    rs = [run(1, 'yi15-6b', 'warmup', 5.0)]
    for i, a in enumerate('NBBNBNNBNBBN'):
        b = a == 'B'
        r = run(i + 2, 'yi15-6b', 'on', 5.5 if b else 5.0, text='Same.')
        r.update({'arm': 'b1s' if b else 'nosub', 'ttft_ms': 8800.0 if b else 9000.0, 'text_ids': [1, 2]})
        r['clk_1hz'] = [[0, 1, 2419, 2841, 4, 1785, 2841], [9500, 1, 1555, 2419, 4, 1555, 2419]]
        mz = 1555 if i < 8 else 1881
        r['prof'] = [l.replace('q4ns=1', 'q4ns=2' if b else 'q4ns=1').replace('mhz=%d/1785' % mz, 'mhz=%d/%d' % (mz, 2419 if b and i == 1 else 2841))
                     for l in [l81(t, 18000 if b else 20000, mz, 900 if b else 1000, 0, 0, 300) for t in (1, 2, 3)]]
        rs.append(r)
    rs[9]['prof'][1] = rs[9]['prof'][1].replace('q4ns=1', 'q4ns=2')   # pos 10 (nosub): marker mismatch -> void
    rep['runs'] = rs
    r = r86report(rep)
    for want in ('yi15-6b: valid nosub 5, b1s 6, complete quads 2; median decode nosub 5.000, b1s 5.500 tok/s; marker mismatch (void) in runs [10]',
                 'D: quad ratios b1s / nosub, decode time per token (complete quads): 0.909, 0.909 -> median 0.909',
                 'A78 clock share of decode tokens 2-32 (MHz: nosub / b1s): 1555: 0.80 / 0.67, 1881: 0.20 / 0.33',
                 '| 1555 | 8 | 8 | 0.900 | 1.000 | 1.000 | 1.000 |', 'X1 clock share of decode tokens 2-32 (MHz: nosub / b1s): 2419: 0.00 / 0.17',
                 'TTFT median nosub 9000 ms, b1s 8800 ms; b1s / nosub 0.978',
                 'caps per run, min over the run (pos:arm:A78 clk_1hz[5]/X1 clk_1hz[6], MHz): 2:N:1555/2419 3:B:1555/2419', '10:N:1555/2419(void)',
                 "b1s text and text_ids equal nosub's: yes", 'q4ns markers in the per-token lines (all runs): nosub [1, 2], b1s [2]',
                 'llama2-7b: VOID (file sha256 at end differs)'):
        assert want in r, (want, r)
    rs[3]['text_ids'] = [1, 3]
    assert "b1s text and text_ids equal nosub's: NO" in r86report(rep)
    for x in rs[6:]:
        x['power'] = {'powerSave': True}
    assert 'complete quads 1 (fewer than 2: NOT MEASURED)' in r86report(rep) and '-> median - (not measured)' in r86report(rep)
    print('selftest r86 ok')


TRIP = re.compile(r'ud trip blk=t1 pos=(\d+) cores=(\S+) kern=k1 subj=(\S+) .* st1_ms=(\S+) lever_ms=(\S+) st2_ms=(\S+) stock_diff=(\S+) t_vs_stock=(\S+)')


def t1report(rep):
    L = ['# R79 T1 probe: kit %s, app %s, started %s; power %s; charger at start %s' % (
        rep.get('kit'), rep.get('app'), rep.get('started'), rep.get('label'), rep.get('plugged_start'))]
    for b in rep.get('blocks', []):
        if b.get('block') != 't1':
            continue
        lines = b.get('lines') or []
        L.append('block t1: gate timeout %s, ms %s%s' % ((b.get('gate') or {}).get('timeout'), b.get('ms'),
                                                         ', HANG' if b.get('hang') else ', error %s' % b['error'] if b.get('error') else ''))
        for l in lines:
            if ' ud identity ' in l or ' ud skip ' in l or ' ud error' in l:
                L.append('  ' + l.split('c3-probe: ', 1)[-1])
        arms = {}
        for l in lines:
            m = re.search(r'ud arm blk=t1 pos=(\d+) .* kern=(\S+) ', l)
            if m:
                arms[int(m.group(1))] = l
        rows, by = [], {}
        for l in lines:
            m = TRIP.search(l)
            if not m:
                continue
            pos, cores, subj = int(m.group(1)), m.group(2), m.group(3)
            t = float(m.group(8))
            a = arms.get(pos, '')
            rt = re.search(r' rate=(\S+)', a)
            rv = [float(x.split(':')[1]) for x in rt.group(1).split(',')] if rt else []
            off = re.search(r' thr=(\S+)', a)
            noff = sum(1 for x in off.group(1).split(',') if not x.split(':')[4].startswith('0/')) if off else '-'
            ramp = re.search(r' ramp_ok=(\d)', a)
            rows.append((pos, cores, subj, m.group(4), m.group(5), m.group(6), m.group(7), f3(t),
                         f3(min(rv) / max(rv)) if rv and max(rv) > 0 else '-', noff, ramp.group(1) if ramp else '-'))
            by.setdefault(cores, []).append(t)
        table(L, ['pos', 'cores', 'subj', 'plain1 ms', 'K1 ms', 'plain2 ms', 'plain diff', 'K1 / plain (T1)',
                  'K1 rate min / max', 'threads off-core', 'ramp_ok'], rows)
        for c, v in by.items():
            L.append('T1 on %s: K1 / plain median %s over %d trips (min %s, max %s); R3 cost ratio per kept weight = this / 0.5 = %s' % (
                c, f3(med(v)), len(v), f3(min(v)), f3(max(v)), f3(med(v) / 0.5)))
    return '\n'.join(L)


def selftest():
    def run(pos, model, phase, tps, pool_hist7='c7=40', cap7=2841, niv=3, text='The ocean is salty.'):
        return {'pos': pos, 'id': '%s_off_%s' % (model, phase), 'model': model, 'phase': phase, 'decode_tps': tps,
                'prompt_tokens': 156, 'ttft_ms': 9000.0, 'wait_end': 'gate', 'gate_timeout': False, 'heat': 0.6,
                'majflt': 10, 'wait_lost_mb': 0, 'res_after': {'total_mb': 3479}, 'text': text, 'power': {'powerSave': False},
                'load_rule': {'can_copy_weights': False, 'use_extra_buffers': False} if pos == 1 else None,
                'load_lines': ['load_tensors:   CPU_Mapped model buffer size =  3318.00 MiB'] if pos == 1 else None,
                'clk_1hz': [[0, 1804, 2419, 2841, 1804, 2419, 2841], [1000, 1804, 2419, cap7, 1804, 2419, cap7]],
                'tok': [['A', 1, 150000, 9000, 0, 0, 0, 2419, 2841]] if phase == 'prof' else [], 'tok_format': 'c1',
                'c2': ['c2-pool run=x pool=1 mask=0x10,0x20,0x40,0x80 threads=4 graphs=1/32 pool_graphs=1/32 w0=1:0x10:s1:e0:c4=33 '
                       'w1=2:0x20:s1:e0:c5=33 w2=3:0x40:s1:e0:c6=33 w3=4:0x80:s1:e0:%s' % pool_hist7,
                       'c2-sched run=x phase=decode n=32 w0=900:10:5:1 w1=900:10:5:1 w2=900:10:5:1 w3=900:10:5:%d' % niv]}
    rep = {'kit': 'r39', 'app': '1.39.0+39', 'started': 't0', 'finished': 't1', 'stopped_early': False,
           'session_power': 'power-save off', 'session_label': 'deep-sleeping list on',
           'storage': {'used': 'internal', 'exec_factor': 'live'},
           'r73': {'clk': {'cpuinfo_max_mhz': {'0': 1804, '4': 2419, '7': 2841}}},
           'models': {'yi15-6b': {'bytes': 3479326848, 'expected_sha256': '702c', 'sha256_end': '702c'}},
           'templates': {'yi15-6b': {'rendered_tokens': 156}},
           'runs': [run(1, 'yi15-6b', 'warmup', 5.0), run(2, 'yi15-6b', 'on', 6.0), run(3, 'yi15-6b', 'on', 5.0, 'c1=30,c7=10'),
                    run(4, 'yi15-6b', 'on', 7.0, cap7=1555), run(5, 'yi15-6b', 'on', 6.5, niv=80, text='Other.'),
                    run(6, 'yi15-6b', 'prof', 5.5)]}
    r = report(rep)
    assert '| yi15-6b | 3479326848 | 702c | yes | False | False | CPU_Mapped | 156 |' in r, r
    assert '| 2 | yi15-6b_off_on | on | 6.000 | 156 | 9000 | gate | False | 0.600 | 10 | 0 | 3479 | 2841 | 4:C,5:C,6:C,7:C |  |' in r, r
    assert '7:M |' in r and '7:U |' in r and '7:P |' in r, r
    assert ('yi15-6b: scored 4, median decode 6.250 tok/s (min 5.000, max 7.000); all-C subset 1 runs, median 6.000; runs with '
            'an off-core worker 1; distinct reply texts 2; prompt tokens [156]; gate timeouts 0') in r, r
    assert 'profiled yi15-6b_off_prof: 1 tokens, median us/token 150000, head 9000, rest 141000, min mhz4/mhz7 2419/2841' in r, r
    assert 'void echoes: charger in runs none; power saving on in runs none' in r, r
    print('selftest r73 ok')
    # r42 (R73b): rest rows, a charger void, Bonnie's flag recorded only
    rep['kind'], rep['kit'], rep['mem_start'] = 'c3_decode_r73b', 'r42', 'avail=2874MB'
    rs = rep['runs']
    for r in rs[1:]:
        r.update({'wait_end': 'rest', 'rest_s': 60, 'proc_count': {'pids': 1},
                  'rest_samples': [[0, 0.95, 2419, 2841, 30.0, False], [60000, 0.88, 2419, 1555, 31.5, False]],
                  'gate_bonnie': {'valid': r['pos'] != 3, 'min_headroom': 0.88, 'charger_out': True},
                  'recover': {'arm': 'chunk+tpass', 'want_mb': 3330, 'before_mb': 3000, 'after_chunk_mb': 3100, 'chunk_ms': 900,
                              'tpass_ms': 2500, 'after_mb': 3320, 'start_share': 0.997},
                  'wait_lost_mb': 330})
        r['c2'] = r['c2'] + ['c2-io-blk run=x inblock=0/1000/3000', 'c2-touch run=x pass=1', 'c2-touch run=x pass=2']
    rs[4]['plugged_run'] = True
    r = report(rep)
    assert 'yi15-6b valid: 3 runs, median 6.000 tok/s, spread (max / min - 1) 0.400; C-only 1 runs, median 6.000 (fewer than 3: not reported); Bonnie rest flag false in 1' in r, r
    assert '| 2 | yi15-6b_off_on | True | 0.88 | True | 330 | 10 | 1 | 100/900 | 220/2500 | 0.997 | 2 | 1555 | 31.5 | 6.000 |' in r, r
    assert 'r73b (amendment 2): mem at start avail=2874MB; process count at run start (pids visible) [1]' in r, r
    print('selftest r42 ok')
    # r43 (R79): arms, quads, ffn split, E-T29, texts
    rep['kind'] = 'c3_decode_r79'
    def ff(g, d, ud, sel):
        return 'cpu-prof ab=A tok=1 us/token=1 head=0 router=0 majflt=0 minflt=0 mhz=1/1 nodes=1 barriers=1 kern=0 fuse=0 chunk2=0 | MUL_MAT 1:1+1 | ffn gate 32:%d+0 up 32:1000+0 down 32:%d+0 ud 32:%d+0 r1sel=%d' % (g, d, ud, sel)
    rs = [run(1, 'yi15-6b', 'warmup', 5.0)]
    for i, (a, t) in enumerate(zip('SRRSRSSR', (5.0, 5.5, 5.6, 5.1, 5.4, 4.9, 5.0, 5.5))):
        r = run(i + 2, 'yi15-6b', 'on', t, text='A.' if a == 'S' else 'B.')
        r['arm'] = 'stock' if a == 'S' else 'r1'
        r['prof'] = [ff(1000, 2000, 0, 0)] * 3 if a == 'S' else [ff(700, 2000, 60, 30)] * 3
        rs.append(r)
    rep['runs'] = rs
    r = r79report(rep)
    assert 'yi15-6b: valid stock 4, R1 4; median decode stock 5.000, R1 5.500 tok/s; R1 / stock 1.100' in r, r
    assert 'quad ratios R1 / stock (mean of the valid runs of each quad of four): 1.099, 1.101' in r, r
    assert 'stock per-op us/token (median of run medians, 4 runs): gate 1000, up 1000, down 2000, ud 0, r1sel 0' in r, r
    assert 'E-T29: R1 gate / stock gate 0.700 (kill line: above 0.85 -> not killed); (R1 gate + ud) / stock gate 0.760; down R1 / stock 1.000' in r, r
    assert 'reply texts: stock 1 distinct, R1 1 distinct; R1 text equal to a stock text: no' in r, r
    print('selftest r43 ok')
    pr = {'kit': 'r43', 'app': '1.43.0+43', 'started': 't0', 'label': 'power-save off', 'plugged_start': False, 'blocks': [
        {'block': 't1', 'ms': 30000, 'gate': {'timeout': False}, 'lines': [
            'c3-probe: ud identity blk=t1 rows=256 k_in=11008 k1_real=12/12',
            'c3-probe: ud arm blk=t1 pos=1 t_ms=1 cores=4,5,6,7 threads=4 kern=k1 subj=yi15-6b rows=4096 thr=4:0.998:6:0:0/156@-1,5:0.995:8:0:0/156@-1,6:0.997:3:0:0/156@-1,7:0.997:3:0:3/156@1 ramp_s=0.3 ramp_ok=1 max_mhz=x rate=4:100.0,5:100.0,6:100.0,7:50.0',
            'c3-probe: ud trip blk=t1 pos=1 cores=4,5,6,7 kern=k1 subj=yi15-6b rows=4096 k_in=11008 d=0.5000 st1_ms=1.0 lever_ms=0.8 st2_ms=1.0 stock_diff=0.0 t_vs_stock=0.8000 k=1.6000']}]}
    r = t1report(pr)
    assert '| 1 | 4,5,6,7 | yi15-6b | 1.0 | 0.8 | 1.0 | 0.0 | 0.800 | 0.500 | 1 | 1 |' in r, r
    assert 'T1 on 4,5,6,7: K1 / plain median 0.800 over 1 trips (min 0.800, max 0.800); R3 cost ratio per kept weight = this / 0.5 = 1.600' in r, r
    print('selftest t1 ok')
    # r44 (R80): stock / no-sub quads, op and TTFT ratios, caps, identity, q4ns, voids
    rep = {'kind': 'c3_decode_r80', 'models': {'yi15-6b': {'expected_sha256': 'a', 'sha256_end': 'a'},
                                               'llama2-7b': {'expected_sha256': 'b', 'sha256_end': 'x'}}}
    def ns(g, ns_):
        return ff(g, 2000, 0, 0) + ' q4ns=%d' % ns_
    rs = [run(1, 'yi15-6b', 'warmup', 5.0)]
    for i, (a, t) in enumerate(zip('SNNSNSSN', (5.0, 6.0, 6.0, 5.0, 5.0, 4.0, 4.0, 5.0))):
        r = run(i + 2, 'yi15-6b', 'on', t, cap7=1555 if i else 1785, text='Same.')
        r.update({'arm': 'stock' if a == 'S' else 'nosub', 'ttft_ms': 9000.0 if a == 'S' else 8100.0, 'text_ids': [1, 2]})
        r['prof'] = [ns(1000, 0)] * 3 if a == 'S' else [ns(800, 1)] * 3
        rs.append(r)
    rs[-1]['power'] = {'powerSave': True}
    rep['runs'] = rs
    r = r80report(rep)
    assert 'yi15-6b: valid stock 4, no-sub 3, complete quads 1 (fewer than 2: NOT MEASURED); median decode stock 4.500, no-sub 6.000 tok/s' in r, r
    assert 'quad ratios no-sub / stock, decode time per token: 0.833, 0.800 -> median 0.817 (kill line: above 0.95); tok/s: 1.200, 1.250 -> median 1.225' in r, r
    assert 'op ratios no-sub / stock: gate 0.800, up 1.000, down 1.000' in r, r
    assert 'TTFT median stock 9000 ms, no-sub 8100 ms; no-sub / stock 0.900' in r, r
    assert 'min A78 cap per run (pos:arm:MHz): 2:S:1785 3:N:1555' in r and '9:N:1555(void)' in r, r
    assert "no-sub text and text_ids equal stock's: yes" in r, r
    assert 'q4ns marker in the per-token lines: stock 0, no-sub 1 (expected 0 and 1)' in r, r
    assert 'llama2-7b: VOID (file sha256 at end differs)' in r, r
    rs[2]['text_ids'] = [1, 3]
    assert "no-sub text and text_ids equal stock's: NO" in r80report(rep)
    print('selftest r80 ok')
    # r45 (R81): base / m17 quads, per-clock op ratios and shares, token 1, K1 lines, markers, identity, voids
    def l81(tok, us, mhz, g, h1, kv1, fa, majflt=0):
        return ('cpu-prof ab=A tok=%d us/token=%d head=%d router=0 majflt=%d minflt=0 mhz=%d/1785 nodes=1 barriers=1 kern=0 fuse=0 '
                'chunk2=0 | MUL_MAT 353:%d+0 GLU 32:1000+0 | ffn gate 32:%d+0 up 32:1000+0 down 32:2000+0 ud 0:0+0 r1sel=0 q4ns=1 '
                'h1=%d kv1=%d fa=%d+0' % (tok, us, 900 if h1 else 1000, majflt, mhz, g + 1000 + 2000 + (900 if h1 else 1000) + 5000,
                                           g, h1, kv1, fa))
    rep = {'kind': 'c3_decode_r81', 'models': {'yi15-6b': {'expected_sha256': 'a', 'sha256_end': 'a'}}}
    rs = [run(1, 'yi15-6b', 'warmup', 5.0)]
    for i, a in enumerate('BMMBMBBM'):
        r = run(i + 2, 'yi15-6b', 'on', 5.0 if a == 'B' else 5.5, text='Same.')
        mz = 1555 if i < 6 else 1881
        m17 = a == 'M'
        r.update({'arm': 'm17' if m17 else 'base', 'ttft_ms': 9000.0 if not m17 else 8550.0, 'text_ids': [1, 2]})
        r['clk_1hz'] = [[0, 1, 2, 3, 4, 1785, 5], [9500, 1, 2, 3, 4, 1555, 5]]
        r['prof'] = [l81(1, 300000 if not m17 else 200000, mz, 1000, int(m17), 32 * m17, 300, 2000 if not m17 else 100)] + \
                    [l81(t, 20000 if not m17 else 19000, mz, 1000, int(m17), 32 * m17, 300 if not m17 else 150) for t in (2, 3)]
        if m17:
            r['c2'] = r['c2'] + ['c3-kvlock run=yi15-6b_r81_m17.%d rows=190 bytes=17825792 calls=64 fails=0 rc=0 errno=0 unlock_rc=0 '
                                 'unlock_errno=0 lock_us=800 unlock_us=40' % i]
        rs.append(r)
    rs[-2]['prof'][1] = rs[-2]['prof'][1].replace('q4ns=1', 'q4ns=0')   # pos 8 (base): marker mismatch -> void
    rep['runs'] = rs
    r = r81report(rep)
    assert 'yi15-6b: valid base 3, m17 4, complete quads 1 (fewer than 2: NOT MEASURED); median decode base 5.000, m17 5.500 tok/s; marker mismatch (void) in runs [8]' in r, r
    assert 'quad ratios m17 / base, decode time per token: 0.909, 0.909 -> median 0.909 (line: 0.95); tok/s: 1.100, 1.100 -> median 1.100' in r, r
    assert 'A78 clock share of decode tokens 2-32 (MHz: base / m17): 1555: 1.00 / 0.75, 1881: 0.00 / 0.25; FLAG: arms differ by more than 0.15 at 1555, 1881' in r, r
    assert '| 1555 | 6 | 6 | 1.000 | 1.000 | 1.000 | 0.900 | 0.500 | 0.914 | 1.000 | 0.950 | 20.0 / 19.0 |' in r, r
    assert '| 1881 | 0 | 2 | - |' in r, r
    assert 'token 1 (first decode graph), median base / m17: graph 300.0 / 200.0 ms, majflt 2000 / 100' in r, r
    assert '2:B:300.0:2000 3:M:200.0:100' in r, r
    assert 'TTFT median base 9000 ms, m17 8550 ms; m17 / base 0.950' in r, r
    assert '3:M rows=190 bytes=17825792 fails=0 errno=0 unlock_rc=0 lock_us=800' in r and 'm17 runs without a line none; base runs with a line none' in r, r
    assert 'A78 cap clk_1hz[5] per run (pos:arm:min over run/min over decode window, MHz): 2:B:1555/1555' in r and '8:B:1555/1555(void)' in r, r
    assert "m17 text and text_ids equal base's: yes" in r, r
    assert 'base q4ns [1] h1 [0] kv1 [0]; m17 q4ns [1] h1 [1] kv1 [32]' in r, r
    rep['models']['yi15-6b']['sha256_end'] = 'x'
    assert 'yi15-6b: VOID (file sha256 at end differs)' in r81report(rep)
    print('selftest r81 ok')
    r86selftest(run, l81)


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        rep = json.load(open(sys.argv[1]))
        if rep.get('kind') == 'c3_probe':
            print(t1report(rep))
        else:
            k = rep.get('kind')
            print(report(rep) + (r79report(rep) if k == 'c3_decode_r79' else r80report(rep) if k == 'c3_decode_r80'
                                 else r81report(rep) if k == 'c3_decode_r81' else r86report(rep) if k == 'c3_decode_r86' else ''))
