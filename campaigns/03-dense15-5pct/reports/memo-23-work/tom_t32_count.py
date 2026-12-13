# T32 (memo-23 B16): operation count per touched weight, strip kernel against upstream's noshuffle row kernel, from
# LLVM IR (clang -x cl -target spir64 -O2; the same front end and optimiser for both kernels). A count, not a timing.
# usage: python3 -I tom_t32_count.py <row.ll> <strip.ll> [roles.json]  (roles: block labels per role, read off the IR)
# Classes, per work item (one SIMT lane), vector ops weighted by their lane count:
#   alu  integer and float arithmetic, compares/selects excluded; fma/fmuladd = 1; conversions sitofp/fpext/... = 1;
#        zext/trunc between 16- and 32-bit integers = 1 (a halfword unpack); i32<->i64 index widening = free
#   mem  one per load / store / read_image* / vload* / vstore* call (whatever the width)
#   bc   sub_group_broadcast calls
#   adr  getelementptr
#   ctl  icmp, select, br, barrier, work-item queries, min
#   free phi, extract/insert/shufflevector, bitcast, addrspacecast, ret
import re, sys

def blocks(path, fname):
    txt = open(path).read()
    body = re.search(r'^define [^\n]*@%s\(.*?\n}\n' % fname, txt, re.S | re.M).group(0).split('\n')[1:-2]
    out, cur = {}, 'entry'; out[cur] = []
    for ln in body:
        m = re.match(r'^(\d+):', ln)
        if m: cur = m.group(1); out[cur] = []; continue
        if ln.strip(): out[cur].append(ln.strip())
    return out

def lanes(ty):
    m = re.match(r'<(\d+) x ', ty); return int(m.group(1)) if m else 1

def classify(ins):
    if ins.startswith(']') or re.match(r'^i\d+ -?\d+, label', ins): return 'free', 0   # switch case lines
    s = ins.split(' = ', 1)[1] if ' = ' in ins else ins
    op = s.split()[0]
    if op in ('tail', 'call'):
        callee = re.search(r'@(\S+?)\(', s).group(1)
        ret = re.search(r'call spir_func (\S+|<\d+ x \w+>) @', s) or re.search(r'call (\S+|<\d+ x \w+>) @', s)
        n = lanes(ret.group(1)) if ret else 1
        if 'read_image' in callee or 'vload' in callee or 'vstore' in callee: return 'mem', 1
        if 'sub_group_broadcast' in callee: return 'bc', 1
        if 'fma' in callee or 'fmuladd' in callee: return 'alu', n
        return 'ctl', 1
    if op in ('load', 'store'): return 'mem', 1
    if op == 'getelementptr': return 'adr', 1
    if op in ('phi', 'extractelement', 'insertelement', 'shufflevector', 'bitcast', 'addrspacecast', 'ret', 'freeze'): return 'free', 0
    if op in ('icmp', 'select', 'br', 'switch'): return 'ctl', 1
    ty = re.search(r'(<\d+ x \w+>|\b(?:i\d+|half|float|double)\b)', s).group(1); n = lanes(ty)
    if op in ('zext', 'sext', 'trunc'):
        src, dst = re.search(r'(i\d+)>? %\S+ to (?:<\d+ x )?(i\d+)', s).groups()
        return ('free', 0) if {src, dst} == {'i32', 'i64'} or 'i1' in (src, dst) else ('alu', n)
    if op in ('add', 'sub', 'mul', 'shl', 'lshr', 'ashr', 'and', 'or', 'xor', 'fadd', 'fsub', 'fmul', 'fneg', 'udiv', 'urem',
              'sitofp', 'uitofp', 'fptosi', 'fptoui', 'fpext', 'fptrunc'): return 'alu', n
    raise SystemExit('unclassified: ' + ins)

K = ('alu', 'mem', 'bc', 'adr', 'ctl')
def count(bl):
    c = dict.fromkeys(K, 0)
    for ins in bl:
        k, n = classify(ins)
        if k != 'free': c[k] += n
    return c

def add(*terms):   # terms: (weight, counts)
    t = dict.fromkeys(K, 0.0)
    for w, c in terms:
        for k in K: t[k] += w * c[k]
    return t

def show(name, bl):
    for b, ins in bl.items(): print('  %s block %-5s %s' % (name, b, ' '.join('%s=%d' % (k, v) for k, v in count(ins).items())))

row = blocks(sys.argv[1], 'kernel_gemv_noshuffle_q4_0_f32'); strip = blocks(sys.argv[2], 'kernel_gemv_strip_q4_0_f32')
show('row', row); show('strip', strip)
R, S = {b: count(v) for b, v in row.items()}, {b: count(v) for b, v in strip.items()}
# Block roles, read off the IR (printed above; the report lists them). Row kernel (vsgb = 0 path, as on the phone):
#   prologue entry + loop preheader; per K-block iteration: header (scale load), the 'slid < 4' activation load
#   (divergent: under SIMT the wave issues it whenever any lane takes it; counted at 1 and at 4/64), body;
#   epilogue of subgroup 0: the reduction and the two stores.

def total(cnt, roles, freq):
    return add(*[(freq[r], cnt[b]) for r, bs in roles.items() for b in bs])

def per_weight(t, w): return {k: v / w for k, v in t.items()}

def fmt(d): s = sum(d.values()); return 'all %.3f (alu %.3f mem %.3f bc %.3f adr %.3f ctl %.3f)' % (s, d['alu'], d['mem'], d['bc'], d['adr'], d['ctl'])

if __name__ == '__main__':
    import json
    roles = json.loads(open(sys.argv[3]).read()) if len(sys.argv) > 3 else None
    if roles is None: sys.exit(0)
    for (K_, M_) in ((4096, 11008), (11008, 4096)):
        NB = K_ // 32
        rr = roles['row']
        for act_f, tag in ((1.0, 'act block at 1'), (4 / 64, 'act block at 4/64')):
            f = dict(pro=1, hdr=NB / 4, act=NB / 4 * act_f, body=NB / 4, epi=1)
            t = total(R, rr, f); w = 2 * 32 * NB / 4
            rowpw = per_weight(t, w)
            for keep in (1.0, 0.6):
                n = round(keep * K_); ne = NB   # every strip has a kept column at keep 0.6 (harness: nonempty 128/128, 344/344)
                fs = dict(pro=1, hdr=NB / 4, sc=ne / 4, inner=n / 4, epi=1)
                ts = total(S, roles['strip'], fs); ws = 8 * n / 4
                spw = per_weight(ts, ws)
                print('M=%d K=%d keep %.1f [row %s]' % (M_, K_, keep, tag))
                print('   row   per weight:         ' + fmt(rowpw))
                print('   strip per touched weight: ' + fmt(spw))
                print('   ratio strip/row: all %.3f  alu %.3f  alu+mem %.3f' % (sum(spw.values()) / sum(rowpw.values()), spw['alu'] / rowpw['alu'],
                      (spw['alu'] + spw['mem']) / (rowpw['alu'] + rowpw['mem'])))
