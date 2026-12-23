# T44 (memo-28 lane B): per-lane load and operation count for S2, M, r83m, strip v2 and upstream's row kernel, from LLVM IR
# (clang -x cl -cl-std=CL2.0 -target spir64 -O2 -cl-mad-enable). T32's method (memo-23 tom_t32_count.py) with the memory class
# split so that image reads, global loads, local loads, stores and sub-group broadcasts are each counted explicitly.
# A count, not a timing, and not the Adreno compiler's code.
# usage: python3 -I tom_t44_count.py show <file.ll> <kernel>            (blocks, classes, successors: to read roles off)
#        python3 -I tom_t44_count.py count <roles.json> <dir with .ll>   (the table)
# Classes per work item (one SIMT lane); an op on an n-wide vector counts n for alu, 1 for memory:
#   img  read_image* calls                gld  loads from global / generic memory: load, vload*
#   lld  loads from local memory          st   stores and vstore* (any space)
#   bc   sub_group_broadcast calls        alu  integer / float arithmetic and conversions (T32's rules; fma / fmuladd / mad 1)
#   adr  getelementptr                    ctl  icmp, select, br, switch, barrier, work-item queries, min
#   free phi, extract / insert / shufflevector, bitcast, addrspacecast, ret, freeze
# "loads" = img + gld + lld (what a lane asks the memory system for); bc is reported next to it, not inside it.
import re, sys, json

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
    if ins.startswith(']') or re.match(r'^i\d+ -?\d+, label', ins): return 'free', 0
    s = ins.split(' = ', 1)[1] if ' = ' in ins else ins
    op = s.split()[0]
    if op in ('tail', 'call'):
        callee = re.search(r'@(\S+?)\(', s).group(1)
        ret = re.search(r'call spir_func (\S+|<\d+ x \w+>) @', s) or re.search(r'call (\S+|<\d+ x \w+>) @', s)
        n = lanes(ret.group(1)) if ret else 1
        if 'read_image' in callee: return 'img', 1
        if 'vload' in callee: return ('lld', 1) if 'AS3' in callee else ('gld', 1)
        if 'vstore' in callee: return 'st', 1
        if 'sub_group_broadcast' in callee: return 'bc', 1
        if 'fma' in callee or 'fmuladd' in callee or callee.startswith('_Z3mad'): return 'alu', n   # T44: mad() is a multiply-add too
        if 'llvm.umin' in callee or 'llvm.smin' in callee or 'llvm.umax' in callee: return 'ctl', 1
        return 'ctl', 1
    if op == 'load': return ('lld', 1) if 'addrspace(3)' in s else ('gld', 1)
    if op == 'store': return 'st', 1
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

C = ('img', 'gld', 'lld', 'st', 'bc', 'alu', 'adr', 'ctl')
def count(bl):
    c = dict.fromkeys(C, 0)
    for ins in bl:
        k, n = classify(ins)
        if k != 'free': c[k] += n
    return c

def succ(bl):
    t = bl[-1] if bl else ''
    return re.findall(r'label %(\d+)', t)

KERN = {'row': ('row.ll', 'kernel_gemv_noshuffle_q4_0_f32'), 'm': ('m.ll', 'kernel_gemv_colmask_q4_0_f32'),
        'strip2': ('strip2.ll', 'kernel_gemv_strip2_q4_0_f32'), 'r83m': ('r83m.ll', 'kernel_gemv_strip_q4_0_f32'),
        's2': ('s2.ll', 'kernel_gemv_strip_s2_q4_0_f32')}

def show(path, fname):
    for b, ins in blocks(path, fname).items():
        print('%-6s %s -> %s' % (b, ' '.join('%s=%d' % (k, v) for k, v in count(ins).items() if v), ','.join(succ(ins))))

# Execution frequency per role, for one work item of sub-group 0 (T32's convention; prologue and epilogue once):
#   it  : K/128 (row, M: K blocks of this sub-group; strips: strips of this sub-group)    ne: non-empty strips, = it (all non-empty)
#   col : strips: kept/4 kept columns of this sub-group (one loop body). M: one body block per column position, each run
#         it x kept/K times (its column is kept)
#   tex : M: one load block per texel position, each run it x tex_frac times (tex_frac from the identity runs)
#   act : the divergent load block ('slid < 4' in row / M, 'lane < n' in S2), at 1 per iteration (SIMT issue) or at its lane share
#   unroll / tail: strip v2's 4-column body floor(ns/4) and its 1-column tail ns mod 4 per strip, ns = mean kept per strip
#   ponytail: strip v2 uses the mean ns, not the per-strip distribution; exact at keep 1.0 (32), at 0.6 the tail split is approximate
def freqs(kern, K, keep, tex_frac, act_share):
    it = K / 128; kept = round(keep * K); ns = kept / (K / 32)
    f = dict(pro=1, epi=1, it=it, ne=it, col=kept / 4, act=it * act_share, unroll=it * (ns // 4), tail=it * (ns - 4 * (ns // 4)))
    if kern == 'm':   # M has one body block per column position (32) and one load block per texel position (8)
        f['col'] = it * kept / K; f['tex'] = it * tex_frac
    return f

def weights(kern, K, keep):   # kept weights of this work item: row/M 2 rows per column, strips 8 rows per column
    kept = K if kern == 'row' else round(keep * K)
    return (2 if kern in ('row', 'm') else 8) * kept / 4

def total(cnt, roles, f):
    t = dict.fromkeys(C, 0.0)
    for r, bs in roles.items():
        for b in bs:
            for k in C: t[k] += f[r] * cnt[b][k]
    return t

if __name__ == '__main__':
    if sys.argv[1] == 'show': show(sys.argv[2], sys.argv[3]); sys.exit(0)
    roles = json.load(open(sys.argv[2])); d = sys.argv[3]
    stats = roles.pop('_stats'); stats.pop('_source', None)
    cnts = {k: {b: count(v) for b, v in blocks(d + '/' + KERN[k][0], KERN[k][1]).items()} for k in KERN}
    for k in KERN:   # every block has exactly one role
        got = sorted(b for bs in roles[k].values() for b in bs); assert got == sorted(cnts[k]), (k, set(cnts[k]) ^ set(got))
    print('# loads = img + gld + lld per lane per 8 kept weights; bc per 8 kept weights shown apart; ops = all classes per kept weight')
    print('# row skips nothing: its "kept" weights are all weights. M: loads include texels whose other columns are dropped')
    for (M_, K_) in ((11008, 4096), (4096, 11008)):
        for keep in (1.0, 0.6):
            st = stats['%dx%d' % (M_, K_)][str(keep)]; ns = round(keep * K_) / (K_ / 32)
            for tag in ('divergent block at 1', 'divergent block at lane share'):
                print('M=%d K=%d keep %.1f [%s] tex_frac %.4f ns %.2f' % (M_, K_, keep, tag, st['tex_frac'], ns))
                for k in ('row', 'm', 'strip2', 'r83m', 's2'):
                    share = 1.0 if tag.endswith('at 1') else {'row': 4 / 64, 'm': 4 / 64, 's2': ns / 64}.get(k, 1.0)
                    t = total(cnts[k], roles[k], freqs(k, K_, keep, st['tex_frac'], share)); w = weights(k, K_, keep)
                    ld = t['img'] + t['gld'] + t['lld']
                    print('  %-6s loads/8kw %.3f (img %.3f gld %.3f lld %.3f) bc/8kw %.3f | ops/kw %.3f (alu %.3f mem %.3f bc %.3f adr %.3f ctl %.3f)' % (
                        k, ld / w * 8, t['img'] / w * 8, t['gld'] / w * 8, t['lld'] / w * 8, t['bc'] / w * 8, sum(t.values()) / w,
                        t['alu'] / w, (ld + t['st']) / w, t['bc'] / w, t['adr'] / w, t['ctl'] / w))
