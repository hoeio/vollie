# ET22 (memo-24 GR): operation count per touched weight, split-plane strip kernel (tom_et22_plane.cl) against memo-23's
# strip kernel (tom_t32_strip.cl), from LLVM IR. Classes and rules are T32's: this file loads blocks(), classify(), count()
# from ../memo-23-work/tom_t32_count.py unchanged (the part before its main code).
# usage: python3 -I tom_et22_count.py <scratch dir with strip2.ll and et22_*.ll> tom_et22_roles.json        (count, not timing)
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, '..', 'memo-23-work', 'tom_t32_count.py')).read()
exec(src.split('\nrow = blocks(')[0])        # T32's helpers, unchanged
K = ('alu', 'mem', 'bc', 'adr', 'ctl')

def show(tag, bl):
    for b, ins in bl.items():
        c = count(ins)
        print('  %-5s block %-5s %s' % (tag, b, ' '.join('%s=%d' % (k, v) for k, v in c.items())))

def tot(cnt, roles, freq):
    t = dict.fromkeys(K, 0.0)
    for r, bs in roles.items():
        for b in bs:
            for k in K: t[k] += freq[r] * cnt[b][k]
    return t

def fmt(t, w): s = sum(t.values()) / w; return s, 'all %.3f (alu %.3f mem %.3f adr %.3f ctl %.3f)' % (s, t['alu'] / w, t['mem'] / w, t['adr'] / w, t['ctl'] / w)

if __name__ == '__main__':
    d = sys.argv[1]; roles = json.load(open(sys.argv[2]))
    kern = {'t32': ('strip2.ll', 'kernel_gemv_strip_q4_0_f32', 8)}
    for v in ('p8', 'p16', 's16', 'p8a', 'p16a'): kern[v] = ('et22_%s.ll' % v, 'kernel_gemv_plane_q4_0_f32', 16 if '16' in v else 8)
    C = {}
    for v, (f, fn, rows) in kern.items():
        bl = blocks(os.path.join(d, f), fn); C[v] = {b: count(i) for b, i in bl.items()}
        if '-v' in sys.argv: show(v, bl)
    for (Kd, M) in ((4096, 11008), (11008, 4096)):
        NB = Kd // 32
        for keep in (1.0, 0.6):
            n = round(keep * Kd)
            res = {}
            for v, (f, fn, rows) in kern.items():
                for share2 in ((0.0, 0.35, 1.0) if v[0] == 'p' else (0.0,)):
                    n2 = n * share2; n4 = n - n2
                    fr = dict(pro=1, hdr=NB / 4, sc=NB / 4, inner=n / 4, inner4=n4 / 4, inner2=n2 / 4,
                              l4=NB / 4 * (share2 < 1), l2=NB / 4 * (share2 > 0), epi=1)   # every strip non-empty (keep >= 0.6, as T32's harness)
                    t = tot(C[v], roles[v], fr); w = rows * n / 4
                    res[(v, share2)] = fmt(t, w)
            base = res[('t32', 0.0)][0]
            print('M=%d K=%d touched %.1f   reference tom_t32_strip.cl: %s' % (M, Kd, keep, res[('t32', 0.0)][1]))
            for (v, s2), (s, txt) in res.items():
                if v == 't32': continue
                ref = res[('s16', 0.0)][0] if v.startswith('p16') else base
                print('   %-4s 2-bit share %.2f: %s  ratio vs t32 %.3f  vs same-width plain strip (%s) %.3f' % (v, s2, txt, s / base, 's16' if v.startswith('p16') else 't32', s / ref))
