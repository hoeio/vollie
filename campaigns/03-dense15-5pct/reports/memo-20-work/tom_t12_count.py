"""memo-20 T12, Tom: per-32-weight instruction counts of E6's kernel (tom_t12_e6.c e6_k1) against 0017's dot_k1 in the kit's
Android build, with T1's classes (vector-pipe ops, loads/stores, other = scalar integer) and the A78 issue floor. *source* counts.
usage: python3 -I -B tom_t12_count.py <e6-ndk.s> <repo root>"""
import sys, re, importlib.util, io, contextlib


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def fn_lines(text, fn):
    return text.split('\n' + fn + ':', 1)[1].split('.Lfunc_end', 1)[0].split('\n')


def main(s_file, root):
    sys.argv = ['x', s_file]
    T1 = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            T1 = load(root + '/campaigns/03-dense15-5pct/reports/memo-19-work/tom_t1_count.py', 't1c')
        except Exception:
            pass
    if T1 is None:                                   # T1's module stops at its own table (its kernels are not all in this file)
        src = open(root + '/campaigns/03-dense15-5pct/reports/memo-19-work/tom_t1_count.py').read().split('\nselftest()')[0]
        T1 = type(sys)('t1c'); exec(src, T1.__dict__)
    A = load(root + '/tools/c3_a78_pipes.py', 'a78') if False else None
    a78 = open(root + '/tools/c3_a78_pipes.py').read().split('\ndef main')[0].split('\nif __name__')[0]
    A = type(sys)('a78'); exec(a78.split('\nfor f in sys.argv')[0], A.__dict__)
    text = open(s_file).read()
    for fn, w in (('dot_k1', 64), ('e6_k1', 64), ('e6b_k1', 256)):   # weights per loop iteration
        body = T1.inner_loop(fn_lines(text, fn))
        c, mix = T1.classify(body); a = A.classify(body); q = w / 32
        print(f'{fn}: per 32 w: vector-pipe {c["vec"] / q:.2f}, loads/stores {c["ls"] / q:.2f}, scalar/other {c["other"] / q:.2f}; '
              f'A78 V0 {a["v0"]} V1 {a["v1"]} any {a["any"]} scalar {a["sc"]} per iteration -> floor {a["floor"] / (w / 64):.2f} cycles per 64 w; '
              f'all instructions per 64 w {(c["vec"] + c["ls"] + c["other"]) / (w / 64):.1f}')
        print('    ', dict(sorted(mix.items())))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
