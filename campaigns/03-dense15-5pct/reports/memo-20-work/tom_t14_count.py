"""memo-20 T14, Tom: per-32-weight instruction counts of G2's loops (tom_t14_g2.c) in the kit's Android build, by T1's classes
(memo-19-work/tom_t1_count.py: vector-pipe ops, loads/stores) and the A78 issue floor (tools/c3_a78_pipes.py). *source* counts.
usage: python3 -I -B tom_t14_count.py <g2-ndk.s> <repo root>"""
import re, sys, importlib.util


def load(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def loops(text, fn):
    """every innermost loop of fn: (label, lines) from the loop header to its backward branch"""
    body = text.split('\n' + fn + ':', 1)[1].split('.Lfunc_end', 1)[0].split('\n')
    out = []
    for i, l in enumerate(body):
        m = re.match(r'^(\.LBB\S+):.*Inner Loop Header', l)
        if m:
            seg = []
            for x in body[i:]:
                seg.append(x)
                t = x.split('//')[0].strip()
                if t.startswith('b') and t.endswith(m.group(1)) and len(seg) > 1: break
            out.append((m.group(1), seg))
    return out


def main(s_file, root):
    sys.argv = ['x', s_file]
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):            # T1's counter prints its own table; only its classify is used
        T1 = load(root + '/campaigns/03-dense15-5pct/reports/memo-19-work/tom_t1_count.py', 't1c')
    A = load(root + '/tools/c3_a78_pipes.py', 'a78')
    text = open(s_file).read()
    # weights per loop iteration per position: main loops do 2 pairs (128 w); escape loops 1 pair (64 w)
    for fn, k in (('g2_k1', 1), ('g2_k2', 2)):
        for n, (lab, seg) in enumerate(loops(text, fn)):
            w = 128 if n == 0 else 64
            if n: k_ = k; k = 1            # an escape loop runs once per position: its iteration serves one position
            c, mix = T1.classify(seg); a = A.classify(seg)
            print(f'{fn} loop {n} ({"main" if n == 0 else "escape"}, {w} w per position per iteration, k {k}): vector-pipe {c["vec"]} '
                  f'-> {c["vec"] / (w / 32) / k:.3f} per 32 w per position; loads/stores {c["ls"] / (w / 32) / k:.3f}; '
                  f'A78 V0 {a["v0"]} V1 {a["v1"]} any {a["any"]} floor {a["floor"]:.1f} cycles -> {a["floor"] / (w / 64) / k:.2f} per 64 w per position')
            print('    ', dict(sorted(mix.items())))
            if n: k = k_
    t1 = text.split('\ndot_k1:', 1)[1].split('.Lfunc_end', 1)[0]
    c, _ = T1.classify(T1.inner_loop(t1.split('\n')))
    print(f'0017 k1 (same file, T1\'s kernel): {c["vec"] / 2:.1f} vector-pipe ops per 32 w')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
