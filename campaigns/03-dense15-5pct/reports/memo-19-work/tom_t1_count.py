# memo-19 T1, Tom: count the inner-loop instructions of each kernel in tom_t1_kpos.c as compiled by the NDK for the kit's
# android_armv8.2_2 module (-O3 -march=armv8.2-a+dotprod+fp16). *source* counts, not a measurement.
# "vector-pipe ops" = instructions on SIMD / FP registers that are not loads or stores (Bonnie's class in memo-16 / memo-18:
# AND, USHR, SDOT, SCVTF, FCVT, FMUL, FMLA, MOVI, ...). Loads and stores apart (spills show up there).
# usage: python3 -I -B tom_t1_count.py <file.s>
import re, sys
LS = re.compile(r'^(ldr|ldp|ld1|ld1r|ld2|ld4|str|stp|st1|ldur|stur|ldrb|ldrh|ldrsw|prfm)$')
FPREG = re.compile(r'\b([vqsdhb]\d+)\b')
# function -> (positions per call, rows per call)
SHAPE = {'dot_stock': (1, 1), 'dot_k1': (1, 1), 'dot_k2': (2, 1), 'dot_k4': (4, 1), 'dot_k8': (8, 1), 'dot_k16': (16, 1),
         'dot_r2k1': (1, 2), 'dot_r2k2': (2, 2), 'dot_r2k4': (4, 2)}


def functions(text):
    out, cur = {}, None
    for l in text.split('\n'):
        m = re.match(r'^([A-Za-z_]\w*):', l)
        if m and m.group(1) in SHAPE: cur = m.group(1); out[cur] = []; continue
        if cur and l.startswith('.Lfunc_end'): cur = None; continue
        if cur: out[cur].append(l)
    return out


def inner_loop(lines):
    """lines of the innermost loop: from the block whose header comment has the largest Depth to its backward branch"""
    best, depth, start = None, 0, None
    for i, l in enumerate(lines):
        m = re.search(r'Loop Header: Depth=(\d+)', l)
        if m and int(m.group(1)) >= depth: depth, start = int(m.group(1)), i
    if start is None: return []
    lab = None
    for j in range(start, -1, -1):
        m = re.match(r'^(\.LBB\S+):', lines[j])
        if m: lab = m.group(1); break
    body = []
    for l in lines[start:]:
        body.append(l)
        t = l.split('//')[0].strip()
        if t.startswith('b') and lab and t.endswith(lab): break
    return body


def classify(body):
    c = dict(vec=0, ls=0, other=0); mix = {}
    for l in body:
        t = l.split('//')[0].strip()
        if not t or t.endswith(':') or t.startswith('.'): continue
        m = t.split()[0]; ops = t[len(m):]
        if LS.match(m): c['ls'] += 1; k = 'LS:' + m
        elif FPREG.search(ops) and not re.match(r'^(b|cbz|cbnz|cmp|add|sub|subs|adds)$', m): c['vec'] += 1; k = m
        else: c['other'] += 1; k = '_' + m
        mix[k] = mix.get(k, 0) + 1
    return c, mix


def selftest():
    s = "dot_k1:\n.LBB0_2: // =>This Inner Loop Header: Depth=1\n\tldr q0, [x1]\n\tand v1.16b, v0.16b, v2.16b\n\tsdot v3.4s, v1.16b, v4.16b\n\tfmul s5, s5, s6\n\tsubs x8, x8, #1\n\tb.ne .LBB0_2\n.Lfunc_end0:\n"
    c, _ = classify(inner_loop(functions(s)['dot_k1']))
    assert c == dict(vec=3, ls=1, other=2), c


selftest()
F = functions(open(sys.argv[1]).read())
res = {}
for f, (k, r) in SHAPE.items():
    c, mix = classify(inner_loop(F[f]))
    res[f] = c
    # one iteration covers 2 blocks (64 weights) per row per position
    print(f"{f:9s} k {k:2d} rows {r}: loop vector-pipe {c['vec']:3d} loads/stores {c['ls']:3d} other {c['other']:2d} | per 32 w per row-position: "
          f"vec {c['vec'] / 2 / k / r:.3f} ls {c['ls'] / 2 / k / r:.3f}")
    print("          ", dict(sorted(mix.items())))
v1 = res['dot_k1']['vec'] / 2; l1 = res['dot_k1']['ls'] / 2
print(f"\n0017 k1: {v1:.1f} vector-pipe ops and {l1:.1f} loads per 32 weights (memo-16 E-T34: 8 and 9 per 64 w)")
for f in ('dot_k2', 'dot_k4', 'dot_k8', 'dot_k16'):
    k = SHAPE[f][0]; v = res[f]['vec'] / 2; l = res[f]['ls'] / 2
    print(f"{f}: extra position = {(v - v1) / (k - 1):.2f} of {v1:.0f} vector-pipe ops ({(v - v1) / (k - 1) / v1:.3f}); "
          f"loads+stores per extra position {(l - l1) / (k - 1):.2f} of {l1:.1f}")
r1v = res['dot_r2k1']['vec'] / 2 / 2
for f in ('dot_r2k2', 'dot_r2k4'):
    k = SHAPE[f][0]; v = res[f]['vec'] / 2 / 2; l = res[f]['ls'] / 2 / 2
    print(f"{f} (per row): extra position = {(v - r1v) / (k - 1):.2f} vector-pipe ops; per row-position {v / k:.2f} of 0017's {v1:.0f}; "
          f"loads per row-position {l / k:.2f}")
