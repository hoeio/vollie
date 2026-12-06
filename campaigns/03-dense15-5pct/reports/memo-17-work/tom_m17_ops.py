# memo-17 T2 (Tom): count instructions of a loop body in llvm-objdump output (lines a..b of the file), split into
# vector-pipe ops (an operand is a SIMD/FP register v/q/d/s/h/b, loads and stores excluded), loads, stores and scalar
# integer ops.   python3 -I tom_m17_ops.py <file.s> <first line> <last line> [weights per body]
import re, sys
f, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); w = int(sys.argv[4]) if len(sys.argv) > 4 else 256
cnt = {'vec': 0, 'load': 0, 'store': 0, 'scalar': 0}; vec = {}
for line in open(f).readlines()[a - 1:b]:
    p = line.split('\t')
    if len(p) < 2 or ':' not in p[0]: continue
    op = p[1].strip(); args = p[2].strip() if len(p) > 2 else ''
    if op.startswith(('ld', 'ldr')): cnt['load'] += 1
    elif op.startswith('st'): cnt['store'] += 1
    elif re.search(r'\b(v\d+|q\d+|d\d+|s\d+|h\d+|b\d+)\b', args):
        cnt['vec'] += 1; vec[op] = vec.get(op, 0) + 1
    else: cnt['scalar'] += 1
s = 128 / w
print({k: v * s for k, v in cnt.items()}, 'per 128 weights;', 'vector ops:', dict(sorted(vec.items(), key=lambda x: -x[1])))
