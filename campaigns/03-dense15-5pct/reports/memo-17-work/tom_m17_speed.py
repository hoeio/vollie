# memo-17 (Tom): ratios on / off from tom_m17_speed.sh's log. Per cell (model, switch, threads, depth) the cpu-prof lines
# of the two "on" invocations against the two "off" ones (ABBA); medians of the op's µs per token (compute + wait).
# T2 reads head= (the head's MUL_MAT), T4 reads FLASH_ATTN_EXT; us/token (whole graph) is printed too. *host*.
#   python3 -I tom_m17_speed.py <speed.txt>
import re, sys, statistics as st
cells, key = {}, None
for line in open(sys.argv[1]):
    if line.startswith('=='):
        m, sw, t, d = line.split()[1:5]
        name, val = sw.split('=')
        key = (m, name, t, d, val)
    elif 'cpu-prof graphs' in line:
        r = {'graph': int(re.search(r'us/token=(\d+)', line).group(1)), 'head': int(re.search(r' head=(\d+)', line).group(1))}
        fa = re.search(r'FLASH_ATTN_EXT \d+:(\d+)\+(\d+)', line)
        r['fa'] = int(fa.group(1)) + int(fa.group(2))
        cells.setdefault(key, []).append(r)
print('model switch threads depth  op_off op_on ratio  graph_off graph_on ratio  (runs off/on)')
for k in sorted({k[:4] for k in cells}):
    off, on = cells.get(k + ('0',), []), cells.get(k + ('1',), [])
    op = 'head' if k[1] == 'VOLLIE_Q6_H1' else 'fa'
    a, b = st.median(x[op] for x in off), st.median(x[op] for x in on)
    g0, g1 = st.median(x['graph'] for x in off), st.median(x['graph'] for x in on)
    print(*k, op, int(a), int(b), '%.3f' % (b / a), int(g0), int(g1), '%.3f' % (g1 / g0), f'({len(off)}/{len(on)})')
