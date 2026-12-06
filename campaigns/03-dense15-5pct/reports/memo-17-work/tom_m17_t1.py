# memo-17 T1 (Tom): per-op table from tom_m17_t1.sh's log (cpu-prof lines, one per 32 decode graphs). Medians over the
# runs of each cell; µs per token, compute + wait. *host*.   python3 -I tom_m17_t1.py <t1-ops.txt>
import re, sys, statistics as st
cells, key = {}, None
for line in open(sys.argv[1]):
    if line.startswith('=='):
        m, d, r = line.split()[1:4]
        key = (m, d[1:], r.split('=')[1])
    elif 'cpu-prof graphs' in line:
        row = {'graph': int(re.search(r'us/token=(\d+)', line).group(1)), 'head': int(re.search(r' head=(\d+)', line).group(1))}
        ops = line.split('|')[1]
        for name, n, c, w in re.findall(r'([A-Z_]+) (\d+):(\d+)\+(\d+)', ops):
            row[name] = int(c) + int(w); row['n_' + name] = int(n)
        ffn = line.split('| ffn')[1]
        row['ffn'] = sum(int(c) + int(w) for c, w in re.findall(r'(?:gate|up|down) \d+:(\d+)\+(\d+)', ffn))
        row['attn_mm'] = row['MUL_MAT'] - row['ffn'] - row['head']
        cells.setdefault(key, []).append(row)
cols = ['graph', 'MUL_MAT', 'ffn', 'attn_mm', 'head', 'FLASH_ATTN_EXT', 'GET_ROWS', 'RMS_NORM', 'GLU', 'ROPE', 'ADD', 'SET_ROWS']
print('model pos rotoff runs n_MUL_MAT ' + ' '.join(cols) + ' fa_share')
for k in sorted(cells):
    rs = cells[k]
    med = {c: st.median(r.get(c, 0) for r in rs) for c in cols}
    print(*k, len(rs), rs[0]['n_MUL_MAT'], *[int(med[c]) for c in cols], '%.3f' % (med['FLASH_ATTN_EXT'] / med['graph']))
