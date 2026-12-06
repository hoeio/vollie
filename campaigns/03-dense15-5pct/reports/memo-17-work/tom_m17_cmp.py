# memo-17 (Tom): compare tom_m17_ppl.sh's logs. Per subject and setting: every arm's per-chunk running PPL values and its
# "Final estimate" line against the arm "off"; c3-kvlock lines (count, failures, unlock rc); greedy dump files (cmp).
#   python3 -I tom_m17_cmp.py <log dir>
import os, re, sys, filecmp
L = sys.argv[1]
def vals(p):
    t = open(p).read()
    fin = re.search(r'Final estimate: (.*)', t)
    return re.findall(r'\[(\d+)\]([0-9.]+),', t), fin.group(1).strip() if fin else None, re.findall(r'c3-kvlock .*', t)
ok_all = True
for m in ['yi15-6b', 'llama2-7b', 'deepseek7b']:
    for st in ['b512', 'ub32', 'ub1']:
        ref, rfin, _ = vals(f'{L}/{m}-off-{st}.log')
        out = [f'{m} {st} off: {len(ref)} chunks, last {ref[-1][1] if ref else "-"}, final {rfin}']
        for a in ['h1', 'lock', 'kv1', 'all']:
            v, fin, kl = vals(f'{L}/{m}-{a}-{st}.log')
            same = v == ref and fin == rfin and len(v) > 0
            ok_all &= same
            extra = ''
            if kl:
                fails = sum(int(re.search(r'fails=(\d+)', x).group(1)) for x in kl)
                bad = sum(1 for x in kl if 'unlock_rc=0 ' not in x)
                mx = max(int(re.search(r'bytes=(\d+)', x).group(1)) for x in kl)
                extra = f' kvlock lines={len(kl)} fails={fails} unlock_bad={bad} max_bytes={mx}'
            out.append(f'  {a}: {"=" if same else "DIFF"}{extra}')
        print('\n'.join(out))
for m in ['yi15-6b', 'llama2-7b', 'deepseek7b']:
    for a in ['h1', 'lock', 'kv1', 'all']:
        r = []
        for ext in ['rows', 'h16', 'topk', 'gap', 'ptok']:
            p0, p1 = f'{L}/g-{m}-off.{ext}', f'{L}/g-{m}-{a}.{ext}'
            r.append(ext + ('=' if os.path.exists(p1) and filecmp.cmp(p0, p1, shallow=False) else ' DIFF'))
            ok_all &= r[-1].endswith('=')
        print(f'greedy {m} {a}: ' + ' '.join(r))
print('ALL IDENTICAL' if ok_all else 'SOMETHING DIFFERS')
