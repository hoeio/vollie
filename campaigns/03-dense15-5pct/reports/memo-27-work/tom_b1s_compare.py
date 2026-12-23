"""c3 0035 gates 2 and 3 (Tom): compare the per-chunk running perplexity of every arm with the base arm, and the
--kl-divergence-base file hashes. usage: python3 tom_b1s_compare.py <log dir>   (exit 1 if any gate fails)"""
import re, sys, pathlib

d = pathlib.Path(sys.argv[1])
kl = {}
for line in (d / 'kl-sha256.txt').read_text().split('\n'):
    if line.strip():
        h, size, name = line.split()
        kl[name] = h  # a rerun cell overwrites an earlier line
fail = 0
for m in ('llama2-7b', 'yi15-6b', 'deepseek7b'):
    for k in ('b512', 'ub32', 'ub1'):
        vals = {}
        for f in sorted(d.glob(f'{m}-{k}-*.log')):
            arm = f.stem.split('-')[-1]
            t = f.read_text(errors='replace')
            if t.startswith('NOT RUN'):
                print(f'  {f.name}: not run (optional arm)')
                continue
            vals[arm] = re.findall(r'\[\d+\](\d+\.\d+)', t)
            if 'Final estimate' not in t or 'VOID' in t:
                vals[arm] = None
        base = vals.get('base')
        fail |= base is None
        out = [f'{m} {k}: base {len(base) if base else "MISSING"} chunks, last {base[-1] if base else "-"}']
        for arm in ('unset', 'b1s', 'nosub', 'both'):
            if arm not in vals:
                continue
            v = vals[arm]
            same = v is not None and base is not None and v == base
            ks = kl.get(f'{m}-{k}-{arm}') == kl.get(f'{m}-{k}-base') is not None
            out.append(f'{arm} {"=" if same else "DIFFERS"} (kl {"=" if ks else "DIFFERS"})')
            fail |= not same or not ks
        if 'ctl' in vals:
            v = vals['ctl']
            n = len(v) if v else 0
            diff = v is not None and base is not None and v != base[:n]
            out.append(f'ctl {"differs (ok)" if diff else "SAME (control not caught)"} {v} vs {base[:n] if base else None}')
            fail |= not diff
        print(' | '.join(out))
print('GATES FAILED' if fail else 'GATES PASSED')
sys.exit(1 if fail else 0)
