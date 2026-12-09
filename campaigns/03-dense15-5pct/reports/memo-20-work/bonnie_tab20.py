# memo-20 (Bonnie): tables from fwd20-*.json and spec20-*.json (all *host*). usage: python3 -I -B bonnie_tab20.py
import json, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__)); MODELS = ('yi15-6b', 'llama2-7b', 'deepseek7b')
med = lambda xs: st.median(xs)
for m in MODELS:
    p = os.path.join(H, 'fwd20-%s.json' % m)
    if not os.path.exists(p): print(m, 'no forward result'); continue
    j = json.load(open(p)); L = j['layers']
    print('\n== %s: %d windows of %d tokens; next-token top-1 %.3f, perplexity %.2f on the text (self-check)' % (m, j['windows'], j['T'], j['head']['top1_on_text'], j['head']['ppl_on_text']))
    print('  consecutive tokens, median over layers (min..max); a = q|k|v input, z = o input, f = gate|up input, h = down input')
    for key in ('cos', 'rel_delta_energy', 'rel_delta_energy_best_of_8', 'q8_equal', 'q8_block_equal', 'q8_zero', 'q8_abs_le1',
                'keep_magnitude_0.01', 'keep_delta_0.01', 'keep_magnitude_0.05', 'keep_delta_0.05'):
        print('  %-28s' % key + '  '.join('%s %.3f (%.3f..%.3f)' % (k, med([L[l][k][key] for l in L]), min(L[l][k][key] for l in L), max(L[l][k][key] for l in L)) for k in 'azfh'))
    print('  layers where the delta rule keeps fewer coordinates than the magnitude rule at 1 %% error: ' + '  '.join('%s %d of %d' % (k, sum(L[l][k]['keep_delta_0.01'] < L[l][k]['keep_magnitude_0.01'] for l in L), len(L)) for k in 'azfh'))
    for l, v in j['pca'].items():
        print('  PCA of f, layer %s (fit %d tokens, held out %d): energy outside the top r, held out ' % (l, v['fit_tokens'], v['held_tokens'])
              + ' '.join('r%s %.3f' % (r, e) for r, e in v['held_energy_outside_top_r'].items()) + ' | in the fit ' + ' '.join('r%s %.3f' % (r, e) for r, e in v['fit_energy_outside_top_r'].items()))
    for l, v in j['topbits'].items():
        print('  gate rows, layer %s: ' % l + ' | '.join('top %s bits: sign certified %.4f, sign agrees %.3f, rms error %.3f of rms y, %.4f of the bound' % (
            b[-1], v[b]['sign_certified'], v[b]['sign_agrees'], v[b]['rms_err_over_rms_y'], v[b]['rms_err_over_bound']) for b in ('top2', 'top3')))
    h = j['head']
    print('  head: cosine of the winning row with the state, median %.3f' % h['cos_winning_row_median'])
    for b in ('plane3', 'plane2'):
        v = h[b]; print('  head, top %s bits of 6: same argmax %.3f; exact winner inside the plane\'s top 2/4/16/64/256: %s; worst rank %d; rows an exact bound cannot prune (median) %d of %d' % (
            b[-1], v['argmax_same'], '/'.join('%.4f' % x for x in v['winner_in_top'].values()), v['worst_rank'], v['rows_not_pruned_by_exact_bound_median'], v['rows']))
print('\n== weight spectra (three sampled layers per model; median, min..max over the layers)')
for m in MODELS:
    p = os.path.join(H, 'spec20-%s.json' % m)
    if not os.path.exists(p): continue
    M = json.load(open(p))['matrices']; print('  ' + m)
    for kd in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'):
        v = [x for n, x in M.items() if '.%s.' % kd in n]
        g = lambda f: [f(x) for x in v]
        e = lambda r: [x['energy_top_r'].get(str(r), x['energy_top_r'].get(r, 1.0)) for x in v]
        print('    %-12s energy in the top 256: %.3f (%.3f..%.3f); top 1024: %.3f; rank share for 90 %%: %.2f, for 99 %%: %.2f; best net bits per weight %+.3f; next layer: cosine %+.4f, equal nibbles %.4f against chance %.4f' % (
            kd, med(e(256)), min(e(256)), max(e(256)), med(e(1024)), med(g(lambda x: x['rank_share_for_90pct'])), med(g(lambda x: x['rank_share_for_99pct'])),
            max(g(lambda x: x['best_net_bits_per_weight'])), max(g(lambda x: x['next_layer']['cos']), key=abs), med(g(lambda x: x['next_layer']['nibble_equal'])), med(g(lambda x: x['next_layer']['chance']))))
