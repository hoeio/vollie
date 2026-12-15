#!/usr/bin/env python3
"""memo-24 HR review (Ebony): non-English chat text for the arms beside T40, openly licensed, already on disk.
  OpenAssistant/oasst1 (Apache-2.0, the file memo-21's tom_t23_data.py used): trees of one language, the first prompter
  message and its best-ranked (rank 0) assistant reply, file order, replies cut at 2,000 characters (as tom_t23_data.py).
Writes the four files tools/c3_head_dump.cpp's C3_HEAD_REPLY takes (same forms as tom_t23_data.py), the languages in the
order given, at most n pairs of each.
usage: python3 -I -B ebony_hr24_zh.py <oasst1 trees.jsonl.gz> <out dir> [lang[:n],... = zh]
used:  ... lab/c3/t24zh          (385 Chinese pairs: fit and score)
       ... lab/c3/t24x ru:60,ja,ko   (60 Russian, 50 Japanese, 5 Korean pairs: scored only, in no calibration)"""
import gzip, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../memo-21-work'))
from tom_t23_data import esc

def pairs(path, lang):
    for line in gzip.open(path, 'rt'):
        t = json.loads(line)['prompt']
        if t.get('lang') != lang or t.get('deleted'): continue
        reps = [r for r in t.get('replies', []) if r.get('role') == 'assistant' and not r.get('deleted') and r.get('rank') == 0]
        if reps and t['text'].strip() and reps[0]['text'].strip(): yield t['text'].strip(), reps[0]['text'].strip()

if __name__ == '__main__':
    out = sys.argv[2]; os.makedirs(out, exist_ok=True); ps = []
    for sp in (sys.argv[3] if len(sys.argv) > 3 else 'zh').split(','):
        l, _, n = sp.partition(':'); q = list(pairs(sys.argv[1], l))[:int(n) if n else None]; ps += q; print(l, len(q), 'pairs')
    assert ps and all(p and r for p, r in ps)
    with open(os.path.join(out, 'prompts.txt'), 'w') as fp, open(os.path.join(out, 'prompts-deepseek-a.txt'), 'w') as fa, \
            open(os.path.join(out, 'replies.txt'), 'w') as fr, open(os.path.join(out, 'replies-sp.txt'), 'w') as fs:
        for p, r in ps:
            fp.write(esc(p) + '\n'); fa.write('<s>User: ' + esc(p) + '\\n\\nAssistant:\n'); fr.write(esc(r[:2000]) + '\n'); fs.write(esc(' ' + r[:2000]) + '\n')
    print(len(ps), 'pairs; characters', sum(len(p) + len(r[:2000]) for p, r in ps))
