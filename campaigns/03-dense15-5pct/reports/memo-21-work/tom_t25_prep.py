#!/usr/bin/env python3
"""memo-21 T25, Tom: T24's training text again (re-built by tom_t24_prep's own code, new seeded order), plus the English trees
of OpenAssistant/oasst2 (Apache-2.0, revision 179dd21fc55192153d94adb0e0ce8f69e222bf75, 2023-11-05_oasst2_ready.trees.jsonl.gz)
whose message_tree_id is not in oasst1. Every pair goes through T24's filters (ROLE, prompt-set lines, T23's 88 held-out
sequences) and T24's rendering. Held-out = T24's copy of T23's 88 (lab/c3/t24/held.*, reused, not rebuilt).
Writes <out>/prompts.txt, <out>/replies.txt (one seeded order over all pairs) and <oasst2 dir>/new-en-trees.jsonl.gz.
usage: python3 -I -B tom_t25_prep.py <T23 download dir> <oasst2 dir> <out dir>      |  python3 -I -B tom_t25_prep.py selftest"""
import gzip, json, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tom_t24_prep import REPO, CUT, ROLE, esc, oasst, dolly, render, selftest


def new_trees(o1, o2, path):  # English oasst2 trees not in oasst1, written as a trees file oasst() reads
    ids = {json.loads(l)['message_tree_id'] for l in gzip.open(o1, 'rt')}
    n = 0
    with gzip.open(path, 'wt') as f:
        for l in gzip.open(o2, 'rt'):
            t = json.loads(l)
            if t['message_tree_id'] not in ids and t['prompt'].get('lang') == 'en': f.write(l); n += 1
    return n


def build(dl, d2, out):
    os.makedirs(out, exist_ok=True)
    o1 = os.path.join(dl, 'oasst1/2023-04-12_oasst_ready.trees.jsonl.gz')
    o2n = os.path.join(d2, 'new-en-trees.jsonl.gz')
    ntrees = new_trees(o1, os.path.join(d2, '2023-11-05_oasst2_ready.trees.jsonl.gz'), o2n)
    ids = np.fromfile(os.path.join(REPO, 'lab/c3/t24/held.rbound'), np.int32).reshape(-1, 2)[:, 0].tolist()
    t23p = open(os.path.join(REPO, 'lab/c3/t23/prompts.txt')).read().split('\n')
    t23r = open(os.path.join(REPO, 'lab/c3/t23/replies.txt')).read().split('\n')
    hp, hr = {t23p[i] for i in ids}, {t23r[i] for i in ids}
    root = os.path.join(REPO, 'lab/c3/head/prompts')
    evalp = set(l.rstrip('\n') for f in ('eval.txt', 'official.txt') for l in open(os.path.join(root, f)))
    pairs, n = [], {}
    for name, src in (('oasst1', oasst(o1)), ('dolly', dolly(os.path.join(dl, 'dolly/databricks-dolly-15k.jsonl'))),
                      ('oasst2-new', oasst(o2n))):   # T24's loop, one more source
        c = n.setdefault(name, {'all': 0, 'role': 0, 'eval': 0, 'held': 0, 'kept': 0, 'turn>1': 0})
        for chain, r in src:
            c['all'] += 1
            if not chain[-1] or not r: continue
            if any(ROLE.search(x) for x in chain + [r]): c['role'] += 1; continue
            if esc(chain[-1]) in evalp: c['eval'] += 1; continue
            if esc(chain[-1]) in hp or esc(r[:CUT]) in hr: c['held'] += 1; continue
            c['kept'] += 1; c['turn>1'] += len(chain) > 1
            pairs.append((render(chain), r[:CUT]))
    random.Random(2025).shuffle(pairs)   # T24: 2024
    with open(os.path.join(out, 'prompts.txt'), 'w') as fp, open(os.path.join(out, 'replies.txt'), 'w') as fr:
        for p, r in pairs: fp.write(esc(p) + '\n'); fr.write(esc(r) + '\n')
    return len(pairs), n, ntrees, len(ids)


if __name__ == '__main__':
    selftest()
    if sys.argv[1:] == ['selftest']: sys.exit(0)
    k, n, nt, nh = build(*sys.argv[1:4])
    print(json.dumps(n))
    print(f'{nt} new English oasst2 trees; {k} pairs written; T23 held-out ids excluded: {nh}')
