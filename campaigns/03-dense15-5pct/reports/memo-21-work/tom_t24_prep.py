#!/usr/bin/env python3
"""memo-21 T24, Tom: about 10x T23's training text for Llama-2's draft layer, openly licensed only, streamed in shards.
Same two files as T23 (tom_t23_data.py; oasst1 Apache-2.0 rev fdf72ae0, dolly-15k CC BY-SA 3.0 rev bdd27f4d), but every pair:
  oasst1: every English, not deleted assistant message of every English tree (all ranks, every depth). The prompt is the whole
          conversation above it, rendered with Llama-2-chat's own multi-turn format
          "<s>[INST] u1 [/INST] a1 </s><s>[INST] u2 [/INST]" (tools/c3_head_dump.cpp, C3_HEAD_RENDERED=1).
  dolly:  every pair (instruction, plus "\n\n" + context), rendered "<s>[INST] p [/INST]", which tokenizes as the tool's own
          template path does for one user message (checked: identical .ptok, see tom-t24.md).
Dropped: (a) any message of the chain with an embedded role marker or special token (ROLE below); (b) prompts equal to a
line of the prompt set or the scored prompt (as T23); (c) every pair whose last user message or reply equals one of T23's 88
held-out sequences (so the held-out split stays clean). Replies are cut at 2,000 characters (as T23).
Also writes T23's 88 held-out sequences of lab/c3/head/m21/llama2/train (the split of tools/c3_eagle_train.py: seeded shuffle,
first 3 %) as a small dump <out>/held.{arows,a16,rbound}, for c3_eagle_train.py --held-dump.
Outputs in <out>: prompts.txt (rendered), replies.txt (no leading space, SentencePiece), held.*, counts on stdout. Pairs are in
a seeded random order; a shard is a range of lines.
usage: python3 -I -B tom_t24_prep.py <download dir> <out dir>        |  python3 -I -B tom_t24_prep.py selftest"""
import gzip, json, os, random, re, sys
import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..')
esc = lambda s: s.replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t')
ROLE = re.compile(r'<s>|</s>|<unk>|<\|[^|<>\s]{1,40}\|>|\[/?INST\]|<</?SYS>>|###\s*(Instruction|Response|Human|Assistant)'
                  r'|\b(User|Assistant|Human|System|USER|ASSISTANT|HUMAN|SYSTEM)\s?:')
CUT = 2000


def oasst(path):  # yields (chain of (role, text) up to and including the user turn, reply)
    def walk(m, chain):
        for r in m.get('replies', []):
            if r.get('deleted') or r.get('lang') != 'en': continue
            t = r['text'].strip()
            if r['role'] == 'assistant' and t: yield chain, t
            yield from walk(r, chain + [t])
    for line in gzip.open(path, 'rt'):
        p = json.loads(line)['prompt']
        if p.get('lang') != 'en' or p.get('deleted') or not p['text'].strip(): continue
        yield from walk(p, [p['text'].strip()])


def dolly(path):
    for line in open(path):
        d = json.loads(line)
        yield [d['instruction'].strip() + ('\n\n' + d['context'].strip() if d['context'].strip() else '')], d['response'].strip()


def render(chain):  # chain alternates user, assistant, ..., user
    s = ''
    for i in range(0, len(chain) - 1, 2): s += f'<s>[INST] {chain[i]} [/INST] {chain[i + 1]} </s>'
    return s + f'<s>[INST] {chain[-1]} [/INST]'


def held_t23(dump, out, n_embd=4096):
    sys.path.insert(0, os.path.join(REPO, 'tools'))
    from c3_eagle_train import load_train
    ar, A, seqs = load_train(dump, n_embd)
    rng = np.random.default_rng(0); rng.shuffle(seqs)          # c3_eagle_train.run's split, --holdout 0.03
    held = sorted(seqs[:max(1, int(len(seqs) * 0.03))])
    rb = dict(np.fromfile(dump + '.rbound', np.int32).reshape(-1, 2).tolist())
    with open(out + '.arows', 'wb') as fa, open(out + '.a16', 'wb') as fh, open(out + '.rbound', 'wb') as fr:
        for s, e, p in held:
            ar[s:e].tofile(fa); np.asarray(A[s:e]).tofile(fh); np.array([ar[s, 0], rb[ar[s, 0]]], np.int32).tofile(fr)
    return [int(ar[s, 0]) for s, e, p in held], sum(e - s - p for s, e, p in held)


def build(dl, out):
    os.makedirs(out, exist_ok=True)
    ids, npos = held_t23(os.path.join(REPO, 'lab/c3/head/m21/llama2/train'), os.path.join(out, 'held'))
    t23p = open(os.path.join(REPO, 'lab/c3/t23/prompts.txt')).read().split('\n')
    t23r = open(os.path.join(REPO, 'lab/c3/t23/replies.txt')).read().split('\n')
    hp, hr = {t23p[i] for i in ids}, {t23r[i] for i in ids}
    root = os.path.join(REPO, 'lab/c3/head/prompts')
    evalp = set(l.rstrip('\n') for f in ('eval.txt', 'official.txt') for l in open(os.path.join(root, f)))
    pairs, n = [], {}
    for name, src in (('oasst1', oasst(os.path.join(dl, 'oasst1/2023-04-12_oasst_ready.trees.jsonl.gz'))),
                      ('dolly', dolly(os.path.join(dl, 'dolly/databricks-dolly-15k.jsonl')))):
        c = n.setdefault(name, {'all': 0, 'role': 0, 'eval': 0, 'held': 0, 'kept': 0, 'turn>1': 0})
        for chain, r in src:
            c['all'] += 1
            if not chain[-1] or not r: continue
            if any(ROLE.search(x) for x in chain + [r]): c['role'] += 1; continue
            if esc(chain[-1]) in evalp: c['eval'] += 1; continue
            if esc(chain[-1]) in hp or esc(r[:CUT]) in hr: c['held'] += 1; continue
            c['kept'] += 1; c['turn>1'] += len(chain) > 1
            pairs.append((render(chain), r[:CUT]))
    random.Random(2024).shuffle(pairs)
    with open(os.path.join(out, 'prompts.txt'), 'w') as fp, open(os.path.join(out, 'replies.txt'), 'w') as fr:
        for p, r in pairs: fp.write(esc(p) + '\n'); fr.write(esc(r) + '\n')
    return len(pairs), n, len(ids), npos


def selftest():
    assert render(['a']) == '<s>[INST] a [/INST]'
    assert render(['a', 'b', 'c']) == '<s>[INST] a [/INST] b </s><s>[INST] c [/INST]'
    for bad in ('x <s> y', 'User: hi', 'see [INST]', '<<SYS>>', '<|im_start|>', '### Response', 'Assistant : ok', 'x</s>'):
        assert ROLE.search(bad), bad
    for ok in ('a user said: hi', 'Usernames: none', 'the system: works', 'a < b > c', 'list[INT]'):
        assert not ROLE.search(ok), ok
    print('selftest ok')


if __name__ == '__main__':
    selftest()
    if sys.argv[1:] == ['selftest']: sys.exit(0)
    k, n, nh, hpos = build(sys.argv[1], sys.argv[2])
    print(json.dumps(n))
    print(f'{k} pairs written; T23 held-out: {nh} sequences, {hpos} reply positions, written to held.*')
