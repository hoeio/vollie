#!/usr/bin/env python3
"""memo-21 T23, Tom: teacher-forced training text for the draft layer, openly licensed only.
  OpenAssistant/oasst1 (Apache-2.0, revision fdf72ae0827c1cda404aff25b6603abec9e3399b): English trees of
    2023-04-12_oasst_ready.trees.jsonl.gz, the first prompter message and its best-ranked (rank 0) assistant reply.
  databricks/databricks-dolly-15k (CC BY-SA 3.0, revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a): instruction, plus
    "\n\n" + context when there is one; the response.
Prompts equal to a line of the prompt set or the scored prompt (lab/c3/head/prompts/eval.txt, official.txt) are dropped.
N pairs per source (seeded shuffle), replies cut at 2,000 characters. Writes, for tools/c3_head_dump.cpp's C3_HEAD_REPLY:
  <out>/prompts.txt (the model's own template is applied by the tool), <out>/prompts-deepseek-a.txt (memo-09's prompt a,
  rendered), <out>/replies.txt (no leading space: SentencePiece vocabularies add their own space prefix) and
  <out>/replies-sp.txt (one leading space, for byte-level BPE vocabularies, as a reply follows "Assistant:").
usage: python3 -I -B tom_t23_data.py <download dir> <out dir> [N per source = 1500]"""
import gzip, json, os, random, sys

esc = lambda s: s.replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t')


def oasst(path):
    for line in gzip.open(path, 'rt'):
        t = json.loads(line)['prompt']
        if t.get('lang') != 'en' or t.get('deleted'): continue
        reps = [r for r in t.get('replies', []) if r.get('role') == 'assistant' and not r.get('deleted') and r.get('rank') == 0]
        if reps: yield t['text'].strip(), reps[0]['text'].strip()


def dolly(path):
    for line in open(path):
        d = json.loads(line)
        p = d['instruction'].strip() + ('\n\n' + d['context'].strip() if d['context'].strip() else '')
        yield p, d['response'].strip()


def build(dl, out, n):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../lab/c3/head/prompts')
    held = set(l.rstrip('\n') for f in ('eval.txt', 'official.txt') for l in open(os.path.join(root, f)))
    pairs, dropped = [], 0
    for src in (list(oasst(os.path.join(dl, 'oasst1/2023-04-12_oasst_ready.trees.jsonl.gz'))),
                list(dolly(os.path.join(dl, 'dolly/databricks-dolly-15k.jsonl')))):
        keep = [(p, r) for p, r in src if p and r and esc(p) not in held]
        dropped += len(src) - len(keep)
        random.Random(23).shuffle(keep)
        pairs += keep[:n]
    random.Random(24).shuffle(pairs)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'prompts.txt'), 'w') as fp, open(os.path.join(out, 'prompts-deepseek-a.txt'), 'w') as fa, \
            open(os.path.join(out, 'replies.txt'), 'w') as fr, open(os.path.join(out, 'replies-sp.txt'), 'w') as fs:
        for p, r in pairs:
            fp.write(esc(p) + '\n'); fa.write('<s>User: ' + esc(p) + '\\n\\nAssistant:\n'); fr.write(esc(r[:2000]) + '\n'); fs.write(esc(' ' + r[:2000]) + '\n')
    return len(pairs), dropped


def selftest():
    assert esc('a\nb\\c\t') == 'a\\nb\\\\c\\t'
    print('selftest ok')


if __name__ == '__main__':
    selftest()
    n, d = build(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1500)
    print(f'{n} pairs written; {d} dropped (empty or equal to a held-out prompt)')
