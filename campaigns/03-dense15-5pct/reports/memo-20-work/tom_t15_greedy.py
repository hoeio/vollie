#!/usr/bin/env python3
"""memo-20 T15, Tom: the greedy page. Stock against E3 (VOLLIE_ATT_SKIP) greedy replies on the prompt set, from
tom_t15_queue.sh's dumps (lab/c3/t15/greedy/<model>-{stock,e3}.rows). Prints per subject: prompts with identical replies,
the share of reply tokens equal position by position, the median first divergence step; then N prompts' texts side by side.
Every number is *host*. usage: <python> -I -B tom_t15_greedy.py <repo root> [N texts = 4]"""
import os, sys
import numpy as np


def b2u():                                        # GPT-2 byte-level BPE alphabet
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def detok(vocab, kind, ids):
    if kind == 'gpt2':
        m = b2u()
        return bytes(m.get(ch, 63) for t in ids for ch in vocab[t]).decode('utf-8', 'replace')
    out = bytearray()
    for t in ids:
        p = vocab[t]
        if p.startswith('<0x') and p.endswith('>') and len(p) == 6: out.append(int(p[3:5], 16))
        else: out += p.replace('▁', ' ').encode()
    return out.decode('utf-8', 'replace')


def replies(path):
    r = np.fromfile(path, np.int32).reshape(-1, 4); out = {}
    for p in np.unique(r[:, 0]):
        x = r[r[:, 0] == p]; out[int(p)] = x[np.argsort(x[:, 1]), 2].tolist()
    return out


def compare(a, b):
    same = eqtok = tot = 0; firsts = []
    for p in a:
        x, y = a[p], b.get(p, [])
        same += x == y
        n = min(len(x), len(y)); eqtok += sum(i == j for i, j in zip(x[:n], y[:n])); tot += max(len(x), len(y))
        d = next((i for i in range(n) if x[i] != y[i]), n if len(x) == len(y) else n)
        firsts.append(d)
    return same, len(a), eqtok / max(tot, 1), float(np.median(firsts))


def selftest():
    assert compare({0: [1, 2, 3]}, {0: [1, 2, 4]}) == (0, 1, 2 / 3, 2.0)
    assert detok(['a', '▁b', '<0x41>'], 'llama', [0, 1, 2]) == 'a bA'
    assert detok(['Ġhi'], 'gpt2', [0]) == ' hi'


def main():
    selftest()
    R = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    sys.path.append(os.path.expanduser('~/.pyenv/versions/3.8.12/lib/python3.8/site-packages')); import gguf
    for m, k in (('yi15-6b', '5,15'), ('llama2-7b', '13,30'), ('deepseek7b', '15,26')):
        d = os.path.join(R, 'lab/c3/t15/greedy')
        a, b = replies(f'{d}/{m}-stock.rows'), replies(f'{d}/{m}-e3.rows')
        same, n, eq, med = compare(a, b)
        print(f'\n== {m}, VOLLIE_ATT_SKIP={k}: identical replies {same} of {n}; tokens equal position by position {eq:.3f}; '
              f'median first divergence at reply token {med:.0f}')
        rd = gguf.GGUFReader(os.path.join(R, f'lab/c3/models/{m}-q4_0.gguf'))
        f = rd.fields['tokenizer.ggml.tokens']; vocab = [bytes(f.parts[i]).decode('utf-8', 'replace') for i in f.data]
        f = rd.fields['tokenizer.ggml.model']; kind = bytes(f.parts[f.data[0]]).decode()
        for p in sorted(a)[:N]:
            print(f'-- prompt {p}\n   stock: {detok(vocab, kind, a[p])!r}\n   E3:    {detok(vocab, kind, b.get(p, []))!r}')


if __name__ == '__main__':
    main()
