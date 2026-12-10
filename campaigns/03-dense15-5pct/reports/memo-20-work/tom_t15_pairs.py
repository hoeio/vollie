"""memo-20 T15, Tom: from a singles screen (ebony_att20.py output with Aall), the non-adjacent pairs of the six best single layers
from layer 2 on, as ebony_att20.py's variant list (A<i>-<j>,...). usage: python3 -I -B tom_t15_pairs.py <singles.out>"""
import re, sys
from itertools import combinations


def best_pairs(text, k=6):
    r = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r'^A(\d+)\s+PPL\s+\S+\s+ratio to dense ([\d.]+)', text, re.M)}
    top = sorted((l for l in r if l >= 2), key=lambda l: r[l])[:k]
    return [f'A{a}-{b}' for a, b in combinations(sorted(top), 2) if b - a > 1]


if __name__ == '__main__':
    assert best_pairs('A2 PPL 1 ratio to dense 0.9\nA3 PPL 1 ratio to dense 0.95\nA9 PPL 1 ratio to dense 1.5\n', 2) == []
    assert best_pairs('A2 PPL 1 ratio to dense 0.9\nA4 PPL 1 ratio to dense 0.95\n', 2) == ['A2-4']
    if len(sys.argv) > 1:
        print(','.join(best_pairs(open(sys.argv[1]).read())))
