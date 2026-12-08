# Entropy of Q4_0 nibbles / scales in a served GGUF (host, read-only). Usage: q4ent.py <gguf-py dir> <file.gguf>
import sys, zlib
sys.path.insert(0, sys.argv[1])
import numpy as np
from gguf import GGUFReader
r = GGUFReader(sys.argv[2])
H = lambda c: float(-(c[c>0]/c.sum() * np.log2(c[c>0]/c.sum())).sum())
tot_w = 0; nib = np.zeros(16); ctx = np.zeros((16,16)); zr = []; nsc = 0; uniq = 0
for t in r.tensors:
    if t.tensor_type.name != 'Q4_0' or 'blk.' not in t.name: continue
    if not any(k in t.name for k in ('blk.0.','blk.8.','blk.16.','blk.24.','blk.31.')): continue
    b = np.asarray(t.data).reshape(-1, 18)
    q = b[:, 2:]
    lo, hi = q & 15, q >> 4
    nib += np.bincount(lo.ravel(), minlength=16) + np.bincount(hi.ravel(), minlength=16)
    # order-1 context: neighbour weight in the row (lo[i], lo[i+1])
    np.add.at(ctx, (lo[:, :-1].ravel()[::7], lo[:, 1:].ravel()[::7]), 1)
    tot_w += q.size * 2
    sc = b[:, :2].copy().view(np.uint16).ravel(); nsc += sc.size; uniq += np.unique(sc).size
    raw = b[: 200000].tobytes(); zr.append(len(zlib.compress(raw, 9)) / len(raw))
assert tot_w > 0
h0 = H(nib); h1 = float(sum(ctx[i].sum()/ctx.sum() * H(ctx[i]) for i in range(16) if ctx[i].sum()))
print(sys.argv[2].split('/')[-1], 'weights sampled %.2e' % tot_w)
print(' nibble entropy order-0 %.3f bits, order-1 (neighbour) %.3f bits' % (h0, h1))
print(' share of exact-zero weights (nibble 8) %.3f' % (nib[8]/nib.sum()))
print(' bpw if nibbles entropy-coded, fp16 scales kept: %.3f (stock 4.5) -> bytes x %.3f' % (h0 + 0.5, (h0 + 0.5)/4.5))
print(' zlib-9 ratio on raw blocks (mean) %.3f ; distinct scales per tensor / blocks %.4f' % (float(np.mean(zr)), uniq/nsc))
