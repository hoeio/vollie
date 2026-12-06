"""memo-17 (Ebony): host screens for exact-greedy head shortcuts. All numbers *host*.
usage: python3 -I ebony_headscreen.py <gguf-py dir> <model.gguf> <dump prefix> [max_rows]
1) certified bounds: Cauchy-Schwarz tail bound in the best basis, and centroid+radius (CSV-Decode style): share of rows that survive
2) low-rank screen (basis fitted on the first half of the dump rows, scored on the second half): is the exact argmax in the screen's top-M?
"""
import sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader
from gguf.quants import dequantize
r = GGUFReader(sys.argv[2])
t = [x for x in r.tensors if x.name == 'output.weight'][0]
print('start', time.strftime('%T'), flush=True)
W = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(int(t.shape[1]), int(t.shape[0]))
nv, d = W.shape
print('dequantised', time.strftime('%T'), flush=True)
rows = np.fromfile(sys.argv[3] + '.rows', dtype=np.int32).reshape(-1, 4)
H = np.asarray(np.memmap(sys.argv[3] + '.h16', dtype=np.float16, mode='r', shape=(len(rows), d)), dtype=np.float32)
mx = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
rng = np.random.default_rng(0)
perm = rng.permutation(len(H))
fit, test = perm[:len(H)//2], perm[len(H)//2:][:mx]
Ht = H[test]
L = Ht @ W.T                                   # exact (dequantised) logits, test x vocab
top = L.argmax(1); l1 = L.max(1)
part = np.partition(L, -2, axis=1); l2 = part[:, -2]
wn = np.linalg.norm(W, axis=1); hn = np.linalg.norm(Ht, axis=1)
print(f'vocab {nv} dim {d} test rows {len(test)}; top1 logit med {np.median(l1):.2f}, top1-top2 med {np.median(l1-l2):.3f}, '
      f'top1-median logit med {np.median(l1-np.median(L,1)):.2f}; |w| med {np.median(wn):.3f}, |h| med {np.median(hn):.2f}, '
      f'|w||h| med {np.median(wn)*np.median(hn):.1f}; cos(top1) med {np.median(l1/(wn[top]*hn)):.3f}')
# bases: (a) eigenvectors of the calibration second moment of h (fit half), (b) right singular vectors of W
ev, Vh = np.linalg.eigh((H[fit].T @ H[fit]).astype(np.float64)); Vh = Vh[:, ::-1].astype(np.float32)
print('eigh h', time.strftime('%T'), flush=True)
ew, Vw = np.linalg.eigh((W.T @ W).astype(np.float64)); Vw = Vw[:, ::-1].astype(np.float32)
print('eigh w', time.strftime('%T'), flush=True)
for name, V in (('h-basis', Vh), ('W-basis', Vw)):
    WV = W @ V; HV = Ht @ V
    for k in (256, 512, 1024, 2048):
        S = HV[:, :k] @ WV[:, :k].T                         # screen logits
        # certified: tail bound per row
        wt = np.linalg.norm(WV[:, k:], axis=1); ht = np.linalg.norm(HV[:, k:], axis=1)
        ub = S + ht[:, None] * wt[None, :]; lb = (S - ht[:, None] * wt[None, :]).max(1)
        surv = (ub >= lb[:, None]).mean()
        e_h = 1 - (ht**2 / hn**2)
        out = [f'{name} k={k}: h energy kept med {np.median(e_h):.3f}; certified survivors {surv*100:.1f} % of rows;']
        s1 = (S.argmax(1) == top).mean()
        out.append(f'screen top-1 = exact {s1:.4f};')
        for M in (16, 64, 256):
            idx = np.argpartition(S, -M, axis=1)[:, -M:]
            out.append(f'in top-{M} {(idx == top[:, None]).any(1).mean():.4f}')
        print(' '.join(out), flush=True)
# int8 screen in the h-basis at k=256 and 512 (per-row scale for W V, per-vector scale for h V): what a runtime would run
for k in (256, 512):
    WV = (W @ Vh[:, :k]); HV = Ht @ Vh[:, :k]
    sw = np.abs(WV).max(1, keepdims=True) / 127; Wq = np.round(WV / sw)
    sh = np.abs(HV).max(1, keepdims=True) / 127; Hq = np.round(HV / sh)
    S = (Hq @ Wq.T) * sw.T
    out = [f'int8 h-basis k={k}: top-1 = exact {(S.argmax(1) == top).mean():.4f};']
    for M in (16, 64, 256):
        idx = np.argpartition(S, -M, axis=1)[:, -M:]
        out.append(f'in top-{M} {(idx == top[:, None]).any(1).mean():.4f}')
    print(' '.join(out), flush=True)
# centroid + radius (CSV-Decode style): spherical k-means on W rows, C clusters, 8 iterations
C = 2048
cent = W[rng.choice(nv, C, replace=False)].copy()
for it in range(8):
    d2 = (W**2).sum(1)[:, None] - 2 * W @ cent.T + (cent**2).sum(1)[None, :]
    a = d2.argmin(1)
    o = np.argsort(a, kind='stable'); cnt = np.bincount(a, minlength=C); st = np.concatenate(([0], np.cumsum(cnt)[:-1]))
    nz = cnt > 0
    sums = np.add.reduceat(W[o], st[nz], axis=0)
    cent[nz] = sums / cnt[nz][:, None]
    print('kmeans it', it, time.strftime('%T'), flush=True)
rad = np.zeros(C, np.float32); dist = np.linalg.norm(W - cent[a], axis=1)
np.maximum.at(rad, a, dist)
ubc = Ht @ cent.T + hn[:, None] * rad[None, :]        # upper bound of any logit in the cluster
survc = (ubc >= l1[:, None])                           # even knowing the true top-1 logit as the threshold
cnt = np.bincount(a, minlength=C)
print(f'centroid+radius C={C}: radius med {np.median(rad):.3f} (|w| med {np.median(wn):.3f}); clusters surviving {survc.mean()*100:.1f} %, rows surviving {(survc*cnt[None,:]).sum(1).mean()/nv*100:.1f} %')
