# E6 screen (*host*): how many distinct fp16 block scales does each Q4_0 tensor hold? (a lossless index needs ceil(log2(n)) bits)
import os, sys, numpy as np
sys.path.append(os.path.expanduser('~/.pyenv/versions/3.8.12/lib/python3.8/site-packages'))
import gguf
r = gguf.GGUFReader(sys.argv[1]); ns = []; tot = 0; bits = 0.0; ent = 0.0
for t in r.tensors:
    if t.tensor_type != gguf.GGMLQuantizationType.Q4_0: continue
    d = np.asarray(t.data).reshape(-1, 18)[:, :2].copy().view(np.uint16).ravel()
    u, c = np.unique(d, return_counts=True); p = c / c.sum()
    ns.append(len(u)); tot += d.size; bits += d.size * np.ceil(np.log2(len(u))); ent += d.size * float(-(p * np.log2(p)).sum())
ns = np.array(ns)
print(f'{os.path.basename(sys.argv[1])}: Q4_0 tensors {len(ns)}  distinct fp16 scales per tensor: min {ns.min()} median {int(np.median(ns))} max {ns.max()}'
      f'  tensors with <= 4096: {int((ns <= 4096).sum())}, <= 8192: {int((ns <= 8192).sum())}'
      f'  mean index bits (fixed width per tensor) {bits / tot:.2f}  entropy of the scale {ent / tot:.2f} bits  blocks {tot}')
