#!/usr/bin/env python3
"""memo-25 (Ebony): how unequal are the column norms of the served Q4_0 weights? *host*, weights only (no model run).
A weight-informed score |x_j| c_j (WINA) differs from |x_j| (TEAL) only as far as c_j = ||W[:, j]|| varies over the columns j
of one input. Prints, per input group, the coefficient of variation of c over columns (median and range over sampled layers);
for a shared input (gate|up, q|k|v) c is the norm over the stacked readers. k and v are left out on the MHA models (dense).
Run: python3 -I -B ebony_cnorm25.py <repo root>"""
import sys, os, numpy as np, gguf
from gguf.quants import dequantize
G = {"qkv": ["attn_q", "attn_k", "attn_v"], "o": ["attn_output"], "gu": ["ffn_gate", "ffn_up"], "down": ["ffn_down"]}
for lab, m, mha in (("Yi", "yi15-6b", False), ("Llama-2", "llama2-7b", True), ("DeepSeek", "deepseek7b", True)):
    r = gguf.GGUFReader(os.path.join(sys.argv[1], "lab/c3/models/%s-q4_0.gguf" % m)); T = {t.name: t for t in r.tensors}
    nl = 1 + max(int(n.split(".")[1]) for n in T if n.startswith("blk.")); out = []
    for g, ws in G.items():
        ws = [w for w in ws if not (mha and w in ("attn_k", "attn_v"))]; cv = []
        for l in range(0, nl, 5):
            c2 = 0
            for w in ws:
                t = T["blk.%d.%s.weight" % (l, w)]; W = dequantize(t.data, t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0])); c2 = c2 + (W.astype(np.float32) ** 2).sum(0)
            c = np.sqrt(c2); cv.append(c.std() / c.mean())
        out.append("%s CV median %.3f (min %.3f, max %.3f)" % (g, np.median(cv), min(cv), max(cv)))
    print("%s (layers 0, 5, ... of %d): " % (lab, nl) + "; ".join(out), flush=True)
