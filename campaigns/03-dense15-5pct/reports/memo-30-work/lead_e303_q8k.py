#!/usr/bin/env python3
"""memo-30 (lead, *host*): why E30-3's check B stopped. The runtime's Q6_K head quantises the state to Q8_K (int8, one scale per 256 values,
-127 / signed largest magnitude, quantize_row_q8_K_ref). ebony_e303.py first used the float state (Yi stopped), then the lead's wrong scale
-128 (DeepSeek stopped), now -127. Prints check B for the three, same limits (0.30 % at every chunk, 0.15 % at the end).
usage (root): python -I -B lead_e303_q8k.py <model> <test dump prefix>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebony_e303 as e
q8k = e.q8k
t = q8k(np.linspace(-2, 1, 256, dtype=np.float32)[None]); assert t.min() == -2 and np.abs(t[0] - np.linspace(-2, 1, 256)).max() <= 1.001 / 127
head = e.load_head('lab/llama.cpp-c3p1/gguf-py', sys.argv[1]); D = e.Dump(sys.argv[2]); rt = e.running(D.nll)
for name, f in (('float state', lambda h: h), ('Q8_K, -128', lambda h: q8k(h, -128.0)), ('Q8_K, -127', q8k)):
    e.q8k = f; out = []
    for c in range(D.n):
        E = head.logits(np.asarray(D.H[c], np.float32)[1:]); tgt = D.tok[c, D.first + 1:D.first + 1 + len(E)]
        out.append(e.lse(E) - E[np.arange(len(E)), tgt])
    out = np.array(out); r = e.running(out); g = np.abs(r / rt - 1)
    print('%-12s largest %.4f %%, end %.4f %%, PPL %.4f against %.4f, largest per-token difference %.4f' % (name, 100 * g.max(), 100 * g[-1], r[-1], rt[-1], np.abs(out - D.nll).max()))
