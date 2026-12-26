#!/usr/bin/env python3
"""memo-34 test 4b (Ebony's split): tau of head + rule T over the first 32 reply tokens of each prompt of the set. *host*.
usage: lab/venv-c3/bin/python -B tau32.py <yi|llama2|deepseek> <head file>"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(f"{HERE}/bonnie_swap34.py").read().rstrip()
assert src.endswith("\nmain()"); hf = sys.argv[2]; sys.argv = [sys.argv[0], sys.argv[1], "-", "x"]
__file__ = f"{HERE}/bonnie_swap34.py"; exec(src[:-len("main()")])
with torch.no_grad():
    E, Wt = T.load_base(); sd = torch.load(hf, map_location="cpu", weights_only=True); sd = sd.get("state", sd); H = {k: v.float() for k, v in sd.items() if torch.is_tensor(v)}
    for name in ("set", "official", "phone"):
        seqs, ptok = T.load_dump(f"{T.D21}/{name}-nosys"); full = []; first = []
        for p, (ar, A) in seqs.items():
            r = np.where(ar[:, 1] >= 0)[0]; y = ar[r, 4]; h = torch.from_numpy(A[r].astype(np.float32)); e = E[torch.as_tensor(y.astype(np.int64))]
            g = ((h + torch.nn.functional.silu(h @ H["W"].T + e @ H["Wt"].T + H["b"])) @ Wt.T).argmax(1).numpy()[:-1]
            g = np.array([c if n >= 2 else x for x, (n, c) in zip(g, matches(ptok[p], y[:-1].tolist()))]); hit = (g == y[1:]).tolist()
            full.append(hit); first.append(hit[:31])
        t = np.array([tau([h]) for h in first if len(h) == 31])
        print(f"{subj} {os.path.basename(hf)} {name:8s}: tau all {tau(full):.3f} | first 32 pooled {tau(first):.3f}" + (f" | per prompt n {len(t)}: min {t.min():.3f}, quartiles {np.quantile(t,.25):.3f} {np.median(t):.3f} {np.quantile(t,.75):.3f}, max {t.max():.3f}, sd {t.std(ddof=1):.3f}; share >= 1.37: {(t>=1.37).mean():.2f}, >= 1.64: {(t>=1.64).mean():.2f}" if len(t) > 1 else ""), flush=True)
