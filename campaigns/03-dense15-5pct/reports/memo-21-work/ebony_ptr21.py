#!/usr/bin/env python3
"""memo-21 (Ebony) V3: a guess head that is TOLD the copy candidate. Host only, CPU only; every number is *host*.
Rule T and V1 choose between the head's guess and the copy candidate from outside. Here the `tok` block gets the
candidate as an input and learns the choice:
    g = h + SiLU(W h + Wt E[y_j] + Wc E[c_j] + B[n_j] + b)      c_j = successor of the longest earlier match of the
                                                                context's suffix (zero if none), n_j = its length (0..8)
Arms at the same pairs, steps and seed: `hard` (Tom's block and loss) and `ptr` (the same plus Wc and B).
Scored: top-1 and tokens per pass of each arm alone, of each with rule T on top (copy when the match is >= 2), and the
either-is-right ceiling of the hard arm.
  lab/venv-c3/bin/python -I -B ebony_ptr21.py <subject> <model.gguf> [pairs 100000] [epochs 2]"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(REPO, "tools")); sys.path.insert(0, os.path.join(REPO, "lab/llama.cpp-c3/gguf-py")); sys.path.insert(0, HERE)
NMAX = 8

def matches(prompt, y):
    """for every row j: (match length, copy candidate or -1), the same answer as ebony_fuse21.match(prompt + y[:j+1])."""
    ctx = list(prompt); last = [dict() for _ in range(NMAX + 1)]      # last[n][n-gram] = index of its newest successor
    def push(e):                                                     # register the n-grams that end just before index e
        for n in range(1, min(NMAX, e) + 1): last[n][tuple(ctx[e - n:e])] = e
    for e in range(1, len(ctx)): push(e)
    out = []
    for tok in y:
        ctx.append(int(tok)); m = len(ctx)
        if m >= 2: push(m - 1)
        r = (0, -1)
        for n in range(min(NMAX, m - 1), 0, -1):
            e = last[n].get(tuple(ctx[m - n:m]))
            if e is not None: r = (n, ctx[e]); break
        out.append(r)
    return out

def demo():
    from ebony_fuse21 import match
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = rng.integers(0, 6, 30).tolist(); y = rng.integers(0, 6, 40).tolist()
        for j, (n, c) in enumerate(matches(p, y)):
            n0, c0, _ = match(p + y[:j + 1]); assert (n, c) == (n0, -1 if c0 is None else c0), (j, n, c, n0, c0)

def main():
    import torch, gguf
    from c3_head_train import load_dump, pairs, tau
    demo()
    torch.set_num_threads(6); torch.manual_seed(0)
    subj, model = sys.argv[1], sys.argv[2]; d = os.path.join(REPO, "lab/c3/head/m19", subj)
    n_pairs = int(sys.argv[3]) if len(sys.argv) > 3 else 100000; epochs = float(sys.argv[4]) if len(sys.argv) > 4 else 2
    K, BS, LR = 8192, 256, 1e-3
    rd = gguf.GGUFReader(model)
    ow = next((t for t in rd.tensors if t.name == "output.weight"), None) or next(t for t in rd.tensors if t.name == "token_embd.weight")
    Wh = torch.from_numpy(gguf.quants.dequantize(ow.data, ow.tensor_type).astype(np.float32))
    et = next(t for t in rd.tensors if t.name == "token_embd.weight")
    E = Wh if et.name == ow.name else torch.from_numpy(gguf.quants.dequantize(et.data, et.tensor_type).astype(np.float16))
    n_vocab, n_embd = Wh.shape

    def copies(prefix, rows, need=None):
        raw = np.fromfile(prefix + ".ptok", dtype=np.int32); ptok, i = {}, 0
        while i < len(raw):
            p, n = int(raw[i]), int(raw[i + 1]); ptok[p] = raw[i + 2:i + 2 + n].tolist(); i += 2 + n
        ml = np.zeros(len(rows), np.int64); cc = np.full(len(rows), -1, np.int64)
        order = np.lexsort((rows[:, 1], rows[:, 0])); r = rows[order]; cut = np.flatnonzero(np.diff(r[:, 0])) + 1
        for seg in np.split(order, cut):
            p = int(rows[seg[0], 0])
            if need is not None and p not in need: continue
            for idx, (n, c) in zip(seg, matches(ptok[p], rows[seg, 2].tolist())): ml[idx] = n; cc[idx] = c
        return ml, cc

    rows, H = load_dump(os.path.join(d, "train"), n_embd)
    ja, jb = pairs(rows)
    prompts = np.unique(rows[ja, 0]); rng = np.random.default_rng(0)
    held = set(rng.choice(prompts, size=max(1, int(len(prompts) * 0.05)), replace=False).tolist())
    mh = np.isin(rows[ja, 0], list(held))
    tr_a, tr_b = ja[~mh][:n_pairs], jb[~mh][:n_pairs]
    tok = rows[:, 2].astype(np.int64)
    t0 = time.time(); ml, cc = copies(os.path.join(d, "train"), rows, set(rows[tr_a, 0].tolist()))
    print(f"{subj}: train pairs {len(tr_a)}; copy candidates in {time.time() - t0:.0f} s; rows with a match {np.mean(ml[tr_a] > 0):.3f}, "
          f"copy right there {np.mean(cc[tr_a][ml[tr_a] > 0] == tok[tr_b][ml[tr_a] > 0]):.3f}", flush=True)
    short = np.argsort(-np.bincount(tok[tr_b], minlength=n_vocab), kind="stable")[:K]
    pos = np.full(n_vocab, -1, np.int64); pos[short] = np.arange(K); Ws = Wh[torch.from_numpy(short)].contiguous()
    evals = {}
    for name, f in (("set", "eval"), ("official", "official"), ("phone", "phoneoff")):
        r, h = load_dump(os.path.join(d, f), n_embd); a, b = pairs(r); evals[name] = (r, h, a, b) + copies(os.path.join(d, f), r)
    steps = int(len(tr_a) * epochs / BS)
    perm = np.concatenate([np.random.default_rng(1).permutation(len(tr_a)) for _ in range(int(np.ceil(epochs)))])
    emb = lambda ids: E[torch.as_tensor(np.maximum(ids, 0))].float() * torch.as_tensor(ids >= 0).float()[:, None]
    guess = {}
    for arm in ("hard", "ptr"):
        W = torch.zeros(n_embd, n_embd, requires_grad=True); Wt = torch.zeros(n_embd, n_embd, requires_grad=True); b = torch.zeros(n_embd, requires_grad=True)
        Wc = torch.zeros(n_embd, n_embd, requires_grad=(arm == "ptr")); Bn = torch.zeros(NMAX + 1, n_embd, requires_grad=(arm == "ptr"))
        def block(x, y, n, c):
            lin = x @ W.T + emb(y) @ Wt.T + b
            if arm == "ptr": lin = lin + emb(c) @ Wc.T + Bn[torch.as_tensor(n)]
            return x + torch.nn.functional.silu(lin)
        opt = torch.optim.AdamW([W, Wt, b] + ([Wc, Bn] if arm == "ptr" else []), lr=LR, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
        t0 = time.time()
        for st in range(steps):
            sel = np.sort(perm[st * BS:(st + 1) * BS]); ia, ib = tr_a[sel], tr_b[sel]
            zs = block(torch.from_numpy(np.asarray(H[ia], dtype=np.float32)), tok[ia], ml[ia], cc[ia]) @ Ws.T
            y = torch.from_numpy(pos[tok[ib]]); m = y >= 0
            loss = torch.nn.functional.cross_entropy(zs[m], y[m])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if st % 200 == 0: print(f"  {arm} step {st}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f} s", flush=True)
        with torch.no_grad():
            for name, (r, h, a, bb, eml, ecc) in evals.items():
                g = np.full(len(r), -1, np.int64)
                for s in range(0, len(a), 512):
                    ia = np.sort(a[s:s + 512])
                    g[ia] = (block(torch.from_numpy(np.asarray(h[ia], dtype=np.float32)), r[ia, 2].astype(np.int64), eml[ia], ecc[ia]) @ Wh.T).argmax(1).numpy()
                guess[(arm, name)] = g
    print(f"\n{subj}, {len(tr_a)} pairs, {epochs} epochs: top-1 | tokens per pass (*host*)")
    for name, (r, h, a, bb, eml, ecc) in evals.items():
        truth = r[bb, 2]
        def sc(g): hit = g == truth; return f"{hit.mean():.3f} | {tau(r, dict(zip(a.tolist(), hit.tolist()))):.3f}"
        gh, gp = guess[("hard", name)][a], guess[("ptr", name)][a]; ruleT = lambda g: np.where(eml[a] >= 2, ecc[a], g)
        either = np.where((gh == truth) | (ecc[a] == truth), truth, gh)
        print(f"  {name:8s} hard {sc(gh)}; hard + rule T {sc(ruleT(gh))}; ptr {sc(gp)}; ptr + rule T {sc(ruleT(gp))}; hard-or-copy ceiling {sc(either)}; n {len(a)}")

if __name__ == "__main__":
    main()
