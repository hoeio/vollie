#!/usr/bin/env python3
"""memo-21 (Ebony) V2: does a richer training target lift the guess head at the SAME data? Host only, CPU only.
The head's shape is Tom's `tok` block, unchanged: g = h + SiLU(W h + Wt E[y_j] + b), then the served head (frozen).
Arms, same pairs, same steps, same seed:
  hard  cross-entropy on the greedy token of row j+1 (tools/c3_head_train.py's loss; the reference)
  kd    hard + KL to the model's own distribution at row j+1, softmax(head(h_{j+1})): the dump already holds h_{j+1}
  fr    hard + regression of g onto h_{j+1} (EAGLE's feature loss), normalised by the target's mean square
The loss runs on a shortlist of the K most frequent training targets (Tom: argmax inside 8,192 is within 0.01 of the
full vocabulary); scoring is the full-vocabulary argmax in fp32. Every number printed is *host*; a comparison between
arms at equal data, not a head to ship.
  lab/venv-c3/bin/python -I -B ebony_kd21.py <subject dir under lab/c3/head/m19> <model.gguf> [pairs 100000] [epochs 2]"""
import os, sys, time
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../.."))
sys.path.insert(0, os.path.join(REPO, "tools")); sys.path.insert(0, os.path.join(REPO, "lab/llama.cpp-c3/gguf-py"))

def kd_loss(zs, zt):
    import torch.nn.functional as F
    return F.kl_div(F.log_softmax(zs, 1), F.softmax(zt, 1), reduction="batchmean")

def demo():
    import torch
    z = torch.tensor([[2.0, 0.0, -1.0]])
    assert abs(kd_loss(z, z).item()) < 1e-6 and kd_loss(z, z.flip(1)).item() > 0.1

def main():
    import torch, gguf
    from c3_head_train import load_dump, pairs, tau
    demo()
    torch.set_num_threads(6); torch.manual_seed(0)
    d = os.path.join(REPO, "lab/c3/head/m19", sys.argv[1]); model = sys.argv[2]
    n_pairs = int(sys.argv[3]) if len(sys.argv) > 3 else 100000; epochs = float(sys.argv[4]) if len(sys.argv) > 4 else 2
    K, BS, LR = 8192, 256, 1e-3
    rd = gguf.GGUFReader(model)
    ow = next((t for t in rd.tensors if t.name == "output.weight"), None) or next(t for t in rd.tensors if t.name == "token_embd.weight")
    Wh = torch.from_numpy(gguf.quants.dequantize(ow.data, ow.tensor_type).astype(np.float32))
    et = next(t for t in rd.tensors if t.name == "token_embd.weight")
    E = Wh if et.name == ow.name else torch.from_numpy(gguf.quants.dequantize(et.data, et.tensor_type).astype(np.float16))
    n_vocab, n_embd = Wh.shape
    rows, H = load_dump(os.path.join(d, "train"), n_embd)
    ja, jb = pairs(rows)
    prompts = np.unique(rows[ja, 0]); rng = np.random.default_rng(0)
    held = set(rng.choice(prompts, size=max(1, int(len(prompts) * 0.05)), replace=False).tolist())   # Tom's held-out prompts
    mh = np.isin(rows[ja, 0], list(held))
    tr_a, tr_b = ja[~mh][:n_pairs], jb[~mh][:n_pairs]; ho_a, ho_b = ja[mh][:3000], jb[mh][:3000]
    tok = rows[:, 2].astype(np.int64)
    short = np.argsort(-np.bincount(tok[tr_b], minlength=n_vocab), kind="stable")[:K]
    pos = np.full(n_vocab, -1, np.int64); pos[short] = np.arange(K)
    Ws = Wh[torch.from_numpy(short)].contiguous()
    nxt = dict(zip(ja.tolist(), jb.tolist()))
    get = lambda idx: torch.from_numpy(np.asarray(H[np.sort(idx)], dtype=np.float32))
    evals = {"held-out": (rows, H, ho_a, ho_b)}
    for name, f in (("set", "eval"), ("official", "official"), ("phone", "phoneoff")):
        r, h = load_dump(os.path.join(d, f), n_embd); a, b = pairs(r); evals[name] = (r, h, a, b)
    print(f"{sys.argv[1]}: vocab {n_vocab}, train pairs {len(tr_a)}, shortlist {K} covers {np.mean(pos[tok[tr_b]] >= 0):.3f} of targets, epochs {epochs}", flush=True)
    steps = int(len(tr_a) * epochs / BS)
    perm = np.concatenate([np.random.default_rng(1).permutation(len(tr_a)) for _ in range(int(np.ceil(epochs)))])
    out = {}
    for arm in ("hard", "kd", "fr"):
        W = torch.zeros(n_embd, n_embd, requires_grad=True); Wt = torch.zeros(n_embd, n_embd, requires_grad=True); b = torch.zeros(n_embd, requires_grad=True)
        block = lambda x, y: x + torch.nn.functional.silu(x @ W.T + E[torch.as_tensor(y)].float() @ Wt.T + b)
        opt = torch.optim.AdamW([W, Wt, b], lr=LR, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
        t0 = time.time()
        for st in range(steps):
            sel = np.sort(perm[st * BS:(st + 1) * BS]); ia, ib = tr_a[sel], tr_b[sel]
            x = torch.from_numpy(np.asarray(H[ia], dtype=np.float32)); g = block(x, tok[ia])
            zs = g @ Ws.T
            y = torch.from_numpy(pos[tok[ib]]); m = y >= 0
            loss = torch.nn.functional.cross_entropy(zs[m], y[m])
            if arm != "hard":
                hn = torch.from_numpy(np.asarray(H[ib], dtype=np.float32))
                loss = loss + (kd_loss(zs, hn @ Ws.T) if arm == "kd" else ((g - hn) ** 2).mean() / (hn ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if st in (0, 20) or st % 200 == 0: print(f"  {arm} step {st}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f} s", flush=True)
        res = {}
        with torch.no_grad():
            for name, (r, h, a, bb) in evals.items():
                hit = {}
                for s in range(0, len(a), 512):
                    ia = a[s:s + 512]; o = np.argsort(ia); ia, ib = ia[o], bb[s:s + 512][o]
                    gi = (block(torch.from_numpy(np.asarray(h[ia], dtype=np.float32)), r[ia, 2].astype(np.int64)) @ Wh.T).argmax(1).numpy()
                    hit.update(zip(ia.tolist(), (gi == r[ib, 2]).tolist()))
                res[name] = (float(np.mean(list(hit.values()))), tau(r, hit) if name != "held-out" else float("nan"), len(hit))
        out[arm] = res
        print(f"{sys.argv[1]} {arm:4s}: " + "; ".join(f"{k} top-1 {v[0]:.3f} tokens/pass {v[1]:.3f} (n {v[2]})" for k, v in res.items()) + f"; {time.time() - t0:.0f} s", flush=True)
    for arm in ("kd", "fr"):
        print(f"{sys.argv[1]} {arm} - hard: " + "; ".join(f"{k} {out[arm][k][0] - out['hard'][k][0]:+.3f}" for k in out["hard"]))

if __name__ == "__main__":
    main()
