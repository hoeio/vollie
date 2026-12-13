"""memo-22 (Bonnie): two short host checks on files that already exist. Every number printed is *host*.
 A. Does T24's Llama-2 layer care about the precision of its input states (int8 / 4-bit storage)?
 B. On human text (T24's held-out), how does its top-1 split by whether the fed token was the model's own argmax
    (on-policy, the only case a greedy decode produces) or not?
  python -I -B bonnie_q22.py <repo> <gguf-py dir>
"""
import os, sys
import numpy as np, torch
repo, G = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(repo, 'tools'))
import c3_eagle_train as T
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
E, W, ff = T.load_base(G, os.path.join(repo, 'lab/c3/models/llama2-7b-q4_0.gguf'))
E, W = E.to(dev), W.to(dev); d = E.shape[1]
net = T.Draft(d, ff); net.load_eagle(torch.load(os.path.join(repo, 'lab/c3/head/m21/llama2-t24/draft.pt'), weights_only=True))
net = net.to(dev).eval()

def q_row(f, bits):                       # one scale per row (max abs)
    m = 2 ** (bits - 1) - 1; s = f.abs().amax(1, keepdim=True) / m
    return (f / s).round().clamp(-m, m) * s
def q_dim(f, bits, sd):                   # one scale per dimension (fixed, 8 sd), saturating
    m = 2 ** (bits - 1) - 1; s = 8 * sd / m
    return (f / s).round().clamp(-m, m) * s

def seqs_held():
    ar, A, seqs = T.load_train(os.path.join(repo, 'lab/c3/t24/held'), d)
    for s, e, p in seqs:
        f, nxt, j = T.batch(ar, A, s, e, p, dev)
        yield f, nxt, j, torch.from_numpy(ar[s:e, 2].astype(np.int64)).to(dev)
def seqs_set():
    pre = os.path.join(repo, 'lab/c3/head/m21/llama2/set-nosys')
    ar = np.fromfile(pre + '.arows', np.int32).reshape(-1, 5); A = np.fromfile(pre + '.a16', np.float16).reshape(len(ar), -1)
    for p in np.unique(ar[:, 0]):
        i = np.where(ar[:, 0] == p)[0]; a = ar[i]
        r = np.where(a[:, 1] >= 0)[0][:-1]                    # reply rows that have a next reply row
        yield (torch.from_numpy(A[i].astype(np.float32)).to(dev), torch.from_numpy(a[:, 4].astype(np.int64)).to(dev),
               torch.from_numpy(r).to(dev), torch.from_numpy(a[:, 2].astype(np.int64)).to(dev))

def run(name, gen):
    data = list(gen())
    allf = torch.cat([x[0] for x in data]); sd = allf.std(0, keepdim=True)
    print(f'\n{name}: {len(data)} sequences, {sum(len(x[2]) for x in data)} scored positions, {len(allf)} rows; '
          f'state rms {float(allf.pow(2).mean().sqrt()):.3f}, mean row max-abs {float(allf.abs().amax(1).mean()):.2f}')
    L = np.mean([len(x[0]) for x in data]); print(f'  EAGLE input noise at the mean length {L:.0f}: uniform +-{0.1 * 512 / L:.3f}, rms {0.2 * 512 / L / 12 ** 0.5:.3f}')
    Q = {'fp16': lambda f: f, 'int8 per row': lambda f: q_row(f, 8), 'int8 per dim': lambda f: q_dim(f, 8, sd),
         '4-bit per row': lambda f: q_row(f, 4), '4-bit per dim': lambda f: q_dim(f, 4, sd)}
    for qn, q in Q.items():
        ok = n = keep = err = tot = 0; on = [0, 0]; off = [0, 0]
        with torch.no_grad():
            for f, nxt, j, am in data:
                fq = q(f); out = net(E[nxt], fq)
                g = (out[j] @ W.T).argmax(1); t = (f[j + 1] @ W.T).argmax(1)
                hit = (g == t); ok += int(hit.sum()); n += len(j)
                keep += int(((fq[j + 1] @ W.T).argmax(1) == t).sum())           # does the stored state keep its own argmax?
                err += float((fq - f).pow(2).sum()); tot += f.numel()
                m = nxt[j] == am[j]                                              # fed token = the model's argmax at j
                on[0] += int(hit[m].sum()); on[1] += int(m.sum()); off[0] += int(hit[~m].sum()); off[1] += int((~m).sum())
        s = f'  {qn:14s}: layer top-1 {ok / n:.4f}; stored state keeps its argmax {keep / n:.4f}; error rms {(err / tot) ** 0.5:.4f}'
        if qn == 'fp16': s += f'\n    split (fp16): on-policy {on[0] / max(on[1], 1):.4f} over {on[1]} ({on[1] / n:.3f} of positions); off-policy {off[0] / max(off[1], 1):.4f} over {off[1]}'
        print(s, flush=True)

run("T24 held-out (human text, teacher-forced; T23's 88 sequences)", seqs_held)
run('the set, no system prompt (the model\'s own greedy replies)', seqs_set)
