#!/usr/bin/env python3
"""memo-34 (Bonnie): spend the +5 % perplexity budget on tokens per pass. Host only; every number printed is *host*.
Rule S(lam): the guess d for the next token is a fixed function of the context (head or draft layer, rule T on top). If d is not the
model's most likely token m, and ln(p_m / p_d) <= lam, exchange the two probabilities. The result is a normalised model whose greedy
token is d there. It is applied at every position, drafted or not, so the output does not depend on the pass width, and its
perplexity is measurable like any numerics change. lam = 0 is today's exact rule.
  chat:  acceptance and tokens per pass at width 2 on the memo-19/21 dumps (teacher-forced on the unswapped replies: approximate)
  wiki:  perplexity ratio on wikitext-2 test pieces (second half of each piece), from an every-position dump
usage: lab/venv-c3/bin/python -I -B bonnie_swap34.py <yi|llama2|deepseek> <layer.pt|-> <layer name> [wiki dump prefix]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
MODEL = {"yi": "yi15-6b", "llama2": "llama2-7b", "deepseek": "deepseek7b"}
subj, lpt, lname = sys.argv[1:4]; wiki = sys.argv[4] if len(sys.argv) > 4 else None
os.environ.update(T20_SUBJ=subj, T20_MODEL=f"{REPO}/lab/c3/models/{MODEL[subj]}-q4_0.gguf", GGUF_PY=f"{REPO}/lab/llama.cpp-c3/gguf-py")
if lpt != "-": os.environ["T20_LAYER"] = lpt
sys.path[:0] = [f"{HERE}/../memo-21-work", f"{HERE}/../memo-20-work"]
import numpy as np, torch
import tom_t20_eagle as T
from ebony_fuse21 import match
from ebony_ptr21 import matches
LAMS = (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)

def tau(hits):                                        # hits: one list per reply; hits[j] = guess for token j+1 right
    tok = pas = 0
    for h in hits:
        j, n = 0, len(h) + 1
        while j < n: pas += 1; j += 2 if j < len(h) and h[j] else 1
        tok += n
    return tok / pas
def stats(A, d, W, truth=None):
    """per row: ln(p_m/p_d), p_m, p_d, and the change of -ln p(truth) if the row is swapped"""
    out = []
    for s in range(0, len(A), 1024):
        lp = torch.log_softmax(torch.from_numpy(A[s:s+1024].astype(np.float32)) @ W.T, 1)
        m, im = lp.max(1); dd = torch.as_tensor(d[s:s+1024]); pd = lp.gather(1, dd[:, None])[:, 0]
        r = [m - pd, m.exp(), pd.exp()]
        if truth is not None:
            t = torch.as_tensor(truth[s:s+1024]); r += [torch.where(t == im, m - pd, torch.where(t == dd, pd - m, torch.zeros_like(m))) , -lp.gather(1, t[:, None])[:, 0]]
        out.append(torch.stack(r, 1))
    return torch.cat(out).numpy()
assert abs(tau([[1, 0, 1]]) - 4 / 2) < 1e-9 and tau([[0, 0]]) == 1.0
def head_block(E):
    p = f"{REPO}/lab/c3/head/m19/{subj}/head-tok" + ("3000" if subj == "llama2" else "1500") + ".pt"
    sd = torch.load(p, map_location="cpu", weights_only=True); sd = sd.get("state", sd) if isinstance(sd, dict) else sd
    return {k: v.float() for k, v in sd.items() if torch.is_tensor(v)}
def main():
    E, W = T.load_base(); HB = head_block(E)
    kW, kT, kb = "W", "Wt", "b"; assert {kW, kT, kb} <= set(HB), list(HB)
    def head_guess(A, nxt):
        g = []
        for s in range(0, len(A), 1024):
            h = torch.from_numpy(A[s:s+1024].astype(np.float32)); e = E[torch.as_tensor(nxt[s:s+1024].astype(np.int64))]
            g.append(((h + torch.nn.functional.silu(h @ HB[kW].T + e @ HB[kT].T + HB[kb])) @ W.T).argmax(1).numpy())
        return np.concatenate(g)
    P = T.load_eagle("q4_0")[0] if lpt != "-" else None
    def layer_guess(A, nxt):
        X = torch.cat((E[torch.as_tensor(nxt.astype(np.int64))], torch.from_numpy(A.astype(np.float32))), 1) @ P["fc"].T + P["fcb"]
        return (T.layer(P, X, torch.arange(len(A))) @ W.T).argmax(1).numpy()
    G = {"head": head_guess} | ({lname: layer_guess} if P else {})
    print(f"{subj}: guessers {list(G)}; lam: " + " ".join(f"{l:g}" for l in LAMS))
    with torch.no_grad():
        for name in ("set", "official", "phone"):
            seqs, ptok = T.load_dump(f"{T.D21}/{name}-nosys")
            for gn, gf in G.items():
                for rt in (False, True):
                    R = []
                    for p, (ar, A) in seqs.items():
                        r = np.where(ar[:, 1] >= 0)[0]; y = ar[r, 4]          # y[j] = token after reply row j
                        g = gf(A, ar[:, 4])[r][:-1].astype(np.int64)
                        if rt:
                            mm = matches(ptok[p], y[:-1].tolist()); g = np.array([c if n >= 2 else x for x, (n, c) in zip(g, mm)])
                        am = ar[r, 2]; s = stats(A[r][1:], g, W)
                        R.append((g == y[1:], s, am[1:] == y[1:]))
                    f = lambda l: [(h | ((s[:, 0] <= l) & (l > 0))) if l else h for h, s, _ in R]
                    n = sum(len(h) for h, *_ in R)
                    acc = [np.concatenate(f(l)).mean() for l in LAMS]; ta = [tau(f(l)) for l in LAMS]
                    print(f"  chat {name:8s} {gn:8s}{' + T' if rt else '    '}: acc " + " ".join(f"{a:.3f}" for a in acc) + " | tau " + " ".join(f"{t:.3f}" for t in ta) + f" | n {n}", flush=True)
        if wiki:
            seqs, ptok = T.load_dump(wiki)
            for gn, gf in G.items():
                for rt in (False, True):
                    S = []; pid = []
                    for p, (ar, A) in seqs.items():
                        g = gf(A, ar[:, 4])[:-1].astype(np.int64); nx = ar[:, 4]
                        if rt:
                            mm = matches([int(ptok[p][0])], nx[:-1].tolist()); g = np.array([c if n >= 2 else x for x, (n, c) in zip(g, mm)])
                        h = len(A) // 2; S.append(stats(A[1:][h:-1], g[h:-1], W, nx[1:][h:-1].astype(np.int64))); pid += [p] * len(S[-1])
                    S = np.concatenate(S); pid = np.array(pid); base = S[:, 4].mean(); res = []
                    for l in LAMS:
                        k = (S[:, 0] <= l) & (S[:, 0] > 0); d = np.where(k, S[:, 3], 0); pc = np.array([d[pid == q].mean() for q in np.unique(pid)])
                        cal = np.where(k, (S[:, 1] - S[:, 2]) * S[:, 0], 0).mean()
                        res.append((np.exp(d.mean()), np.exp(cal), k.mean(), pc.std() / len(pc) ** .5))
                    print(f"  wiki {gn:8s}{' + T' if rt else '    '}: ppl {np.exp(base):.3f}, n {len(S)}, top-1 {np.mean(S[:, 0] == 0):.3f} | ratio " + " ".join(f"{a[0]:.4f}" for a in res) + " | if calibrated " + " ".join(f"{a[1]:.4f}" for a in res)
                          + " | rows swapped " + " ".join(f"{a[2]:.3f}" for a in res) + " | se " + " ".join(f"{a[3]:.4f}" for a in res), flush=True)
main()
