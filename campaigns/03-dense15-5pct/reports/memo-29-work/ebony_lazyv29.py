#!/usr/bin/env python3
"""memo-29 lane B (Ebony): host SCREEN of LV, lazy value rows. NOT RUN on a model by me (desk round); only --selfcheck was run.

LV: at single-token decode, do not compute v = W_v x for a new position. Keep the layer's attention input x_t instead.
A value row (position t, KV head g) is computed the first time some query head of g gives t a post-softmax weight >= eps,
with the exact dense row kernel on the rows of head g (one contiguous 128-row block of attn_v), and is kept from then on.
Until then the pair contributes nothing. Everything used exists when it is used: q, k and the scores of the current step,
and the stored x_t of earlier steps. eps -> 0 is the dense model.

This wrapper runs memo-20's ebony_att20.py (unchanged on disk; same float32 forward pass, same chunks, same reference check)
with new variants:
  LV<e>    eps = e / 1000 (LV5 = 0.005, LV10, LV20, LV50), dropped weights not replaced
  LVn<e>   the same, kept weights renormalised to sum 1 (Top-theta's softmax-denominator compensation)
Every position of the chunk is lazy (the -ub 1 gate's case; a prompt done in a dense prefill is more favourable).
Printed per variant, besides the screen's perplexity ratio:
  reads    share of (step, KV head) with at least one newly asked row = share of attn_v's bytes read per token
  pairs    share of (position, KV head) rows ever asked for inside the chunk
  mass     mean attention mass dropped per (step, query head)
  w32      reads and pairs in 32-step windows whose earlier positions are all present (the benchmark's case), mean of 3 windows
usage: <python with torch and gguf> -I -B ebony_lazyv29.py <model.gguf> <train.ids> <test.ids> <n_test_chunks> LV5,LV10,LV20,LV50,LVn20
       <python with torch> -I -B ebony_lazyv29.py --selfcheck
Every number printed is *host* and a screen (float activations, not llama.cpp's numerics)."""
import os, sys, torch

G = {'__name__': '__main__'}
cur = {'name': None, 'lv': None}
ST = {}                                              # variant -> list per layer of (reads, pairs, mass, reads32, pairs32)
WIN = (192, 320, 448)

def lv_apply(s, eps, renorm, rep):
    """s (n, nh, C, C) post-softmax, [query, key], causal. -> (weights used, stats). Bool work on the CPU (cummax)."""
    n, nh, C, _ = s.shape
    m = (s >= eps).reshape(n, nh // rep, rep, C, C).any(2).cpu()               # asked: (n, nkv, query, key)
    m &= torch.tril(torch.ones(C, C, dtype=torch.bool))                        # causal pairs only (matters at eps 0)
    av = m.to(torch.uint8).cummax(dim=2).values.bool()                         # present from the first asking step on
    new = av.clone(); new[:, :, 1:] &= ~av[:, :, :-1]
    su = s * av.repeat_interleave(rep, 1).to(s.dtype).to(s.device)
    mass = float((s - su).sum(-1).mean())
    if renorm: su = su / su.sum(-1, keepdim=True).clamp_min(1e-9)
    r32 = p32 = 0.0
    for t0 in WIN:
        if t0 + 32 > C: continue
        aw = m[:, :, t0:t0 + 32, t0:t0 + 32].to(torch.uint8).cummax(dim=2).values.bool()
        nw = aw.clone(); nw[:, :, 1:] &= ~aw[:, :, :-1]
        r32 += float(nw.any(-1).float().mean()) / len(WIN); p32 += float(aw[:, :, -1].float().mean()) / len(WIN)
    return su, (float(new.any(-1).float().mean()), float(av[:, :, -1].float().mean()), mass, r32, p32)

def LVSET(o, name):
    cur['name'], cur['lv'] = name, o.get('lv')

def LV(s):
    if cur['lv'] is None: return s
    su, st = lv_apply(s, cur['lv'][0], cur['lv'][1], G['rep'])
    ST.setdefault(cur['name'], []).append(st)
    G['saved'][cur['name']][0] += (1 - st[0]) * G['nkv'] * G['hd'] * G['d']    # attn_v weights not read
    return su

def selfcheck():
    torch.manual_seed(0)
    n, nh, rep, C = 2, 8, 2, 40
    s = torch.softmax(torch.randn(n, nh, C, C) * 3 + torch.triu(torch.full((C, C), float('-inf')), 1), -1)
    for eps, rn in ((0.02, False), (0.05, True)):
        su, st = lv_apply(s, eps, rn, rep)
        ref = torch.zeros_like(s); reads = pairs = 0
        for b in range(n):
            for g in range(nh // rep):
                have = set()
                for q in range(C):
                    ask = {t for t in range(q + 1) if any(float(s[b, g * rep + r, q, t]) >= eps for r in range(rep))} - have
                    reads += bool(ask); have |= ask
                    for r in range(rep):
                        for t in have: ref[b, g * rep + r, q, t] = s[b, g * rep + r, q, t]
                pairs += len(have)
        if rn: ref = ref / ref.sum(-1, keepdim=True).clamp_min(1e-9)
        assert torch.allclose(su, ref, atol=1e-7), 'weights differ from the step-by-step rule'
        assert abs(st[0] - reads / (n * (nh // rep) * C)) < 1e-6 and abs(st[1] - pairs / (n * (nh // rep) * C)) < 1e-6, st
        assert 0 < st[0] <= st[1] <= 1                                            # a read is one or more newly asked rows
    su, st = lv_apply(s, 0.0, False, rep)
    assert torch.equal(su, s) and st[0] == 1.0 and st[2] == 0.0                   # eps 0 is the dense model
    print('selfcheck ok: lv_apply equals the step-by-step rule on random causal attention (eps 0.02; 0.05 renormalised; 0 = dense)')

if __name__ == '__main__':
    if sys.argv[1:] == ['--selfcheck']: selfcheck(); sys.exit(0)
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, '..', 'memo-20-work', 'ebony_att20.py')).read()
    def sub(old, new):
        global src
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    sub("    return (s @ v).permute(0, 2, 1, 3).reshape(q.shape[0], C, d)", "    s = LV(s)\n    return (s @ v).permute(0, 2, 1, 3).reshape(q.shape[0], C, d)")
    sub("        da = mm(attn(rope(q), rope(k), vv), wo)", "        LVSET(o, v); da = mm(attn(rope(q), rope(k), vv), wo)")
    sub("for a_ in (sys.argv[5].split(',') if len(sys.argv) > 5 else []):",
        "VAR.update({f'LV{n_}{e_}': {'lv': (e_ / 1000, n_ == 'n')} for n_ in ('', 'n') for e_ in (2, 5, 10, 20, 50, 100)})\n"
        "for a_ in (sys.argv[5].split(',') if len(sys.argv) > 5 else []):")
    G.update(LV=LV, LVSET=LVSET)
    sys.argv[0] = 'ebony_att20.py'
    exec(compile(src, 'ebony_att20.py (memo-29 LV wrapper)', 'exec'), G)
    print('LV statistics, mean over layers (*host* screen; every position lazy):')
    for name, rows in ST.items():
        mean = [sum(r[j] for r in rows) / len(rows) for j in range(5)]
        print(f'{name:6s} reads {mean[0]:.3f}  pairs {mean[1]:.3f}  mass dropped {mean[2]:.4f}  w32 reads {mean[3]:.3f} pairs {mean[4]:.3f}')
        print('       reads per layer: ' + ' '.join(f'{r[0]:.2f}' for r in rows))
