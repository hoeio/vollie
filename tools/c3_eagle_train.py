"""Train an EAGLE-1 draft layer on every-position dumps of tools/c3_head_dump.cpp (C3_HEAD_ALLPOS=2 with C3_HEAD_REPLY:
teacher-forced prompt + reply). Model-generic (memo-21 T23).

EAGLE-1's form (SafeAILab/EAGLE, eagle/model/cnets1.py; training loss of eagle/train/main.py on branch v1):
  input at position j:  x_j = fc(cat(E[t_{j+1}], f_j))          f_j = the base's state after the final norm (.a16),
                                                                 E = the served file's token_embd, t_{j+1} = next token
  one Llama decoder layer, no input norm, RoPE (theta 10,000) at the draft's own positions 0, 1, ..., no final norm
  read-out: the served file's output head (frozen)
  loss at j (only where t_{j+1} is a reply token): SmoothL1(out_j, f_{j+1}) + 0.1 * CE(head(out_j), softmax(head(f_{j+1})))
  input noise: uniform, (U - 0.5) * 0.2 * 512 / L on f (EAGLE-1's AddUniformNoise)
Sizes: hidden = the base's n_embd, 32 heads (MHA), FFN = the base's feed_forward_length. Init: transformers' Llama init
(normal 0.02), as EAGLE-1.
Saved: <out>.pt, a plain dict of tensors with EAGLE's key names (torch.load(..., weights_only=True) reads it), and
<out>.json (meta, the per-epoch held-out scores). Every number printed is *host*.

  python -I tools/c3_eagle_train.py <gguf-py dir> <model.gguf> <train dump prefix> <out prefix>
         [--epochs 10] [--lr 1e-4] [--holdout 0.03] [--max-seqs 0] [--device mps]
         [--held-dump P] [--state S] [--total-steps N]           (memo-21 T24, streamed shards; all unset = as T23)
         [--init W]                                              (memo-21 T25; unset = as T24)
  --held-dump P   held-out = every sequence of dump P; the training dump is not split
  --state S       resume from S (net, optimiser, schedule, step, history) when it exists; saved to S after each epoch
  --total-steps N length of the cosine schedule (default: epochs x training sequences)
  --init W        start from the layer weights W (an <out>.pt) instead of the random init; optimiser and schedule are new.
                  Ignored when --state S exists (S carries the weights)
  python -I tools/c3_eagle_train.py selftest
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope(x, pos, theta=10000.0):
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d)
    ang = pos[:, None].float() * inv[None]
    emb = torch.cat((ang, ang), -1); c, s = emb.cos(), emb.sin()
    return x * c + torch.cat((-x[..., d // 2:], x[..., :d // 2]), -1) * s


class Draft(nn.Module):
    def __init__(self, d, ff, nh=32):
        super().__init__()
        self.nh = nh
        self.fc = nn.Linear(2 * d, d, bias=True)
        L = lambda i, o: nn.Linear(i, o, bias=False)
        self.q, self.k, self.v, self.o = L(d, d), L(d, d), L(d, d), L(d, d)
        self.gate, self.up, self.down = L(d, ff), L(d, ff), L(ff, d)
        self.post = nn.Parameter(torch.ones(d))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, emb, f):              # emb, f: [n, d] -> [n, d]
        n, d = f.shape; hd = d // self.nh
        h = self.fc(torch.cat((emb, f), -1))
        pos = torch.arange(n, device=f.device)
        q = rope(self.q(h).view(n, self.nh, hd).transpose(0, 1), pos)
        k = rope(self.k(h).view(n, self.nh, hd).transpose(0, 1), pos)
        v = self.v(h).view(n, self.nh, hd).transpose(0, 1)
        a = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        h = h + self.o(a.transpose(0, 1).reshape(n, d))
        x = h * torch.rsqrt((h * h).mean(-1, keepdim=True) + 1e-6) * self.post
        return h + self.down(F.silu(self.gate(x)) * self.up(x))

    def eagle_map(self):                    # EAGLE-1 checkpoint key names
        return {'fc.weight': self.fc.weight, 'fc.bias': self.fc.bias, 'layers.0.self_attn.q_proj.weight': self.q.weight,
                'layers.0.self_attn.k_proj.weight': self.k.weight, 'layers.0.self_attn.v_proj.weight': self.v.weight,
                'layers.0.self_attn.o_proj.weight': self.o.weight, 'layers.0.mlp.gate_proj.weight': self.gate.weight,
                'layers.0.mlp.up_proj.weight': self.up.weight, 'layers.0.mlp.down_proj.weight': self.down.weight,
                'layers.0.post_attention_layernorm.weight': self.post}

    def eagle_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.eagle_map().items()}

    def load_eagle(self, sd):               # inverse of eagle_state (memo-21 T25 --init)
        m = self.eagle_map()
        assert set(sd) == set(m) and len(m) == len(list(self.parameters())), sorted(set(sd) ^ set(m))
        with torch.no_grad():
            for k, p in m.items(): p.copy_(sd[k])


def load_base(gguf_py, model):
    sys.path.append(gguf_py)
    try:
        import gguf
    finally:
        sys.path.remove(gguf_py)
    rd = gguf.GGUFReader(model)
    t = {x.name: x for x in rd.tensors}
    deq = lambda x: torch.from_numpy(gguf.quants.dequantize(x.data, x.tensor_type).astype(np.float32))
    E = deq(t['token_embd.weight'])
    W = deq(t['output.weight'] if 'output.weight' in t else t['token_embd.weight']).half().float()
    arch = bytes(rd.fields['general.architecture'].parts[-1]).decode()
    ff = int(rd.fields[f'{arch}.feed_forward_length'].parts[-1][0])
    return E, W, ff


def load_train(prefix, n_embd):
    ar = np.fromfile(prefix + '.arows', np.int32).reshape(-1, 5)       # {prompt, step, argmax, pos, next}
    A = np.memmap(prefix + '.a16', np.float16, 'r', shape=(len(ar), n_embd))
    rb = dict(np.fromfile(prefix + '.rbound', np.int32).reshape(-1, 2).tolist())
    starts = np.flatnonzero(np.r_[True, ar[1:, 0] != ar[:-1, 0]]); ends = np.r_[starts[1:], len(ar)]
    seqs = []
    for s, e in zip(starts, ends):
        p = int(ar[s, 0])
        assert (ar[s:e, 3] == np.arange(e - s)).all()
        if e - s > rb[p] + 1: seqs.append((s, e, rb[p]))
    return ar, A, seqs


def batch(ar, A, s, e, nprompt, dev):
    f = torch.from_numpy(np.asarray(A[s:e], np.float32)).to(dev)
    nxt = torch.from_numpy(ar[s:e, 4].astype(np.int64)).to(dev)
    j = torch.arange(e - s - 1, device=dev)
    m = (j + 1) >= nprompt                   # position j predicts j+1's state; j+1 must be a reply token
    return f, nxt, j[m]


def run(args):
    dev = torch.device(args.device)
    torch.manual_seed(0)
    E, W, ff = load_base(args.gguf_py, args.model)
    d = E.shape[1]
    ar, A, seqs = load_train(args.dump, d)
    st = torch.load(args.state, weights_only=False) if args.state and os.path.exists(args.state) else None
    rng = np.random.default_rng(st['step'] if st else 0); rng.shuffle(seqs)
    if args.max_seqs: seqs = seqs[:args.max_seqs]
    if args.held_dump:
        har, hA, held = load_train(args.held_dump, d); train = seqs
    else:
        nh = max(1, int(len(seqs) * args.holdout)); held, train = seqs[:nh], seqs[nh:]; har, hA = ar, A
    npos = sum(e - s - p for s, e, p in train)
    print(f'{os.path.basename(args.model)}: n_embd {d}, ffn {ff}, vocab {W.shape[0]}; {len(train)} training sequences '
          f'({npos} reply positions), {len(held)} held out', flush=True)
    E, W = E.to(dev), W.to(dev)
    net = Draft(d, ff).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total = args.total_steps or args.epochs * len(train); warm = max(1, total // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    meta = {'model': os.path.basename(args.model), 'dump': args.dump, 'n_embd': d, 'ffn': ff, 'heads': 32, 'rope_theta': 10000.0,
            'epochs': args.epochs, 'lr': args.lr, 'train_seqs': len(train), 'train_reply_positions': int(npos), 'held_seqs': len(held),
            'loss': 'SmoothL1 + 0.1 CE(soft)', 'noise': 'uniform 0.2*512/L', 'history': []}
    step = 0
    if st:
        net.load_state_dict(st['net']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); step = st['step']
        meta['history'] = st['history']; torch.manual_seed(step)
    elif args.init:
        net.load_eagle(torch.load(args.init, weights_only=True)); meta['init'] = args.init
    if args.held_dump: meta.update(held_dump=args.held_dump, total_steps=total)

    def held_score():
        net.eval(); ok = n = 0
        with torch.no_grad():
            for s, e, p in held:
                f, nxt, j = batch(har, hA, s, e, p, dev)
                out = net(E[nxt], f)
                g = (out[j] @ W.T).argmax(1); t = (f[j + 1] @ W.T).argmax(1)
                ok += int((g == t).sum()); n += len(j)
        net.train(); return ok / max(n, 1)

    t0 = time.time()
    for ep in range(args.epochs):
        order = rng.permutation(len(train)); lr_sum = lc_sum = 0.0; acc = cnt = 0
        for i in order:
            s, e, p = train[i]
            f, nxt, j = batch(ar, A, s, e, p, dev)
            L = e - s
            fin = f + (torch.rand_like(f) - 0.5) * 0.2 * 512 / L
            out = net(E[nxt], fin)
            tgt = f[j + 1]
            lreg = F.smooth_l1_loss(out[j], tgt)
            with torch.no_grad(): pt = (tgt @ W.T).softmax(-1)
            lo = out[j] @ W.T
            lcls = -(pt * lo.log_softmax(-1)).sum(-1).mean()
            loss = lreg + 0.1 * lcls
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step(); sched.step(); step += 1
            lr_sum += float(lreg); lc_sum += float(lcls)
            acc += int((lo.argmax(1) == pt.argmax(1)).sum()); cnt += len(j)
        h = held_score()
        meta['history'].append({'epoch': len(meta['history']) + 1, **({'dump': args.dump, 'step': step} if args.state else {}), 'reg': lr_sum / len(train), 'cls': lc_sum / len(train), 'train_top1': acc / cnt, 'held_top1': h,
                                'seconds': round(time.time() - t0)})
        print(f'epoch {len(meta["history"])}: reg {lr_sum / len(train):.4f} cls {lc_sum / len(train):.3f} train top-1 {acc / cnt:.4f} '
              f'held-out top-1 {h:.4f} ({time.time() - t0:.0f} s)', flush=True)
        torch.save(net.eagle_state(), args.out + '.pt')
        json.dump(meta, open(args.out + '.json', 'w'), indent=1)
        if args.state:
            torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step,
                        'history': meta['history']}, args.state)   # in place: one copy on disk (T24's free-disk margin)


def selftest():
    torch.manual_seed(0)
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
    d, ff, nh, n = 64, 96, 4, 9
    net = Draft(d, ff, nh).eval()
    for prm in net.parameters(): nn.init.normal_(prm, std=0.2)
    cfg = LlamaConfig(hidden_size=d, intermediate_size=ff, num_attention_heads=nh, num_key_value_heads=nh, rms_norm_eps=1e-6,
                      rope_theta=10000.0, max_position_embeddings=64)
    cfg._attn_implementation = 'eager'
    L = LlamaDecoderLayer(cfg, 0).eval()
    sd = net.eagle_state()
    with torch.no_grad():
        for k, v in sd.items():
            if k.startswith('layers.0.'): L.get_parameter(k[len('layers.0.'):]).copy_(v)
        emb, f = torch.randn(n, d), torch.randn(n, d)
        x = net.fc(torch.cat((emb, f), -1))
        L.input_layernorm = nn.Identity()      # EAGLE-1's layer 0 has no input norm
        pos = torch.arange(n)[None]
        ce = LlamaRotaryEmbedding(cfg)(x[None], pos)
        ref = L(x[None], attention_mask=torch.full((n, n), float('-inf')).triu(1)[None, None], position_ids=pos, position_embeddings=ce)
        ref = (ref[0] if isinstance(ref, tuple) else ref)[0]
        err = (net(emb, f) - ref).abs().max().item()
    assert err < 1e-4, err
    print(f'selftest ok (Draft vs transformers LlamaDecoderLayer without input norm: max abs err {err:.2e})')


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        selftest(); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf_py'); ap.add_argument('model'); ap.add_argument('dump'); ap.add_argument('out')
    ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--holdout', type=float, default=0.03); ap.add_argument('--max-seqs', type=int, default=0)
    ap.add_argument('--held-dump', default=''); ap.add_argument('--state', default=''); ap.add_argument('--total-steps', type=int, default=0)
    ap.add_argument('--init', default='')
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    run(ap.parse_args())
