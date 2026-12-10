#!/usr/bin/env python3
"""memo-21 T20, Tom: B12's ceiling. The public EAGLE-1 draft layer (yuhuili/EAGLE-llama2-chat-7B, Apache-2.0) on T19's
every-position dumps of our Llama-2 Q4_0 file. Every number printed is *host*.

What EAGLE-1 reads, from its source (SafeAILab/EAGLE: eagle/model/cnets1.py, ea_model.py, modeling_llama_kv.py, and
ge_data_all_llama2chat.py on branch v1), not picked by result:
  - the feature is the base model's last hidden state AFTER the final norm (modeling_llama_kv.py applies self.norm before
    returning; training data used hidden_states[-1]); T19's .a16 is that state (the vector the output head reads);
  - the input at position j is fc(cat(embed(x_{j+1}), f_j)) (topK_genrate shifts input_ids by one); embed_tokens is the
    BASE model's (load_emb=True), so ours: the file's token_embd, dequantized;
  - one decoder layer, index 0: no input_layernorm; rotary at the draft's own positions 0, 1, ...; post-attention norm and
    MLP; NO final norm; the read-out is the base model's lm_head (ours: output.weight, Q6_K, dequantized, fp16 as T3).
First-token agreement: at reply row j (state f_t, greedy token y_j = x_{t+1}) the layer's token for row j+1 against
y_{j+1}: the same pairs as T3's head top-1 (tools/c3_head_train.py's pairs) and the same tokens-per-pass count (Ebony's
ebony_fuse21.run, width 2). Rule T on top: the copy candidate (longest earlier match of the context's suffix, up to 8
tokens, newest occurrence) when the match is 2 or longer, else the layer (ebony_fuse21.match / pick(x, 2, 1.01)).

usage: <python with torch> -I -B tom_t20_eagle.py [selftest]
The checkpoint is a pickle: it is loaded ONLY with torch.load(..., weights_only=True); if that refuses, the script stops.
"""
import os, sys, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '../../../..'))
GGUF_PY = os.environ.get('GGUF_PY', os.path.expanduser('~/.pyenv/versions/3.8.12/lib/python3.8/site-packages'))


def gg():                                   # gguf-py from the 3.8 site-packages, without leaving that path on sys.path
    sys.path.append(GGUF_PY)
    try:
        import gguf
    finally:
        sys.path.remove(GGUF_PY)
    return gguf
sys.path.insert(0, os.path.join(HERE, '../memo-20-work')); sys.path.insert(0, HERE)
EAGLE = os.environ.get('T20_LAYER') or os.path.join(REPO, 'lab/c3/eagle/dl-llama2chat/pytorch_model.bin')
MODEL = os.environ.get('T20_MODEL') or os.path.join(REPO, 'lab/c3/models/llama2-7b-q4_0.gguf')
SUBJ = os.environ.get('T20_SUBJ', 'llama2')     # memo-21 T23: T20_LAYER / T20_MODEL / T20_SUBJ score a trained layer on another subject
D21 = os.path.join(REPO, 'lab/c3/head/m21', SUBJ); D19 = os.path.join(REPO, 'lab/c3/head/m19', SUBJ)
torch.set_num_threads(int(os.environ.get('T20_THREADS', '6')))


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, theta=10000.0):            # HF rotate_half convention (EAGLE's weights are in HF layout)
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    ang = pos[:, None].float() * inv[None]
    emb = torch.cat((ang, ang), -1); c, s = emb.cos(), emb.sin()
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    return x * c + torch.cat((-x2, x1), -1) * s


def layer(P, h, pos, nh=32, input_norm=None):
    """one Llama decoder layer on h [n, d], causal over all n; input_norm: weight of an input RMSNorm (EAGLE index 0: None)"""
    n, d = h.shape; hd = d // nh
    x = rms(h, input_norm) if input_norm is not None else h
    q = (x @ P['q'].T).view(n, nh, hd).transpose(0, 1); k = (x @ P['k'].T).view(n, nh, hd).transpose(0, 1)
    v = (x @ P['v'].T).view(n, nh, hd).transpose(0, 1)
    q, k = rope(q, pos), rope(k, pos)
    a = (q @ k.transpose(1, 2)) / hd ** 0.5
    a = a.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float('-inf')).softmax(-1)
    h = h + (a @ v).transpose(0, 1).reshape(n, d) @ P['o'].T
    x = rms(h, P['post'])
    return h + (torch.nn.functional.silu(x @ P['gate'].T) * (x @ P['up'].T)) @ P['down'].T


def load_eagle(quant):
    sd = torch.load(EAGLE, map_location='cpu', weights_only=True)     # never a full unpickle
    m = {'q': 'layers.0.self_attn.q_proj.weight', 'k': 'layers.0.self_attn.k_proj.weight', 'v': 'layers.0.self_attn.v_proj.weight',
         'o': 'layers.0.self_attn.o_proj.weight', 'gate': 'layers.0.mlp.gate_proj.weight', 'up': 'layers.0.mlp.up_proj.weight',
         'down': 'layers.0.mlp.down_proj.weight', 'post': 'layers.0.post_attention_layernorm.weight', 'fc': 'fc.weight', 'fcb': 'fc.bias'}
    P = {k: sd[v].float() for k, v in m.items()}
    emb = sd['embed_tokens.weight'].float() if 'embed_tokens.weight' in sd else None   # T23 layers use the file's
    for k in ('q', 'k', 'v', 'o', 'gate', 'up', 'down', 'fc'):
        w = P[k].half().float()                                         # the shipped dtype (config: float16)
        if quant in ('q8_0', 'q4_0'):
            gguf = gg()
            qt = {'q8_0': gguf.GGMLQuantizationType.Q8_0, 'q4_0': gguf.GGMLQuantizationType.Q4_0}[quant]
            a = w.numpy()
            w = torch.from_numpy(gguf.quants.dequantize(gguf.quants.quantize(a, qt), qt).astype(np.float32))
        P[k] = w
    for k in ('post', 'fcb'): P[k] = P[k].half().float()
    return P, emb


def load_base():
    gguf = gg()
    rd = gguf.GGUFReader(MODEL)
    t = {x.name: x for x in rd.tensors}
    deq = lambda x: gguf.quants.dequantize(x.data, x.tensor_type)
    E = torch.from_numpy(deq(t['token_embd.weight']).astype(np.float32))
    W = torch.from_numpy(deq(t['output.weight']).astype(np.float16).astype(np.float32))
    return E, W


def load_dump(prefix):
    ar = np.fromfile(prefix + '.arows', np.int32).reshape(-1, 5)        # {prompt, step, argmax, pos, next}
    A = np.fromfile(prefix + '.a16', np.float16).reshape(len(ar), -1)
    raw = np.fromfile(prefix + '.ptok', np.int32); ptok, i = {}, 0
    while i < len(raw):
        p, n = int(raw[i]), int(raw[i + 1]); ptok[p] = raw[i + 2:i + 2 + n].tolist(); i += 2 + n
    seqs = {}
    for p in np.unique(ar[:, 0]):
        idx = np.where(ar[:, 0] == p)[0]
        assert (ar[idx, 3] == np.arange(len(idx))).all(), 'positions must be 0..n-1 in order'
        seqs[int(p)] = (ar[idx], A[idx])
    return seqs, ptok


def sketch_basis(k=512):
    H = np.fromfile(os.path.join(D19, 'wikiA.h16'), np.float16).reshape(-1, 4096)
    C = np.zeros((4096, 4096))
    for s in range(0, len(H), 4096):
        x = np.asarray(H[s:s + 4096], np.float64); C += x.T @ x
    ev, V = np.linalg.eigh(C)
    return torch.from_numpy(V[:, ::-1][:, :k].astype(np.float32).copy())


def readout(out, W, sk=None, M=None):
    """token per row: the full head's argmax, or (sk = (V, Wq, sw)) the exact head over the sketch's top M (tom_t3 sketch)"""
    if sk is None: return (out @ W.T).argmax(1)
    V, Wq, sw = sk
    hv = out @ V; sh = hv.abs().amax(1, keepdim=True) / 127; hq = torch.round(hv / sh)
    S = (hq @ Wq.T) * sw.T
    idx = S.topk(M, 1).indices
    ex = torch.einsum('nd,nmd->nm', out, W[idx])
    return idx.gather(1, ex.argmax(1, keepdim=True))[:, 0]


def guesses(P, emb, seqs, W, sk=None, M=None):
    """per prompt: (y, guess per reply row j for row j+1)"""
    res = {}
    for p, (ar, A) in seqs.items():
        F = torch.from_numpy(A.astype(np.float32)); nxt = torch.from_numpy(ar[:, 4].astype(np.int64))
        with torch.no_grad():
            X = torch.cat((emb[nxt], F), 1) @ P['fc'].T + P['fcb']
            out = layer(P, X, torch.arange(len(ar)))
            r = np.where(ar[:, 1] >= 0)[0]                              # reply rows, step order
            g = readout(out[r], W, sk, M).numpy()
        res[p] = (ar[r, 4].tolist(), g[:-1].tolist(), ar[r, 2].tolist())
    return res


def score(res, ptok, copy=False, target='next'):
    from ebony_fuse21 import match, run
    seqs = {}
    for p, (y, g, am) in res.items():
        st = []
        for j in range(len(y) - 1):
            n, c1, c2 = match(ptok[p] + y[:j + 1]) if copy else (0, None, None)
            st.append((g[j], 0.0, n, c1, c2))
        yy = am if target == 'argmax' else y
        seqs[p] = (yy, st)
    pick = (lambda x: x[3] if x[2] >= 2 else x[0])
    t1, tau, _ = run(seqs, pick)
    return t1, tau


def selftest():
    torch.manual_seed(0)
    # 1. layer() against transformers' LlamaDecoderLayer (with an input norm, eager attention), small random config
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
    cfg = LlamaConfig(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-6,
                      rope_theta=10000.0, max_position_embeddings=64)
    cfg._attn_implementation = 'eager'
    L = LlamaDecoderLayer(cfg, 0).eval()
    for prm in L.parameters(): torch.nn.init.normal_(prm, std=0.2)
    P = {'q': L.self_attn.q_proj.weight, 'k': L.self_attn.k_proj.weight, 'v': L.self_attn.v_proj.weight, 'o': L.self_attn.o_proj.weight,
         'gate': L.mlp.gate_proj.weight, 'up': L.mlp.up_proj.weight, 'down': L.mlp.down_proj.weight, 'post': L.post_attention_layernorm.weight}
    P = {k: v.detach() for k, v in P.items()}
    n = 9; h = torch.randn(1, n, 64); pos = torch.arange(n)[None]
    ce = LlamaRotaryEmbedding(cfg)(h, pos)
    mask = torch.full((n, n), float('-inf')).triu(1)[None, None]
    with torch.no_grad():
        ref = L(h, attention_mask=mask, position_ids=pos, position_embeddings=ce)
        ref = ref[0] if isinstance(ref, tuple) else ref
        mine = layer(P, h[0], pos[0], nh=4, input_norm=L.input_layernorm.weight.detach())
    err = (ref[0] - mine).abs().max().item()
    assert err < 1e-4, err
    # 2. readout(): the sketch path with M = vocabulary equals the full argmax
    W = torch.randn(50, 16); out = torch.randn(7, 16); V = torch.linalg.qr(torch.randn(16, 16))[0][:, :8]
    WV = W @ V; sw = WV.abs().amax(1, keepdim=True).clamp_min(1e-30) / 127; Wq = torch.round(WV / sw)
    assert (readout(out, W, (V, Wq, sw), 50) == readout(out, W)).all()
    print(f'selftest ok (layer vs transformers max abs err {err:.2e})')


def main():
    selftest()
    t0 = time.time()
    E, W = load_base()
    V = sketch_basis(512)
    WV = W @ V; sw = WV.abs().amax(1, keepdim=True).clamp_min(1e-30) / 127; sk = (V, torch.round(WV / sw), sw)
    texts = [('set', 'set'), ('official (host text)', 'official'), ("phone's text (R81)", 'phone')]
    dumps = {}
    for sysv in ('nosys', 'sys'):
        for lab, f in texts:
            pre = os.path.join(D21, f'{f}-{sysv}')
            if os.path.exists(pre + '.arows'): dumps[(sysv, f)] = load_dump(pre)
    # alignment checks: the final state through the full head gives the dump's argmax; set-nosys rows equal memo-19's
    for key, (seqs, ptok) in dumps.items():
        ok = n = 0
        for p, (ar, A) in seqs.items():
            r = np.where(ar[:, 1] >= 0)[0]
            am = (torch.from_numpy(A[r].astype(np.float32)) @ W.T).argmax(1).numpy()
            ok += int((am == ar[r, 2]).sum()); n += len(r)
        print(f'check {key}: head(final state) = dump argmax on {ok}/{n} reply rows')
    print(f'base loaded, sketch basis fitted ({time.time() - t0:.0f} s)')
    arms = [('fp16', 'full', None), ('q8_0', 'full', None), ('q4_0', 'full', None), ('fp16', 'sketch r512 M1024', 1024),
            ('fp16', 'sketch r512 M256', 256)]
    print('\nfirst-token agreement (top-1 over reply pairs) | tokens per pass (width 2); *host*. layer quant / read-out / system prompt')
    head_ref = {}
    for quant in ('fp16', 'q8_0', 'q4_0'):
        P, emb_ck = load_eagle(quant)
        for q2, ro, M in arms:
            if q2 != quant: continue
            for (sysv, f), (seqs, ptok) in dumps.items():
                res = guesses(P, E, seqs, W, sk if M else None, M)
                a = score(res, ptok); b = score(res, ptok, copy=True)
                extra = ''
                if f == 'phone':
                    c = score(res, ptok, target='argmax'); extra = f' | against the host argmax: {c[0]:.4f}'
                print(f'  {quant:5s} {ro:18s} {sysv:5s} {f:9s}: layer {a[0]:.4f} | {a[1]:.3f};  rule T on top {b[0]:.4f} | {b[1]:.3f}{extra}', flush=True)
        if quant == 'fp16' and emb_ck is not None:     # the checkpoint's own embed_tokens instead of the file's (EAGLE loads the base's; information only)
            for (sysv, f), (seqs, ptok) in dumps.items():
                if sysv != 'nosys': continue
                a = score(guesses(P, emb_ck, seqs, W), ptok)
                print(f'  fp16  full, checkpoint embed  {sysv:5s} {f:9s}: layer {a[0]:.4f} | {a[1]:.3f}', flush=True)
    # the T3 head (head-tok3000, T11) on the same set rows, alone and with rule T, for the side-by-side
    from ebony_fuse21 import match, run
    for hp in ('head-tok1500.pt', 'head-tok3000.pt'):
        for name, f in (('set', 'eval'), ('official', 'official'), ('phone', 'phoneoff')):
            pr = os.path.join(D19, f'{hp}.{name}.pred.npy')
            if not os.path.exists(pr): continue
            g = np.load(pr); rows = np.fromfile(os.path.join(D19, f + '.rows'), np.int32).reshape(-1, 4)
            raw = np.fromfile(os.path.join(D19, f + '.ptok'), np.int32); ptok, i = {}, 0
            while i < len(raw):
                p, n = int(raw[i]), int(raw[i + 1]); ptok[p] = raw[i + 2:i + 2 + n].tolist(); i += 2 + n
            seqs = {}
            for p in np.unique(rows[:, 0]):
                idx = np.where(rows[:, 0] == p)[0]; idx = idx[np.argsort(rows[idx, 1])]; y = rows[idx, 2].tolist()
                seqs[int(p)] = (y, [(int(g[idx[j]]), 0.0, *match(ptok[int(p)] + y[:j + 1])) for j in range(len(y) - 1)])
            a = run(seqs, lambda x: x[0]); b = run(seqs, lambda x: x[3] if x[2] >= 2 else x[0])
            print(f'  T3 head {hp:16s} nosys {name:9s}: head {a[0]:.4f} | {a[1]:.3f};  rule T on top {b[0]:.4f} | {b[1]:.3f}')
    print(f'done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    selftest() if sys.argv[1:] == ['selftest'] else main()
