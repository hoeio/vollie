# memo-20 (Bonnie), host only, weights only: what low rank and layer sharing could give on a served Q4_0 GGUF.
# Per sampled matrix: share of squared weight (energy) in the top r singular directions, and the best net change in bits per
# weight of "rank-r int8 factors + a residual stored with fewer bits at equal distortion":
#     bits saved on the residual = min(4.5, 0.5 * log2(1 / (1 - energy_r)));  bits spent = 8 * r * (m + n) / (m * n).
# Adjacent layers: cosine of the same matrix in layers l and l+1 and the share of equal nibbles (chance = sum p^2).
# Self-check: singular values squared must sum to the squared weights (asserted). Every number printed is *host*.
# usage: python3 -I -B bonnie_spec20.py <gguf-py dir> <model.gguf> <out.json>
import json, sys, time
import numpy as np
sys.path.insert(0, sys.argv.pop(1)); import gguf   # the tree's gguf-py; a numpy with a fast BLAS matters (venv)

r = gguf.GGUFReader(sys.argv[1]); tens = {t.name: t for t in r.tensors}
NL = r.fields['llama.block_count'].contents(); t0 = time.time()
KINDS = ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']
RS = (64, 256, 1024)


def q4(name):
    t = tens[name]; n_in, n_out = int(t.shape[0]), int(t.shape[1])
    b = np.asarray(t.data).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(n_out, n_in // 32)
    nib = (np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype(np.int8) - 8).reshape(n_out, n_in)
    return nib, (nib.reshape(n_out, -1, 32) * d[:, :, None]).reshape(n_out, n_in).astype(np.float32)


out = {'model': sys.argv[1].split('/')[-1], 'matrices': {}, 'adjacent': {}}
for il in sorted({NL // 8, NL // 2, 7 * NL // 8}):
    for kd in KINDS:
        name = 'blk.%d.%s.weight' % (il, kd)
        nib, W = q4(name); m, n = W.shape
        G = (W @ W.T if m <= n else W.T @ W).astype(np.float64)
        ev = np.clip(np.linalg.eigvalsh(G)[::-1], 0, None); tot = float((W.astype(np.float64) ** 2).sum())
        assert abs(ev.sum() / tot - 1) < 1e-3, name
        cum = np.cumsum(ev) / ev.sum()
        rr = np.arange(1, len(ev) + 1)
        net = np.minimum(0.5 * np.log2(1 / np.clip(1 - cum, 1e-12, None)), 4.5) - 8.0 * rr * (m + n) / (m * n)   # at most the 4.5 bits there are
        o = {'shape': [m, n], 'energy_top_r': {k: float(cum[k - 1]) for k in RS if k <= len(ev)},
             'rank_share_for_90pct': float((np.searchsorted(cum, 0.90) + 1) / len(ev)),
             'rank_share_for_99pct': float((np.searchsorted(cum, 0.99) + 1) / len(ev)),
             'stable_rank': float(ev.sum() / ev[0]),
             'best_net_bits_per_weight': float(net.max()), 'best_r': int(rr[net.argmax()])}
        nib2, W2 = q4('blk.%d.%s.weight' % (il + 1, kd))
        p = np.bincount((nib + 8).ravel(), minlength=16) / nib.size
        o['next_layer'] = {'cos': float((W * W2).sum() / np.sqrt((W * W).sum() * (W2 * W2).sum())),
                           'nibble_equal': float((nib == nib2).mean()), 'chance': float((p * p).sum())}
        out['matrices'][name] = o
        e = lambda k: cum[min(k, len(cum)) - 1]
        print('%-26s e64 %.3f e256 %.3f e1024 %.3f  r90 %.2f r99 %.2f  net %.3f bit at r %d  next: cos %+.4f eq %.4f (chance %.4f)  %.0f s' % (
            name, e(64), e(256), e(1024), o['rank_share_for_90pct'], o['rank_share_for_99pct'], o['best_net_bits_per_weight'],
            o['best_r'], o['next_layer']['cos'], o['next_layer']['nibble_equal'], o['next_layer']['chance'], time.time() - t0), flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
