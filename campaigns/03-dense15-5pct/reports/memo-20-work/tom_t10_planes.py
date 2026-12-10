"""memo-20 T10 (ET5), Tom: the proposer for N7 on T3's decode-state dumps. Every number this prints is *host*.

Truth = the exact argmax of the served head (dequantized Q6_K, float32) on the dump's hidden state; the dump's own token is
printed beside it (on the phone column it is the phone's token, which the host argmax differs from on a few rows).

  planes  the top 2 bits of each 6-bit weight of the served Q6_K head, at the centre of the 4 dropped bits (+7.5), times
          (s) its sub-block scale d * sc (Bonnie's B9), (d) the super-block d alone (no int8 sub-block scales read),
          (n) no scale at all; rank of the exact winner, exact winner inside the plane's top 16 / 64 / 256
  sketch  tom_t3_analyse.sketch (wikitext-2 train basis, rank 256 / 512, int8) with M = 16 .. 4,096 rescored
usage: python -I -B tom_t10_planes.py <gguf-py> <model> <wiki dump> <label>=<dump> ...
"""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../memo-19-work'))
from tom_t3_analyse import load_dump, sketch      # T3's definitions, unchanged

MS = (16, 64, 256)


def q6k(raw, n_out, n_in):
    """Q6_K blocks [n_out * n_in / 256, 210] -> q (-32..31, int8 [out, in]), s (d * sc, f32 [out, in/16]), d (f32 [out, in/256])"""
    b = np.asarray(raw, np.uint8).reshape(-1, 210); nb = len(b)
    ql, qh, sc, d = b[:, :128], b[:, 128:192], b[:, 192:208], b[:, 208:210]
    dd = d.copy().view(np.float16).astype(np.float32)                                    # [nb, 1]
    s = (dd * sc.view(np.int8).astype(np.float32)).reshape(n_out, n_in // 16)
    lo = (ql.reshape(nb, -1, 1, 64) >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)) & 15
    hi = (qh.reshape(nb, -1, 1, 32) >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 1, 4, 1)) & 3
    q = (lo.reshape(nb, -1, 32) | (hi.reshape(nb, -1, 32) << 4)).astype(np.int8) - 32
    return q.reshape(n_out, n_in), s, dd.reshape(n_out, n_in // 256)


def ranks(Wp, H, win):
    """rows of Wp that score strictly above the exact winner, per state"""
    out = np.empty(len(win), np.int64)
    for a in range(0, len(win), 256):
        L = np.asarray(H[a:a + 256], np.float32) @ Wp.T
        out[a:a + 256] = (L > L[np.arange(len(L)), win[a:a + 256]][:, None]).sum(1)
    return out


def main(gguf_py, model, wiki, specs):
    sys.path.insert(0, gguf_py)
    import gguf
    rd = gguf.GGUFReader(model)
    t = next((t for t in rd.tensors if t.name == 'output.weight'), None)
    assert t is not None and t.tensor_type == gguf.GGMLQuantizationType.Q6_K, 'served head is not a separate Q6_K tensor'
    n_in, n_out = int(t.shape[0]), int(t.shape[1])
    q, s, d = q6k(t.data, n_out, n_in)
    W = (q.reshape(n_out, -1, 16) * s[:, :, None]).reshape(n_out, n_in).astype(np.float32)
    ref = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    assert np.array_equal(W, ref), 'own Q6_K decode differs from gguf-py'
    del ref
    hi = (((q.astype(np.int16) + 32) >> 4 << 4) - 32).astype(np.float32) + 7.5            # top 2 bits, centre of the rest
    planes = {'s': (hi.reshape(n_out, -1, 16) * s[:, :, None]).reshape(n_out, n_in),
              'd': (hi.reshape(n_out, -1, 256) * d[:, :, None]).reshape(n_out, n_in),
              'n': hi}
    del q
    print(f'{os.path.basename(model)}: head {n_out} x {n_in} Q6_K')
    evals = {}
    for sp in specs:
        label, dump = sp.split('=', 1)
        rows, H = load_dump(dump, n_in)
        win = np.empty(len(rows), np.int64)
        for a in range(0, len(rows), 256):
            win[a:a + 256] = (np.asarray(H[a:a + 256], np.float32) @ W.T).argmax(1)
        print(f'\n[{label}] rows {len(rows)}; exact argmax = dump token on {np.mean(win == rows[:, 2]):.4f}')
        for nm, Wp in planes.items():
            r = ranks(Wp, H, win)
            print(f'  plane2-{nm}: argmax same {np.mean(r == 0):.4f}; ' +
                  ', '.join(f'in top-{M} {np.mean(r < M):.4f} (miss {int((r >= M).sum())})' for M in MS) +
                  f'; worst rank {int(r.max())}; p99 rank {int(np.percentile(r, 99))}')
        rr = rows.copy(); rr[:, 2] = win
        evals[label] = (rr, H)
    del planes, hi
    Hw = load_dump(wiki, n_in)[1]
    print(f'\nN7 sketch (T3 basis, {len(Hw)} wikitext-2 train states), truth = exact argmax:')
    for (k, name), v in sketch(W, Hw, evals, Ms=(16, 64, 256, 1024, 4096)).items():
        print(f'  rank {k} [{name}] n {v["n"]}: top-1 {v[1]:.4f}; ' + ', '.join(f'top-{M} {v[M]:.4f}' for M in (16, 64, 256, 1024, 4096)))


def selftest():
    rng = np.random.default_rng(0)
    q = rng.integers(-32, 32, (2, 256)).astype(np.int8); sc = rng.integers(-60, 60, (2, 16)).astype(np.int8)
    d = np.array([0.01, 0.02], np.float16)
    u = (q.astype(np.int16) + 32).astype(np.uint8)
    blk = np.zeros((2, 210), np.uint8)
    for r in range(2):                                           # ggml's quantize_row_q6_K packing
        for h in range(2):
            for l in range(32):
                for k in range(4):
                    v = u[r, 128 * h + l + 32 * k]
                    blk[r, 64 * h + l + 32 * (k & 1)] |= (v & 15) << (4 * (k >> 1))
                    blk[r, 128 + 32 * h + l] |= (v >> 4) << (2 * k)
        blk[r, 192:208] = sc[r].view(np.uint8); blk[r, 208:210] = np.frombuffer(d[r:r + 1].tobytes(), np.uint8)
    q2, s2, d2 = q6k(blk, 2, 256)
    assert np.array_equal(q2, q) and np.allclose(s2, d.astype(np.float32)[:, None] * sc) and np.allclose(d2[:, 0], d.astype(np.float32))
    assert np.array_equal(ranks(np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float16), np.array([0, 2, 1])), [0, 1, 1])


if __name__ == '__main__':
    selftest()
    if len(sys.argv) > 1:
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
