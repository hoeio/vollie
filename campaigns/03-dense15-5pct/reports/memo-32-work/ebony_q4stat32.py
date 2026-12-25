#!/usr/bin/env python3
"""memo-32, Ebony: statistics of the served Q4_0 data (host, read-only; no model is run, no file is written).
 1. entropy of the nibbles: order 0, and with the block's spread as context (block-adaptive code, side info charged);
    entropy of the fp16 block scales per tensor.  -> the exact floor of any lossless derived copy.
 2. weight-space error of re-encoding the served values to fewer levels (relative to the served weights' energy),
    for several level sets, each with the best real scale per block.  -> ranks low-bit forms; says nothing about perplexity.
Usage: taskpolicy -b nice -n 19 python3 -I -B ebony_q4stat32.py <gguf-py dir> <file.gguf> [stride=16]
Every number printed is *host* (a count on the file)."""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from gguf import GGUFReader

STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 16
Q = np.arange(16) - 8.0                                   # value of nibble n in units of the block scale
H = lambda c: float(-(c[c > 0] / c.sum() * np.log2(c[c > 0] / c.sum())).sum())
half_up = lambda x: np.floor(x + 0.5)

def maps():
    """name -> (bits per weight without the scale, array [cand,16] of level values per nibble)"""
    out = {}
    T = np.arange(1.0, 3.6, 0.05)
    def tread(lo, hi, p=1.0):                             # integer levels lo..hi, optional companding |l|^p
        m = np.clip(half_up(Q[None, :] / T[:, None]), lo, hi); return np.sign(m) * np.abs(m) ** p
    def rise(n, p=1.0):                                   # +-0.5, +-1.5 ... (n levels, no zero)
        m = np.clip(np.floor(Q[None, :] / T[:, None]) + 0.5, -n / 2 + 0.5, n / 2 - 0.5); return np.sign(m) * np.abs(m) ** p
    out["RTN8  Q4_0's rule at 8 levels (scale 2d, no search)"] = (3.0, np.clip(half_up(Q / 2), -4, 3)[None, :] * 2.0, False)
    out["U8    8 uniform levels -4..3, best scale"] = (3.0, tread(-4, 3), True)
    out["U8r   8 uniform levels +-0.5..3.5, best scale"] = (3.0, rise(8), True)
    out["C8    8 companded levels, best exponent and scale"] = (3.0, np.concatenate([rise(8, p) for p in (0.8, 0.9, 1.1, 1.2, 1.35, 1.5)] + [tread(-4, 3, p) for p in (0.9, 1.1, 1.2, 1.35)]), True)
    out["U11   11 levels -5..5 (two weights in 7 bits)"] = (3.5, tread(-5, 5), True)
    out["U6    6 levels +-0.5..2.5 (three weights in 8 bits)"] = (8 / 3, rise(6), True)
    out["U5    5 levels -2..2 (three weights in 7 bits)"] = (7 / 3, tread(-2, 2), True)
    out["U4    4 levels +-0.5, +-1.5"] = (2.0, rise(4), True)
    return out
MAPS = maps()

def selfcheck():
    h = np.zeros((1, 16)); h[0, 0] = 1; h[0, 8] = 31     # a block with one extreme and 31 zeros: U8 must be exact
    assert err_of(h, MAPS["U8    8 uniform levels -4..3, best scale"])[0] < 1e-9
    h = np.ones((1, 16)) * 2                              # identity map (16 levels) has zero error
    assert err_of(h, (4.0, Q[None, :], True))[0] < 1e-9
    assert abs(H(np.ones(16)) - 4.0) < 1e-12

def err_of(hist, spec):
    """per-block squared error in units of d^2: with a free real scale, sum q^2 - (sum q m)^2 / sum m^2, best candidate"""
    _, m, refit = spec
    e0 = hist @ (Q ** 2)
    if not refit: return hist @ ((Q[None, :] - m) ** 2).T[:, 0]
    A = hist @ (Q[None, :] * m).T; B = hist @ (m ** 2).T
    return (e0[:, None] - np.where(B > 0, A * A / np.maximum(B, 1e-9), 0.0)).min(axis=1)

selfcheck()
r = GGUFReader(sys.argv[2])
KINDS = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
acc = {k: dict(n=np.zeros(16), ctx=np.zeros((33, 16)), en=0.0, intr=0.0, err={m: 0.0 for m in MAPS}, sbits=0.0, sblk=0, h0=[], w=0) for k in KINDS}
for t in r.tensors:
    if t.tensor_type.name != "Q4_0" or "blk." not in t.name: continue
    kind = next((k for k in KINDS if t.name.endswith(k + ".weight")), None)
    if kind is None: continue
    b = np.asarray(t.data).reshape(-1, 18)[::STRIDE]
    d = b[:, :2].copy().view(np.float16).astype(np.float64).ravel()
    sc = b[:, :2].copy().view(np.uint16).ravel()
    q = b[:, 2:]
    nb = q.shape[0]
    idx = np.repeat(np.arange(nb) * 16, 16)
    hist = (np.bincount(idx + (q & 15).ravel(), minlength=nb * 16) + np.bincount(idx + (q >> 4).ravel(), minlength=nb * 16)).reshape(nb, 16).astype(np.float64)
    a = acc[kind]
    cnt = hist.sum(0); a["n"] += cnt; a["h0"].append(H(cnt)); a["w"] += nb * 32
    spread = np.minimum((hist @ np.abs(Q)).astype(np.int64) // 8, 32)          # block context: sum |q| in 33 bins
    np.add.at(a["ctx"], spread, hist)
    a["sbits"] += H(np.unique(sc, return_counts=True)[1].astype(np.float64)) * nb; a["sblk"] += nb
    d2 = d * d
    a["en"] += float((d2 * (hist @ Q ** 2)).sum()); a["intr"] += float(d2.sum() * 32 / 12)
    for name, spec in MAPS.items():
        a["err"][name] += float((d2 * err_of(hist, spec)).sum())

def report(lab, ks):
    n = sum(acc[k]["n"] for k in ks); ctx = sum(acc[k]["ctx"] for k in ks)
    if n.sum() == 0: return
    h0 = H(n); rows = ctx.sum(1)
    hc = float(sum(rows[i] / rows.sum() * H(ctx[i]) for i in range(33) if rows[i])) + H(rows) / 32
    sb = sum(acc[k]["sbits"] for k in ks) / sum(acc[k]["sblk"] for k in ks)
    en = sum(acc[k]["en"] for k in ks); intr = sum(acc[k]["intr"] for k in ks)
    hs = [x for k in ks for x in acc[k]["h0"]]
    print(f"\n[{lab}] weights sampled {sum(acc[k]['w'] for k in ks):.3e} (every {STRIDE}th block)")
    print(f"  nibble entropy: order 0 {h0:.3f} bits (per tensor {min(hs):.3f} to {max(hs):.3f}); block-adaptive, side info charged {hc:.3f}")
    print(f"  block scale: entropy {sb:.2f} bits per block (stored 16)")
    for nm, nib, s in (("order 0 + fp16 scale", h0, 16), ("order 0 + coded scale", h0, sb), ("block-adaptive + coded scale", hc, sb)):
        bpw = nib + s / 32; print(f"    lossless floor, {nm:30s} {bpw:.3f} bits per weight = bytes x {bpw / 4.5:.3f}")
    print(f"  Q4_0's own rounding noise if the source was uniform inside a step: {intr / en:.5f} of the weight energy (reference)")
    for name, (bits, _, _) in MAPS.items():
        e = sum(acc[k]["err"][name] for k in ks) / en
        print(f"    {name:55s} {bits:.2f}+0.5 b/w, bytes x {(bits + 0.5) / 4.5:.3f}: added error {e:.5f} of the energy = {e / (intr / en):5.2f} x Q4_0's own")

print(sys.argv[2].split("/")[-1])
report("all body tensors", KINDS)
report("attention q k v o", KINDS[:4])
report("ffn gate up", KINDS[4:6])
report("ffn down", KINDS[6:])
