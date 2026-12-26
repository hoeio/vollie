#!/usr/bin/env python3
"""memo-34 (ebony): TEST GGUF of the C8 3-bit body (memo-32, lead_c8_file.py) with the input-activation statistics it ignored.
Served file and imatrix .dat (llama-imatrix on wikitext-2 TRAIN text) are only read. Same Q8_0 container as the lead's file.
 mode = [w]pK : K input columns per tensor with the largest E[x^2] keep the served 4-bit value; w = block fit weighted by E[x^2]
 suffix h = only the first half of each tensor's rows (the GPU's), the rest exact; suffix t = one level table per tensor, not per block
 p0 = the lead's c8 (float levels re-rounded once), a control. Usage: python3 -I -B ebony_c8p34.py MODE imatrix.dat in.gguf out.gguf | check"""
import sys, os, struct, numpy as np
from importlib.util import spec_from_file_location, module_from_spec
from multiprocessing import get_context
H = os.path.dirname(os.path.abspath(__file__))
def mod(n, p): s = spec_from_file_location(n, p); m = module_from_spec(s); s.loader.exec_module(m); return m
L = mod("lead", os.path.join(H, "..", "memo-32-work", "lead_c8_file.py")); IM = mod("im", os.path.join(H, "ebony_im34.py"))
LF, LF2, Q = L.LF, L.LF * L.LF, L.Q
NT = len(LF) // 10
def conv(b, w, keep, tab=None):
    """w, keep: (n,32) fit weight and protected flag. Returns Q8_0 blocks, plain error, activation-weighted error, energies"""
    n = len(b); nib = np.concatenate([b["q"] & 15, b["q"] >> 4], 1); d = b["d"].astype(np.float32); r = np.arange(n)
    f = np.where(keep, 0, w)
    h = np.bincount((r[:, None] * 16 + nib).ravel(), weights=f.ravel(), minlength=n * 16).reshape(n, 16).astype(np.float32)
    with np.errstate(all="ignore"): A = h @ (Q * LF).T; B = h @ LF2.T; G = np.where(B > 0, A * A / np.maximum(B, 1e-20), 0)
    if tab == 'score': return (G.reshape(n, 10, NT).max(2) * (d * d)[:, None]).sum(0, dtype=float)
    k = G.argmax(1) if tab is None else G[:, tab * NT:(tab + 1) * NT].argmax(1) + tab * NT
    s = A[r, k] / np.maximum(B[r, k], 1e-20) * d; v = (nib.astype(np.float32) - 8) * d[:, None]
    x = np.where(keep, v, LF[k[:, None], nib] * s[:, None])
    o = np.empty(n, L.OUT); D = (np.abs(x).max(1) / 127).astype("<f2"); o["d"] = D; D = D.astype(np.float32)
    o["q"] = np.clip(np.rint(np.divide(x, D[:, None], out=np.zeros_like(x), where=D[:, None] > 0)), -127, 127).astype(np.int8)
    return o, (o["q"] * D[:, None] - v) ** 2, v ** 2
def job(a):
    src, so, dst, do, n, nc, K, wt, half, one, e2 = a
    i = np.memmap(src, L.INP, "r", so, (n,)); o = np.memmap(dst, L.OUT, "r+", do, (n,)); nb = nc // 32
    e2 = np.maximum(e2 / e2.mean(), 1e-6).astype(np.float32); kp = np.zeros(nc, bool)
    if K: kp[np.argsort(e2)[::-1][:K]] = True
    E = np.zeros(4); st = max(1, (1 << 15) // nb) * nb
    lim = (n // nb // 2) * nb if half else n; tab = None; parts = []
    if one: parts = [('score', range(0, lim, st * 8))]
    parts.append(('go', range(0, n, st))); sc = np.zeros(10)
    for ph, rg in parts:
     if ph == 'go' and one: tab = int(sc.argmax())
     for s in rg:
        b = np.array(i[s:min(s + st, n) if s >= lim or ph == 'go' else min(s + st, lim)]); rows = len(b) // nb; E2 = np.tile(e2.reshape(nb, 32), (rows, 1)); KP = np.tile(kp.reshape(nb, 32), (rows, 1))
        W = E2 if wt else np.ones_like(E2)
        if ph == 'score': sc += conv(b, W, KP, 'score'); continue
        x, er, en = conv(b, W, KP, tab); c = max(0, min(len(b), lim - s))
        if c < len(b): x[c:] = L.conv(b[c:], "id")[0]; er[c:] = 0
        o[s:s + len(b)] = x
        E += [er.sum(dtype=float), en.sum(dtype=float), (er * E2).sum(dtype=float), (en * E2).sum(dtype=float)]
    o.flush(); return E
def main(mode, dat, src, dst):
    wt = mode[0] == "w"; one = "t" in mode; half = "h" in mode; K = int(mode.split("p")[1].rstrip("th")); im = IM.load(dat)
    f = open(src, "rb"); kv, ts, al, base = L.header(f); f.seek(0, 2); end = f.tell()
    offs = sorted(t[3] for t in ts) + [end - base]; size = {o: offs[i + 1] - o for i, o in enumerate(offs[:-1])}
    pad = lambda x: (x + al - 1) // al * al; new = []; cur = 0
    for n, ne, ty, o in ts:
        body = ty == 2 and n.startswith(b"blk."); nb = int(np.prod(ne)) // 32; sz = nb * 34 if body else size[o]
        new.append((n, ne, 8 if body else ty, cur, body, nb, sz, o)); cur = pad(cur + sz)
    info = b"".join(struct.pack("<Q", len(n)) + n + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", ty, o) for n, ne, ty, o, *_ in new)
    nbase = pad(kv + len(info)); jobs = []
    with open(dst, "wb") as g:
        f.seek(0); g.write(f.read(kv)); g.write(info); g.truncate(nbase + cur)
        for n, ne, ty, o, body, nb, sz, so in new:
            if body: jobs.append((src, base + so, dst, nbase + o, nb, ne[0], K, wt, half, one, im[n.decode()]))
            else: g.seek(nbase + o); f.seek(base + so); g.write(f.read(sz))
    with get_context("spawn").Pool(6) as p: R = np.array(p.map(job, jobs, chunksize=1))
    T = R.sum(0); print(f"{mode} tensors={len(jobs)} added_error={T[0]/T[1]:.5f} activation-weighted (mean over tensors)={np.mean(R[:,2]/R[:,3]):.5f} worst={np.max(R[:,2]/R[:,3]):.4f}", flush=True)
def check():
    rng = np.random.default_rng(1); b = np.empty(4096, L.INP); b["d"] = rng.uniform(-.01, .01, 4096); b["d"][0] = 0; b["q"] = rng.integers(0, 256, (4096, 16))
    one = np.ones((4096, 32), np.float32); no = np.zeros((4096, 32), bool); K = no.copy(); K[:, 5] = True
    a, e, w = conv(b, one, no); l, el, wl = L.conv(b, "c8"); assert abs(e.sum() / w.sum() / (el / wl) - 1) < .02
    a, e2, w = conv(b, one, K); assert e2[:, 5].sum() < 1e-3 * w[:, 5].sum()
    W = one.copy(); W[:, 5] = 1000; a, e3, w = conv(b, W, no); assert e3[:, 5].sum() < .5 * e[:, 5].sum(); print("check ok")
if __name__ == "__main__": check() if sys.argv[1] == "check" else main(*sys.argv[1:5])
