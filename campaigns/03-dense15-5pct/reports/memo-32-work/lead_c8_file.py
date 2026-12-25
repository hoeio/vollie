#!/usr/bin/env python3
"""memo-32 E32-1 (lead): write a TEST copy of a served Q4_0 GGUF whose body weights hold the values a 3-bit copy (C8) would hold.
The served file is only read. Body = every Q4_0 tensor named blk.*; head and embedding are copied unchanged.
Container: Q8_0. Each block keeps 32 weights and one fp16 scale; a C8 block uses at most 8 distinct int8 levels, i.e. what a
3-bit index + an 8-entry int8 level table (10 tables) + the block scale would decode to (14 B per 32 weights + the table choice).
 id : the served nibbles as int8 with the served scale: the same integers, so perplexity must equal the served file's (pipeline check)
 c8 : Ebony's C8 (ebony_q4stat32.py: 10 level tables x 52 thresholds, best real scale), levels rounded to int8, scale refitted, fp16
Usage: python3 -I -B lead_c8_file.py id|c8 in.gguf out.gguf        self-check: python3 -I -B lead_c8_file.py check"""
import struct, sys, numpy as np
from multiprocessing import get_context
Q = np.arange(16, dtype=np.float32) - 8
def maps():
    T = np.arange(1.0, 3.6, 0.05)[:, None]
    def tread(p): m = np.clip(np.floor(Q / T + 0.5), -4, 3); return np.sign(m) * np.abs(m) ** p
    def rise(p): m = np.clip(np.floor(Q / T) + 0.5, -3.5, 3.5); return np.sign(m) * np.abs(m) ** p
    return np.concatenate([rise(p) for p in (0.8, 0.9, 1.1, 1.2, 1.35, 1.5)] + [tread(p) for p in (0.9, 1.1, 1.2, 1.35)]).astype(np.float32)
M = maps(); L8 = np.rint(M * 127 / np.abs(M).max(1, keepdims=True)).astype(np.int8); LF = L8.astype(np.float32)
OUT = np.dtype([("d", "<f2"), ("q", "i1", 32)]); INP = np.dtype([("d", "<f2"), ("q", "u1", 16)])
def conv(b, mode):
    """Q4_0 blocks -> Q8_0 blocks, squared error, energy"""
    n = len(b); nib = np.concatenate([b["q"] & 15, b["q"] >> 4], 1); o = np.empty(n, OUT); d = b["d"].astype(np.float32)
    if mode == "id": o["d"] = b["d"]; o["q"] = nib.astype(np.int8) - 8; return o, 0.0, 1.0
    h = np.bincount((np.arange(n)[:, None] * 16 + nib).ravel(), minlength=n * 16).reshape(n, 16).astype(np.float32)
    with np.errstate(all="ignore"):                       # Accelerate raises spurious FP flags in matmul
        A = h @ (Q * LF).T; B = h @ (LF * LF).T
    k = (A * A / np.maximum(B, 1e-9)).argmax(1); r = np.arange(n)
    o["d"] = d * (A[r, k] / np.maximum(B[r, k], 1e-9)); o["q"] = L8[k[:, None], nib]
    w = (nib.astype(np.float32) - 8) * d[:, None]; e = o["q"] * o["d"].astype(np.float32)[:, None] - w
    return o, float((e.astype(np.float64) ** 2).sum()), float((w.astype(np.float64) ** 2).sum())
def job(a):
    src, so, dst, do, n, mode = a
    i = np.memmap(src, INP, "r", so, (n,)); o = np.memmap(dst, OUT, "r+", do, (n,)); E = N = 0.0
    for s in range(0, n, 1 << 15): x, e, w = conv(np.array(i[s:s + (1 << 15)]), mode); o[s:s + len(x)] = x; E += e; N += w
    o.flush(); return E, N
def header(f):
    assert f.read(4) == b"GGUF"; _, nt, nk = struct.unpack("<IQQ", f.read(20)); al = 32
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; s = lambda: f.read(struct.unpack("<Q", f.read(8))[0])
    for _ in range(nk):
        k = s(); t, = struct.unpack("<I", f.read(4))
        if t == 8: s()
        elif t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et == 8: [s() for _ in range(n)]
            else: f.seek(SZ[et] * n, 1)
        else:
            v = f.read(SZ[t])
            if k == b"general.alignment": al, = struct.unpack("<I", v)
    kv = f.tell(); ts = []
    for _ in range(nt):
        n = s(); nd, = struct.unpack("<I", f.read(4)); ne = struct.unpack(f"<{nd}Q", f.read(8 * nd)); ts.append((n, ne, *struct.unpack("<IQ", f.read(12))))
    return kv, ts, al, (f.tell() + al - 1) // al * al
def main(mode, src, dst):
    f = open(src, "rb"); kv, ts, al, base = header(f); f.seek(0, 2); end = f.tell()
    offs = sorted(t[3] for t in ts) + [end - base]; size = {o: offs[i + 1] - o for i, o in enumerate(offs[:-1])}
    pad = lambda x: (x + al - 1) // al * al
    new = []; cur = 0
    for n, ne, ty, o in ts:
        body = ty == 2 and n.startswith(b"blk."); nb = int(np.prod(ne)) // 32; sz = nb * 34 if body else size[o]
        new.append((n, ne, 8 if body else ty, cur, body, nb, sz, o)); cur = pad(cur + sz)
    info = b"".join(struct.pack("<Q", len(n)) + n + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", ty, o) for n, ne, ty, o, *_ in new)
    nbase = pad(kv + len(info)); jobs = []
    with open(dst, "wb") as g:
        f.seek(0); g.write(f.read(kv)); g.write(info); g.truncate(nbase + cur)
        for n, ne, ty, o, body, nb, sz, so in new:
            if body: jobs.append((src, base + so, dst, nbase + o, nb, mode))
            else: g.seek(nbase + o); f.seek(base + so); g.write(f.read(sz))
    with get_context("spawn").Pool(6) as p: R = p.map(job, jobs, chunksize=1)
    print(f"{mode} {dst.split('/')[-1]} body_tensors={len(jobs)} added_error={sum(r[0] for r in R) / sum(r[1] for r in R):.5f} bytes={nbase + cur}")
def check():
    rng = np.random.default_rng(1); b = np.empty(4096, INP); b["d"] = rng.uniform(-.01, .01, 4096); b["d"][0] = 0
    b["q"] = (np.clip(np.rint(rng.normal(8, 3, (4096, 16))), 0, 15) + 16 * np.clip(np.rint(rng.normal(8, 3, (4096, 16))), 0, 15)).astype(np.uint8)
    o, *_ = conv(b, "id"); assert (o["q"][:, 0] == (b["q"][:, 0] & 15).astype(int) - 8).all() and (o["q"][:, 16] == (b["q"][:, 0] >> 4).astype(int) - 8).all()
    o, e, w = conv(b, "c8"); assert max(len(np.unique(x)) for x in o["q"]) <= 8 and 0.005 < e / w < 0.04 and not o["d"][0]
    assert M.shape == (520, 16) and all(len(np.unique(m)) <= 8 for m in L8); print("check ok", round(e / w, 4))
if __name__ == "__main__": check() if sys.argv[1] == "check" else main(*sys.argv[1:4])
