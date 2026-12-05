# Bonnie, memo-16: prices of compute and cap levers on memo-15's fitted token model (all *estimated*).
# usage: python3 -I -B bonnie_price16.py
# Model and constants: memo-15-work/bonnie-rebase.md section 2 (fit on R78 clean runs at the 1,555 cap, *device*).
S = ("Yi", "Llama-2", "DeepSeek")
K = (122.5, 143.2, 136.1)      # body compute ms at f = 1,555 MHz
B = (104.0, 121.7, 114.4)      # body bus ms (bytes / 29.9 GB/s)
HEAD = (11.5, 5.8, 18.6); HB = (7.19, 3.60, 11.5)   # head ms at the cap; head bytes / 29.9 GB/s
OTHER = (9.2, 12.2, 10.3); STALL = (8.8, 12.5, 12.6)  # other (scales with clock); barrier wait + outside the graph
A = 0.32
CUR4 = {1420: 1440, 1555: 1555, 1785: 1881, 2150: 2227, 2419: 2419}; CUR7 = {1420: 1420, 1555: 1555, 1785: 1785, 2150: 2150, 2419: 2841}
DEV = {1420: (None, 4.31, 4.40), 1555: (5.26, 4.61, 4.59), 1785: (6.23, None, 5.29), 2150: (6.48, None, None)}  # pooled medians, bonnie_caps16.py tps
two = lambda b, k: max(b, k) + A * min(b, k)
def token(i, cap, s=1.0, extra=0.0, body_only=False):
    f = (3 * CUR4[cap] + CUR7[cap]) / 4; r = 1555 / f
    body = two(B[i], K[i] * r * s)
    if body_only: return body
    hk = HEAD[i] - A * HB[i]
    return body + two(HB[i], hk * r) + OTHER[i] * r + STALL[i] + extra
tri = lambda v, n=1: " / ".join("-" if x is None else f"{x:.{n}f}" for x in v)
def row(name, fn):
    for cap in (1555, 2419):
        ms = [fn(i, cap) for i in range(3)]; base = [token(i, cap) for i in range(3)]
        print(f"{name:34s} cap {cap}: ms {tri(ms)}  d {tri([a - b for a, b in zip(ms, base)])}  tok/s {tri([1000 / m for m in ms], 2)}")
print("check against pooled device medians (tok/s), model / device")
for cap in (1420, 1555, 1785, 2150, 2419):
    print(cap, tri([1000 / token(i, cap) for i in range(3)], 2), "|", tri(DEV.get(cap, (None,) * 3), 2))
print("crossover s at the cap (compute = bus):", tri([B[i] / K[i] for i in range(3)], 2))
row("stock", lambda i, c: token(i, c))
for s in (0.85, 0.80, 0.72, 0.67, 0.58):
    row(f"K no-sub kernel, s={s}", lambda i, c, s=s: token(i, c, s))
for g in (0.10, 0.15, 0.19):
    row(f"A55 helpers +{int(g * 100)}% compute, 6 ms tail", lambda i, c, g=g: token(i, c, 1 / (1 + g), 6.0))
row("K s=0.72 + A55 +15%", lambda i, c: token(i, c, 0.72 / 1.15, 6.0))
row("fused gate/up + q/k/v (-1.0 ms)", lambda i, c: token(i, c, 1.0, -1.0))
row("zero body arithmetic", lambda i, c: token(i, c, 0.0))
# self-check: the fit point and monotonicity
assert all(abs(token(i, 1555) - t) < 1.0 for i, t in enumerate((185.6, 212.8, 214.3)))
assert all(token(i, 1555, 0.7) < token(i, 1555) and token(i, 2419) < token(i, 1555) for i in range(3))
