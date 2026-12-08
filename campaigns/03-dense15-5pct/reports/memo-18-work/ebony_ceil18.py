#!/usr/bin/env python3
"""memo-18 scout arithmetic (Ebony). Every output is *estimated*; inputs are *device* from
bottlenecks-2026-12-08.md (R81 base arm) and R69/R72/R74. Run: python3 -I -B ebony_ceil18.py
Order: Yi / Llama-2 / DeepSeek."""
B     = (3.33, 3.75, 3.76)            # GB per token, all mat-vecs + head (est. from shapes)
BQ    = (3.114, 3.643, 3.415)         # GB, Q4_0 mat-vecs only
TQ    = (136.7, 159.4, 148.9)         # ms, Q4_0 mat-vecs at 1,555 MHz (device)
NONMV = (21.1, 17.8, 29.2)            # ms, head + flash attention + other (device)
METRIC= (168.8, 194.8, 195.5)         # ms per metric token (device)
REST  = (6.4, 9.9, 9.0)               # ms, 32nd graph + spread; token-1 excess removed
P     = (0.379, 0.497, 0.438)         # head top-1 (host; DeepSeek est. mean)
R     = 29.9                          # GB/s CPU read (device)
f = lambda xs: " / ".join("%.2f" % x for x in xs)

def floor(rate, bytes_share=1.0):
    return tuple(1000 / (B[i] * bytes_share / rate * 1e3 + REST[i]) for i in range(3))

print("0  today (device)                         ", f(1000 / m for m in METRIC))
for name, r in (("CPU port 29.9 (device)", 29.9), ("CPU+GPU kernels 41.3 (device, R74)", 41.3),
                ("CPU+GPU read sum 46.5 (device, R72)", 46.5), ("LPDDR5 nominal 51.2 (data sheet)", 51.2)):
    print("1  zero arithmetic, zero overhead @ %-34s" % name, f(floor(r)))
print("2  rate needed for 12 at stock bytes (GB/s)", f(B[i] / ((1000 / 12 - REST[i]) / 1e3) for i in range(3)))
print("3  lossless-compressed bytes x0.91 @ 29.9  ", f(floor(R, 0.91)))

# width-2 lookahead on the CPU: t = max(bus, cpu) + 0.32 min(bus, cpu) (Bonnie's memo-15/16 coupling form)
A, E_ABS = 0.32, 0.68   # E_ABS: arithmetic of position 2 as a share of a no-sub pass (5.4 of 8 vector ops; band 0.55-0.85)
def width(clock_ratio, W):
    out = []
    for i in range(3):
        bus = BQ[i] / R * 1e3
        cpu = (TQ[i] - bus) / A / clock_ratio * (1 + E_ABS * (W - 1))
        mv = max(bus, cpu) + A * min(bus, cpu)
        per_pass = mv + NONMV[i] * (1 + 0.5 * (W - 1))
        tau = 1 + P[i] * (W - 1)
        out.append(1000 / (per_pass / tau + REST[i]))
    return out
w1c, w2c = width(1.0, 1), width(1.0, 2)
w1f, w2f = width(2227 / 1555, 1), width(2227 / 1555, 2)
print("4  model W=1 at 1,555                      ", f(w1c))
print("4  W=2 + head at 1,555                     ", f(w2c))
print("4  model W=1 at 2,227                      ", f(w1f))
print("4  W=2 + head at 2,227                     ", f(w2f))
# T-MAC published scaling: OnePlus 12 Llama-2-7B llama.cpp 4-bit 8.24, T-MAC 2-bit 16.62 (published)
print("5  T-MAC 2-bit Llama-2 scaled to this phone", "%.1f to %.1f" % (16.62 * 5.13 / 8.24, 16.62 * 6.21 / 8.24))

# self-checks: the model reproduces the device graph at W=1, and the 29.9 floor matches the bottleneck report
assert all(abs(1000 / w1c[i] - (TQ[i] + NONMV[i] + REST[i])) < 0.6 for i in range(3))
assert [round(x, 1) for x in floor(R)] == [8.5, 7.4, 7.4]
print("self-check ok")
