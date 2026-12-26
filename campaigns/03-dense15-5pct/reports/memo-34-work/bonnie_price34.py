#!/usr/bin/env python3
"""memo-34 (Bonnie): what each term must become for 83.3 ms, and the width-2 lane priced from R89's side-by-side cells.
Reuses memo-33's serial terms. Every output is *estimated*; Yi / Llama-2 / DeepSeek. Run: python3 -I -B bonnie_price34.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "memo-33-work"))
import bonnie_perpass33 as b
R = range(3); f = lambda x: " / ".join("  -  " if v is None else f"{v:5.2f}" for v in x); f1 = lambda x: " / ".join(f"{v:5.1f}" for v in x)
JUS = 0.030                                   # spin join, *device* R89 probe
# GPU at width 2 beside the CPU, GB/s, by clock (*device* R89 r88w: 676 and 540 MHz side by side; 840 = alone 22.87 x 0.98, *estimated*)
GPU2 = {840: 22.4, 676: 18.8, 540: 15.4}
CPU2 = {"kernel of R89": 12.4,                # *device*, side by side (12.4 to 12.8 tall, 11.1 wide)
        "4-row kernel": 19.0}                 # *estimated* (16 to 20.5): alone about 26 (R89 w1 alone 25.75) x 0.73, the loss beside the GPU measured at w1 and w2
BUS = 45.2                                    # *device*, R76
def tok(i, rate, tau, w=2, g=b.G_HEAD, hs=True):
    ser = b.ATT[0][i] + b.OTH[0][i]; nj = 3 * b.LAYERS[i] * JUS; head = b.HEAD[i] * (b.HS[i] if hs else 1)
    body1 = b.BQ[i] / b.lane_rate(i, "Pb", 1)[0] * 1e3
    out = (body1 + nj + ser + head) / 32 + b.SPREAD[i]
    p = b.BQ[i] / rate * 1e3 + nj + ser * w + g * (w - 1) + b.SEL
    return 1e3 / (p / tau + head + out), p / (b.GOAL - out - head)
if __name__ == "__main__":
    b.selftest()
    a, _ = tok(1, 42.1, 1.0, w=1, hs=False); assert abs(a - b.toks(1, "Pb", "ff", 1, 1.0, jus=JUS)) < 0.02, a   # same as memo-33's model
    print("A. one position per token: GB/s the body needs for 83.3 ms with shortlist head, 3 spin joins per layer (nominal bus 51.2, best measured sum 46.5)")
    left = [b.GOAL - (b.ATT[0][i] + b.OTH[0][i] + 3 * b.LAYERS[i] * JUS + b.HEAD[i] * b.HS[i]) * 33 / 32 - b.SPREAD[i] for i in R]
    print("   ms left for body incl. 33rd graph:", f1(left), "| GB/s:", f1([b.BQ[i] * 33 / 32 / left[i] * 1e3 for i in R]), "| body GB at 45.2:", f([left[i] * 32 / 33 * BUS / 1e3 for i in R]))
    H, L = b.G_HEAD, b.G_LAYER            # ms per guess: head 1.9, layer 6.5
    T = {"scored prompt, head+T": ((1.524, 1.333, 1.391), (H, H, H)), "set, head+T": ((1.359, 1.450, 1.472), (H, H, H)),
         "scored; T24+T on Llama-2": ((1.524, 1.524, 1.391), (H, L, H)), "scored; public layer Llama-2": ((1.524, 1.684, 1.391), (H, L, H))}
    print("B. width 2: tau needed for 12 | tok/s")
    for mhz, g in GPU2.items():
        for cn, c in CPU2.items():
            for n in (0, 8):
                r = min(BUS, g + c + n)
                print(f"  GPU {mhz} MHz, {cn}, third engine {n} GB/s -> {r:.1f} GB/s: need tau (head) {f([tok(i, r, 1)[1] for i in R])}")
                for k, (t, g2) in T.items():
                    x = [tok(i, r, t[i], g=g2[i])[0] for i in R]; print(f"      {k:<30s} {f(x)} | x median factor {f([a * m for a, m in zip(x, b.MEDX)])}")
