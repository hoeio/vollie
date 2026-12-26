#!/usr/bin/env python3
"""memo-34: ideal case of skipping (CPU rows) + two positions + HS, at the measured mask unions. All *estimated*. Yi / Llama-2 / DeepSeek.
No split loss, every join 30 us. The CPU touches 17.5 GB/s, the GPU takes the rest of the bus. s = 0.111 + 0.889 u. Run: python3 -I -B ideal2_34.py"""
import importlib.util, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model34.py")
sp = importlib.util.spec_from_file_location("m", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
U = {"phone text": (.785, .811, .830), "set, 8 prompts": (.786, .800, .825), "if u were 0.84": (.84,) * 3}   # overlap34-out.txt, *host*
def t(i, u, bus, tau, dr, gp=None):
    s = .111 + .889 * u; c = 17.5 / s; g = bus - 17.5
    if gp: g = min(g, gp * .5625 / 2)
    return 1e3 / (m.F[i] * ((m.B[i] / (g + c) * 1e3 + m.NJ[i] * m.JUS + m.SER[0][i] * m.SW + dr) / tau + m.HEAD[0][i] * m.HS[i]))
assert abs(t(0, .84, 45.2, 1.524, 1.9) - 15.93) < .02
for n, u in U.items():
    s = [.111 + .889 * x for x in u]
    print(f"== {n}: u {u}, touched share {m.f(s)}, file GB/s the CPU must finish {m.f([17.5 / x for x in s])}")
    for lab, bus, gp in (("kernels free, bus 45.2", 45.2, None), ("kernels free, bus 47.4", 47.4, None), ("GPU at its measured 78 G products/s, CPU still on bytes, 45.2", 45.2, 78)):
        print(f"  {lab:<62s} {m.f([t(i, u[i], bus, m.TAU['phone'][i], 1.9, gp) for i in m.R])} | Llama-2 with T24 {t(1, u[1], bus, 1.391, 6.5, gp):5.2f}")
print("GPU products/s the kernels-free rows ask for: %.0f G at 45.2, %.0f G at 47.4 (measured 78)" % (27.7 * 2 / .5625, 29.9 * 2 / .5625))
