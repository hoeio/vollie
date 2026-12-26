#!/usr/bin/env python3
"""memo-34, lead's check: skipping (CPU rows) + two positions, the pair joint34.md calls 'adds nothing' and leaves out of the ideal table.
Uses model34.py unchanged. Every output is *estimated*; Yi / Llama-2 / DeepSeek. Run: python3 -B lead_check34.py
Note 2026-12-27: the "expected" rows of the saved output use 18.9 file GB/s for skipping at two positions; Tom prices it at 13 to 16, so they are superseded by joint34.md row 5. The ideal rows stand."""
from model34 import *
def ideal(tau, bus, touched=0.0, un=1.0, draft=(1.9,)*3, hs=(1, 1, 1), w=2):
    rate = bus - touched + touched / un
    return [1e3 / (F[i] * ((B[i] / rate * 1e3 + NJ[i] * JUS + SER[0][i] * (SW if w == 2 else 1) + (draft[i] if w == 2 else 0)) / tau[i] + HEAD[0][i] * (HS[i] if hs[i] else 1))) for i in R]
P, T = TAU["phone"], T24["phone"]; DT = (1.9, 6.5, 1.9)
if __name__ == "__main__":
    assert all(abs(a - b) < .01 for a, b in zip(ideal(P, 45.2), (15.24, 11.25, 12.83)))            # joint34's two-position row
    assert all(abs(a - b) < .01 for a, b in zip(ideal((1,)*3, 45.2, 17.5, .6425, w=1), (13.18, 11.51, 11.69)))  # its skipping row
    for bus in (45.2, 47.4):
        for t in (17.5, 20.0):
            for un in (.84, .75, .6425): print(f"ideal {bus} touched {t} union {un}: today's guessers {f(ideal(P, bus, t, un))} | T24 on Llama-2 {f(ideal(T, bus, t, un, DT))}")
    for st in ST:
        k = dict(w=2, touched=17.5, hs=True)
        print(f"expected {st}: skip + 2 positions {f([tok(i, st, P[i], draft=1.9, **k) for i in R])} | T24 on Llama-2 {tok(1, st, T[1], draft=6.5, **k):.2f} | four-row dense {f([tok(i, st, P[i], w=2, cpu='4row', hs=True, draft=1.9) for i in R])}, T24 {tok(1, st, T[1], w=2, cpu='4row', hs=True, draft=6.5):.2f}")
