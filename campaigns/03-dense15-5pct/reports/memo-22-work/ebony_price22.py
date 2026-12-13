#!/usr/bin/env python3
"""memo-22 (Ebony): routes that raise tokens per pass without training a draft model on our own text, priced as rows
of memo-21's model (memo-21-work/bonnie_price21.py -> memo-20-work/joint20.py, loaded UNCHANGED; no new model).
Every output is *estimated*; the acceptance inputs are *host* or *published* as marked. Run: python3 -I -B ebony_price22.py
Order: Yi / Llama-2 / DeepSeek; 32-token metric; columns cool | 2,150 | cap."""
import importlib.util, os
_h = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("bonnie_price21", os.path.join(_h, "..", "memo-21-work", "bonnie_price21.py"))
BP = importlib.util.module_from_spec(_s); _s.loader.exec_module(BP)
Q, fmt = BP.Q, BP.fmt
S = Q.S512
X1S = BP.X1S
X2ES = dict(Q.R1n, **Q.G2)                 # ka 8/6
X3ES = dict(Q.R1n, **Q.G2, att_skip=2)     # ka 8/6; E3 is closed on DeepSeek (T15), so only its Yi / Llama-2 cells are usable
V1 = dict(set=(1.359, 1.450, 1.472), official=(1.524, 1.333, 1.391), phone=(1.524, 1.280, 1.455))   # rule T, *host* (memo-21)
LAYER_MS = 6.5                              # B12's plan cost per pass (memo-21)
CPU_GBS = 29.9                              # *device* read rate of the CPU alone (R69/R81); a serial draft model reads at this

def per(tau, cost=(0, 0, 0)):
    return dict(tau_add=tuple(t - b for t, b in zip(tau, Q.BASE_TAU)), per_token_launch=tuple(cost), **S)

def row(label, c, tau, cost=(0, 0, 0), ka=1.0):
    o = Q.price(c, ka, per(tau, cost))
    print(f"  {label:<78s} " + " | ".join(fmt(o[t][0], 2) for t in ("cool", "2,150", "cap")))
    return o

def main():
    Q.demo()
    b = row("X1s, head alone (set)", X1S, Q.TAU["set"])
    v = row("X1s + V1 rule T (set)", X1S, V1["set"])
    assert fmt(b["2,150"][0], 2) == "11.54 / 10.61 / 10.77" and fmt(v["2,150"][0], 2) == "11.97 / 10.93 / 11.07"   # memo-21's rows
    print("-- A1: the public EAGLE layer on Llama-2 only (0.680 set, Q4_0 layer, no system prompt, *host* T20); V1 on Yi and DeepSeek")
    a1 = (V1["set"][0], 1.680, V1["set"][2]); c1 = (0, LAYER_MS, 0)
    row("X1s + A1 (set)", X1S, a1, c1)
    row("X1s + A1, layer at 8 ms", X1S, a1, (0, 8.0, 0))
    row("X1s + A1, scored prompt host text (Llama-2 0.774; V1 official on the others)", X1S, (V1["official"][0], 1.774, V1["official"][2]), c1)
    row("X1s + A1, the phone's text (Llama-2 0.645; V1 phone on the others)", X1S, (V1["phone"][0], 1.645, V1["phone"][2]), c1)
    row("X2es (G2) + A1 (set)", X2ES, a1, c1, 8 / 6)
    row("X3es (G2 + E3; DeepSeek's cell is not available, T15) + A1 (set)", X3ES, a1, c1, 8 / 6)
    print("-- A2: scenarios for a transplanted or adapted layer on Yi and DeepSeek (no measurement; acceptance is a scenario), Llama-2 as A1")
    for a in (0.50, 0.55, 0.60, 0.65, 0.71):
        row(f"X1s, layer at {a:.2f} on Yi and DeepSeek, 0.680 on Llama-2", X1S, (1 + a, 1.680, 1 + a), (LAYER_MS,) * 3)
    row("X2es, layer at 0.60 on Yi and DeepSeek, 0.680 on Llama-2", X2ES, (1.60, 1.680, 1.60), (LAYER_MS,) * 3, 8 / 6)
    row("X2es, layer at 0.65 on Yi and DeepSeek, 0.680 on Llama-2", X2ES, (1.65, 1.680, 1.65), (LAYER_MS,) * 3, 8 / 6)
    print("-- A3: small public language models as the drafter, one draft token per pass, read by the CPU alone (bytes / 29.9 GB/s)")
    gb = (0.83, 0.64, 0.75)   # *estimated* Q4_0 bytes: Yi-Coder-1.5B, TinyLlama-1.1B, a 1.3B DeepSeek-LLM (Janus's language model)
    ms = tuple(x / CPU_GBS * 1e3 for x in gb)
    print(f"     read cost per pass {fmt(ms)} ms (no arithmetic counted)")
    row("X1s + 1B-class drafter at 0.567 (TinyLlama on Llama-2-chat, depth 1, *published*)", X1S, (1.567,) * 3, ms)
    row("X1s + 1B-class drafter at 0.80 (scenario, above anything published)", X1S, (1.80,) * 3, ms)
    row("X1s + llama-68m on Llama-2 at 0.417 (*published*, another 7B target), 3 ms; V1 elsewhere", X1S, (V1["set"][0], 1.417, V1["set"][2]), (0, 3.0, 0))
    print("-- A4: training-free drafting at one guess per pass (our own *host* counts, memo-09 T1; DeepSeek not measured, printed at its head value)")
    row("X1s, prompt lookup alone (0.268 / 0.254)", X1S, (1.20, 1.19, Q.TAU["set"][2]))
    row("X1s, lookup + self-successor + tables ranked by the last logits (0.300 / 0.333)", X1S, (1.25, 1.29, Q.TAU["set"][2]))
    print("-- A5: layer-skip self-draft (SWIFT class): skip 0.45, so one draft token re-reads 0.55 of the body; acceptance 0.90 / 0.97")
    for a, skip in ((0.90, 0.45), (0.97, 0.50)):
        cost = []
        for i in range(3):
            d = BP.decomp(X1S, "2150", i, "set", S)
            cost.append((1 - skip) * d["bus"] * d["tau"])           # the bus term of one pass only (arithmetic not counted: generous)
        row(f"X1s + self-draft at {a:.2f}, skip {skip:.2f} (+{fmt(cost)} ms per pass)", X1S, (1 + a,) * 3, cost)
    print("-- L1: logit bonus on the guess (numerics change; acceptance gain *host* lower bound, ebony-bonus22-out.txt), on V1")
    for dl, add in ((0.5, (0.0175, 0.0105, 0.0174)), (1.0, (0.0327, 0.0205, 0.0274))):
        row(f"X1s + V1 + bonus {dl} nat (+{fmt(add, 3)})", X1S, tuple(t + a for t, a in zip(V1["set"], add)))

if __name__ == "__main__":
    main()
