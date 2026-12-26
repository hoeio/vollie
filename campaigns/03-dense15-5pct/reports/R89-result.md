# R89 result (kit r56; scored against prereg/R89-lane-decode-flag-joins.md, tag `prereg-R89` = `67087c1`)

Sources: `device/vollie-c3probe-r56-2026-12-26T112738.json` (part 1, sha256 `786042e4…6212`) and `device/vollie-research-r56-2026-12-26T114039.json` (part 2, sha256 `e884aaba…63cc`), parser output beside each.
Run 2026-12-26 11:27 to 13:00, both parts complete, no stop. Charger out, power saving off, deep-sleeping list on. Battery at the start of part 2: 55 %, at the end: 4 % (80 % or more was asked).
Measured numbers are *device*; "no misses" values are *estimated*. Triples are Yi / Llama-2 / DeepSeek.

## 1. Verdicts

| line | verdict | numbers | pass / kill |
|---|---|---|---|
| **S** spin join | **PASS** | net gap 29.1 / 30.0 / 29.9 us at 0 / 60 / 200 us of host work; 0 misses, 0 wrong of 600 each | ≤ 80 us / > 200 us |
| **L** lane decode, F ÷ T | **not measured on Llama-2 and DeepSeek**; Yi **0.551**. Cannot be a pass | valid runs: T 7.45 / 5.96 / 5.90, F 4.58 / - / 3.71 (2 runs) tok/s | ≥ 1.10 on all / < 1.00 on two |
| **B-GPU** (R88's line) | **PASS** | second column 1.273 (tall) / 1.251 (wide), worse shape 1.273; identity exact, control caught | ≤ 1.35 / > 1.70 |

**In plain words: the lane as built is much slower than today's decode on all three.** Without the residency gate the median quad ratios are 0.567 / 0.536 / 0.448. The missing kill is a matter of the gate, not a sign that the lane worked.

**Residency gate.** All CPU ranges read 1.0 at start and end. Six of six Llama-2 and four of six DeepSeek F runs had more than 200 major faults.
The two settled notes disagree on where the count starts: the first says the first decode graph, the second says the second token. The parser follows the second.
Under the first, every F run fails the gate (7,198 to 28,954 faults in the first decode graph) and Yi would be "not measured" too. No reading gives a pass.

**Correctness held:** F gives the same tokens in all six runs of each subject, every sampled check matched, and the GPU never faulted. The phone compiled both lane kernels.

## 2. Where the time went

Median ms per token, tokens 2 to 32 (`memo-33-work/lead_r89_tokens.py`, output beside it):

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| T at 1,555 MHz / at 1,881 MHz or more | 142 / 128 | 159 / - | 162 / 150 |
| F, range over six runs | 122 to 271 | 184 to 316 | 146 to 339 |
| **J** (launched joins, **one run, descriptive**) | **109** | **155** | **153** |
| F with no misses, at 1,555 MHz (*estimated*, straight-line fit) | 118 | 153 | 160 |
| first decode token, F / T | 1,150 to 2,610 / 130 to 164 | 2,920 to 4,050 / 150 to 299 | 1,850 to 4,540 / 173 to 258 |

**Cause 1: missed spins, 3.1 to 4.5 ms each.** The CPU's part of a product often took longer than the 500 us the GPU waits: 2 to 59 misses per token.
A miss is expensive because of the design: the GPU still computes the product on the old input, and the products already queued behind it, before the relaunch can run. Part 1 could not show this; its host work was at most 200 us.

**Cause 2: the first decode token.** The CPU reads the whole weight file for the prompt. The GPU rows' pages, dropped by the previous run, come back from flash and push out pages the CPU needs. The first decode step reads those again.
It costs 1 to 4.5 s in a 32-token run. Time to first token rose too: Yi 13.4 to 17.0 s in T, 17.7 to 22.9 s in F.

**Cause 3: balance.** In J on Llama-2 the CPU waits 24.5 ms per token for the GPU, and `down` takes 33.7 ms against 31.3 ms in T. The GPU's share of `down` is too large at these clocks. The GPU clock was not recorded in part 2.

**What still stands:** at steady state, J beats T by about 1.18 on Yi (same CPU clock), 1.02 on Llama-2 and 1.06 on DeepSeek. One run each, so this is a hint, not a result.

**Phone state.** All of Llama-2 and most of DeepSeek ran with the big cores capped at 1,555 MHz, at a battery temperature below 28 °C. T fell to 5.96 / 5.90 there (R86: 6.44 / 6.53). Whether the low battery or heat caused the cap is not known.

## 3. Predictions

| # | predicted | measured | band | P(pass) / P(kill) | Brier |
|---|---|---|---|---|---|
| S | 75 us (35 to 400) | 30.0 | miss, better | 0.40 / 0.25 | 0.360 / 0.063 |
| L, Yi | 1.05 ± 0.15 | 0.551 | miss | 0.15 / 0.30 | not scored (L not measured) |
| F, Yi | 7.9 ± 1.0 tok/s | 4.58 | miss | | |
| F, DeepSeek | 6.8 ± 1.0 tok/s | 3.71 (2 valid runs) | miss | | |
| residency holds on all three | P 0.60 | no | | | 0.360 |
| B-GPU (R88) | 1.60 (1.25 to 2.20) | 1.273 | hit | 0.20 / 0.40 | 0.640 / 0.160 |

The lead priced balance and heat, and priced neither the cost of a miss nor the prompt's effect on memory.

## 4. Decisions

- **The lane as built stops.** The full quality gate (31 to 34 laptop hours) is not run: there is no speed to qualify.
- **B-GPU.** R88's pre-registration says that A and B passing together leads to asking the owner for ET24 (about 8 laptop hours of training). R88's result and R89's section 5 already say that this pass alone does not reopen the draft road.
  At cg 1.27 the first-guess acceptance needed for 12 lies between R88's rows for 1.2 and 1.35: about 0.6 / 0.88 / 0.83 with the best engine rates, not reachable on DeepSeek at R87's `Pb` rates (*estimated*). Measured today 0.34 / 0.53 / 0.39 (*host*). The lead does not recommend ET24 now; the owner decides.
- **Proposed, not started: one repair round (R90).** (1) A given-up spin skips its product and everything queued behind it, and the wait is longer. (2) The GPU computes its own rows for the prompt too, from the copies, so their pages never come back; the cheap second column helps here. (3) The GPU share is set per product, not per model.
- **What R90 can give:** the lane's price stays 8.59 / 8.21 / 7.53 cool and 7.48 / 7.32 / 6.59 hot (*estimated*, R88). It repairs the base and does not reach 12.

## 5. Correction 2026-12-26 (lead, while planning R90)

**Cause 3 of section 2 is not shown.** The 24.5 ms per token come from J, whose launched joins cost about 250 us each (R88: 254 to 356 us). At 128 joins per token that is about 32 ms, more than the whole wait. So J's wait does not say that the GPU's share is too large.
R90 therefore keeps the shares and records, per product kind, which engine finishes last and by how much. Point (3) of the proposal in section 4 is dropped until those numbers exist.
