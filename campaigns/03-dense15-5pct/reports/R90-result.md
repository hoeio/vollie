# R90 result (kit r57; scored against prereg/R90-lane-repair.md, commit `4137ca7`)

Source: `device/vollie-research-r57-2026-12-27T080704.json` (sha256 `4953a2e0…f272`; the owner sent two identical copies), parser output beside it.
Run 2026-12-27 08:07 to 09:18, complete, no stop. Charger out, power saving off, deep-sleeping list on, battery 87 % to 52 %. Both libraries have the registered hashes; the three model files have the expected hashes. All 39 runs are complete.
The tag `prereg-R90` did not exist when this was scored; the pre-registration was pushed on 2026-12-26, before the run.
Measured numbers are *device*. Triples are Yi / Llama-2 / DeepSeek.

## 1. Verdicts

| line | verdict | numbers | pass / kill |
|---|---|---|---|
| **L** lane decode, F ÷ T | **no pass, no kill** | all complete quads 1.103 / 1.083 / 1.231; gated quads 1.124 (2) / 1.252 (only 1) / 1.400 (2) | gated ≥ 1.10 on all, with two gated quads each / < 1.00 on two |
| **M** misses per token | **FAIL** (Llama-2) | 0.00 / **0.58** / 0.48 | ≤ 0.5 on all |
| **P** time to first token, F ÷ T | **PASS** | 0.726 / 0.734 / 0.660 | ≤ 0.90 on all |

| median tok/s of complete runs | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| T, today's decode in this session | 7.45 | 5.97 | 5.73 |
| F, the lane | 7.34 | 6.66 | 6.55 |
| F, fastest single run (GPU 778 to 840 MHz) | 9.33 | 8.53 | 8.10 |

**In plain words: the repair worked. The lane was about half as fast as today in R89 and is now faster on all three.** L is not passed, because two of six Llama-2 lane runs broke the residency gate (6,365 and 16,431 faults in the first decode token), which leaves one gated quad.

**No F speed is a campaign result:** the quality gate has not run.
**Correctness held:** 18 of 18 F runs repeat their subject's tokens, every sampled product matched the emulation, no GPU fault. On Yi F writes other tokens than T (declared numerics change); on the other two the same.

## 2. What the speed depends on

The phone switched between two clock states during the round, at a battery temperature of 27 to 29 °C. Quads mix them, so the ratios carry clock luck: on Yi the T median is a fast-state value and the F median a slow-state value. At equal A78 clock, median ms per token, tokens 2 to 32 (`r90-work/lead_r90.py`):

| A78 clock | arm | Yi | Llama-2 | DeepSeek |
|---|---|---|---|---|
| 1,555 MHz (GPU about 443) | T | 141.7 | 159.2 | 167.0 (162 in runs without early faults) |
| | F | 130.0 | 141.4 | 144.2 |
| | **T ÷ F** | **1.09** | **1.13** | **1.16** (1.12) |
| 2,227 MHz, GPU 717 to 840 | F | 101 to 105 | 112 | 118 to 120 |
| 2,227 MHz | T | 128 | not seen | not seen |

- **On Yi at the fast clock the lane is about 1.2 times today's decode.**
- **DeepSeek's quad ratio 1.231 is too kind.** Five of six T runs had 5,347 to 25,288 faults in the first decode token; one T run fell to 3.67 tok/s. The equal-clock rows leave the first token out.
- **The price model held:** slow state 7.3 / 6.6 / 6.5 measured against 7.64 / 6.96 / 6.57 *estimated*; fast state, best runs, 9.33 / 8.53 / 8.10 against 9.50 / 8.66 / 8.17.
- **The GPU's clock decides.** Two F runs had the CPU at 2,227 MHz but the GPU at 443: 7.17 (Yi) and 7.03 (Llama-2), close to the slow state.

## 3. What the counters say

- **Shares are right when the GPU is fast and too large when it is slow.** At 443 MHz the GPU ends last on almost every `out`, `gate+up` and `down` product, by about 125 to 200, 35 to 310 and 290 to 390 us. The CPU waits 14 to 28 ms per token. At 717 MHz and above the wait is 1 to 4 ms and `down` is within 26 to 95 us.
- **Misses are cheap now.** On DeepSeek at one clock, 44 against 6 misses cost 61 ms per run, about 1.6 ms each (3.1 to 4.5 in R89). One Llama-2 run with 54 misses lost more, about 7 to 8 ms each. Most misses are on `out`.
- **The prompt** is 27 to 34 % faster to the first token.

## 4. Predictions

| # | predicted (80 % band) | measured | band | P | Brier |
|---|---|---|---|---|---|
| L, F / T | 1.15 / 1.04 / 1.03 (-0.20 / +0.12) | 1.103 / 1.083 / 1.231 | hit / hit / miss, better | pass 0.08, kill 0.30 | 0.006, 0.090 |
| M | 0.2 (0 to 5) | 0.00 / 0.58 / 0.48 | hit | 0.55 | 0.303 |
| P | 0.70 (0.50 to 1.05) | 0.726 / 0.734 / 0.660 | hit | 0.65 | 0.123 |
| gate holds for two quads on all three | | no (Llama-2: one) | | 0.45 | 0.203 |

## 5. Decisions

- **Section 5, "L between":** the counters name one change, so the choice is one more round and not a stop.
- **The full quality gate is not run** (31 to 34 laptop hours): it was tied to a pass of L.
- **Proposed, not started: R92, one share round** with new lines. (1) A GPU share per product kind that follows the GPU's speed. (2) Llama-2's pages: why the first decode token still reads from flash in some runs. (3) Quads compared at equal clock, by a rule fixed before the run.
  Removing the slow-state wait is worth about 5 to 10 % there (*estimated*): about 7.9 / 7.2 / 6.9 tok/s.
- **The repaired skipping kernel (memo-34 test 2) can ride in the same kit.** memo-34 tied it to a pass of R90. The reason was that skipping is worth nothing without a working lane, and the lane now works. This is a change of the lead's plan, not of a scored line; its own lines (≥ 1.20 × K1 in both shapes) stay.
- **Distance to 12:** the lane alone does not reach it in any state.
