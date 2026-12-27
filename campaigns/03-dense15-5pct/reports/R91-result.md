# R91 result: campaign 1's Vollie against stock llama.cpp, same session (scored against prereg/R91-c1-stock-vs-vollie-same-session.md, commit `c78f5ae`)

Source: `device/vollie-r91-2026-12-27T144004.json` (sha256 `bebdffd9…7235`), parser output beside it. App "Vollie vs stock" 1.0.0+1.
Run 2026-12-27 14:40 to 15:02, eight blocks in the order V S S V S V V S, each block completed on its first attempt. All 24 scored runs are valid. Charger out, power saving off, battery 99 % to 93 %, 22.8 to 28.9 °C, CPU clock cap at its maximum (2,419 / 2,841 MHz) before and after every scored run. Library and model hashes as registered.
Measured numbers are *device*. The tag `prereg-R91` did not exist when this was scored; the pre-registration was pushed before the run.

## 1. Verdicts

| line | verdict | numbers |
|---|---|---|
| Vollie 1 is faster than stock, same session | **CONFIRMED** | pair ratios 1.32 / 1.33 / 1.33 / 1.33 (needed: all > 1.00, R ≥ 1.10) |
| the headline's factor of about 2.2 holds | **NO** | **R = 1.331** (needed ≥ 2.0) |
| 20 tok/s reached again (reported, not scored) | yes | V median 22.89 |

| scored runs | V, Vollie 1 | S, stock | V ÷ S |
|---|---|---|---|
| decode tok/s, median of 12 (range) | **22.89** (20.85 to 23.03) | **17.21** (17.01 to 17.27) | 1.33 |
| time to first token, ms, median (not a registered line) | 3,108 | 4,008 | 0.78 |

**In plain words: campaign 1's Vollie is about 1.33 times as fast as stock, not 2.2 times.** The speed itself is real and was higher than in campaign 1 (22.89 against 20.51). Stock was much faster than the 9.4 it was compared with.
It agrees with R71 (1.31, another Granite file, not interleaved). Vollie 1 spends +1.91 % perplexity (*host*), so this is speed at that price.

**Why stock read 9.4 in R25 is not explained by this round.** Phone state and load settings of that day were not reproduced here.

## 2. Predictions

| quantity | predicted (80 % band) | measured | band |
|---|---|---|---|
| V | 20.0 (15.0 to 22.5) | 22.89 | miss, better |
| S | 14.0 (9.0 to 17.5) | 17.21 | hit |
| R | 1.42 (1.20 to 1.90) | 1.331 | hit |

Brier: faster 0.010 (P 0.90), R ≥ 2.0 0.005 (P 0.07).

## 3. What follows

- The README's campaign 1 line gets the dated correction this pre-registration asked for. Campaign 1's own files stay frozen.
- Limits: one phone, one file, one session, a warm start and a cool phone at full clock.
