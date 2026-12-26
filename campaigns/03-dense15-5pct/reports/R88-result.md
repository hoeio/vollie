# R88 result (kit r55; scored against prereg/R88-done-flag-join-two-column-kernels.md, commit `052361b`)

Source: `device/vollie-c3probe-r55-2026-12-25T194736.json` (sha256 `90f799b5e6d15a1bd4feb52fa239909a411efcfc2fafb5155ae0c24e27b48b36`; the owner sent two identical copies). Parser output beside it.
Run 2026-12-25 19:47:36 to 19:54:32, both blocks finished, no hang. Power saving off, charger out, deep-sleeping list on, battery 59 to 56 %. The gate timed out before `r88j` and passed before `r88w`.
The commit was pushed before the run; the tag `prereg-R88` was not on the remote when this was scored. The report cannot show the APK's hash.
Measured numbers are *device*; tok/s and acceptances needed are *estimated*. Triples are Yi / Llama-2 / DeepSeek.

## 1. Verdicts

| line | verdict | numbers | lines (pass / kill) |
|---|---|---|---|
| **A** done-flag join | **PASS** | best valid cell (direct output, 30 us pad): mean **56.6 us**, p90 59.1, misses 0 of 600, wrong 0 | ≤ 60 us, misses ≤ 5 %, no wrong / ≥ 150 us or misses > 20 % everywhere |
| A, inference | **true** | event seen 1,239 to 1,431 us (medians) after the flag, over 500 us on 150 of 150 in each zero-miss cell | median > 500 us |
| **B-GPU** second column | **not measured** | none of the new GPU kernels compiled on the phone (section 3) | ≤ 1.35 both / > 1.70 either |
| **B-CPU** second column | **PASS** | 1.449 (rows of 4096), **1.721** (rows of 11008); identity 8 of 8, control caught 8 of 8 | worse shape ≤ 1.75 |

B as a whole is not decided. By section 4 of the pre-registration the draft road is therefore neither closed nor cleared, and ET24 is not triggered.

## 2. Joins

| cell | mean us | misses | GPU MHz |
|---|---|---|---|
| launched, first / last | 254.5 / 356.1 | | 840 / 676 |
| copy, pad 0 / 30 / 60 | 3,633 / 67.6 / 116.3 | 50 / 0 / 0 % | 840 / 840 / 676 |
| direct, pad 0 / 30 / 60 | 3,918 / **56.6** / 93.8 | 50 / 0 / 0 % | 676 / 676 / 676 |
| pad 100 and spin, both forms | not measured | | |

- **R87's inference was right.** The host sees a flag inside a running submission and sees the OpenCL event only more than 1 ms later. R87's D2 stays a kill for event-based joins; a flag join is a different method, and it works.
- **Margins.** The pass is by 3.4 us, in one cell of one run. At pad 0 every join inside a submission missed; between 0 and 30 us nothing was tried. How often a 30 us pad misses in a real decode, with other work on the CPU, is not known. A miss needs a safe fallback.
- **Not measured:** pad 100 and both spin forms were refused by the probe's own 16 ms cap (projected 16,067 and 19,667 us per submission). No line needs them.

## 3. Why the GPU's second column was not measured (our faults, not the phone's)

1. **The kernel source used variadic macros.** The phone's OpenCL compiler rejects them ("OpenCL does not support variadic macros"), so w1, w2, w3 and the control all failed to build. The host test accepted them.
   Reproduced on the host: `clang -x cl -cl-std=CL2.0 -fsyntax-only -pedantic-errors` gives the same refusal, so this check goes before every kit with a new kernel.
2. **The cells read the GPU clock from a file the app may not open** (known since R74), so `gmhz` was -1. Even valid cells would have failed the 5 % clock condition. The readable file (`devfreq/cur_freq`) is already used elsewhere in the same report.

The kernel is therefore untested, not slow. A later run may fill only this block, with the lines unchanged.

## 4. What the CPU number does to the price: the line was too loose

**B-CPU passed its line, and width 2 on the CPU is still not worth building.** The pre-registration says a pass "is proposed as a build". The re-pricing says no, so the lead does not recommend it.

- memo-33 assumed 1.65 for arithmetic only, hidden behind memory time, so a whole second position would cost 1.19 of the body time. The phone shows 1.51 to 1.52 (byte-weighted over the two shapes; attention rows priced as the 4096 shape).
- Each extra position adds almost a full position of arithmetic: 21 → 31 → 42 ms (4096) and 22 → 38 → 54 ms (11008). Cores were at their maximum clock in the first shape, so this is not heat.

| width 2 on today's CPU path (*estimated*) | memo-33 | with R88's cost | today (*device*) |
|---|---|---|---|
| scored prompt | 8.97 / 6.79 / 7.13 | **7.36 / 5.58 / 5.92** | 7.55 / 6.44 / 6.53 |
| prompt set | 8.09 / 7.33 / 7.49 | **6.63 / 6.03 / 6.22** | |

**Draft on the lane.** First-guess acceptance needed for 12 at width 2, flag joins at 56.6 us, one join per FFN, shortlist head ("-" = not reachable with every guess right):

| GPU cost of a second column | both engines at 45.2 GB/s | at R87's `Pb` rates |
|---|---|---|
| 1.0 (free) | 0.44 / 0.68 / 0.65 | 0.66 / 0.77 / 0.87 |
| 1.2 | 0.56 / 0.83 / 0.78 | 0.80 / 0.93 / - |
| 1.35 (the pass line) | 0.64 / 0.93 / 0.87 | 0.89 / - / - |
| 1.7 | 0.79 / - / - | - / - / - |

Measured acceptance (*host*): own layers 0.342 / 0.534 / 0.387; the public Llama-2 layer 0.680. So **even a B-GPU pass would not make this road reach 12 on all three** with anything measured so far.
This assumes that the CPU's extra time beside the GPU equals its extra time alone; that was not measured. A better two-position CPU kernel would lower it.

**What A gives without any draft.** Lane stage 2 as designed (width 1, four joins per layer, today's head), after memo-32's median factor:

| rates | launched joins | flag joins, 56.6 us |
|---|---|---|
| 45.2 GB/s | 8.03 / 7.14 / 7.14 | 9.99 / 8.69 / 8.56 |
| `Pb` (R87) | 7.10 / 6.82 / 6.41 | **8.59 / 8.21 / 7.53** |
| 30 s hot cell (R87) | 5.33 / 5.22 / 4.92 | **7.48 / 7.32 / 6.59** |

Against today's 7.55 / 6.44 / 6.53, the lane becomes a gain when cool and about equal to better when hot. It is below 12 everywhere. Perfect balance between engines is assumed.

Arithmetic: `memo-33-work/lead_r88_reprice.py`, output beside it.

## 5. Predictions

| # | predicted, 80 % band | measured | band | P(pass) / P(kill) | outcome | Brier pass / kill |
|---|---|---|---|---|---|---|
| A | 120 us (50 to 300) | 56.6 | hit | 0.15 / 0.45 | pass | 0.723 / 0.203 |
| A, inference | P true 0.60 | true | | | true | 0.160 |
| B-GPU | 1.60 (1.25 to 2.20) | not measured | | 0.20 / 0.40 | not scored | |
| B-CPU | 1.60 (1.40 to 1.90) | 1.721 | hit | 0.70 | pass | 0.090 |

## 6. What the lead proposes

1. **Build lane stage 2 with flag joins, width 1**, with a fallback on every missed flag. It needs its own pre-registration, and the full-set perplexity gates of the lane before a decode is scored.
2. **Fill B-GPU as one short block of that kit**, not as a round of its own: both faults fixed, compiler check on the host first, lines unchanged.
3. **Do not build width 2 on the CPU path, and do not start ET24 or T33-D** on these numbers.

The goal stays 12 on each subject. After R88 no known combination reaches it on all three.

## 7. Added 2026-12-26: B-GPU measured in R89's kit (r56)

**B-GPU: PASS** (*device*): 1.273 (tall) / 1.251 (wide), lines ≤ 1.35 / > 1.70. Prediction 1.60 (1.25 to 2.20): hit; Brier 0.640 / 0.160. The CPU repeat gave 1.470 / 1.688 (section 1: 1.449 / 1.721).
Beside the CPU the GPU's second column costs 1.266 / 1.306, and the CPU's beside the GPU 1.436 / 1.629. Consequence: [R89-result](R89-result.md) section 4.
