# R93 result (kit r59; scored against prereg/R93-lane-decode-repeat.md, tag `prereg-R93` = `15c9020`)

Source: `device/vollie-research-r59-2027-01-01T092531.json` (sha256 `a6ca7fdf…8ed6`; the owner sent two identical copies), parser output beside it.
Run 2027-01-01 09:25 to 11:01, complete, no stop. Charger out, power saving off. Battery 92 % to 40 %, 17.9 °C at the start, at most 28.9 °C. Both libraries and all three model files have the registered hashes. All 54 scored runs are usable.
Measured numbers are *device*. Triples are Yi / Llama-2 / DeepSeek.

## 1. Verdicts

| line | verdict | numbers | pass / kill |
|---|---|---|---|
| **S** moving share, F ÷ G | **not measured** (Yi) | no class with two runs of each arm / 0.994 / 1.025 | ≥ 1.04 on all / < 1.01 on two |
| **K** first token | **no pass, no kill** | G runs over 200 faults: 1 / 4 / 2 of 6; no run above 600 ms | ≤ 1 per subject / stalls |
| **LF** lane, fixed share, F ÷ T | **no pass, no kill** | usable 1.098 / 1.053 / 1.064; gated 1.104 / none / 1.115 | gated ≥ 1.10 on all / < 1.00 on two |
| **LG** lane, moving share, G ÷ T | **no pass, no kill** | usable 1.179 / 1.040 / 1.067; gated 1.193 / none / none | the same |

S could not have passed whatever Yi gave: Llama-2 and DeepSeek are both under 1.04.

| median tok/s, all clocks (best run) | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| T, today's decode | 7.50 (7.55) | 5.81 (5.86) | 5.92 (6.33) |
| F, lane, fixed share | 7.45 (9.49) | 6.12 (6.31) | 6.07 (6.61) |
| G, lane, moving share + band + KV lock | 8.59 (9.28) | 6.04 (6.31) | 6.08 (6.22) |

These medians mix clock states; on Yi G had more fast-clock runs than F. Use the verdict table for ratios.

**In plain words: the kit's repairs held, and the lane is again faster than today on all three, but by only 4 to 7 % on Llama-2 and DeepSeek.** That is less than in R90 and below the line.

**Correctness held:** F repeats its tokens on every subject, no sampled product differs, no GPU fault. One submission was slow (23.1 ms, in a Yi run); in R92 that ended the round, here it was counted and the GPU stayed on.
**No F or G speed is a campaign result:** the quality gate has not run.

## 2. Why the lane gained less than in R90

Same state in both rounds (A78 at 1,555 MHz, GPU at most 500 MHz), medians of runs ([lead_wait.py](r93-work/lead_wait.py)):

| | T ms per token | F ms per token | T ÷ F | F: main thread's queue wait, ms per token | F: misses per run | free swap before F |
|---|---|---|---|---|---|---|
| Llama-2, R90 | 159.4 | 141.2 | 1.13 | 6.5 | 31 | 180 MB |
| Llama-2, R93 | 160.9 | 150.7 | 1.07 | 12.7 | 78 | 0 MB |
| DeepSeek, R90 | 167.6 | 143.7 | 1.17 | 5.9 | 20 | 190 MB |
| DeepSeek, R93 | 165.5 | 156.3 | 1.06 | 13.2 | 77 | 0 MB |

- **Today's decode did not change; the lane did.** In lane runs the main thread, pinned to core 4, is ready to run but waits for its core. In today's decode that wait is 0 to 2 ms per token (medians).
- **It is pushed off the core about 1,500 to 2,000 times per lane run,** against 10 to 50 times in today's (medians of these two models).
- **A late main thread makes the GPU give up.** A miss is a GPU product whose input did not come from the CPU within 2.5 ms. Of all 2,232 misses of the round, 1,675 were on the attention output.
- **The wait tracks the loss closely.** Over the 10 F runs of both rounds: r = 0.95 (Llama-2) and 0.98 (DeepSeek), about 1.4 ms per token lost for each ms of wait.
  The fitted line at zero wait gives 133 and 136 ms per token, or about 7.5 and 7.3 tok/s (*estimated*, outside the measured range).
- **Who takes the core is not known.** Swap was full in this round and not in R90, so the kernel's memory reclaim is one suspect; the GPU driver's own threads are another. The kit does not record it. This is a correlation, not a proven cause.

## 3. What each part of G did

- **The KV lock works as intended.** It pinned 60.8 MB on Llama-2, which is 14,848 pages. F had a median of 15,978 faults in token 1, G 292; the token took 200 ms instead of 330. Today's decode has the same problem there: 15,461 faults, 284 ms.
  K still missed its line, because 132 to 975 faults remained.
- **The band does not stay in memory.** On Llama-2 and DeepSeek every G run ended with about 0.92 of the CPU's pages resident; F had 1.00 at the start and end of all its runs. So no G run there can pass the residency gate. On Yi five of six G runs did.
- **The moving share cut the CPU's wait for the GPU** from 22.1 to 11.2 ms per token on Llama-2 and from 14.8 to 8.9 on DeepSeek, but the token time hardly changed (F ÷ G 0.994 and 1.025). G had more misses and more page faults.
- **On Yi, where memory is not short, G looks better:** at 1,555 MHz 121.5 and 113.2 against 117.7 to 134.2 ms for F, with different GPU clocks. This is reported only; no class had two runs of each arm. It is the opposite of R92's hot Yi runs (0.96 and 0.90).
- **F never passes the gate on Llama-2** because of the faults: the KV in five runs, 984 faults over the whole run in the sixth. The lock was only tested together with the band, which breaks the gate by itself.

## 4. Predictions

| # | predicted (80 % band) | measured | band | P | Brier |
|---|---|---|---|---|---|
| S | 0.98 / 1.00 / 1.00 (± 0.06) | not measured / 0.994 / 1.025 | - / hit / hit | pass 0.08, kill 0.60 | not scored |
| K, faults in token 1 | 30 (5 to 1,500) | 14 / 292 / 168 (medians) | hit | pass 0.50, kill 0.25 | 0.250, 0.063 |
| LF | 1.10 / 1.13 / 1.15 (± 0.10) | 1.098 / 1.053 / 1.064 | hit, two in the lower part | pass 0.30, kill 0.04 | 0.090, 0.002 |
| LG | 1.08 / 1.12 / 1.14 (± 0.12) | 1.179 / 1.040 / 1.067 | hit | pass 0.20, kill 0.06 | 0.040, 0.004 |
| round runs to its end | | yes | | 0.80 | 0.040 |

## 5. Decisions

- **The full quality gate is not run:** it was tied to a pass of LF or LG.
- **Section 5 of the pre-registration names no step for this outcome** (nothing passed, nothing killed). The lane, the moving share and the lock all stay open.
- **Proposed, not started: R94, aimed at the main thread's wait,** with new lines fixed first:
  1. Record which of our own threads run on core 4, and for how long, so that the cause is seen and not guessed. Kernel threads cannot be read by the app; what our threads do not explain would point to them.
  2. An arm that moves the main thread away from the contended core or keeps other threads of the process off it.
  3. An arm with the KV lock but **without** the band: the lock worked, the band is what leaves memory.
- **Worth, if the wait went away completely:** about 7.5 and 7.3 tok/s on Llama-2 and DeepSeek in the slow clock state (*estimated*).
- **Distance to 12:** not reached in any state; the best single runs are 9.49 / 6.31 / 6.61.

## 6. Note 2027-01-01, after the scoring (no verdict moves)

- **"Our own threads or the kernel's" has a first answer in the same report** ([lead_threads.py](r93-work/lead_threads.py), [output](r93-work/lead_threads-out.txt)). In lane runs the threads of our process that are not the four compute threads use about 0.05 to 0.08 of a core more than in today's decode.
  The process wakes up 1,030 to 1,490 times a second, close to the 880 to 1,450 times a second that compute threads are pushed off. So a thread of our own process, most likely the OpenCL driver's, is now the first suspect. Its name and core were not recorded.
- The two CPU counts cover slightly different windows, so the difference is rough. [R94](../prereg/R94-helper-threads.md) records it and tests the fix.
