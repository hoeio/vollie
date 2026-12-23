# R85 result (kit r51, block D; scored against prereg/R85-b1s-microbench.md as tagged `prereg-R85`, and R85-amendment-1)

*Correction 2026-12-23 (lead): two earlier r51 reports arrived after this file was first written. By amendment 1 **the scored run is 2026-12-22 19:34**; its
score is in "Final score" at the end of this file. The text between here and that section scores the 2026-12-23 10:31 run and is now descriptive.*

Source: `vollie-c3probe-r51-2026-12-23T1031.json` (sha256 `054cd02f1dee00986bab64d314ee07a8e09ec0730f3020e96db232a87e183f58`). Run
2026-12-23 10:31:09 to 10:46:55, not stopped early, power saving off, unplugged before every block, deep-sleeping list on. Parser `tools/c3_probe_parse.py`,
the hash in section 6. All measured numbers *device*; ratios are arithmetic on them. Blocks A to C are reruns and score nothing (R84 stands).

**Provisional on one point:** the owner may have run the probe more than once and this is the only r51 report received. Amendment 1 scores
the earliest non-void run; if an earlier one turns up, it replaces this one. The report names app 1.51.0+51 but cannot show the APK's hash.

| cell | verdict | numbers |
|---|---|---|
| D-ID | **PASS** | 100,000 rows, 0 mismatches for no-sub and for b1s; both broken controls caught (42,902 and 30,488) |
| D-HOT (cpu 4) | **VOID (placement)** | pinning to cpu 4 failed (`pinned=0`); all 66 timed reps ran on cpu 7, so no valid A78 cell and no h |
| D-COLD | **PASS** (c ≥ 1.08) | **c = 1.130** (b1s 22.957 / 22.561, no-sub 20.813 / 19.463 GB/s); neighbouring pairs 1.103 and 1.159 |

## Placement: what D-COLD really measured

The worker meant for cpu 4 ran elsewhere in every cell: at cpu 3 (an A55) at start and end of all six kernel cells. The other three stayed on 5, 6, 7.
Section 3 voids c only if placement differs among the four `nosub` / `b1s` cells; it is the same in all four (as far as start and end
samples show), so c is scored. But it is the ratio on **two A78, the X1 and one A55**, not on cpus 4 to 7. Why the pin to cpu 4 was refused is not known.
The absolute GB/s, `read` included, carry the same caveat.

Caps fell during the sequence (2,419 / 2,841 at the first cell to 1,555 at the last); the four scored cells ran at 2,150 to 1,785. All
four gates timed out at 180 s (headroom 0.69 to 0.75). Recorded, not voids.

## Predictions (section 4)

| # | quantity | predicted | measured | score |
|---|---|---|---|---|
| D1 | identity | 0 and 0 (P pass 0.93) | 0 and 0 | hit |
| D2 | h, cpu 4 | 0.80 (0.71 to 0.92) | void | not scored |
| D3 | cycles per block, cpu 4 | 7.0 / 4.9 / 3.9 | void | not scored |
| D4 | c | 1.09 (1.02 to 1.18); P pass 0.52 | 1.130, pass | hit |
| D5 | u = b1s ÷ read | 0.90 (0.80 to 1.02); P(≥ 0.95) 0.3 | 0.967; 0.95 line met | hit (band) |
| D6 | no-sub ÷ stock, cold | 1.15 (1.05 to 1.27) | 1.181 | hit |
| D7 | read GB/s | 27 (22 to 31) | 23.55 | hit |

Five bands scored, five hits. Brier over the three outcomes with a probability (D1 0.93, D4 pass 0.52, u ≥ 0.95 0.3; all happened): 0.242.
u needs care: its two `read` cells sit at the ends of the sequence, at 2,419 and 1,555 MHz (24.16 and 22.94 GB/s), the b1s cells between.

Reported, not scored: X1 (cpu 7, pinned, 2,841 MHz) hot, stock / no-sub / b1s 4.07 / 3.77 / 3.35 cycles per block, b1s ÷ no-sub 0.887.
The mislabelled "cpu 4" cells, also on cpu 7, give 0.897. Their printed cycles (0.8 to 1.0) use cpu 4's clock and are meaningless. b1s ÷ stock cold 1.334.
Block B's rerun ended again with `hang at=pers exit=4`, as in R83 and R84.

## What follows (section 5, D-COLD pass with D-ID pass)

- Tom writes the runtime patch: b1s on top of 0017, off by default behind its own variable; host gate: per-chunk perplexity identical to stock at `-b 512`,
  `-ub 32` and `-ub 1` on the three subjects. A decode arm needs its own pre-registration and the owner's word.
- Bonnie prices c into Z5's CPU term, stating the placement caveat.
- c is a gain on a cold mat-vec, not a token rate. It does not touch B16's GPU problem (R84 A).
- The next kit must refuse, or re-place and say so, when a pin fails.

## Final score (added 2026-12-23): the 2026-12-22 19:34 run

| run (`started`) | JSON sha256 | role |
|---|---|---|
| 2026-12-22 19:32:46 | `fb4d932d…42ad` | **void**: stopped early after block A; block D never ran |
| 2026-12-22 19:34:56 | `fcd9461f…7ff0` | **scored** (earliest non-void): complete, power saving off, unplugged before every block |
| 2026-12-23 10:31:09 | `054cd02f…3f58` | descriptive |

| cell | verdict | numbers (*device*; ratios arithmetic) |
|---|---|---|
| D-ID | **PASS** | 100,000 rows on cpu 4 (pinned), 0 mismatches for no-sub and b1s; both broken controls caught |
| D-HOT (cpu 4) | **core gain confirmed** (h ≤ 0.85) | **h = 0.819** (b1s 1.7128, no-sub 2.0916 ns per block); 6.75 / 5.06 / 4.14 cycles per block for stock / no-sub / b1s |
| D-COLD | **PASS** (c ≥ 1.08) | **c = 1.125** (b1s 18.227 / 16.573, no-sub 15.745 / 15.196 GB/s); neighbouring pairs 1.158 and 1.091 |

- **D-HOT cells.** The thread stayed on cpu 4 throughout. Positions 2 (b1s), 4 (no-sub) and 5 (stock) are void because a clock sample differed from
  2,419 MHz; each arm keeps one valid cell, which is what h uses. With all cells h would be 0.823.
- **D-COLD placement.** The workers for cpus 4 and 7 were off their cpus in every cell. In the four scored cells the start and end samples are the same:
  cpus 2, 5, 6, 1. So c is scored, on **two A78 and two A55**, not on cpus 4 to 7. Caps in those cells: 2,419 / 2,841.
- **Pins.** The refused cpu differs by run (cpu 7 hot, cpus 4 and 7 cold here; cpu 4 on 2026-12-23). The cause is not known. c on the intended four
  cores has not been measured; the runs give 1.125 and 1.130 on two other placements.

| # | quantity | predicted | measured | score |
|---|---|---|---|---|
| D1 | identity | 0 and 0 (P 0.93) | 0 and 0 | hit |
| D2 | h | 0.80 (0.71 to 0.92); P confirmed 0.65 | 0.819, confirmed | hit |
| D3 | cycles, stock / no-sub / b1s | 7.0 / 4.9 / 3.9 (6.3 to 8.2 / 4.4 to 5.9 / 3.4 to 4.8) | 6.75 / 5.06 / 4.14 | hit |
| D4 | c | 1.09 (1.02 to 1.18); P pass 0.52 | 1.125, pass | hit |
| D5 | u = b1s ÷ read | 0.90 (0.80 to 1.02); P(≥ 0.95) 0.3 | **0.710**; 0.95 line not met | **miss** |
| D6 | no-sub ÷ stock, cold | 1.15 (1.05 to 1.27) | 1.169 | hit |
| D7 | read GB/s | 27 (22 to 31) | 24.52 | hit |

Six of seven bands hit. Brier over D1 (0.93), D2 confirmed (0.65), D4 pass (0.52) and u ≥ 0.95 (0.3, did not happen): 0.112. The two A55 may explain
the low u (a compute-bound mat-vec loses more on them than a plain read does); this is a reading, not a measurement.

The verdict on D-COLD does not change, so "What follows" above stands.
