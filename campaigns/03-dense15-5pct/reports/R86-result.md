# R86 result (kit r52; scored against prereg/R86-lane-parts-and-b1s-decode.md, commit `8875741`, and R86-amendment-1)

**Both parts are scored; part 2 is at the end of this file.** *(As first written: part 2 is open,* *the battery ran out during it; the owner runs R86 again.)*

*Correction 2026-12-24 (lead): part 2 never started. Kit r52 has an app fault between the parts (R86-amendment-2); no cut part 2 file exists. Part 2 runs on kit r53. Part 1 is not affected.*

Source: `device/vollie-c3probe-r52-2026-12-24T180032.json` (sha256 `c83375eaa7297afa060d0b22c9c3b07f931bcff87cfd018bf21734cb9bf25a2a`), run 2026-12-24
18:00:32 to 18:10:06, not stopped early, power saving off, unplugged, deep-sleeping list on. Parser `tools/c3_probe_parse.py`, output beside the JSON.
Measured numbers are *device*; ratios are arithmetic; tok/s are *estimated*. The report cannot show the APK's hash. The tag `prereg-R86` did not exist on
the remote when this was written; the pre-registration commit was pushed before the run.

## Verdicts, part 1

| block | verdict | numbers | lines (pass / kill) |
|---|---|---|---|
| **K** GPU column kernels | **between, close to the kill line** | S2 kg **1.614** (11008 x 4096: 1.428; 4096 x 11008: 1.801); M 2.581; r83m 2.509 | ≤ 1.30 / > 1.67 |
| **Z** CPU strips | **KILL** | k1zm ÷ K1 = **0.934** (16.26 against 17.41 GB/s); identity 0 of 608,256 rows wrong | ≥ 1.25 / < 1.05 |
| **P** pair | **between** | K1 **12.95** beside GPU row **24.23** GB/s | K1 ≥ 16 and GPU ≥ 24 / K1 < 11.7 |
| **J** joins | **between** | misses 100 / 92 / 30.7 / 3.3 % at 0 / 30 / 60 / 100 us; start after the pad 1.02 us; no wrong output; late write seen | ≤ 1 % at ≤ 60 us / > 5 % at 100 us |

No cell is void. Identity of S2 and M holds in 12 of 12 configurations each, sub-group size 64, all pins held at the scored samples.

- **K** ran at a steady 840 MHz GPU clock and the seeds agree within about 6 %, so the value is not a clock effect. S2 is good on the FFN-up shape and poor on
  the wide one, where texel loads alone take 77 % of its time.
- **Z:** caps fell during the ABBA (2,419 to 1,785), and K1's second cell had the lowest cap; K1 is still faster in both halves (0.926 and 0.942). k1zm is closed.
- **b1s** in the same cells: 25.76 GB/s dense, read 24.60. K1 at keep 0.6 touches bytes at 17.41, so skipping columns on the CPU gives back much of what it saves.
- **P:** its gate timed out at 180 s (headroom 0.655); recorded, not a void. In the two later cells the GPU cap fell to 676 and 540 MHz, so "S2 beside k1zm"
  (16.17 and 13.19 GB/s) is not at the clock of the first cell.
- **J, beyond its line:** the chain did not beat the launched join. Median join time was 1,223 / 1,288 / 601 / 443 us at the four margins, against 200 and 232 us
  launched; joins that hit still took 235 / 279 / 419 us at 30 / 60 / 100 us. The price formula puts the 100 us chain at 78 us. The measured time contains
  a delay the formula does not have; its cause is not known. **So the launched row below is the one the measurement supports.**

## Predictions

| # | quantity | predicted, 80 % band | measured | band | P(pass) / P(kill) | outcome |
|---|---|---|---|---|---|---|
| K1 | kg of S2 | 1.5 (1.1 to 2.4) | 1.614 | hit | 0.28 / 0.40 | neither |
| K2 | kg of M | 1.65 (1.4 to 2.1) | 2.581 | **miss** | 0.05 / 0.45 | over the kill value |
| Z | k1zm ÷ K1 | 1.28 (1.05 to 1.55) | 0.934 | **miss** | 0.55 / 0.10 | kill |
| P | K1; GPU | 15.5 (12.5 to 17.5); 25 (21 to 29) | 12.95; 24.23 | hit | 0.35 / 0.07 | neither |
| J | misses at 60 us | 2 % (0.2 to 15 %) | 30.7 % | **miss** | 0.40 / 0.25 | neither |

Two of five bands hit. Brier 0.133 on the passes, 0.268 on the kills. The misses all lean the same way: too optimistic.

## Price with the measured numbers (*estimated*; `memo-30-work/lead-r86-part1-price.txt`, table script unchanged)

| stack | 2,150 MHz: Yi / Llama-2 / DeepSeek | 1,555 MHz |
|---|---|---|
| S2 1.61, K1 12.95, launched joins | **10.39 / 8.88 / 8.71** | 9.99 / 8.60 / 8.32 |
| the same, chain at the formula's 78 us (not supported by J) | 11.71 / 9.81 / 9.55 | 11.20 / 9.46 / 9.09 |
| dense GPU rows, K1 12.95, launched joins | 9.35 / 8.30 / 8.18 | 9.03 / 8.05 / 7.84 |

**No row reaches 12 on any of the three subjects.** The 14.79 / 12.13 / about 12.6 written before this run assumed kg 1.5, a CPU rate of 20.8 GB/s and
34 us joins; the CPU rate and the joins failed by much more than kg did. HS would add about 1 tok/s on DeepSeek and leaves Llama-2 near 9.

## What follows

- Section 4's "build the lane" needed K, Z and J to pass. None did, so the lane runtime is not built on these numbers.
- Z kills: K1 stays. The section's fall-back rate of 16.6 GB/s holds for the CPU alone; beside the GPU it is 12.95.
- Part 2 is still worth running: b1s costs no perplexity budget and does not depend on the lane.

## Part 2, scored 2026-12-24: b1s in real decode

Source: `device/vollie-research-r53-2026-12-24T211909.json` (sha256 `0e35ec689bcaaa64d8763ad96ef3aa6a4c860e163ddec563705d9d7bb3164673`), kit r53, run 21:19:09 to
22:14:55, 42 of 42 runs, not stopped early, power saving off, unplugged, deep-sleeping list on, battery 90 to 63 %. Parser `tools/c3_decode_parse.py`, output beside the
JSON. The three model files' end hashes are right; every arm marker is right; no gate timed out; no run is void.

| subject | quad ratios b1s ÷ nosub | **D (median)** | decode nosub / b1s, median tok/s | same tokens |
|---|---|---|---|---|
| Yi | 0.963, 0.930, 0.965 | **0.963** | 7.23 / 7.55 | yes |
| Llama-2 | 1.012, 0.958, 1.009 | **1.009** | 6.27 / 6.44 | yes |
| DeepSeek | 0.977, 0.978, 0.927 | **0.977** | 6.29 / 6.53 | yes |

**D: KILL** (over 0.97 on two subjects, Llama-2 and DeepSeek; pass was ≤ 0.93 on each). b1s does not go on choice A's build list: that needed D ≤ 0.97 on at least two
subjects, and only Yi has it. **T: tokens equal on all three.**

| # | predicted | measured | score |
|---|---|---|---|
| D | median subject 0.92 (0.87 to 0.97); P(pass) 0.40, P(kill) 0.08 | 0.977, kill | **miss**; Brier 0.16 on the pass, 0.85 on the kill |
| T | equal, P 0.96 | equal | hit |

**Beside the verdict (does not change it):**

- **Clock-matched tokens** say b1s is faster by a little everywhere: token time ratio at the A78 clock with the most tokens is 0.953 (Yi, 2,227 MHz), 0.978 (Llama-2, 1,881) and 0.960
  (DeepSeek, 1,881). So the kernel's gain is real and about 2 to 5 %, well under the 11 % of R85's cold cells (c 1.125).
- **Llama-2's quads are noisy.** Its slowest b1s runs are the first gated run (5.45 tok/s) and the last (5.96 tok/s, cap 1,555 MHz, 239 MB lost in the wait). nosub has such runs too (Yi 6.50,
  DeepSeek 5.93). Three quads cannot separate a 2 % gain from this.
- **Time to first token fell by about 13 % on all three** (15.3 to 13.4, 21.8 to 19.0, 17.0 to 14.8 s; ratios 0.875 / 0.873 / 0.871). No line was written for it, so it is an observation, not a result.

## Where R86 leaves the goal

Best measured decode in this round: 7.55 / 6.44 / 6.53 tok/s (*device*, b1s, median of 6). The best lane the measured parts support: 10.39 / 8.88 / 8.71 (*estimated*, not built).
The goal is 12 on each. **It is out of reach with every lever priced so far, on all three subjects.** The direction is the owner's decision.

*Correction 2026-12-24 (lead): the lane price 10.39 / 8.88 / 8.71 above is too high; it leaves out the tail of the joins. See `memo-31-work/bonnie-lane31.md` (centre 9.30 / 8.15 / 8.05, median 8.45 / 7.26 / 7.25, estimated).*
