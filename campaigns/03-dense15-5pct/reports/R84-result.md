# R84 result (kit r50; scored against prereg/R84-probe-lane-v2.md as tagged `prereg-R84`, amendment 2 for block C)

Source: `reports/device/vollie-c3probe-r50-2026-12-22T1808.json` (sha256 `32595fcb…f2cb`, committed at `76b289e`). Run 18:08:59 to
18:16:30, not stopped early, power saving off, unplugged in every block, deep-sleeping list on, every r16 gate passed (no timeout).
Parser: `tools/c3_probe_parse.py` as of amendment 2 (`d46666c`, sha256 `83a8c603…1177`, the hash amendment 2 names); the HEAD parser
(`76b289e`, sha256 `9839d870…`) prints the same text. Kernel source hashes on the device match §0 and amendment 2 §1. Amendment 1
(kit r49) was never run. All measured numbers *device*; kg, k6, ρ, medians and Brier are arithmetic on them; Z5 prices *estimated*
(`reports/memo-25-work/clyde_r84_z5.py`, loaded unchanged).

| block | as written | numbers |
|---|---|---|
| A (strip v2: kg, A2) | **KILL** (kg > 2.0, and A2 sum < 38 GB/s; either alone kills) | kg at keep 0.6 **3.162** (median of 6: 2.825 / 2.804 / 2.829 on 11008 × 4096, 3.628 / 3.495 / 3.975 on 4096 × 11008); per shape 2.825 / 3.628; kg at keep 1.0 3.059; A2 sum **25.21 GB/s** (GPU 8.60, CPU 16.61; at 840 MHz, thermal level 0); row kernel 28.86 GB/s at 840 MHz, median over all row cells 23.32 (throttled cells included); no v2 cell tripped the cap; no hang; numerics: no faulty kernel (max_err_hw_rms ≤ 4.9e-6), strip v2 at 1.0 = row in 0 differing elements (6 of 6) |
| A-E6 | **KILL** (k6 > 1.10) | k6 **1.328** (median of 6: 1.335 / 1.307 / 1.352 / 1.161 / 1.432 / 1.322); E6 v2 = strip v2 element for element (12 of 12) |
| A-ATT (diagnosis, not scored) | **ρ ≤ 0.10: strict `fma()` is the main cause** (software `fma()`, `fp_fma` = 0) | ρ = 0.0475 (projections for both, as written); method check: `r83` on 11008 × 4096 125.8 ms, inside 48.5 to 194; all 12 `r83` cells void at pre-flight (115.8 to 178.6 ms projected); u = t(strip v2) ÷ t(`r83m`) = 1.27; `private_b`: strip v2 272, E6 v2 272, `r83` 232, `r83m` 144 |
| B (F under the cap) | **VOID** (`r46 b hang at=pers exit=4`; child rc 4 after 26.4 s) | ngroups 6 (launch_max 1,965 µs); no J_F or r_F; no cap trip |
| C (Q6_K head, amendment 2) | **KILL** (by elimination; see below) | `q6k4g` compiled (clc rc 0, `build_err` 0) but `wg_max` 128, `private_b` 520: `r84 c void kern=q6k4g reason=wg_max`; no `q6k4g` cell ran; g6 not measured |

## Block C: why kill and not void

Amendment 2: pass and between both require `q6k4g` to be "correct" with a counted cell (no launch error, `ok` = 1); void covers only a
block that did not run or did not finish its `q6k4g` cells "for reasons other than the kernel". Here the reason is the kernel: on the
660's compiler (E031.38.01.08) its register use caps the work-group at 128, while upstream launches it with local size 64 × 4 = 256
(`ggml-opencl.cpp`, `local_work_size {64, 4, 1}`), so upstream's own enqueue would fail too. No written outcome other than kill fits,
and the amendment says "whether this driver builds upstream's kernel is exactly what the block asks". The literal kill clause says
"does not compile or is not correct"; it compiled, so this is kill by elimination, flagged for the lead.

Diagnostic (`q6k2`, not scored; share cells ran at thermal level 3, GPU 676 MHz): Llama-2 share (18,560 rows, upstream route) alone
26.08 GB/s, beside four CPU threads 19.96 (device time 26.27), CPU 11.62, sum 31.58; Llama-2 full 26.97; Yi share (37,120 rows,
off route) alone 23.24, beside 16.92, sum 32.03. Yi full (64,000), DeepSeek full (102,400) and DeepSeek share (59,392) tripped the
cap with single launches of 35.1, 77.6 and 34.8 ms (about 4 to 6 GB/s) although their pre-flights projected 8.0, 14.4 and 8.4 ms.
All `q6k2` numerics ok (`nbad` 0, max_rel_rms ≤ 4.9e-6).

## Predictions (R84 §4, amendment 2 §4)

| quantity | predicted | measured | score |
|---|---|---|---|
| row GB/s | 28.8 (25 to 30) | 23.32 median (28.86 at 840 MHz) | miss |
| `fp_fma` | 0, P 0.6 | 0 | hit |
| kg at 0.6 | 1.5 (1.1 to 2.5) | 3.162 | miss |
| kg at 1.0 | 1.4 (1.0 to 2.3) | 3.059 | miss |
| kg per shape | 4096 × 11008 higher, P 0.7 | 3.628 > 2.825 | hit |
| v2 cap trips | none, P 0.9 | none | hit |
| ρ | ≤ 0.10, P 0.6 | 0.0475 | hit |
| `r83` stops at pre-flight | P 0.95; 97 ms (50 to 190) | yes; 125.8 ms | hit |
| `private_b` of `r83`, `r83m` | 0, P 0.6 | 232, 144 | miss |
| A2 sum | 41 (34 to 46); P(≥ 38) 0.6 | 25.21 | miss |
| k6 | 1.03 (0.97 to 1.20) | 1.328 | miss |
| E6 v2 vs strip v2 | 0 differing, P 0.85 | 0 | hit |
| strip v2 1.0 vs row | 0 differing, P 0.4 | 0 | hit |
| B ngroups | 6 to 14 | 6 | hit |
| B J_F, r_F | 6 µs; 0.95 | void | not scored |
| B without hang | P 0.8 | hang | miss |
| UI faults | none, P 0.7 | owner's note not in the report | not scored here |
| C: `q6k4g` fails to compile | P 0.25 | compiled | (scored in Brier) |
| C: g6 | 24 (9 to 30) | not measured | not scored |
| C: outcome | pass 0.55, between 0.12, kill 0.33 | kill | (scored in Brier) |

Nine hits, seven misses. Brier over the 16 probability statements of R84 §4 (fp_fma 0.16; kg ≤ 1.30 0.09, > 2.0 0.64, > 1.62 0.36;
per shape 0.09; cap trips 0.01; ρ ≤ 0.10 0.16, ρ > 0.5 0.04; `r83` pre-flight 0.0025; `private_b` 0.36; A2 ≥ 38 0.36; k6 ≤ 1.05 0.25,
> 1.10 0.5625; E6 = strip 0.0225; strip = row 0.36; B no hang 0.64) = 4.1075 ÷ 16 = **0.257**; with amendment 2's four (compile
failure 0.0625, pass 0.3025, between 0.0144, kill 0.4489) **0.247** over 20 (*estimated*, arithmetic).

## Decision rules as written

- **A kill:** the GPU strip kernel v2 is closed. B16 continues only if S1's form is built and passes a new device cell; otherwise B16 is
  reported as a below-goal stack at the measured kg. Z5 at kg 3.162: **12.99 / 10.32 / 10.17 tok/s** (*estimated*), against the
  reference 16.22 / 12.78 / 12.50 and the 12-lines kg 1.63 (DeepSeek), 1.89 (Llama-2). With the measured k6 on top (kg 3.162 × 1.328):
  12.17 / 9.67 / 9.54; without E6 strip scales at kg 3.162: 12.44 / 9.98 / 9.87. Stated as the rule asks: **no priced stack reaches 12
  on DeepSeek and Llama-2**; owner decision 1(a) of 2026-12-10 stands (below-goal result per model, priced at the measured cells).
  A2's 25.21 GB/s is also far under memo-25's bus 12-line (42.4 to 44.0).
- **A-E6 kill:** the E6 kernel as written is closed; alone at the reference kg it costs Z5 15.69 / 12.38 / 12.12 (*estimated*), above
  the k6 12-lines (1.415 DeepSeek, 1.642 Llama-2), so E6 alone would not have crossed 12.
- **A-ATT:** R83's defect is settled: strict `fma()` compiled to software on the 660 (≥ 95 % of `r83`'s time goes with `fma(` →
  `mad(`). Feeds the kernel rule "no `fma()` on Adreno 660". It moves no Z5 number.
- **B void:** F stays unmeasured, P 0.25 (memo-20) unchanged. Every Z5 row needs F.
- **C kill:** B4 on upstream's kernel is closed; DeepSeek stays under 12 in Z5 unless another head route is priced (own kernel, H1).

Lead reading (not a score):
- The v2 rewrite made the strip kernel slower than the one-word fix: `r83m` (R83's kernel with `mad`) runs at kg 2.38 (median of 6,
  *device* arithmetic), strip v2 at 3.16 (u = 1.27). Even `r83m` is above the 2.0 kill line, and a strip kernel that only matched the
  row kernel's bytes per second would sit at kg 1.67, already past DeepSeek's 12-line of 1.63. The lane needs a strip kernel faster
  per byte than upstream's row kernel; no measured form is.
- `q6k2` runs a 37,120-row head slice at 23 GB/s (throttled) but collapses above about 59,000 rows; DeepSeek's share split into two
  `q6k2` dispatches of 29,696 rows is an unpriced head route, not a result.
- Thermal: from the second pass of 11008 × 4096 seed 2 the phone throttled (thermal level 3, then 4: GPU max 676 then 608 MHz, big
  cores capped at 1,785 MHz); all 4096 × 11008 cells ran throttled. Not a void (clocks below maximum). kg on the unthrottled cells
  alone (11008 × 4096 seed 1, 840 MHz) is 2.82: the kill does not depend on the throttle.

*Correction 2026-12-23 (found by Ebony, memo-28 lane B; checked by the lead): the lead reading above says a strip kernel that only matched the row kernel's bytes per second would sit at
kg 1.67. That is wrong. kg = (t_strip ÷ t_row) ÷ keep, so at equal bytes per second kg = (15.590 ÷ 24.188) ÷ 0.6 = **1.074** (*estimated*, arithmetic). kg 1.67 = 1 ÷ 0.6 is the dense
row kernel itself: above it, skipping gains nothing. The 12-lines 1.63 (DeepSeek) and 1.89 (Llama-2) therefore need about 66 % and 57 % of the row kernel's bytes per second, not a kernel
faster per byte than it. The measured kg values, the kill and the Z5 prices are unchanged.*
