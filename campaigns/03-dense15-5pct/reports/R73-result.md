# R73 result: first real decode on choice A (stock, three subjects; kit r40)

Scored by clyde (lead, `claude-opus-5-5`) on 2026-12-01 against `prereg/R73-choice-a-stock-decode-device.md` (`81ca591`) and
`prereg/R73-amendment-1.md` (`10bc71d`, kit r40). Numbers are *device* unless labelled.

- **JSON:** `reports/device/vollie-research-r40-2026-12-01T1426.json`, sha256
  `23695cedf2c73a63980d57e7095f990414b1146eefb7b759abead9ec219bbd58`; kit r40, app 1.40.0+40, 14:26:27 to 15:58:47, not stopped early.
- **Parser:** `tools/c3_decode_parse.py` (`9b3a4c78…24b9`, prereg §0), unchanged.

## 1. Conditions

- Power saving off, charger out in every run, deep-sleeping list on, storage internal (exec live).
- Files: all three end sha256 equal prereg §0; load path choice A as intended (`canCopyWeights` false, no extra buffers,
  `CPU_Mapped`); prompt tokens 156 / 186 / 156; one reply text per model.
- **Cool start not met:** idle baseline headroom 0.903 to 0.768 over 30 s, battery 30.8 °C (R77 started at 27.2 °C).
- **Memory at start:** `avail` 2,008 MB, `cached` 2,220 MB, zram in use; the served files are 3,318 / 3,649 / 3,815 MiB.

## 2. Voids (prereg §3.1, as written)

**Every one of the 30 claim runs has `gate_timeout` true.** The r16 gate waits up to 90 s for heat below 0.65; heat at the gate
was 0.68 to 0.86 in every run. Prereg §3.1: a claim run whose gate timed out is void; fewer than 6 valid claim runs = "not measured".
So **all three subjects are "not measured"**.

## 3. Scores

| # | prediction | P | result |
|---|---|---|---|
| S1 to S3 | medians | 0.75 each | not measured |
| S4 to S6 | position, spread, order | 0.4 / 0.6 / 0.8 | not measured |
| S7 | at least 6 valid claim runs on all three | 0.8 | **miss** (0 valid on each) |

One scored statement, a miss; Brier 0.64 (*estimated*, arithmetic). No re-base (the rule needs measured medians), and no path-A model
check.

## 4. Descriptive readings (void runs; not scored, not a re-base)

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| median of the 10 void runs, `decodeTokensPerSec` | 3.90 (1.97 to 6.00) | 1.24 (0.135 to 1.56) | 1.37 (1.17 to 3.06) |
| profiled run, median us per token (→ tok/s) | 158,773 (6.30) | 208,567 (4.79) | 205,980 (4.85) |
| profiled run, `decodeTokensPerSec` | 5.84 | 1.47 | 1.55 |
| major faults per run (claim runs) | 6.5 k to 37 k | 65 k to 841 k | 29 k to 89 k |
| `wait_lost_mb` (model pages lost during the gate wait) | 1,276 to 2,713 | 1,909 to 3,271 | 1,616 to 3,505 |
| min A78 cap in the run | 1,555 to 1,785 MHz | 1,075 to 1,555 | 1,555 to 1,670 |

Readings:
- **Residency, not compute, sets the rate.** The median token of each profiled run is near or above Bonnie's path-A estimate
  (6.30 / 4.79 / 4.85 against 5.07 / 4.59 / 4.52), but whole-run rates are 2 to 4 times lower. In each 90 s gate wait the phone lost
  1.3 to 3.5 GB of the mapped model, and the decode then paged it back in (major faults). In Yi's runs, the fewer the faults the
  faster the run (6.5 k → 5.50, 14.6 k → 6.00; 37 k → 1.97). The hold (fadvise WILLNEED) stopped by `stall` and did not recover it.
- With 2.0 GB available at start, a plain-mapped 3.3 to 3.8 GiB file does not stay in the page cache across idle waits on this phone.
  This is choice A's real behaviour in this phone state, but the heat state (gate never passed) and the low available memory are
  confounded with it in this run.
- Heat: the phone started warm and never reached the gate line; caps of 1,555 MHz (one Llama-2 run 1,075) were common.

## 5. For the owner

The round does not give the number it was built for. Choose:
1. **Re-run R73 under amendment 2, written now before new data:** same kit r40 and files; phone restarted, then at least 60 min rest
   with the screen off (no download or charging just before), so the cool start and the memory at start differ from this run.
   Rules and bands unchanged; residency (`majflt`, `wait_lost_mb`, `avail` at start) reported per run. This separates heat from residency.
2. **Treat residency as the finding:** a joint research round on keeping a plain-mapped 3.3 to 3.8 GiB file resident on an 8 GB phone
   between replies (the campaign-1/2 lessons on hold, touch and internal copies; mlock limits), before any re-run.
3. Stop and record.

The lead recommends **1** first (one more run, about 1.5 h), because this run cannot tell whether the faults come from the phone's
state today or from choice A itself; option 2 follows if residency fails again in a cool, freshly-started phone.
