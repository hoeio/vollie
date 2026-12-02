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

## 6. Run 2 (appended 2026-12-01, scored against the same prereg and amendment 1)

No amendment 2 was written before this run, so it is scored as a second attempt under the same files and rules.

- **JSON:** `reports/device/vollie-research-r40-2026-12-01T1759.json`, sha256
  `c5bf7b055c5f8673f35a8fdf341e65db66d601b57ca4d802c8496bbe43ea292c`; kit r40, 17:59:44 to 19:24:21, not stopped early.
- Conditions: power saving off, charger out, files' sha equal §0, load path choice A. Battery 28.9 to 28.0 °C at idle baseline, but
  idle headroom 0.91 to 0.75 (never below the 0.65 gate line, even before the first load). `avail` 1,900 MB at start.
- **Voids: again all 30 claim runs have `gate_timeout` true** (heat at the gate 0.75 to 0.89) → all three "not measured"; S7 miss
  again; S1 to S6 not measured. Brier for run 2: 0.64.

| descriptive (void runs) | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| median of 10 runs (run 1) | **5.09** (3.02 to 5.78) (3.90) | **2.94** (2.04 to 3.81) (1.24) | **1.44** (1.09 to 3.29) (1.37) |
| profiled median token → tok/s (run 1) | 184,962 us → 5.41 (6.30) | 212,248 → 4.71 (4.79) | 210,810 → 4.74 (4.85) |
| major faults per claim run | 8.3 k to 25.6 k | 36 k to 71 k | 28 k to 98 k |
| `wait_lost_mb` | 720 to 3,181 | 713 to 2,171 | 879 to 2,883 |

Readings:
- **The residency loss reproduces** in a second session: 0.7 to 3.2 GB of the mapped model lost in each 90 s wait, paged back in during
  the decode; the rate again follows the faults (DeepSeek 28 k faults → 3.29 tok/s, 98 k → 1.34). Choice A's whole-reply rate on this
  phone is set by residency, not by the per-token compute (median token 4.7 to 5.4 tok/s, near Bonnie's path-A 5.07 / 4.59 / 4.52).
- **The gate cannot pass in this design.** 60 of 60 claim runs timed out, and the idle headroom before any load was already above 0.65
  in run 2. The r16 gate (0.65, 90 s) was carried over from campaigns 1 and 2; the lead did not check that it can pass with a dense
  3.3 to 3.8 GiB model on this phone. That is the prereg's fault, scored as written; it is not fixed by rescoring these data.

### 6.1 For the owner (replaces §5's choices)

1. **Residency first (recommended):** one joint round (Bonnie + Ebony) on keeping a plain-mapped 3.3 to 3.8 GiB file resident on this
   phone between replies, and on a gate that can pass (or a declared fixed rest instead of a gate). Tom then builds the next kit, and
   R73 runs again under amendment 2, written before that run.
2. **Amendment 2 only:** change only the gate (for example, gate timeout reported, not void; a fixed rest per run), same kit r40, and
   run R73 a third time. It would give a valid number for choice A as it behaves today, residency loss included.
3. Stop and record: choice A's stock decode on this phone is residency-bound at about 1.4 to 5.1 tok/s (void runs, two sessions).

## 7. R73b (amendment 2, kit r42), appended 2026-12-03: scored

- **JSON:** `reports/device/vollie-research-r42-2026-12-03T0023.json`, sha256
  `7846b089d149c1a14198a422db5bad562fe4e19faf20fd77c70c0626261029e0`; kit r42, app 1.42.0+42, 00:23:39 to 01:20:35, not stopped early.
  (A second file the owner sent, `vollie-residency-r42-2026-12-02T2124.json`, is byte-identical to R78's JSON, sha `3b71bd84…6d08`;
  it is R78's report saved again, not a new run.)
- **Parser:** `tools/c3_decode_parse.py` (`17c1439c…356a`, amendment 2), unchanged.
- **Conditions:** power saving off, charger out in every run, file sha at end equal on all three, load path choice A (`CPU_Mapped`, no
  copy). `avail` at start 2,395 MB. Residency held: `wait_lost_mb` 0 in 28 of 30 claim runs (1,546 and 24 MB in two DeepSeek runs),
  MB missing at start 0 in all, start share 1.000. Bonnie's rest flag true in all (recorded, not applied). Min A78 cap in the runs mostly
  1,555 MHz (Yi 1,555 to 1,785; DeepSeek two at 1,785). Placement: no C-only run (labels U/UP), reported, not voided.
- **Voids:** none. 10 valid claim runs per model.

| # | prediction (prereg 2026-11-28) | P | result | inside |
|---|---|---|---|---|
| S1 | Yi median 5.8 (4.6 to 7.0) | 0.75 | **6.239** | hit |
| S2 | Llama-2 median 5.2 (4.1 to 6.3) | 0.75 | **4.666** | hit |
| S3 | DeepSeek median 5.2 (4.1 to 6.3) | 0.75 | **4.748** | hit |
| S4 | each ≥ 5.99 / 5.40 / 5.37 | 0.4 | yes / no / no | miss |
| S5 | spread ≤ 10 % each | 0.6 | 22.9 / 17.1 / 20.8 % | miss |
| S6 | Llama-2 and DeepSeek below Yi | 0.8 | yes | hit |
| S7 | ≥ 6 valid on all three | 0.8 | 10 / 10 / 10 | hit |

Five hits, two misses; Brier 0.11 (*estimated*, arithmetic).

**Rules as written:**
- **Re-base:** choice A's stock decode is now **6.24 / 4.67 / 4.75 tok/s (*device*, R73b medians)**; every choice-A stock estimate in
  the ladders is re-based to these.
- **Path-A model check:** Yi +23.1 % (outside ±12 %), Llama-2 +1.7 %, DeepSeek +5.0 % (inside). Only one subject above +12 %, so the
  rule says Bonnie's one-thread-ratio model holds; Y1b and R1 are not re-priced by this rule.
- **Placement:** fewer than 3 C-only runs on every model: no C-only median.

**Meaning:** not a goal claim. Choice A on the phone, residency held, mostly at the 1,555 MHz cap: 6.24 / 4.67 / 4.75 tok/s against 12.
