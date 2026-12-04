# R79 result: R1 on the plain path (real decode) and T1 K1 `down` cell (kit r43)

Scored by clyde (lead, `claude-opus-5-5`) on 2026-12-04 against `prereg/R79-r1-plain-t1-device.md` (`a6c29c3`). Numbers *device*
unless labelled.

- **Decode JSON:** `reports/device/vollie-research-r43-2026-12-04T1555.json`, sha256
  `e69704b43062ba80f221f7a44f8fd048c01a52335cb69b0e0036b55005af173e`; kit r43, app 1.43.0+43, 15:55:40 to 17:00:48, not stopped early.
- **T1 probe JSON:** `reports/device/vollie-c3probe-r43-2026-12-04T1707.json`, sha256
  `c650ff8ad4d48b8d4a03b469cfde1f59db93d91baeb744cc50a93b178f164e9c`; kit r43, app 1.43.0+43, 17:07:44 to 17:09:34, not stopped early.
  *Added 2026-12-04 (lead): this line first read "not received yet"; the owner had re-sent R73b's and then the decode report.*
- **Parser:** `tools/c3_decode_parse.py` (`18aa34d6…a563`, prereg §0), unchanged.

## 1. Conditions and voids

Power saving off, charger out in every run; file sha at end equal on all three; load path choice A. No void: 6 stock and 6 R1 valid runs
per model (three complete quads). `avail` 2,045 MB at start; idle headroom 0.893 → 0.737, battery 31.8 → 30.2 °C (warmer than R73b's 26 to
29 °C). The A78 cap sat at 1,555 MHz in every claim run but one (DeepSeek 1,785).

## 2. Scores

| # | prediction | P | result | inside |
|---|---|---|---|---|
| R1a | R1 `gate` ÷ stock `gate`, median over models, 0.80 (0.65 to 0.95) | 0.55 | 0.935 / 0.945 / 0.956 → **0.945** | hit |
| R1b | R1 ÷ stock decode, median of quad ratios, 0.98 to 1.10 on each | 0.45 | 1.016 / 1.007 / **0.977** | miss |
| R1c | stock arm within ±10 % of R73b (6.24 / 4.67 / 4.75) | 0.7 | 5.272 (−15.5 %) / 4.434 (−5.1 %) / 4.611 (−2.9 %) | miss |
| R1d | threshold search ≤ 3 ms per token | 0.6 | 1.49 / 1.49 / 1.40 ms | hit |
| T1a | K1 ÷ plain `down` on 4-7, median over trips, 1.00 (0.70 to 1.35) | 0.55 | 1.165 / 1.857 / 1.925 / 1.585 / 1.606 / 1.790 → **1.698** | miss |
| T1b | K1 ÷ plain on cpu 4, 0.60 (0.45 to 0.80) | 0.6 | 0.728 / 0.713 / 0.684 → **0.713** | hit |

Three hits, three misses; Brier 0.25 over the six (*estimated*, arithmetic). *(Before the probe JSON: two hits, two misses, Brier 0.26
over R1a to R1d.)*

## 3. Decision rules as written

- **R1 is killed:** the `gate` ratio is above 0.85 on all three models (0.935 / 0.945 / 0.956). The R1b clause alone would not kill it
  (below 1.00 on one model only). R1 leaves the choice-A list.
- **R3 is dead at four threads** (as written): K1 ÷ plain on 4-7 is 1.698, at or above 1.00 on all six trips (min 1.165). No trip is void
  (`stock_diff` max 0.073, line 0.10). The A′ `down` copy is not priced.

## 4. Descriptive readings

| per token, median of run medians (µs) | Yi stock / R1 | Llama-2 stock / R1 | DeepSeek stock / R1 |
|---|---|---|---|
| `gate` | 41,310 / 38,642 | 41,564 / 39,292 | 38,924 / 37,216 |
| UD op (the `up`-side rule) | 0 / 3,638 | 0 / 3,745 | 0 / 3,472 |
| threshold search | 0 / 1,489 | 0 / 1,489 | 0 / 1,399 |
| (R1 `gate` + UD op) ÷ stock `gate` | 1.023 | 1.035 | 1.045 |
| decode tok/s, median stock / R1 | 5.272 / 5.208 | 4.434 / 4.434 | 4.611 / 4.484 |

- Skipping 30 % of `gate` rows saved only 5 to 7 % of `gate` time on the plain path at the cap, and the rule's own op cost more than that.
  At the 1,555 MHz cap the plain `gate` mat-vec is compute-bound (memo-15 §1), and a row skip that keeps every row's activation work and
  adds a select does not pay. This matches Bonnie's "R1 dead" reading.
- The stock arm ran 15 % slower than R73b on Yi (warmer phone, every Yi run at 1,555 MHz; R73b's Yi runs reached 1,785 to 2,150). The new
  CPU module is identical on host; the difference is not separable from the phone state in this run.

## 5. T1 conditions and readings (added 2026-12-04 when the probe JSON arrived)

- Power saving off, charger out, battery 29.4 → 28.1 °C, level 38 %, gate passed (75 s), `thermal_pwrlevel` 0 throughout; identity
  12/12. Caps at the end: A78 2,150 MHz (start 2,841). **The probe ran after the decode run** (17:07, decode ended 17:00), not first and
  cool as the prereg's run list asked; heat is not a void (prereg §3.1). Reported.
- **Placement dominates the 4-7 reading.** In every 4-7 K1 arm one or two of the four probe threads ran off its core (samples all on a
  little core, e.g. `4:…56/56@1`), and exactly those threads ran at 0.20 to 0.23 of the others' rate. ggml's plain arms on the same set
  kept every thread on-core (`cpu0_ok=1`). This is the pattern R72 and R77 recorded for the probe's own thread pool. The prereg said
  placement is reported, not voided, so the rule fires on the measured 1.698.
- Descriptive only (*estimated*, assuming the probe splits rows statically so the slow threads set the time): with all four threads at
  the fast rate the K1 arm would take about 0.20 to 0.23 of its time, i.e. K1 ÷ plain near 0.35 to 0.45, which would be under the 0.85
  build line. That figure implies about 31 to 38 GB/s on 14.1 MB per mat-vec, above ggml plain's 25 to 26 GB/s on the same set, so it is
  an upper bound on the gain, not a price.
- One thread (cpu 4): K1 ÷ plain 0.71 (keep 0.5 → 1.43 per kept weight), inside T1b's band and close to R77's clean D1 (k 2.54 in the
  probe's own stock terms).
- A real R3 would run inside ggml's thread pool (the decode's `VOLLIE_POOL` pinning), not the probe's, so the off-core failure may not
  apply to it. Whether that is worth a probe fix and a re-run is the owner's call (STATUS, 2026-12-04).

*Correction 2026-12-04 (lead): the "0.35 to 0.45" bullet above is wrong. The probe's K1 threads take rows from a shared counter
(`tom-r43-build.md`), so the split is dynamic, not static: every arm did about 31.8 work units per mat-vec in total, shared by rate. With
all four threads at the fastest thread's rate, K1 ÷ plain would be about **0.92 / 1.14 / 1.18 / 0.98 / 0.99 / 1.10, median about 1.04**
(*estimated*, arm time × sum of rates ÷ (4 × max rate)). That is at the dead line (1.00), not under the build line (0.85). The fast
threads themselves ran at about 8,800 units/s against 10,570 on one thread alone, and 14.1 MB per mat-vec in about 0.9 ms is about
15 GB/s, well under the bus: at four threads K1 is compute-bound at these clocks.*
