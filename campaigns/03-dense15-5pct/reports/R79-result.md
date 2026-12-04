# R79 result: R1 on the plain path (real decode) and T1 K1 `down` cell (kit r43)

Scored by clyde (lead, `claude-opus-5-5`) on 2026-12-04 against `prereg/R79-r1-plain-t1-device.md` (`a6c29c3`). Numbers *device*
unless labelled.

- **Decode JSON:** `reports/device/vollie-research-r43-2026-12-04T1555.json`, sha256
  `e69704b43062ba80f221f7a44f8fd048c01a52335cb69b0e0036b55005af173e`; kit r43, app 1.43.0+43, 15:55:40 to 17:00:48, not stopped early.
- **T1 probe JSON:** not received yet (the owner sent R73b's report again, `vollie-research-r43-2026-12-03T0023.json`, byte-identical to
  `7846b089…29e0`). T1a and T1b are scored when the probe JSON arrives; until then "not measured".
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
| T1a, T1b | K1 ÷ plain `down` | 0.55, 0.6 | probe JSON not received | not measured |

Two hits, two misses so far; Brier 0.26 over the four (*estimated*, arithmetic).

## 3. Decision rules as written

- **R1 is killed:** the `gate` ratio is above 0.85 on all three models (0.935 / 0.945 / 0.956). The R1b clause alone would not kill it
  (below 1.00 on one model only). R1 leaves the choice-A list.
- **T1 / R3:** waiting for the probe JSON.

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
