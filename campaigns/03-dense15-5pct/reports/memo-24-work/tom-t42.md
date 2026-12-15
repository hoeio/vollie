# T42 (Tom): DeepSeek column-rule cells 38 % and 35 %

- **Date:** 2026-12-15. **Author:** tom, `claude-opus-5-5`. Not committed (the lead commits). The pass and kill lines are
  copied from the STATUS update of 2026-12-15 ("T42 written before the run"). They were not changed.
- **Labels.** Every number here is *host* (the owner's Apple M4 Pro laptop), or a ratio of *host* numbers. Nothing ran on
  the phone. No number here is a speed.
- **No runtime change.** No file under `patches/` and no served file was touched.

## 1. Method (T30's, unchanged except one table level)

- **Model:** DeepSeek served unmodified, `lab/c3/models/deepseek7b-q4_0.gguf` (sha256 `f403ddc2…5118`, checked today;
  no BOS).
- **Build:** `lab/llama.cpp-c3/build-kai` (KleidiAI), with `GGML_KLEIDIAI_SME=0`.
- **Tool:** `tools/c3_colskip.py eval`, groups `all`, `dense_first 0`, 8 threads, and `C3_DENSE_W=attn_k,attn_v` (k and v
  dense). The consumer plan and the input count equal T30's DeepSeek cell (120 inputs, 120 thresholds in use).
- **Driver:** `tom_t42.sh`. It is a copy of `memo-23-work/tom_t30.sh`, with only the cell list and the log folder
  changed. The load gate is the same: a cell starts only when the 1-minute load is under 6, and one cell runs at a time.
  The owner's processes were not touched.
- **Logs:** `t42-logs/`. `times.txt` holds the start and end times. `<cell>.log` holds the RESULT and PERCHUNK lines.
- **Stock references:** T30's (same build): `-b 512` full set 8.7705, `-ub 1` 40 chunks 8.2742. The pass lines are
  × 1.045, that is 9.1652 and 8.6465.

### Deviation: the 38 % level was not in the table

- `lab/c3/thr6-deepseek7b-q4_0.npz` stores the levels 0.02 … 0.35, 0.4, 0.42 … 0.8. It has no 0.38 level, so the first
  launch of the 38 % cell stopped at once (`ValueError: 0.38 is not in list`, rc 1 in `times.txt`).
- **Fix (memo-07's precedent for adding levels):**
  1. 0.38 was added to `QS` in `tools/c3_colskip.py`. This is a one-line diff, left uncommitted. Only `calib` reads
     `QS`; `eval` reads each table's own `qs`, so existing tables behave exactly as before.
  2. DeepSeek was recalibrated as before: `calib`, `build/bin`, 16 chunks of `wiki.train.raw`, seeded sampling.
     Output: `lab/c3/thr8-deepseek7b-q4_0.npz` (sha256 `95812aac…c6b9ec3e`; log `t42-logs/calib8-deepseek7b.log`).
- **Check:** at every level the two tables share, thr8 equals thr6 element for element (390 / 390 quantile arrays,
  30 / 30 ratio arrays). So the 38 % thresholds come from the same calibration as T30's 40 % cell.
- **Tables used:**

  | cell | table |
  |---|---|
  | 38 % | thr8 |
  | 35 % | thr6, as T30 (identical at 0.35) |

## 2. Results (*host*)

| cell (k and v dense) | `-b 512`, full set (596 chunks) | ratio | `-ub 1`, 40 chunks | ratio | realised zeroed fraction (`-b 512`: down / gu / o / qkv) | verdict |
|---|---|---|---|---|---|---|
| 38 % | 9.1079 | 1.0385 | 8.4703 | 1.0237 | 0.3885 / 0.3731 / 0.3817 / 0.3718 | **pass** |
| 35 % | 8.9978 | 1.0259 | 8.4149 | 1.0170 | 0.3567 / 0.3443 / 0.3523 / 0.3433 | **pass** |
| 40 % (T30, for reference) | 9.1831 | 1.0470 | 8.5436 | 1.0326 | 0.4099 / 0.3921 / 0.4014 / 0.3907 | not pass (`-b 512`) |

Run order and times (`t42-logs/times.txt`):

| cell | start | end |
|---|---|---|
| 38 % `-b 512` | 11:03 | 12:01 |
| 35 % `-b 512` | 12:03 | 12:49 |
| 38 % `-ub 1` | 12:51 | 13:06 |
| 35 % `-ub 1` | 13:08 | 13:22 |

## 3. Verdict against the written lines

- **Both cells pass** (≤ × 1.045 at both settings). **DeepSeek's B16 share is 38 %**, the largest passing cell measured.
  - Between 38 % and 40 % nothing was measured. 40 % fails at `-b 512` (T30: 1.0470).
  - At 38 %, `-b 512` binds: 1.0385 against 1.045.
- **Kill line not met:** 35 % is within × 1.045 at both settings. B16 has a measured DeepSeek cell at or above 35 %.
- As in T30, `-b 512` is the tighter setting at every level. Its ratio is above the `-ub 1` ratio by 0.009 to 0.015.

## 4. Files

- `tom_t42.sh`: the driver.
- `t42-driver.out`: the driver's output (empty).
- `t42-logs/`: the logs and the calibration log.
- `lab/c3/thr8-deepseek7b-q4_0.npz`: the new table (untracked, under `lab/`).
- `tools/c3_colskip.py`: the uncommitted `QS` diff, 0.38 added.
