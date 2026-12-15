# memo-25 host tests (Tom): T-A1, T-C, T-B

- **Date:** 2026-12-16. **Author:** tom, `claude-opus-5-5`. Not committed (the lead commits). Hand-off: lead, 2026-12-15.
  Lines are copied from `ebony.md` section 5 (final in STATUS log row 92); they were not changed.
- **Labels.** Every number is *host* (the owner's Apple M4 Pro laptop): perplexity, not speed. Nothing ran on the phone.
- **Setup.** T30's build and tool: `lab/llama.cpp-c3/build-kai/bin`, `tools/c3_colskip.py eval`, 8 threads,
  `GGML_KLEIDIAI_SME=0`, served files `lab/c3/models/*-q4_0.gguf`, tables `lab/c3/thr6-<m>-q4_0.npz`. One job at a time,
  each started at 1-min load < 6. Drivers `tom_tests25.sh`, `tom_tests25b.sh`; logs `t25-logs/` (this folder).
- **dlog** = per-chunk mean NLL (rule) − per-chunk mean NLL (stock, same build, same setting); ratio = exp(mean dlog).
  Stock per-chunk values come from the tool with table `-` where this report ran them (T-A1, T-B chunks 41 to 120), otherwise
  from `llama-perplexity` running values as in `ebony_logs25.py` (et25 `-b 512`; memo-12 `-ub 1` chunks 1 to 40).

## 0. Tool change: chunk selector

- `tools/c3_colskip.py`: one line adds `CHUNKS` from env `C3_CHUNKS` (comma list, 0-based; unset = `range(n_chunks)`), and
  the chunk loop reads `for c in CHUNKS:`. 2 lines added, 1 removed. With the selector, `<n_chunks>` only labels the RESULT line.
- **Unchanged when unset (pass):** Llama-2, table `-`, `-b 512`, 4 chunks: the PERCHUNK NLL list is equal as floats to T30's
  `memo-23-work/t30-logs/id-llama2-b512-4.log`, with the selector unset and with `C3_CHUNKS=0,1,2,3`.
- **Selected chunks equal the full run (pass):** T-A1's N = 0 NLL on chunks 156, 267, 1, 32, 89 equals, as floats, the same
  chunks of T30's full-set DeepSeek 40 % cell.

## 1. T-A1: position guard on DeepSeek 40 %, k and v dense, `-b 512`

| N (`dense_first`) | #156 | #267 | #1 | #32 | #89 |
|---|---|---|---|---|---|
| 0 | +3.7631 | +2.0371 | +0.0502 | −0.0032 | +0.0299 |
| 1 | +4.1291 | +0.5002 | +0.0660 | +0.0036 | −0.0080 |
| 8 | **+4.8382** | +0.0190 | +0.0739 | +0.0294 | +0.0116 |

- N = 0 reproduces +3.76 / +2.04 (Ebony's +3.764 / +2.035 used the stock derived from running values).
- Chunk 267 is repaired at N = 8 (+0.019); chunk 156 gets worse as N grows (+3.76 → +4.13 → +4.84).
- Control #32 moves by +0.033 at N = 8 (outside ±0.03); #1 by +0.024, #89 by −0.018.
- **T-A1: kill** (chunk 156 above 0.5 at N = 8). The guard is closed; DeepSeek stays at 38 %. T-A2 does not run.

## 2. T-C: `up` alone against gate|up, `-b 512`, 40 chunks, groups `gu=0.5`

- **Arm (ii) as written could not run.** `C3_DENSE_W=ffn_gate` is refused by the tool's read-order check on both models:
  `input b'ffn_norm-0' is read by b'ffn_gate-0' before its first target mat-mul`. In this graph `ffn_gate` is read before
  `ffn_up`, the reverse of the line's assumption ("`up` is read first"). No tool change was made.
- **Mirror arm (deviation, unscored):** `C3_DENSE_W=ffn_up`, i.e. `gate` alone reads the edited input. Same cost; it gives the
  other half of the split.

| model | (i) both sparse: mean dlog (ratio) | gate alone: mean dlog | gate ÷ both | up alone, inferred (1 − gate ÷ both, assumes additivity) |
|---|---|---|---|---|
| Llama-2 | 0.0880 (1.0919) | 0.0373 | 0.424 | 0.576 |
| DeepSeek | 0.0786 (1.0817) | 0.0354 | 0.450 | 0.550 |

- Realised zeroed fraction of gu: 0.492 (Llama-2), 0.489 (DeepSeek) in arm (i).
- **T-C: not scorable as written** (arm (ii) refused). On the mirror arm both models fall inside 0.35 to 0.65 (gate 0.42 / 0.45;
  up inferred 0.58 / 0.55), which is the written kill band ("symmetric, closed"), but the up-alone value is inferred, not
  measured. Scoring is the lead's.

## 3. T-B: Llama-2 40 %, k and v dense, `-ub 1`, chunks 41 to 120

| quantity | value |
|---|---|
| `-ub 1` ratio, chunks 41 to 120 (new, tool stock) | 1.0319 (SE 0.0035) |
| `-ub 1` ratio, chunks 1 to 40 (T30) | 1.0459 |
| **`-ub 1` ratio, 120 chunks** | **1.0366 (SE 0.0030)** |
| `-b 512` ratio on the same 120 chunks (T30 full-set cell) | 1.0317 |
| paired `-ub 1` − `-b 512` dlog, chunks 1 to 40 | +0.0119 (SE 0.0046), 2.60 SE |
| paired, chunks 41 to 120 | +0.0011 (SE 0.0027), 0.41 SE |
| **paired, chunks 1 to 120** | **+0.0047 (SE 0.0024), 1.96 SE** |

- **T-B: pass** (120-chunk ratio 1.0366 ≤ 1.045; paired difference 1.96 SE, inside 2 SE, by a small margin). Per the line,
  the lead may score 40 % on Llama-2. The excess at chunks 1 to 40 did not recur on chunks 41 to 120.
- Note: the 120-chunk stock mixes two sources (chunks 1 to 40 from `llama-perplexity` running values, 41 to 120 from the tool);
  T30 showed the tool equals `llama-perplexity` on this build at the printed digits.
- Run times: stock 50 min, rule 31 min (*host*, the stock cell ran under the owner's load).
