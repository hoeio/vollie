# c3 R80 follow-up (Tom): why Yi's no-sub op ratio was 0.95 to 1.00

- **Date:** 2026-12-05. **Author:** tom, `claude-opus-5-5`. Owner approved the follow-up on 2026-12-05 (lead's brief). Not committed.
  No kit built, nothing uploaded, nothing ran on the phone.
- **Question:** in R80 ([R80-result.md](../R80-result.md) §4) no-sub (c3 0017, `VOLLIE_Q4_NOSUB=1`) ran the FFN ops at 0.84 to 0.88 of
  stock on Llama-2 and DeepSeek but 0.948 / 0.952 / 1.005 (`gate` / `up` / `down`) on Yi, said to be "same shapes, same cap".
- **Labels.** Op times, clocks and ratios of them are *device* (R80's JSON) or arithmetic on *device* values. Tensor types are read
  from the served files on the host (a file fact, not a measurement). Effects in §4 are *estimated*.
- **Input:** `reports/device/vollie-research-r44-2026-12-05T1937.json` (sha256 `4b390705…d7`), read with
  [tom_yi_clock.py](tom_yi_clock.py) (sha256 `ff74a53c…a2d7`, `python3 -I tom_yi_clock.py <json>`).

## 1. Answer

**The Yi gap is a clock confound, not a model or kernel effect.** During Yi's decode the A78 cluster ran in two states: 1,555 MHz and
1,881 MHz (policy max 1,785; the per-token `mhz=` field and `clk_1hz` agree). The state changes on its own (thermal cap, not the arm),
and in Yi's ABBA order it fell mostly on stock runs: **56 % of stock decode tokens ran at 1,881, against 30 % of no-sub tokens.** The
parser's op ratio (median of run medians, clock ignored) therefore compares a mostly fast-clock stock arm with a mostly slow-clock
no-sub arm. Compared at the same clock, Yi's ratios equal Llama-2's to within 0.002:

| model | A78 clock | tokens stock / no-sub | `gate` | `up` | `down` | FFN sum | whole token | outside FFN |
|---|---|---|---|---|---|---|---|---|
| Yi | 1,555 | 82 / 131 | **0.834** | **0.837** | **0.873** | 0.854 | 0.872 | 0.905 |
| Yi | 1,881 | 104 / 55 | 0.859 | 0.860 | 0.921 | 0.880 | 0.891 | 0.909 |
| Yi | pooled (as R80 read it) | 186 / 186 | 0.940 | 0.942 | 0.993 | 0.953 | 0.947 | 0.959 |
| Llama-2 | 1,555 (every token) | 186 / 186 | 0.835 | 0.839 | 0.874 | 0.852 | 0.867 | 0.884 |
| DeepSeek | 1,555 | 115 / 155 | 0.850 | 0.850 | 0.879 | 0.858 | 0.874 | 0.900 |
| DeepSeek | 1,881 | 69 / 31 | 0.916 | 0.909 | 0.987 | 0.958 | 0.994 | 1.036 |
| DeepSeek | pooled | 186 / 186 | 0.853 | 0.851 | 0.882 | 0.860 | 0.880 | 0.907 |

Ratios are no-sub ÷ stock of per-token medians of thread 0's compute + wait (the parser's quantity), decode tokens 2 to 32 of every
valid gated run. (The pooled Yi row differs from R80's 0.948 / 0.952 / 1.005 only because R80 takes the median of run medians.)
DeepSeek had the same confound, weaker and the other way round (38 % of stock tokens fast against 17 % of no-sub), so its pooled ratio was
barely moved; its 1,881 row has one no-sub run and is weak.

## 2. Evidence

- **Per-run clock state** (decode window of `clk_1hz`, cur / max of policy 4; per-token `mhz=` agrees):
  - Yi stock: pos 3 1,555; pos 6 half 1,881; pos 8 1,881; pos 9 1,881; pos 11 two thirds 1,881; pos 14 1,555.
  - Yi no-sub: pos 4 1,881; pos 5, 7, 10, 12 1,555; pos 13 two thirds 1,881.
  - Llama-2: 1,555 in all 12 runs (that is why its ratio was clean). DeepSeek: 1,881 in stock 37, 42, part of 39 and no-sub 40.
  - The quad ratios follow the clocks: Yi quad 2 (pos 7 to 10, both no-sub runs at 1,555, both stock at 1,881) gives 0.994; quad 3
    (stock and no-sub each one mixed run) gives 0.863.
- **Why "same cap" was read:** R80 §1 quotes the *minimum* cap over the whole run. Every Yi run touched 1,555 at some point (prefill or
  the first second), so the minimum hides that the cap was 1,785 for most of four stock decodes. Side note: the parser's "min A78 cap"
  column reads `clk_1hz[6]`, which is policy 7 (X1) max; policy 4 (A78) is `[5]`. In this session both moved together, so no number
  changes, but the label is wrong.
- **TTFT has the same confound:** Yi stock prefills ran at 2,227 to 2,419 MHz in four of six runs, no-sub in two. At 1,555 only, TTFT is
  about 23.6 s stock (pos 3, 14) against 19.7 s no-sub (pos 5, 7, 10, 12), ratio about 0.83, Llama-2's 0.849 territory.
- **Not the model file** (host, `gguf` reader on `lab/c3/models/*-q4_0.gguf`): all 32 of Yi's `ffn_gate`, `ffn_up`, `ffn_down` are Q4_0,
  shapes 4,096 × 11,008 and 11,008 × 4,096, the same as Llama-2's and DeepSeek's. No q4_1, q8_0 or Q6_K in the FFN. Differences are
  outside the FFN only: Yi's `attn_k` / `attn_v` are 4,096 × 512 (GQA), the head is Q6_K over 64,000 rows (Llama-2 32,000, DeepSeek
  102,400). None of that enters the FFN op times.
- **0017 really ran on Yi's FFN:** every Yi no-sub token line ends `q4ns=1` (192 of 192), every stock line `q4ns=0`; `repack_loaded`
  false in every run; the load printed only `CPU_Mapped model buffer size = 3316.72 MiB` (no `CPU_REPACK`). 0017 acts on every Q4_0
  `mul_mat` with one row per call on that path, so Yi's FFN goes through `ggml_vec_dot_q4_0_q8_0_nosub`.
- **No per-model path difference in the kit:** Yi's only extra load env is `VOLLIE_VOCAB_CONTROL=6` (c3 0013), which patches
  `src/llama-vocab.cpp` only. Run env per arm is the same for all three models apart from `VOLLIE_Q4_NOSUB`.
- **Thread imbalance and outside-FFN time** do not separate Yi either: thread 0's wait after each FFN op is a few hundred µs in both arms
  on all three models (Yi stock pos 3 had a 1.3 ms `down` wait, Llama-2 stock 0.6 to 1.3 ms); outside-FFN time scales like the FFN
  (attention projections are Q4_0 too and take the same kernel).

## 3. Host test

None run. The device data separates the cause by itself (same clock → same ratio), and the four-thread host ratios (0.889 / 0.885 /
0.901, [tom-host-tests.md](tom-host-tests.md) §3) already showed no model effect. A host test cannot reproduce the phone's cap changes.

## 4. Fix and expected effect

- **No runtime fix is needed.** The kernel behaves the same on Yi as on Llama-2 and DeepSeek; there is nothing model-specific to change,
  and no new patch is proposed.
- **Expected effect of no-sub on Yi, clock-matched (*estimated*, arithmetic on *device* ratios):** whole-token decode time 0.87 (1,555)
  to 0.89 (1,881) of stock, the same as Llama-2 (0.867) and DeepSeek (0.874 at 1,555). R80's pooled Yi decode ratio 0.956 understated
  the gain; R80's scores stay as written (Yi N1 is a miss as scored).
- **Measurement fix (parser, not runtime), for the next round's pre-registration to decide:**
  1. report op and decode-time ratios per clock state, keyed on the per-token `mhz=` field, beside the pooled ones, and flag a model
     whose arms differ in fast-clock token share by more than, say, 15 points;
  2. report the cap of the decode window (policy 4, `clk_1hz[5]`) per run, not the minimum over the run, and fix the column label
     (`[6]` is the X1).
  These are additions to `tools/c3_decode_parse.py` under a new section; the R80 section stays unchanged as scored.
