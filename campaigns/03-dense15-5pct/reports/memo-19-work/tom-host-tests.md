# c3 memo-19 work (Tom): host tests T1, T3, T7

- **Date:** 2026-12-08 to 2026-12-09. **Author:** tom, `claude-opus-5-5`. Not committed (Annie commits). No kit, no device run,
  nothing uploaded, no runtime patch (none of the three tests needs a runtime change; nothing is switched on anywhere).
- **Spec:** [memo-19](../memo-19-inventions.md) §7, rows T1 (E-T46), T3 (memo-18 T4, E-T48, E-T49) and T7 (E-T45), kill lines as
  written there; owner 2026-12-08: "T1, T3, T7 Tom에게 맡겨주세요."
- **Labels.** *device* = read from committed phone JSONs; *host* = the owner's Apple M4 Pro laptop (checked with `sysctl`),
  relative only; *source* = counted in compiled code; *estimated* = arithmetic. Triples are Yi / Llama-2 / DeepSeek.
- **Host state.** The laptop ran other work the whole time (not ours: load average 13 to 96, swap 6.8 GB in use at 23:50).
  T1's timings are paired per trial for that reason; T3's dumps had to move from the CPU to Metal (§3.1).

## Summary

| test | kill line (memo-19 §7, as written) | result | verdict |
|---|---|---|---|
| T1, k = 2 | more than 5.5 of 8 operations per extra position, or host ratio above 1.75 at k 2 | identity: every position bit-equal to 0017's one-position kernel and to stock; **5.00 of 8** vector-pipe operations per extra position in the kit's Android build; host time k 2 ÷ k 1 **1.65** (1.653 to 1.654 in four runs) | **pass** |
| T1, k = 16 | time per position above 0.70 of k = 1 at k 16 | identity holds; best one-row kernel **0.705 to 0.713** per position (host); two-row kernel 0.663 against 0017 but 0.75 against its own two-row k = 1; A78 issue count 0.73 to 0.79 (*estimated*) | **kill met** (by 0.005 to 0.013 on the host for the kernel as priced; clearly on the A78 count) |
| T3 | head top-1 under 0.40 on two subjects; sketch exact under 0.98 at rank 256 with 256 rescored on any subject | head top-1, prompt set **0.349 / 0.449 / 0.457**, official prompt 0.419 / 0.258 / 0.323 (31 pairs each); sketch rank 256, exact in the 256 rescored, prompt set **0.957 / 0.993 / 0.933** (rank 512: 0.989 / 0.999 / 0.982); N8 agreement share 0.11 to 0.12 on all three | **sketch: kill met** (Yi, DeepSeek). **Head: not met on the prompt set** (one subject under 0.40), **met on the official prompt** (two under, small sample); the lead reads which applies |
| T7 | 1,555 before second 12 in more than 2 of 10 (released-start runs) | **0 of 18** (R73b 14, R79 4); earliest 1,555 at 22 s; at second 12: 4 runs at 2,419, 14 at 2,150 | **not killed** |

## 1. T1: the k-position no-sub kernel (memo-18 T1 with k = 16)

### 1.1 What was built

- [tom_t1_kpos.c](tom_t1_kpos.c), a scratch bench (no ggml change). `dot_k<K>` takes one plain Q4_0 row and K activation columns
  (each prepped once by 0017's `ggml_vollie_q4_nosub_prep`). Per block pair it unpacks the row once (AND, USHR, the fp16 scale to
  f32) and then, per position, runs 0017's lanes and float steps unchanged: 2 SDOT per block starting from the bias table, SCVTF,
  the scale product (FMUL), FMLA into the position's own even and odd accumulators, the same final `vaddvq` sum. That is the
  design memo-18 priced ("5 of 8 vector operations repeat").
- Arrangements for k = 16: `flat` (all 16 positions in one sweep; the compiler spills accumulators), `tile G` (16 ÷ G sweeps over a
  row), `tG rR` (rows in chunks of R, each chunk run tile by tile, so the chunk's rows and the tile's columns stay in L1, as
  ggml's 16 × 16 tiles do), and `2row` kernels (`dot_r2k<K>`: two rows × K positions in registers, so each activation load
  serves two rows; Ebony's memo-16 `nosub4` idea with positions added).
- Identity: `main()` asserts, on every row and every position of every arm and every trial, that the output is bit-equal to 0017's
  one-position kernel for that column, which is itself asserted bit-equal to stock's NEON dot. **It never failed.** Rows 448 ×
  4,096 (1.03 MB, hot), random weights and activations with the extreme values −128 and 127 planted in every column.
- Not built: a ggml integration (a `mul_mat` path that calls `dot_k<K>` at width 2 or in prefill tiles). The kernel is what T1
  tests; the integration is the base's build item and needs its own identity run at `-b 512`, `-ub 32`, `-ub 1`.

### 1.2 Operations in the kit's Android build (*source*)

NDK r28 clang (`aarch64-linux-android28`), `-O3 -march=armv8.2-a+dotprod+fp16`: the flags ggml gives the kit's
`android_armv8.2_2` variant (`ggml_add_cpu_backend_variant(android_armv8.2_2 DOTPROD FP16_VECTOR_ARITHMETIC)` →
`-march=armv8.2-a+dotprod+fp16`). Inner loop, per 32 weights ([tom_t1_count.py](tom_t1_count.py), output in
`tom-t1-logs/ndk-count.txt`):

| kernel | vector-pipe ops per 32 w per position | extra position | loads + stores per 32 w per position |
|---|---|---|---|
| stock (this bench's copy) | 11 | – | 4.5 |
| 0017 k 1 | **8** (AND, USHR, 2 SDOT, SCVTF, FCVT, FMUL, FMLA; = memo-16 E-T34's count of the shipped module) | – | 4.5 |
| k 2 | 6.50 | **5.00 of 8 (0.625)** | 3.50 |
| k 4 | 5.75 | 5.00 | 3.00 |
| k 8 | 5.44 | 5.07 | 3.38 (3 spill stores) |
| k 16 flat | 5.72 | 5.57 (spill moves) | 4.78 (20 spill stores, 44 reloads) |
| k 16 as 4 × k 4 | 5.75 | 5.60 (the unpack is repeated per tile) | 3.00 |
| 2-row k 1 / k 2 / k 4 (per row-position) | 8.50 / 7.00 / 6.31 | 5.50 / 5.58 | 3.25 / 2.25 / 2.88 |

A78 issue floor with `tools/c3_a78_pipes.py`'s rules (SCVTF on V0 at half rate; `tom-t1-logs/ndk-a78-pipes.txt`), cycles per
64 weights per position, without / with the scalar FCVT and FMUL on the vector pipes (as memo-16 did): k 1 7 / 9; k 2 6.0 / 7.5
(ratio k 2 ÷ k 1 **1.71 / 1.67**); k 4 5.5 / 6.75 (**0.79 / 0.75** of k 1 per position); k 16 flat 5.53 / 6.59 (**0.79 / 0.73**);
2-row k 4 6.06 / 7.31 per row-position (0.87 / 0.81). *Estimated* (an issue count, no latency, no memory).
The per-position SCVTF (V0 only, two cycles) is what keeps the A78 figure above the 5-of-8 count; it is part of stock's float
step, so a bit-identical kernel cannot drop it.

### 1.3 Host time (one thread, hot, *host*)

Every arm is timed in short slices with the order rotated per trial; the ratio to 0017's k 1 is taken per trial (adjacent in time)
and the median reported, because the laptop's load changed by a factor of five during the session. Logs: `tom-t1-logs/`.

| arm | time ÷ 0017 k 1 (median of paired ratios) | per position ÷ k 1 |
|---|---|---|
| stock k 1 | 1.20 | – |
| **k 2** | **1.654, 1.654, 1.654** (batch 1, load 13 to 24) · **1.653, 1.654** (batch 2, runs a and b) · 1.646 (run d, load 73 to 87) | 0.83 (extra position 0.65) |
| k 4 | 2.79 to 2.80 | 0.70 |
| k 16 flat / tile 8 / tile 4 / tile 2 | 13.7 to 14.8 / 14.7 to 15.5 / 12.1 to 13.2 / 13.8 to 15.2 | 0.86 to 0.92 / 0.92 to 0.97 / 0.76 to 0.82 / 0.86 to 0.95 |
| k 16 t4r16 / **t4r64** | 11.44 to 11.61 / **11.28 to 11.40** | 0.715 to 0.726 / **0.705 to 0.713** |
| 2-row k 1 | best ÷ best 0.881 (run d only) | – |
| 2-row k 2 | 1.431, 1.433 (1.65 ÷ 2-row k 1) | 0.72 |
| 2-row k 16 t4r16 / t4r64 | 10.65 / **10.60 to 10.61** | 0.666 / **0.663** (0.75 against 2-row k 1) |

- Batch 1 (three runs at 23:10, before the 2-row arms existed) is quoted from the session; its log was overwritten by batch 2.
  Run c of batch 2 and run d are contaminated (load 75 to 87: the k 16 slices are 16 × longer and were hit by other work, IQR up
  to 100 ×); only their k 2 medians and best-of times are used.
- The M4 is not the A78. On the host the two-row kernel gains from halving the activation loads (the M4 core has more vector
  pipes than load ports, so this loop leans on loads there); on the A78 by the count it is worse (more register moves, the same
  arithmetic). For the phone the count of §1.2 is the better guide.

### 1.4 Verdict against the kill line

- **k = 2: pass on all three parts.** Identity holds; 5.00 of 8 operations per extra position (line 5.5); host ratio 1.65 (line
  1.75); the A78 issue count gives 1.67 to 1.71, inside the line but with little room.
- **k = 16: kill met.** For the kernel as priced (one row, unpack once, per-position 0017 float steps) the best host arrangement is
  0.705 to 0.713 of k 1 per position, above 0.70 in every clean run; the A78 count says 0.73 to 0.79. The only arm under 0.70 is
  the two-row kernel against the one-row k 1 (0.663); against the same two-row form at k 1 it is 0.75, and on the A78 count the
  two-row form is worse, not better. I read the line as met; the lead may read the two-row arm differently.

### 1.5 What it changes in Bonnie's base

- **Item 4 (width-2 CPU kernel, e 0.625) holds.** Measured e at k 2: 0.65 (host), 0.625 (count), 0.67 to 0.71 (A78 count,
  *estimated*). On her row "e 0.625 → 1.0: +1.5 / +1.5 / +1.4 ms per metric token", e 0.70 costs about +0.3 ms per metric token
  (*estimated*, linear). The base's centre does not move by more than that.
- **N2's batched prefill is about 6 to 19 % dearer than priced.** N2 assumed 5 of 8 at k 16, i.e. (1 + 15 × 0.625) ÷ 16 = 0.66 per
  position; measured 0.705 to 0.75 (host), 0.73 to 0.79 (A78 count): × 1.06 to 1.19 on the prefill's mat-vec time. Bonnie's
  7.1 / 9.9 / 7.6 s become about 7.5 to 8.5 / 10.5 to 11.8 / 8.1 to 9.0 s (*estimated*, scaling the whole prefill: an upper bound),
  and a 32-token decode at the centre ends about 10.5 to 11.8 / 13.6 to 15.1 / 11.1 to 12.3 s after the load starts. T7 (§2) says
  what clock that is.
- The kernel is bit-identical per position, as the base requires (memo-16 C2 holds in code, not only on paper).

## 2. T7: clock state 10, 12 and 15 s after the load starts (*device* data, no build, no run)

- Script: [tom_t7_caps.py](tom_t7_caps.py) (`python3 -I -B tom_t7_caps.py <repo root>`), the same fields as
  `memo-16-work/bonnie_caps16.py` (`clk_1hz` rows `[t_ms, cur0, cur4, cur7, max0, max4, max7]`; `max4` is the A78 cap; t = 0 is
  the run's start, so the prefill is the "load"). Runs counted: every run with a decode and `cap_before` at 2,419 (released start).
  Output: `tom-t7-out.txt`.
- **Scored (R73b `vollie-research-r42-2026-12-03T0023.json`, R79 `vollie-research-r43-2026-12-04T1555.json`): 18 released-start runs
  (Yi 9, Llama-2 4, DeepSeek 5). 1,555 or lower before second 12: 0 of 18. Kill line (more than 2 of 10): not met.**

| A78 cap at | 2,419 | 2,150 | 1,785 | ≤ 1,555 |
|---|---|---|---|---|
| second 10 | 7 | 11 | 0 | 0 |
| second 12 | 4 | 14 | 0 | 0 |
| second 15 | 2 | 13 | 3 | 0 |

- The steps come in 10 s rungs from the first one: first ≤ 2,150 at 2 to 22 s (median 8.5 s, the same as memo-16's), ≤ 1,785 ten
  seconds later, ≤ 1,555 twenty seconds later. The earliest 1,555 in any released-start run is at 22 s (DeepSeek, R79 pos 40);
  Llama-2's at 23 to 29 s (its prefill is 27 to 34 s, so it reaches 1,555 inside the prefill).
- Extra, not scored: R80 (`vollie-research-r44-2026-12-05T1937.json`) 8 released-start runs, 1,555 before second 12 in 0 of 8, the
  same rungs; R81 has no released-start run (every run started at 1,555 to 1,900).
- Limits: these loads are the stock or no-sub four-thread prefill (5.6 to 8.6 tok/s), not an arithmetic-dense k = 16 prefill, and
  not the lane (Ebony's risk (a)); the runs started after the kit's gate and rests; a claim session repeats ten runs.

**What it changes in Bonnie's base.** The kill is not met, so N2 stands, but the column it lands in is 2,150, not "cool":
uncapped at second 12 in only 4 of 18 runs (0.22), 2,150 or better in 18 of 18; at second 15, 15 of 18 at 2,150 or better.
With T1's decode-end times (§1.5) Yi and DeepSeek decode at 2,150 and Llama-2 crosses from 2,150 to 1,785 inside its decode.
On Bonnie's table that is the centre at 9.45 / 9.20 → 8.74 / 8.51 tok/s, not 9.73 / 9.43 / 8.81 (*estimated*); her advice to
pre-register N2 at 2,150 is what the data support. Her P "0.5 for no 1,555 step" is 18 of 18 on this CPU-only data.

## 3. T3: re-dump, heads on the official prompt, N5, N8, N7

Every number in this section is *host* (Apple M4 Pro, Metal backend for the dumps, CPU numpy / torch for the heads and the
sketch) unless it says otherwise. Triples are Yi / Llama-2 / DeepSeek. Raw outputs: [tom-t3-out/](tom-t3-out/) (each subject's
`t3-report.txt` and `train-head.log`, the queue log, Yi's same-dump basis control). Dumps and heads are in `lab/c3/head/m19/`
(untracked; 5.6 GB, mostly the training dumps).

### 3.1 What was run

- **Re-dump** ([tom_t3_dumps.sh](tom_t3_dumps.sh), [tom_t3_dumps2.sh](tom_t3_dumps2.sh)), tools/c3_head_dump.cpp built against
  the tree and libraries of memo-09's dumps (`lab/llama.cpp-c3` at 26f78f925). Per subject: the 32-prompt set (128 tokens, one
  sequence), the official prompt (32 tokens, host greedy), 1,500 training prompts (192 tokens), 400 wikitext-2 train lines
  (32 tokens; the sketch basis, about 12,500 to 12,800 decode states). Yi and Llama-2 use the model's own template; DeepSeek
  prompt a (owner 2026-11-24) through `C3_HEAD_RENDERED=1`. Finished 2026-12-09 02:47.
- **Deviations, forced by the host** (load average 50 to 96 from other work during the dumps, not ours):
  1. All dumps on **Metal** (`C3_HEAD_NGL=99`), not the CPU as memo-09. The set and official dumps stay one sequence at a time.
     Cross-check: DeepSeek's CPU set dump of 2026-11-25 gives the same head and sketch numbers within 0.005 (§3.2, §3.5).
  2. Heads trained on **1,500** prompts per subject (memo-09's first file), not memo-09's 2,117 (Yi) and 3,000 (Llama-2).
  3. Training and wikitext dumps with the new knob `C3_HEAD_NOTOPK=1` in tools/c3_head_dump.cpp (uncommitted; skips the
     per-row top-64 sort; unset is byte-identical, checked with `cmp`; with it set the `.rows / .h16 / .ptok / .skip` files are
     byte-identical too). Llama-2 and DeepSeek used n_par 8 for those dumps (MHA caches), Yi 16.
- **Heads** ([tom_t3_heads.sh](tom_t3_heads.sh), one subject at a time, 2026-12-09 17:57 to 18:27): tools/c3_head_train.py
  `--tok` (memo-09's best variant), 2 epochs, defaults otherwise, 5 % of training prompts held out. Trained in 133 / 140 /
  282 s. The dequantized head reproduces the dump's own greedy token on 1.0000 / 0.9997 / 1.0000 of set rows (`base`).
- **Scored on:** the prompt set (`set`); the official prompt, host greedy (`official`); the phone's own official-run text from
  R81 (the tokens are *device* output; hidden states recomputed on the host by [tom_t3_hind.cpp](tom_t3_hind.cpp) with
  `T3_FORCED`; `phone`). The host's argmax equals the phone's next token on 26 of 31 / 28 of 32 / 24 of 28 replayed rows, so
  the phone's text is not the host's greedy text after a few tokens; that is why the two columns differ.
- **Scripts:** [tom_t3_analyse.py](tom_t3_analyse.py) (`guesses`: head guess, its probability, hit, misses; `report`: top-1,
  tokens per pass with c3_head_train.py's own `tau`, N5, N8, N7; a self-test runs first), [tom_t3_hind.cpp](tom_t3_hind.cpp)
  (N8: replays each dump on Metal, asserts every replayed argmax equals the dump's token, 1.0000 on every set and official
  replay, then decodes the missed guess to get the hindsight token).

### 3.2 Head top-1 and tokens per pass

| scored on | pairs | head top-1 | tokens per pass (`tau`) |
|---|---|---|---|
| prompt set | 3,487 / 3,597 / 2,698 | **0.349 / 0.449 / 0.457** | 1.306 / 1.402 / 1.426 |
| held-out training prompts | 11,619 / 12,107 / 9,531 | 0.363 / 0.437 / 0.486 | 1.323 / 1.393 / 1.448 |
| official prompt, host greedy | 31 / 31 / 31 | **0.419 / 0.258 / 0.323** | 1.391 / 1.185 / 1.333 |
| official prompt, phone text (R81) | 31 / 31 / 31 | 0.419 / 0.194 / 0.452 | 1.455 / 1.143 / 1.391 |
| DeepSeek, CPU set dump of 2026-11-25 | 2,733 | 0.452 | 1.426 |

- Against memo-09's heads (prompt set, `tok`, 0.379 / 0.497, *host*): Yi −0.030, Llama-2 −0.048. The heads here saw 1,500
  prompts, not 2,117 / 3,000, and Metal dumps; I cannot separate the two causes without a second training run.
- **DeepSeek's first head: 0.457 on the set**, above memo-18's assumed 0.44; 0.323 on the official prompt.
- 31 pairs per official column: one hit is 0.032; the binomial standard error at 0.3 is about 0.08. The official columns rank
  the subjects differently from the set (Llama-2 is best on the set and worst on the official prompt).

### 3.3 N5: the head's own probability against being right

The head is over-confident on every subject: mean probability of its guess 0.592 / 0.606 / 0.668 against top-1 0.349 / 0.449 /
0.457 (prompt set). Accuracy rises with the probability (bin 0.9 to 1.0: 0.694 / 0.836 / 0.805 on 0.22 / 0.26 / 0.30 of rows).
At memo-19's thresholds (prompt set):

| gate | share of rows | accuracy inside | accuracy outside |
|---|---|---|---|
| p ≥ 0.16 (cool) | 0.949 / 0.936 / 0.971 | 0.364 / 0.476 / 0.470 | 0.067 / 0.057 / 0.038 |
| p ≥ 0.30 (at the cap) | 0.805 / 0.794 / 0.885 | 0.412 / 0.529 / 0.503 | 0.087 / 0.143 / 0.106 |
| p ≥ 0.50 | 0.576 / 0.596 / 0.686 | 0.495 / 0.618 / 0.582 | 0.150 / 0.200 / 0.186 |

The threshold gates as N5 needs only in the sense that it drops few hits: at 0.30, 80 to 89 % of rows stay at width 2 with
accuracy 0.41 to 0.53, so it saves the second position on 11 to 21 % of passes. It does not reach memo-11's 0.795 / 0.839
(that was agreement with a store, a different signal). Official-prompt bins hold 1 to 11 rows each and are not read.

### 3.4 N8: the hindsight draft (E-T49)

After each missed guess, the rejected second position's own next token `d` against the true token two rows on, and against the
head's next guess (prompt set; misses with two following rows: 2,252 / 1,969 / 1,453):

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| hindsight draft top-1 | 0.106 | 0.131 | 0.159 |
| head top-1 at the same rows | 0.282 | 0.353 | 0.394 |
| share where draft and head agree | **0.115** | **0.117** | **0.109** |
| head accuracy inside agreement | **0.398** | **0.455** | **0.671** |
| either right | 0.343 | 0.430 | 0.480 |

Ebony's E-T49 kill (accuracy inside agreement under 0.7, or share under 0.2) is **met on all three** (both parts on Yi and
Llama-2, the share on DeepSeek). Official and phone columns (17 to 24 misses each) agree: share 0.00 to 0.18. The hindsight token
is a poor second guess here: it is right less often than the head is at the same rows.

### 3.5 N7: the int8 sketch (E-T48)

Basis: the top eigenvectors of the wikitext-2 train decode states' second-moment matrix (12,800 / 12,489 / 12,776 states);
output rows and hidden state both int8 per row; "exact in top M" = the dump's greedy token is among the sketch's M best rows, so
M rows rescored exactly recover it.

| rank | scored on | sketch top-1 = exact | exact in top 16 | top 64 | **top 256** |
|---|---|---|---|---|---|
| 256 | prompt set | 0.354 / 0.545 / 0.385 | 0.720 / 0.900 / 0.688 | 0.864 / 0.966 / 0.830 | **0.957 / 0.993 / 0.933** |
| 256 | official, host | 0.375 / 0.594 / 0.313 | 0.719 / 0.906 / 0.750 | 0.938 / 0.969 / 0.875 | 0.938 / 1.000 / 0.969 |
| 256 | official, phone text | 0.281 / 0.438 / 0.250 | 0.688 / 0.875 / 0.813 | 0.813 / 0.969 / 0.875 | 0.906 / 1.000 / 0.938 |
| 512 | prompt set | 0.492 / 0.693 / 0.459 | 0.847 / 0.971 / 0.833 | 0.947 / 0.991 / 0.937 | 0.989 / 0.999 / 0.982 |
| 512 | official, host | 0.406 / 0.813 / 0.375 | 0.844 / 0.938 / 0.875 | 0.969 / 1.000 / 0.938 | 0.969 / 1.000 / 1.000 |
| 512 | official, phone text | 0.438 / 0.656 / 0.375 | 0.844 / 0.938 / 0.875 | 0.938 / 1.000 / 0.938 | 1.000 / 1.000 / 1.000 |

- DeepSeek on the CPU set dump: rank 256 top 256 0.932, rank 512 0.978 (Metal: 0.933, 0.982).
- **Control** (Yi, basis fitted on the prompt set's own states, `tom-t3-out/yi-n7-control-setbasis.txt`): rank 256 top 256
  0.999 on the set, as memo-17's 0.994 / 0.999 / 0.990, but 0.938 on the official prompt. So memo-17's table was the
  same-dump caveat it carried: with a basis from text other than the scored text, Yi and DeepSeek lose 4 to 7 % of rows at
  rank 256.
- A miss rate of 4.3 / 0.7 / 6.7 % of passes redone at rank 256 (prompt set) against the 1 % memo-19 priced N7 with. Rank 512
  brings the set to 1.1 / 0.1 / 1.8 % at twice the sketch's bytes (*estimated* from the table: 1 − top 256).

### 3.6 Verdict against the kill line (memo-19 §7, as written)

- **Sketch: kill met.** Exact in the 256 rescored at rank 256 is under 0.98 on Yi (0.957) and DeepSeek (0.933, CPU dump 0.932)
  on the prompt set, and on the official prompt for Yi (0.938) and DeepSeek (0.969). Llama-2 passes (0.993, 1.000). Rank 512 is
  over 0.98 on the prompt set for all three (0.982 on DeepSeek, by 0.002), but the line is written at rank 256.
- **Head: depends on which column the line is read on.** Prompt set: one subject under 0.40 (Yi 0.349; Llama-2 0.449,
  DeepSeek 0.457), **not met**. Official prompt: two under (Llama-2 0.258, DeepSeek 0.323; Yi 0.419), **met**, on 31 pairs
  per subject. memo-19's row asks for both columns and the line names neither; memo-18 T4's line (under 0.5 on two
  subjects, prompt set) would be met on the set (all three under 0.5). The lead decides; I read the set as the primary column
  because it is the one with a sample size.
- **Not in the kill line, reported:** N8 meets Ebony's E-T49 kill on all three (share 0.11 to 0.12); N5's own-probability gate
  keeps 80 to 89 % of rows at p ≥ 0.30.
- Limits: heads trained on 1,500 prompts (memo-09: 2,117 / 3,000); Metal dumps; one training run per subject (no seed
  spread); the official columns are one prompt.
