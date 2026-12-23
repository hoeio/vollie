# memo-30 lane B: T54 made ready, LV's runtime details, and the output head (Ebony, 2026-12-23 night)

Author: Ebony (`claude-fable-5-2`). Desk work, two web searches, four small scripts. No served model was loaded, nothing was
built, nothing ran on the phone, nothing was committed. Labels: *device*, *host* (quoted from the repository), *estimated* (my
arithmetic), *reported* (a paper, with how it was read), judgement. Triples are Yi / Llama-2 / DeepSeek; pairs `a | b` are the
2,150 and 1,555 states. Not a verdict; the lead decides. Bonnie has not read this.
Read first: memo-29 and both lane files, `lead-mid29-out.txt`, memo-26 `bonnie-b4.md`, R84 block C, memo-17 `ebony-rest.md`
(head), memo-20 `tom-host-tests-20.md` (T10) and `tom-t10-out/`, campaign 1's R29 and R43, `docs/negative-results.md`,
CAMPAIGN.md (arm A′).

Files here: [ebony_t54_queue.sh](ebony_t54_queue.sh), [ebony_dt30.py](ebony_dt30.py) (T54), [ebony_lvself30.py](ebony_lvself30.py)
(LV self-weight and store statistics), [ebony_head30.py](ebony_head30.py) (perplexity of a shortlist head, as code).
Each Python file has a `--selfcheck` that passes; none was run on a model.

## 0. Answer

1. **T54 is ready to queue.** One command, about 25 to 30 minutes of the laptop for both subjects (*estimated* from P1's host
   logs), peak disk 2.1 GB, logit files deleted after each run. Lines as in memo-29 lane B section 7. One deviation: DeepSeek's
   deeper level is 0.50 (12 points), because its calibration table has no 0.48 (section 1).
2. **LV: the current token's own value row puts a floor under f, and the repository has no number for it.** The own row is
   always new at its own step, so f ≥ the share of (step, head) whose self-weight is ε or more. A separate wrapper measures it,
   together with what the store bound needs (how late rows are first asked) and a per-head table (section 2). My expectation
   (judgement): the floor is 0.4 to 0.8 at ε 0.01, so LV will have to be lazy **per head**, not everywhere.
3. **The head is the lever that closes DeepSeek, also when R86 kills GPU column sparsity, and it needs an owner decision.**
   Exact ways to read less of the head are closed and stay closed (section 3.1). A budgeted one is not: a small screen picks
   4,096 rows, the served head is exact on those. The screens were already measured on our heads (*host*, T10): a rank-512 int8
   sketch has the exact greedy token inside its top 4,096 on 0.9997 / 0.9997 / 1.0000 of rows; the served file's own top
   two bit planes with the sub-block scales have it inside the top 64 on every one of about 12,700 rows.
   - **HS, sketch shortlist:** head 6.8 / 3.4 / 10.9 ms → about 2.0 / 1.4 / 2.8 ms (*estimated*). On Bonnie's best K-dead row
     14.31 / 11.91 / 11.59 that gives **15.4 / 12.2 / 12.8** at 2,150 without LV. It needs a sidecar of 33 / 16 / 52 MB that
     is **not in arm A′: flagged for the owner.**
   - **HP, plane screen in place:** no copy, choice A. 0 to −2.9 ms on DeepSeek at 2,150, −2.4 to −5.6 at 1,555. Whether the
     skipped cache lines stay unread is a device question.
   - What was closed before was the screen with verification (HV, N7: a guess, set aside) and a low-rank screen scored by
     perplexity with an uncapped tail (R43). What is new is the label and the tail rule: no verification, the change is
     counted in the budget, and rows outside the shortlist can never outrank rows inside it (section 3.3).
4. **One correction for lane A to check:** the model's DeepSeek head at 2,150 (10.9 ms) is under the bus floor that memo-26
   itself computed for it (11.5 ms). If the floor holds, H1 gives nothing more at 2,150 and only fewer bytes or a second
   engine shorten the head (section 4).

## 1. T54 (the DT oracle), ready to run

**Command (the lead queues it; from the repository root):** `sh campaigns/03-dense15-5pct/reports/memo-30-work/ebony_t54_queue.sh`

| item | value |
|---|---|
| binary | `lab/llama.cpp-c3p1/build-p1/bin/llama-perplexity` (patch 0032; `--kl-divergence-base` is in its `--help`, checked) |
| runs | per subject three, `-c 512 -b 512 -t 8 --chunks 40`, wikitext-2 test: stock; `VOLLIE_C3_COL=lab/c3/p1/<subject>.c3col` (shipped: Llama-2 0.40, DeepSeek 0.38, k and v dense); `VOLLIE_C3_COL=lab/c3/t54/<subject>-50kv.c3col` (deeper) |
| rule form | 0032's masked form, no strip file (P1 stage 1 showed that it equals the tool at `-b 512`). Same build and kernel as stock. `NR=-nr` in front of the command gives the plain-row path, about three times slower |
| deeper table | made by the script with `tools/c3_col_table.py` from the same calibration tables as P1's sidecars (`thr6-llama2`, `thr8-deepseek`), share 0.50. **Deviation:** DeepSeek's table has 0.45 and 0.50 but no 0.48, so its deeper level is 12 points, not 10 |
| queueing | waits while any `llama-perplexity` runs; each run goes through `tom_p1_run.sh` (starts at 40 % free memory, kills only its own run under 20 %); a finished cell is skipped on a restart |
| time | about 3 minutes per run (3.8 s per chunk, *host*, `id-p1-b512.log`) plus load and hashing: **25 to 30 minutes** in all; about 1 h with `NR=-nr` (11 to 12 s per chunk, *host*) (*estimated*) |
| disk | one logit file at a time: **2.09 GB DeepSeek, 0.65 GB Llama-2**; it is reduced to an `.npz` of about 0.2 MB and deleted before the next run. Kept: `lab/c3/t54/` logs, six `.npz`, `t54-out.txt` |
| result | `lab/c3/t54/t54-out.txt`: per subject the oracle line, four real-signal classes, and the two joint lines |

**Lines (memo-29 lane B section 7, unchanged).** Pass: a real-signal class holding ≥ 25 % of positions whose mean added loss at
the deeper level is ≤ the all-token mean at the shipped level, on both. Kill: the oracle class's (stock top probability ≥ 0.9)
mean added loss at the deeper level is > 0.6 × the all-token mean at that level, on either.

**What the script fixes that section 7 left open** (written before any run):
- Real-signal classes are fitted on chunks 1 to 20 and scored on 21 to 40, each sized to 30 % of the fit half: `id-loss` (ids
  read, by their mean added loss), `id-conf` (ids read, by the stock top probability of the pass that read them), `prev` (the
  probability the previous step gave the token now read), `both`. The 25 % is checked on the scoring half.
- Four classes are tried, so a chance pass is more likely than with one. All four are printed; a pass by `id-loss` alone on
  one subject and another class on the other is **not** a pass (the same class must hold on both).
- The oracle and its kill line use all 40 chunks. If a rule level adds no loss in the sample, the result is void.
- Every position took the same level in each run, so the deeper run's loss on easy positions includes damage carried through
  the KV store from all other positions. That overstates DT's cost. A kill is therefore conservative for DT's mechanism but
  it is the line as written.
- The tool stores log-probabilities in 16 bits over a 16-nat range (step 0.00024). A target more than 16 nats under the top
  is stored at the floor; the count is printed (`clipped targets`).
- `extract` prints each run's perplexity; it must agree with the log's final estimate to about four digits.

**Self-test (`--selfcheck`, run):** a synthetic logit file written the way `perplexity.cpp` writes it (odd vocabulary) reads
back equal to a direct log-softmax; a planted class passes all four classes and does not kill; a flat added loss kills and
passes none.

## 2. LV: what a runtime needs whichever way T53 comes out

### 2.1 The prompt-to-decode boundary

| question | answer |
|---|---|
| which rows are lazy | rows written by a one-token pass. A batched pass computes `v` for all its positions with the batch kernel and marks them present; the rule is off there (PD reading) |
| are lazily computed rows equal to eager ones | yes, bit for bit, if the lazy path runs the same row kernel on the stored input and stores through the same conversion to the KV type. A head's 128 rows are a sub-range of the same mat-vec and rows are independent. Only absent rows differ from stock |
| what is stored | the layer's attention input (after the norm, the unmasked vector, since `v` is dense): 4,096 floats per (layer, lazy position), and one present bit per (layer, KV head, position) (64 KB at 512 positions) |
| a prompt whose last batch holds one token | that token becomes lazy, so the text would depend on how the prompt was cut into batches. The column rule keyed to one-column ops has the same property today. For LV the runtime should key laziness to "position written by a decode step", not to the batch size, and the gate at `-ub 1` stays the strict case (every position lazy). **Note for the lead:** this is a question about PD in general, not only LV |
| second turn of a chat | rows that were never asked stay absent when the next turn's prompt attends to them, so the state differs from a fresh prefill of the same tokens. The column rule under PD already has this property (its cached k and v come from masked inputs). Same class, no new term, but the gate does not see it; the benchmark has one turn |
| cache edits (`seq_rm`, shift, state save) | the input store and the present bits must move with the KV cells. The benchmark does none of these; a product build must |
| the GPU lane | `v` leaves the q, k, v join and runs on the CPU after the softmax; the lazy read of a head is one 295 KB block of the served file per asking step |
| Yi | 4 KV heads, `attn_v` is 2 % of the body. LV is generic and simply buys nothing there; reported per model as usual |

### 2.2 How ε should be set

Reads are counted per (step, KV head): one asked row costs the whole 128-row block. So a head saves only when **no** row is
newly asked in a step, and three kinds of head behave differently:

| head kind | reads at small ε | what ε does | setting |
|---|---|---|---|
| weight sits on the prompt (sink) or on a few old positions | near 0 | nothing to pay | lazy, small ε |
| weight sits on itself or the last few tokens | near 1 at any ε | drops mass, saves no read | **not lazy (ε = 0): exact, no cost** |
| diffuse | high unless ε is large | each step asks something new until ε removes real mass | lazy only if a calibrated ε brings reads under a line at a bounded dropped mass |

- So ε is a per-(layer, KV head) table with the value 0 for most heads, fitted on the calibration text: a sidecar of the kind
  already allowed (thresholds, 2026-11-19). Rule of the fit: a head is lazy at ε_h only if its calibrated reads are ≤ 0.5 and
  its dropped mass is under a cap; among the allowed ε the smallest that meets the reads line.
- A uniform ε spends perplexity on heads where no read is saved. That is why T53's uniform ε is the pessimistic form: if T53
  kills, the per-head table is the only reopening I would accept, and `ebony_lvself30.py` prints what it would give
  ("if only those are lazy") from the same run. In-sample; a fit on train and a score on test is the next step.
- Renormalising the kept weights (LVn) is one global switch; T53 has one arm for it.
- A layer with no lazy head stores no input.

### 2.3 Bounding the input store for long replies

| | value (*estimated* from shapes) |
|---|---|
| one stored input | 16 KB (f32) per layer and lazy position: 0.52 MB per position on Llama-2 (32 layers), 0.49 MB on DeepSeek (30) |
| benchmark, 32 tokens | 16 MB |
| 512 positions, all lazy, no bound | 256 MB: not acceptable beside a body that was found swapped at token 1 (memo-17) |

Three bounds, in the order I would take them:
1. **Free when complete.** When every lazy head of a layer has asked a position, its input is dropped. Free, exact, but small
   if many rows are never asked (`pairs` in T53's output).
2. **Window W: a row not asked within W steps of its position is never computed**, and the input is freed at age W. Store
   ≤ W × layers × 16 KB: 33 MB at W 64, 16 MB at W 32. This is a harder rule than plain LV and the gate must run with it.
   What it cuts off is the share of rows first asked at a lag of W or more; `ebony_lvself30.py` prints that share for W 8 to 128.
3. **Half precision store** (8 KB): halves both numbers, but a lazily computed row then differs from the eager one in its
   last bits. Declared numerics; only if 2 is not enough.

"Compute what is left at age W" (exact after W) is not a bound worth having: it reads every head for every position, later.

### 2.4 The current token's own value row

- **Why it is a floor.** At step s the query attends to position s itself, and that row cannot be present yet. If the
  self-weight of any query head of the group is ε or more, the head's block is read in that step. So
  **f(ε) ≥ self(ε)** = the share of (step, KV head) with a self-weight ≥ ε, whatever older rows do.
- **Data in the repository: none.** memo-20's `ebony_att20.py` logs hold perplexity ratios only; E-T40 (pair counts) was
  never run; no dump stores attention weights. T53's output prints `reads` and `pairs` but not the split.
- **The measurement:** `ebony_lvself30.py`. It reads `ebony_lazyv29.py`, adds one line in memory after the line that
  computes `mass` (`SELF(s, m, av, new, rep)`), and runs it with the same arguments; the file on disk is untouched. Besides
  T53's lines it prints per variant `reads = self + late`, the lag shares of section 2.3, once the tail of the self-weight
  (share ≥ 0.005 … 0.5, which is the floor for any ε without another run), and the per-head table of 2.2; with a sixth
  argument it writes the per-head arrays. Cost: the same as T53 (about an hour for both MHA subjects, one model at a time).
  `--selfcheck` passes (equal to a step-by-step count on random attention; T53's own self-check still passes).
  Command per subject, as `lead_t53.sh` runs T53:
  `ATT_PER_CHUNK=1 $PY -I -B .../memo-30-work/ebony_lvself30.py lab/c3/models/<m>-q4_0.gguf lab/c3/t15/<m>-trainA.ids lab/c3/t53/<m>-test.ids 4 LV5,LV10,LV20,LV50 lab/c3/t53/<m>-self.npz`
- **What I expect (judgement, no data):** self(0.01) between 0.4 and 0.8 averaged over heads, bimodal by head. Then uniform
  LV cannot reach f 0.5 and the per-head table decides: f = 1 − (share of lazy heads) × (1 − their reads).
- **If the floor is high, one more knob exists:** a larger threshold for the own row than for older rows (the own value is
  the one piece of information the residual stream already carries). It is a different numerics rule with its own cost; the
  tail line gives its ceiling. Not proposed before the numbers exist.

**Lines for E30-1 (this measurement), written now:** it does not open or close LV by itself; T53's lines do. It decides the
form: if self(ε) > 0.8 × reads(ε) at T53's best ε on both MHA subjects, the runtime version (E29-3) is built per head from
the start; if the share of rows first asked at lag ≥ 64 is under 2 %, bound 2 with W 64 is taken without a separate gate arm
in the screen (the runtime gate still runs with it).

## 3. The output head when R86 kills GPU column sparsity

Head as priced by lane A (CPU, H1): 6.8 / 3.4 / 10.9 ms at 2,150, 8.7 / 4.3 / 13.9 at 1,555; bytes 215 / 108 / 344 MB of Q6_K.

### 3.1 What is closed, and stays closed

| idea | closed by | number | reopened here? |
|---|---|---|---|
| B4: Q6_K head on the GPU with upstream's four-row kernel | *device*, R84 block C | `q6k4g` void (`wg_max` 128); `q6k2` collapses above about 59,000 rows | no. Two `q6k2` dispatches under 37,120 rows are lane A's unpriced route (section 4) |
| H1: leaner exact dot | *device*, R81: × 0.73 at 1,555 | already inside the 10.9 / 13.9 | no; at 2,150 it is at the bus floor (section 4) |
| exact certified sub-vocabulary: norm, Cauchy-Schwarz and centroid-plus-radius bounds | *host*, memo-17 | bounds keep 97 to 100 % of rows; winning cosine 0.11 to 0.17 | no. Any bound that loses more than about a sixth of ‖w‖‖h‖ prunes nothing; tree and cluster bounds are the same class |
| exact progressive precision (plane first, bound on the rest) | *host*, memo-20 | 0.00 to 0.02 % certified, bound 45 to 65 × the error | no |
| reuse across tokens (delta of the hidden state, carried logits) | *host*, memo-13 S1 | delta energy 1.2 to 1.6 × the input's | no. Free candidate lists (previous top rows, context tokens) only help recall, section 3.4 |
| fixed shortlist of frequent tokens | arithmetic | a target outside the list has no probability; with any floor the perplexity is set by the rare tokens | no, except as free extra rows of S |
| screen + exact verification elsewhere + redo (HV, N7, B9) | set aside with the draft family (owner, 2026-12-13) | – | no |
| low-rank screen scored by perplexity | *host*, R43 (campaign 1, Granite): rank 768 of a 1,536-wide tied head, top 2,048 | greedy token inside the set 87 %; perplexity in the thousands | **yes, as HS: section 3.3 says why it differs** |
| Q2_K / Q3_K screens | *device*, R29 | compute-bound, slower than the stock head | partly: HP's kernel is priced as compute-bound for the same reason |
| H2: Q4_0 screen copy of the whole head | never run; campaign 2's two-stage head with a Q4_0 screen cost +0.01 % (*host*) | 236 MB read instead of 344: about −3.0 \| −3.9 ms on DeepSeek (*estimated*) | dominated by HS and by the plane copy |
| column rule on the head's input | layout | Q6_K rows are row-major; skipping columns saves bytes only in a re-laid copy of 344 MB | no |

**Exact and fewer bytes is closed for these heads.** What is left is budgeted, or exact by a second engine (lane A).

### 3.2 The two candidates

**HS, sketch shortlist.** Per token: project the final hidden state on r = 512 calibrated directions (second-moment
eigenvectors of final states of the calibration text), take int8 dots with an n_vocab × 512 int8 table, take the top
M = 4,096 rows, compute the served Q6_K rows exactly on those with the stock kernel, argmax over them.

**HP, plane screen.** The same, with the screen read from the served file itself: the 2-bit `qh` plane and the 6-bit
sub-block scales of every row (82 of each block's 210 bytes), no sidecar. M = 256.

| | HS (r 512, M 4,096) | HP in place | HP from a compact copy |
|---|---|---|---|
| dependency | the final hidden state of this pass; nothing else | the same | the same |
| derived data | int8 table 33 / 16 / 52 MB + basis 2 to 8 MB, from the served head and calibration states. **Not in arm A′** | none (choice A) | 84 / 42 / 134 MB. **Not in arm A′** |
| bytes read per token (*estimated*) | 55 / 39 / 75 MB (table, basis, 13.8 MB of exact rows) | 69 to 100 % of the head's cache lines: the 82 bytes sit inside every 210 | 85 / 43 / 135 MB |
| extra work | 33 / 16 / 52 M int8 products (12 to 24 ps each, memo-17), a top-M pass over n_vocab scores, 4,096 scattered row starts | a 2-bit plane dot: about 24 to 30 vector operations per 128 weights against H1's about 42, so × 0.6 to 0.7 of H1's arithmetic (R29's lesson: compute-bound) | the same kernel |
| head time, ms (*estimated*) | 1.8 to 2.2 / 1.3 to 1.5 / 2.5 to 3.2 at both clocks | DeepSeek 8.0 to 10.9 \| 8.3 to 11.5 | 3.7 to 4.3 / 1.8 to 2.1 / 5.9 to 6.9 \| 5.2 to 6.1 / 2.6 to 3.0 / 8.3 to 9.7 |
| saved, ms | **4.6 to 5.0 / 1.9 to 2.1 / 7.7 to 8.4 \| 6.5 to 6.9 / 2.8 to 3.0 / 10.7 to 11.4** | 0 to 1.8 / 0 to 0.9 / 0 to 2.9 \| 1.5 to 3.5 / 0.7 to 1.7 / 2.4 to 5.6 | 2.5 to 3.1 / 1.3 to 1.6 / 4.0 to 5.0 \| 2.6 to 3.5 / 1.3 to 1.7 / 4.2 to 5.6 |
| greedy token inside S (*host*, T10, decode states) | 0.9997 / 0.9997 / 1.0000 (3,519 / 3,629 / 2,730 rows); at M 1,024: 0.9980 / 0.9997 / 0.9960 | misses at M 64: 0 / 0 / 0, DeepSeek's second set 0 of 2,765; worst rank 21 | the same |
| greedy text | differs on at most about 3 tokens in 10,000 (DeepSeek: 0 seen in 2,730, so under 0.11 % at 95 %) | 0 misses in about 12,700 rows: under 0.025 % at 95 % | the same |
| perplexity cost | **unknown**; set by the rows outside S (3.3). My range: +0.2 to +3 % | unknown; the plane's values are a far better tail than a sketch's. My range: +0.05 to +1 % | the same |
| what decides it on the phone | nothing unusual: small sequential table, 4,096 short row reads | whether the prefetcher pulls the skipped 128 bytes of each block anyway (then 0 at 2,150) | residency of one more copy |

HP in place saves little at 2,150 because the head is at the bus there and the plane touches most of its cache lines.
HS removes four fifths of the bytes; that is why it is the one that moves DeepSeek.

**On the stacks (*estimated*: the saved ms × 33 / 32 taken off the row's token time; not run through lane A's model):**

| row (source) | base | + HS | + HP in place | + HP copy |
|---|---|---|---|---|
| K dead, every hypothetical (FF, GPU rows unmasked, F), 2,150 (lane A) | 14.31 / 11.91 / 11.59 | 15.35 to 15.45 / 12.19 to 12.23 / **12.76 to 12.88** | 14.31 to 14.70 / 11.91 to 12.04 / 11.59 to 12.01 | 14.86 to 15.00 / 12.10 to 12.15 / 12.17 to 12.33 |
| the same, 1,555 | 13.49 / 11.47 / 10.86 | 14.83 to 14.92 / 11.86 to 11.89 / 12.34 to 12.45 | 13.78 to 14.18 / 11.57 to 11.71 / 11.16 to 11.59 | 14.00 to 14.18 / 11.65 to 11.71 / 11.40 to 11.59 |
| K dead, dense GPU rows, chain 34 µs, 2,150 (lead) | 13.09 / 11.13 / 10.81 | 13.96 to 14.04 / 11.38 to 11.40 / 11.83 to 11.93 | – | 13.55 to 13.66 / 11.30 to 11.34 / 11.31 to 11.45 |
| the same + LV f 0.5 + DT 2 points (lead) | 13.11 / 11.78 / 11.32 | 13.98 to 14.06 / **12.06 to 12.09 / 12.44 to 12.55** | 13.11 to 13.44 / 11.78 to 11.91 / 11.32 to 11.72 | 13.57 to 13.68 / 11.97 to 12.01 / 11.87 to 12.02 |
| S2 kg 1.5, 2,150 (lead) | 14.79 / 12.13 / 11.65 | 15.91 to 16.01 / 12.43 to 12.46 / 12.84 to 12.96 | 14.79 to 15.21 / 12.13 to 12.27 / 11.65 to 12.07 | 15.38 to 15.52 / 12.33 to 12.38 / 12.24 to 12.39 |
| S2 kg 1.5, 1,555 (lead) | 13.96 / 11.62 / 10.94 | 15.40 to 15.50 / **12.02 to 12.05** / 12.44 to 12.55 | 14.27 to 14.70 / 11.72 to 11.86 / 11.24 to 11.68 | 14.50 to 14.70 / 11.80 to 11.86 / 11.48 to 11.68 |

- With HS, DeepSeek stops being the subject that binds; Llama-2 is (its head is small, and its k and v bytes are LV's and T48's).
- K dead: the all-hypothetical row passes on all three at 2,150 without LV; the row without F passes with LV and DT. Each of
  those still rests on unmeasured parts (lane A's list); HS removes one obstacle, not the rest.
- K alive at kg 1.5: HS passes at 1,555 by 0.02 on Llama-2. That is inside the model's error; I read it as "near", not "passes".

### 3.3 How perplexity is defined for a shortlist head, and why R43 does not close HS

The gate needs a probability for every token; a shortlist computes M of them. The definition, as code in `ebony_head30.py`:

1. S = the screen's top M rows. Rows in S get the served head's exact logit.
2. Rows outside S get a declared logit. Three forms are tested, one is chosen before the gate and written into the runtime:
   - `screen`: a × screen value + b (a, b fitted on the calibration text). Learning to Screen (arXiv 1810.12406, *reported*,
     search summary only) scores perplexity exactly this way.
   - `cap`: the same, but never above the smallest exact logit inside S. A row outside S cannot outrank a row inside.
   - `flat`: one shared logit such that the rows outside S hold a fixed mass μ in total. No screen value is used.
3. The softmax runs over all n_vocab logits. The gate scores this distribution at `-ub 1`; at `-b 512` the rule is off (PD).
4. The greedy token, and any top-k or top-p sampler, reads S only. The tail exists for the gate.

So the perplexity cost has two sources, and neither is the greedy token: the target lying outside S (its loss is then the tail
value instead of the true one), and the tail's total mass shifting the normaliser. Both concern tokens the model itself ranks
below about 4,096. This is why I give a wide range: a pure sketch tail can be poor on exactly those rows.

**R43** replaced the screen of campaign 1's two-stage head by a rank-768 factor of a 1,536-wide tied embedding and kept the
low-rank logit outside the top 2,048, uncapped: screen overlap 0.46, greedy token inside the set 87 %, perplexity in the
thousands. What differs here, with numbers: (a) recall is measured on these three heads and is 0.9997 or better at M 4,096
with a basis from hidden states (the head's own singular basis gave 0.62 to 0.91, memo-17, which is R43's construction);
(b) the tail is capped or flat, so over-estimated rows outside S cannot take mass from inside, which is what produced R43's
thousands; (c) R43 ran on one model with a tied head; these are untied Q6_K heads of 32,000 to 102,400 rows.
My own memo-17 line "a low-rank screen cannot be a declared numerics lever" rested on R43 alone. I withdraw it as too strong:
it is untested with a capped tail.

**If the cost comes out between 1 and 3 %:** it competes with the column rule for the same 5 %. On DeepSeek the last three
column points cost 1.26 % for about 1.5 ms (lane A's table); HS would return 7.7 ms or more. Giving those points back to pay
for HS is then the better spend there. On Llama-2 the head saves 2 ms and the rule's rate is 2.5 ms per 1 %, so HS must
cost under about 0.8 % to be worth taking.

### 3.4 Free rows

Rows that cost no screen bytes can be added to S: the previous step's top rows, the tokens of the context, the 8,192 most
frequent calibration targets (28 MB of exact rows, too many to take whole; the first 1,024 are 3.4 MB). They raise recall at
small M and move some targets into S for the gate. E30-3 prints their effect; they are not a lever alone (3.1).

### 3.5 Generic across models

The sketch works for any head type and width; its tables are made at load or once per install from the served file and the
calibration text. The plane screen exists for K-quant heads with a high plane (Q6_K, Q5_K, Q8_0 by its top bits); a Q4_0
head has nothing to screen with (memo-01). Both are off unless an environment variable is set.

## 4. For Bonnie (review points; she has not answered)

1. **Head under the bus floor.** `bonnie_price28.py` line 133 multiplies the coupled head time by H1's 0.731 after the
   coupling, which gives DeepSeek 10.9 ms at 2,150. memo-26 section 2 gives the bus floor for the same bytes as 11.51 ms
   (344 MB at 29.9 GB/s, *device* rate) and says the head cannot go under it. If the floor is right, DeepSeek's rows at 2,150
   are about 0.6 ms (0.08 tok/s) optimistic, Yi's 0.4 ms. Small, but DeepSeek's passes are by less than that.
2. **The head beside an idle GPU.** In every lane row the GPU does nothing during the head. `q6k2` ran a 37,120-row slice
   at 23 GB/s (*device*, R84 C, throttled). DeepSeek's head as CPU rows plus two GPU dispatches of about 27,776 rows each
   would read at up to the bus sum instead of 29.9: about 7.6 to 8.5 ms with one cold join, −2.5 to −3.3 ms (*estimated*).
   It is exact in the sense of every row read, but the GPU's float dot is not the CPU's integer dot, so it is a declared
   numerics change with a possible argmax flip on near ties. It is her unpriced route; HS is worth more and does not need
   the GPU, and the two do not add (HS leaves 75 MB).
3. **LV placement (E29-5 of memo-29) is still open.**

## 5. Test list (host; lines written now; none run)

| # | test | cost | pass | kill |
|---|---|---|---|---|
| T54 | DT oracle, `ebony_t54_queue.sh` | 25 to 30 min, 2.1 GB peak | memo-29 lane B section 7 | the same |
| E30-1 | LV self-weight and lag, `ebony_lvself30.py`, Llama-2 and DeepSeek, 4 chunks, `LV5,LV10,LV20,LV50` | about 1 h, as T53 | decides the form, not LV (2.4) | – |
| E30-2 | **only if T53 does not pass:** per-head ε table fitted on train chunks from E30-1's arrays, scored on test with the same screen (needs a 20-line variant that takes a per-head ε) | 1 h + a small script | 32-step reads ≤ 0.60 at ratio ≤ 1.004 on both MHA subjects (T53's pass line) | reads > 0.80 at every table with ratio ≤ 1.010 on either: LV closed in every form |
| E30-3 | **Head screen perplexity, no runtime code.** Dump teacher-forced final states of 40 wikitext-2 test chunks with their targets (`tools/c3_head_dump.cpp` writes prompt rows with `next`), basis from train states as T10; in numpy as `tom_t10_planes.py`: exact logits, sketch r 256 and 512, plane-s; `ebony_head30.hybrid` at M 256 / 1,024 / 4,096 and tails `screen`, `cap`, `flat`; with and without the free rows; three subjects. Prints the loss ratio to the exact head, target inside S, argmax inside S | one dump run per subject (a model load each), then about 30 min of numpy per subject (1.7 GB for DeepSeek's head in float) | some (screen, M, tail) reading ≤ 25 % of the head's bytes with ratio ≤ 1.005 and argmax inside S ≥ 0.999 on all three | every form reading ≤ 50 % of the head's bytes has ratio > 1.02 on DeepSeek: HS and HP closed as budget levers |
| E30-4 | **only after E30-3 passes and the owner allows the sidecar:** HS in llama.cpp (env-gated head op: project, int8 screen, top M, stock rows on S, declared tail), per-chunk perplexity at `-ub 1` over 40 chunks then the full set, with the column rule on; `-b 512` identical to the rule alone; greedy text against stock on the prompt set | Tom, 1 to 2 days; gate hours | added cost ≤ the E30-3 value + 0.2 point and the total inside stock × 1.05 on all three | added cost per ms saved worse than the column rule's on that subject (lane A's table) |
| D30-1 | **device, a later kit, only for HP in place:** time the plane kernel on the served head against H1's head, both clocks | one cell in a kit that exists anyway; own pre-registration | ≤ 0.75 of H1's time at 2,150 | > 0.9 at 2,150 (the skipped bytes are read anyway) |

Order: T54 (queued), E30-1 beside or after T53, E30-3 as soon as a model slot is free. E30-3 is an offline screen like T10;
the lead decides whether it needs the owner's word before it runs or only before E30-4.

**For the owner (through the lead):** HS needs a per-model table of 33 / 16 / 52 MB in memory (and optionally on disk in app
storage), built by the runtime from the served file and the calibration text. Arm A′ lists two copies and says "nothing
else". This would be a third, smaller than either.

## 6. Next questions (ranked; input to the lead's plan, not a queue)

1. What does a capped or flat tail cost in perplexity at M 4,096 on these heads? (E30-3.) It decides whether DeepSeek's
   head stops binding, in both R86 branches.
2. Does the owner allow the sketch table (arm A′ plus one)? Without it only HP in place is left, and that is a device question.
3. What is self(ε), and is LV per head from the start? (E30-1.)
4. Is DeepSeek's head at 2,150 at the bus floor in lane A's model? (Section 4 item 1.)
5. Does the added loss follow token confidence? (T54.)
6. With HS in, Llama-2 binds: which of T48, LV, or two skipped attention sublayers closes its last 0.1 to 0.5 tok/s?

## 7. Not done, limits

- No model run. The perplexity cost of HS and HP, self(ε), the lag shares and T54's result are unmeasured.
- T10's recall numbers are on greedy decode states of the prompt set, not on wikitext; the gate's states are teacher-forced.
  T10's basis and its test rows share a source for part of the data (Tom's note in memo-20).
- Head times are operation counts and bus arithmetic, not timings; the plane kernel is not written. The stack rows subtract
  milliseconds outside lane A's model.
- `ebony_t54_queue.sh` was syntax-checked and its inputs exist; its cells were not executed. `ebony_lvself30.py`'s model path
  is `ebony_lazyv29.py`'s, which has itself not run on a model yet (T53 is the first run).
- Two searches, generic terms only; both results are search summaries.

## 8. Sources (searched 2026-12-23)

- Learning to Screen for Fast Softmax Inference, arXiv 1810.12406: https://arxiv.org/pdf/1810.12406 (search summary only)
- SVD-softmax, NeurIPS 2017: https://papers.NeurIPS.cc/paper_files/paper/2017/file/4e2a6330465c8ffcaa696a5a16639176-Paper.pdf (search summary only)
- CSV-Decode, arXiv 2511.21702: https://arxiv.org/html/2511.21702v1 (search summary; its bound class was tested on our heads in memo-17)
- DynaSpec, arXiv 2510.13847: https://arxiv.org/html/2510.13847v2; MicroSpec, arXiv 2605.26444: https://arxiv.org/pdf/2605.26444 (search summaries; shortlists for a draft model's head, verified by the target model, so the draft family)
- Repository: memo-17 `ebony-rest.md` section 4; memo-20 `tom-host-tests-20.md` T10 and `tom-t10-out/`; memo-26 `bonnie-b4.md`; R84 result, block C; R81 result (H1); campaign 1 `reports/03_final.md` (R29, R43); memo-26 `tom-p1.md` and `tom_p1_*.sh`; memo-28 `bonnie_price28.py`; CAMPAIGN.md (arm A′, 2026-11-27).

## 9. Addition, later the same night: E30-3 made ready, one wait rule, and what closes Llama-2

*Appended 2026-12-23 after the lead accepted sections 0 to 8. Nothing above is changed. No served model was loaded by me.*

### 9.1 E30-3, ready to queue

**Command (repository root):** `sh campaigns/03-dense15-5pct/reports/memo-30-work/ebony_e303_queue.sh`, then `touch lab/c3/e303/go`.

| item | value |
|---|---|
| files | [ebony_e303_queue.sh](ebony_e303_queue.sh), [ebony_e303_dump.cpp](ebony_e303_dump.cpp) (new dump tool), [ebony_e303.py](ebony_e303.py) (analysis), [ebony_wait.sh](ebony_wait.sh) (the wait rule) |
| why a new dump tool | `tools/c3_head_dump.cpp` is a chat tool: it takes text lines through the chat template and writes `next` only for its own prompts. It cannot be given llama-perplexity's token chunks, so its states could not be checked against llama-perplexity. The new tool (70 lines, same libllama calls for states and logits) tokenises and cuts the text exactly as `tools/perplexity` does and decodes one 512-token chunk at a time |
| build | one `c++` call against `lab/llama.cpp-c3p1` (libraries copied to `lab/c3/e303/lib`), made by the queue script under `taskpolicy -b nice -n 19` |
| dump | 48 train chunks and the first 40 test chunks per subject, plain-row path (as `-nr`), 8 threads, positions 255 to 510: the state the head reads, the tokens, and the runtime's own loss per scored position |
| scored positions | 256 to 510 of each chunk: llama-perplexity's second half, the same positions at `-b 512` and `-ub 1`. The states come from one 512-token decode; argument 5 of the tool (`n_ubatch`) set to 1 gives the one-token path at about 20 times the time. The head form itself does not depend on the batch |
| train and test | basis and frequent-token list from train chunks 1 to 40; a, b, the mass shifts, μ and the choice of the tail from train chunks 41 to 48; test is only scored |
| forms | screens `sk512`, `sk256` (the first 256 columns of the same table; T10 quantised rank 256 on its own), `plane`; M 256, 1,024, 4,096; free rows off and on: 18 forms × 3 tails |
| printed | first the form chosen on train among those reading ≤ 25 % of the head, with its test result; then every form and tail: bytes share, ratio with standard error over chunks, argmax inside S, target inside S, added loss = outside + normaliser |
| check A (stop) | the tool's running perplexity equals the subject's P1 stock log (`lab/c3/logs/p1/gb-<s>-stock-nr-b512.log`) at every chunk within 0.05 % |
| check B (stop) | the exact head in numpy gives the tool's running perplexity within 0.3 % at every chunk and 0.15 % after 40 (fp16 states and a float head against the runtime's integer dot on an 8-bit activation) |
| joint lines | `verdict` picks one form and tail for all subjects on train (lowest worst-subject ratio, ≤ 25 % of bytes, argmax inside S ≥ 0.999 on train) and prints section 5's pass and kill lines on test |
| time (*estimated* from P1's host logs) | dumps about 17 min per subject (88 chunks at 11 to 12 s), analysis 15 to 25 min: about 2 h for three |
| memory | dump: the mapped model (4 GB) and a 512-token context. Analysis: about 2.5 GB on DeepSeek (int8 codes 0.42 GB, tables 0.3 GB, per-chunk arrays); the script prints its peak RSS |
| disk | 185 MB of states per subject while it runs, deleted after its analysis; under 1 MB kept per subject |
| waits | marker `lab/c3/e303/go`; then every model step through `ebony_wait.sh` |
| result | `lab/c3/e303/e303-out.txt`, driver log `lab/c3/e303/driver.txt` |

Self-tests run (all under `taskpolicy -b nice -n 19`): `ebony_e303.py --selfcheck` (a synthetic Q6_K-coded head and states: M = V reproduces the stock head on every form and tail; the two parts sum to the added loss; one form equals `ebony_head30.hybrid`; a wrong dump stops at check A and at check B); the lock logic of `ebony_wait.sh` (second taker blocked, release, a dead owner's lock taken over). The dump tool compiles; its smoke test on Tom's tiny random model is in section 9.4.

### 9.2 One wait rule

`ebony_wait.sh` is sourced by `ebony_t54_queue.sh` (changed), `ebony_e301_queue.sh` (new, E30-1) and `ebony_e303_queue.sh`. `model_wait` returns only when no `llama-perplexity`, `c3_colskip.py` (T48), `ebony_lazyv29.py` (T53), `ebony_lvself30.py`, dump tool or E30-3 analysis runs, free memory is 40 % or more, and it holds the lock directory `lab/c3/.model-lock`; `model_done` releases it. The lock is what keeps two of these queues from starting together after waking in the same half minute. The lead's and Tom's scripts do not take the lock; they are seen through the process list.

### 9.3 With HS in, Llama-2 binds: what closes it (*estimated*; desk)

Llama-2's bill today: 1.0335 at `-b 512`, 1.0323 at `-ub 1` (*host*, P1): room 1.6 %.

| rank | lever on Llama-2 | ms saved per token, 2,150 \| 1,555 | perplexity | ms per 1 % | state |
|---|---|---|---|---|---|
| 1 | two skipped attention sublayers (E3) | 1.7 at 34 µs joins, 2.2 at measured joins | × 0.9992 alone (*host*, T15) | not limited by the budget | with the rule in one run: unmeasured (T52) |
| 2 | DT, 2 points | 1.4 \| 1.5 | none by construction | – | T54 decides; P 0.3 |
| 3 | LV at f 0.5 | 3.5 \| 3.2 (lead's rows) | assumed +0.5 % | about 6 to 7 | T53, E30-1; both inputs unmeasured |
| 4 | T48, the rule on k or v alone | about 2.5 | ≤ 0.5 point if it passes | ≥ 5 on a pass | queued; on v it overlaps LV |
| 5 | HS on Llama-2's head | 2.0 \| 3.0 | unknown (E30-3) | beats the rule under +0.8 % \| +1.2 % | – |
| 6 | more column points | 0.5 per point | 4.9 points per 1 % | 2.5 | lane A's table |
| 7 | points moved between tensors | 0 | – | 0 | closed (memo-08 T3, T-C) |

**Cheapest combination per case** (rows of `lead-mid29-out.txt`, K1 20.8 GB/s, 34 µs chain; ms taken off the token time; ratios multiplied, which is an assumption; h = HS's own ratio on that subject):

| case | combination | tok/s | perplexity bill against 1.05 |
|---|---|---|---|
| K alive, kg 1.5, 2,150 (base 14.79 / 12.13 / 11.65) | HS on DeepSeek only | 14.79 / 12.13 / 12.8 to 13.0 | 1.0390 / 1.0335 / 1.0386 × h_D: needs h_D ≤ 1.011; with three column points given back (1.0259, +1.5 ms, still about 12.6) h_D ≤ 1.0235 |
| K alive, kg 1.5, 1,555 (13.96 / 11.62 / 10.94) | HS on both MHA subjects + two skipped sublayers on Llama-2 | 13.96 / about 12.3 / 12.4 to 12.5 | 1.0390 / 1.0335 × 0.9992 × h_L = 1.0327 h_L (h_L ≤ 1.0168) / 1.0386 h_D (h_D ≤ 1.011) |
| the same, without HS on Llama-2 | HS on DeepSeek + LV f 0.5 on Llama-2 | 13.96 / 12.22 / 12.4 to 12.5 | 1.0390 / 1.0335 × LV (LV ≤ 1.016) / 1.0386 h_D |
| K dead, dense GPU rows, 2,150 (13.09 / 11.13 / 10.81) | HS + LV f 0.5 on both, + two sublayers and DT on Llama-2 | 13.09 / about 12.3 / about 12.3 | Yi 1.0390; Llama-2 1.0335 × 1.005 × 0.9992 × h_L = 1.0379 h_L (h_L ≤ 1.0117); DeepSeek 1.0386 × 1.005 × h_D (h_D ≤ 1.0059), or with three points back 1.0259 × 1.005 × h_D (h_D ≤ 1.0184) at about 12.2 |
| K dead, 1,555 (12.40 / 10.70 / 10.20) | all four on Llama-2 (HS, LV, DT, two sublayers) | 12.40 / 11.9 / 12.0 to 12.2 | **Llama-2 misses by about 0.6 ms.** It needs one more unmeasured part: lane A's unmasked GPU rows (T49) or F |

- At 2,150 with K alive, HS alone is enough and only DeepSeek needs it. Everywhere else Llama-2 decides, and the cheapest closer is the pair "two skipped sublayers + HS" because neither needs LV's unknown f.
- Every pass above is by 0.1 to 0.5 tok/s on the binding subject: inside the model's error. I read the table as "which parts are needed", not as predictions.
- Unmeasured inputs in these rows: h on each subject (E30-3), LV's f and cost (T53, E30-1), E3 with the rule (T52), DT (T54), and all of lane A's hypotheticals in the base rows.

### 9.4 Smoke test of the whole E30-3 path on Tom's tiny random model (*host*; not a served model)

`lab/c3/lane/tiny.gguf` (Tom's `tom_lane_tiny.py`: 259-token byte vocabulary, width 256, F16 head) with its own text `lab/c3/lane/text.txt`, 2 threads, background priority:
- dump tool, 6 chunks: running perplexity 406.3784, 398.8617, 424.4365, 431.6199, 431.7671, 433.8991; `llama-perplexity -nr` of the P1 build on the same file prints the same six values. **Check A: 0.00003 %.**
- analysis (the non-Q6_K path: float head, no plane screen): **check B: 0.0063 % at worst, 0.0013 % at the end** (433.8933 against 433.8991); the table prints; a form whose S holds the whole vocabulary gives ratio 1.0000 with both parts 0.
- Not covered by this: the Q6_K decode path on a real head (covered only by the synthetic self-test and by Tom's `q6k`, which T10 checked against gguf-py), and the time and memory figures, which are estimates.
- Found and fixed by it: the tool's token buffer was too small for a vocabulary that gives more tokens than characters (now retried at the size the tokenizer asks for); the bytes share of a non-Q6_K head counted elements instead of bytes.

### 9.5 Lead review, 2026-12-23 21:55

- **The wait rule does not close every gap.** `ebony_wait.sh` starts a queue as soon as no model process is running, and the b1s gates, T53 and T48 have a gap of a second or more between their own runs without taking the lock. A queue started beside them could slip in. So the queues are not started by hand: [lead_chain30.sh](lead_chain30.sh) runs them strictly one after another (T53, E30-3, T48, T54, E30-1) and opens nothing after 08:00.
- **The forms with free rows on are slightly optimistic.** Their "previous step's 256 best exact rows" are taken from the exact logits of the whole vocabulary; a runtime knows exact logits only for the rows it computed. Forms with free rows off (`:0`) do not have this problem. If a `:1` form is chosen, read the `:0` form of the same screen and M beside it before pricing.
