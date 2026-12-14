# memo-24 (Bonnie): bytes and data layout on top of B16. What else can be skipped, shared or dropped from the piece list

- **Date / author:** 2026-12-14, bonnie (`claude-fable-5-2`). Own lens this round: bytes per committed token and data layout,
  on B16's structure. Ebony has not read this. Not committed. No verdict here; the lead decides.
- **Owner, 2026-12-14:** "ebony와 bonnie에게 새로운 방법을 고안하게 하십시오." Goal unchanged: 12 tok/s on each of Yi-1.5-6B-Chat /
  Llama-2-7b-chat / DeepSeek-LLM-7B-chat (83.33 ms per metric token). Draft family set aside; DD refused.
- **Labels:** *device* (phone, quoted), *host* (the owner's Apple M4 Pro; relative only), *published*, *estimated*
  (arithmetic). **Every tok/s and every ms priced here is *estimated*; every probability is judgement. Nothing ran on the
  phone; nothing was built; no perplexity was run.** Triples are Yi / Llama-2 / DeepSeek; tok/s at 2,150 MHz unless said.
- **Work files here:** `bonnie_price24.py` (output `bonnie-price24-out.txt`; loads memo-23's `bonnie_price23.py` unchanged and
  asserts its C2b row 15.82 / 12.29 / 12.19; under a second), `bonnie_shift24.py` (output `bonnie-shift24-out.txt`; reads
  existing dumps only). **The second script took 2 min 17 s of one core, not seconds** (a per-row Python loop); the laptop's
  other jobs were not touched.

## 1. Answer

1. **No new byte mechanism gives Llama-2 and DeepSeek real margin.** I priced nine ideas. Two simplify C2b's piece list
   without losing speed, one moves a term that is larger than C2b's margin, one is a small insurance, one is open on a
   conflict between a published number and ours, and the rest close. P(12 on all three in a claim round) stays about
   **0.01 to 0.02** (judgement).
2. **Why: on C2b the lane is no longer bound by bytes alone.** In the model the GPU has 26.2 GB/s of arithmetic against a
   24.5 GB/s bus share (7 % of slack at any CPU clock); the CPU has 27.5 against 19.5 at 2,150 and 19.4 against 19.5 at
   the cap (`bonnie-price24-out.txt` block 0). So a lever that cuts bytes but not the weights multiplied (sharing a read,
   re-coding, bit planes) saturates: bytes × 0.9 is worth +0.84 tok/s on Llama-2 at 2,150 and +0.38 at the cap; bytes × 0.8
   is worth +0.44 at the cap. A lever must drop the weight from the arithmetic too, which is what a column skip does and
   what almost nothing else does.
3. **C2b's margin is smaller than two terms nobody has priced on the lane.**

   | C2b + E6 strips at 2,150, ms per metric token | Yi | Llama-2 | DeepSeek |
   |---|---|---|---|
   | pass (graph) | 58.1 | 71.4 | 72.9 |
   | unused last graph ÷ 32 | 1.82 | 2.23 | 2.28 |
   | spread (*device* R81, CPU path, carried over) | 1.44 | 4.33 | 3.39 |
   | token-1 excess, half of the CPU path's (*device* R81; the half is memo-19's judgement) | 1.80 | 3.35 | 3.50 |
   | margin to 83.33 | 20.1 | **2.0** | **1.3** |

   With the token-1 excess at × 0 / × 0.5 / × 1.0, C2b is 16.29 / **12.82 / 12.74**, 15.82 / 12.29 / 12.19,
   15.39 / **11.81 / 11.69**. The excess decides the sign of the margin.
4. **T30's first cells (raw, *host*, `-ub 1`, 40 chunks; not scored by me, `-b 512` and DeepSeek not run yet):** Yi 42 %
   8.0093 (stock 7.7165, × 1.0379); Llama-2 40 % 7.7433 (stock 7.4034, × 1.0459; the pass line is × 1.045, the budget
   × 1.05); Llama-2 35 % 7.5791 (× 1.0237). **At 35 % skipped on Llama-2, C2b is 15.82 / 11.81 / 12.19.** So Llama-2 needs
   about 4 ms more than C2b has, from something that spends no budget.
5. **What I would hand to Tom** (section 7): PD (the prefill run as decode passes), KS (k and v in attention's shadow),
   and the statistic that settles the mean shift. Stack Z5 = C2 + KS + PD: **16.22 / 12.78 / 12.70** if the token-1 excess
   goes; 16.22 / 12.26 / 12.70 with Llama-2 at 35 %; 14.89 / 11.33 / 11.79 with both kernels also at the bad end. It has two
   device-unrun pieces fewer than C2b (no GPU attention kernel, no GPU key and value store) and one kernel fewer (no batched
   strip kernel).

## 2. The live ideas

### 2.1 PD: the prefill is run as decode passes (one position per pass, the decode's own kernels)

- **Mechanism.** The runtime splits the prompt batch into single-position graphs on the lane, without the head for the
  non-final positions. The app is unchanged.
- **What it removes.** (a) C2b's ninth piece, the batched strip kernel: the rule then has one kernel path, the `-ub 1`
  one. (b) The served file's rows from the resident set during the prefill: the lane reads its shards only. (c) Probably
  the token-1 excess. On the CPU path the first decode graph pays 124 to 176 ms (Llama-2) and 68 to 81 ms (DeepSeek) over
  the median with 17,000 to 20,000 and 6,000 to 17,000 major faults and almost no storage read: the prefill's keys and
  values were pushed to zram and come back at token 1 (*device*, R80, R81; `memo-17-work/tom-r81-stall.md`). Runs that kept
  the cells in RAM had 25 to 994 major faults at token 1 and a token 1 of 181 to 293 ms (*device*, the K1 runs without a
  stall). In PD every layer's keys and values are read again about every 70 ms, so they stay in use without a lock.
- **Price.** Token-1 excess × 0.5 → 0: **−1.8 / −3.35 / −3.5 ms** (C2b 16.29 / 12.82 / 12.74). The prefill itself becomes
  188 / 188 / 156 positions × 53.0 / 68.9 / 64.7 ms = **10.0 / 12.9 / 10.1 s** on the lane, against 19.7 / 28.2 / 21.6 s
  today (*device*, CPU) and 7.1 / 9.9 / 7.6 s for memo-19's batched CPU prefill (*estimated*). The decode then starts 10 to
  13 s into lane power, which is the 2,150 column (R76: caps at 14, 24, 34 s, *device*); at width 1 the lane loses 0.05
  tok/s between cool and 2,150.
- **Numerics.** None of its own: `-ub 1` is already a gated setting. The `-b 512` gate stays a host requirement.
- **Deciding unknown:** whether the token-1 excess exists on the lane at all (the lane holds 2 to 4 GB of shards and GPU
  buffers; nobody has run a lane decode), and whether keys and values that are read every pass stay out of zram. Device
  only (D9). P(excess at most a quarter of the CPU path's, with PD) 0.6.
- **Cheap check now (T41, desk):** read the decode path at the base commit: can a runtime knob split the prompt into
  single-position graphs with the app's `n_batch` untouched, and is the head skipped where no logits are asked for.
  Pass: both yes. Kill: the head runs at every position (then PD costs 0.5 to 1.5 s more and stays valid).

### 2.2 KS: k and v in attention's shadow (replaces B1's GPU attention)

- **Mechanism.** In the `q‖k‖v` group the split is by function instead of by rows. The CPU computes all of `q` on strips,
  then runs attention over the cached keys and values of earlier positions. Beside it the GPU computes this position's `k`
  and `v` rows. After the join the CPU adds the position's own term and finishes the softmax. The own term is the last
  term of the sum already.
- **Why it helps the piece list.** (a) It gives B1's attention gain without a GPU attention kernel and without a per-head
  key and value store on the GPU, both unrun on the Adreno 660. (b) On the two MHA subjects `k` and `v` are dense, so the
  GPU runs them on the upstream row kernel that was measured on this phone (R74 to R76); the GPU strip kernel is then not
  needed for a third of the attention block's bytes, and the CPU needs no dense `k`, `v` path. (c) The GPU does not idle
  through attention, which is what made the `o` launch cold (memo-20 section 4.1).
- **Price** (the model's `attn_lane` term on the row split; block 3):

  | | cool | 2,150 | cap |
  |---|---|---|---|
  | C2 + E6 strips (memo-23) | 15.19 / 11.88 / 11.85 | 15.11 / 11.76 / 11.76 | 14.17 / 11.07 / 11.15 |
  | **C2 + KS (Z1)** | 15.73 / 12.30 / 12.18 | **15.76 / 12.25 / 12.16** | 15.01 / 11.71 / 11.67 |
  | C2b + E6 strips (memo-23) | 15.80 / 12.34 / 12.22 | 15.82 / 12.29 / 12.19 | 15.07 / 11.75 / 11.71 |
  | without F: C1 + E6; + KS, `o` cold; + KS, `o` warm | 12.91 / 10.44 / 10.50 | 12.81 / 10.32 / 10.40; 13.27 / 10.70 / 10.71; 14.36 / 11.39 / 11.36 | 12.13 / 9.78 / 9.92 |

  KS is worth −2.7 / −3.4 / −2.8 ms on C2. It does not add to C2b: both use the same idle time. Without F it does not
  reach 12 on Llama-2 or DeepSeek in any row.
- **Not new in every part.** "Attention with the current token's own term last" was a variant in Tom's T16 run of B7's
  schedule (memo-20), on the row split, where it warmed `o` only in part. New here: the split of the group by function, so
  that all heads can be attended while the GPU works, and the reuse of the dense row kernel for `k`, `v`.
- **Numerics.** Declared, small: the softmax is formed in two parts (rescaled when the own score arrives). On Yi (four KV
  heads) `k` and `v` are a fifth of the group, so the shadow is short; Yi does not need it.
- **Deciding unknown:** the GPU's idle time before `o` under this schedule on the phone (end-to-seen 111 µs plus the own
  term), and with it the `o` launch state when F is absent. Host screens it (T38); the launch state is D10.

### 2.3 MS: mean-shifted skip (open: a published number and ours disagree)

- **Mechanism.** Keep column j iff |x_j − µ_j| ≥ t, with µ a per-column mean from calibration. The kept columns multiply
  x_j − µ_j, and b = W µ comes from a sidecar (4.4 MB per model, *estimated*). No kernel change, no bytes per token. In
  the perplexity tool it is one line: a sub-threshold element is set to µ_j instead of 0.
- **Why I looked.** Neighbouring tokens' inputs have a cosine of 0.45 to 0.70 at the `q‖k‖v` input, 0.40 to 0.46 at the
  `gate‖up` input, 0.62 to 0.67 at the `o` input and 0.28 to 0.29 at the `down` input (*host*, medians over layers, memo-20
  `fwd20-*.json`). memo-20 closed the delta against the previous token; a delta doubles the noise, so that closure does not
  cover a fixed reference.
- **Our number (*host*, `bonnie-shift24-out.txt`):** the last layer's `q‖k‖v` input and the head's input, rebuilt from
  existing dumps of the 32-prompt chat set (5,543 to 6,763 positions per subject), thresholds from the even prompts, scored
  on the odd ones, at TEAL's 40 % level.

  | reply positions | Yi | Llama-2 | DeepSeek |
  |---|---|---|---|
  | share of the input energy in the fixed mean, `q‖k‖v` input / head input | 0.41 / 0.20 | 0.11 / 0.03 | 0.11 / 0.17 |
  | share of that mean held by 1 % of the columns | 0.95 / 0.89 | 0.26 / 0.20 | 0.47 / 0.58 |
  | kept share at equal dropped energy, TEAL → shift, `q‖k‖v` input | 0.602 → 0.598 | 0.602 → 0.591 | 0.606 → 0.597 |
  | the same, head input | 0.614 → 0.611 | 0.600 → 0.598 | 0.605 → 0.593 |

  The shift moves the kept share by 0.3 to 1.2 points here (2.8 on DeepSeek's head input over all positions). On Yi the
  mean is large but sits in about 40 columns; on Llama-2 the mean is small, so the neighbour cosine there is context, not a
  fixed offset.
- **The published number.** S-PTS (a static shift, arXiv 2509.22166v4, Table 12, read through a summarising fetch):
  Llama2-7B-chat at 8:16 activation sparsity, wikitext-2 perplexity 8.12 → **6.93** (dense 6.94); no change on
  Llama3.1-8B (10.32 → 10.31) or Gemma3-4B; Qwen2.5-7B worse (8.61 → 8.84). The summary could not say whether the offset
  is per channel or one scalar. Llama-2-7b-chat is our subject.
- **Reading.** Our two inputs are 2 of about 130, both at the top of the stack, on chat text. The published gain on Llama-2
  may sit at the `o` or `down` inputs, which I could not rebuild from dumps. Not closed, not supported.
- **Price if it held:** each 0.05 of kept share is about +0.5 tok/s on Llama-2 and DeepSeek (memo-23's 0.54 scenario).
- **Deciding unknown:** the kept share at equal dropped energy on all four inputs over all layers (T36, minutes on a free
  laptop, no build). P(at least 0.04 on both MHA subjects) 0.15.

### 2.4 S1 and the in-kernel test: two notes on the GPU strip kernel

- **S1, scale late.** T32's kernel multiplies every weight by its block scale in half precision, as the row kernel does,
  to prove identity. In strips a row's 32 columns share one scale, so the kernel can sum (q − 8) · x per strip in float32
  and multiply once per row and strip. By my count on Tom's table that removes about 2 of 7.1 arithmetic operations per
  touched weight (kg × 0.8, *estimated*; not compiled). It is a new summation order (lane numerics, declared).
  **Price: 0 at the centre** (the GPU is bus-bound at kg 1.15). It is insurance against D6: if the Adreno's kg is 1.5, C2b
  is 15.32 / 11.92 / 11.85 and S1 gives the centre back; at 2.0 it recovers +0.46 / +0.40 at 2,150 and +0.86 / +0.87 at
  the cap.
- **The in-kernel test is a missing piece of C2 and C2b.** B7 and B1 let the GPU start `down` on the neurons it produced
  itself. Under the column rule the kept list of that input does not exist on the CPU side without a read-back, which is
  the join those levers remove. The kernel must test |x_c| ≥ t_c itself. The branch is the same for every lane of a wave.
  Cost about 3 operations per work item and skipped column, +3 % at keep 0.6 (*estimated*). With F a CPU-built list is
  affordable (4.7 µs per join); without F the test is needed. memo-23 section 3.4 does not list it. T39 counts both.

### 2.5 HR: hot rows exact, cold rows from a sketch (the head)

- **Mechanism.** A fixed set of head rows (the tokens that carry nearly all next-token mass on calibration text) is read
  exactly; the other rows get their logit from a rank-512 int8 sketch of the head (memo-20's N7 object, used here as a
  value, not as a guess with a redo).
- **Price** (hot share 0.40 / 0.50 / 0.30, sketch 0.5 / 0.2 / 0.9 ms): **−2.7 / −1.2 / −5.0 ms**, C2b 16.52 / 12.47 /
  **12.98**. It is the only item here that is large on DeepSeek (102,400 rows, head 8.2 ms).
- **Costs.** It changes numerics and the column rule has spent the budget: about 0.4 point is left on Llama-2 at 40 % and
  about 1.2 on Yi on today's `-ub 1` cells. My guess for its cost is +0.3 to +1 % (not measured). And the gate cannot see
  its main risk: Yi and DeepSeek are bilingual, the cold rows are mostly tokens that wikitext never asks for, so Chinese
  text would pay what the gate does not measure (Ebony's memo-23 section 3.3 names this class). The owner should read that
  before any test.
- **History, so it is not overstated:** a certified exact sub-vocabulary is closed (memo-17: bounds leave 97 to 100 % of
  rows); a one-bit screen cost Llama-2 +0.046 in log-probability (memo-12 r13). HR is neither: no bound, no screen.
- **Deciding unknown:** the loss in log-probability of the true token. It can be computed from existing dumps (T40).

## 3. Closed this round (one line each, so that they are not proposed again)

| # | idea | closed by | number |
|---|---|---|---|
| X1 | **P1, precision by column:** small inputs read their column's top two bit planes only, large ones all four (the served nibbles re-laid in planes; my open question 5 of memo-11-bytes) | price on this lane | at TEAL-40's dropped energy (Gaussian inputs; top-2-plane error 5 % of a column's energy, *host*, memo-20): skip 0.27, 2-bit 0.60, full 0.13, nibble bytes 0.43 against 0.60, but 0.78 weight-multiplies against 0.60. Both engines: 15.14 / **11.78 / 11.82** (below C2b). CPU shard only: +0.25 / +0.30 at 2,150, −0.58 / −0.51 at the cap. With S1 on the GPU: +0.59 / +0.73 at 2,150, −0.27 / −0.19 at the cap. A deeper plain skip of the same byte size is worth more. *Published* relative: GRINQH (arXiv 2606.23419, abstract only) does this with its own weight format and a custom GPU kernel |
| X2 | **Hold rule:** a column is re-read only when its input has moved by t from the value last used; y is carried from token to token | *host*, today | kept share at equal dropped energy 0.602 to 0.629 against TEAL's 0.600 to 0.614: it loses in five of six cells and wins by 0.3 point on DeepSeek's head input (1.6 over all positions). At the `o` input the delta does beat magnitude (27 / 32 / 30 layers, kept 0.23 to 0.27 against 0.30 to 0.32 at 5 %, *host*, memo-20), but `o` is 8 % of the body: under 0.6 ms |
| X3 | **Mask predictability, hot-first column order, shared reads between neighbouring tokens** | *host*, memo-05 T5 and X2 | 70 to 99 % of columns are kept on 40 to 80 % of tokens, no hot core (h 0.002 / 0.005), the 32-token union is 0.98 to 1.00 (Mistral, Qwen2.5). A fixed order leaves no cold region; at one position per pass nothing reads the mask early |
| X4 | **Deferred exact k, v:** sparse now, the dropped part added in a batch every B tokens | arithmetic, rule | the same multiplies as dense (only the read is shared), on engines with 0 to 7 % of arithmetic slack; and a rule that depends on a key's age needs a new attention operation for the `-b 512` gate |
| X5 | **Two-dimensional skip:** `gate` rows by `up`'s output on top of the column rule | layout arithmetic | one cache line is 8 rows × 16 columns in any tiling; scattered row and column masks free no line. As an allocation it prices at +0.10 tok/s at equal kept share (block 2) and repeats memo-08's T3 and E-T25 |
| X6 | **AS, asymmetric lane:** the GPU keeps dense rows on masked inputs, only the CPU reads strips (no GPU strip kernel, no D6) | price | with F 12.31 / 10.50 / 10.59; with KS 12.64 / 10.80 / 10.84. A first build step, not a route |
| X7 | **Column rule on the head** | price | 20 % skipped: −1.0 / −0.5 / −1.5 ms; 40 %: −1.9 / −1.0 / −3.0 ms, for a logit noise I put at +0.5 % and +3 % of perplexity (noise model, not measured) |
| X8 | **Strip scales** beyond E6's index; whole strips | arithmetic | scales are 2.75 of 21.95 nibbles per strip at keep 0.6; a strip with no kept column has probability 0.4^32 |
| – | weight-norm score for the threshold | already killed | E-T31 on `down`: +0.03 to +0.13 point on the full set (*host*, memo-15) |

**I withdraw T31 of memo-23 as written.** memo-08's T3 ran per-group levels and closed them: best cell +0.017 of skipped
share on Llama-2 against a +0.03 line. One cell family was not in that grid: `k` and `v` at 10 or 20 % with the other
inputs one step back. At equal bytes it is a trade, not a gain (40 %, k and v dense: 0.669 of the body; 35 % with k and v
at 20 %: 0.676), so it only matters if `k` and `v` are cheaper than the rest. The ceiling of any `k`, `v` rule is
15.82 / 13.24 / 13.06; at a kept share of 0.80 it is 15.82 / 12.79 / 12.65.

## 4. What generalised and what did not

- Generalised (all three): the arithmetic balance of the lane; the token-1 and spread terms being larger than the margin
  on the two MHA subjects; the hold rule losing on the body input; KS's price class on the two MHA subjects.
- Did not: the fixed mean (Yi 0.41 of the energy in 40 columns, Llama-2 0.03 to 0.11); KS (little on Yi's four KV heads);
  HR (five times larger on DeepSeek than on Llama-2); the T30 cells so far (Yi inside the line, Llama-2 at 40 % above it).

## 5. C2b's piece list after this round

| piece (memo-23 section 3.4) | now |
|---|---|
| lane inside the decode graph | unchanged |
| strip kernels on both engines | unchanged; GPU side not needed for `k`, `v` on the MHA subjects under KS; S1 as the fallback form |
| re-laid shards | unchanged |
| B4 (Q6_K head on the 660) | unchanged |
| B1's GPU attention, GPU key and value store | **replaced by KS** (a CPU-side attention change, host-testable) |
| a fast F | unchanged; still required: no row passes 12 on Llama-2 or DeepSeek without it |
| E6's index on strip scales | unchanged |
| frontier on the frozen files | T30 running; Llama-2 at 40 % is above the pass line at `-ub 1` |
| batched strip kernel for the prefill | **removed by PD** |
| (not listed) the in-kernel threshold test | **added**; needed without F |

## 6. Ranked table

| # | idea | price at 2,150 on C2b + E6 strips (15.82 / 12.29 / 12.19) | the unknown that decides it | cheap check: pass / kill | P |
|---|---|---|---|---|---|
| 1 | **PD** prefill as decode passes | −1.8 / −3.35 / −3.5 ms if the token-1 excess goes: 16.29 / 12.82 / 12.74. Removes one kernel | the token-1 excess on the lane | T41 (desk). D9 on the first lane decode: kill if the excess stays above half of R81's | 0.6 |
| 2 | **KS** k, v in attention's shadow | on C2: −2.7 / −3.4 / −2.8 ms = C2b's speed (15.76 / 12.25 / 12.16) with two device-unrun pieces fewer | GPU idle before `o` | T38: pass ≥ 2.5 ms on both MHA subjects; kill < 1.5 | 0.5 |
| 3 | **MS** mean-shifted skip | +0.5 tok/s per 0.05 of kept share; ours 0.003 to 0.012 on two inputs, *published* large on Llama-2 | kept share at equal dropped energy on all inputs | T36: pass ≥ 0.04 on both MHA subjects; kill < 0.02 | 0.15 |
| 4 | **HR** hot rows exact, cold rows sketched | −2.7 / −1.2 / −5.0 ms (DeepSeek 12.98) | log-probability lost; an owner reading on bilingual text | T40: pass ≤ 0.003 nat; kill > 0.01 | 0.2 |
| 5 | **S1** scale-late GPU strip kernel | 0 at the centre; gives back +0.37 / +0.34 if kg is 1.5 | operations per touched weight | T39: pass ≤ 0.90 of the row kernel; kill > 1.0 | 0.6 |
| 6 | in-kernel threshold test | a piece, not a gain: about +3 % of GPU arithmetic | its cost on a wave | T39: pass ≤ +5 %; kill > +15 % | 0.7 |
| – | X1 to X8 | section 3 | – | – | closed |

## 7. Test list (host, for Tom; numbers continue memo-23's T35; pass and kill lines written now)

| # | test | decides | cost | pass | kill |
|---|---|---|---|---|---|
| T41 | **PD, desk.** Read the decode path at the base commit and the app's batch call: a runtime knob that splits the prompt into single-position lane graphs; whether the head runs at positions without logits | PD exists as a runtime-only change | an hour, no build | both yes | the split needs an app change |
| T38 | **KS.** (a) No build: T16's discrete-event script with the split by function (`q` on the CPU, `k‖v` on the GPU's row kernel, attention over earlier positions beside it, own term after the join), R76's distributions; one position per pass. (b) An env knob for the two-part softmax in the CPU attention loop; per-chunk perplexity at `-ub 1`, `-ub 32`, `-b 512` with `-fa on -ctk q8_0 -ctv q8_0` | KS's ms; `o` warm or cold; its numerics | half a day; (b) needs laptop minutes | (a) ≥ 2.5 ms per token on Llama-2 and DeepSeek against C2's schedule, and GPU idle before `o` ≤ 0.1 ms in 90 % of layers. (b) every chunk within 0.02 % of stock, greedy text identical on the prompt set | (a) < 1.5 ms on either. (b) any chunk beyond 0.1 % |
| T36 | **MS statistic.** memo-20's `bonnie_fwd20.py` forward unchanged, plus `bonnie_shift24.py`'s `thr_rule` and `solve`: per input (a, z, f, h) and layer, the kept share at equal dropped energy, TEAL against shift; µ and thresholds from fit windows of wikitext-2 train, scored on held-out windows; three subjects | whether MS is worth a perplexity cell | three numpy forwards (as memo-20), a free laptop | body-weighted kept share falls by ≥ 0.04 on Llama-2 and on DeepSeek | < 0.02 on either → MS closed |
| T37 | **MS at the gate** (only after T36 passes): `c3_colskip.py` with a mean table (sub-threshold elements set to µ_j); cells at the level T36 predicts for equal energy; k, v dense on the MHA subjects; `-ub 1` 40 chunks, then `-b 512` full set | MS's bytes | T30's cost again | ≤ same-build stock × 1.045 at both settings with ≥ 0.04 more skipped than T30's passing cell | above × 1.05, or under 0.02 more skipped |
| T39 | **GPU strip kernel variants** in Tom's T32 harness and counter: (i) scale late; (ii) the threshold test inside the kernel instead of a kept list. Identity against a scalar reference in each kernel's own order | S1; the missing piece | half a day | (i) ≤ 0.90 operations per touched weight against the row kernel; (ii) ≤ +5 % over the list form at keep 0.6 | (i) > 1.0; (ii) > +15 % |
| T40 | **HR from existing dumps**, no model run: the two-tier head on `lab/c3/head/m21/<m>/set-nosys.a16`; hot set from the training dumps' next tokens; hot shares 0.3 and 0.5, sketch rank 256 and 512; mean log-probability of the next token and argmax agreement against the exact head. Only after the owner's reading (section 9) | HR's cost before any gate run | minutes per subject (the head dequantised once) | loss ≤ 0.003 nat and agreement ≥ 0.998 on all three at a hot share ≤ 0.5 (0.3 on DeepSeek) | loss > 0.01 nat on any |

T30 continues as written. T31 is withdrawn (section 3). T33 (K1 in ggml's pool) and T34 (the slow bursts, up to 2 ms of
the 4.33 ms spread on Llama-2) of memo-23 stand; T34 needs no build and now matters more, since the spread is twice the
margin.

## 8. Try list (device candidates; none is proposed for a kit; each needs the owner's exception and a pre-registration)

| # | cell | what a pre-registration would test | kill |
|---|---|---|---|
| D9 | first lane decode with a model, PD on and off | token-1 ms and major faults at token 1 against the run's median; spread per token | with PD, token-1 excess above half of R81's base (62 to 88 ms on Llama-2) |
| D10 | model-free, in D6's probe: KS's schedule at lane shapes (GPU row kernel on `k‖v`-sized rows beside CPU strips and a key-and-value-sized read), F off | share of `o` launches that are cold; end-to-seen | cold share above 0.10 |
| D6 + | D6 with S1's kernel and the in-kernel test as two more variants | kg of each | as D6 |

## 9. Owner decisions this would need

1. **MS's bias table** is a calibration-derived sidecar that enters the numerics (the class of LS's matrices, allowed
   2026-12-14). Confirm before T37; T36 needs nothing.
2. **HR.** A fixed hot set makes the head approximate on tokens the gate text never asks for. Is that inside the budget's
   intent on two bilingual subjects? Without a yes, HR is closed and T40 is not run.
3. **PD** lengthens the prefill against a batched lane prefill (10.0 / 12.9 / 10.1 s against about 7 to 10 s,
   *estimated*; today 19.7 / 28.2 / 21.6 s, *device*). No rule is touched; recorded so that it is not a surprise.

## 10. Next questions (ranked; input to the lead, not a queue)

1. What is the token-1 excess and the spread on the lane? They are 7.7 / 6.9 ms on the MHA subjects against a margin of
   2.0 / 1.3 ms, and both come from CPU-path runs. D9; T34 for the spread, no build.
2. Where does Llama-2's frontier sit on the frozen file at both settings (T30's remaining cells)? At 35 % C2b is 11.81.
3. Does the fixed mean buy 0.04 of kept share on any input (T36)? The published Llama-2 number says yes, our two inputs
   say no.
4. Does KS keep the GPU busy through attention on the phone (T38, D10)? It decides whether B1's GPU attention is needed.
5. kg on the Adreno 660 (D6), now with S1 as the fallback form.
6. Is F buildable at full rate? Every row at 12 on the MHA subjects still needs it; nothing here replaces it.
7. For Ebony: is `k`, `v` at 10 to 20 % cheaper than the same bytes elsewhere, and is S-PTS's offset a scalar per token
   or a vector per channel (I could not tell from the summary)?

## 11. Sources (2026-12-14)

- "Motivating Next-Gen Accelerators with Flexible (N:M) Activation Sparsity via Benchmarking Lightweight Post-Training
  Sparsification Approaches", arXiv 2509.22166 (v4, 2026-04-24; abstract page fetched; Table 12 through a summarising fetch
  of the HTML, not read by me): <https://arxiv.org/abs/2509.22166>, <https://arxiv.org/html/2509.22166v4>
- GRINQH, "Graded Input-based Quantization Hierarchy for Efficient LLM Generation", arXiv 2606.23419 (2026-06-22; abstract
  page only; no numbers there): <https://arxiv.org/abs/2606.23419>
- TEAL, arXiv 2408.14690 (abstract page only today; the rule as recorded in memo-01 and memo-02):
  <https://arxiv.org/abs/2408.14690>
- llama.cpp OpenCL backend (search summary only, not opened: upstream lists flash-attention decode kernels for f16, q8_0
  and q4_0 caches in a recent change, later than our base; older A6xx phone drivers are named as likely unsupported):
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md>
- Repository: memo-23-work (`bonnie.md`, `ebony.md`, `tom-t30-t32.md`, `t30-logs/`); memo-20 (`fwd20-*.json`,
  `tom-host-tests-20.md` T16); memo-19-work `bonnie_base19.py`; memo-17 (`tom-r81-stall.md`, `memo-17-rest.md`); memo-15-work
  `tom-host-tests.md` (E-T31); memo-11-bytes section 9; memo-08-work `tom-k1.md` (T3); memo-05-work `tom-host.md` (T5);
  `tools/c3_colskip.py`, `tools/c3_head_dump.cpp`; dumps `lab/c3/head/m21/<m>/set-nosys.{l16,a16,arows}`.

**Not done:** no device run, no build, no kernel, no perplexity run, no new dump. Every price is the memo-19 to memo-23
model with its constants (joins, B7, F fitted at width 2 on one matrix size); KS is priced with the model's `attn_lane`
term, not with a schedule of its own. P1's tiers assume Gaussian inputs and count a full column at 1.4. S1's × 0.8 is a
count by eye on T32's table. The shift statistic covers two inputs at the top of the stack on chat text, with one
threshold per input; dropped energy is a proxy for perplexity, not a measurement of it. The published S-PTS table and the
GRINQH abstract were not read in full. HR's perplexity cost is a guess. The T30 values quoted are partial and unscored.
Ebony has not reviewed this.
