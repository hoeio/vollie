# memo-30 lane A (Bonnie): LV's real price, the real clock, and the R86 decision table

- **Date / author:** 2026-12-23 (night), bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-23. Ebony has not read this. Not committed. No verdict here.
- **Labels:** *device* (quoted, or read here from the probe reports), *host* (quoted), *estimated* (arithmetic). **Every tok/s and ms priced here is
  *estimated*.** No model was loaded, nothing was built, nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **No web search:** nothing is said about upstream llama.cpp or about models beyond the repository's own rounds.
- **Files (this folder):** `bonnie_lv30.py` → `bonnie-lv30-out.txt` (questions 1, 2); `bonnie_clock30.py` → `bonnie-clock30-out.txt` (question 3);
  `bonnie_r86_table.py` → `bonnie-r86-table-out.txt` (grid) and `bonnie-r86-table-example.txt` (one made-up input, to show the form).
  All load memo-28's `bonnie_price28.py` unchanged. Self-tests reproduce memo-28's 10.23 / 9.03 / 8.90, the six rows of memo-28 section 3, the
  lead's 14.79 / 12.13 / 11.65, and lane B's patched numbers (12.35 / 11.82 at f 1; 12.22 / 11.42 at f 0.5, 1,555).
- **How they were run:** `taskpolicy -b nice -n 19 python3 -I -B <script>`, one at a time (lead's instruction during the round).

## 1. Answer

1. **E29-5: the +0.07 to +0.27 is an artefact.** Three faults in the patch, none in memo-28's model (section 2). With them removed, taking
   `attn_v` out of the join with no skipping costs **−0.7 to −1.6 tok/s** on the MHA subjects. No exact placement of v gains anything: a joint
   search over which bytes of q, k, v go to the GPU gives +0.00 to +0.01 at 2,150.
2. **LV on its true schedule loses on every lane row without F, at every f from 0.3 to 1.0** (section 3). Centre row (S2 kg 1.5, K1 20.8, chain
   34 µs), Llama-2 / DeepSeek at 2,150: base 12.13 / 11.65; f 0.5 gives 11.31 / 10.94 (11.47 / 11.10 with a new launch-ahead pad); f 0.3 gives
   11.53 / 11.14 (11.76 / 11.35). With F it breaks even near f 0.45 and gains +0.2 at f 0.3. On the CPU-only path lane B's rows stand
   (+0.2 at f 0.5).
3. **The lead's middle table (memo-29 section 2) is wrong in its LV columns.** No row gains from LV; the sentence "with LV the centre value 1.5
   is enough" does not hold. Corrected table in section 3.3. The DT column is unchanged.
4. **The real clock: a 32-token lane decode never meets 1,555, and it does meet a capped GPU** (section 4). In the three sessions with a lane-like
   load the 1,785 step came at 22.8 to 28.1 s; a PD prefill of 10 to 19 s plus 2.0 to 3.6 s of decode ends before it. But in two of the three
   the GPU maximum fell to 676 MHz with the 2,150 cap. Mean over the three paths against the one-state 2,150 price: −0.0 to −0.2 on dense GPU
   rows, **−0.3 to −0.8 on S2 rows without F**.
5. **P(12 on all three), judgement: about 0.005** (the lead had 0.02). LV's share is gone, and the one paper row that passes at 2,150
   (S2 kg 1.3, 15.60 / 12.60 / 12.06) is 15.25 / 12.14 / **11.80** over the paths.
6. **Decision table:** `bonnie_r86_table.py` takes the measured K, Z, P, J numbers and prints verdicts, the best stack, three triples and the
   next step. Of the 81 canonical outcomes two reach 12 at 2,150 (K, P, J pass; Z pass or between) and none over the device paths (section 5).

## 2. Question 1: E29-5

Lane B's patch (`ebony_price29.py`) removes v from `tensors()` and adds `f × v ÷ ca` to the attention time in `layer()`. In memo-28's model
attention hides in the CPU's wait at the end of the q‖k‖v join (KS). So the patch:

1. **charges v at the CPU's alone rate (25.4 GB/s) while placing it beside a running GPU kernel**, where the CPU's dense rate is 18.2 GB/s
   (2,150, *estimated* from R76's bus sum);
2. **reads v before the scores exist.** The scores need this token's k, half of which is still on the GPU;
3. **lets the GPU take rows of q** (7.5 of 9.4 MB on Llama-2, centre row) to lengthen that wait. KS needs all of q on the CPU before it can score.

| stack, Llama-2 / DeepSeek, 2,150 \| 1,555 | base | patch, f 1 | best exact placement (2-D search) | v on the CPU inside the join | v after the softmax, f 1 |
|---|---|---|---|---|---|
| AS + KS, measured parts | 9.03 / 8.90 \| 8.74 / 8.48 | 9.11 / 8.97 \| 8.80 / 8.53 | 9.03 / 8.90 \| 8.74 / 8.48 | 8.90 / 8.79 \| 8.54 / 8.34 | 8.19 / 8.14 \| 7.84 / 7.70 |
| dense GPU rows, K1 20.8, chain 34 µs | 11.13 / 10.81 \| 10.70 / 10.20 | 11.16 / 10.83 \| 10.67 / 10.19 | 11.13 / 10.81 \| 10.70 / 10.20 | 10.72 / 10.49 \| 10.14 / 9.77 | 10.06 / 9.86 \| 9.55 / 9.22 |
| S2 kg 1.5, K1 20.8, chain 34 µs | 12.13 / 11.65 \| 11.62 / 10.94 | 12.35 / 11.82 \| 11.58 / 10.97 | 12.13 / 11.65 \| 11.63 / 10.94 | 11.64 / 11.28 \| 10.96 / 10.45 | 10.78 / 10.47 \| 10.19 / 9.75 |
| S2 kg 1.3, K1 20.8, chain 34 µs | 12.60 / 12.06 \| 12.05 / 11.31 | 12.84 / 12.33 \| 12.01 / 11.34 | 12.60 / 12.06 \| 12.06 / 11.31 | 12.08 / 11.67 \| 11.36 / 10.79 | 11.10 / 10.77 \| 10.48 / 10.01 |
| S2 kg 1.5, K1 25.0, F, rebalanced | 12.68 / 12.16 \| 12.15 / 11.34 | 12.91 / 12.33 \| 12.23 / 11.48 | 12.69 / 12.16 \| 12.15 / 11.34 | 12.61 / 12.12 \| 11.82 / 11.18 | 11.97 / 11.52 \| 11.25 / 10.67 |

All eight stacks are in `bonnie-lv30-out.txt` section 1. memo-28's own table needs no correction; memo-29's LV prices do (lane B's table in her
section 2, and the lead's section 2).

## 3. Question 2: LV's true schedule

### 3.1 Where v sits

- **Order in a layer:** q‖k join (GPU: k; CPU: all of q, then scores against the stored keys, in the GPU's shadow) → join ends → own term,
  softmax → asked set known → **read the asked heads of `attn_v` (CPU alone, GPU idle)** → weighted sum → `o` launch.
- **Against KS:** the shadow KS used was the GPU's time on k and v. With v gone the GPU has k only (0.39 ms per layer at 24.5 GB/s against 0.65),
  so about 0.10 ms per layer of attention is no longer hidden: 3.3 ms per token on Llama-2 before v is read at all.
- **The read:** a full `attn_v` is 9.44 MB per layer; alone 0.371 ms (0.386 at 1,555), inside the join at GPU + CPU 0.221 ms. So LV reads at one
  engine's rate what the base reads at two. Bytes alone break even at f 0.6.
- **Against the `o` launch:** with launched joins the launch is cold when attention left plus the read exceeds 0.15 ms (R76, *device*): a
  read of about 5 to 13 heads or more, by how much attention is left. With the padded chain the pad cannot cover a read it did not know, so the `o` kernel misses: + 34 µs (206 µs past
  the cold gap) + 121 µs enqueue-to-start (R76, *device*; memo-28 lane C's miss term). The search then often takes the GPU off `o`.
  With F nothing changes (a waiting kernel does not care).
- **Two variants priced:** "ahead" (new, unbuilt): after the softmax the lead knows the head count, so it enqueues `[pad(h)][o]` before the
  read; + 64 µs and what of the 155 µs start a short read does not cover. "Shadow": read on a superset during the join, beside the GPU, at
  18.2 GB/s; it is worse than reading after the softmax in every row.

### 3.2 f 0.3 to 1.0 with the spread

Per (layer, step) a share of the 32 heads is asked, mean f. Spread: even, beta-binomial (a + b = 2, the centre) or all-or-none. Positions
computed per head read: (1 + f) ÷ 2f (half of the skipped values are computed later, sharing a read; judgement). Yi is unchanged (13.09 to 15.84).

| stack, Llama-2 / DeepSeek, 2,150 \| 1,555 | base | f 1.0 | f 0.7 | f 0.5 | f 0.3 | f 0.3, ahead |
|---|---|---|---|---|---|---|
| AS + KS, measured parts | 9.03 / 8.90 \| 8.74 / 8.48 | 8.19 / 8.14 \| 7.84 / 7.70 | 8.40 / 8.35 \| 8.00 / 7.84 | 8.58 / 8.50 \| 8.13 / 7.96 | 8.82 / 8.72 \| 8.30 / 8.11 | same |
| dense GPU rows, K1 20.8, chain 34 µs | 11.13 / 10.81 \| 10.70 / 10.20 | 10.06 / 9.86 \| 9.55 / 9.22 | 10.33 / 10.11 \| 9.76 / 9.41 | 10.52 / 10.28 \| 9.91 / 9.54 | 10.72 / 10.45 \| 10.07 / 9.68 | 10.82 / 10.56 \| 10.16 / 9.77 |
| S2 kg 1.5, K1 16.6, chain 34 µs | 11.52 / 11.11 \| 11.06 / 10.46 | 9.98 / 9.74 \| 9.47 / 9.12 | 10.25 / 9.98 \| 9.68 / 9.30 | 10.43 / 10.15 \| 9.83 / 9.43 | 10.62 / 10.32 \| 9.98 / 9.56 | 11.06 / 10.73 \| 10.38 / 9.92 |
| S2 kg 1.5, K1 20.8, chain 34 µs | 12.13 / 11.65 \| 11.62 / 10.94 | 10.78 / 10.47 \| 10.19 / 9.75 | 11.09 / 10.75 \| 10.43 / 9.96 | 11.31 / 10.94 \| 10.61 / 10.11 | 11.53 / 11.14 \| 10.78 / 10.26 | 11.76 / 11.35 \| 10.99 / 10.45 |
| S2 kg 1.3, K1 20.8, chain 34 µs | 12.60 / 12.06 \| 12.05 / 11.31 | 11.10 / 10.77 \| 10.48 / 10.01 | 11.44 / 11.06 \| 10.74 / 10.23 | 11.67 / 11.27 \| 10.92 / 10.39 | 11.91 / 11.48 \| 11.11 / 10.55 | 12.20 / 11.75 \| 11.38 / 10.79 |
| S2 kg 1.5, K1 25.0, F | 12.68 / 12.16 \| 12.15 / 11.34 | 11.97 / 11.52 \| 11.25 / 10.67 | 12.35 / 11.86 \| 11.55 / 10.93 | 12.62 / 12.10 \| 11.76 / 11.11 | **12.91 / 12.34** \| 11.97 / 11.29 | same |

- **ms per token against the base, 2,150, Llama-2 / DeepSeek:** centre row −10.4 / −9.6 (f 1), −7.7 / −7.2 (0.7), −6.0 / −5.5 (0.5),
  −4.3 / −3.9 (0.3); with "ahead" −8.9, −6.4, −4.8, −2.6 on Llama-2; with F −4.7, −2.1, −0.3, **+1.4**.
- **What the uneven f costs:** little. On the relaunch schedule the three spreads agree within 0.05 tok/s, because any read misses the pad.
  With "ahead", all-or-none is the best case (+0.1 to +0.2 over even at f 0.3 to 0.5): a long read hides the launch, a short one does not.
  Steps that ask for nothing cost nothing; steps that ask for many heads cost one read each. Bytes are linear in f; only the `o` launch is not.
- **The larger unknown is positions per read.** Centre row, f 0.3, Llama-2: 11.87 at one position per read, 11.53 at 2.17, 11.21 at 3.33.
  At one position per read and "ahead" LV reaches 12.04 against the base's 12.13, so it does not pass the base inside f ≥ 0.3 even then.
  T53's output has both numbers (`reads` and `pairs`); their ratio is this input.
- **At 1,555 LV loses more** (the read's arithmetic and the unhidden attention both scale with the clock): centre row f 0.5, −1.0 / −0.8 tok/s.

### 3.3 The lead's middle table, corrected (2,150; LV after the softmax, relaunch; "ahead" in brackets)

| stack | base | LV f 0.7 | LV f 0.5 | LV f 0.5 + DT 2 points | DT 2 points alone |
|---|---|---|---|---|---|
| dense GPU rows | 13.09 / 11.13 / 10.81 | 13.09 / 10.33 / 10.11 | 13.09 / 10.52 / 10.28 | 13.11 / 10.72 / 10.41 | 13.11 / 11.33 / 10.91 |
| S2 kg 1.67 | 14.26 / 11.80 / 11.32 | 14.26 / 10.84 / 10.50 | 14.26 / 11.05 / 10.68 | 14.60 / 11.29 / 10.90 | 14.60 / 12.06 / 11.51 |
| S2 kg 1.5, K1 16.6 | 14.01 / 11.52 / 11.11 | 14.01 / 10.25 / 9.98 | 14.01 / 10.43 / 10.15 | 14.32 / 10.64 / 10.33 | 14.32 / 11.75 / 11.27 |
| S2 kg 1.5 | 14.79 / 12.13 / 11.65 | 14.79 / 11.09 / 10.75 (11.25 / 10.91) | 14.79 / 11.31 / 10.94 (11.47 / 11.10) | 15.10 / 11.52 / 11.13 (11.67 / 11.28) | 15.10 / 12.36 / 11.81 |
| S2 kg 1.3 | 15.60 / 12.60 / 12.06 | 15.60 / 11.44 / 11.06 (11.65 / 11.27) | 15.60 / 11.67 / 11.27 (11.89 / 11.48) | 15.91 / 11.89 / 11.46 (12.09 / 11.66) | 15.91 / 12.83 / 12.22 |

The 1,555 columns are in `bonnie-lv30-out.txt` section 3. **DT alone is now the better column in every row.**

### 3.4 What this means for the tests (input to the lead; the lines are the lead's)

- T53's pass line (32-step reads ≤ 0.60) was set on lane B's prices. On a lane without F no f in 0.3 to 1.0 gains. T53's numbers still matter
  for the CPU-only path, for F, and for `pairs ÷ reads`.
- T48 (v under the column rule) keeps v inside the join, at both engines' rate, with no launch effect. It is now the only priced route to
  those bytes on a lane: about 0.11 GB and 2.5 ms per token (memo-29 lane A section 4, *estimated*).

## 4. Question 3: the clock path

### 4.1 Device evidence (`bonnie-clock30-out.txt` section 1)

| session | load | gate | A78 cap 2,150 | 1,785 | 1,555 | GPU max 676 |
|---|---|---|---|---|---|---|
| R76 x4sh | GPU rows beside four CPU threads, continuous | passed | 14.0 s | 24.0 s | not seen (1,420 at 34.0 s) | 34.0 s |
| R84 block A | GPU cells, one 10 s cell beside four K1 threads | passed, 0.647 | inside 15.8 to 19.1 s | 28.1 s | not inside 61 s | with the 2,150 cap |
| R85 block A (scored run) | the same | timed out, 0.69 | inside 5.9 to 15.9 s | 22.8 s | 39.6 s | with the 2,150 cap |
| R84, R85 block C, first side cell (3 runs) | `q6k2` beside four CPU threads, 10 s | 0.644 to 0.674 | not inside 10 s | – | – | inside 10 s in 3 of 3 |
| R85 descriptive run, block A | – | timed out, 0.745 | starts at 1,555 with GPU 608 | | | |
| R80, R81 | CPU only, prefill 19.7 / 28.2 / 21.6 s | passed | – | – | decode starts there (0.83 to 1.00 of tokens) | no GPU load |

Seconds in the R84 and R85 rows are cell time summed from the reports (61.5 of 74.0 s and 64.6 of 77.5 s of the block), so true times are
up to 20 % later. R83's clock pass (8 of 8) is not evidence for a lane: its load was the broken strip kernel and the A78 samples read 710 MHz
(idle) in most seconds.

**Answer to "how many tokens at 2,150 before the cap falls": all 32, in all three sessions, for every stack priced here.** The decode starts
9.6 to 18.7 s after the gate and lasts 2.0 to 3.6 s; the next step came at 22.8 s at the earliest. The 1,555 state belongs to a CPU prefill
or to a phone that starts warm, not to a lane run from the gate. What the one-state price misses is the other direction: faster stacks decode
partly before the first cap (uncapped, or R76's slow stretch), and in R84 and R85 the 2,150 cap arrived with the GPU at 676 MHz.

### 4.2 Prices over the paths (PD prefill with the rule on, placement fixed at the 2,150 design)

| stack | one state: 2,150 \| 1,555 | R76 path | R85 path | R84 path | mean of the three | GPU 676 held | warm start (1,555, GPU 608) |
|---|---|---|---|---|---|---|---|
| AS + KS, measured parts | 10.23 / 9.03 / 8.90 \| 9.83 / 8.74 / 8.48 | 10.23 / 9.03 / 8.90 | 10.18 / 8.95 / 8.87 | 10.23 / 8.95 / 8.94 | 10.21 / 8.98 / 8.90 | 10.18 / 8.95 / 8.87 | 9.22 / 8.21 / 8.05 |
| dense GPU rows, K1 20.8, chain 34 µs | 13.09 / 11.13 / 10.81 \| 12.40 / 10.70 / 10.20 | 12.87 / 11.13 / 10.76 | 12.60 / 10.71 / 10.57 | 13.21 / 11.41 / 10.90 | 12.89 / 11.08 / 10.74 | 12.60 / 10.71 / 10.57 | 11.44 / 10.05 / 9.45 |
| S2 kg 1.5, K1 20.8, chain 68 µs | 13.87 / 11.50 / 11.10 \| 13.14 / 11.04 / 10.46 | 13.58 / 11.50 / 10.94 | 12.00 / 10.24 / 9.95 | 14.18 / 11.72 / 11.26 | 13.26 / 11.15 / 10.72 | 12.00 / 10.24 / 9.95 | 10.71 / 9.29 / 8.86 |
| S2 kg 1.5, K1 20.8, chain 34 µs | 14.79 / 12.13 / 11.65 \| 13.96 / 11.62 / 10.94 | 14.68 / 12.07 / 11.55 | 13.07 / 10.73 / 10.54 | 15.15 / 12.37 / 11.83 | 14.30 / 11.72 / 11.30 | 12.69 / 10.73 / 10.38 | 11.25 / 9.69 / 9.21 |
| S2 kg 1.3, K1 20.8, chain 34 µs | 15.60 / 12.60 / 12.06 \| 14.68 / 12.05 / 11.31 | 15.61 / 12.52 / 12.05 | 14.39 / 11.16 / 11.17 | 15.75 / 12.73 / 12.18 | 15.25 / 12.14 / **11.80** | 13.43 / 11.16 / 10.78 | 11.90 / 10.09 / 9.55 |
| S2 kg 1.5, K1 25.0, F | 15.84 / 12.68 / 12.16 \| 14.86 / 12.15 / 11.34 | 16.20 / 12.53 / 12.26 | 15.39 / 11.35 / 11.56 | 16.36 / 13.13 / 12.50 | 15.98 / 12.34 / 12.10 | 13.76 / 11.35 / 10.94 | 12.15 / 10.22 / 9.74 |

- **The GPU's cap is the hazard, not the A78's.** S2 at kg above 1.07 is bound by GPU arithmetic, so 676 ÷ 840 takes a fifth of its rate:
  the centre row at 2,150 with the GPU at 676 (12.69 / 10.73 / 10.38) is below the same row at 1,555 with the GPU at 840. Dense GPU rows are
  bound by the bus and lose 0.2 to 0.5.
- **Sensitivities, centre row:** prefill with the rule off (keep 1.0) lasts 15.0 to 21.0 s instead of 10.5 to 13.7; on R85's path Llama-2 then
  runs 10 of 32 tokens at 1,785 (10.65). A placement designed uncapped: −0.2 to −0.3 on R76's path, +0.1 on R84's. 128 tokens: 15.05 / 12.38 /
  11.87 on R76's path (more tokens after the slow stretch), 13.07 / 10.92 / 10.66 on R85's.
- **P(12 on all three).** A pass needs K at kg 1.3 or better, Z, P and J, the lane runtime, the budget, **and** a session whose GPU stays at
  840 through the decode (one of the three clearly, R84's only because the decode ended before the cap). Judgement: about 0.005.

## 5. Question 4: the R86 decision table

`bonnie_r86_table.py` (doc string = usage). With no arguments: self-test, then the grid. With the measured numbers:

```
taskpolicy -b nice -n 19 python3 -I -B bonnie_r86_table.py --kg-s2 <kg> --kg-m <kg> --z <k1zm/K1> --p-k1 <cpu_gbs> --p-gpu <gpu_gbs> \
    [--p-k1zm <cpu_gbs>] [--p-s2 <gpu_gbs>,<cpu_gbs>] --j 0:<miss>,30:<miss>,60:<miss>,100:<miss> --after-pad <us> [--j-void] [--z-id-fail] [--lv <f>]
```

| input | from the report | goes into the model as |
|---|---|---|
| K | kg of S2 and of M at keep 0.6, median of the two shapes (leave out a void kernel) | `s2_kg`, or `m_kg`, when ≤ 1.67; else dense rows. The form with the highest slowest-subject tok/s at 2,150 |
| Z | k1zm ÷ K1, touched GB/s; identity | k1zm is used unless Z kills or identity fails |
| P | row beside K1: `cpu_gbs`, `gpu_gbs`; row beside k1zm: `cpu_gbs` | `k1r` = the measured CPU rate (K1's × Z when k1zm beside the row is missing); `gbus` = `gpu_gbs`; bus sum = max(45.2, the pair's sum) |
| J | misses per margin, `after_pad_us_p50` | µs per join = 34.3 ÷ 4 + 13.3 + (margin + after_pad) × 0.5 + miss × 155.7, cheapest margin; J kill or void → launched joins (R76) |

Verdicts use the draft's lines as written (section 2 of the draft). Output: verdicts, each allowed stack with 2,150 | 1,555 | mean of the three
device paths, the best one, and the next step. `bonnie-r86-table-example.txt` shows one made-up input (not a prediction).

**Grid of canonical outcomes** (full 81 rows in `bonnie-r86-table-out.txt`; values: K pass kg 1.30, between 1.50; Z 1.25, 1.15, 1.00; P K1 16.6,
14.0, 11.0 beside GPU 24.5; J 34 µs, 68 µs, launched):

| K | Z | P | J | best stack | 2,150 | 1,555 | device paths | next step |
|---|---|---|---|---|---|---|---|---|
| pass | pass | pass | pass | S2 1.30, k1zm 20.8, chain 34 | 15.60 / 12.60 / 12.06 | 14.68 / 12.05 / 11.31 | 15.25 / 12.14 / 11.80 | build the lane; 12 only cool with the GPU at 840 |
| pass | between | pass | pass | S2 1.30, k1zm 19.1, chain 34 | 15.50 / 12.51 / 12.01 | 14.61 / 12.00 / 11.24 | 15.17 / 12.10 / 11.75 | the same |
| pass | kill | pass | pass | S2 1.30, K1 16.6, chain 34 | 14.87 / 12.03 / 11.57 | 14.07 / 11.53 / 10.86 | 14.39 / 11.64 / 11.27 | build the lane; DeepSeek below 12 |
| pass | pass | pass | between | S2 1.30, k1zm 20.8, chain 68 | 14.58 / 11.93 / 11.48 | 13.77 / 11.43 / 10.79 | 13.96 / 11.53 / 11.12 | build the lane; below 12 on two |
| pass | pass | pass | kill | S2 1.30, k1zm 20.8, launched | 12.46 / 10.47 / 10.20 | 11.86 / 10.08 / 9.65 | 12.06 / 10.06 / 9.93 | lane with launched joins, A1, FF priced |
| pass | pass | between | pass | S2 1.30, k1zm 17.5, chain 34 | 15.09 / 12.21 / 11.68 | 14.26 / 11.69 / 11.00 | 14.66 / 11.83 / 11.42 | build the lane; DeepSeek below 12 |
| between | pass | pass | pass | S2 1.50, k1zm 20.8, chain 34 | 14.79 / 12.13 / 11.65 | 13.96 / 11.62 / 10.94 | 14.30 / 11.72 / 11.30 | build the lane; T48 and DT are the margin |
| between | pass | pass | between | S2 1.50, k1zm 20.8, chain 68 | 13.87 / 11.50 / 11.10 | 13.14 / 11.04 / 10.46 | 13.26 / 11.15 / 10.72 | the same; below 12 on two |
| between | kill | pass | pass | S2 1.50, K1 16.6, chain 34 | 14.01 / 11.52 / 11.11 | 13.29 / 11.06 / 10.46 | 13.44 / 11.14 / 10.78 | the same |
| between | pass | pass | kill | S2 1.50, k1zm 20.8, launched | 11.97 / 10.14 / 9.88 | 11.42 / 9.78 / 9.37 | 11.67 / 9.70 / 9.66 | launched joins, A1, FF |
| kill | pass | pass | pass | dense rows, k1zm 20.8, chain 34 | 13.09 / 11.13 / 10.81 | 12.40 / 10.70 / 10.20 | 12.89 / 11.08 / 10.74 | GPU stays dense; say 12 is not priced; T49 if the owner continues |
| kill | pass | pass | between | dense rows, k1zm 20.8, chain 68 | 12.36 / 10.60 / 10.34 | 11.75 / 10.21 / 9.78 | 12.22 / 10.51 / 10.28 | the same |
| kill | kill | pass | pass | dense rows, K1 16.6, chain 34 | 12.25 / 10.47 / 10.25 | 11.68 / 10.09 / 9.70 | 12.26 / 10.47 / 10.26 | the same |
| kill | pass | pass | kill | dense rows, k1zm 20.8, launched | 10.94 / 9.55 / 9.39 | 10.46 / 9.23 / 8.93 | 10.91 / 9.39 / 9.36 | the same; FF (T50, T51) is the insurance |
| kill | kill | pass | kill | dense rows, K1 16.6, launched | 10.23 / 9.03 / 8.90 | 9.83 / 8.74 / 8.48 | 10.21 / 8.98 / 8.90 | memo-28's measured-parts row |
| any | any | kill | any | K1 11.0 beside the GPU | −1.0 to −1.8 against the P pass row | | | re-price with the measured pair; move rows to the GPU |

Reading the grid:

- **12 at 2,150 needs K, P and J to pass together** (Z may be between: the model caps the CPU beside the GPU at its bus share, 19.5 GB/s,
  so k1zm above that buys nothing). **No outcome reaches 12 on all three over the device paths.**
- **Each block's worth, from the all-pass row:** J pass → between −1.0 / −0.7 / −0.6, → kill −3.1 / −2.1 / −1.9; K pass → between
  −0.8 / −0.5 / −0.4, → kill −2.5 / −1.5 / −1.25; P pass → between −0.5 / −0.4 / −0.4; Z pass → kill −0.7 / −0.6 / −0.5.
- A measured value between the canonical ones is priced by the script, not read off this table.

## 6. Least certain inputs

1. **The GPU's clock during a decode.** Two of three sessions show 676 MHz arriving with the first CPU cap, one shows 840 for 34 s; the loads
   differ (R84 and R85 are GPU-heavy probe cells). No lane decode exists. Held at 676 it takes 1.3 to 2.2 tok/s from the S2 rows.
2. **The padded chain's behaviour around a gap it did not plan** (LV's read; also any attention left after the wait). The miss cost is
   memo-28 lane C's term, never measured; R86 block J measures fixed gaps only.
3. **Positions per head read under LV**, and with it the whole of section 3.2's centre; T53's `pairs ÷ reads` replaces it.
4. The model keeps attention's hiding rule as memo-28 wrote it (0.15 ms cold gap from one sweep, R76).

## 7. Next questions (ranked; input to the lead, not a queue)

1. Does the GPU maximum hold 840 MHz through a 13 s lane prefill and a 3 s decode from the gate? R86's part 1 records `gpu_max_mhz` per
   cell: read it by seconds of load before any S2 price is believed.
2. T48 on v: with LV off the lane, it is the only priced cut of the k, v bytes that keeps both engines reading.
3. Can a lane keep the shadow and still skip value rows, for example by the GPU computing v only for a fixed, calibrated set of heads
   (a static cousin of LV)? E-T32 killed constant heads on Yi and DeepSeek, so this needs a per-pair argument first.
4. Should T53's pass line be re-read for the paths where LV still pays (CPU only; F)? That is the lead's call.
5. If J passes: does the chain survive the variable gap before `o` that KS itself leaves (own term and softmax), without LV?
