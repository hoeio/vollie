# Memo 21: the largest bottleneck is weight touches per committed token; methods that raise tokens per pass (joint round 21)

- **Date / authors:** 2026-12-10. Written by bonnie (`claude-fable-5-2`) from `memo-21-work/bonnie-pricing.md` (the decomposition,
  B11 to B15, the stacks) and `memo-21-work/ebony-inventions.md` (ebony, `claude-fable-5-2`: step 1, host prototypes V1 to V3,
  the new V4, her review C1 to C8 of Bonnie's pricing). Ebony reviewed Bonnie's pricing file; Bonnie answers her here (§4).
  **Ebony has not read this memo.** Not committed. No verdict here; the lead decides.
  *Note 2026-12-10 (Annie): committed in 47ee104; the 'Not committed' line above was true when written.*
- **Owner, 2026-12-10:** research that invents and develops new methods to remove the current largest bottleneck. Base: the
  whole SoC (CPU + Adreno 660 lane) with width-2 lookahead; below-goal results are wanted per model; allowances of 2026-12-10
  (re-laid in-memory copies, sidecars, identity = reproducible given the logged shard design, the +5 % budget at `-b 512` and
  `-ub 1`, one-pass streaming lag). Goal 12 tok/s on each of Yi / Llama-2 / DeepSeek = 83.33 ms per metric token.
- **Labels:** *device* (phone, quoted from R72 to R81), *host* (the owner's Apple M4 Pro; relative only), *source*, *published*,
  *estimated* (arithmetic). **Every tok/s, every ms and every share in this memo is *estimated*; every probability is
  judgement. Nothing ran on the phone; nothing was built.** Triples are Yi / Llama-2 / DeepSeek.
- **Scripts** (`memo-21-work/`, `python3 -I -B`): `bonnie_price21.py` (output `bonnie-price21-out.txt`) loads memo-20's
  `joint20.py` unchanged and adds no new model, only rows; `ebony_bn21.py`, `ebony_fuse21.py` (output `ebony-fuse21-out.txt`),
  `ebony_static21.py`, `ebony_kd21.py`, `ebony_ptr21.py` (logs in `logs/`). Tom's T10, T11 and T16 outputs in `memo-20-work/` were read and not touched; he has not reported them, and
  where one is used it is marked "Tom, unreported".

## 1. Answer

1. **The single largest bottleneck is the body's weight touches per committed token: every body byte crosses the memory bus
   once per pass, and a pass commits only 1.31 / 1.40 / 1.43 tokens.** On the best exact stack (X1s) at 2,150 MHz it is
   51.0 / 55.5 / 51.2 ms of 86.7 / 94.3 / 92.9 ms per token (55 to 59 %); no other term is above 12 %. On the scored prompt it
   is 65.6 of 109.5 ms on Llama-2. Both researchers reached this separately from the same model (§2).
2. **It has three factors and only one has reach.** bus ms per token = B ÷ (S × tau). The bus sum S is at 88 % of nominal
   (−1.2 to −1.5 ms left). The bytes B are fenced by the perplexity budget (G2 is −2 ms over E6 on X1s and −4 on the centre; about −8 ms for
   everything open together, and Yi's budget holds one item); and the engines are arithmetic-limited one step behind the bus, so a byte cut
   pays about 60 % of its share. **Tokens per pass, tau, divides bytes and arithmetic alike: +0.10 of acceptance is −5.7 /
   −5.5 / −5.4 ms per token.** So this round's methods are all on tau.
3. **Four methods, in order of evidence** (tok/s on X1s at 2,150; X1s alone is 11.54 / 10.61 / 10.77):

   | method | what is known | tok/s with it, 2,150 |
   |---|---|---|
   | **V1 copy-or-head proposer** (Ebony's measurement today; Bonnie's r24 "rule T", B11): the copy candidate when the context's suffix matches 2 or more tokens earlier, else the head | **measured on the host dumps, exact, free**: tokens per pass 1.306 / 1.402 / 1.426 → 1.359 / 1.450 / 1.472 on the set; 1.391 / 1.185 / 1.333 → 1.524 / 1.333 / 1.391 on the scored prompt (*host*). memo-19 and memo-20 priced the head alone | **11.97 / 10.93 / 11.07**; scored prompt 12.23 / 9.13 / 10.14 → 13.30 / 10.15 / 10.53 |
   | **B13 more rows for the head by teacher forcing** (Bonnie; memo-10 T12, never run) | slopes +0.02 / +0.04 of top-1 per doubling of rows (*host*, memo-09; Ebony's 100,000-pair point today fits: +0.049 on Llama-2); nothing run at 4 × or 16 × | on V1, at half the slope: 12.30 / 11.45 / 11.47; slope held for four doublings: 12.62 / 11.97 / 11.86 |
   | **B12 a draft layer with attention** (Bonnie; memo-19's B6 with numbers) | *published* (EAGLE): first-token acceptance 0.73 to 0.81 on LLaMA2-Chat 7B at temperature 0, 0.24 B weights; a Llama-2-chat-7B checkpoint is public; our heads: 0.349 / 0.449 / 0.457. Sidecar 133 MB, +5 to +8 ms per pass. Nothing run here | at 0.65 on all three: **13.49 / 11.64 / 11.63**; at 0.73: **14.08 / 12.13 / 12.12**; at 0.55: 12.74 / 11.02 / 11.01 |
   | **V4 the model's own last layer as the draft layer** (Ebony, new, unbuilt) | no number; her P 0.25 for +0.05 of top-1 at equal data. Sidecar 36 MB, +5 ms per pass; breaks even at +0.06 to +0.07 | on V1 at +0.15: 12.60 / 11.46 / 11.59; at +0.25: 13.36 / 12.08 / 12.21 |

4. **Routes to 12 at 2,150 without the persistent kernel F now exist on paper; the one that spends no budget hangs on one
   number:** the acceptance of a draft layer on our states. 12 on Llama-2 and DeepSeek at 2,150 needs **0.71** on X1s (no budget spent) or **0.62 to
   0.63** on X3es (G2 + E3 inside the budget) (§5). The published value for an EAGLE layer on Llama-2-chat is 0.73 to 0.81 on
   fp16 states and the authors' benchmarks. No value exists for Q4_0 states, for Yi or DeepSeek, or for the scored prompt.
5. **Closed this round** (§6): by Ebony's host runs, a richer training target for the head (V2), a head that is told the copy
   candidate (V3), a static store of the model's own replies (V1b), a third column on long matches (V1c) and a tree of the two
   candidates; by Bonnie's arithmetic, progressive bit planes on `gate‖up` (B14) and UD on the lane at width 2 (B15). Read
   together: **no target or input trick moves a one-state head at equal data; past about 1.36 / 1.45 / 1.47 tokens per pass
   the guesser needs attention over the history, or many more rows.**
6. **Judgement.** P(12 on all three in a claim round): Bonnie **0.01** (0.005 to 0.015), up from memo-20's 0.005, because
   routes without F are now priced (X1s + a draft layer at 0.71; X3es + V1 + B13 at half the slope: 12.84 / 12.00 / 11.98);
   each still stands on everything X1s needs (all unbuilt) plus an unmeasured guesser. Ebony gave no figure this round.
   P(at least 10 on all three): Bonnie about 0.08 (memo-20: 0.06). Llama-2 on the scored prompt stays the weak cell: 10.15
   tok/s with V1 at 2,150, and no draft-layer number exists for it.
7. **Nothing here meets the owner's condition for a device round.** The test list (§8) has six host items; T18 costs minutes
   (V1 on Tom's retrained head), T19 and T20 an afternoon (one new dump, then the public Llama-2 layer on our states).

## 2. Where a metric token goes (step 1)

Steady state, width 2, ms per metric token (pass term ÷ tokens per pass, plus what lies outside the graph). Tokens per pass:
the prompt set's 1.306 / 1.402 / 1.426 (*host*, T3). Full table with the cool columns: `memo-21-work/bonnie-pricing.md` §1.

| term | centre base, 2,150 | **X1s, cool** | **X1s, 2,150 (T7's usual state)** | X1s, 2,150, scored prompt (1.391 / 1.185 / 1.333) |
|---|---|---|---|---|
| **bus: every body byte once at the bus sum 45.2 GB/s (E6's × 0.965 taken off on X1s)** | 52.8 / 57.5 / 53.0 | **51.0 / 55.5 / 51.2** | **51.0 / 55.5 / 51.2** | 47.8 / 65.6 / 54.7 |
| CPU bus share lost in the clock state | 1.7 / 1.9 / 1.7 | 0 | 1.7 / 1.8 / 1.7 | 1.6 / 2.2 / 1.8 |
| CPU arithmetic and coupling | 4.2 / 4.5 / 4.1 | 4.1 / 4.4 / 4.0 | 4.4 / 4.8 / 4.3 | 4.2 / 5.6 / 4.6 |
| joins, launches, slack | 18.7 / 17.3 / 15.9 | 8.0 / 7.5 / 7.0 | 8.2 / 7.6 / 6.9 | 7.7 / 9.0 / 7.4 |
| head | 11.1 / 5.1 / 16.2 | 4.4 / 1.8 / 6.8 | 4.1 / 2.0 / 6.6 | 3.8 / 2.4 / 7.0 |
| attention | 6.9 / 8.1 / 6.5 | 5.1 / 6.0 / 4.8 | 5.9 / 6.9 / 5.5 | 5.5 / 8.2 / 5.9 |
| other operations | 4.1 / 4.8 / 4.9 | 2.3 / 2.7 / 2.8 | 2.7 / 3.1 / 3.2 | 2.5 / 3.7 / 3.4 |
| guess head | 1.4 / 1.3 / 1.3 | 1.2 / 1.1 / 1.1 | 1.4 / 1.3 / 1.3 | 1.3 / 1.5 / 1.4 |
| passes redone (sketch miss) | – | 0.8 / 0.1 / 1.4 | 0.9 / 0.1 / 1.5 | 0.8 / 0.1 / 1.6 |
| outside the graph (unused last graph, spread, half the token-1 excess, the last exact head) | 6.8 / 11.5 / 10.8 | 6.4 / 11.0 / 10.6 | 6.5 / 11.1 / 10.7 | 6.5 / 11.1 / 10.7 |
| **ms per metric token** | 107.6 / 112.0 / 114.4 | **83.3 / 90.2 / 89.7** | **86.7 / 94.3 / 92.9** | 81.8 / 109.5 / 98.6 |
| tok/s (32 tokens with the ramp: memo-20's rows) | 9.30 / 8.93 / 8.74 | 11.68 / 10.80 / 10.87 | 11.54 / 10.61 / 10.77 | 12.23 / 9.13 / 10.14 |
| gap to 12, steady | +24.2 / +28.7 / +31.1 | 0.0 / +6.8 / +6.4 | **+3.3 / +10.9 / +9.6** | −1.6 / +26.2 / +15.3 |
| share of the bus term | 49 / 51 / 46 % | 61 / 62 / 57 % | **59 / 59 / 55 %** | 58 / 60 / 55 % |

- Inputs: *device* R74 to R81 (bus sum, join costs, per-op times, clock states), *host* T1 (e 0.65) and T3 (tokens per pass);
  the model is memo-20's, unchanged; the rows of each column add to its total (asserted in the script).
- The second term is "outside the graph" on Llama-2 and DeepSeek (11 ms, 12 %); joins are third (7 to 8 ms after B7).
- **Seen from the other side:** half of every pass serves the guessed position and 0.54 to 0.65 of the guesses are thrown
  away: 27.8 / 24.9 / 23.6 ms per token at an even split of the pass, 40.1 ms on Llama-2 on the scored prompt.
- **Why bytes alone are not the lever.** On X1s the engines deliver 43.3 / 41.8 / 36.8 GB/s of weights (cool / 2,150 / cap,
  Llama-2) against the bus sum 45.2: the GPU is arithmetic-bound at two columns (20.1 GB/s against a bus share of 24.5) and
  the CPU's arithmetic at 2,150 (26.7 GB/s) is one step above its bus share (25.2). Bytes × 0.944 give −1.9 ms at 2,150, not
  the −3.1 of their share.

| factor of B ÷ (S × tau) | state | reach left on X1s at 2,150 |
|---|---|---|
| S, the bus sum | 45.2 GB/s through kernels (*device*, R76), 46.5 raw (R74), 51.2 nominal (*published*); a third reader and bank placement are closed (memo-19) | −1.2 / −1.5 / −1.4 ms |
| B, bytes per pass | E6 (exact, × 0.965) is in X1s; G2, N3, E3 spend the +5 %; lossless re-coding, low rank, delta reuse, shared reads are closed (memo-18, memo-20) | G2 −2.3 / −2.4 / −2.1; G2 + E3 −3.7 / −4.4 / −4.0; about −8 with everything open, which Yi's budget does not hold |
| **tau, tokens per pass** | 1 + the acceptance of one guess: 0.349 / 0.449 / 0.457 on the set, 0.419 / 0.258 / 0.323 on the scored prompt (*host*, T3); ceiling 2.0 at width 2 (width 3 and trees closed, memo-10, memo-19) | **−5.7 / −5.5 / −5.4 per +0.10**; 12 needs 1.36 / 1.61 / 1.61 with the X1s pass unchanged |

## 3. Methods, ranked (per model; Δ on X1s, set tokens per pass)

Δ = ms per metric token against the row's base in the same start state (`bonnie-price21-out.txt` blocks 4, 7, 9). P =
judgement that it holds near this price on all three.

| # | method (author) | bytes | Δ cool | Δ 2,150 | Δ cap | tok/s with it, 2,150 | exact? | P | state |
|---|---|---|---|---|---|---|---|---|---|
| V1 | **Copy-or-head proposer** (Ebony's measurement; rule T of r24, memo-09's `ah`, B11; *published* as SAM-Decoding's selection rule): the successor of the longest earlier match of the context's suffix (up to 8 tokens) when the match is 2 or longer, else the head's guess | none beyond the head; the "2" is r24's, nothing is fitted | −3.0 / −2.6 / −2.5 | −3.1 / −2.8 / −2.6 | −3.6 / −3.2 / −2.9 | 11.97 / 10.93 / 11.07 | bit-identical output | 0.75 | **measured on host dumps**, three subjects, four texts; no lane decode exists to measure it on |
| B13 | **More rows for the head by teacher forcing** (Bonnie; memo-10 T12, never run): fixed chat text at `-b 512`, one streamed training pass, nothing stored. Two row rules are open (§4, C2) | 0 on the phone | on V1: slope held for four doublings (+0.08 / +0.16 / +0.12) −4.1 / −7.6 / −5.8; half −2.1 / −4.0 / −3.0 | −4.3 / −8.0 / −6.0; −2.2 / −4.2 / −3.1 | −4.9 / −9.4 / −6.8; −2.5 / −4.9 / −3.5 | half: 12.30 / 11.45 / 11.47; held: 12.62 / 11.97 / 11.86 | exact | 0.35 for the half-slope row (both) | not run; slopes measured over one to two doublings up to 444,000 pairs; DeepSeek's assumed (0.03) |
| B12 | **A draft layer with attention** (Bonnie; memo-19's B6 with numbers): fusing layer + one decoder layer over the model's own final states and the tokens shifted by one (EAGLE's form); the served head reads its output through N7's sketch | sidecar 133 MB per subject at Q4_0 (236 M weights; 251 MB at Q8_0), read once per pass | on X1s, at 0.65 and +6.5 ms: −12.0 / −7.9 / −6.7; at 0.55: −7.9 / −3.3 / −2.0; at 0.73: −15.0 / −11.2 / −10.0 | −12.5 / −8.3 / −7.0; −8.1 / −3.5 / −2.1; −15.6 / −11.8 / −10.5 | at 0.65: −14.9 / −10.5 / −8.4 | 13.49 / 11.64 / 11.63 (0.65); 12.74 / 11.02 / 11.01 (0.55); 14.08 / 12.13 / 12.12 (0.73) | exact output (the model verifies) | 0.65 on all three from a laptop: **0.1** (lowered from 0.2 after C5); 0.55 on all three: 0.25; Llama-2 alone ≥ 0.65 with the public layer on our states: 0.5 | *published* acceptance and a public Llama-2 checkpoint; nothing run here |
| V4 | **The model's own last layer as the draft layer** (Ebony, new): the small block predicts the next position's state one layer below the top; the served last layer, unchanged, runs on it over the true key and value rows; then the usual read-out. Nothing with attention is trained | sidecar 36 MB (the block; 4 MB at rank 512); the layer's 97 / 114 / 114 MB are the served file's own, read once more per pass | on V1, at +0.15 and +5 ms: −4.0 / −4.1 / −4.0; at +0.25: −8.4 / −8.4 / −8.2; at +0.05: +0.9 / +0.7 / +0.8 | −4.1 / −4.3 / −4.1; −8.7 / −8.7 / −8.4; +1.0 / +0.8 / +0.9 | −5.2 / −5.5 / −5.1; −10.3 / −10.7 / −10.0 | 12.60 / 11.46 / 11.59 (+0.15); 13.36 / 12.08 / 12.21 (+0.25) | exact output | her P 0.25 for +0.05 at equal data; mine 0.2, and 0.1 for +0.15 | no number; needs the dump T19 makes |

- **B12 in bytes and ms** (`bonnie-pricing.md` §3.1). 33.6 M (fusing layer 8,192 → 4,096) + 67.1 M (attention) + 135.3 M
  (FFN) = 236 M weights, the *published* 0.24 B; embedding and head are the served model's own. Per pass at 2,150: read by
  the CPU alone 4.4 ms (29.9 GB/s), arithmetic for one position about 3 ms, coupled 4.9; its own attention 0.2 to 0.4;
  read-out through the rank-512 sketch about 2; less the guess head it replaces (1.9): **+5 to +8 ms, centre 6.5** (Ebony
  gets the same, C4). It is serial: it needs the token and the state the pass just produced. At +8 ms the 0.65 row is
  13.31 / 11.51 / 11.50.
- **Why a layer can beat the heads.** It attends over the whole history where the head sees one state, and it was trained on
  about 30 M positions against the heads' 0.2 to 0.4 M. The paper puts Medusa-style heads near 0.6 and its layer near 0.8
  (*published*, Vicuna 7B). Ebony's V2 and V3 say the same from the other side: at equal rows, a better target or an extra
  input does nothing for a one-state block.
- **V4, reviewed.** The price is right (her break-even +0.062, mine +0.06 to +0.07 with the 32-token window). The doubt is in
  the mechanism: the block must still predict what 31 layers compute for a new token, and the last layer's attention only
  helps if that predicted query is good; EAGLE's layer uses its attention to build the prediction, V4 applies it afterwards.
  It is worth its test because the test rides on a dump that T20 needs anyway and because it has no 133 MB.
- **What generalised and what did not.** V1 gains on all three subjects on the set (+0.053 / +0.048 / +0.046 tokens per
  pass), on the held-out half, and has the right sign on every text. Its size on the scored prompt does not generalise:
  Llama-2 +0.14 to +0.15 (its reply copies its prompt), Yi +0.07 to +0.13, DeepSeek +0.06, on 31 guesses each. B12 has a
  published value for Llama-2-chat only. B13's slope differs by a factor of two between Yi and Llama-2. V2 and V3 ran on
  Llama-2; Yi's runs were not finished when her note was read, DeepSeek was not in them.
- **Composition.** V1 rides on any guesser; its gain over a 0.65 layer is unmeasured and will be smaller than over a 0.45
  head (her 100,000-pair head leaned on the copy more, not less). B13, B12 and V4 compete for the guesser's slot: a stack
  takes the best one. All four are independent of every lane item: on the centre base alone V1 gives 9.65 / 9.20 / 8.99
  at 2,150 (from 9.30 / 8.93 / 8.74) and B12 at 0.65 gives 11.02 / 9.90 / 9.57.

## 4. Review in both directions

### 4.1 Ebony's challenges to Bonnie's pricing (her §5, C1 to C8), answered

| # | her challenge | answer |
|---|---|---|
| C1 | V1 was priced at her per-length thresholds, which she withdraws; rule T's form is the plan value: set 1.359 / 1.450 / 1.472, scored prompt 1.524 / 1.333 / 1.391 (host text), 1.524 / 1.280 / 1.455 (phone's text) | **Accepted; every V1 row of this memo is re-priced at rule T's form** (block 9). Yi's "loss on the phone's text" is gone (−3.3 ms, a gain), DeepSeek's +0.03 assumed is +0.046 measured. On the set the plan value is 0.003 to 0.013 under her thresholds: 11.97 / 10.93 / 11.07 at 2,150 instead of 12.00 / 11.02 / 11.16. A rule with nothing fitted is the better thing to pre-register |
| C2 | B13's filter (keep rows whose next text token is the model's argmax) trains on the easy rows and drops about half the dump; EAGLE keeps every position | **Half accepted; both rules go into T21.** Her point stands: the filter under-weights the positions where the model is unsure, which a decode also contains. Mine stands too: without the filter the block sees (state, token) pairs that a greedy decode never produces, and Tom's block already overfits. Neither of us has a number. Stated, to be decided by the test |
| C3 | the public EAGLE layer cannot be scored on T3's dumps: they hold decode rows only, the layer attends over every position; and the checkpoint's prompt form (system prompt) must be checked | **Accepted.** `bonnie-pricing.md` §3.1 said "over T3's dumps (hours)"; that was wrong. T19 and T20 below carry the re-dump of every position, the system-prompt arm and rule T on top |
| C4 | B12 must also consume the true features of the committed tokens and pass over the prompt once; +5 to +8 ms agreed; the 133 MB is the larger cost | Agreed. The prompt pass is inside the prefill (a k-position read of 133 MB, about 0.1 s at batch 16, untimed) |
| C5 | "0.65 / 0.73 on all three" has nothing behind it for Yi or DeepSeek; P 0.2 is high by a factor of two | **Accepted: P(0.65 on all three from a laptop) is 0.1**, P(0.55 on all three) 0.25. The 0.73 row is the published Llama-2 value written on all three subjects as a scenario, and its margin over the 0.71 line is one guess of 31; it is not a forecast for Yi |
| C6 | B13's slopes are measured over one to two doublings; plan with the half-slope row | Agreed (it was the plan row). Her 100,000-pair point (+0.049 per doubling on Llama-2) is a third point on the same line |
| C7 | "outside the graph" (11.1 / 10.7 ms on Llama-2 / DeepSeek) is held constant; its spread part (4.3 / 3.4 ms) is R81's CPU-only value and could shrink with tau or grow with the lane | Agreed and unpriced: up to −1.2 ms on Llama-2 if the slow tokens are per-pass events. It is the second largest term on two subjects and has no cell (§9 item 7) |
| C8 | the V2 price is moot | Agreed; V2 is closed (§6) |

Not resolved between us: C2 (which rows; a test decides). Resolved: C1, C3 to C8.

### 4.2 Bonnie's review of Ebony's results

| item | her number or position | review |
|---|---|---|
| Step 1 | the same decomposition from the same model; "the same pass at tau 2" as the cost of rejected guesses | Agreed; my "even split" row and her tau-2 row are one quantity. We name the same bottleneck and the same factor |
| V1 plan value | rule T's form, nothing fitted; her own thresholds add 0.003 to 0.014 on the set and lose 0.07 to 0.13 on Yi's scored prompt | **Agreed, and the right call to withdraw the fitted version.** One caution on reading the scored prompt: 31 guesses, one guess is 0.03 of top-1; Yi's 1.524 on both texts equals the selector's ceiling there, which a set-wide rule cannot be expected to repeat |
| V1b, V1c, the two-candidate tree | 0.000; +0.01 per unit of pass cost; +4 to +5 % for +7 % | Agreed; width 3 stays closed with a second, measured number |
| V2 (kd, fr) on Llama-2 | +0.004 / −0.002 and −0.009 / −0.021 (held-out / set), kill line +0.03 | Agreed as scored. One setting each, 100,000 pairs, CPU; a closure of "a free target trick", not of distillation at scale. Yi's rows were still placeholders in her note |
| V3 on Llama-2 | +0.010 alone, −0.002 with rule T on top; kill +0.02 | Agreed. It also says the remaining gap to the selector's ceiling (0.07 to 0.09 of top-1) is not learnable from one state |
| V4 | no number; P 0.25 for +0.05 | §3: priced as she priced it; my P 0.2 for +0.05 and 0.1 for +0.15. Worth its test |
| her §4 "not proposed" (guesses appended to the prefill, a logit bonus, a lazy last graph) | each bends the metric or re-opens an owner ruling | Agreed; none is proposed here either |

## 5. Stacks

`bonnie-price21-out.txt` blocks 7 and 9; tok/s, 32 tokens; (gap to 12 in ms per metric token). X1s = B7 + N7 (rank-512 sketch)
+ N4 + E6; X3es = B7 + N7 + N4 + G2 + E3 (memo-20). V1 = rule T's form at Ebony's *host* counts.

| stack | cool | 2,150 at the first token | 1,555 cap | budget |
|---|---|---|---|---|
| centre base | 9.59 / 9.16 / 9.04 | 9.30 / 8.93 / 8.74 | 8.02 / 7.80 / 7.53 | – |
| centre base + V1 | 9.95 / 9.44 / 9.29 | 9.65 / 9.20 / 8.99 | 8.32 / 8.04 / 7.75 | – |
| centre base + B12 at 0.65 | 11.33 / 10.11 / 9.87 | 11.02 / 9.90 / 9.57 | 9.58 / 8.71 / 8.30 | – |
| X1s (memo-20) | 11.68 / 10.80 / 10.87 (+2.3 / +9.2 / +8.6) | 11.54 / 10.61 / 10.77 (+3.3 / +10.9 / +9.6) | 10.20 / 9.21 / 9.61 | lane only |
| **X1s + V1** | **12.10 / 11.12 / 11.17** (−0.7 / +6.6 / +6.2) | **11.97 / 10.93 / 11.07** (+0.2 / +8.2 / +7.0) | 10.59 / 9.49 / 9.89 | lane only |
| X1s + V1 + B13 at half the slope | 12.42 / 11.64 / 11.56 | 12.30 / 11.45 / 11.47 (−2.0 / +4.0 / +3.9) | 10.88 / 9.95 / 10.25 | lane only |
| X1s + V1 + B13, slope held for four doublings | 12.74 / 12.15 / 11.95 | 12.62 / 11.97 / 11.86 (−4.1 / +0.2 / +1.0) | 11.17 / 10.41 / 10.60 | lane only |
| X1s + V1 + V4 at +0.15 | 12.72 / 11.65 / 11.70 | 12.60 / 11.46 / 11.59 (−3.9 / +3.9 / +2.9) | 11.21 / 10.02 / 10.41 | lane only |
| X1s + V1 + V4 at +0.25 | 13.47 / 12.26 / 12.30 | 13.36 / 12.08 / 12.21 (−8.5 / −0.5 / −1.5) | 11.89 / 10.57 / 10.97 | lane only |
| X1s + B12 at 0.55 | 12.86 / 11.21 / 11.12 | 12.74 / 11.02 / 11.01 (−4.8 / +7.4 / +7.5) | 11.36 / 9.64 / 9.89 | lane only |
| **X1s + B12 at 0.65** | **13.59 / 11.82 / 11.73** | **13.49 / 11.64 / 11.63** (−9.2 / +2.6 / +2.6) | 12.03 / 10.19 / 10.46 | lane only |
| X1s + B12 at 0.73 (the published Llama-2 value, written on all three) | 14.16 / 12.30 / 12.21 | **14.08 / 12.13 / 12.12** (−12.3 / −0.9 / −0.9) | 12.56 / 10.62 / 10.90 | lane only |
| X3es + V1 | 12.57 / 11.61 / 11.65 | 12.51 / 11.45 / 11.57 (−3.4 / +4.0 / +3.1) | 11.81 / 10.65 / 11.01 | G2 + E3 |
| **X3es + V1 + B13 at half the slope** | 12.90 / 12.15 / 12.05 | **12.84 / 12.00 / 11.98** (−5.5 / 0.0 / +0.1) | 12.13 / 11.16 / 11.40 | G2 + E3 |
| X3es + B12 at 0.55 | 13.29 / 11.65 / 11.57 | 13.27 / 11.52 / 11.48 | 12.58 / 10.76 / 10.95 | G2 + E3 |
| **X3es + B12 at 0.65** | 14.04 / 12.28 / 12.20 | **14.05 / 12.17 / 12.12** (−12.2 / −1.1 / −0.9) | 13.31 / 11.36 / 11.57 | G2 + E3 |
| X1s with B7 at its low end + B12 at 0.65 | 12.05 / 10.66 / 10.65 | 11.95 / 10.49 / 10.53 | 10.75 / 9.28 / 9.53 | lane only |
| X1s without N1 (a second GPU launch) + B12 at 0.65 | 11.03 / 9.61 / 9.64 | 10.89 / 9.41 / 9.48 | 10.13 / 8.65 / 8.93 | lane only |

**On the scored prompt** (tokens per pass *host*, 31 pairs, one prompt):

| stack, guesser, text | tokens per pass | cool | 2,150 | cap |
|---|---|---|---|---|
| X1s, head alone, host text | 1.391 / 1.185 / 1.333 | 12.36 / 9.34 / 10.26 | 12.23 / 9.13 / 10.14 | 10.82 / 7.91 / 9.05 |
| **X1s + V1, host text** | 1.524 / 1.333 / 1.391 | 13.40 / 10.35 / 10.64 | **13.30 / 10.15 / 10.53** | 11.77 / 8.80 / 9.40 |
| X1s, head alone, the phone's text | 1.455 / 1.143 / 1.391 | 12.86 / 9.05 / 10.64 | 12.75 / 8.84 / 10.53 | 11.28 / 7.65 / 9.40 |
| X1s + V1, the phone's text | 1.524 / 1.280 / 1.455 | 13.40 / 9.99 / 11.06 | 13.30 / 9.79 / 10.96 | 11.77 / 8.48 / 9.79 |
| X3es + V1, host text | 1.524 / 1.333 / 1.391 | 13.92 / 10.81 / 11.10 | 13.89 / 10.64 / 11.01 | 13.12 / 9.88 / 10.47 |
| centre base + V1, host text | 1.524 / 1.333 / 1.391 | 11.04 / 8.77 / 8.84 | 10.73 / 8.53 / 8.54 | 9.27 / 7.45 / 7.36 |

- **Acceptance that 12 needs at 2,150 with B12's +6.5 ms per pass:** X1s 0.45 / 0.71 / 0.71; X3es 0.39 / 0.62 / 0.63.
  Tokens per pass that 12 needs on X1s with a free guess (cool | 2,150 | cap): 1.31 / 1.53 / 1.55 | 1.36 / 1.61 / 1.61 | 1.56 /
  1.89 / 1.83. At the cap 12 needs 0.56 / 0.89 / 0.83 even with a free guess.
- **What every row above still needs, all unbuilt** (memo-20 §5): the lane inside the decode graph; N1; the W-position CPU
  kernel; B7's kernel variant and queue-ahead; the exact Q6_K head on the GPU in chunks; a proposer for N7; N4; E6. This
  round adds a guesser, not a piece of the lane. Tom's unreported outputs, none of them used in the rows above: T16 puts B7 between
  −0.2 and −10.5 ms per token against the constant-valued base, by the queue gap (0.148 to 0 ms; unmeasured, ED1); T10 has the
  planes with their scales at 0 misses inside the top 64 on all three, and the rank-512 sketch at 0.989 / 0.999 / 0.982 on the
  set but 0.978 on DeepSeek's CPU dump (its line is 0.98), so X1s may have to become X1n (planes: 11.21 / 10.55 / 10.25 at
  2,150, memo-20); T11 has Llama-2's scored-prompt value below the 10th percentile of the set's 31-pair windows (share of
  windows below it 0.04 to 0.07) before the retrain.
- No draft-layer row is printed for the scored prompt: there is no number for it. A layer with attention can copy from the
  prompt, which is what that prompt rewards on Llama-2, but that is a hope, not a measurement.

## 6. Closures of this round

| idea | closed by | number |
|---|---|---|
| V2: a richer training target for the head at equal data (the model's own next distribution; next-state regression) | Ebony, *host* run (Llama-2, 100,000 pairs, one setting) | +0.004 held-out, −0.002 set; regression −0.009, −0.021; kill line +0.03 |
| V3: a head that is told the copy candidate and its match length | Ebony, *host* run (Llama-2) | +0.010 alone, −0.002 once rule T is applied on top; kill line +0.02 |
| V1': per-match-length thresholds on the head's probability | Ebony, *host* counts | +0.003 / +0.014 / +0.013 tokens per pass on the set, −0.07 on Yi's scored prompt; withdrawn for rule T's form |
| V1b: a static n-gram store of the model's own replies as a third source | Ebony, *host* counts | 0.000 on every text; the head beats the store at every match length (0.26 to 0.70 against 0.17 to 0.64) |
| V1c: a third column on long copy matches; a tree of the head's and the copy's candidates | Ebony, *host* counts and arithmetic | +0.01 tokens per unit of pass cost; the tree +4 to +5 % of tokens for +7 % of pass. Width 3 stays closed |
| B14: progressive bit planes on `gate‖up` (every row on the top two planes, the low planes only where the estimate is large; an unrefined row keeps its estimate) | Bonnie, arithmetic in the model | bytes × 0.942 / 0.950 / 0.950 at 50 % refined per position (union 0.75 at width 2): −1.7 / −1.8 / −2.2 ms at 2,150 with a free kernel; **+19.6 / +20.5 / +18.8** with the second plane's dot on engines that are arithmetic-limited; at 25 % refined +15.3 / +16.0 / +14.6. Not screened for perplexity; no need |
| B15: UD on the lane at width 2 (half of `down` per position) | Bonnie, arithmetic | union of two positions 0.75: bytes × 0.935 / 0.944 / 0.944, −1.8 / −1.9 / −2.2 ms at 2,150 before the column kernel's cost (K1 ÷ plain 1.04 *estimated* to 1.70 *device*, R79). memo-19's line stands |
| The bus sum as a lever; any new byte mechanism under today's allowances | both | 45.2 → 46.5 GB/s: −1.2 / −1.5 / −1.4 ms at 2,150; Ebony looked for an unclosed byte mechanism and found none whose arithmetic survives |
| A published draft layer as a shipped sidecar | not proposed | it is not "trained by a committed script from the served file" (owner's reading, 2026-11-22); used as a host ceiling test only (T20) |

Not reopened (no number in their closures was found wrong): width 3 and trees, late binding of the guess, cancelling a
wrong position, lossless re-coding, low rank, delta reuse, shared reads, the two-stage FFN with a low-bit ranker,
per-sequence channel sets, N8, a response cache or a head fitted to the scored prompt.

## 7. Owner decisions needed

1. **Is a draft layer a "trained guess head"?** The 2026-11-22 decision allows a small guess head per served model, trained
   by a committed model-generic script; the 2026-12-10 list of sidecars names the sketch, B9's copy and E3's integers. B12
   is larger (133 MB at Q4_0), has attention and its own key and value rows. memo-19 §6 item 3 asked about B6's layer and
   it was not answered by name. Asked: allowed as a sidecar under the same rules (sha256 of the served file and its own,
   training text named, refused on a mismatch, greedy output identical)? V4's block is a head of the allowed class and
   needs no decision.
2. **Training text.** B12 and B13 need more chat text than Dolly's 15 k prompts (memo-09). ShareGPT, which EAGLE used, has
   no clear licence; candidates with one would be named in a pre-registration. The Llama 2 licence clause on using outputs
   (Tom's reading, memo-09: a Llama-2-only sidecar falls under its exception) still waits for the lead's confirmation.
3. **The public Llama-2 layer** is proposed as a host test only (T20; a download of roughly 0.5 to 1 GB for 0.24 B weights, size
   not checked). Shipping it is not proposed.

No decision is needed for V1: it has no fitted table, changes no numerics and no output.

## 8. Test list (host, for Tom) and try list

Numbers continue memo-20's T10 to T17; Ebony's IDs in brackets (`ebony-inventions.md` §6). Every tool is model-generic;
nothing changes the runtime.

| # | test | decides | kill |
|---|---|---|---|
| T18 (ET7) | rule T's form (copy at match ≥ 2, longest match up to 8) in `ebony_fuse21.py` on Tom's T11 head (3,000 prompts) when it exists: three subjects, the set, the scored prompt's host text and the phone's text; per-prompt spread as in T11 | V1's plan value; Llama-2's scored-prompt value with the retrained head | gain under +0.03 tokens per pass on the set on any subject: V1 closed for that subject |
| T19 (ET8) | dump tool behind a knob (unset = byte-identical): the final state and the state below the last layer for **every** position, prompt and reply, of the set, the scored prompt, the phone's text and 500 training prompts; three subjects | feeds T20 and T22 | – |
| T20 (ET9) | B12's ceiling on the binding subject: the public `yuhuili/EAGLE-llama2-chat-7B` layer on T19's Llama-2 dump. First-token agreement with the greedy token on the three texts; alone and with rule T on top; with and without the system prompt it was trained with; the layer at Q8_0 and Q4_0; read-out through the rank-512 sketch against the full head. Which state the layer reads (before or after the final norm) is taken from EAGLE's source, not picked by result | whether a draft layer reaches 0.60 or more on our Q4_0 states; what quantising it costs; whether the copy still adds | under 0.60 on the set, or under 0.45 on the scored prompt's host text: B12 falls to its 0.55 row or below and is not trained for the other two |
| T21 (ET11) | memo-10's T12 at last: rows per second of a teacher-forced `-b 512` dump on Metal per subject; then the `tok` head at 4 × today's rows in one streamed pass under **both** row rules (only rows whose next text token is the model's argmax; every row with the model's argmax as the target); the three texts; 16 × only if 4 × passes | B13 and which row rule; the hours B12's or V4's training data cost | under +0.04 of top-1 on Llama-2 at 4 × (Ebony's line), or under +0.03 on two subjects |
| T22 (ET10) | V4: the block fitted on the lower state, then cross-entropy through the frozen last layer and head; 100,000 pairs, Llama-2 and Yi, against the `tok` head at equal data | V4 | under +0.05 of top-1 on either subject |
| T23 | only if T20 passes: B12 trained by one committed, model-generic script on T21's dumps for all three subjects (Llama-2 too, against the public layer), at the data one night makes; and its pass cost by count (one decoder layer at one position in T1's bench, A78 issue count, the fusing layer, the read-out) | B12 on Yi and DeepSeek; the +5 to +8 ms | under 0.55 on any subject; above 10 ms per pass at 2,150 by the count |

- T18 costs minutes once T11's head exists. T19 is 1 to 2 hours of Metal when the laptop is free; T20 two hours after it;
  T22 half a day on the CPU; T21 and T23 are laptop-nights. T18 to T20 are worth doing whatever is decided.
- Still open from memo-20 and unchanged by this round: T12 to T15, T17; from memo-19: T2, T6, T8, T9.

**Try list (device candidates; none is proposed for a kit; each needs the owner's exception and a pre-registration).**

| # | cell | what a pre-registration would test | kill |
|---|---|---|---|
| ED5 | only after T20 and T23 pass, inside the lead's planned model-free probe: a 133 MB Q4_0 one-layer read and dot on four threads between two lane cells, cool and at a held 2,150; major faults and the residency lines with the buffer added | B12's ms per pass on the phone; whether 133 MB more resident memory disturbs the body (R81's stall came with a 49 to 61 MB lock) | above 10 ms per pass, or any major fault in the lane cells |

memo-20's ED1 to ED4 and memo-19's D2 stand as the lead's probe plan has them. V1, B13 and V4 need no device cell of their
own: they change a number the model already has (tokens per pass); V1's acceptance on the phone can be read from the token
log of whichever width-2 build runs first (Ebony).

## 9. Next questions (ranked; input to the lead, not a queue)

1. What does a draft layer with attention reach on our own Llama-2 file and prompts (T20)? 0.71 on Llama-2 and DeepSeek is
   the line for 12 at 2,150 without budget; 0.62 with G2 and E3.
2. Does the model's own last layer do the same job without 0.24 B of training and 133 MB (T22)?
3. How many rows per second does a teacher-forced dump make on the laptop, does the head keep +0.04 per doubling past
   444,000 pairs, and under which row rule (T21)? X3es + V1 + B13 at half the slope prices at 12.84 / 12.00 / 11.98.
4. Does rule T keep its gain on Tom's retrained head, and what is Llama-2's value on the scored prompt then (T18)?
5. Why is Yi the slowest learner (0.349; +0.02 per doubling; 64,000-token vocabulary, 4 KV heads)? It bounds every route
   through tau (Ebony's question).
6. Unchanged from memo-20 and still deciding every row: the second column on the Adreno 660 (D2), B7's start gap (ED1).
7. What is the token-time spread outside the graph made of (C7)? 3 to 4 ms on two subjects, the second largest term, no cell.

## 10. Sources (2026-12-10)

- EAGLE, "Speculative Sampling Requires Rethinking Feature Uncertainty", arXiv 2401.15077v3 (read through a summarising
  fetch today): one decoder layer plus a fusing layer, 0.24 B trainable weights for 7B targets; Table 2 (MT-bench,
  temperature 0, chain drafts): first-token acceptance Vicuna 7B 0.79, LLaMA2-Chat 7B 0.76; Table 8: LLaMA2-Chat 7B 0.81 /
  0.75 / 0.73 (HumanEval / GSM8K / Alpaca); 68,000 ShareGPT dialogues, fixed text; "1 to 2 days on an RTX 3090 node" for 7B
  to 33B; the text does not say whether the regressed state is before or after the final norm:
  <https://arxiv.org/html/2401.15077v3>
- Public checkpoints (search summary today, pages not opened): <https://huggingface.co/yuhuili/EAGLE-llama2-chat-7B>,
  <https://raw.githubusercontent.com/SafeAILab/EAGLE/HEAD/README.md> (lists Vicuna, LLaMA2-Chat, Mixtral, LLaMA3 and Qwen2
  layers and four EAGLE-3 layers; no Yi and no DeepSeek-LLM-7B in the list as summarised; the list may be incomplete).
- EAGLE-2 and EAGLE-3 (search results only, not read): <https://arxiv.org/html/2406.16858v1>, <https://arxiv.org/pdf/2503.01840>
- Ebony's sources (`memo-21-work/ebony-inventions.md` §8): SAM-Decoding, arXiv 2411.10666v3 (fetched by her: the match
  length chooses between a retrieval draft and an auxiliary drafter) <https://arxiv.org/html/2411.10666v3>; DistillSpec,
  arXiv 2310.08461; SpecForge, arXiv 2603.18567; HCSpec (ACL 2026); P-EAGLE, arXiv 2602.01469 (search summaries only).
- Repository: memo-18, memo-19, memo-20 and their work folders (`joint20.py`, `joint20-out.txt`); `memo-09-work/tom-head.md`
  (heads, slopes, lookup arms); `memo-12-work/bonnie-joins-r24.md` (rule T); memo-10 (T12); `memo-13-work/ebony-new-routes.md`
  (two-stage FFN); R79 and R81 results; `memo-20-work/tom-t10-out/`, `tom-t11-out/`, `tom-t16-out.txt` (Tom, unreported).

**Not done:** no device run, no runtime build, no kernel, no `llama-perplexity` run. B12's acceptance on our states is not
measured on any subject; its 0.55 / 0.65 / 0.73 rows are scenarios, and the published values are fp16 states on other
benchmarks. B12's and V4's costs are counts; V4 has no acceptance number. B13's gain is an extrapolation of two slopes;
DeepSeek's is assumed. V1's counts are Ebony's, read from her note and output files and not re-run by me; they use heads
trained on 1,500 prompts (T11's retrain was not available). Her V2 and V3 ran on Llama-2 with one setting each; Yi's rows
were still placeholders in her note when it was read (23:05) and DeepSeek was not run. The copy candidate's gain on top of
a draft layer is unknown. The scored-prompt rows rest on 31 guesses per subject. The 1,785 column was not re-run. Tom's
T10, T11 and T16 outputs are quoted before his report. Ebony has not read this memo, so §4.1's answers (C2 above all) and
§4.2 are unanswered by her. The EAGLE paper was read through a summarising fetch; the checkpoint pages were not opened, so
the download size and the absence of Yi and DeepSeek layers are not verified.
