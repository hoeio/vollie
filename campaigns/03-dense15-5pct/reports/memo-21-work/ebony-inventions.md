# c3 memo-21 work (Ebony): methods against the largest bottleneck

- **Date / author:** 2026-12-10, ebony (`claude-fable-5-2`). Not committed. No verdict here; the lead decides.
- **Owner, 2026-12-10:** "지금 가장 큰 병목을 해결할 새로운 방법을 고안하고 개발하는 연구". Base: whole SoC (CPU + Adreno 660 lane) with
  width-2 lookahead; below-goal results wanted, per model; Llama-2 is the binding subject. Realistic state: the 2,150 MHz cap (T7).
- **Labels:** *device* (phone, quoted from R72 to R81), *host* (the owner's Apple M4 Pro, CPU only today; counts and relative values
  only), *source*, *published*, *estimated* (arithmetic). **Every ms and tok/s here is *estimated* (memo-20's joint model, loaded
  unchanged). Every top-1 and tokens-per-pass value of §2 is a *host* count on Tom's T3 dumps. Nothing ran on the phone; nothing
  was built into a runtime.** Triples are Yi / Llama-2 / DeepSeek.
- **Scripts** (this folder; the first three with `python3 -I -B`, the last two with `lab/venv-c3/bin/python -I -B`, each with a
  self-check that runs first):
  `ebony_bn21.py` (step 1, loads `memo-20-work/joint20.py`), `ebony_fuse21.py` → `ebony-fuse21-out.txt`, `ebony_static21.py` →
  `ebony-static21-out.txt`, `ebony_kd21.py` → `logs/kd21-*.log`, `ebony_ptr21.py` → `logs/ptr21-*.log`. They read
  `lab/c3/head/m19/` (Tom's untracked T3 dumps and heads) and write only into this folder. Tom's `memo-20-work/` was not touched.
- The laptop ran other agents' jobs (load average 25 to 39). My training runs are CPU-only, 100,000 pairs, and are comparisons
  between arms at equal data, not heads to ship.

## 0. Answer first

1. **The largest bottleneck is the weight stream per committed token**: every body byte crosses the bus once per pass, and a pass
   commits only 1.2 to 1.4 tokens. At 2,150 it is 52.8 / 57.5 / 53.0 ms of 107.6 / 112.0 / 114.4 on the centre base and of
   86.7 / 94.3 / 92.9 on X1s (*estimated*); on the scored prompt 68.0 ms of Llama-2's 130.4 (base) or 109.5 (X1s). Bonnie names
   the same term from the same model (`bonnie-pricing.md` §2). We agree on the reading: of its three factors (bytes B, bus sum S,
   tokens per pass tau) only tau has reach left.
2. **I ran five host prototypes against tau today. One is positive and was already known; four are closures.**

   | # | method | result (*host*) | state |
   |---|---|---|---|
   | V1 | copy-or-head proposer (Bonnie's r24 "rule T", her B11), re-measured on T3's heads, all three subjects, three texts | tokens per pass, set: 1.306 / 1.402 / 1.426 → **1.359 / 1.450 / 1.472**; scored prompt, host text: 1.391 / 1.185 / 1.333 → **1.524 / 1.333 / 1.391**; the phone's own text: 1.455 / 1.143 / 1.391 → **1.524 / 1.280 / 1.455** | **open, exact, free; it belongs in the centre** |
   | V1' | my refinement (per-match-length thresholds on the head's probability) | set +0.003 / +0.014 / +0.013 over rule T's form; lower on Yi's scored prompt (1.455 against 1.524) | not shown to beat rule T; not proposed |
   | V1b | a third source: a static n-gram store of the model's own replies (SAM-Decoding's static automaton) | 0.000 on every text; the head beats the store at every match length | **closed** |
   | V1c | a third position (the copy's second successor) on long matches | +0.01 to +0.03 tokens per unit of pass cost on the set; −0.03 to +0.03 on the scored prompt | **closed** (stays closed) |
   | V2 | richer training target for the head at equal data: the model's own next distribution (kd), next-state regression (fr) | top-1 on the set against the reference: kd −0.001 (Llama-2), +0.009 (Yi); fr −0.021, +0.006 | **closed** (kill line +0.03) |
   | V3 | a head that is told the copy candidate and learns the choice | top-1 on the set: +0.010 (Llama-2), +0.013 (Yi) alone; −0.002, +0.003 once rule T is applied on top (kill line +0.02) | **closed** |

3. **What the closures say together:** the selector's ceiling (either source right) is 1.420 / 1.527 / 1.548 tokens per pass on
   the set (*host*), and no target or input trick moves a one-state head at equal data. **Past about 1.36 / 1.45 / 1.47, tau
   needs a proposer that attends over the history and far more rows**: Bonnie's B12 (a draft layer) and B13 (rows by teacher
   forcing). X1s at 2,150 needs 1.36 / 1.61 / 1.61 (her block 5).
4. **One new mechanism, unbuilt: V4, the model's own last layer as the draft layer** (§3). It gets attention over the true
   history with no new attention weights to train and no 133 MB sidecar: the bytes are the served file's own. No host number
   yet; it needs a dump that the B12 ceiling test needs anyway.
5. **A correction to the cheapest B12 test:** the public EAGLE checkpoint for Llama-2 cannot be scored on T3's dumps as they
   are. They hold the final state of decode rows only; a draft layer attends over every position, the prompt included (§5 C3).
6. Nothing here meets the owner's condition for a device round. V1 needs no device cell of its own: it is a table lookup of
   microseconds (*estimated*) that changes which token rides in the second position.

## 1. Step 1: the bottleneck, per subject, at 2,150

`ebony_bn21.py`, steady state, width 2, tokens per pass from T3 (*host*). ms per metric token, *estimated*.

| term | centre base, set (1.306 / 1.402 / 1.426) | centre base, scored prompt (1.391 / 1.185 / 1.333) | X1s, set | X1s, scored prompt |
|---|---|---|---|---|
| **bus: body bytes once at 45.2 GB/s, ÷ tokens per pass** | **52.8 / 57.5 / 53.0** | **49.5 / 68.0 / 56.7** | **52.8 / 57.5 / 53.0** | **49.5 / 68.0 / 56.7** |
| joins | 18.7 / 17.3 / 15.9 | 17.5 / 20.4 / 17.0 | 8.2 / 7.6 / 6.9 | 7.7 / 9.0 / 7.4 |
| head | 11.1 / 5.1 / 16.2 | 10.4 / 6.1 / 17.3 | 4.1 / 2.0 / 6.6 | 3.8 / 2.4 / 7.0 |
| attention | 6.9 / 8.1 / 6.5 | 6.5 / 9.6 / 7.0 | 5.9 / 6.9 / 5.5 | 5.5 / 8.2 / 5.9 |
| outside the graph | 6.8 / 11.5 / 10.8 | 6.8 / 11.5 / 10.8 | 6.5 / 11.1 / 10.7 | 6.5 / 11.1 / 10.7 |
| CPU arithmetic + clock state | 5.9 / 6.4 / 5.8 | 5.5 / 7.5 / 6.2 | 6.1 / 6.6 / 6.0 | 5.8 / 7.8 / 6.4 |
| other, guess, redone passes, E6 | 5.5 / 6.1 / 6.2 | 5.1 / 7.2 / 6.7 | 3.2 / 2.5 / 4.2 | 2.9 / 2.9 / 4.4 |
| **ms per metric token** | 107.6 / 112.0 / 114.4 | 101.4 / 130.4 / 121.7 | 86.7 / 94.3 / 92.9 | 81.8 / 109.5 / 98.6 |
| the same pass at tau 2 instead: ms saved (the cost of rejected guesses) | 35.0 / 30.0 / 29.7 | 28.8 / 48.4 / 37.0 | 27.8 / 24.9 / 23.6 | 22.9 / 40.1 / 29.3 |

- The bus term per pass is 68.9 / 80.6 / 75.6 ms whatever the width; tau divides it. At tau 2 it would be 34.5 / 40.3 / 37.8.
- Agreement with Bonnie: same model, same rows. Her "paid for rejected second positions" (an even split of the pass) and my last
  row (tau 2 as the reference) are the same quantity.
- **Factors.** S: 45.2 of a nominal 51.2 GB/s (*device* / *published*), closed (memo-19 N6, bank placement, DDR vote). B: fenced by
  the perplexity budget at G2 + N3 + E3 (Bonnie: −7 to −8 ms at most, and Yi's budget holds one). I looked for an unclosed byte
  mechanism under today's allowances (re-laid copies, sidecars) and found none whose own arithmetic survives: Q4_0 blocks have no
  small-scale blocks to drop (the scale is the block's maximum ÷ 8 and rows are close to iid), the nibble code is at 3.76 of 4
  bits (*host*, memo-18), and skipping needs the column form (K1, *device* R79). I add nothing to B.
- So the methods below all attack tau. Price of tau on X1s at 2,150: −5.4 to −5.7 ms per +0.10 (Bonnie's block 4).

## 2. Host prototypes against tau

### 2.1 V1: copy-or-head proposer (rule T re-measured; `ebony_fuse21.py`)

- **Mechanism.** Before a pass, take the longest suffix of the context (prompt + reply, up to 8 tokens) that occurs earlier; its
  successor is the copy candidate. Use it as the guess when the match is long enough, else the head's guess. Exact: it only
  chooses which token rides in the second position.
- **Not new.** memo-09's arm `ah`, Bonnie's r24 "rule T" (2026-11-24), and *published* as SAM-Decoding (arXiv 2411.10666v3,
  16 Dec 2024, fetched today): the suffix automaton's match length chooses between the retrieval draft and an auxiliary drafter;
  with EAGLE-2 as the auxiliary, mean accepted tokens 4.36 → 4.62 on Spec-Bench and 4.15 → 4.75 on HAGRID (Vicuna-7B).
  **What is new today is the measurement:** T3's heads, all three subjects (DeepSeek was assumed before), the phone's own text,
  a held-out half, and the selector's ceiling. memo-19 and memo-20 priced the head alone.
- **Self-check.** The script first reproduces Tom's six head-alone top-1 values and nine tokens-per-pass values to 0.0006.

| text (*host*) | head alone (T3) | **rule T's form: copy when the match is ≥ 2** | my per-length thresholds | copy first (memo-09 `ah`) | ceiling: either source right |
|---|---|---|---|---|---|
| set, all 32 prompts: top-1 | 0.349 / 0.449 / 0.457 | **0.404 / 0.497 / 0.498** | 0.415 / 0.509 / 0.516 | 0.367 / 0.440 / 0.444 | 0.477 / 0.578 / 0.587 |
| set: tokens per pass | 1.306 / 1.402 / 1.426 | **1.359 / 1.450 / 1.472** | 1.362 / 1.464 / 1.485 | 1.343 / 1.405 / 1.435 | 1.420 / 1.527 / 1.548 |
| set, odd prompts (held out from my fit) | 1.310 / 1.413 / 1.421 | 1.379 / 1.479 / 1.464 | 1.378 / 1.492 / 1.474 | 1.357 / 1.424 / 1.422 | 1.431 / 1.534 / 1.527 |
| scored prompt, host text (31 pairs) | 1.391 / 1.185 / 1.333 | **1.524 / 1.333 / 1.391** | 1.455 / 1.333 / 1.391 | 1.455 / 1.280 / 1.455 | 1.524 / 1.455 / 1.455 |
| scored prompt, the phone's text (31 pairs) | 1.455 / 1.143 / 1.391 | **1.524 / 1.280 / 1.455** | 1.391 / 1.280 / 1.455 | 1.333 / 1.280 / 1.333 | 1.524 / 1.333 / 1.524 |

- Rule T's form has no fitted number (the "2" is r24's). My thresholds were fitted on the even prompts of the set, pooled over
  the subjects: copy when the head's probability is under 0.4 / 0.8 / 0.9 / always at match length 1 / 2 / 3 / 4 or more.
  They add 0.003 to 0.014 on the set and lose 0.07 to 0.13 on Yi's scored prompt (two guesses of 31 on each text). **I do not
  propose them; the plan value is rule T's form.**
- Copy accuracy by match length on the set (the head's on the same rows in brackets): length 1: 0.23 to 0.28 (0.36 to 0.47);
  2: 0.43 to 0.47 (0.38 to 0.45); 3: 0.57 to 0.64 (0.38 to 0.50); 8 or more: 0.86 to 0.87 (0.39 to 0.59). 40 to 42 % of rows have no
  match at all.
- **What generalised:** the gain on the set (+0.053 / +0.048 / +0.046 tokens per pass) and its sign on every text and subject
  with rule T's form. **What did not:** the size on one prompt (Llama-2 +0.14 to +0.15 on the scored prompt, where its reply
  copies its prompt; DeepSeek +0.06; Yi +0.07 to +0.13), and my thresholds.
- **Price (*estimated*, steady, X1s at 2,150, pass 104.6 / 116.6 / 117.2 ms):** set −3.1 / −2.8 / −2.6 ms per metric token →
  11.98 / 10.93 / 11.07 tok/s; scored prompt, host text −6.6 / −10.9 / −3.7 → 13.3 / 10.14 / 10.53; phone's text −3.3 / −10.9 /
  −3.7. On the centre base at 2,150 (pass 131.6 / 140.9 / 147.8): set −3.9 / −3.3 / −3.2; Llama-2 on the scored prompt −13.2.
  Phone cost: a suffix match over at most a few hundred tokens, microseconds (*estimated*); no sidecar beyond the head's.
- **Label:** bit-identical output (greedy text unchanged; only the guess changes).
- **Cheapest test that could kill it:** the same count on a head trained on other rows (Tom's T11 retrain at 3,000 prompts, in
  progress): a gain under +0.03 tokens per pass on any subject on the set closes it for that subject. With my own 100,000-pair
  Llama-2 head the gain was larger, not smaller (top-1 0.392 → 0.464, 1.360 → 1.423; §2.4), so a weaker head leans on the copy more.

### 2.2 V1b and V1c: closed by their own counts

- **V1b, static store** (`ebony_static21.py`): n-grams (up to 6) of the model's own replies on the head's 1,500 training
  prompts, most frequent successor, used when the context has no match of 2 or more. The fit chose "match ≥ 6, seen ≥ 5 times",
  which changes nothing: tokens per pass identical to rule T's form on all four texts. On rows without a context match the store
  is right in 0.17 to 0.64 by match length and the head, trained on the same text, in 0.26 to 0.70: the head is ahead in every
  cell. **Closed:** a store of the head's own training text carries nothing the head lacks.
- **V1c, burst to width 3 on long matches** (copy's second successor in a third position; a width-3 pass priced at 1.18 of a
  width-2 pass, *estimated*): tokens per unit of pass cost +0.011 / +0.012 / +0.010 on the set at match ≥ 4, −0.03 to +0.03 on
  the scored prompt. **Closed; memo-10's and memo-19's width-3 lines stand.**
- **A tree of the two candidates** (head and copy both boarded when they differ): its gain is the ceiling column above, +0.06 /
  +0.08 / +0.08 tokens per pass over rule T, about +4 to +5 %; the third column costs about +18 % on the passes where the
  candidates differ (about 40 % of passes, my estimate, not counted): +7 %. **Closed by arithmetic.**

### 2.3 V2: a richer training target at equal data (`ebony_kd21.py`)

- **Idea.** Tom's head overfits (training top-1 0.78 against 0.33 held-out, memo-09). The dump already holds the next row's
  final state, so two richer targets cost nothing: the model's own distribution at the next row (distillation; DistillSpec,
  arXiv 2310.08461, *published*, search summary: +10 to +45 % for draft models) and the next state itself (EAGLE's feature loss).
- **Prediction written before the run:** +0.03 to +0.08 top-1 at equal data. **Kill:** under +0.03 on the set on either subject.
- **Result (*host*, 100,000 pairs, 2 epochs, same seed and steps; top-1):**

  | subject | arm | held-out (3,000) | set | scored prompt (31) |
  |---|---|---|---|---|
  | Llama-2 | hard (Tom's loss) | 0.376 | 0.392 | 0.226 |
  | Llama-2 | + distribution (kd) | 0.380 | 0.391 | 0.226 |
  | Llama-2 | + next-state regression (fr) | 0.367 | 0.371 | 0.194 |
  | Yi | hard | 0.292 | 0.290 | 0.194 |
  | Yi | + distribution (kd) | 0.300 | 0.299 | 0.226 |
  | Yi | + next-state regression (fr) | 0.296 | 0.296 | 0.194 |

- **Killed** (prediction missed; scored as written). Best arm against the reference on the set: −0.001 (Llama-2), +0.009 (Yi); the kill line was +0.03. The regression arm is worse, which agrees with EAGLE-3's
  ablation (arXiv 2503.01840, search summary: removing the feature constraint raised its speedup). The head's limit at this
  size is not the label's information. Tried once: temperature 1, equal loss weights; I did not tune them.
- By-product: a learning-curve point on T3-era dumps. Llama-2 `tok` head, 100,000 pairs: 0.392 on the set (loss on an 8,192-row
  shortlist); Tom's at 224,031 pairs: 0.449. That is +0.049 per doubling, in line with memo-09's 0.04.

### 2.4 V3: a head that is told the copy candidate (`ebony_ptr21.py`)

- **Idea.** The selector's ceiling is 0.07 to 0.09 of top-1 above rule T. Give the block the candidate's embedding and a
  per-match-length bias and let it learn when to copy: g = h + SiLU(W h + Wt E[y] + Wc E[c] + B[n] + b).
- **Prediction:** half of the gap to the ceiling, +0.03 to +0.04 top-1 over "head + rule T". **Kill:** under +0.02.
- **Result (*host*, 100,000 pairs; top-1 | tokens per pass):**

  | subject, text | hard | hard + rule T | ptr | ptr + rule T | ceiling (hard or copy) |
  |---|---|---|---|---|---|
  | Llama-2, set | 0.392 \| 1.360 | **0.464 \| 1.423** | 0.402 \| 1.368 | 0.462 \| 1.419 | 0.542 \| 1.496 |
  | Llama-2, scored prompt | 0.226 \| 1.185 | 0.387 \| 1.333 | 0.226 \| 1.185 | 0.387 \| 1.333 | 0.516 \| 1.455 |
  | Llama-2, phone's text | 0.226 \| 1.143 | 0.355 \| 1.280 | 0.129 \| 1.103 | 0.290 \| 1.231 | 0.452 \| 1.333 |
  | Yi, set | 0.290 \| 1.259 | **0.363 \| 1.320** | 0.303 \| 1.269 | 0.366 \| 1.323 | 0.436 \| 1.384 |
  | Yi, scored prompt | 0.194 \| 1.143 | 0.355 \| 1.280 | 0.226 \| 1.185 | 0.387 \| 1.333 | 0.387 \| 1.280 |
  | Yi, phone's text | 0.290 \| 1.280 | 0.323 \| 1.333 | 0.387 \| 1.333 | 0.387 \| 1.333 | 0.419 \| 1.333 |

- **Killed.** The block learns a little of the copy (+0.010 alone on Llama-2, +0.013 on Yi) and nothing beyond the outside rule: with rule T on top −0.002 (Llama-2) and +0.003 (Yi) on the set, against a kill line of +0.02. On the two 31-guess texts the pointer arm is one guess up on Yi and two down on Llama-2's phone text; I read nothing into that. (The "ceiling" column takes the hard arm's guess or the copy; the pointer arm can pass it on 31 guesses because its own guesses differ.) By-product: with these weaker heads rule T adds +0.072 (Llama-2) and +0.073 (Yi) of top-1, more than on T3's heads (+0.048, +0.055).

## 3. V4 (new, unbuilt): the model's own last layer as the draft layer

- **Problem it answers.** Bonnie's B12 needs a decoder layer with attention (0.24 B weights, 133 MB at Q4_0) trained on about
  30 M positions; EAGLE publishes 0.76 first-token agreement on Llama-2-chat-7B (*published*, memo-10's reading of its Table 2).
  Our one-state block has no attention and stalls at 0.35 to 0.50. Training a fresh layer per subject is "not a laptop job"
  (memo-10 E5), and 133 MB more resident memory sits beside R81's stall.
- **Mechanism.** The draft for the guess is: (1) the small block we already train, re-aimed to predict the next position's
  state one layer below the top, from the last final state and the token just produced; (2) the **served model's own last layer,
  unchanged**, run on that predicted state, attending over the true key and value rows the pass has already written for that
  layer; (3) the final norm and the read-out the guess head uses today (shortlist or N7's sketch). The attention, its weights
  and its history are the model's own: nothing with attention is trained. A low-rank correction on the layer is an option if
  the plain form is close.
- **Why it could work:** the block's job gets easier in two ways. It no longer has to imitate attention over the history (the
  real layer does that with the real cache), and its target is a state the last layer was built to consume. **Why it could
  fail:** the last layer mostly sharpens what the lower 31 layers decided; if the block's prediction of the lower state is as
  hard as predicting the token, nothing is gained.
- **Cost on the phone (*estimated*):** one more layer read per pass, the model's own bytes, already resident: 97.3 / 113.8 /
  113.8 MB; on the CPU alone at 29.9 GB/s (*device*) 3.3 / 3.8 / 3.8 ms, through both engines about 2.2 / 2.5 / 2.5 ms plus a
  join pair; read-out as today. About +4 to +5 ms per pass, as B12, with a sidecar of 36 MB (the block; 4 MB at rank 512)
  instead of 133 MB. At +5 ms per pass on X1s (pass 116.6 ms on Llama-2 at 2,150, tau 1.45 with rule T) it breaks even at
  +0.062 of acceptance; at +0.15 it is worth −4.4 ms per token, at +0.25 −8.9 ms.
  Bonnie's price on X1s + rule T at 2,150 (her block 9, +5 ms per pass): +0.05 → +1.0 / +0.8 / +0.9 ms (a loss); +0.15 →
  −4.1 / −4.3 / −4.1; +0.25 → −8.7 / −8.7 / −8.4 (13.36 / 12.08 / 12.21 tok/s). We agree.
- **Label:** output identical (the model verifies). Sidecar: a head, the class the owner allowed (2026-11-22).
- **Novelty check (search summaries, 2026-12-10):** Kangaroo (shallow layers + a trained adapter as the drafter) is the mirror
  image; EAGLE and its successors (EAGLE-3, HCSpec at ACL 2026, P-EAGLE arXiv 2602.01469, SpecForge arXiv 2603.18567) train
  their own layer. I found no drafter that feeds a predicted state into the target's own top layer. One search; not a proof.
- **Host-checkable prediction:** at 100,000 pairs, top-1 on the set at least +0.05 above the `tok` head at equal data on both
  Llama-2 and Yi (0.392 and 0.290 today). My P for that: 0.25.
- **Cheapest test that could kill it (host, half a day; Tom):** extend the dump tool to write, for every position of the set,
  the scored prompt and 500 training prompts, the state below the last layer and the final state (16 KB a position). Then in
  PyTorch on the CPU: fit the block on the lower state (regression, then cross-entropy through the frozen last layer and
  head), score first-token agreement. **Kill: under +0.05 on either subject.** The same dump serves the B12 ceiling test (§5 C3).
- **No prototype today:** T3's dumps hold only the final state of decode rows.

## 4. Looked at and not proposed

| idea | why not |
|---|---|
| Guesses appended to the batched prefill (the prefill's extra positions are cheap, 0.7 of a position at k = 16) so that the first one or two reply tokens come out before the timed window | worth about 1.4 ms per metric token per token gained (*estimated*), but it only moves work out of the measured window; the user gains nothing. It would bend the metric. Not proposed |
| A logit bonus for the guessed token (a numerics change, so `llama-perplexity` can score it at both settings) | it is memo-18's S14 with an accounting: +0.5 nat costs about +1.5 to +2 % perplexity for a few points of acceptance (*estimated*), and the metric clause still says "greedy output identical". Not proposed |
| A lazy last graph (the runtime computes a decode only when its logits are read) | the unused 32nd graph was kept by the owner in campaign 2; this is the same ruling by another door |
| FFN sublayer skipping (E3's sibling) | not screened; the published direction is that attention sublayers are the redundant ones (recalled, not re-read today), and E3 itself is marginal |
| A stride-2 or two-state input for the head (the previous final state as well) | more weights on the same rows; V2 and V3 say the rows are the limit. Not run |

## 5. Review of Bonnie's pricing (`bonnie-pricing.md` as of 22:50, read 22:47 and again 23:06; `bonnie-price21-out.txt` as of 23:03)

Agreed without change: §1's table (my script prints the same rows), §2's reading that tau is the factor with reach, the remark
that a byte cut pays less than its share because both engines sit one step behind the bus, and the closures of B14 and B15.

| # | item | challenge |
|---|---|---|
| C1 | B11 / V1 numbers | She priced V1 at my per-length thresholds, which I now withdraw as a plan value. Rule T's form on T3's heads is the row to use: set 1.359 / 1.450 / 1.472; scored prompt 1.524 / 1.333 / 1.391 (host text), 1.524 / 1.280 / 1.455 (phone's text). Two effects on her tables: Yi's "loss on the phone's text" (+3.3 ms) becomes a gain (−3.3), and B11's DeepSeek "+0.03 assumed" becomes +0.046 measured. Her r24 values (heads of 2026-11-22, trained on more prompts) agree with today's within 0.04 on the set. *23:06: her output's block 9 already prices rule T's form (X1s at 2,150: set 11.97 / 10.93 / 11.07, scored prompt 13.30 / 10.15 / 10.53 tok/s); my steady arithmetic in §2.1 gives the same. Resolved* |
| C2 | B13 "keep the rows whose next text token is the model's own argmax" | That filter keeps the positions where the model is sure and drops the rest, so the head trains on easier rows than a decode gives it, and it throws away about half of the dump (the share is unmeasured). EAGLE keeps every position: the target is the model's own output at that position given the text prefix (*published*). For our head: input the final state at a text position and the text's next token, target the argmax of the head on the next position's state, which the dump holds. Every row is used; the price is that the input token is sometimes not the model's own choice. Both forms should be in the test, not only hers |
| C3 | B12 "run the public Llama-2 checkpoint over T3's dumps (hours)" | Not possible on those dumps: they hold the final state of decode rows only (`*.h16`, one row per generated token), and the draft layer attends over the features of every earlier position, the prompt's included; without them it is a different input from the one it was trained on. The test needs a re-dump of every position (one batched pass per prompt; small) and a check of the checkpoint's prompt form (its training dialogues carry Llama-2's system prompt; the official prompt has none). Hours become hours plus a dump-tool change. Her kill line (under 0.60 on the set) is fine; I would also print the scored prompt and the value with rule T on top |
| C4 | B12's +6.5 ms and its memory | The layer also has to consume the true features of the one or two tokens each pass commits (they share the read; arithmetic only) and to pass over the prompt once at the start (inside the prefill, untimed). I get the same +5 to +8. The 133 MB is the larger cost: R81's stall came with a 49 to 61 MB lock. V4 (§3) is the same slot with the model's own bytes |
| C5 | Stack rows "B12 at 0.65 / 0.73 on all three" | No draft exists for Yi or DeepSeek, and Yi is the slowest learner we have measured (0.349; +0.02 per doubling). Her P of 0.2 for 0.65 on all three from a laptop is, I think, high by a factor of two: nothing measured supports Yi. At 0.73 the margin over what Llama-2 needs at 2,150 (0.71) is less than one guess of 31 on the scored prompt |
| C6 | B13's slopes over four doublings | Measured over 1 to 2 doublings up to 444,000 pairs; my 100,000-pair point fits the same line (+0.049). Four more doublings is 3.6 M rows: at Tom's 118 to 135 rows per second (decode dumps, *host*) 7.4 to 8.5 h per model, and the teacher-forced rate is unmeasured. Her half-slope row is the one to plan with; agreed on P 0.35 for it |
| C7 | "outside the graph" 11.1 / 10.7 ms on Llama-2 / DeepSeek, kept constant | Its spread part (about 4.3 / 3.4 ms) comes from R81's CPU-only capped runs. If the slow tokens are per-pass events they shrink with tau (up to −1.2 ms on Llama-2); if the lane adds its own they grow. Unknown either way; it is the second largest term of X1s on two subjects and nobody has a cell for it |
| C8 | "per +0.01 of top-1: −0.55 ms" for V2 | Moot: V2 is killed (§2.3) |

Not resolved between us: C2 (which rows), C5 (P for Yi). Stated, not smoothed.

### 5.1 Review of the joint memo (`../memo-21-tokens-per-pass.md` as of 23:05, read 23:12 to 23:18)

I read all ten sections. The step-1 table, the V1 rows (rule T's form), the V4 price, the closures and the test list T18 to
T23 match my note and her output file; I found no wrong number. Her answers to C1 and C3 to C8 are accepted. Remaining points:

| # | item | my position |
|---|---|---|
| J1 | C2, which rows B13 trains on (her §4.1: "half accepted; both rules go into T21") | Agreed that T21 decides. One *published* number is on my side of it and should stand in the memo: EAGLE's fixed dataset against answers regenerated by the target, 2.78 × against 2.88 × (memo-10 §E5's reading of the paper, not re-read today), so (state, token) pairs that a greedy decode would not produce cost little there. **Still stated, not resolved** |
| J2 | §6 and "Not done": V2 "Llama-2, one setting"; "Yi's rows were placeholders" | Yi finished at 23:07 (§2.3): kd +0.008 held-out, +0.009 set; fr +0.004, +0.006; kill line +0.03. **V2 is closed on two subjects.** V3's Yi run finished at 23:24 (§2.4): +0.013 alone, +0.003 with rule T on top: **closed on two subjects** as well. DeepSeek was in neither |
| J3 | T20's second kill line, "under 0.45 on the scored prompt's host text" | 31 guesses: one standard error at 0.45 is 0.09, so that line would fire by chance about one time in four for a layer whose true value on such text is 0.50 (13 hits or fewer of 31). I would print the scored prompt and kill on the set only (0.60), as her pricing file first had it |
| J4 | T22 "100,000 pairs" against T19's "500 training prompts" | 500 prompts give about 75,000 reply pairs (Tom's dumps: 237,638 rows from 1,500 prompts). Either 700 prompts in T19 or T22 at 75,000 pairs with the `tok` head retrained at the same rows; the comparison only needs equal data |
| J5 | Composition: "V1's gain over a 0.65 layer is unmeasured and will be smaller" | Agreed on the direction. The one *published* point: SAM-Decoding's rule on top of EAGLE-2 still adds 6 % of accepted tokens on Spec-Bench and 14 % on HAGRID (Vicuna-7B, fetched today), at depths we do not use. T20's "with rule T on top" arm measures ours |
| J6 | §1 item 6: "Ebony gave no figure this round" | P(12 on all three in a claim round): **0.01**, the low end of my memo-20 range (0.01 to 0.02). The round added a measured +0.05 of tokens per pass and priced a route without F, but closed three cheap ways to more, and the route's guesser is unmeasured on every subject. P(at least 10 on all three): about 0.08, as hers. We no longer differ |
| J7 | §5: Tom's T10 / T11 / T16 values | Quoted before his report and marked so; none enters a row. Fine as written |

### 5.2 Note 23:26: Tom's T20 is already running (his files, unreported; read, not touched)

`tom-t20-out.txt` as of 23:22 (the public EAGLE layer for Llama-2-chat-7B on our Q4_0 states, fp16 layer, full read-out; his
self-checks pass: the layer against `transformers` 0.00 error, the head on the final state equals the dump's argmax on 3,628 of
3,629 rows). All *host*, his numbers, before his report; the quantised-layer and sketch rows were not there yet:

| text | first-token agreement | tokens per pass | with rule T on top |
|---|---|---|---|
| set, no system prompt | 0.686 | 1.653 | 0.634 \| 1.602 |
| scored prompt, host text (31) | 0.774 | 1.684 | 0.677 \| 1.524 |
| scored prompt, phone's text (31) | 0.645 | 1.524 | 0.581 \| 1.524 |
| set, with the system prompt it was trained with | 0.747 | 1.726 | 0.681 \| 1.662 |

My reading, for the lead to check against Tom's report, not a result of mine:
- It is over T20's kill line (0.60) and under the 0.71 that X1s needs on Llama-2 at 2,150; it is over the 0.62 that X3es needs.
  Steady arithmetic at Bonnie's +6.5 ms per pass (*estimated*): X1s at 2,150 on Llama-2 (116.6 + 6.5) ÷ 1.653 + 11.1 = 85.6 ms
  = 11.7 tok/s on the set, 84.2 ms = 11.9 on the scored prompt's host text, 91.9 ms = 10.9 on the phone's text; X1s + V1 was
  10.93 and 10.15.
- **Rule T on top of the layer lowers it on every text** (−0.05 on the set). J5 is answered against my expectation: a copy at
  match ≥ 2 overrides a better guess. V1 as written is for the one-state head only; beside a layer the copy needs a much
  longer match or none (the layer attends over the prompt already). `ebony_fuse21.py`'s by-length table is the place to refit
  it, on the layer's guesses.
- The system-prompt rows are a different prompt from the one the claim scores; they show the shift, they are not a plan value.

## 6. Candidates for the joint lists (the lead decides; none is a reason for a kit)

**Test list (host):**

| # | test | cost | decides | kill |
|---|---|---|---|---|
| ET7 | rule T's form (copy at match ≥ 2, longest match up to 8) scored in `ebony_fuse21.py` on Tom's T11 head (3,000 prompts) when it exists; three subjects, four texts | minutes, no build | V1 / B11's plan value | gain under +0.03 tokens per pass on the set on any subject |
| ET8 | dump tool: final state and the state below the last layer for **every** position (prompt and reply) of the set, the scored prompt, the phone's text and 500 training prompts; three subjects | 1 to 2 h of Metal when the laptop is free; about 16 KB a position | feeds ET9 and ET10 | – |
| ET9 | the public EAGLE layer for Llama-2-chat-7B on ET8's dump: first-token agreement on the set, the scored prompt, the phone's text; alone and with rule T on top; with and without the system prompt it was trained with | 0.5 GB download (the lead's call), 2 h | B12's ceiling on the binding subject | under 0.60 on the set (Bonnie's line) |
| ET10 | V4: block on the lower state + the model's own last layer, 100,000 pairs, Llama-2 and Yi, against the `tok` head at equal data | half a day (PyTorch on the CPU) | V4 | under +0.05 top-1 on either subject |
| ET11 | B13's two row rules at 4 × the rows (Bonnie's filter; every row with the model's argmax as the target): rows per second of a `-b 512` dump, then top-1 | a night per subject | B13, and which rule | under +0.04 on Llama-2 at 4 × |

Closed by today's runs, no test needed: V1', V1b, V1c, the two-candidate tree, V2, V3.

**Try list (device):** nothing new. V1 has no device cell of its own; it rides with whichever width-2 build is tested first, and
its acceptance on the phone can be read from the token log of that run.

## 7. Next questions (ranked; input to the lead, not a queue)

1. What does an attention draft layer reach on our own Llama-2 file and prompts (ET9)? It is the one number that says
   whether 12 at 2,150 has a route on the binding subject: X1s needs 0.61 with a free guess, 0.71 with +6.5 ms (Bonnie).
   *23:26: Tom's run is giving 0.686 on the set (§5.2, unreported). The question becomes: what is left of it at Q4_0 with
   the sketch read-out, and can a layer for Yi and DeepSeek be trained on a laptop to within 0.1 of it?*
2. Does the model's own last layer do the same job without the 0.24 B of training and the 133 MB (ET10)?
3. How many rows per second does a teacher-forced dump give on this laptop, and does the head keep +0.04 per doubling past
   444,000 pairs (ET11)? Without it B13's price is an extrapolation.
4. Why is Yi the slowest learner (0.349, +0.02 per doubling; 64,000-token vocabulary, 4 KV heads)? It bounds every tau route.
5. Does rule T keep its gain on Tom's retrained head (ET7), and what is Llama-2's value on the scored prompt then?
6. What is the token-time spread outside the graph made of (C7)? 3 to 4 ms on two subjects with no cell.
7. Still open from memo-20: D2 (second column on the Adreno 660) and ED1 (start gap); every stack above assumes both.

## 8. Sources (2026-12-10)

- SAM-Decoding, arXiv 2411.10666v3 (revision stamp 16 Dec 2024; **fetched**, Table 1 and the selection rule):
  <https://arxiv.org/html/2411.10666v3>. SuffixDecoding, arXiv 2411.04975 (search summary only): <https://arxiv.org/pdf/2411.04975>
- DistillSpec, arXiv 2310.08461 (search summary only): <https://arxiv.org/abs/2310.08461>
- EAGLE-3, arXiv 2503.01840 (search summary only; the feature-constraint ablation): <https://arxiv.org/pdf/2503.01840>.
  EAGLE's first-token values are memo-10's reading of arXiv 2401.15077v3 (fetched 2026-11-22, not re-read today).
- Embedding-Space Probing (ESP), arXiv 2603.17942 (March 2026, v2 May 2026; search summary only; memo-18 S2 read its HTML):
  <https://arxiv.org/html/2603.17942v1>
- SpecForge, arXiv 2603.18567 (search summary only: many mainstream models have no public draft): <https://arxiv.org/html/2603.18567>.
  HCSpec, ACL 2026 (search summary only): <https://aclanthology.org/2026.acl-long.353.pdf>. P-EAGLE, arXiv 2602.01469 (search
  summary only): <https://arxiv.org/pdf/2602.01469>
- Repository: `memo-20-work/joint20.py` and `joint20-out.txt`; `memo-19-work/tom-host-tests.md`, `tom_t3_analyse.py`,
  `tom-t3-out/`; `memo-09-work/tom-head.md`; `tools/c3_head_train.py`, `tools/c3_head_t1.py`; `memo-10-tree.md` (E5, T13);
  `memo-13-work/bonnie-cpu-ladder.md` (rule T); `memo-21-work/bonnie-pricing.md`, `bonnie-price21-out.txt`.

**Not done:** no device run, no runtime build, no `llama-perplexity` run. V2 and V3 ran on 100,000 pairs on the CPU with one
setting each, on Llama-2 and Yi (Yi's rows finished at 23:07 and 23:24, after Bonnie read this note for the joint memo). The scored-prompt columns rest on 31 guesses per subject (one guess is 0.03 of top-1). V1's counts use heads
trained on 1,500 prompts; T11's retrain was not available. V4 has no number. DeepSeek was not in V2 or V3. The teacher-forced
dump rate, the public EAGLE layer on our file and the spread outside the graph are unmeasured.
