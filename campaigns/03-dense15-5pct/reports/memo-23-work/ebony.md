# memo-23 work file, Ebony: the inference and model-math side (what is computed per token, and whether it must be)

- **Date / author:** 2026-12-13, ebony (`claude-fable-5-2`). Not committed. No verdict here; the lead decides.
- **Brief (owner, 2026-12-13, after memo-22):** the draft / speculation family is set aside as the main line; invent a different
  method for 12 tok/s on each of Yi-1.5-6B-Chat / Llama-2-7b-chat / DeepSeek-LLM-7B-chat. My lens: inference and model math.
  Bonnie has memory systems and hardware (`bonnie.md` in this folder; I read her §1 and her script outputs late, §5).
- **Labels:** *device* (phone, quoted), *host* (the owner's Apple M4 Pro; relative only), *published* (another group's number),
  *estimated* (arithmetic). **Every tok/s and ms below is *estimated* (memo-21's model, loaded unchanged). Every perplexity
  ratio of mine is a *host* float32 screen on 1,020 to 1,530 tokens of wikitext-2 train (slice B of T15), not `llama-perplexity`
  and not the gate. Nothing ran on the phone; nothing was built.** Triples are Yi / Llama-2 / DeepSeek.
- **Scripts (this folder):** `ebony_price23.py` (output `ebony-price23-out.txt`; asserts memo-21's rows 11.54 / 10.61 / 10.77 and
  11.97 / 10.93 / 11.07 first), `ebony_lin23.py` (outputs `ebony-lin23-*.out`; dense path = memo-20's `ebony_att20.py`; self-check
  against `llama-perplexity`'s chunk-1 value of the same ids, 1 %).

## 1. Answer

1. **Nothing on the inference / model-math side reaches 12 tok/s on all three, and nothing found in 2025 to 2026 work reopens
   a closed line.** Without any member of the speculation family beyond the base's own head, the best row is
   **12.29 / 11.66 / 11.62 at 2,150 MHz** (X2es + LS + DD, §2). With V1 added (exact, free, measured on the host, but a member
   of the family the owner set aside) the row is **12.77 / 12.02 / 11.96 at 2,150 and 12.83 / 12.18 / 12.04 from a cool start**:
   it touches the line cool and misses it on DeepSeek at 2,150. It has no margin, needs one owner ruling (DD), budget sums
   that are not measured (G2 + LS on Llama-2 and DeepSeek) and everything X1s needs (all unbuilt). P(12 on all three in a
   claim round) stays about 0.01 (judgement).
2. **Why the lens is nearly empty (structural, §4.1).** Per committed token the bus term is B × (1 − s) ÷ (S × tau). A pass
   reads every byte once because no matrix fits a cache; tau above 1 exists only by knowing the next token before the pass ends,
   which is guessing; so everything outside speculation is s, the share of weights not read. The +5 % budget buys s of
   0.03 to 0.06 at any granularity that needs no new kernel (whole sublayers), and 0.2 at neuron granularity, where the kernels
   and the two-position union take it back (R72, R79, B15). Published trained routers confirm the size from outside: ToMoE at
   70 % active parameters is +25 % perplexity on Llama-2-7B.
3. **The largest new item is not a lever on the model but a computation nobody uses: DD, demand-driven decode.** The app's
   32nd graph is computed and never read. A runtime that defers a pass until its result is asked for never runs it:
   **−3.0 / −3.3 / −3.4 ms per metric token on X1s at 2,150 (+0.4 tok/s), bit-identical, model-generic**, and +3.2 % on any
   base including today's choice A (R81 base 5.92 / 5.13 / 5.11 → 6.11 / 5.30 / 5.28, *estimated* from *device*). It collides
   with campaign 2's decision 3 ("unused final decode included"), so it is an owner ruling before it is anything else.
4. **One new numerics lever, measured today on two subjects: LS, linear surrogates for attention sublayers** (a closed-form
   ridge fit, one d × d matrix instead of q, k, v, o and the attention; ReplaceMe's form applied to a sublayer). It roughly
   halves the cost of skipping: Llama-2 four sublayers 0.995 ± 0.025 against 1.040 ± 0.032 plain, eight × 1.20 to × 1.29
   against × 1.34 to × 2.34; DeepSeek four 1.038 ± 0.026 against 1.079 ± 0.022, two 1.001 against 1.003 (*host* screens).
   **So LS moves E3 from two sublayers to about four on Llama-2 and leaves DeepSeek at two at most; eight is out on both.**
   It is worth −1 ms beyond E3 on Llama-2 (−3.0 against −2.0) and it does not generalise at n = 4. Yi was not run.
5. **Top recommendation:** put DD to the owner as a ruling (it is worth as much as G2 and E3 together and costs an afternoon),
   and treat LS as E3's replacement in the one budget slot E3 had (a small item: one more sublayer's worth on Llama-2). Everything else in §4 is closed with a number.

## 2. Ranked table

tok/s, 32-token metric, set tokens per pass (head alone 1.306 / 1.402 / 1.426; V1 1.359 / 1.450 / 1.472, *host*, memo-21).
`ebony-price23-out.txt`. X1s = memo-20's exact stack; X2es = X1s with G2 instead of E6 (budget +1.2 %, *host* T13).

| # | row | cool | 2,150 | cap | exact? | what it stands on |
|---|---|---|---|---|---|---|
| – | X1s (memo-21, reference) | 11.68 / 10.80 / 10.87 | 11.54 / 10.61 / 10.77 | 10.20 / 9.21 / 9.61 | exact | all of X1s unbuilt |
| 1 | **X1s + DD** | 12.10 / 11.19 / 11.28 | **11.96 / 11.00 / 11.18** | 10.55 / 9.51 / 9.95 | bit-identical | owner ruling on decision 3; the app's call sequence (ET17) |
| 2 | X1s + LS 0 / 4 / 2 (what the screens leave per subject, §3.2) | 11.68 / 11.16 / 11.04 | 11.54 / 10.96 / 10.94 | 10.20 / 9.52 / 9.77 | numerics | Llama-2 four 0.995 ± 0.025, DeepSeek two 1.001 ± 0.016 (*host* screens, which read about 0.03 low against the gate, §3.2) |
| 2b | X1s + E3 on Yi and Llama-2 (memo-20, for scale) | 11.87 / 11.04 / 10.87 | 11.74 / 10.84 / 10.77 | 10.39 / 9.41 / 9.61 | numerics | T15; closed on DeepSeek |
| 3 | X2es + LS 0 / 4 / 2 + DD | 12.36 / 11.82 / 11.70 | **12.29 / 11.66 / 11.62** | 11.58 / 10.83 / 11.05 | numerics | G2 + LS in one +5 % on Llama-2 and DeepSeek (unmeasured sums) |
| 4 | X1s + V1 + DD | 12.55 / 11.53 / 11.61 | 12.42 / 11.34 / 11.51 | 10.96 / 9.81 / 10.25 | bit-identical | V1 is of the set-aside family (exact, free, *host*) |
| 5 | **X2es + LS 0 / 4 / 2 + V1 + DD** | **12.83 / 12.18 / 12.04** | **12.77 / 12.02 / 11.96** | 12.03 / 11.16 / 11.38 | numerics | rows 1 to 4 together; no margin; DeepSeek without LS is 11.85 cool, 11.78 at 2,150 |
| – | X2es + LS 8 + DD on all three (scenario; **LS 8 is outside the budget**, §3.2) | 12.83 / 12.19 / 12.25 | 12.77 / 12.06 / 12.20 | 12.06 / 11.21 / 11.63 | – | printed to show what "twice as many sublayers" would have bought |

On the scored prompt Llama-2 stays the weak cell (memo-21: 9.13 at 2,150 on X1s, 10.15 with V1). DD and LS are the same
terms there (one pass of 32; the same bytes); I did not print those rows. No row of mine reaches 12 on Llama-2 on the scored prompt.

## 3. The new items

### 3.1 DD, demand-driven decode (exact; an owner ruling)

- **Mechanism.** `llama_decode` records the batch and returns; the graph runs when something reads its result (logits,
  embeddings, the KV rows through a later decode, a state save). The app samples a token, calls decode, and repeats; after the
  32nd token it calls decode once more and stops (campaign 1 R48, campaign 2 knowledge.md: "one final decode with unused
  logits"). Under DD that last pass is never run inside the window. If the conversation continues, its token is simply the
  first row of the next batch, at batch price.
- **Why it is not a closed item.** It is the term every memo lists as "closed by owner decision (campaign 2 decision 3)" and
  nobody proposed as a runtime change. Decision 3 answered the question "keep the benchmark's definition or report a second
  metric?" (campaign 2 CAMPAIGN.md, open question 3). DD keeps the app, the metric and the definition and changes what the
  runtime computes; whether that is inside decision 3 is the owner's to say, not mine. It is not the response cache of memo-20
  §6: nothing is remembered and every token that is handed over is computed in the window.
- **It also helps a real user**: every generation that ends on a length limit or a stop string saves one pass.
- **Price** (`ebony-price23-out.txt`; in memo-19's model the term is `last / 32`, a one-position pass): −3.0 / −3.2 / −3.3 ms cool,
  **−3.0 / −3.3 / −3.4 at 2,150**, −3.2 / −3.5 / −3.6 at the cap, on X1s. On today's choice-A base it is × 32 ÷ 31.
- **Perplexity risk:** none (no numerics). Identity: per-chunk `llama-perplexity` values and greedy text, as for any exact patch.
- **The single unknown:** whether anything in llamadart or the kit touches the context between the last decode and the end of the
  timed window (a logits read, `llama_synchronize`, a perf read that forces the graph). One read of the app's loop decides it.
- **Small sibling, EG (eager start), not priced as a row:** the runtime knows the greedy token before the app does and could
  start the next pass at once instead of waiting for the app's round trip (0.9 to 1.1 ms per graph, *device*, memo-17). N7's
  design may already hide this; Bonnie's model keeps it inside "spread". At most −0.7 ms per token; a pricing question (§9).

### 3.2 LS, linear surrogates for attention sublayers (numerics; measured today on the host)

- **Mechanism.** For a chosen layer, replace `x + o(Attn(q, k, v))` by `x + A h + b`, where h is the sublayer's own normed
  input, A is d × d and b a vector, both from a ridge fit of the sublayer's true output on calibration text (sequential: each
  fit sees the stream as already modified below it). Static: the same layers at every position, so `-b 512`, `-ub 1` and the
  lookahead width see the same rule, and both lane engines skip whole matrices (no mask, no column kernel, no union).
  The layer keeps no K/V rows.
- **Why it is not memo-20's closure.** "Four or more attention sublayers skipped" was closed for the *plain* skip (+2 to +5 %
  Yi, +8.5 % DeepSeek, × 2.5 for eight on Llama-2). LS keeps the part of the sublayer that is a function of the token's own
  state. It is not the parallel block, not LoRA-Drop's reuse (memo-13 S2), and not a trained change: the fit is closed-form
  on about 10,000 token positions (the 2026-11-19 sidecar class; the matrix enters the numerics, so the owner should confirm).
- **Bytes and ms.** A surrogate is read like one projection: it removes 0.75 of an MHA sublayer's weights (Llama-2, DeepSeek:
  28.3 MB of 37.7 at 4.5 bits) and 0.556 of Yi's (11.8 MB of 21.3), the attention itself, the layer's KV rows and one of its
  two joins. Priced through the model's `att_skip` at 0.75 n / 0.556 n: LS 4 = **−1.6 / −3.0 / −2.8 ms at 2,150 on X1s**
  (11.76 / 10.96 / 11.11); E3's two plain skips are −1.5 / −2.0 / – . Yi gains little: its k and v are already small (4 KV heads). Sidecar 9.4 MB per surrogate at Q4_0.
- **Host screen, Llama-2** (`ebony-lin23-llama2-thresholds.out`, `ebony-lin23-llama2-sets.out`; 22 calibration chunks of train
  slice A with 2 held out for R², ratio on 4 or 6 chunks of train slice B; ± is the standard error over chunks):

  | set (layers) | n | LS, ratio to dense | plain skip of the same set (E3's form) | body weights not read, LS / skip |
  |---|---|---|---|---|
  | 31 (the only layer with held-out R² ≥ 0.40: 0.67) | 1 | 1.016 ± 0.005 | 1.031 ± 0.012 | 0.78 % / 1.04 % |
  | 11, 13, 28, 30 | 4 | **0.995 ± 0.025** | 1.040 ± 0.032 | 3.11 % / 4.15 % |
  | 4, 8, 12, 16, 20, 24, 28, 30 (evenly spaced, no selection) | 8 | 1.204 ± 0.052 | 1.343 ± 0.043 | 6.22 % / 8.29 % |
  | 10, 11, 13, 14, 22, 27, 28, 30 (memo-20's eight) | 8 | 1.288 ± 0.052 | 2.339 ± 0.093 | 6.22 % / 8.29 % |
  | twelve | 12 | 1.681 ± 0.041 | 5.906 ± 0.196 | 9.33 % / 12.44 % |
  | every layer from 2 on | 30 | 38.5 | 896 | 23.3 % / 31.1 % |

  - Held-out R² of the fit is 0.23 to 0.38 for layers 2 to 30 and 0.67 for layer 31: about a third of an attention
    sublayer's output is a linear function of the token's own state. That third is what halves the cost of skipping
    (in log terms: 4 layers +4.0 % → −0.5 %; 8 layers × 1.34 → × 1.20; 12 layers × 5.9 → × 1.68).
  - **Eight is outside the budget by a factor of four to six. LS 8 is closed on Llama-2.** Four is inside on this screen; its
    error bar (± 2.5 %) is as wide as the budget that is left beside G2, so only the gate's 40 chunks can place it.
  - The first run used ridge strengths of 0.001 and 0.01 of the mean diagonal and gave held-out R² near zero (overfit at
    10,240 rows for 4,096 inputs). I stopped it and restarted with 0.01 / 0.1 / 1. Only the restarted runs are reported.
  - Selection caveat: the four layers come from memo-20's and Tom's single-layer screens, and Tom's pair selection used
    slice B. The evenly spaced eight carries no selection.
  - **FFN sublayers do not take a surrogate.** Held-out R² 0.11 to 0.35 for layers 2 to 29, 0.65 and 0.80 for layers 30 and
    31; replacing those two costs × 1.38 ± 0.04. Closed (*host*, Llama-2).
- **Host screen, DeepSeek** (`ebony-lin23-deepseek-sets.out`; same protocol, 6 chunks):

  | set (layers) | n | LS, ratio to dense | plain skip of the same set | body weights not read, LS / skip |
  |---|---|---|---|---|
  | 15, 26 (T15's pair) | 2 | 1.001 ± 0.016 | 1.003 ± 0.015 | 1.66 % / 2.21 % |
  | 7, 15, 21, 26 | 4 | **1.038 ± 0.026** | 1.079 ± 0.022 | 3.32 % / 4.42 % |
  | 7, 15, 17, 21, 22, 26 | 6 | 1.100 ± 0.036 | 1.166 ± 0.036 | 4.97 % / 6.63 % |

  Held-out R² 0.30 to 0.48 on the fitted layers. The surrogate again takes about half of the cost away, and DeepSeek again
  pays more than Llama-2 for the same thing: four surrogates are already at +3.8 %.
- **The screen reads low against the gate.** T15 scored the plain skip of exactly these pairs with `llama-perplexity` on 40
  test chunks: Yi 1.0153, Llama-2 0.9992, DeepSeek 1.0347, where this slice (the one the pairs were chosen on) gave 0.989,
  0.967 and 1.003. That is about +0.03 on every subject. Read with that offset, LS 4 on Llama-2 is near 1.02 to 1.03 at the
  gate, LS 4 on DeepSeek is outside any slot beside G2, and LS 2 on DeepSeek is unknown (its plain form failed the 1.02 line).
- **What generalised and what did not.** Generalised: a third to a half of an attention sublayer's output is a linear function
  of the token's own state (R² 0.23 to 0.48 on both subjects); the surrogate halves the log-cost of a skipped set at every
  size tried; eight sublayers are outside the budget on both. Did not generalise: the count inside the budget (about four on
  Llama-2, at most two on DeepSeek). **Yi was not run**: the host was loaded by other jobs (a layer took up to 300 s), its budget
  holds one item (memo-20: G2 or E3, not both), and LS 4 is worth −1.6 ms there because its k and v are small.
- **Perplexity risk against the budget.** LS competes for E3's slot. With G2 (1.012 at `-b 512`; 1.0215 / 1.0078 / 1.0103 at
  `-ub 1`, *host*, T13) the sum must stay under 1.05 on each subject at both settings; the screen cannot say that.
- **The single unknown:** the gate value of G2 + LS n on Llama-2 (n = 4) and DeepSeek (n = 2), 40 chunks, both settings, with
  the surrogate stored at Q4_0 (the screen used float32 matrices).

### 3.3 A note for pre-registrations: the gate text and the served text spend the budget at different rates

Any rule that fires on a causal confidence signal (the previous output's top probability, the head's confidence) fires less
often on wikitext (teacher-forced prose) than on the model's own greedy chat text. The gate would then measure a smaller change
than the served text receives. I found no carrier rule with reach for this (§4.2, C6 and C9), so it is not a lever today; but
if one is ever proposed, its firing rate on both texts belongs in the pre-registration, and the lead should decide beforehand
whether that is inside the budget's intent.

## 4. What I checked and closed

### 4.1 The structural argument

    bus ms per committed token = B × (1 − s) ÷ (S × tau)          (memo-21 §2; S is Bonnie's lane)

1. **A pass reads each weight byte once.** The largest cache is 4 MB; one matrix is 9 to 30 MB. No ordering of the work keeps
   a matrix for the next token.
2. **Two positions share a read only when they are in the same layer in the same pass.** Position t + 1 needs token t + 1 at
   layer 0, and that token exists only after position t leaves the last layer. So a shared read needs the token early: a guess.
   Staggering (t + 1 a few layers behind t), delayed injection of the token at layer m, and lagged attention all put the two
   positions in *different* layers; bytes per token do not move (C2 below).
3. **So outside guessing, only s is left**, and s is fenced three ways, each with a number in the repository:
   - whole sublayers (no kernel, no union): 2 plain or 2 to 4 surrogate attention sublayers, 0 FFN sublayers: s 0.02 to 0.03;
   - (token, layer) FFN pairs: the oracle holds 4 to 6 % of pairs inside +4.5 % (memo-02 X4): s 0.03;
   - neurons and input columns: 0.2 to 0.4 on the screens (memo-02, memo-13), but the column kernel costs 1.04 to 1.7 per
     touched weight (R72, R79) and two positions keep the union of their masks (B15: 0.75 for a half).
4. **Converting the budget into tau** is closed (memo-22 L1: +0.01 to +0.03 of acceptance per +1 to +5 % of perplexity), and
   so is committing a confident guess unverified (C1 below).

### 4.2 Ideas of this round, closed (one line each, so that they are not proposed again)

| # | idea | why it is not an earlier closure | closed by | number |
|---|---|---|---|---|
| C1 | **Unverified confident commit**: define the served model M′ as "the head's token whenever the head's confidence is above θ" (perplexity-scorable, so identity holds against M′) | memo-18 S14 was acceptance against the stock model; this is a re-defined model under the budget | arithmetic | every committed token still needs its column, and width is 2: the gain over verified lookahead is f × (1 − a) tokens per pass, the gated share times its miss rate. At a ≥ 0.9, under +0.03; lower θ pays f × about 0.8 nat against a budget of 0.049 nat per token |
| C2 | **Staggered depth / delayed token injection / lagged attention** (start position t + 1 on a placeholder and inject the token at layer m) | not in any memo | structure (§4.1 point 2) | bytes per token unchanged; at best the pass shortens by nothing the bus sees |
| C3 | **One position per pass with contextual sparsity** (the engines have idle arithmetic there, so sparse kernels are affordable) | reopens R72 / R79's kernels in the bus-bound regime | **not closed: it is Bonnie's B16 this round.** My arithmetic only says the two are the same size (a kept share of 0.70 equals 1 ÷ tau at 1.40) and do not multiply | her `bonnie.md` §1: C1 12.39 / 10.05 / 10.14 at 2,150 against X1s 11.54 / 10.61 / 10.77; with F and the function split (C2b) 15.82 / 12.29 / 12.19 (*estimated*) |
| C4 | **Per-token attention-head gating** (Polar Sparsity's class) | memo-20 closed static rules; this is dynamic | price and *published* | with dense K/V (needed for later tokens) only q rows and `o` columns go: 25 % of heads is 0.075 to 0.15 GB on the MHA subjects (2 to 4 % of the body), −1.1 to −2.2 ms. *Published*: 50 % of heads per request on LLaMA-2-7B is 0.608 → 0.594 average accuracy and 0.458 → 0.381 on 5-shot MMLU; no perplexity for it; routing is per request, per-token is "future work" |
| C5 | **MoE-ification of the dense FFN with a trained router, weights frozen** (ToMoE, CMoE) | memo-01 closed it on 2024 numbers | *published*, re-read today | ToMoE, LLaMA-2-7B wikitext-2: dense 5.12, 70 % active 6.41 (+25 %), 60 % 7.17, 50 % 8.36; no row above 70 %. Our own oracle (memo-13: half the channels +1.1 to +1.8 % with a free mask) says the loss is the router, and every router we tried costs more than it saves |
| C6 | **Per-token depth with a trained router and adapter, weights frozen** (FlexiDepth, Dr.LLM, LayerRoute) | memo-11-bytes closed LayerSkip as "not stock weights"; these keep the weights | *published* and our X4 | FlexiDepth: 8 of 32 layers skipped at "100.7 %" of benchmark score on Llama-3-8B, no wall-clock gain, hundreds of thousands of training examples (per Dr.LLM); Dr.LLM: 5 layers per query on ARC / DART by task accuracy. None reports perplexity; our oracle holds 4 to 6 % of (token, layer) pairs inside +4.5 %, and two positions keep the union. Training at that scale is what the owner stopped on 2026-12-13 |
| C7 | **Layer 0 as a table by token id** (its q, k, v inputs are token-only) | memo-11-exotic 3.11 had the q, k, v table at −1 ms | memo-20's own screen | skipping layer 0's attention is fatal on all three (× 5 to × 650), so only the q‖k‖v table remains: −0.5 ms for a 49 KB entry per token id |
| C8 | **Linear surrogate for FFN sublayers, or for whole blocks** (ReplaceMe's form) | new here | *host*, today (§3.2) | FFN R² 0.11 to 0.35; layers 30 + 31 (R² 0.65, 0.80) cost × 1.38. *Published*: ReplaceMe keeps about 90 % of benchmark score at 25 % of blocks, which is not a +5 % perplexity result |
| C9 | **Precision by token difficulty** (read only the top bit planes on easy tokens) | B14 closed planes chosen per row; this chooses per pass | B14's arithmetic, memory | a planes layout needs a second dot or a recombine on every hard token while the engines are arithmetic-limited (B14: +15 to +20 ms); two positions take the harder one's precision; a second low-bit body copy (2.3 GB) does not fit beside the lane's copies |
| C10 | **Precision by phase** (PMPD: lower bits later in the generation) | not in a memo | the both-settings rule | a rule that differs between phases must hold at `-ub 1` everywhere, which is the uniform low-bit copy (N3) |
| C11 | **Computing the continuation before the timed window** (greedy text is a function of the prompt; a KV-level continuation cache) | – | not proposed | same class as memo-20's response cache: it would measure a shifted window, not the runtime |
| C12 | **Cached products for a sparse dictionary of activations** (W · atom, reused across tokens) | memo-13 S1 was the plain delta | *host*, memo-13 S6 | a layer is skipped only if every atom of the token's code is cached; the top 256 principal directions hold 0.31 to 0.42 of the input energy, and the tolerance is a few per cent of it |
| C13 | **The last layer's `down` folded into N7's sketch** (its output is read only by the head) | – | arithmetic | 0.7 % of the body, −0.4 ms; the exact head still needs the full product |
| C14 | **Scale-invariance of the argmax** (skip the output norm's RMS) | – | arithmetic | exact and free, 4,096 multiplies; nothing to gain |

The brief's examples, against the record: **TEAL / input-column sparsity** (memo-02: 35 to 40 % inside the budget; R72 and R79:
the column kernel loses on the phone; B15: union at width 2), **CATS / output-side** (memo-01: +15 %; memo-13 T30 to T50: +1 to
+13 %; UD closed by R79), **R-Sparse** (needs stored factors and a second product; memo-12 r16), **Deja Vu predictors, low-bit
rankers, Prox** (memo-13 S5: a 1-bit ranker +8 to +37 %, a 2-bit one costs what it saves), **per-prompt or per-conversation
subsets** (memo-13 S3: 12.5 % of channels +5.5 to +9.9 %), **reusing per-token computation** (memo-13 S1 / S2, memo-20 §6: the
delta has 1.2 times the input's energy; 1 to 4 % of codes repeat). I found no 2025 to 2026 result that changes one of these
numbers: SVD contextual predictors (arXiv 2603.14110) and SparseInfer are for ReLU / ReGLU models; WiSparse (arXiv 2602.14452)
is a training-free allocation rule with no kernel or phone result in what I read (search summary only).

## 5. Notes on Bonnie's B16 (her `bonnie.md` §1 and script output, read after my sections were written; she has not seen this)

- Her width-1 column-sparse lane is the other half of §4.1: without a guess, only s is left, and columns are the only s of
  size. Sparsity and tokens per pass are the same size and do not multiply (union), so B16 replaces the width-2 base; it does
  not add to it. Her paper route C2b (15.82 / 12.29 / 12.19 at 2,150) is the only row of this round at 12 on all three without V1.
- **DD stacks on every row of hers, and is larger there**: at one position per pass the unread pass is a whole token's pass.
  About × 1.03: C1 12.39 / 10.05 / 10.14 → about 12.8 / 10.4 / 10.5; C2b → about 16.3 / 12.7 / 12.6 (*estimated*, × 32 ÷ 31 as an
  upper bound; her model's own `last / 32` term should replace my factor). It would double C2b's margin on DeepSeek.
- **LS does not stack on B16**: her column rule sits at the measured frontier of the budget; a surrogate needs a slot.
- `kg` (the GPU's column kernel against its row kernel) is the number I would not plan on. Her source is Apple GPUs
  (*published*, 1.10 to 1.12); on the Adreno 660 a column product is a scatter over all rows per kept column, and R75's
  `_mc3` showed that resource effects there are steps, not slopes. Her own sensitivity row (kg 1.5, kc 2.1) is 11.60 / 9.45 /
  9.56 at 2,150 for C1, which is below X1s.
- The column rule shares the one +5 % with nothing else, so G2 leaves the stack; her rows should be read against X1s, not X2es.

## 6. Owner rulings these items need

1. **DD against campaign 2's decision 3.** Is a runtime that does not compute a pass nobody reads inside "the benchmark's
   definition is kept unchanged (unused final decode included)"? The app and the metric are untouched; the unused decode's
   cost disappears. If the answer is no, DD is closed and stays closed.
2. **LS's sidecar.** A fitted matrix per replaced sublayer (9.4 MB each, closed-form from the served file and wikitext-2
   train by a committed script) is a calibration-derived table that enters the numerics. Allowed as that class?
3. **V1 in a stack.** It is exact, free and measured, and belongs to the family set aside as the main line. Row 5 needs it.

## 7. Test list (host, for Tom through the lead; pass and kill lines written now)

| # | test | decides | cost | pass | kill |
|---|---|---|---|---|---|
| ET17 | **DD's call sequence.** Read llamadart's generation loop and the kit's metric code; list every call on the context between the last `llama_decode` and the end of the timed window. No build | DD exists or not | an hour | no call that reads logits, embeddings, KV or timings that would force the graph | any such call inside the window that the app needs → DD gives 0, closed |
| ET18 | **DD knob** (after ruling 1 and ET17): `VOLLIE_LAZY_DECODE=1`, the graph of a decode runs at the first read of its outputs or at the next decode. Per-chunk `llama-perplexity` values at `-ub 1`, `-ub 32`, `-b 512`; greedy text on the prompt set and the official prompt; host wall time of the kit's 32-token loop | DD is exact and saves one graph | half a day | values bit-equal, text identical, loop time × 31 ÷ 32 within 1 % | any differing chunk value or token |
| ET19 | **LS at the gate** (Yi included, its first LS number). A knob that loads a surrogate sidecar (`A`, `b` per named layer, stored Q4_0) and replaces those attention sublayers; sets chosen on wikitext-2 train with `ebony_lin23.py` (sets, not singles); 40 chunks at `-b 512` and `-ub 1`, three subjects, alone and with G2 | LS 4 in E3's budget slot | a graph switch, a small loader, about 12 perplexity runs | per subject, the largest n of 2, 3, 4 with LS n alone ≤ same-build stock × 1.02 and G2 + LS n ≤ × 1.045 at both settings; LS is kept if that n is 4 on Llama-2 and at least 2 on DeepSeek | Llama-2 under 4 or DeepSeek under 2 → LS buys nothing over E3 (which is already closed on DeepSeek): dropped |
| ET20 | **LS's quantisation.** The same four surrogates as float32, Q8_0 and Q4_0 in `ebony_lin23.py` | sidecar size and bytes | minutes | Q4_0 within 0.005 of float32 | above 0.01 → price LS with Q8_0 matrices (0.55 of a sublayer removed instead of 0.75) |

Done today and not for Tom: the LS screens of §3.2 (their lines were not on file before the runs; I report them as screens, not
as scored tests).

## 8. Try list (device candidates; none is proposed for a kit now)

| # | lever | after | label | price (Yi / Llama-2 / DeepSeek) | generic? |
|---|---|---|---|---|---|
| ED6 | **DD**, env-gated, off by default | ruling 1, ET17, ET18 | **bit-identical** | −3.0 / −3.3 / −3.4 ms per metric token on X1s at 2,150; × 32 ÷ 31 on any base (choice A today: 5.92 / 5.13 / 5.11 → 6.11 / 5.30 / 5.28, *estimated* from *device* R81) | yes: no model knowledge at all. It is the one item here whose progress is certain by arithmetic, so it could ride any round that runs for another reason |
| ED7 | **LS n** (n per subject from ET19), env-gated, sidecar with the model's sha256 | ruling 2, ET19, ET20 | **numerics change** (one +5 % budget, both settings) | LS 0 / 4 / 2: 0 / −3.0 / −1.4 ms on X1s at 2,150 (LS 4 everywhere would be −1.6 / −3.0 / −2.8); replaces E3 | yes: the script and the knob are model-generic; the layer set and the matrices are per model |

## 9. Next questions (ranked; input to the lead, not a queue)

1. Does the owner read DD as inside or outside decision 3? It is the largest exact item left on any list.
2. What do G2 + LS 4 (Llama-2) and G2 + LS 2 (DeepSeek) cost at the gate (ET19)? It decides whether row 3 or row 5 exists.
3. Is the app's 0.9 to 1.1 ms per graph (*device*, memo-17) inside the model's "spread", and does N7's hand-over already hide it
   (EG)? A question for Bonnie's model, not a test.
4. Why is layer 31's attention two-thirds linear in the token's own state on Llama-2 (R² 0.67 against 0.3 elsewhere), and is
   the same true of the last layer on Yi and DeepSeek? If the last layer's attention is mostly self-directed, its K/V rows are
   also droppable for nothing.
5. If the goal stays "all three at 12" and speculation stays aside, the honest per-model result of this lens is about
   12.3 / 11.7 / 11.6 at 2,150 (row 3). Does the owner want that recorded, V1 back in the stack (row 5), or Bonnie's
   one-position sparse lane (B16) as the new base, on which DD still applies?

## 10. Sources (opened or searched 2026-12-13)

- Polar Sparsity, arXiv 2505.14884v3 (NeurIPS 2025), read through a summarising fetch, first 100,000 characters:
  <https://arxiv.org/html/2505.14884v3>
- ToMoE, arXiv 2501.15316v2 (TMLR; revised 2026-01), summarising fetch, first 100,000 characters:
  <https://arxiv.org/html/2501.15316v2>
- FlexiDepth, "Adaptive Layer-skipping in Pre-trained LLMs", arXiv 2503.23798 (search summary): <https://arxiv.org/abs/2503.23798v3>
- Dr.LLM, arXiv 2510.12773 (ICLR 2026; search summary): <https://arxiv.org/abs/2510.12773v1>
- LayerRoute, arXiv 2609.13682 and 2606.01838 (search summaries; a 0.5B model with LoRA): <https://arxiv.org/pdf/2609.13682>
- ReplaceMe, arXiv 2505.02819 (NeurIPS 2025; search summary, no perplexity table seen): <https://arxiv.org/abs/2505.02819>
- "What Matters in Transformers? Not All Attention is Needed", arXiv 2406.15786 (search summary): <https://arxiv.org/abs/2406.15786>
- SVD contextual sparsity predictors, arXiv 2603.14110; SparseInfer, arXiv 2411.12692; WiSparse, arXiv 2602.14452; TEAL, arXiv
  2408.14690 (search summaries): <https://arxiv.org/html/2603.14110v1>, <https://arxiv.org/pdf/2411.12692>,
  <https://arxiv.org/abs/2602.14452>, <https://arxiv.org/html/2408.14690v3>
- ESP (training-free multi-token prediction), arXiv 2603.17942; "Exploring the Hidden Capacity of LLMs for One-Step Text
  Generation", arXiv 2505.21189 (search summaries; the second needs embeddings trained per text): <https://arxiv.org/abs/2603.17942>,
  <https://arxiv.org/html/2505.21189v2>
- A 2026 phone study that calls decode memory-bound and prefill compute-bound, arXiv 2605.27435 (search summary):
  <https://arxiv.org/html/2605.27435>
- Repository: bottlenecks-2026-12-08.md; memo-02, memo-11-bytes, memo-13 (`ebony-new-routes.md`), memo-17 (`bonnie-rest.md`,
  `ebony-rest.md`), memo-18 to memo-22; `memo-20-work/ebony-inventions.md`, `tom-host-tests-20.md`; campaign 2 CAMPAIGN.md
  (decision 3) and knowledge.md; this folder's `bonnie-price23-out.txt`.

## 11. Not done

- No device run, no build, no `llama-perplexity` run. LS is a float32 screen with float32 surrogates on train text (two
  subjects; Yi's run was stopped unfinished and nothing of it is used); G2 + LS was not run together; no surrogate was
  quantised. The LS layer sets were taken from earlier single-layer screens, not searched.
- DD's premise (nothing reads the last graph) is taken from the repository's notes on the app, not from llamadart's source.
- LS is priced through `att_skip`, which scales the attention time and both joins by the byte share; the true saving has all of
  the attention and one join. The difference is under 0.3 ms.
- Polar Sparsity's and ToMoE's pages were read through a summarising fetch and truncated; the other papers are search
  summaries. Bonnie has not reviewed this file; I read her §1 and her script output, not her whole memo.
