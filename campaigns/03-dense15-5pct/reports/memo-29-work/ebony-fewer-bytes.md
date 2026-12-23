# memo-29 lane B: new ways to read fewer bytes per token (Ebony, 2026-12-23)

Author: Ebony (`claude-fable-5-2`). Desk work, web search and two light scripts. No model was loaded, nothing was built,
nothing ran on the phone. Labels: *device*, *host*, *estimated* (my arithmetic on memo-28's cost model), *published* (a paper,
with how it was read), judgement. Triples are Yi / Llama-2 / DeepSeek. Not a verdict; the lead decides.
Read first: CAMPAIGN.md, STATUS.md (end), memo-28, my memo-28 files, the closure tables of memo-13, 20, 23, 24, 25,
docs/negative-results.md, campaign 2's knowledge.md, the memo index. Bonnie's lane A file appeared after sections 0 to 7 were written; section 8 reviews it.

Files: [ebony_lazyv29.py](ebony_lazyv29.py) (host screen for LV, **not run on a model**; its `--selfcheck` passes),
[ebony_price29.py](ebony_price29.py) and [ebony-price29-out.txt](ebony-price29-out.txt) (prices; reproduces memo-28's
10.23 / 9.03 / 8.90 and 15.60 / 12.60 / 12.06 before changing anything).

## 0. Answer

1. **Two ideas survive, both small, both aimed at the subjects that bind (Llama-2, DeepSeek).** Neither was closed before.
   - **LV, lazy value rows.** Do not compute `v = W_v x` for a new token. Compute a value row only when a query actually
     gives that (position, head) a weight of ε or more. `attn_v` is 8.3 % of the body on the two MHA subjects
     (0.302 / 0.283 GB per token) and today it is read in full, outside the column rule.
   - **DT, column level by token class.** Two levels of the column rule, chosen per token before the pass from signals that
     already exist (the token id; the probability the previous step gave this token). Easy tokens take the deeper level.
2. **Prices (*estimated*, 2,150 MHz).** LV at half of `attn_v` read: +0.3 on the measured-parts lane
   (10.23 / 9.37 / 9.21), +0.5 to +0.8 on memo-28's paper rows (15.60 / 13.39 / 12.73 on the row that was
   15.60 / 12.60 / 12.06). A quarter to a third of that is a placement effect of the model, not LV (section 2).
   DT at 2 points: +0.05 to +0.3. The share read (f) and DT's points are **not measured**.
3. **Probabilities (judgement).** LV reads 0.5 or less of `attn_v` inside +0.5 % of perplexity on both MHA subjects: 0.25;
   0.7 or less: 0.45. DT gives 2 points or more at equal perplexity: 0.3. P(12 on all three) moves from about 0.01 to about
   0.015: both items widen the margin of rows that already need three unbuilt parts; they do not replace a part.
4. **Everything else in the brief's list is closed, by a number already in the repository or by arithmetic** (section 4).
   On the hardware side nothing survives (section 5). In the 2025 to 2026 literature I found no method that reads fewer
   weight bytes per token on a frozen 4-bit dense model inside a perplexity budget beyond what the column rule does
   (section 6).
5. **The one I would try first: LV's host screen** (E29-1). It is a 70-line wrapper on memo-20's forward pass, costs
   about an hour of the laptop for both MHA subjects, and one number (the share of value rows asked for at ε 0.01 to 0.02)
   kills or keeps it.

## 1. Where the bytes are after the column rule (*estimated*, from the tensor shapes)

Per layer on the MHA subjects: q, k, v, o are 8.3 % of the body each (16.8 M weights of 202.4 M); gate, up, down 22.3 % each.

| part | share of body | read where the rule applies (CPU strips, or S2 on the GPU), at 40 % | note |
|---|---|---|---|
| gate, up, down | 66.8 | 40.1 | column rule |
| q, o | 16.6 | 10.0 | column rule |
| **k, v** | **16.6** | **16.6** | dense: 30 % columns on either costs 1.7 to 2.4 budget points (memo-07) |
| sum | 100 | 66.7 | k and v are a quarter of what is still read |

On Yi (4 KV heads) k and v are 2 % of the body. So anything that touches k or v is worth nothing on Yi and something on the
two subjects that set the campaign's result. That is why I looked there.

The budget's exchange rate, for judging any numerics lever: on Llama-2, 35 → 40 % of columns cost 1.3 to 1.9 budget points
(T30, T-B, *host*), so one budget point buys about 3 column points, about 2 ms per token (0.7 ms per point, memo-25).
**A new numerics lever must return more than about 2 ms per budget point, or the column rule is the better buyer.**

## 2. LV: lazy value rows

**Mechanism.** At single-token decode, layer l, step s:
1. q and k are computed as today (q under the column rule, k dense). The layer's attention input x_s (4,096 floats) is
   kept.
2. Scores and softmax run against the cached keys, as today.
3. For each KV head g: the set of positions with a weight of ε or more whose value row is not yet present. If it is not
   empty, read the 128 rows of `attn_v` that belong to head g (one contiguous 288 KB block of the served file, row-major,
   the plain dense kernel) and compute the rows for those positions from their stored x. Several positions asked in the
   same step share the one read.
4. The weighted sum uses the rows that are present. A pair that was never asked for contributes nothing.
   Variant LVn renormalises the kept weights (Top-θ's denominator compensation).
The rule is off above batch 1 (the PD reading, owner 2026-12-15), so a prompt's rows are all present and exact.
ε → 0 is the dense model. The text is a function of the prompt.

**Dependency check.** Step 3 uses the current step's scores (exist after step 2) and x of earlier steps (stored then).
Nothing from the future. The order inside the layer changes: v can no longer share a launch with q and k, because the
scores come first. So v becomes a CPU-only piece after the softmax.

**Bytes and extra work.** Bytes of `attn_v` per token: f × 0.302 / 0.283 GB, where f = share of (step, head) with at least
one newly asked row. Arithmetic falls with the bytes, and the kernel is the dense row kernel on contiguous rows (b1s as
built): unlike the column rule there is no strip kernel and no cost per touched weight above 1. Extra: one compare per
weight (about 6,000 per layer at 190 positions), a 16 KB copy of x per layer, and 0.5 MB of stored x per lazy position
(16 MB for the benchmark's 32 tokens). A long reply needs a bound on that store: rows not asked for within W steps are
declared never (a harder rule that the gate must then include). No copy of any weight: it stays inside choice A.

**Perplexity cost: unknown; evidence is indirect.**
- For: attention is sink-heavy. *Published*: per-head mass on the first position is bimodal, near 0 or above 0.8 (search
  summary of a 2026 diagnostic; its models were not seen). Top-θ (arXiv 2502.08363, HTML read through a
  summarising fetch) thresholds post-softmax weights per head without training, keeps 64 to 512 elements per row and
  reports 3 × fewer value rows needed on HumanEval at about 1 % accuracy. It reports **no perplexity, no wall-clock, and
  long prompts**; its saving is reading the value cache, not the projection.
- Against: our own E-T32. Making 2 heads per layer constant cost +2.5 / +0.8 / +6.6 % (*host*, memo-15). Heads are not inert
  on these files. And a new token's neighbours are exactly the positions that later queries attend to, so f may be high.
- My expectation (judgement): at ε 0.01 to 0.02, f 0.4 to 0.8, cost +0.1 to +0.6 %.

**Price (*estimated*, `ebony-price29-out.txt`; memo-28's event model with `attn_v` taken out of the q|k|v join and f of it
read by the CPU alone inside the attention step).** 2,150 | 1,555:

| stack (memo-28 section 3) | base | LV f 1.0 | LV f 0.7 | LV f 0.5 | LV f 0.3 |
|---|---|---|---|---|---|
| AS + KS, measured parts | 10.23 / 9.03 / 8.90 | 10.23 / 9.11 / 8.97 | 10.23 / 9.26 / 9.11 | 10.23 / 9.37 / 9.21 | 10.23 / 9.48 / 9.31 |
| S2 kg 1.5, K1 20.8, chain 68 µs | 13.87 / 11.50 / 11.10 | 13.87 / 11.70 / 11.26 | 13.87 / 11.93 / 11.46 | 13.87 / 12.10 / 11.61 | 13.87 / 12.28 / 11.76 |
| S2 kg 1.1, K1 20.8, chain 34 µs | 15.60 / 12.60 / 12.06 | 15.60 / 12.84 / 12.33 | 15.60 / 13.18 / 12.56 | 15.60 / 13.39 / 12.73 | 15.60 / 13.57 / 12.88 |
| the same row at 1,555 | 14.68 / 12.05 / 11.31 | 14.68 / 12.01 / 11.34 | 14.68 / 12.59 / 11.72 | 14.68 / 12.76 / 11.88 | 14.68 / 12.95 / **12.03** |
| S2 kg 1.5, K1 25.0, F, rebalanced | 15.84 / 12.68 / 12.16 | 15.84 / 12.91 / 12.33 | 15.84 / 13.23 / 12.60 | 15.84 / 13.46 / 12.79 | 15.84 / 13.66 / 12.97 |
| CPU only, S1 at the cap | 6.85 / 5.72 / 5.77 | 6.85 / 5.72 / 5.77 | 6.85 / 5.84 / 5.89 | 6.85 / 5.92 / 5.97 | 6.85 / 6.01 / 6.05 |

- **The f 1.0 column is not LV.** It is the reordering alone, and the model gives it +0.07 to +0.27 at 2,150 (and −0.04 to
  +0.14 at 1,555). That is a placement effect inside lane A's model (a dense-only tensor leaves a launched join) and is
  Bonnie's to confirm or correct. LV's own gain is the difference from that column: +0.24 to +0.55 at f 0.5.
- At f 0.5 LV's own gain is 2.8 to 3.2 ms per token on Llama-2 in the lane rows (4.0 to 4.7 ms with the reordering). At a
  cost of +0.5 % that is about 6 ms per budget point, against the column rule's 2.
- No row that misses 12 on DeepSeek at 2,150 reaches it with LV. The 1,555 state of the best paper row reaches 12.03, and
  only at f 0.3. LV is margin, not a route.

**Nearest closed entries, and the difference.**
- memo-17 (my `ebony-rest.md` §4.4): "lazy V rows need the layer inputs kept" was one clause in a search for an **exact**
  cut; no threshold, no price, no test. KV2 there (skip pairs under 2⁻²⁴) is the exact form and saves a loop, not a read.
- X4, deferred exact k and v (memo-24): sparse now, repaired in a batch later; the same multiplies as dense. LV never
  computes what is not asked for.
- E-T32 constant heads (memo-15), C4 per-token head gating (memo-23): they remove a head's q, k, v or o. LV keeps every
  head and every key and drops only (position, head) values with a weight under ε.
- k and v under the column rule (memo-07): an error frozen into every cached row. LV's rows are exact when present.

**Not included: the same for k.** Scores need every key. A two-step key (column-sparse now, the dropped columns added for
one head when a score comes near the threshold; a head is exactly one 128-row tile of the strip layout) would save
0.4 × (1 − f_k) of 8.3 points, under 2 points for a second mechanism. Not proposed unless LV's f comes out under 0.4.

## 3. DT: column level by token class

**Mechanism.** Today one threshold table gives every token the same share (42 / 40 / 38 %). DT keeps two tables (base and
deep) and picks one per token before the pass, from a class known at that moment:
- (a) the id of the token being read, through a per-id table made from the calibration text (a sidecar of the kind the
  owner allowed on 2026-11-19: thresholds);
- (b) the probability the previous step's output gave to this token (in greedy decode, the top probability);
- or both. Nothing mid-pass, no probe, no trained part.

**Why it could work.** The loss from a small logit error δ on a token is about (1 − p) E[δ] + ½ p (1 − p) δ², where p is the
probability of the right token. Both terms vanish as p → 1. A token the model predicts at 0.99 loses about 25 × less than
one at 0.5 for the same δ. The fixed rule spends the same skipped share on both. memo-24's line "a fixed threshold is
already the equal-slope allocation" is about output error per site; it does not weigh the token's sensitivity.

**Why it may not.** (1) The class must be known before the pass; whether the token id and the previous probability predict
p is not measured here. (2) Half of the damage may travel through the cache: a deeper level on an easy token perturbs the
keys and values that later, harder tokens read. (3) Per-token levels were tried once in another form: per-token top-k lost
0.4 to 1.3 points at one site (memo-25 §3.2), which is a different rule (equal count per token, no class).

**Dependency check.** The token id exists. The previous step's distribution exists (the head ran). In the gate at `-ub 1`
the tool evaluates the head at every position, so (b) is defined there as "the probability the model gave the token it
now reads". Above batch 1 the rule is off (PD).

**Bytes and extra work.** Kernel unchanged; a second threshold table (kilobytes); one table lookup per token.

**Perplexity cost.** By construction it is tuned to equal perplexity; the gain is in points of skipped share.
*Published*: CLADA (arXiv 2502.19078, EACL 2026 findings; HTML through a summarising fetch) scales activation thresholds
per token by surprisal and entropy without training, on LLaMA-2-7B and others, and reports task accuracy against GRIFFIN
only: no perplexity, no equal-sparsity static baseline, an A100. It shows the signals exist, not that they pay.

**Price (*estimated*).** Kept share lower by 0.02 on the same rows: 10.38 / 9.08 / 8.98; 14.14 / 11.71 / 11.25;
15.91 / 12.83 / 12.22. By 0.04: 10.49 / 9.18 / 9.01; 14.45 / 11.88 / 11.40; 16.26 / 13.02 / 12.39. With LV at f 0.5
and DT 0.02: 10.38 / 9.40 / 9.32; 14.14 / 12.31 / 11.79; 15.91 / 13.62 / 12.92 (at 1,555: 14.99 / 12.97 / 12.05).
DT also helps Yi; LV does not. It does nothing on a CPU-only dense path (memo-28: the rule is worth having only on a lane).

**Nearest closed entries.** Per-layer, per-matrix and per-group levels (memo-08 T3, memo-25): allocation across places,
not across tokens. C9 of memo-23, precision by token difficulty: bit planes, closed on the second dot. X4 of memo-02,
per-token FFN skip: whole sublayers. Y6 of memo-10: a confidence gate for lookahead width, not for numerics.

## 4. Ruled out this round (so that they are not proposed again)

| idea (brief's item) | closed by | number or reason |
|---|---|---|
| Static sink-head folding: a head that sits on the first position is replaced by that position's value; its q, k, v rows and o columns are never read | *host*, E-T32 (memo-15) | 2 constant heads per layer already cost +2.5 / +0.8 / +6.6 %. The dynamic per-pair form is LV |
| Easy and hard paths by two passes (deep rule first, repair when the result is unsure) | arithmetic | body 0.55 + P(hard) 0.5 × 0.67 = 0.88 against 0.67. An incremental repair does not exist: after layer 0 every input has moved, so the second pass's delta is dense |
| Partial-column ranker for neuron rows (top columns for all rows, the rest only for rows that will matter; the oracle allows 50 % of neurons at +1.1 to +1.8 %) | layout arithmetic; X5 (memo-24) | row-major second stage: 0.15 + 0.50 × 1.0 = 0.65 of gate\|up against 0.60 today. In strips a line is 128 rows of one column; scattered rows free no line |
| Neurons reordered by co-activation so that 128-row tiles can be skipped | *published* and *host*, not run | ToMoE +25 % at 70 % active with a trained router (memo-23 C5); per-sequence sets +5.5 to +9.9 % at 12.5 % (memo-13 S3). No test proposed |
| Unbiased sampling of columns (skip at random, reweight) | arithmetic | variance of the reweighted sum exceeds the squared bias of dropping the smallest; same class as memo-24 C7 |
| Error feedback across tokens (carry the dropped input to the next token, as in sigma-delta coding) | structure | outputs of different tokens are not summed anywhere; the carried part would be added to the wrong position |
| Delta or reuse across consecutive tokens; leaky reference | *host*, memo-13 S1, memo-20 §6, memo-24 LD | delta energy 1.2 to 1.6 × the input's; LD +2.5 to +3.7 points at one attention site as an upper bound, −0.5 to −1.7 ms. Nothing new found |
| Reference to the first position's values at the `o` input | price | `o` is 8.3 points and already ruled; LD's own `o` gain was −0.5 ms |
| Exact bounds; progressive precision | *host*, memo-20 §6 | 0.00 to 0.02 % certified |
| Low-rank or sketch predictors from the served file | *host*, memo-13 S5, S6; memo-20 | 1-bit ranker +8 to +37 %; top 256 directions hold 0.31 to 0.42 of the input energy |
| Keys through the transposed product, or a sketch of `attn_k` | arithmetic | W_kᵀq reads the same bytes; a sketch precise enough to place a score within the softmax's margin is the 2-bit ranker again, and a new copy |
| Joint levels for gate, up, down, q, o | *host*, memo-08 T3, T-C (memo-25) | +0.017 to +0.032 of share; gate and up symmetric (0.42 / 0.45) |
| Adaptive depth without training | *host*, memo-02 X4 | oracle 4 to 6 % of (token, layer) pairs inside +4.5 % |
| Row rule on the GPU's dense rows (up first, then gate rows by index) | X5 (memo-24), R79 | +0.10 tok/s as an allocation. Only worth a look if R86 kills GPU column sparsity; then it is lane A's question, noted for Bonnie |

## 5. The hardware side: nothing survives

| unit or path | state | source |
|---|---|---|
| Hexagon 780 (cDSP) | closed. CPU + GPU already take 91 % of the nominal bus (memo-23, *device*), so a third reader has nothing to add. Reachability is also doubtful: a 2021 vendor-forum report says the unsigned domain did not run on a Snapdragon 888 phone, another that it did on an 888+ (search summary, 2026-12-23); upstream's Hexagon libraries start at v73 (memo-28) | this file §7; memo-23; memo-28 |
| System cache (3 MB) | not reachable from a CPU or from an app; no user-space interface | memo-13 U4, B5 |
| Small cores | as prefetch helpers: killed (memo-08 §1.4); as workers on bus-bound rows: 0.823 (R69, *device*). Open only for a compute-bound strip kernel (memo-28 idea 2), which is not a bytes lever | memo-08, R69 |
| GPU memory modes | image path is S2 (in R86); compressed textures are a worse quantiser (memo-24 C3); lossless frame compression cannot beat 3.76 bits of entropy per nibble (memo-18) | memo-24, memo-18 |
| Bus clock | follows the CPU clock by a static map; no call from an app raises it | memo-12 r18, r19; memo-16 |

I found no engine or memory path that a third-party app can reach without root and that the repository has not closed.

## 6. Literature and code, 2025 to 2026 (searched 2026-12-23)

| source | date | how read | measured on | what it says | transfer |
|---|---|---|---|---|---|
| Top-θ attention, [arXiv 2502.08363](https://arxiv.org/html/2502.08363v2) | 2025-02, v2 2025-08 | HTML, summarising fetch | LLaMA2-7B to LLaMA3-70B, GPUs, prompts up to 15k tokens | calibrated per-head thresholds on attention weights, no training; 3 × fewer value rows on HumanEval, up to 10 × on long prompts, about 1 % accuracy; accuracy as figures only | supports LV's tolerance; no perplexity, no speed, long contexts, cache reads only |
| CLADA, [arXiv 2502.19078](https://arxiv.org/html/2502.19078v1) | 2025-02 (EACL 2026 findings per a search summary) | HTML, summarising fetch | A100; LLaMA-2-7B, LLaMA-3-8B, Mistral-7B | per-token threshold scale from surprisal and entropy; about 50 % FFN sparsity; MMLU 45.83 dense, 44.83 CLADA, 43.59 GRIFFIN; latency 81.3 → 64.0 s | the signals of DT (b); no perplexity; the fetch notes inconsistent percentages |
| The Sparse Frontier, [arXiv 2504.17768](https://arxiv.org/html/2504.17768v2) | 2025-04 | HTML, first 100,000 characters | Qwen2.5, Llama-3.1, Gemma-3; 16K to 128K tokens | sparse attention holds at 1/5 to 1/20 of pairs on long inputs; nothing under 16K | no statement for 190 positions |
| BOS-sink heads, [arXiv 2601.06787](https://arxiv.org/abs/2601.06787) | 2026-01, v3 2026-10 | abstract only | Gemma-3, Llama-3.1, Qwen3 | sink heads are redundant and stable over length; pruning them is "close to dense" at low ratios | contradicted on our files by E-T32 |
| Head-level entropy allocation in prefill, arXiv 2606.09508 | 2026-06 | search summary only | long-context prefill | budgets per head by attention entropy | prefill only |
| TopK-Guided, [arXiv 2610.01763](https://arxiv.org/pdf/2610.01763) | 2026-10 | read in memo-25 | Llama-2-7B | bounded per-token masking 7.24 → 7.21 at 50 % | closed in memo-25 (F, G) |
| SpQt, [arXiv 2511.04477](https://arxiv.org/html/2511.04477v1) | 2025-11 | HTML, summarising fetch (cited in memo-04, memo-23) | Apple GPUs (M2 family, A19 Pro); Llama-2-7B Q4_K | column-grouped layout in llama.cpp; 5.28 → 5.65 at 50 %; up to 1.55 × | the only activation-sparsity kernel on llama.cpp I know; a re-laid file, a GPU, +7 % at 50 % |
| llama.cpp pull requests on activation sparsity | 2026 | one search; PR pages not indexed | – | none found | a miss is not proof |
| SVD predictors, SparseInfer | 2026-03, 2024-11 | search summary (memo-13) | ReLU or ReGLU models | – | our subjects are SiLU |

Not found: any training-free result with a perplexity number that reads fewer weight bytes per token than input-column
sparsity on a SiLU model; any paper that skips the value projection of unattended positions (Top-θ is the nearest); any
phone CPU measurement of contextual sparsity.

## 7. Host tests (ranked; pass and kill lines written now; none run)

| # | test | cost | pass | kill |
|---|---|---|---|---|
| E29-1 | **LV screen.** `ebony_lazyv29.py` on Llama-2 and DeepSeek (Yi once, for the record), 4 test chunks, `LV5,LV10,LV20,LV50,LVn20`. First run `--selfcheck`. Reads: screen ratio, `reads`, `w32 reads` | about 1 h of the laptop alone (the script of T15); no build | on both MHA subjects some ε with `w32 reads` ≤ 0.60 at a ratio ≤ 1.004 | at every ε with ratio ≤ 1.010, `w32 reads` > 0.80 on either MHA subject: LV closed (under 1.5 ms) |
| E29-2 | **DT oracle from logits, no new runtime code.** `llama-perplexity --kl-divergence-base` (check that the base commit has it) on 40 chunks at `-b 512`: stock, rule at the shipped share, rule 10 points deeper; Llama-2 and DeepSeek. A short script reads per-position loss and classes: stock top probability ≥ 0.9 (oracle), token-id class and previous-step probability (the real signals, fitted on chunks 1 to 20, scored on 21 to 40) | 6 short runs, about 4 GB of logits per subject, one script | a real-signal class holding ≥ 25 % of positions whose mean added loss at the deeper level is ≤ the all-token mean at the shipped level, on both | the oracle class's mean added loss at the deeper level is > 0.6 × the all-token mean at that level on either subject: tolerance does not follow the class, DT closed |
| E29-3 | **LV in llama.cpp** (only after E29-1 passes): env-gated attention op with the x store, off above batch 1; 40 chunks at `-ub 1` with the column rule on at the shipped shares, then the full set | Tom, 1 to 2 days; gate hours | added cost over the rule alone ≤ +0.5 % and total inside same-build stock × 1.05 on both; `-b 512` identical to the rule alone | added cost per ms saved worse than the column rule's (under 2.5 ms per 1 % on Llama-2 or 1.2 on DeepSeek; lane A's table) |
| E29-4 | **DT in the rule** (only after E29-2 passes): two threshold tables and the class table as sidecars; 40 chunks at `-ub 1`, three subjects | Tom, half a day; gate hours | average share +2 points or more at a ratio not above the one-level rule's, on two subjects | under +1 point on all three |
| E29-5 | **Desk, for Bonnie:** is the f 1.0 column real? `attn_v` out of the q\|k\|v join and read by the CPU after the softmax gains +0.07 to +0.27 in her model with no numerics change | her model, an hour | – | – |

## 8. Review of Bonnie's lane A (`bonnie-need12.md`, read after sections 0 to 7 were written; she has not read this)

1. **We agree on the target.** Her answer 2 names dense k and v as the largest single gap on Llama-2 and DeepSeek
   (0.60 / 0.57 GB, about 12 / 11 ms), found from the requirement side; section 1 here found it from the bytes side.
2. **Her T48 and LV attack the same bytes by different means, and should be read in one unit.** T48 (v alone under the
   column rule at 40 %) would remove 0.4 of `attn_v`, about 0.12 GB, through the strip kernel, with an error frozen into
   every cached row. LV at f 0.5 removes 0.15 GB through the dense row kernel, and the rows that are present are exact.
   I expect v to pass T48 more easily than k: an error in v enters the output linearly, an error in k goes through the
   softmax of every later step. If both pass they stack in principle (a head is one 128-row strip tile, so an asked head
   could be read at its kept columns), but I have not priced that and would not build it before both numbers exist.
3. **T48's `-b 512` arm.** Under the PD reading the rule is off above batch 1, so that arm is stock by construction. Her
   line "at both settings" is then stricter than the rule needs; say which reading T48 is scored under before it runs.
4. **Exchange rate.** Hers: 1.2 to 2.5 ms per 1 % (2.5 Llama-2, 1.2 DeepSeek, 2.1 then 0.7 Yi). Mine in section 1: about
   2 on Llama-2. Same data, same answer. E29-3's kill line should use her per-model values, not my single figure.
5. **Her item 3 (GPU rows on the unmasked input) and DT are the same kind of move:** spend the budget where it buys bytes.
   Her gain (7 to 10 points on the CPU's strips, P 0.4) rests on "the excess scales with the masked rows and grows as the
   3rd to 4th power of the share". The first half is sound for one mat-vec (only the CPU's output rows carry an error).
   The second is a fit to cells where every row was masked; none of the existing gate cells can be reused, and the gate
   tool masks per tensor, not per row, so it needs new gate code before any number. I would carry P 0.3.
6. **One thing her table has that I had missed as a comparator:** two skipped attention sublayers on Llama-2 at 0.9992 for
   about 2.2 ms. On Llama-2 that sublayer skip removes two layers' `attn_v` entirely; LV's f there is 0 by construction.
7. **For her:** E29-5. Her own model gives +0.07 to +0.27 tok/s at 2,150 for moving `attn_v` out of the q|k|v join with no
   numerics change (my f 1.0 column). Either that is a real, exact placement gain, or my patch of `tensors()` and `layer()`
   misuses her model. Her FF design (section 3.2 of her file) may already contain it.
8. If R86 kills GPU column sparsity, LV is one of the few items that still shrinks what a dense-row engine reads
   (her answer 3: nothing priced reaches 12 on the MHA subjects then). It adds margin to FF, not a route.

## 9. Next questions (ranked; input to the lead's plan, not a queue)

1. What is f? (E29-1.) Everything about LV follows from that one number and its perplexity cost.
2. Does the added loss of the column rule follow token confidence on these files? (E29-2.) If not, DT is closed without
   code, and so is every future "easy token" idea.
3. Is `attn_v` better outside the launched join even at f = 1? (E29-5, Bonnie.)
4. If f is under 0.4: is a two-step key worth its second mechanism (section 2, last paragraph)?
5. For a long reply, which bound on the x store (W steps, then never) keeps the gate's result?

## 10. Not done, limits

- No model run: f, LV's perplexity cost and DT's class effect are unmeasured. The LV script was checked only on random
  attention (`--selfcheck`: equal to a step-by-step reference; ε 0 is dense); its three patch anchors match memo-20's
  script once each, but it has not been executed against a model.
- The screen is a float forward pass, every position lazy; the gate is llama.cpp at `-ub 1`. A screen ratio is not a gate.
- The prices use memo-28's model as it is; LV's placement (CPU alone inside the attention step) is my assumption.
- Papers were read through a summarising fetch unless marked otherwise; two rows are abstract or search summary only.
- Searches used generic technical terms only.

## 11. Sources (2026-12-23)

- arXiv 2502.08363, Top-θ attention: https://arxiv.org/html/2502.08363v2 (HTML, summarising fetch)
- arXiv 2502.19078, CLADA: https://arxiv.org/html/2502.19078v1 (HTML, summarising fetch)
- arXiv 2504.17768, The Sparse Frontier: https://arxiv.org/html/2504.17768v2 (HTML, first 100,000 characters)
- arXiv 2601.06787, BOS sink heads: https://arxiv.org/abs/2601.06787 (abstract only)
- arXiv 2504.02732, first-token attention; a 2026 per-head sink diagnostic (arXiv 2603.06591 or 2603.09616, not opened): search summary only
- arXiv 2606.09508, entropy-based head budgets in prefill: search summary only
- arXiv 2511.04477, SpQt: https://arxiv.org/html/2511.04477v1 (HTML, summarising fetch)
- arXiv 2610.01763, TopK-Guided: https://arxiv.org/pdf/2610.01763 (read in memo-25)
- Qualcomm developer forum threads on the unsigned DSP domain on Snapdragon 888 (2021; thread ids not verified): search summary only
- Repository: memo-28 and its work files; memo-13 `ebony-new-routes.md`; memo-15 `tom-host-tests.md` (E-T32); memo-17
  `ebony-rest.md` §4.4; memo-20 §6 and `ebony_att20.py`; memo-23 `ebony.md` §4; memo-24 `ebony.md`, `bonnie.md` (X4, X5, X7);
  memo-25 `ebony.md`, `tom-tests25.md`.
