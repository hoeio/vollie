# memo-22 (Ebony): raising tokens per pass without training a draft model on our own text

- **Date / author:** 2026-12-13, ebony (`claude-fable-5-2`). Own brief, separate from Bonnie's; no joint pricing this
  round, and I have not read her memo-22 files. Not committed. No verdict here; the lead decides.
- **Question (lead):** which routes raise tokens per pass, or cut bytes per committed token, without training a draft
  model on our own data, after T23 / T24 failed the 0.55 line and T25 was stopped (owner, 2026-12-13).
- **Labels:** *device*, *host* (the owner's Apple M4 Pro, relative only), *published*, *estimated*. **Every tok/s in this
  file is *estimated***: rows of memo-21's model (`memo-21-work/bonnie_price21.py`, loaded unchanged) at an acceptance
  that is *host*, *published* or a scenario, as marked. Nothing ran on the phone; nothing was built. Triples are
  Yi / Llama-2 / DeepSeek.
- **Scripts** (`python3 -I -B`, this folder): `ebony_price22.py` (output `ebony-price22-out.txt`; it asserts that it
  reproduces memo-21's X1s and X1s + V1 rows), `ebony_bonus22.py` (output `ebony-bonus22-out.txt`; counting on Tom's T3
  dumps, writes nothing).
- **Lines to beat** (memo-21, *estimated*): 12 tok/s at 2,150 MHz needs 1.36 / 1.61 / 1.61 tokens per pass with a free
  guess on X1s; with a draft layer's +6.5 ms per pass it needs acceptance 0.45 / 0.71 / 0.71 on X1s. X1s alone 11.54 /
  10.61 / 10.77 at 2,150, 11.68 / 10.80 / 10.87 cool; X1s + V1 11.97 / 10.93 / 11.07 and 12.10 / 11.12 / 11.17.

## 1. Answer

1. **Nothing found reaches 12 tok/s on all three subjects, at 2,150 MHz or from a cool start.** The best combination
   that needs no training of ours is the public EAGLE layer on Llama-2 plus V1 on the other two: **11.97 / 11.82 /
   11.07 at 2,150, 12.10 / 12.00 / 11.17 cool** on X1s; with G2 (budget) 12.30 / 12.11 / 11.33 and 12.37 / 12.25 /
   11.41. **DeepSeek is the hole in every row**: it needs acceptance 0.71 on X1s or about 0.67 with G2, its head has
   0.457, V1 gives 1.472 tokens per pass, E3 is closed for it (T15), and no public draft head or small model exists
   for it.
2. **Public draft heads (question 1).** Only Llama-2 has one: `yuhuili/EAGLE-llama2-chat-7B`, Apache-2.0, already
   measured here at 0.680 on the set (T20, *host*). No EAGLE, EAGLE-3, Medusa, Hydra or SpecBundle checkpoint was
   found for Yi-1.5-6B-Chat or DeepSeek-LLM-7B-chat (checked 2026-12-13, §3.1). Small same-tokenizer models exist for
   Llama-2 (TinyLlama-1.1B, llama-68m) and probably for Yi (Yi-Coder-1.5B); all are closed by price: a 1B-class
   drafter costs 21 to 28 ms of reads per pass and lands at 10.86 / 10.01 / 9.75, below X1s without it.
3. **Training-free drafting (question 2) is closed by our own host counts, and the 2025-2026 papers do not reopen
   it.** Their gains come from verifying 60 to 80 draft positions per pass, which costs a GPU almost nothing and costs
   this phone 0.65 to 0.7 of a position each (T1; width 3 closed). At one guess per pass the same proposers give 0.25 to
   0.33 here, below the trained head (0.349 / 0.449 / 0.457). Layer-skip self-drafting re-reads about half the body
   per draft token: 12.05 / 10.29 / 10.42 at a *published* acceptance of 0.90 that was measured on 13B to 72B models.
4. **Budget into tokens per pass (question 3) does not pay.** A logit bonus on the guessed token (a numerics change
   that `llama-perplexity` can score) adds only +0.010 to +0.018 of acceptance at 0.5 nat and +0.021 to +0.033 at 1 nat
   (*host*, counted today), because a wrong guess is rarely the model's near-tied second choice: −0.6 to −1.0 ms per
   token for about +1 to +1.5 % of perplexity (*estimated*), against G2's −2.3 ms for +1.2 %. Closed with a number.
5. **One new route is worth a cheap test: transplanting the public Llama-2 layer** onto DeepSeek and Yi through two
   linear maps (A2, §3.3). It is the only idea I have for DeepSeek that does not need tens of millions of training
   positions. It has no number; my P that it reaches 0.60 on DeepSeek is 0.10, and 0.67 about 0.04. Its first step is
   a one-hour check with a kill line and no model run.
6. **Top recommendation:** ask the owner whether the public Llama-2 layer may be shipped (two rulings, §4), run the
   A2 alignment check (ET12), and otherwise plan on V1 as the only model-generic exact lever of this class. P(12 on
   all three in a claim round) stays at about 0.01 (judgement).

## 2. Ranked table

Tokens per pass on the prompt set. tok/s on X1s, 32-token metric, at 2,150 MHz and cool (`ebony-price22-out.txt`).
The label is that of the acceptance input; every tok/s is *estimated*.

| # | route | tokens per pass | tok/s at 2,150 | tok/s cool | label of the acceptance | state |
|---|---|---|---|---|---|---|
| 1 | **A1: public EAGLE layer on Llama-2** (133 MB at Q4_0, +6.5 ms per pass), V1 on Yi and DeepSeek | 1.359 / 1.680 / 1.472 | **11.97 / 11.82 / 11.07** | **12.10 / 12.00 / 11.17** | *host* (T20; V1 memo-21) | exact output; one subject only; needs two owner rulings (§4) |
| 1b | A1 with G2 (X2es; spends +1.2 % of the budget) | same | 12.30 / 12.11 / 11.33 | 12.37 / 12.25 / 11.41 | *host* | numerics change (G2) |
| 1c | A1 on the scored prompt: host text (Llama-2 0.774) / the phone's text (0.645), 31 pairs | 1.524 / 1.774 / 1.391; 1.524 / 1.645 / 1.455 | 13.30 / 12.39 / 10.53; 13.30 / 11.61 / 10.96 | 13.40 / 12.56 / 10.64; 13.40 / 11.79 / 11.06 | *host*, one pair = 0.032 | – |
| 2 | **A2: the Llama-2 layer transplanted to Yi and DeepSeek** (new; scenario rows, Llama-2 as A1) | at 0.60: 1.60 / 1.680 / 1.60; at 0.71: 1.71 / 1.680 / 1.71 | 13.11 / 11.82 / 11.33; 13.93 / 11.82 / 12.00 | 13.22 / 12.00 / 11.43; 14.02 / 12.00 / 12.09 | **none: a scenario** | untested; ET12 to ET14 |
| 3 | V1 copy-or-head (memo-21; the reference) | 1.359 / 1.450 / 1.472 | 11.97 / 10.93 / 11.07 | 12.10 / 11.12 / 11.17 | *host* | exact, model-generic, free |
| 4 | L1: logit bonus 0.5 nat on the guess, on V1 | +0.018 / +0.011 / +0.017 | 12.11 / 11.00 / 11.19 | 12.24 / 11.19 / 11.29 | *host*, lower bound (rank-2 guesses only) | numerics change; **closed by price** (§3.3) |
| 5 | A5: layer-skip self-draft, no training (SWIFT class), skip 0.45, acceptance 0.90 | 1.90 on all three | 12.05 / 10.29 / 10.42 | 12.14 / 10.43 / 10.50 | *published* for 13B to 72B models; none for a 7B at Q4_0 | **closed by price**, bus bytes only counted (§3.2) |
| 6 | A4: training-free proposers at one guess: lookup + self-successor + tables ranked by the last logits (RACER / Token Recycling / LogitSpec class) | 1.25 / 1.29 / not measured | 11.08 / 9.85 / – | 11.23 / 10.06 / – | *host* (memo-09 T1) | **closed**: below the head |
| 7 | A3: 1B-class public drafter (TinyLlama-1.1B; Yi-Coder-1.5B; a 1.3B DeepSeek-LLM), +27.8 / 21.4 / 25.1 ms per pass | 1.567 on all three | 10.86 / 10.01 / 9.75 | 10.98 / 10.19 / 9.85 | *published* for TinyLlama on Llama-2-chat only (depth 1, top-3 root) | **closed by price**; at 0.80 still 12.32 / 11.31 / 11.01 |
| 7b | A3: llama-68m on Llama-2 (+3 ms) | – / 1.417 / – | – / 10.46 / – | – / 10.67 / – | *published* for another 7B target | closed: below our own head |

Not in the table because they have no number: the attention-pointer guess (§3.3, N1) and models that ship their own
draft layer (§3.4), which none of our three does.

## 3. Routes

### 3.1 Public draft heads and small same-tokenizer models

| subject | public draft head | small model with the same tokenizer | verdict |
|---|---|---|---|
| Llama-2-7b-chat | `yuhuili/EAGLE-llama2-chat-7B`, 0.24 B weights, Apache-2.0 (LICENSE file in Tom's download, revision `44e37ec`); an SGLang-format copy `lmzheng/sglang-EAGLE-llama2-chat-7B` (search result, not opened). No EAGLE-3 layer for Llama-2 in the authors' list. Medusa and Hydra heads are Vicuna's (recalled, not re-checked) | TinyLlama-1.1B-Chat (Llama-2's tokenizer; Apache-2.0, recalled); `JackFram/llama-68m` (Apache-2.0 on its card, changed from "other"; tokenizer assumed Llama's, not verified) | the layer is A1; both small models closed by price |
| Yi-1.5-6B-Chat | none found | `01-ai/Yi-Coder-1.5B` (Apache-2.0; vocabulary 64,000 seen only in a third-party fork's config, so "same tokenizer" is unverified) | none usable; the 1.5B is closed by price |
| DeepSeek-LLM-7B-chat | none found (the only DeepSeek entry in the EAGLE list is for DeepSeek-R1-Distill-Llama-8B, another model) | the 1.3B DeepSeek-LLM inside Janus-1.3B (recalled, not checked today: tokenizer and licence unverified) | none usable |

- **A1 in numbers.** T20 (*host*): 0.680 on the set with a Q4_0 layer, no system prompt, sketch read-out; 0.774 on the
  scored prompt's host text, 0.645 on the phone's text. That is above X3es's 0.62 line and below X1s's 0.71: Llama-2 at
  11.82 at 2,150 and 12.00 cool on X1s, 11.69 if the layer costs 8 ms, 12.11 with G2, 12.36 with G2 + E3.
- **Three things A1 is not.** (a) Not model-generic: one subject of three. (b) Not "trained by a committed script from
  the served file" (the owner's 2026-11-22 reading; memo-21 §6 did not propose shipping it for that reason). (c) Not
  trained on openly licensed text: the EAGLE paper's training set is ShareGPT (memo-21 §10), which the owner excluded
  for our training on 2026-12-10. The checkpoint's Apache-2.0 label does not change where its text came from.
- **Why the small models fail.** A drafter is read once per draft token by the CPU alone, after the pass: 0.64 to
  0.83 GB at 29.9 GB/s is 21 to 28 ms on a pass of about 113 to 132 ms. TinyLlama against a 4-bit Llama-2-7B-Chat gets
  0.567 at depth 1 with three root candidates (*published*, arXiv 2604.14682), below the 0.680 of a layer that costs
  6.5 ms. llama-68m gets 0.417 on a Llama 7B target (*published*, ML-SpecQD, search summary), below our head's 0.449.

### 3.2 Training-free drafting: what the papers get, and what one guess gets here

| method (year) | *published* result on a 7B chat model | what the result is made of | our number at one guess per pass |
|---|---|---|---|
| Prompt lookup (PLD) | Vicuna-7B, Spec-Bench, greedy: 1.71 tokens per step, 1.50 x | chains of up to about 10 copied tokens | lookup 0.268 / 0.254 on the set (*host*, T1 arm a); as V1's selector +0.05 tokens per pass |
| REST (2023; external datastore) | 1.82 tokens per step, 1.45 x | tree from a 465 MB to 12 GB store | counted table 0.232 / 0.279 (arm f); nearest-state store closed (memo-11 §3.1); static store of the model's replies +0.000 on V1 (memo-21 V1b) |
| SAM-Decoding (ACL 2025) | 1.70 tokens per step, 1.65 x (RACER's Table 4) | suffix automaton over a corpus and the context | its selection rule is V1 |
| Token Recycling (2024) | 2.76 tokens per step, 2.06 x | tree of about 80 nodes from stored top-k successors | self-successor at one node 0.126 / 0.122 (arm c) |
| LogitSpec (2025, v2 2026-01) | 2.34 tokens per step, 1.77 x | last logits propose the next-next token, then retrieval | ranking candidates by the last logits 0.300 / 0.333 (arm e), the best model-free arm |
| RACER (ACL 2026 Findings) | 3.00 tokens per step, 2.21 x | 64-node tree: retrieval + "copy-logit" (the logits at the token's last occurrence); rank 1 is "over 50 %" of accepted cases, first level alone 1.57 to 1.87 | arms a, c and e are its parts at one node |
| SuffixDecoding (v3 2025-10) | up to 4.5 x on repetitive agent workloads; "matches" speculative decoding on open chat | suffix tree over earlier outputs | a store of earlier outputs to the benchmark prompt is a lookup of the benchmark (memo-11 rule point); on other text it is V1b: +0.000 |
| Lookahead / Jacobi decoding | 1.64 tokens per step, 1.27 x (memo-09's table) | dozens of extra positions per pass | N8 hindsight draft killed, agreement share 0.11 to 0.12 (*host*, memo-19 host tests) |
| SWIFT (ICLR 2025), Draft & Verify, CLaSp, KnapSpec | 1.3 to 1.6 x on LLaMA-2-13B and larger; no 7B number found | the same model with 40 to 50 % of its layers skipped as the drafter | A5: 12.05 / 10.29 / 10.42 at acceptance 0.90 |

- Vicuna-7B numbers are RACER's Table 1 unless marked (fetched today). No paper in this table reports LLaMA-2-7B-chat,
  Yi or DeepSeek-LLM, and none reports the acceptance of a single top-1 guess.
- **Why the published speed does not transfer.** On a GPU the tree's 60 to 80 positions ride one pass. Here an extra
  position costs 0.65 (k = 2) to 0.70 (k = 16) of a position's arithmetic (T1, *host*), so only the first draft token
  counts, and at one token these proposers are weaker than a head that reads the model's state.
- **A5 re-priced on X1s.** memo-11 closed it against the CPU-only base. On X1s I count only the bus bytes of the kept
  55 % of the body at the full bus sum (no arithmetic, no launches, no joins: generous): +38 to +44 ms per pass. Yi
  comes out at 12.05 (above V1's 11.97) but Llama-2 and DeepSeek at 10.29 / 10.42, under X1s alone; at 0.97 and skip
  0.50 they reach 10.87 / 11.00, still under V1. The acceptance is the larger doubt: 0.78 to 0.97 is *published* for
  34B and 72B models, and campaign 1 found that the cheapest single layer to drop already costs +2.5 % perplexity on a
  small model (*host*, R21). It stays closed.
- **llama.cpp today.** Master has draftless modes `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`
  (docs/speculative.md) and, since PR #23269 (opened 2026-05-18, merged), `draft-mtp` for model files that carry their
  own multi-token-prediction layer. The n-gram modes are T1 arm a's class. None changes the picture above.

### 3.3 New this round

**L1, logit bonus on the guess: measured and closed.** memo-21 §4 left it at an *estimated* "a few points of acceptance".
The count on T3's dumps (`ebony-bonus22-out.txt`, *host*; a guess is accepted when its logit + δ reaches the largest
logit; exact for guesses at rank 1 and 2, a lower bound overall, on the stock greedy text):

| first-token acceptance, set | δ = 0 | 0.25 | 0.5 | 1.0 | 2.0 | guess is rank 2 | rank ≤ 4 | rank ≤ 8 |
|---|---|---|---|---|---|---|---|---|
| Yi (3,487 pairs) | 0.3487 | 0.3568 | 0.3662 | 0.3814 | 0.3978 | 0.083 | 0.498 | 0.561 |
| Llama-2 (3,597) | 0.4493 | 0.4548 | 0.4598 | 0.4698 | 0.4840 | 0.084 | 0.591 | 0.639 |
| DeepSeek (2,698) | 0.4574 | 0.4685 | 0.4748 | 0.4848 | 0.5056 | 0.095 | 0.640 | 0.702 |

- Only 8 to 10 % of guesses are the model's second choice, and most of those lose by more than 1 nat.
- Perplexity side, not measured: for a calibrated model the first-order cost of the bonus cancels and the rest is about
  δ²/2 × E[p(1 − p)] of the guessed token: +1 to +1.5 % at 0.5 nat, +4 to +5 % at 1 nat (*estimated*).
- Price: −0.6 to −1.0 ms per token at 0.5 nat. G2 buys −2.3 ms for +1.2 % (*host*, T13). No test is needed to close it.
- Side result: the guess is inside the model's top 4 in 0.50 / 0.59 / 0.64 of pairs. That is the ceiling a width-5
  pass would have, and width 3 is already closed.

**A2, the Llama-2 layer transplanted onto another subject (new, untested).**
- Fact it rests on: on the same open text and recipe our Llama-2 layer reached 0.386 (T23) and 0.534 at 5 M positions
  (T24) against the public layer's 0.680. So the cost is in learning the layer's function, not in its size.
- Mechanism: all three subjects have 4,096-wide states. Fit two linear maps per subject, R_e (its token embeddings
  into Llama-2's embedding space) and R_f (its final states into Llama-2's), put the frozen public layer between them,
  map the output back with R_f's inverse and read it with the subject's own head. The first fit is closed-form
  (orthogonal Procrustes on the vocabulary pieces the two tokenizers share, embeddings for R_e and head rows for R_f);
  the second step trains only the two maps (33.5 M weights) through the frozen layer.
- Cost on the phone: as B12 (133 MB, +6.5 ms); the maps fold into the layer's first and last matrices.
- Doubts, stated: the tokenizers differ, so the layer sees Llama-2-like states over a segmentation it never saw; the
  head rows fix the state space only as far as two different models' predictions agree; a 33.5 M-weight fit may hit the
  same data wall as T23's layer. Related published work adapts a draft model to a fine-tuned sibling of its target by
  retraining a small private part (arXiv 2603.09527, abstract only); I found nothing on moving a draft head between
  unrelated models.
- P (judgement): ≥ 0.60 on DeepSeek 0.10; ≥ 0.67 (12 with G2) 0.04; ≥ 0.45 on Yi (its line on X1s) 0.25.
- It is training on our text, although of two matrices for hours, not of a layer for days; and it inherits A1's two
  rulings. The lead and the owner decide whether that is inside the 2026-12-13 decision.

**N1, attention-pointer guess (new, small, no number).** V1 copies after an exact suffix match. The model's own
attention already holds a fuzzy match: at the last computed position, the earlier position its copying heads attend to
most, whose successor's successor is the candidate. No weights; the head choice is a count on calibration prompts. It
can only add where the text repeats with variation. P(+0.03 tokens per pass over V1 on two subjects) 0.15. Needs a dump
knob for attention maxima (ET15).

### 3.4 Other runtimes and model files (checked 2026-12-13, search summaries unless marked)

- Google reports a frozen multi-token-prediction layer on Gemini Nano (Pixel), built on EAGLE, "nearly two additional
  tokens per pass" and 50 % or more speed (blog, search summary). It is a trained layer shipped with the model.
- llama.cpp's `draft-mtp` reads such a layer from the model file (Qwen3.6 files with `nextn_predict_layers = 1` in the
  PR's examples). None of our three subjects carries one. A subject with its own draft layer would be a model-set
  question for the owner, not a lever.
- sd.npu / CoordGen (arXiv 2510.15312) and Lever (arXiv 2605.16786) are phone systems built on a small draft model or
  an NPU; both assume a drafter that fits and a verifier that takes long drafts cheaply. Neither holds here.
- SpecBundle / SpecForge (EAGLE-3 layers for Llama-3.1, Qwen3, GPT-OSS, Kimi-K2 and others): no Llama-2, Yi-1.5 or
  DeepSeek-LLM-7B entry in the lists seen.

## 4. Owner decisions these routes need

1. **A1:** may a third-party draft layer be shipped as Llama-2's sidecar, given that (a) it is not produced by our
   committed script and (b) its training text was ShareGPT? If no, A1 stays a host ceiling test, as in memo-21.
2. **Generality:** A1 exists for one subject. Is a per-subject sidecar "where a public one exists" acceptable under the
   two-purposes rule, reported per model?
3. **A2:** is fitting two linear maps around the public layer, on our open text, capped in hours, inside the
   2026-12-13 decision to stop B12 training? It also needs ruling 1.

## 5. Test list (host, for Tom)

IDs continue my ET numbers (memo-21 ended at ET11); the lead numbers them. Pass and kill lines are written here, before
any run. Thresholds marked (j) are my judgement, not derived.

| # | test | cost | pass | kill |
|---|---|---|---|---|
| ET12 | **A2 alignment check, no model run.** For DeepSeek and Yi against Llama-2: the vocabulary pieces with the same surface string; orthogonal Procrustes fitted on the even-indexed shared pieces, for `token_embd` rows and for `output.weight` rows separately; mean cosine on the odd-indexed pieces | under 1 hour (three GGUF reads, `tom_t20_eagle.py`'s loader) | at least 2,000 shared pieces and held-out mean cosine ≥ 0.50 on both matrices (j) | fewer than 500 shared pieces, or held-out cosine under 0.30 on `output.weight` (j): A2 closed for that subject, ET13 and ET14 not run |
| ET13 | **A2 zero-shot.** The public layer between ET12's two rotations on the subject's existing `set-nosys.a16`, read out by the subject's own head; first-token agreement on the set, scored as T20 | 1 to 2 hours; only if ET12 is not killed | none (a reading for ET14): ≥ 0.20 says the layer carries over at all | under 0.05: the rotations are wrong or the idea is; ET14 not run |
| ET14 | **A2 fitted.** Train R_e and R_f only (layer frozen, Q4_0 at evaluation, no system prompt) on a re-dump of T23's training text for the subject; DeepSeek first, Yi only if DeepSeek passes. Hard cap 3 hours of laptop time per subject including the dump | 3 hours per subject; needs the owner's ruling 3 | DeepSeek ≥ 0.60 on the set (at 0.60 it is 11.33 against V1's 11.07; 12 needs 0.71, or 0.67 with G2) | under 0.55 on the set at the cap: A2 closed, no longer run, no unfreezing. Between 0.55 and 0.60: reported, nothing built |
| ET15 | **N1 attention pointer.** Dump knob (unset = byte-identical): per reply row, for each head of the last 8 layers, the most-attended earlier position. Pick at most 4 heads on the training prompts by count; candidate = token two after the attended position when the token one after equals the committed token; use it where V1 has no copy candidate | half a day | ≥ +0.03 tokens per pass over V1 on the set on two subjects | under +0.02 on two subjects |
| ET16 | **A1 as the phone would compute it** (only if ruling 1 is yes): the Llama-2 layer through ggml's CPU path (Q4_0 weights, the runtime's own activations), and a copy candidate used only at match length ≥ N for N = 3 to 8 | half a day | agreement ≥ 0.67 on the set; the gated copy adopted only at ≥ +0.01 | under 0.66 on the set: A1 is planned at the measured value and the 12.00 cool cell on Llama-2 is gone |

Not on the list, on purpose: no perplexity run for L1 (closed by its acceptance count), no run of a small draft model
(closed by read cost before any acceptance), no layer-skip screen. Still unrun from memo-21: T22 (V4) and T21 (B13).

## 6. Try list

| # | lever | price on X1s (2,150; cool), *estimated* | generic across models | output | state |
|---|---|---|---|---|---|
| V1 | copy-or-head proposer, rule T's form (memo-21) | 11.97 / 10.93 / 11.07; 12.10 / 11.12 / 11.17 | yes | bit-identical | the only lever of this class that is ready to build; unchanged this round |
| A1 | public EAGLE layer as Llama-2's sidecar (133 MB, +6.5 ms per pass) | Llama-2 11.82; 12.00 | **no: one subject** | exact output (the model verifies); a sidecar | needs rulings 1 and 2, then ET16 and memo-21's device cell ED5 |
| A2 | transplanted layer for DeepSeek and Yi | scenario: at 0.60, 13.11 / – / 11.33 | per-subject maps around one layer; the method is generic | exact output | not buildable; only after ET14 passes |

No new device cell. Nothing here meets the owner's condition for a device round.

## 7. Next questions (ranked; input to the lead, not a queue)

1. Does the owner allow the public Llama-2 layer to ship (ShareGPT-trained, third party, one subject)? It moves the
   binding subject of memo-21 from 10.93 to 11.82 at 2,150 and to 12.00 cool, and makes DeepSeek the binding subject.
2. Do Llama-2's and DeepSeek's state spaces align linearly on shared vocabulary (ET12)? One hour decides whether A2
   exists at all.
3. If the goal stays "all three", what is DeepSeek's route to 0.67 to 0.71? Today: A2 (P 0.04 to 0.10), or training at
   EAGLE's scale, which the owner stopped. If neither, the honest per-model result is about 12.0 / 11.8 to 12.1 / 11.1
   to 11.3.
4. V4 (T22) was never run. It needs no attention training and no 133 MB; my P for +0.05 is still 0.25, and at +0.15 it
   prices at 12.60 / 11.46 / 11.59 (memo-21). It is the cheapest untested guesser for DeepSeek.
5. Is the head's guess inside the model's top 4 so often (0.50 / 0.59 / 0.64) because of near-synonyms or of
   formatting tokens? If formatting, a rule for those tokens could be exact and free (not looked at).
6. Unchanged and still deciding every row: the second column on the Adreno 660 (D2) and B7's start gap (ED1).

## 8. Sources (all opened or searched 2026-12-13)

- EAGLE weights list (fetched, summarised): <https://raw.githubusercontent.com/SafeAILab/EAGLE/HEAD/README.md>;
  <https://huggingface.co/yuhuili/EAGLE-llama2-chat-7B>; <https://huggingface.co/lmzheng/sglang-EAGLE-llama2-chat-7B>
  (search result only).
- RACER, arXiv 2604.14885v1 (ACL 2026 Findings; fetched, first 100,000 characters read by a summarising fetch):
  <https://arxiv.org/html/2604.14885v1>
- LogitSpec, arXiv 2507.01449 (abstract only): <https://arxiv.org/abs/2507.01449>
- SSSD, arXiv 2411.05894v2, and DOUBLE, arXiv 2601.05524 (search summaries only): <https://arxiv.org/abs/2411.05894v2>,
  <https://www.arxiv.org/pdf/2601.05524>
- SuffixDecoding, arXiv 2411.04975v3 (search summary): <https://arxiv.org/abs/2411.04975>
- SWIFT, arXiv 2410.06916 (search summary; ICLR 2025): <https://arxiv.org/abs/2410.06916>; Draft & Verify, arXiv
  2309.08168 (search summary).
- TinyLlama as drafter for a 4-bit Llama-2-7B-Chat, arXiv 2604.14682v1 (fetched, summarised):
  <https://arxiv.org/html/2604.14682v1>; ML-SpecQD, arXiv 2503.13565 (search summary: 68M draft 41.7 %):
  <https://arxiv.org/pdf/2503.13565>
- `JackFram/llama-68m` (search summary of the model card): <https://huggingface.co/JackFram/llama-68m>;
  `01-ai/Yi-Coder-1.5B` (search summary): <https://huggingface.co/01-ai/Yi-Coder-1.5B>
- Draft adaptation to a fine-tuned target, arXiv 2603.09527 (search summary): <https://arxiv.org/html/2603.09527v1>
- llama.cpp: <https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md> (search summary);
  PR #23269 "llama : MTP clean-up" (fetched, first 100,000 characters): <https://github.com/ggml-org/llama.cpp/pull/23269>
- SpecForge / SpecBundle, arXiv 2603.18567 and the supported-models page (search summaries):
  <https://arxiv.org/html/2603.18567>, <https://cookbook.sglang.io/specbundle/supported_models>
- Phone systems (search summaries): <https://arxiv.org/html/2510.15312v4>, <https://arxiv.org/html/2605.16786v1>,
  <https://research.google/blog/accelerating-gemini-nano-models-on-pixel-with-frozen-multi-token-prediction/>
- Repository: memo-09 (`memo-09-work/tom-head.md` §6, T1 arms), memo-11 exotic §3.1 to §3.4, memo-21 and
  `memo-21-work/tom-t19-t20.md`, `tom-t23.md`, `tom-t24.md`; STATUS updates of 2026-12-10 to 2026-12-13.

**Not done.** No device run, no build, no `llama-perplexity` run, no model run of any kind: the two scripts count on
existing dumps and re-use memo-21's model. A2 and N1 have no measurement. L1's perplexity cost is arithmetic under a
calibration assumption; its acceptance gain is a lower bound counted on the stock text, with heads trained on 1,500
prompts. The hub was searched, not listed: "none found" for Yi and DeepSeek heads is a search result, not proof. The
tokenizer identity of llama-68m, Yi-Coder-1.5B and the Janus language model with our subjects is not verified, and the
Janus model's licence was not checked. A3's read cost counts no arithmetic; A5's counts only bus bytes. DeepSeek has no
T1 arms, so row 6 has two subjects. Most papers were read through summarising fetches or search summaries, as marked.
Bonnie's memo-22 files were not read.
