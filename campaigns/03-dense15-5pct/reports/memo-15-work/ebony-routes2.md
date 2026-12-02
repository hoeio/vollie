# c3 memo-15 work (Ebony): routes after R78. Bytes per token, overlap, and what the frontier adds

- **Date:** 2026-12-03. **Author:** ebony, `claude-fable-5-2`. Not committed. No verdict here.
  I read Bonnie's [bonnie-rebase.md](bonnie-rebase.md) after my screens were running; §6 is my review of it. She has
  not reviewed this file.
- **Labels.** *device* (phone, quoted from R77 / R78 or from Bonnie's reading of them), *host* (this laptop, Apple
  M4 Pro; perplexity ratios from my own float32 numpy forward pass, a screen, **not** `llama-perplexity`),
  *estimated* (arithmetic), *external* (another group's claim, with how much of it I read), judgement.
  Triples are Yi / Llama-2 / DeepSeek.
- **Scripts (this folder):**
  - [ebony_heads.py](ebony_heads.py): the screen of §3 and §4. Calibration on wikitext-2 **train** (1,536 tokens),
    scoring on wikitext-2 test, 4 chunks (1,020 scored tokens), the rule applied at every position. Its dense
    running PPL equals memo-13's screen on the same chunks (DeepSeek 5.1101 / 6.9326 / 6.5785).
  - [ebony_routes2.py](ebony_routes2.py) (`python3 -I -B`): prices. It uses Bonnie's re-based model unchanged
    (her §2: `body = max(B, K ÷ f) + 0.32 × min(B, K ÷ f)`) and asserts Yi's profiled body at the cap (155.9 ms).
- **Two price columns, because R78 needs both.** The brief says the decode is bus-bound. Bonnie's re-base shows
  that this holds only uncapped: every R78 decode ran at the 1,555 MHz cap, where the token is 75 % compute
  (*estimated* from *device*, her §2). So each route is priced twice: **uncapped** (the bus model the brief asks
  for) and **at the cap** (the protocol as it runs today). A byte cut that leaves the arithmetic alone is worth
  0.32 of its bus price at the cap.
- Goal: 12 tok/s. Bonnie counts 83.3 ms per token at run level; the brief's 79.2 ms is graph time. I give
  differences in ms, which do not depend on that choice.
- **Base (lead, 2026-12-03): R73b's claim medians, 6.24 / 4.67 / 4.75 tok/s = 160.3 / 214.3 / 210.6 ms (*device*,
  `R73-result.md` §7), mostly at the 1,555 cap; Yi ran at 1,555 to 1,785.** tok/s "on R73b" = 1000 ÷ (that token +
  the cap price); for Yi the uncapped price is the other end of the range. The tok/s printed beside each column in
  the tables are against Bonnie's model stock (185.6 / 212.8 / 214.3 at the cap, 151.8 / 174.6 / 174.7 uncapped),
  written before R73b; her Yi figure is 16 % under R73b's median.

## Answer first

1. **The frontier adds no route.** Four search areas, one answer: nothing published since memo-13
   (2026-11-26) cuts the bytes of a frozen 4-bit dense file inside +5 % by a method we have not priced. The newer
   activation-sparsity papers (WINA, KACS, DAWS) are better **rankers** for the input-column rule that R72 parked;
   the newer self-speculation papers (CLaSp, KnapSpec, ConfLayers) choose the skipped layers better and leave the
   arithmetic that closed the family; the KV papers are for long contexts; llama.cpp has no new Q4_0 path for a
   dotprod-only core (§2).
2. **One closed item should be reopened, and it is the only numerics lever on the headline arm (choice A):
   R1, the up-first `gate`-row skip, through the stock plain row loop.** R1 was only ever timed through the Y1b
   kernel (host E-T27, device R77 `udr1`), against a kill line written in packed-kernel units when the plain path
   was thought to cost 2.2. R78 puts the stock plain path at 1.30 at four threads (Bonnie §2), Y1b at 2.49
   (*device*, R77, void cell). ggml's plain path is one `vec_dot` per row, so skipping a row is a `continue`; no
   kernel, no copy. In the same R77 block, Y1b on the scattered 70 % row list cost 0.95 of dense Y1b per touched
   weight (2.36 against 2.49, void cells): the phone showed no scatter penalty where the host showed 1.5.
   **Price (*estimated*): −11.3 / −11.3 / −10.7 ms at the cap, −8.3 / −8.3 / −7.8 ms uncapped; on R73b's medians
   6.6 to 6.7 / 4.93 / 5.00 tok/s from 6.24 / 4.67 / 4.75.** Its perplexity is inside E-T25's UD cells (the up-first rule alone: +0.5 to +2.1 % on my memo-13
   screen; UD with both rules 1.0150 to 1.0237 full set, *host*). One device cell decides it (E-T29). P 0.4.
3. **My unusual idea survives only as a small item (*host*): constant heads.** Replace a fixed set of attention
   heads by a constant vector, so that their `q` (and on Llama-2 and DeepSeek `k`, `v`) rows, which are contiguous
   128-row ranges, are never read: bytes and arithmetic fall together, in place on choice A. Had 20 % of the
   heads fitted, it was worth −3.0 / −9.1 / −8.6 ms at the cap. It does not reach that. Chosen over the whole
   model, 5 % of the heads costs −1.0 / +6.4 / +4.2 % and 10 % costs −0.5 / +49 / +23 % (Yi holds 20 % at +2.0 %, but
   only `q` rows fall there: 2 % of its body). Chosen evenly per layer, Llama-2 holds **2 heads per layer at +0.8 %
   (± 1.3)** and 4 per layer costs +6.7 %; DeepSeek and Yi were not run that way. Price of 2 per layer:
   **−0.9 / −2.8 / −2.7 ms at the cap** for about one budget point. A taker for a spare point, not a route.
4. **A small free item for arm A′: rank `down`'s columns by |h| × the column's norm (WINA's score) instead of
   |h|.** *Host*: `down` at half its columns costs +1.0 % instead of +1.4 % on Llama-2, +0.2 % instead of +0.9 %
   on DeepSeek, and no change on Yi (+1.7 against +1.8 %). It buys budget, not milliseconds; keep 0.35 is still outside (+5.8 / +4.1 %).
5. **Nothing here moves the verdict.** Best stack I can write on choice A: R73b's stock (6.24 / 4.67 / 4.75 tok/s,
   *device*) + R1 on the plain loop, **6.6 to 6.7 / 4.93 / 5.00 tok/s** (*estimated*). P(12 on all three) stays under 0.001 (judgement; Bonnie's figure, which I share).

## 1. What was already closed (checked before proposing)

STATUS "Closed levers", memo-13 §1 and §2, `docs/negative-results.md`: draft models (R20), early exit (R21),
software prefetch (R23), layer and FFN skip and low rank (memo-11-bytes), layer-skip self-drafts and retrieval
(memo-11-exotic), wider trees (memo-10), LUT kernels (U2), K1 as a uniform rule (R72), delta / layer reuse /
per-sequence channels / low-bit rankers / activation low rank (memo-13, *host*), the GPU lane (owner, 2026-11-26),
Y1b (R77, Bonnie §2). Reopened here: R1 only, with the reason in Answer 2.

## 2. Scout (web, 2026-12-03) and prices

Prices from `ebony_routes2.py`, *estimated*; "cap" = 1,555 MHz, "unc" = uncapped (bus model).

| route | newest work found (how much I read) | label under our rules | checked against what is closed | price, ms per token (Yi / Llama-2 / DeepSeek) |
|---|---|---|---|---|
| **Activation sparsity, input columns** (TEAL class) | WINA (ICLR 2026: \|x\| × column norm), KACS (EMNLP 2026), DAWS (ACL 2026: three tiers, the middle one through magnitude-pruned weights), DuoGPT (arXiv 2506.20194); all search summaries or abstracts. Claims are task accuracy at 50 %, not perplexity on a 4-bit file | numerics change, one budget. Needs column-major copies of `q`, `k`, `v`, `gate`, `up` (2.0 / 2.5 / 2.4 GB, *estimated*): **outside A′, owner decision**, and memo-14 puts memory at the ceiling | K1 as a uniform rule is parked (R72); our files hold 40 / 20 / 20 % of columns (memo-06). A better ranker does not change K1's cost. DAWS's middle tier is weight sparsity, closed in memo-02 §8 | at keep 0.6 / 0.8 / 0.8: unc −26.6 / −13.3 / −12.5 (K1 ÷ plain 1.36) to −19.7 / −1.7 / −1.5 (2.1); cap −22.1 / +3.9 / +3.8 to +12.9 / +62.8 / +59.7. A loss at the cap on the two MHA subjects. **Not proposed** |
| The same score on `down` only | WINA's score, used as the D-mask of R3 | numerics change, arm A′ (the `down` copy exists there) | new; screened in §4 | 0 ms; frees 0.4 to 0.75 points of budget (*host*) |
| **Activation sparsity, rows** (CATS; our R1) | nothing newer than CATS and Prox (memo-13) | numerics change, **choice A, no copy** | R1 "dead" on the Y1b kernel; **reopened on the plain loop** (§5) | cap −11.3 / −11.3 / −10.7; unc −8.3 / −8.3 / −7.8 |
| R-Sparse | no successor found | needs stored factors: extra bytes | closed (r16) | – |
| **Self-speculation by layer skip** | KnapSpec (arXiv 2602.20217), ConfLayers (arXiv 2604.14612), CLaSp (arXiv 2505.24196); search summaries | exact greedy output, no second file | closed by price (memo-11-exotic §3.3) | 4 drafts at skip 0.45, chain acceptance 0.9 (optimistic), extra verified position 0.7 of a pass (Bonnie): unc −11.5 / −13.5 / −12.5; **cap +49.7 / +58.1 / +55.3**. Stays closed: a verified position is nearly all arithmetic, and the capped token is compute-bound |
| **n-gram / prompt lookup** | SSSD (ACL 2026), RACER (arXiv 2604.14885: retrieval plus a logits tree), SAM-Decoding; search summaries. Upstream's `ngram-*` types are in our tree (r16, S-T1) | exact greedy output, no second file | priced: lookup gives 1.14 to 1.23 tokens per pass (E-T23, *host*) | Bonnie's width-2 row (her §4): cap +13.1 / +34.4 / −9.0; unc −15.3 / −5.3 / −14.9. I have no better number |
| Trained draft, draft head | – | a draft model is a second file: **owner approval**. A guess head is allowed (owner, 2026-11-22) | head top-1 0.38 to 0.50 (memo-09) | Bonnie's width-2 row carries it |
| **Early exit, layer skip** | LayerSkip needs training; nothing training-free that reports perplexity | numerics change | closed (R21; memo-11-bytes: 3 to 5 % of bytes inside the budget) | one layer: cap −4.9 / −5.7 / −5.8; unc −4.0 / −4.7 / −4.7. It is the one contiguous rule that exists; it competes with R1 and R3 for the same budget |
| **Attention heads** | "Inactive heads" (ICLR 2026, arXiv 2504.03889v3, read through a summary pass: on average 12 % of heads can be zeroed **per input** within 1 % MMLU; Llama-2 not tested; no perplexity); high-layer head pruning with rescaling (arXiv 2507.01900v3, abstract); MPP (arXiv 2609.26177, title only) | numerics change; a table of constants is a sidecar artifact (owner, 2026-11-19) | new here; **closed in §3 (*host*)** | had 20 % held: cap −3.0 / −9.1 / −8.6; unc −2.5 / −7.5 / −7.0 |
| **KV and attention at nCtx 512** | DynaKV (arXiv 2511.07427), KVSwap (2511.11907), adaptive KV quantisation (2604.04722), SparKV (2604.21231); search summaries. All for long contexts or flash offload | – | "other" (attention, KV, graph) is 9.2 / 12.2 / 10.3 ms at the cap (*device*, Bonnie §1) | under −1 (judgement). Nothing to build |
| **llama.cpp CPU paths** | Q4_K dotprod GEMM (PR 17494, 2025-11, prefill), NVFP4 NEON kernel (PR 21559, another type), i8mm and SME2 paths (not on this SoC, memo-13); search summaries. Bonnie's search found no in-place Q4_0 path either | bit-identical | nothing to adopt | 0 |
| Other runtimes | "When NPUs are not always faster" (arXiv 2605.27435, summary: NPU gives 1.05 to 1.2 × in decode on a Snapdragon 8 Gen 3 because decode is memory-bound); no new 7B CPU decode number for MNN, ExecuTorch, mllm, PowerInfer | – | agrees with our lanes (GPU, Hexagon closed) | 0 |

Searched and not found: a training-free method with a perplexity number on a 4-bit dense 7B file that we have
not screened; a draft-free exact speculation method outside the n-gram and self-draft families; a static or
dynamic head rule with a wall-clock result.

## 3. Unusual idea: constant heads (contiguous rows in place). Closed (*host*)

- **Idea.** Every FFN rule so far died or shrank on the kernel: a scattered row list (R1 on Y1b) or a column
  kernel that needs a copy (K1). A head is the one unit below a layer whose weights are **contiguous in the
  frozen file**: 128 consecutive rows of `q`, `k` and `v`. If a fixed set of heads is replaced by a constant
  (their calibration mean, one 128-vector per head in a sidecar table), those rows are skipped by row range on
  the stock plain path: bytes and arithmetic fall together at cost 1.0, on choice A, with no kernel and no copy.
  On Yi (4 kv heads) only `q` rows fall.
- **Screen.** Score per head = energy of its contribution to the residual around its mean, relative to the
  residual's energy at that layer (wikitext-2 train); the cheapest heads over the whole model are replaced. A
  control replaces by zero. A second criterion takes the same number of heads in every layer.

| rule (*host*, ratio to this script's dense, 4 chunks) | body weights not read | Yi | Llama-2 | DeepSeek |
|---|---|---|---|---|
| 5 % of heads, constant | 0.5 % / 1.2 % / 1.2 % | 0.990 ± 0.019 | 1.064 ± 0.025 | 1.042 ± 0.031 |
| 10 % | 1.0 % / 2.5 % / 2.5 % | 0.996 ± 0.018 | 1.494 ± 0.045 | 1.231 ± 0.027 |
| 15 % | – / 3.7 % / – | – | 2.43 | – |
| 20 % | 1.9 % / 5.0 % / 5.0 % | 1.020 ± 0.016 | 3.37 | 2.20 |
| 30 % | 2.9 % / 7.5 % / 7.5 % | 1.416 | 5.08 | 3.67 |
| 10 %, zero instead of the constant | | – | 1.370 ± 0.044 | – |
| UD + 10 % | | 1.007 ± 0.020 | 1.519 | 1.254 |
| same share in every layer: 2 / 4 / 6 heads of 32 | 1.6 % / 3.1 % / 4.7 % | – | **1.008 ± 0.013** / 1.067 ± 0.008 / 1.172 ± 0.025 | not run |
| for comparison, UD (both rules) on these chunks | | 1.034 ± 0.005 | 1.025 ± 0.015 | 1.013 ± 0.008 |

- The global criterion takes nearly all of layers 2 to 5 first (Llama-2 at 10 %: 31, 30, 21, 9 heads of layers 2
  to 5), and that concentration is the cause of the early collapse on the MHA subjects: with the same number of
  heads in every layer, Llama-2 holds **2 heads per layer (6.25 % of the heads, 1.55 % of the body) at +0.8 %
  (± 1.3)**; 4 per layer costs +6.7 %. DeepSeek and Yi were not run with this criterion (time).
- Price of 2 heads per layer (*estimated*): **−0.9 / −2.8 / −2.7 ms at the cap, −0.8 / −2.3 / −2.2 uncapped**, at
  cost 1.0 with no kernel risk, for about 1 point of budget. Per budget point that is a third to a quarter of R1.
- Attention on the first position, mean over heads: 0.55 (Llama-2), 0.42 (DeepSeek), 0.45 (Yi); **no head above 0.9 on
  Llama-2 or DeepSeek, 2 % of heads on Yi**. The "dormant head" of the 2026 papers is defined per input; a static set is not
  there to take, and a per-input set needs the `q` rows it wants to save.
- **State: small, not closed.** With the global criterion Yi passes (20 % at +2.0 %, 2 % of its body) and the MHA
  subjects fail; with the per-layer criterion Llama-2 holds about 1.5 % of its body. Under the global criterion
  on Llama-2 and DeepSeek 5 % of the heads costs more than the budget's share that 1.2 % of the body could justify
  (R1 buys 6.7 % of the body's arithmetic for about +2 %). P that another static criterion fits 20 % of the
  heads inside +2 % on the two MHA subjects: 0.03 (judgement). P that 2 heads per layer hold inside +1.5 % on all
  three at the gate: 0.4. Worth one host run (E-T32) before anyone builds it; it is the taker for a spare budget
  point, not a route.

## 4. Weighted mask for `down` (*host*)

`down` at a share of its columns, the mask by |h| (memo-13's D rule, R3) or by |h| × ‖`down` column‖ (WINA's
score; the norms are computed once when the copy is built, no sidecar).

| rule (*host*, 4 chunks, ratio to dense) | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| D50, by \|h\| | 1.0183 ± 0.0040 | 1.0141 ± 0.0044 | 1.0091 ± 0.0112 |
| D50w, by \|h\| × column norm | 1.0173 ± 0.0084 | 1.0097 ± 0.0044 | 1.0016 ± 0.0086 |
| D35w (keep 0.35) | 1.055 ± 0.023 | 1.058 ± 0.024 | 1.041 ± 0.015 |

- The weighted mask is better at keep 0.5 by 0.10 / 0.44 / 0.75 points: inside the noise on Yi, not decisive on
  any one subject, the same sign on all three.
  The differences are paired on the same tokens; the standard errors above are of each ratio, not of the difference.
- Keep 0.35 stays outside a shared budget (memo-13 had +5.0 / +3.7 % with the plain mask). So the weighted mask
  does not buy bytes; it leaves more of the +5 % for R1.
- Price of the deeper cut, for the record: cap −9.3 / −9.3 / −8.8, unc −5.2 / −5.2 / −4.9 ms on top of R3.
  **Not proposed.**

## 5. R1 on the plain row loop: why it is different this time

| | what was measured | units |
|---|---|---|
| host E-T27 (Tom, 2026-11-28) | **Y1b** on the real 70 % row list: 1.48 to 1.52 hot, 2.57 to 2.60 cold; dense Y1b 1.53 to 1.78 cold; plain `vec_dot` 2.0 hot and cold | per touched weight ÷ packed gemv, one thread, M4 |
| device R77 `udr1` (void cells, descriptive) | **Y1b** rows 2.34 to 2.39; dense Y1b 2.49; ggml plain 0.89 to 1.02 | ÷ the probe's packed stock, four threads |
| R77's kill line | `rows` k > 2.18 → R1 dead "(a loss at C 40)" | written when plain was priced at about 2.2 |
| device R78, Bonnie's fit | stock plain path 1.30 at four threads at the cap | packed units |

- No cell on file times a row skip **on the path choice A runs**. Both timings put the row list through Y1b, a
  four-row kernel that R77 then showed to be 1.7 to 2.4 times slower than the plain path at four threads.
- The kill line compared R1's kernel with a stock that R78 has moved by a third (Bonnie's Answer 3).
- The only phone evidence on scatter is inside that void block: Y1b on the list cost 0.95 of dense Y1b per
  touched weight at four threads (1.03 to 1.08 on one). The host's 1.5 penalty did not appear.
- At the cap the token is compute-bound, so the question is arithmetic: 30 % fewer `vec_dot` calls on `gate`.
  Uncapped the question is whether the skipped rows' bytes stay off the bus (a skipped run is 1.4 rows, 3.3 KB,
  on average; I take 85 %, judgement).

| R1 on the plain loop (*estimated*) | cap, ms | tok/s | uncapped, ms | tok/s |
|---|---|---|---|---|
| centre | −11.3 / −11.3 / −10.7 | 5.74 / 4.96 / 4.91 | −8.3 / −8.3 / −7.8 | 6.97 / 6.01 / 5.99 |
| **centre, on R73b's medians** | | **6.71 / 4.93 / 5.00** (Yi 6.58 with the uncapped price) | | |
| low cases, on R73b's medians | | 6.52 to 6.61 / 4.82 to 4.87 / 4.90 to 4.95 | | |
| skipped rows save no bus bytes | −9.1 / −9.1 / −8.6 | 5.66 / 4.91 / 4.86 | −1.4 / −1.4 / −1.3 | 6.65 / 5.77 / 5.77 |
| a scattered row costs 1.2 per touched weight | −6.8 / −6.8 / −6.4 | 5.59 / 4.85 / 4.81 | −7.4 / −7.4 / −7.0 | 6.93 / 5.98 / 5.96 |

Numerics: the up-first rule alone has no full-set value (E-T25 ran both rules together); test E-T30.

## 6. Review of Bonnie's `bonnie-rebase.md`

Her file was written before R73b. R73b agrees with it on Llama-2 and DeepSeek (4.67 / 4.75 against her 4.70 / 4.67
at the cap) and not on Yi (6.24 against 5.39 at 1,555 and 6.11 at 1,785, *estimated*): Yi decoded at 1,555 to 1,785
and read at or above her 1,785 line. The lead's R73b rule ("the one-thread-ratio model holds; Y1b and R1 are not
re-priced by this rule") is about the path-A model; point 1 below is a different ground (R1 was never timed on the
plain loop).

Agreed: the re-base itself (R78 is a capped decode; the plain path is 1.30, not 2.2; Y1b leaves; width 2 loses
at the cap; the cap is the largest single item; P under 0.001). Four points where I differ or add:

1. **R1 "dead" (her §4 row). Disagreement.** Her row cites R77's 2.34 to 2.39 against 2.18 and the host's cold
   2.57. Both are Y1b figures in the units her own §2 retires. On her new base R1 through the plain loop is
   −11 ms at the cap, about the size of her R3 centre, and it is on choice A. Bonnie's position as written: dead.
   Mine: untested on the path that matters; one cell (E-T29).
2. **R3 at the cap: her centre (K1 ÷ plain 1.36) carries a one-thread ratio to four threads**, which she says
   herself (§8) is the step that failed for the plain kernel. The four-thread readings on file are K1 1.97 to
   2.83 (R77, void) against plain 1.30, a ratio of 1.5 to 2.2. I would centre at 1.7: about −8 ms at the cap, not
   −13.6. Her T1 settles it; R1's cell belongs in the same block.
3. **The form `max + 0.32 × min`.** A is fitted on Yi alone at two clock states that both sit near the crossover
   (1,555 and 1,857 against 1,832 MHz). A form that returns to a pure max far from the crossover (a p-norm through
   the same two points, p 2.5) gives Yi uncapped about 144 ms instead of 151.8 (6.9 instead of 6.6 tok/s): the top
   of her band. It also makes every "byte cut at the cap is worth 0.32 of its bus price" figure, mine included,
   an upper bound. R73b's profiled runs at other cap states should refit A per subject.
4. **Goal line.** She prices against 83.3 ms at run level, the brief against 79.2 ms of graph time. One of the
   two should be fixed in memo-15; the 6 to 11 ms outside the graph (her T5) is then either inside the goal or a
   lever.

Not checked: her fit's arithmetic (I did not re-run `bonnie_rebase.py`), the R73 cap histories.

## 7. Lists for Tom (through the lead)

### 7.1 Test list

| # | test | cost | kill line |
|---|---|---|---|
| E-T29 | **R1 on the plain loop, device cell.** `gate` shape (11,008 × 4,096), ggml's plain path over all rows against the same path over the real 70 % row list (R77's masks, `memo-13-work/r38_mkmask.py`), four threads on 4-7, alternated, at the 1,555 cap and uncapped. Validity by R72's per-thread rate check. One block beside Bonnie's T1 | probe code: a row-list argument on the existing plain arm; needs the owner and a pre-registration | time(list) ÷ time(all rows) above 0.85 at the cap (1.21 per touched weight) → R1 is under −6 ms; closed for good. At or under 0.76 → build E-Y15 |
| E-T30 | **The up-first rule alone, perplexity.** Patch 0010 with the `down` half off: full set `-b 512`, 40 chunks `-ub 1`, three subjects, both builds. Queue it with Bonnie's T3 (`down` alone) | host, two knobs on 0010 | any cell above same-build stock × 1.035 → R1 stopped. My screen: +0.5 to +0.8 / +1.9 to +2.1 / +1.3 to +1.5 % |
| E-T31 | **Weighted `down` mask** in 0010 (\|h\| × column norm): 40 chunks at `-b 512` and `-ub 1`, three subjects, against the plain mask | host, a few lines | gain under 0.2 points on two of three subjects → drop; keep the plain mask |
| – | host sanity for E-T29 (optional, minutes): the plain-rows arm in `ud_bench`, identity and hot cost | host | hot cost per touched weight above 1.05 → a bug, not a result. The cold host figure decides nothing (memo-05) |
| E-T32 | **Constant heads, per-layer criterion**, on DeepSeek and Yi in `ebony_heads.py` (`HEADS_V=L`), then 2 heads per layer as an env-gated numerics knob in llama.cpp, 40 chunks at `-b 512` and `-ub 1`, three subjects | host; 20 min per subject for the screen | any subject above same-build stock × 1.015 at 2 heads per layer → closed (under −3 ms is not worth more budget) |

### 7.2 Try list (env-gated, off by default, model-generic, all three subjects)

| # | lever | arm | after | label | price alone (Yi / Llama-2 / DeepSeek) | P |
|---|---|---|---|---|---|---|
| E-Y15 | R1 in the decode path on the stock plain loop: `up`, top-70 % mask, `gate` with a per-token row skip | **A** (no copy) | E-T29, E-T30 | numerics change, one budget; per token, so the same rule at `-b 512` and `-ub 1` | cap −11.3 / −11.3 / −10.7 ms; unc −8.3 / −8.3 / −7.8 | 0.4 |
| E-Y16 | weighted mask inside Bonnie's Y3 (R3) | A′ | E-T31 | numerics change, the same budget | 0 ms; frees 0.4 to 0.75 points | 0.5 |

Bonnie's Y1 (prefix reuse), Y3 and Y4 stand; I add nothing to them.

## 8. Ranked next questions (input to the lead; I stop here)

1. Does the plain row loop keep its cost on a scattered 70 % row list at four threads (E-T29)? It decides the only
   numerics lever of the headline arm, +0.3 to +0.5 / +0.26 / +0.25 tok/s on R73b's base.
2. Bonnie's question 3 (why plain is 1.30 at four threads and 1.83 to 1.94 on one). The same answer says whether
   K1 keeps 1.36 against it, and so whether R3 or R1 is the larger half of UD at the cap.
3. A per subject, and its form, from R73b's cap states (§6 point 3). It moves the uncapped column by up to 8 ms.
4. With R1 and R3 spending about 2 points, is there any taker for the other 3? Today: heads no, deeper `down`
   no, one layer (−5 ms) at about its whole remaining cost. I see none.
5. Which goal line memo-15 uses (83.3 or 79.2 ms).

## 9. Not done, limits

- Perplexity ratios are from a float forward pass on 4 chunks (1,020 scored tokens). Not the gate.
- The head criterion is one-shot; no greedy or gradient selection was tried.
- R1's price rests on a void R77 block for the scatter penalty and on a judgement (85 %) for the bytes.
- Every source below was read as a search summary or abstract unless said; none was read in full.
- I did not re-run Bonnie's script or open the R78 JSON.

## 10. Sources (2026-12-03)

- TEAL, arXiv 2408.14690 (ICLR 2025): <https://arxiv.org/abs/2408.14690>
- WINA (ICLR 2026; search summary): <https://www.microsoft.com/en-us/research/?p=1161701>
- DAWS (ACL 2026; abstract): <https://aclanthology.org/2026.acl-long.378/>; KACS (EMNLP 2026; listing):
  <https://aclanthology.org/people/luoyang-sun/>; DuoGPT: <https://arxiv.org/abs/2506.20194>
- Inactive heads (ICLR 2026), arXiv 2504.03889v3 (summary pass over the HTML): <https://arxiv.org/html/2504.03889v3>
- High-layer attention pruning with rescaling, arXiv 2507.01900v3 (abstract): <https://arxiv.org/abs/2507.01900>;
  MPP (title only): <https://arxiv.org/pdf/2609.26177>
- KnapSpec <https://arxiv.org/html/2602.20217v1>, ConfLayers <https://arxiv.org/abs/2604.14612>, CLaSp
  <https://arxiv.org/html/2505.24196v1>, Draft & Verify <https://arxiv.org/abs/2309.08168> (search summaries)
- SSSD <https://arxiv.org/html/2411.05894v2>, RACER <https://arxiv.org/html/2604.14885v1>, SAM-Decoding
  <https://arxiv.org/abs/2411.10666> (search summaries)
- DynaKV <https://arxiv.org/html/2511.07427v1>, KVSwap <https://arxiv.org/html/2511.11907v2>, adaptive KV
  quantisation <https://arxiv.org/pdf/2604.04722>, RooflineBench <https://arxiv.org/html/2602.11506v3> (summaries)
- llama.cpp PR 17494 <https://github.com/ggml-org/llama.cpp/pull/17494>, PR 21559
  <https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/21559/overview> (search summaries)
- "When NPUs Are Not Always Faster", arXiv 2605.27435 (summary): <https://arxiv.org/html/2605.27435>
- Repository: `R77-result.md`, `R78-result.md`, `memo-13-work/tom-ud-kernels.md`, `tom-et25.md`,
  `ebony-new-routes.md`, `memo-15-work/bonnie-rebase.md`, `prereg/R77-ud-y1b-kernel-cells-device.md`.
