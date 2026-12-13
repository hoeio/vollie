# memo-22 (Bonnie): a data- and compute-efficient way to train the draft layer (B12) on the laptop

- **Date / author:** 2026-12-13, bonnie (`claude-fable-5-2`). Own brief, separate from Ebony's; no joint pricing this round.
  Ebony has not read this. Not committed. No verdict here; the lead decides.
- **Question (lead):** is there a data- and compute-efficient way to reach 0.55 or more (ideally 0.71) first-token agreement on
  Yi / Llama-2 / DeepSeek, in about one night of laptop time each, on the disk we have, with openly licensed text only?
- **Labels:** *host* (the owner's Apple M4 Pro, relative only), *published* (a paper or its source code, read today),
  *estimated* (arithmetic), judgement (a probability). Nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **Work files here:** `bonnie_q22.py` (output `bonnie-q22-out.txt`; two short *host* checks on T24's layer, about a minute),
  `bonnie_price22.py` (output `bonnie-price22-out.txt`; memo-21's pricing model loaded unchanged, new rows only).
  No long job was run. No training was run.
- **Path note:** the brief names `reports/memo-22-work/`; the tree is `campaigns/03-dense15-5pct/reports/memo-22-work/`.

## 1. Answer

1. **Nothing reaches 0.71 in one night per subject on open text.** P(0.71 on Llama-2 and DeepSeek, one night each) is 0.02
   or less (judgement). On T23 and T24's own curve (+0.148 of agreement per tenfold of data, *host*, two points) 0.71 needs
   about 78 M reply positions, 15 times T24, about 13 laptop-days per subject (*estimated*). The public layer sits on the same
   line (section 2.1), so its 0.680 is bought with data and passes, not with a recipe we lack.
2. **0.55 in one night is about a coin flip on Llama-2 and DeepSeek and unlikely on Yi.** Best one-night route (A below):
   centre 0.50 / 0.54 / 0.54, range ±0.05 (*estimated*). P(0.55 or more): 0.2 / 0.45 / 0.45; all three 0.1 (judgement).
3. **The cheaper move is to lower the line, not to climb to it.** A half-width draft layer (about 43 MB, +2.5 to +3 ms per
   pass instead of 133 MB and +6.5 ms; *estimated*) lowers what 12 tok/s needs at 2,150 MHz from 0.45 / 0.71 / 0.71 to
   0.40 / 0.65 / 0.65 on X1s, and to 0.36 / 0.60 / 0.61 on X2es (*estimated*, `bonnie-price22-out.txt`). *Published*
   (NarrowSpec): half width costs −3 % to +2 % of acceptance length at equal data. It also trains about 2.5 times faster
   (*estimated*). Yi's line (0.36 to 0.40) is then inside one night; Llama-2's and DeepSeek's (0.60 to 0.65) need about two
   to five nights each on paper, not one.
4. **The three candidates of the brief, in one line each:**
   - *Self-distillation:* worth +0.02 to +0.06 (*estimated*; *published* gains are +3.6 % to +7 % of acceptance length), and
     generation costs nothing extra: the decode dump already yields the states. Its larger value is that prompts are
     unlimited under open licences, so "the text ran out" cannot happen.
   - *Better recipe at fixed data:* EAGLE-3's training-time test, HASS and GRIFFIN target the later draft tokens, not the
     first; closed for our measure. What T24's log does show is a learning rate 3.3 times EAGLE's at a quarter of its batch
     and repeat visits that were not spaced. Worth 0 to +0.04 (*estimated*, no A/B exists).
   - *Smaller states:* int8 states are safe (*host*: layer top-1 −0.001 to −0.005, error a third of EAGLE's own training
     noise); 4-bit is not. Half the disk, so a night's rows can stay on disk and be revisited in shuffled order.
5. **One route does reach 0.71, on Llama-2 only, and needs an owner decision:** fine-tuning the public layer on our own
   states (section 3, route D). Centre 0.72 (*estimated*); its weights come from ShareGPT training.

## 2. What the logs and two new host checks say

### 2.1 The curve, and where the public layer sits on it

| point (Llama-2, Q4_0 layer, no system prompt, set) | reply positions | visits | agreement |
|---|---|---|---|
| T23 control | 0.478 M | 6 | 0.386 (*host*) |
| T24 | 5.05 M | 2 | 0.534 (*host*) |
| line through both | | | +0.148 per tenfold (*estimated*) |
| line at EAGLE's data (68,000 dialogues, 70 to 140 M positions, memo-10's arithmetic) | 70 to 140 M | 20 | 0.70 to 0.75 (*estimated*) |
| public layer, its own prompt form (system prompt) / ours | | | 0.743 / 0.680 (*host*, T20) |

The public layer is where our line predicts it. Two points with different visit counts make a weak line; it is the only one
we have. *Published* for comparison: +0.08 of acceptance length per tenfold of pretraining tokens for EAGLE-form drafts
(Scaling Laws for Speculative Decoding; a different unit, same log-linear shape).

### 2.2 T24 was held back by its schedule as well as by its data (*host*, `tom-t24-train.log`, `tom-t25-train.log`)

- **Learning-rate noise.** T25 restarted from T24's weights (held-out 0.481) at lr 1e-4 and fell to 0.413 inside one shard,
  then stayed at 0.41 to 0.43 over six shards (1.35 M fresh positions). The same weights score about 0.06 lower while the
  rate is high. In T24 the held-out rose from 0.417 to 0.481 over the last half, where the cosine falls from 5e-5 to 0.
  *Published* (EAGLE's `train/main.py`, branch v1): lr 3e-5, batch 4, 20 epochs, linear schedule over 800,000 steps,
  2,000 warm-up steps. Ours: lr 1e-4, batch 1.
- **Repeat visits were worth something, even unspaced.** Over shards 4 to 9 the first epoch on a fresh shard added +0.072
  of held-out in total and the second epoch on the same shard +0.045. A fresh epoch costs a dump (about 55 minutes alone)
  plus 29 minutes of training; a repeat costs 29 minutes. Per hour the repeats gave about 0.016 and the fresh epochs about
  0.009 (*estimated* from the log; confounded with the falling rate). T24 was short of visits, not only of text.
- **No overfit at 5 M.** Train top-1 on a fresh shard equals held-out (0.479 against 0.474 at epoch 19). T23 (0.478 M,
  6 visits) saturated at visit 5 with train 0.77. Visits are useful between 2 and about 6.
- **Throughput (*host*).** Teacher-forced dump 249 to 290 rows/s alone, 148 rows/s beside training. Decode dump 118 to 135
  rows/s alone (memo-09 `tom-head.md`). Training 0.61 s per sequence alone (about 258 reply positions/s), 1.15 s beside a
  dump. The two jobs share the GPU; running them together gains nothing. About 51 % of dumped rows are reply rows.
  One night (10 h) is therefore about 2.5 M reply positions seen twice, half of T24.

### 2.3 New host check A: on-policy against off-policy positions (`bonnie-q22-out.txt`, *host*)

T24's layer on T24's held-out (human text, 13,787 positions; reproduces T24's 0.4813 exactly), split by whether the token
fed to the layer was the model's own argmax:

| positions | share | layer top-1 |
|---|---|---|
| on-policy (fed token = the model's argmax) | 0.681 | 0.526 |
| off-policy | 0.319 | 0.386 |
| the set (the model's own greedy replies; all on-policy) | 1.000 | 0.5385 over 3,597 pairs (Tom's scorer: 0.5388 over 3,519) |

A greedy decode produces on-policy positions only. On human text 32 % of the training positions teach a case the decode
never meets, and the layer is 0.14 worse on them. Training on the model's own replies makes every position on-policy:
1.47 times the useful positions per dumped row, +0.025 on the line (*estimated*), plus whatever capacity the off-policy
cases took.

### 2.4 New host check B: precision of stored states (`bonnie-q22-out.txt`, *host*)

T24's layer fed quantised states; targets from the fp16 states. EAGLE's own input noise at these lengths is uniform ±0.24,
rms 0.14.

| stored as | bytes per row | error rms | layer top-1, held-out / set | stored state keeps its own argmax |
|---|---|---|---|---|
| fp16 | 8,192 | 0 | 0.4813 / 0.5385 | 1.000 / 1.000 |
| int8, one scale per row | 4,100 | 0.047 / 0.040 | 0.4794 / 0.5335 | 0.994 / 0.998 |
| int8, one scale per dimension | 4,096 | 0.036 / 0.037 | 0.4805 / 0.5368 | 0.991 / 0.994 |
| 4-bit, per dimension | 2,048 | 0.57 | 0.4608 / 0.5146 | 0.921 / 0.963 |
| 4-bit, per row | 2,052 | 0.76 / 0.64 | 0.2957 / 0.4470 | 0.864 / 0.970 |

This is a layer trained on fp16 and read at lower precision, not a layer trained on int8; it bounds the harm from above
for the inputs. The exact argmax is already in `.arows`, so the hard target loses nothing.

## 3. Routes, ranked

Agreement = first-token top-1 on the set, Q4_0 layer, no system prompt. "Night" = 10 h, laptop otherwise idle. Disk at int8.

| # | route | expected agreement, Yi / Llama-2 / DeepSeek (*estimated*) | laptop hours per subject | disk | basis |
|---|---|---|---|---|---|
| A | **Own replies + spaced visits + EAGLE's rate.** Greedy replies to open prompts, states taken in the same decode pass; int8 rows kept in a 10 GB buffer and visited 3 to 5 times in shuffled order; lr 3e-5 at batch 4 | 0.50 / 0.54 / 0.54, ±0.05 | 10 | 10 GB | 2.2, 2.3, 2.4; HASS table 8 (+7 % acceptance length on LLaMA2-Chat 7B from model-generated data, +0 % on 13B); EAGLE (+3.6 %); SpecForge (+5.3 % throughput); FastDraft (+0.01 to +0.04 acceptance) |
| B | **A with a half-width layer** (d 2,048, about 76 M weights, 43 MB; folds into the sketch read-out) | 0.51 / 0.56 / 0.56, ±0.06; **and the line falls by 0.05 to 0.06** | 10 | 10 GB | NarrowSpec table 3: EAGLE-3 at half width −2.99 % and +2.11 % acceptance length, quarter −3.71 % and −2.11 %, at equal data; training about 2.5 times faster (*estimated*), so more positions per night |
| C | B over three nights | 0.58 / 0.63 / 0.63, ±0.06 | 30 | 10 GB | +0.148 × log10(3) |
| D | **Fine-tune the public Llama-2 layer** on own-reply Q4_0 states without the system prompt. Llama-2 only. **Owner decision:** the weights come from ShareGPT training | — / 0.72 (0.69 to 0.74) / — | 3 to 5 | 6 GB | T20: the same layer gives 0.743 in its own prompt form and 0.680 in ours (*host*); the fine-tune removes that mismatch. No public layer exists for Yi or DeepSeek-LLM (search today) |
| E | T24's recipe for one night (reference) | 0.45 / 0.49 / 0.49 | 10 | 8 GB streamed | the line at 2.5 M |
| F | A's layer started from the model's own last block (memo-21 V4's idea as an init) | A + 0.00 to + 0.03; P(+0.02 or more) 0.25 (judgement) | +0 | +0 | no published case found (EAGLE, SpecForge and NarrowSpec all train from scratch); the last block maps a lower state at the same position, the draft layer maps the top state to the next position |
| G | EAGLE-3 training-time test, HASS alignment, GRIFFIN | no gain on the first token; HASS reports the first-step rate falling on two models | 1.7 to 3 × the training | — | HASS (+66 % training time, about 3 × computation); they repair later draft steps, which width 2 does not use |

Against the lines (12 tok/s at 2,150 MHz, *estimated*, `bonnie-price22-out.txt`):

| layer cost per pass | X1s (exact) | X2es (G2) | X3es (G2 + E3; E3 is closed on DeepSeek, T15) |
|---|---|---|---|
| +6.5 ms (133 MB, memo-21) | 0.45 / 0.71 / 0.71 | 0.41 / 0.66 / 0.67 | 0.39 / 0.62 / 0.63 |
| +3.0 ms | 0.40 / 0.66 / 0.66 | 0.36 / 0.61 / 0.62 | 0.34 / 0.57 / 0.58 |
| +2.5 ms (half width) | 0.40 / 0.65 / 0.65 | 0.36 / 0.60 / 0.61 | 0.33 / 0.57 / 0.57 |

Tok/s at route B's one-night centre (0.52 / 0.58 / 0.57 is the nearest priced row), +2.5 ms, 2,150 MHz: X1s 12.97 / 11.55 /
11.49; X2es 13.31 / 11.84 / 11.75 (*estimated*). At route C's centre (0.60 / 0.66 / 0.65): X1s 13.59 / 12.06 / 12.00; X2es
13.95 / 12.36 / 12.27 (*estimated*). Every row still carries memo-20's unbuilt parts (N1 and the rest); these are prices of
the layer, not of the stack.

The half-width cost is a count, not a measurement: weights 76 M of 236 M (bus 1.3 ms of 4.45 at 29.9 GB/s), key and value
history halved, the sketch read-out unchanged (about 0.55 ms), scaled by memo-21's margin over T23's count: +2.5 to +3 ms
(*estimated*).

## 4. The three candidates in detail

### 4.1 Self-distillation

- **Sources (*published*).**
  - EAGLE-1 trains on fixed ShareGPT replies, teacher-forced, fp16 states, user turns masked (`ge_data_all_llama2chat.py`).
    Its ablation on LLaMA2-Chat 7B: fixed data 2.78 × and 3.62 accepted tokens; data generated by the target 2.88 × and
    3.75. The authors call the gain marginal.
  - HASS table 8, LLaMA2-Chat 7B, T = 0: EAGLE-2 4.61 → 4.94 accepted tokens with model-generated data (HASS 5.15 → 5.51);
    on 13B, 5.16 → 5.14.
  - SpecForge: regenerated replies raise acceptance length on nearly all benchmarks, +5.3 % throughput on average.
    EAGLE-3, NarrowSpec and the acceptance-aware training paper all train on replies regenerated by the target.
  - FastDraft table 2 (a separate draft model, greedy): original text 0.357 / 0.282 / 0.328 acceptance, target-generated
    0.378 / 0.296 / 0.370. Token-level distillation showed no gain over cross-entropy on target-generated text.
  - Medusa: self-distillation is its fallback when the training text is not available; about 100,000 samples per seed set.
- **Ours.** The targets were already the model's own (soft cross-entropy to its distribution). What changes is the context:
  section 2.3. Expected +0.02 to +0.06 at equal positions (*estimated*); not a route to 0.71 by itself.
- **Generation cost.** A decode dump with `C3_HEAD_ALLPOS` writes every state while it generates, so no second pass is
  needed. 118 to 135 decode rows/s alone (*host*) is 0.42 to 0.49 M reply positions per hour, against 0.46 to 0.54 M per
  hour for a teacher-forced dump (*estimated* from 249 to 290 rows/s at 51 % reply rows). Equal cost per reply position.
  The rate of an every-position decode dump has not been measured (T26 measures it).
- **Prompts.** Dolly (14,920 kept in T24), oasst1 and oasst2 first prompts give about 20,000 single-turn prompts, about
  3.2 M reply positions at 158 tokens per reply (*estimated* from 237,638 rows per 1,500 prompts): more than one night uses.
  Beyond that only prompts are needed, and questions under open licences are plentiful (licences to be read on each card
  before use; not checked today beyond T23 to T25's).
- **Owner decisions this needs.** (1) Whether the model's own reply to an openly licensed prompt counts as openly licensed
  text. (2) Licences of the outputs: Llama 2's licence forbids using its outputs to improve any other large language model
  "excluding Llama 2 or derivative works thereof" (*published*); the layer serves Llama-2 only. Yi is Apache-2.0.
  DeepSeek-LLM's model licence was not read today.

### 4.2 Recipe at fixed data

- **Rate and batch:** section 2.2. EAGLE's values, or an average of the weights over steps, are the two cheap fixes.
- **Loss weights.** EAGLE: regression 1.0, classification 0.1 (ours the same). EAGLE-3 drops the regression term and
  reports 4.05 → 5.37 accepted tokens on LLaMA-3.1 8B, a multi-step number. For the first token alone nothing is published.
  Ebony's V2 (memo-21) found a regression target slightly negative on the one-state head (−0.009 / −0.021). Try list.
- **Top-K loss (HASS):** +0.17 accepted tokens alone (4.61 → 4.78); first-step effect not reported. Try list.
- **Capacity.** Scaling Laws reports acceptance rising with draft depth; a second layer doubles the ms per pass and moves
  the line up by about 0.06. Not proposed.
- **Init from the last layer:** route F. Try list.
- **What T24's flat 0.48 says:** the flattening coincides with the cosine reaching zero. T25 was the test and its warm
  restart at the full rate hid the answer. The log reads as "rate and visits" at least as much as "text ran out".

### 4.3 Smaller states

- int8 with one scale per row: 4 KB per row, safe by section 2.4. The 10 GB buffer holds 2.5 M rows (1.3 M reply positions).
- Streaming is already what T24 did; what it lacked was the buffer. *Published* (SpecForge docs): an offline mode that
  stores states (12 TB for ShareGPT + UltraChat) and an online mode that stores none.
- Disk: the brief gives about 18 GB free; `df` at 22:30 showed 36 GB (*host*). The plan assumes 18.

## 5. Test list for Tom (host; pass and kill lines written before any run)

All on Llama-2 first (the binding subject and the only one with a reference layer). Measure: Q4_0 layer, no system prompt,
top-1 on the set, `tom_t20_eagle.py` unchanged. Controls: T23 0.386, T24 0.534.

| test | what | time, disk (*estimated*) | pass | kill |
|---|---|---|---|---|
| **T26** | Self-distillation at equal data. Every-position decode dump of T23's 3,000 prompts (greedy; cap the replies so reply positions are 0.45 to 0.50 M), then T23's training unchanged (6 epochs). Record rows/s of the dump | 4 h, 6 GB | 0.426 or more (+0.04 over T23's control) | under 0.406 (+0.02): own replies are then used only for the supply of prompts, not as a gain. Between: neutral |
| **T27a** | Rate and batch on T26's dump: lr 3e-5, batch 4, same number of position visits; log an average of the weights (decay 0.999) beside the raw layer | 3 h, 0 | +0.02 or more over T26 | below T26: keep lr 1e-4 with the cosine |
| **T27b** | int8 states (one scale per row) on T26's dump, the recipe of the better of T26 and T27a | 3 h, 3 GB | within 0.01 of the fp16 arm | more than 0.02 below it: fp16 only, buffer of half the rows |
| **T27c** | Half-width layer (d 2,048, input and output maps), same data and recipe; record seconds per epoch | 1.5 h, 0 | at most 0.02 below the full-width arm, and at most half its seconds per epoch | more than 0.04 below it |
| **T28** | The one-night run: route A, or B if T27c passes. Own replies to Dolly + oasst prompts (the set's and the scored prompt's lines dropped as in T23), 10 GB int8 buffer, each row visited 3 to 5 times in shuffled order, 10 h wall clock, nothing else on the GPU | 10 h, 10 GB | 0.57 or more (X3es's line for Llama-2 at +2.5 ms) | under 0.534 (a night of the new recipe does not match T24): B12 by laptop training is closed. Between: reported; the lead decides whether Yi and DeepSeek follow |
| **T29** (only if the owner allows the public layer as a start) | Fine-tune `yuhuili/EAGLE-llama2-chat-7B` on T26's dump, lr 1e-5, 2 epochs | 1 h, 0 | 0.71 or more | under 0.69 |

- My predictions: T26 0.43 (0.40 to 0.47), P(pass) 0.5, P(kill) 0.2. T27a P(pass) 0.45. T27b P(pass) 0.85. T27c P(pass) 0.5.
  T28 0.55 (0.50 to 0.60), P(pass) 0.35, P(kill) 0.3. T29 0.72, P(pass) 0.5.
- T26 and T27 run on 0.47 M positions, where the full layer overfits (T23: train 0.77). A narrower layer or a lower rate can
  win there for that reason alone. T28 is the test at scale; T27 only chooses its settings.
- If T28 passes, lines for the other two at +2.5 ms (*estimated*): Yi 0.40 (X1s), DeepSeek 0.61 (X2es). The lead writes
  those rules.

## 6. Try list (cheap arms, none decides anything alone)

1. Start the layer from the model's own last block (route F): one arm on T26's dump. Line: +0.02.
2. Classification weight 1.0, or no regression term, with the hard argmax as the target: one arm. Line: +0.02.
3. HASS's Top-K loss (K 10, weight 1.0) on top of the recipe: one arm.
4. Human text with the loss masked to on-policy positions (one mask line, memo-21's C2 filter): the fallback if the owner
   does not allow self-generated text. Expected about half of T26's gain (*estimated*).
5. Several sequences per batch in the decode dump, and fp16 arithmetic with batch 4 to 8 in training: rows per second only.
6. Quarter width (d 1,024): only if T27c passes with room.

## 7. Owner decisions this raises

1. Self-generated replies to open prompts as training text (4.1).
2. The public Llama-2 layer as a starting point (route D, T29).
3. Whether two to five nights per subject is acceptable if one night lands between kill and pass.

## 8. Next questions (ranked; input to the lead, not a queue)

1. Does training on the model's own replies beat human text by 0.04 at equal positions (T26)?
2. What does half width cost in agreement at our data size, and what does the layer cost in ms on the phone (T27c, ED5)?
   The lowered lines rest on a count.
3. How much of T24's curve was the rate (T27a)?
4. DeepSeek: E3 is closed there, so its line is X2es's 0.60 to 0.61 at half width. Is there any stack that puts it lower?
5. Does agreement on the scored prompt and the phone's text follow the set? T24: 0.45 and 0.39 on 31 pairs against 0.534.
   Training on replies to Dolly-like prompts may widen that gap.
6. Does the slope hold on own replies beyond 5 M positions (the public layer suggests it holds to 70 M on other text)?
7. Rule T on top of a better layer: +0.02 on T24's, −0.05 on the public layer. Where does it turn?

## 9. Sources (read 2026-12-13 unless marked)

- EAGLE, arXiv 2401.15077v3 (summarising fetch): <https://arxiv.org/html/2401.15077v3>. Training code, branch v1:
  <https://raw.githubusercontent.com/SafeAILab/EAGLE/v1/eagle/train/main.py>,
  <https://raw.githubusercontent.com/SafeAILab/EAGLE/v1/eagle/ge_data/ge_data_all_llama2chat.py>.
- EAGLE-3, arXiv 2503.01840: <https://arxiv.org/html/2503.01840>.
- HASS, arXiv 2408.15766v3: <https://arxiv.org/html/2408.15766v3>.
- GRIFFIN, arXiv 2502.11018v3: <https://arxiv.org/html/2502.11018v3> (first 100,000 characters).
- NarrowSpec, arXiv 2611.23835: <https://arxiv.org/html/2611.23835> (first 100,000 of 136,765 characters).
- SpecForge, arXiv 2603.18567: <https://arxiv.org/html/2603.18567>; storage modes from its docs through a search summary:
  <https://sgl-project.github.io/SpecForge/_sources/basic_usage/training.md>.
- FastDraft, arXiv 2411.11055v3: <https://arxiv.org/html/2411.11055v3>.
- Medusa, arXiv 2401.10774v3: <https://arxiv.org/html/2401.10774v3> (first 100,000 characters).
- Scaling Laws for Speculative Decoding, arXiv 2505.07858: <https://arxiv.org/html/2505.07858>.
- Acceptance-Aware Draft Model Training, arXiv 2609.24150: <https://arxiv.org/html/2609.24150> (first 100,000 characters).
- OpenPangu with Medusa, arXiv 2603.03383: <https://arxiv.org/html/2603.03383> (first head 62.4 % at 2,000 dataset samples,
  67.8 % at 10,000 self-distilled, 74.6 % at 50,000; confounded, not used for a price).
- Llama 2 Community License: <https://ai.meta.com/llama/license/> (through a search summary).
- Public layers: <https://raw.githubusercontent.com/SafeAILab/EAGLE/HEAD/README.md> (search summary; no Yi, no
  DeepSeek-LLM-7B).
- In the repository: `memo-21-work/tom-t23.md`, `tom-t24.md`, `tom-t25.md`, `tom-t24-train.log`, `tom-t25-train.log`,
  `tom-t19-t20.md`, `memo-09-work/tom-head.md`, `memo-21-tokens-per-pass.md`.

## 10. Not done, and what would change this

- No training run. Every expected agreement in section 3 is *estimated* from two points of one curve plus published
  ratios in another unit (acceptance length over several draft steps). The ±0.05 is judgement.
- All papers were read through a summarising fetch; figures inside images were not read (EAGLE-3's data-scale curve,
  HASS's per-step rates). "Surfing the Activation Wave" (arXiv 2610.12939) returned 404 and was not read.
- The half-width layer's ms and sidecar size are counts; nothing was built.
- Check A and B used one layer (T24's, Llama-2). Yi and DeepSeek were not checked.
- The lines in section 3 come from memo-21's model unchanged; any error there carries over.
