# memo-33, Bonnie's lane: tokens per pass that 12 tok/s needs, and the nearest multi-token stack

- **Date / author:** 2026-12-25, bonnie (`claude-fable-5-2`). Lead's brief for joint round memo-33. Not committed. No verdict here.
- **Labels:** *device* = quoted from a named round; *host* = quoted; *published* = a web page, with how it was read; *estimated* =
  arithmetic of this memo; judged = no measurement behind it. **Every tok/s, ms, tau and required acceptance here is *estimated*; every
  probability is a judgement.** No model was loaded, nothing was built or trained, nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **Files (this folder):** `bonnie_perpass33.py` → `bonnie-perpass33-out.txt` (seconds; `taskpolicy -b nice -n 19 python3 -I -B`). It is a
  small closed model, **not** memo-32's chain. Self-test: the lead's R87 row at the `Pb` rates (7.2 / 6.8 / 6.4), memo-32's bound with free
  joins at 45.2 (11.62 / 10.22 / 9.97), today's CPU decode (7.55 / 6.44 / 6.53, *device*), a width-2 pass at 1.12 to 1.28 of a width-1 pass.
- **Web (2026-12-25):** EAGLE's Table 8 for LLaMA2-Chat 7B at temperature 0 gives acceptance by draft depth 0.73 to 0.81 at the first
  position, then 0.66 to 0.76, 0.62 to 0.73, 0.64 to 0.74, 0.62 to 0.72 ([arXiv 2401.15077v3](https://arxiv.org/html/2401.15077v3), search
  summary). So each deeper position holds 0.90 to 0.94 of the one before. llama.cpp's OpenCL release notes name a "cooperative-k dp4a
  small-batch GEMM" for the Adreno 840 and 850 and a Q4_0 GEMM for mixture models; nothing for an Adreno 660 and no cost of a second
  activation column ([b13532](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b13532),
  [b13545](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b13545), search summary, pages not opened, no dates).
  The cost of a second column on this GPU is still unpublished and unmeasured.

## 1. Answer

1. **Nothing reaches 12 on all three. My P(12 on all three) for the best stack is about 0.0005 (0.0001 to 0.002; 0.0002 as a plain product, raised after Ebony's review, section 7).** The best stack is
   width 2 on the lane with one join per FFN, the shortlist head and a trained draft layer (W2 + FF + HS + layer).
2. **A wider pass does not lower the requirement. Width 2 is the best width whenever joins are cheap; width 3 only ties it when joins are dear.**
   Both engines become compute-bound at width 2 (section 2), so each further position costs 0.3 to 0.4 of a pass and must be accepted
   more often than that to pay. Trees do not help: at these widths the best tree is the chain.
3. **With launched joins, 12 needs a first-guess acceptance of 0.65 / 0.89 / 0.85** (layer, HS, one join per FFN, every byte at 45.2 GB/s).
   The best value measured here is 0.680 on the set (public Llama-2 layer, *host*); our own layers reached 0.342 / 0.534 / 0.387 (*host*).
4. **With joins at zero, 12 needs 0.33 / 0.59 / 0.53 at 45.2 GB/s and 0.48 / 0.64 / 0.67 at R87's `Pb` rates.** That is in reach of a layer
   trained for days, not of today's heads on Llama-2. At R87's `res` rates (hot) no width reaches 12 at any acceptance with launched
   joins; with free joins the need is 2.87 tokens of 3 or more, which no chain gives.
5. **The CPU-only path cannot reach 12 at any width, even if every guess is right** (width 2, tau 2: 11.09 / 9.56 / 9.48). Extra positions
   buy it +5 to +19 % with today's heads (8.97 / 6.79 / 7.13 on the scored prompt against 7.55 / 6.44 / 6.53).
6. **Three unmeasured inputs decide the rest, in this order:** the join price inside one GPU submission, the cost of a second column on
   the Adreno, and the acceptance of a draft layer on Yi and DeepSeek. The first two need no training and about 10 phone minutes.

## 2. What an extra position costs, and where compute replaces the bus

| engine | cost of w positions ÷ 1 | label | arithmetic rate by width, GB/s of body bytes (w 1 / 2 / 3 / 4) | its bus share | compute-bound from |
|---|---|---|---|---|---|
| CPU, no-sub kernel, 2,150 | 1.65 at w 2; 3.08 at w 4; 0.71 to 0.79 per position at 16 | *host* (memo-19 T1) at w 2 and 16; A78 count (*estimated*) 1.67 to 1.71 and at w 4; w 3 interpolated (judged) | 43.5 / 26.4 / 18.5 / 14.1 (*estimated* fit of *device* R81) | 27 to 30 alone; 19.9 to 21.5 beside the GPU (*device*, R87 D3) | w 2 alone; w 2 to 3 beside the GPU (w 2 once it takes the bus the GPU frees); **w 2 at 1,555** (× 0.70) |
| CPU with b1s arithmetic (× 1.22, R85) | assumed the same | judged: b1s was never built for k positions, and was killed at width 1 (R86) | 53.1 / 32.2 / 22.6 / 17.2 | the same | w 3 alone; w 3 to 4 beside the GPU |
| GPU row kernel, 840 MHz | **never measured**; 1.7 at w 2 (1.4 to 2.1) | judged; upstream's multi-column kernel was 3.3 × (*device*, R75) | 28.3 / 16.6 / 11.8 / 9.1 (w 1 *device*, R86 K) | 17 to 25 beside the CPU | **w 2**; already at w 1 when hot (13.8 to 16.0, *device*, R87) |
| attention and other ops | × w | judged (memo-10: the KV read is shared; not measured) | – | – | – |

Both engines together, Llama-2 (the others within 1 GB/s): at 45.2 the sum is 45.2 / 37.8 / 27.8 / 21.7 / 15.1 GB/s at w 1 / 2 / 3 / 4 / 6; at
`Pb` 42.1 / 36.8 / 27.1 / 21.3; at `res` 37.5 / 27.3 / 19.7 / 15.3. **The bus is the limit only at width 1. From width 2 on both engines are
limited by arithmetic**, cool or hot. That is campaign 1's R20 again: past the first cheap position, k tokens cost about k × one.
CPU alone: 27.2 / 22.8 / 17.2 / 13.6 GB/s; a width-2 pass costs 1.26 of a width-1 pass.

## 3. Requirement table: tokens per pass needed for 12

Guess priced as a one-state head (1.9 ms per extra position). "–" = more than the width can give. The w 1 column is the tok/s of the stack
with no draft. Joins: 230 us each (*device*, R87 cool); the `res` rows use 440 us (R87 hot) and serial terms × 1.25. No HS in this table.

| rate | joins | Yi: w 1 tok/s; tau at w 2 / 3 / 4 / 6 | Llama-2 | DeepSeek |
|---|---|---|---|---|
| 45.2 | launched, 4 per layer | 8.56; 1.77 / 2.30 / 2.86 / 3.97 | 7.78; 1.97 / 2.57 / 3.20 / 4.47 | 7.75; – / 2.72 / 3.38 / 4.73 |
| 45.2 | one per FFN (3 per layer) | 9.16; 1.66 / 2.19 / 2.74 / 3.86 | 8.27; 1.86 / 2.46 / 3.09 / 4.35 | 8.20; 1.96 / 2.60 / 3.27 / 4.61 |
| 45.2 | zero | 11.57; **1.34** / 1.87 / 2.41 / 3.51 | 10.19; **1.54** / 2.14 / 2.76 / 4.01 | 9.95; **1.62** / 2.26 / 2.92 / 4.25 |
| `Pb` 37.2 / 42.1 / 38.0 | launched | 7.57; 1.92 / 2.40 / 2.97 / 4.12 | 7.43; – / 2.62 / 3.25 / 4.55 | 6.96; – / 2.85 / 3.54 / 4.94 |
| `Pb` | one per FFN | 8.03; 1.81 / 2.29 / 2.85 / 4.00 | 7.87; 1.90 / 2.51 / 3.14 / 4.43 | 7.32; – / 2.73 / 3.42 / 4.82 |
| `Pb` | zero | 9.83; 1.48 / 1.96 / 2.52 / 3.66 | 9.59; 1.58 / 2.18 / 2.81 / 4.08 | 8.67; 1.77 / 2.39 / 3.07 / 4.46 |
| `res` 32.4 / 37.5 / 33.4 | launched or one per FFN | 5.68, 6.19; – at every width | 5.68, 6.20; – | 5.34, 5.76; – |
| `res` | zero | 8.48; – / 2.87 / 3.72 / 5.44 | 8.49; – / – / 3.91 / 5.74 | 7.53; – at every width |
| CPU only (no lane) | none | 7.55; – / 2.88 / 3.66 / 5.26 | 6.44; – at every width (to w 8) | 6.53; – at every width |
| CPU only, b1s arithmetic (judged) | none | 1.92 / 2.50 / 3.17 / 4.52 | – / 2.98 / 3.77 / 5.39 | – / – / 3.89 / 5.56 |

- **"45.2" is the brief's case, not a forecast:** every body byte at the full sum at width 1. Memo-32's lane model delivers 40.0 to 40.4.
- With HS, width 2 and free joins the need is 1.25 / 1.49 / 1.43 at 45.2 and 1.38 / 1.53 / 1.56 at `Pb` (head as guesser); with a layer's
  6.5 ms it is 1.31 / 1.55 / 1.50 and 1.44 / 1.59 / 1.62. With one launched join per FFN: 1.61 / 1.86 / 1.79 (layer, 45.2).
- These are centres. With memo-32's median factor (0.94 / 0.92 / 0.92 on tok/s) every need rises by about 7 to 9 %.
- The need per width grows by 0.53 to 0.67 of a token per added position. A chain adds at most p × 0.92^k there, so widening pays only
  above an acceptance of about 0.75, and then only by a little.

## 4. The acceptance each requirement implies, against what was measured

Model: tau = 1 + 0.93 × (sum of the chain's path probabilities). The 0.93 is the *host* ratio (tau − 1) ÷ top-1 on the set (0.90 to
0.95; T20, T23, T24). Depth k holds with p × 0.92^(k−1) (*published* for a layer; **no depth-2 number exists for our heads or layers**).
Tree: best-first, a sibling holds in 0.18 of the misses (*estimated*, memo-10; never counted). A sibling is worth (1 − p) × 0.18 and the
chain's next node p × 0.92 p, so **for p above 0.36 the best tree up to width 4 is the chain**; the two columns are one.

Required first-guess acceptance p (chain = tree), the draft's own cost included, HS in:

| guesser (ms per depth; memory) | rate, joins | Yi: w 2 / 3 / 4 | Llama-2 | DeepSeek |
|---|---|---|---|---|
| head (1.9 ms; about 40 MB) | 45.2, one per FFN | 0.59 / 0.69 / 0.77 | 0.86 / 0.84 / 0.88 | 0.78 / 0.80 / 0.86 |
| head | 45.2, zero | **0.27** / 0.54 / 0.68 | **0.53** / 0.70 / 0.80 | **0.47** / 0.67 / 0.78 |
| head | `Pb`, zero | 0.41 / 0.58 / 0.71 | 0.57 / 0.72 / 0.82 | 0.60 / 0.72 / 0.81 |
| half-width layer (2.75 ms; 43 MB) | 45.2, zero | 0.28 / 0.55 / 0.69 | 0.54 / 0.71 / 0.81 | 0.48 / 0.68 / 0.79 |
| layer (6.5 ms; 133 MB + about 20 MB of its KV) | 45.2, one per FFN | 0.65 / 0.74 / 0.82 | 0.93 / 0.89 / 0.93 | 0.85 / 0.85 / 0.90 |
| layer | 45.2, zero | **0.33** / 0.60 / 0.73 | **0.59** / 0.76 / 0.85 | **0.53** / 0.72 / 0.83 |
| layer | `Pb`, one per FFN | 0.80 / 0.78 / 0.85 | 0.97 / 0.91 / 0.94 | 0.99 / 0.90 / 0.93 |
| layer | `Pb`, zero | 0.48 / 0.64 / 0.76 | 0.64 / 0.78 / 0.86 | 0.67 / 0.77 / 0.86 |
| layer, CPU only | – | – | – | – |

Every first-guess acceptance measured in this project (*host*; top-1 | tokens per pass at width 2):

| guesser | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| one-state head (T3; 1,500 prompts), set | 0.349 \| 1.306 | 0.449 \| 1.402 (3,000 prompts: 0.487 \| 1.437) | 0.457 \| 1.426 |
| head + rule T, set | 0.404 \| 1.359 | 0.497 \| 1.450 | 1.472 |
| head + rule T, scored prompt, host text / phone's text (31 pairs) | 0.548 \| 1.524 / 1.524 | 0.419 \| 1.333 / 1.280 | 1.391 / 1.455 |
| lever M head (memo-09) | 0.379 | 0.497 | – |
| own layer, 0.44 to 0.48 M positions (T23), set | 0.342 \| 1.308 | 0.386 \| 1.352 | 0.387 \| 1.360 |
| own layer + rule T (T23), set | 0.407 \| 1.370 | 0.458 \| 1.415 | 0.461 \| 1.433 |
| own layer, 5.05 M positions (T24, Q4_0), set / scored / phone's text | – | 0.534 \| 1.502 / 0.452 \| 1.455 / 0.387 \| 1.333 | – |
| T24 layer + rule T, set / scored / phone's text | – | 0.554 \| 1.530 / 0.548 \| 1.524 / 0.452 \| 1.391 | – |
| public layer (T20, Q4_0, no system prompt), set / scored / phone's text | – | 0.680 \| 1.640 / 0.774 \| 1.684 / 0.645 \| 1.524 | – |
| selector's ceiling over head and copy, set (memo-21) | 1.42 | 1.53 | 1.55 |
| depth 2, any guesser; siblings (top-2) | never measured | never measured | never measured |

Reading:

- **With launched joins, no measured guesser meets any cell on Llama-2 or DeepSeek.** The need (0.84 to 0.93) is above the public layer.
- **With free joins at 45.2 and HS, today's heads meet the need on Yi and DeepSeek on the scored prompt, and miss on Llama-2:**
  tau measured 1.524 / 1.333 / 1.391 on the host text and 1.524 / 1.280 / 1.455 on the phone's text, against a need of 1.25 / 1.49 / 1.43.
  The T24 layer with rule T gives Llama-2 1.524 on the host text and 1.391 on the phone's (need 1.55 with the layer's cost): still short.
  Only the public layer clears it (1.684 / 1.524), and it is not a layer "trained by a committed script from the served file".
- **Rule T is free and stays in.** It lowers a 0.68 layer (T20), so a stack uses it with heads and with weak layers only.
- **The draft's cost matters less than its acceptance:** the layer's extra 4.6 ms raises the need by 0.06. The half-width layer saves 0.05.

**When 31 pairs are too few.** The official prompt is one fixed text, so its tau is a constant of the build, not a sample: for the claim
itself 31 pairs are exact. They are too few for three other uses. (a) Comparing two guessers: 1 sd of top-1 is 0.08 to 0.09, so a
difference under 0.18 is not resolved (the T24 layer's 0.452 against the head's 0.419 is not). (b) Predicting the phone's value from the
host's: Llama-2's two texts differ by 0.05 to 0.16 of tau for the same guesser. (c) Choosing a rule or a width on it, which would fit the
claim's text. Use the set (3,519 pairs, 1 sd 0.008) for choices; about 300 pairs of the official prompt's kind (1 sd 0.03) would say
whether Llama-2's low value is the prompt or the model. T11 says the prompt: it sits at the 6th percentile of Llama-2's windows.

## 5. Stacks repriced with R87's inputs

Centre | × memo-32's median factor. FF and HS in every lane row below the first; the draft layer costs 6.5 ms per pass.

| stack | 45.2 | `Pb` | `res` (hot joins) |
|---|---|---|---|
| lane (b), 4 launched joins | 8.56 / 7.78 / 7.75 \| 8.03 / 7.14 / 7.14 | 7.57 / 7.43 / 6.96 \| 7.10 / 6.82 / 6.41 | 5.68 / 5.68 / 5.34 \| 5.33 / 5.22 / 4.92 |
| (b) + FF + HS | 9.62 / 8.42 / 8.84 \| 9.02 / 7.73 / 8.14 | 8.39 / 8.01 / 7.82 \| 7.87 / 7.35 / 7.20 | 6.45 / 6.31 / 6.15 |
| the same, joins free (bound) | 12.31 / 10.42 / 10.90 | 10.36 / 9.80 / 9.39 | 8.98 / 8.69 / 8.21 |
| **W2 + FF + HS, head + rule T, scored prompt** | 11.82 / 9.13 / 9.88 \| 11.09 / 8.38 / 9.10 | 10.94 / 8.95 / 9.26 \| 10.26 / 8.21 / 8.53 | 7.71 / 6.37 / 6.56 |
| the same, joins free | 14.40 / 10.84 / 11.68 \| 13.51 / 9.95 / 10.75 | 13.11 / 10.59 / 10.81 | 9.94 / 8.07 / 8.15 |
| W2 + FF + HS, head + rule T, set | 10.63 / 9.86 / 10.41 | 9.83 / 9.67 / 9.75 | 6.93 / 6.89 / 6.92 |
| W2 + FF + HS, layer at 0.55 on all three | 11.33 / 9.93 / 10.32 \| 10.62 / 9.12 / 9.51 | 10.51 / 9.74 / 9.69 | 7.44 / 6.97 / 6.90 |
| the same, joins free | 13.70 / 11.71 / 12.12 \| 12.85 / 10.75 / 11.16 | 12.52 / 11.45 / 11.25 | 9.51 / 8.76 / 8.51 |
| **W2 + FF + HS, layer at 0.68 on all three** | 12.16 / 10.65 / 11.07 \| 11.41 / 9.77 / 10.19 | 11.28 / 10.45 / 10.39 \| 10.58 / 9.59 / 9.57 | 7.99 / 7.48 / 7.41 |
| **the same, joins free** | **14.70 / 12.55 / 12.98** \| 13.79 / 11.52 / 11.95 | 13.44 / 12.27 / 12.06 \| 12.60 / 11.26 / 11.10 | 10.21 / 9.40 / 9.13 |
| W2 + FF + HS, every guess right | 14.65 / 12.77 / 13.26 | 13.59 / 12.53 / 12.45 | 9.65 / 9.01 / 8.91 |
| W3 chain + FF + HS, layer 0.68, joins free | 12.99 / 11.17 / 11.53 | 12.44 / 10.96 / 11.01 | 8.98 / 8.26 / 8.05 |
| CPU only, W2, head + rule T, scored / set | 8.97 / 6.79 / 7.13; 8.09 / 7.33 / 7.49 | – | – |
| CPU only, W2, layer at 0.68 / every guess right | 9.28 / 7.98 / 8.00; 11.09 / 9.56 / 9.48 | – | – |

- **Buildable with nothing trained and nothing new measured** (launched joins, today's heads, cg at its judged 1.7): 11.1 / 8.4 / 9.1 at the
  median on the scored prompt at 45.2, 10.3 / 8.2 / 8.5 at `Pb`. Memo-32's row for the same stack with B1 was 10.13 / 7.76 / 8.51; mine is
  0.6 to 1.0 higher because the "45.2" case gives the lane the full sum. At `Pb` the two agree within 0.5.
- **Perplexity:** the draft is exact (the model verifies). Lane × HS × FF = 1.020 / 1.017 / 1.014 (*host*, measured alone; FF not measured,
  taken as 1.000). Inside the budget. Width 2 with the column rule is not priced: the rule's kernels are closed (R87).
- **Memory:** memo-32's width-2 rows are 3.60 to 3.65 / 4.05 to 4.10 / 4.05 to 4.13 GB in total; a 133 MB layer in place of the head adds
  about 0.11 GB: 3.7 / 4.2 / 4.2 GB. R87 D1 held the copies at design size with 2.4 to 2.5 GB available, without a KV cache or the app's
  model. Whether 4.2 GB holds in the app is not known (judged 0.5). The CPU-only rows need 3.4 / 3.8 / 3.8 GB plus the draft and are safe.
- **Memo-32's other stacks:** every row with the column rule (GD, NS, NS2, ND, ND2) falls with R87's Z and D4 kills; C8 rows fall with E32-1.
  What survives is (b), FF, HS, B1 and width 2. B1 is not priced here (it needs a GPU attention kernel); in memo-32 it was worth +0.2 to +0.4.

**Check of the lead's arithmetic in R87-result section 5.** The `Pb` row (7.2 / 6.8 / 6.4), the free-join bounds on Q4_0 (11.5 / 10.1 / 9.9;
9.8 / 9.5 / 8.6; 8.7 / 8.7 / 7.8) and the reading are right: I get 7.10 / 6.82 / 6.41 and 11.57 / 10.19 / 9.95, 9.83 / 9.59 / 8.67. Three corrections:

1. **The `res` row (6.5 / 6.3 / 5.9) prices joins at the cool 230 us.** The same state measured 440 us. With hot joins and serial terms at
   1,555 the row is **5.3 / 5.2 / 4.9** (5.68 / 5.68 / 5.34 before the median factor). So in heat the first lane build is 1.2 to 2.2 below
   today's CPU path, not 0.1 to 1.0. The caution in that section (a hot probe against a gated decode) still applies.
2. **The bounds carry no median factor and the lane rows do.** Like for like, the free-join bound at 45.2 is 10.9 / 9.4 / 9.2.
3. **"Perfect balance" hides that the measured sums are kernel rates, not bus limits.** In the `res` cell the GPU ran at its hot
   arithmetic (12.5 to 16.0 beside the CPU against 13.8 to 16.0 alone). Fewer bytes on the GPU would not have made it faster there.

## 6. Probability, the inputs that move it, and the cheapest tests

**P(12 on all three in a claim round) for W2 + FF + HS + layer: about 0.0002** (the product of the judgements below; 0.0001 to 0.001).

| factor | P | why |
|---|---|---|
| joins at 60 us or less inside a submission exist | 0.15 | D2 killed as written; the event-visibility reading is unproven; R76 saw 14 us for a queued kernel |
| a second GPU column at cg 1.5 or less | 0.30 | never measured; upstream's kernel 3.3 × |
| a guesser at the needed acceptance on all three, on the official prompt | 0.10 | needs 0.52 to 0.68 on Llama-2 and DeepSeek; best own layer 0.534 after 20.5 laptop-hours; Llama-2's official text is a bad draw |
| the claim round runs near the 45.2 or `Pb` rates, not `res` | 0.5 | 32 tokens from a gated start; R87's sums fell within one block |
| 4.2 GB resident in the app | 0.5 | section 5 |
| FF and HS hold their perplexity together and FF builds | 0.55 | FF unmeasured |
| the model's gain is realised in full | 0.3 | at the median factor even 0.68 with free joins is 13.8 / 11.5 / 12.0 |

**Inputs that move it most (Llama-2 / DeepSeek, layer, HS, 45.2, best width; p needed):**

| join price, 3 per layer | cg 1.7 | cg 1.2 |
|---|---|---|
| 230 us (launched, *device*) | 0.89 / 0.85 | 0.74 / 0.69 |
| 150 us | 0.81 / 0.74 | 0.65 / 0.58 |
| 100 us | 0.74 / 0.67 | 0.58 / 0.51 |
| 60 us | 0.68 / 0.61 | 0.52 / 0.46 |
| 0 | 0.59 / 0.53 | 0.43 / 0.38 |

Other single inputs at free joins: cg 1.0 gives 0.39 / 0.35; cg 2.1 0.69 / 0.63; cg 3.3 0.90 / 0.82; GPU arithmetic × 2 (if the alone
rate was load-bound) 0.41 / 0.37; b1s arithmetic on the CPU 0.53 / 0.44; the CPU getting none of the freed bus 0.63 / 0.54.
**The join price is worth 0.30 of acceptance, cg 0.16 to 0.30.** Both good (60 us, cg 1.2) put the need at 0.52 / 0.46, which the T24 layer
already meets on the set (0.534) and a one-state head with rule T nearly does (0.497 on Llama-2).

**Tests, lines written now. None needs a trained layer except T33-D.**

| # | test | pass | kill | cost |
|---|---|---|---|---|
| T33-A | **device rider: done-flag join.** The GPU kernel writes a flag into shared memory, the host polls it; 4 joins per submission, 600 joins, GPU at 840 MHz; print mean, p50, p90, misses, wrong | mean all-in ≤ 60 us, misses ≤ 5 %, wrong 0 | mean ≥ 150 us, or misses > 20 % | Tom half a day; about 5 phone minutes |
| T33-B | **device rider: two-column row kernel** sharing the weight load (memo-32's D6), tall and wide, alone and beside dense CPU rows; and the CPU's k 2 kernel (`tom_t1_kpos.c`'s form) beside the GPU. cg = time of 2 columns ÷ 1 at one clock | cg ≤ 1.35 on both shapes, and CPU k 2 ÷ k 1 ≤ 1.75 | cg > 1.70 on either shape | Tom about a day; about 8 phone minutes |
| T33-C | **host, no training:** from the existing dumps, heads and the T24 layer: (i) top-2 of each guesser on the set (sibling share); (ii) depth-2 conditional of the T24 layer and the public layer on Llama-2; (iii) tau of head + rule T on about 300 pairs of the official prompt's kind (10 prompts, new dumps), three subjects | (ii) ≥ 0.85 × the first; (iii) Llama-2 ≥ 1.45 and DeepSeek ≥ 1.45 | (i) sibling share < 0.25 **and** (ii) < 0.80 × the first: width 3 and trees closed for good; (iii) Llama-2 < 1.38 | 2 to 3 laptop-hours |
| H1 | FF's perplexity (memo-32, unchanged lines: pass ≤ 1.002, kill > 1.005) | – | – | a laptop-night |
| T33-D | **trained, only if A and B pass:** T24's recipe on DeepSeek, then Yi, at about 14 M reply positions, Q4_0 layer, no system prompt | ≥ 0.60 on the set and tau on the phone's official text ≥ the need of that subject at A's and B's measured values | < 0.55 on the set | 57 laptop-hours for DeepSeek, about 114 for Yi (*estimated*) |

**Training cost from the logs (*host*).** T23: 0.44 to 0.48 M reply positions per subject, a 40-minute dump and 6 epochs of 30 minutes,
about 3.7 hours, for 0.342 / 0.386 / 0.387. T24: 5.05 M positions in 20.5 hours for 0.534 on Llama-2. Slope +0.148 per tenfold (two points).
On that line Llama-2 needs 26 hours for 0.55, 57 for 0.60, 125 for 0.65, 199 for 0.68 and 317 for 0.71; DeepSeek the same at equal data;
Yi starts 0.044 lower, about twice the data. All three at 0.60: about 230 laptop-hours (9.5 days); at 0.65: about 500 (21 days).
T25 showed the schedule matters as much as the data (held-out fell 0.481 → 0.413 on a warm restart), so this line may be pessimistic by
the gains memo-22 priced and never ran (+0.02 to +0.06). Disk: streamed shards of 6.6 GB, 16 GB free needed.

## 7. Review of Ebony's file (`ebony-methods33.md`, read in full; added 2026-12-25 after her file arrived)

"Extra run" = my script's functions called with other inputs; not in the output file. All *estimated*. Her paper readings were not checked.
1. **Best width: 2 is the plan value. The crossing is set by the join price, not by the GPU column cost.** Extra run, layer, HS, 45.2,
   needed first-guess acceptance at width 2 | width 3:

   | GPU cost of a second column | joins free: Yi, Llama-2, DeepSeek | one launched join per FFN |
   |---|---|---|
   | 1.0 | 0.17 \| 0.34, 0.39 \| 0.48, 0.35 \| 0.46 | 0.49 \| 0.52, 0.72 \| 0.64, 0.67 \| 0.62 |
   | 1.35 | 0.24 \| 0.50, 0.49 \| 0.65, 0.43 \| 0.62 | 0.57 \| 0.66, 0.82 \| 0.80, 0.74 \| 0.76 |
   | 1.5 (her centre) | 0.29 \| 0.55, 0.54 \| 0.70, 0.48 \| 0.67 | 0.61 \| 0.70, 0.87 \| 0.84, 0.79 \| 0.81 |
   | 1.7 (mine) | 0.33 \| 0.60, 0.59 \| 0.76, 0.53 \| 0.72 | 0.65 \| 0.74, 0.93 \| 0.89, 0.85 \| 0.85 |

   With free joins width 2 wins at every column cost, by 0.09 to 0.27. With launched joins width 3 wins on Llama-2 at every cost, by
   0.02 to 0.08, and on DeepSeek only at 1.0. At her two joins per layer and 1.5, width 2 still wins (0.50 / 0.76 / 0.68 against
   0.65 / 0.80 / 0.76). Her width 3 comes from a model where bytes still bind at width 2 and from b1s arithmetic on the CPU, which she
   withdraws (her point 2). **Settled between us: plan on width 2; width 3 matters only if joins stay launched, where nothing passes anyway.**
2. **Depth decay: unknown for our layers; 0.92 and 0.77 to 0.80 are both published, for different drafters.** 0.92 is a layer fed by
   its own features (EAGLE), 0.77 an independent small model. My width-2 numbers do not use it and do not change. At 0.80 the width-3
   needs rise by 0.01 to 0.04 and the width-3 stack at 0.68 with free joins falls from 12.99 / 11.17 / 11.53 to 12.68 / 10.91 / 11.26
   (extra run). It makes width 2 more clearly the plan. T33-C (ii) measures it; her request to show 0.80 is met here.
3. **Width 2 on today's CPU path: the same model, two texts. Both rows are mine.** 8.09 / 7.33 / 7.49 uses the set's tokens per pass
   (1.359 / 1.450 / 1.472); 8.97 / 6.79 / 7.13 uses the scored prompt's (1.524 / 1.333 / 1.391). The claim's metric is the official
   prompt, so the second row is the forecast of the benchmark (+19 / +5 / +9 %) and the first says what a user's text gets (+7 / +14 / +15 %).
   Her own 8.76 / 8.13 / 8.18 is a ceiling with b1s arithmetic. No width-2 decode has run on the phone; both rows rest on 1.65 (*host*).
4. **Order: T33-B first, T33-A in the same kit.** I accept her order: B is the larger build, and its CPU cell also decides her try-list
   item 1. Neither result alone closes the class at the lines as written:
   - B killed (above 1.70) with joins free still leaves a need of 0.59 to 0.69 at 1.7 to 2.1, above our layers and at the public one.
     **B alone closes the class only above about 2.5** (interpolated between 2.1 and 3.3, where the need is 0.90 / 0.82). A killed (150 us or more) leaves 0.65 / 0.58 if the column costs 1.2, and 0.81 / 0.74 at 1.7.
   - **Both killed closes it** on Llama-2 and DeepSeek. Both passed puts the need at 0.52 / 0.46 or lower. Her line "a kill of B
     closes them all" holds only together with launched joins, which is today's state; I would write it that way in the pre-registration.
5. **ET24 before T33-D: agreed.** 8 hours against 57. On T24's slope her pass line (+0.06 at equal data) is worth a factor 2.5 in
   data, about 34 of T33-D's 57 hours per subject. Two limits: training on the model's own answers was one of memo-22's lapsed owner
   decisions and needs the owner's word again; and a DeepSeek result does not carry to Yi without a run.
6. **Prices of hers I confirm:** the CPU-alone verdict (no acceptance reaches 12); the lane needs with a layer (0.64 / 0.76 / 0.80 at
   two joins per layer and 1.5, against my 0.50 / 0.76 / 0.68 at width 2: equal on Llama-2, hers higher on the others because she takes
   the best of her widths under flat acceptance); "no public weights for Yi or DeepSeek" as a search result; C3, C5, C6, C7, E3, E4 closed.
   **Not confirmed:**
   - **Her lane rows as forecasts** (10.73 / 10.16 / 10.13 with heads; 12.38 / 11.20 / 10.90 at 0.68). They take two joins per layer,
     so B1, whose GPU attention kernel nobody has priced, and memo-32's centre rates, not R87's. She calls them ceilings; use section 5.
   - **E1 at "+0.0" on the lane at 2,150.** In my model both engines are arithmetic-bound at width 2, so an early reject would pay
     there too. I have not priced it; judged a few per cent. ET23 is worth its two hours. E2 at P 0.15: I judge 0.05. C4: not checkable.
   - **P 0.001.** Her point that my factors are correlated is fair for the join, the column and the heat. I move to **about 0.0005**
     (0.0001 to 0.002). The message to the owner is the same.

## 8. What I could not check

- cg, the join inside a submission, depth-2 acceptance, sibling share: all unmeasured; the tables show their ranges.
- This memo's model is closed-form. It reproduces memo-32 at width 1 and its width-2 pass ratio (1.20), not its bands.
- The 0.93 window factor is fitted on width 2 only. Width 3 and wider are optimistic if it falls with depth.
- The lane's serial terms beside a draft layer: the layer's read (4.4 ms of bus) is serial and leaves the GPU idle; not modelled beyond its 6.5 ms.
- Whether b1s arithmetic carries to k positions. Whether a 2-column GPU kernel keeps the Adreno's mode-2 rounding.
- The web pages were read through search summaries only.

## 9. Next questions (ranked; input to the lead, not a queue)

1. What does a join cost when the GPU itself signals its end (T33-A)? It moves the need by 0.30 of acceptance, more than anything else.
2. What does a second column cost on the Adreno 660 (T33-B)? Above 1.7 the draft road is closed on Llama-2 and DeepSeek at any join price we can hope for.
3. Do siblings or a second depth add anything on our states (T33-C)? Until then width 2 is the plan value and width 3 is not.
4. Is Llama-2's official-prompt tau (1.28 to 1.33 with heads) a property of the prompt (T33-C iii)? It is the binding cell of every row.
5. Only if 1 and 2 pass: does the owner allow 2 to 5 laptop-days per subject for layers (T33-D), or the public Llama-2 layer as a start?
6. Does 4.2 GB stay resident in the app with a KV cache (a rider on the first lane decode)?
