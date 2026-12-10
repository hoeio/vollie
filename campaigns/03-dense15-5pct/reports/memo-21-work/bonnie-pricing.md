# memo-21 work file, Bonnie: the largest bottleneck on the base, priced (step 1; methods follow in §3 onward)

- 2026-12-10, bonnie (`claude-fable-5-2`). Not committed. No verdict here.
- **Labels:** every ms, tok/s and share below is *estimated* (memo-20's joint model, loaded unchanged:
  `memo-20-work/joint20.py` -> `ebony_inv20.py` -> `bonnie_inv20.py` -> `memo-19-work/bonnie_base19.py`). Its inputs are
  *device* (R74 to R81) and *host* (T1's e 0.65, T3's tokens per pass). Nothing ran on the phone; nothing was built.
- Script `bonnie_price21.py` (`python3 -I -B`), output `bonnie-price21-out.txt`. Triples are Yi / Llama-2 / DeepSeek.
- Tom's T10, T11 and T16 outputs in `memo-20-work/` were read (not touched). They are his in-progress files and he has
  not reported them; where I use one it is marked "Tom, unreported".

## 1. Where a metric token goes

Steady state, width 2, ms per metric token = term of the pass ÷ tokens per pass, plus what lies outside the graph.
Tokens per pass: the prompt set's 1.306 / 1.402 / 1.426 (*host*, T3).

| term | centre base, cool | centre base, 2,150 | **X1s, cool** | **X1s, 2,150** | X1s, 2,150, official prompt (1.391 / 1.185 / 1.333) |
|---|---|---|---|---|---|
| **bus: every body byte once at the bus sum 45.2 GB/s** | 52.8 / 57.5 / 53.0 | 52.8 / 57.5 / 53.0 | **52.8 / 57.5 / 53.0** | **52.8 / 57.5 / 53.0** | 49.5 / 68.0 / 56.7 |
| E6's bytes (bus × 0.965; printed by the model as `gpu_short`) | – | – | −1.8 / −2.0 / −1.8 | −1.8 / −2.0 / −1.8 | −1.7 / −2.4 / −2.0 |
| CPU bus share lost in the clock state | 0 | 1.7 / 1.9 / 1.7 | 0 | 1.7 / 1.8 / 1.7 | 1.6 / 2.2 / 1.8 |
| CPU arithmetic and coupling | 3.9 / 4.2 / 3.8 | 4.2 / 4.5 / 4.1 | 4.1 / 4.4 / 4.0 | 4.4 / 4.8 / 4.3 | 4.2 / 5.6 / 4.6 |
| joins, launches, slack | 18.1 / 16.9 / 15.5 | 18.7 / 17.3 / 15.9 | 8.0 / 7.5 / 7.0 | 8.2 / 7.6 / 6.9 | 7.7 / 9.0 / 7.4 |
| head | 9.9 / 4.6 / 14.5 | 11.1 / 5.1 / 16.2 | 4.4 / 1.8 / 6.8 | 4.1 / 2.0 / 6.6 | 3.8 / 2.4 / 7.0 |
| attention | 6.0 / 7.1 / 5.7 | 6.9 / 8.1 / 6.5 | 5.1 / 6.0 / 4.8 | 5.9 / 6.9 / 5.5 | 5.5 / 8.2 / 5.9 |
| other operations | 3.6 / 4.2 / 4.3 | 4.1 / 4.8 / 4.9 | 2.3 / 2.7 / 2.8 | 2.7 / 3.1 / 3.2 | 2.5 / 3.7 / 3.4 |
| guess head | 1.2 / 1.1 / 1.1 | 1.4 / 1.3 / 1.3 | 1.2 / 1.1 / 1.1 | 1.4 / 1.3 / 1.3 | 1.3 / 1.5 / 1.4 |
| passes redone (sketch miss) | – | – | 0.8 / 0.1 / 1.4 | 0.9 / 0.1 / 1.5 | 0.8 / 0.1 / 1.6 |
| outside the graph (unused last graph, spread, half the token-1 excess, the last exact head) | 6.7 / 11.4 / 10.7 | 6.8 / 11.5 / 10.8 | 6.4 / 11.0 / 10.6 | 6.5 / 11.1 / 10.7 | 6.5 / 11.1 / 10.7 |
| **ms per metric token** | 102.2 / 107.0 / 108.6 | 107.6 / 112.0 / 114.4 | **83.3 / 90.2 / 89.7** | **86.7 / 94.3 / 92.9** | 81.8 / 109.5 / 98.6 |
| tok/s, steady | 9.79 / 9.35 / 9.20 | 9.30 / 8.93 / 8.74 | 12.00 / 11.09 / 11.14 | 11.54 / 10.61 / 10.77 | 12.23 / 9.13 / 10.14 |
| tok/s, 32 tokens with the first-second ramp (memo-20's rows) | 9.59 / 9.16 / 9.04 | 9.30 / 8.93 / 8.74 | 11.68 / 10.80 / 10.87 | 11.54 / 10.61 / 10.77 | 12.23 / 9.13 / 10.14 |
| gap to 12 (83.33 ms), steady | +18.9 / +23.6 / +25.3 | +24.2 / +28.7 / +31.1 | 0.0 / +6.8 / +6.4 | **+3.3 / +10.9 / +9.6** | −1.6 / +26.2 / +15.3 |
| share of the bus term (after E6) | 52 / 54 / 49 % | 49 / 51 / 46 % | 61 / 62 / 57 % | **59 / 59 / 55 %** | 58 / 60 / 55 % |

Checks: the rows of each column add to its total within 0.02 ms (asserted); the 32-token rows equal memo-20 §5.

## 2. The single largest bottleneck

**The weight bytes that cross the memory bus per committed token.** On X1s at 2,150 it is 51.0 / 55.5 / 51.2 ms of
86.7 / 94.3 / 92.9 (55 to 59 %); every other term is under 12 %. It is five to seven times the next term inside the
graph (joins 8.2 / 7.6 / 6.9) and five times the whole gap to 12 on Llama-2. On the scored prompt it is 65.6 ms of
109.5 on Llama-2.

    bus ms per token = B ÷ (S × tau)        B = body bytes per pass 3.11 / 3.64 / 3.42 GB (× 0.965 with E6)
                                            S = bus sum of both engines, 45.2 GB/s (*device*, R76)
                                            tau = tokens committed per pass, 1.31 / 1.40 / 1.43 (*host*, T3)

What each factor can still give (X1s, 2,150, steady, *estimated*; the gap is +3.3 / +10.9 / +9.6 ms):

| factor | state | reach left | ms per token |
|---|---|---|---|
| S | 45.2 through kernels at two positions (R76), 46.5 as a raw read (R74), 51.2 nominal (*published*) | +2.9 % to the raw read; no third reader (Hexagon closed, memo-19 N6); bank placement closed (memo-19) | −1.2 / −1.5 / −1.4 |
| B | Q4_0 at 4.5 bits; E6 exact × 0.965 is in X1s; G2 × 0.946, N3 × 0.778 on the GPU shard, E3 two attention sublayers: all spend the +5 % and on Yi the budget holds one | all three together × 0.86 to 0.88 if the budget held them (it does not on Yi) | −7 to −8 at most; G2 alone −4.3 / −4.5 / −4.1 (memo-20) |
| tau | 1 + acceptance of one guess; heads at top-1 0.349 / 0.449 / 0.457 on the set, 0.419 / 0.258 / 0.323 on the scored prompt (*host*, T3) | the ceiling at width 2 is 2.0; 12 needs 1.36 / 1.61 / 1.61 with the X1s pass unchanged | **−5.7 / −5.5 / −5.4 per +0.10** on the set (block 4 of the output); −5.0 / −7.7 / −6.1 on the scored prompt |

- So the bottleneck is one quantity with three factors, and **only tau has reach**: S is at 88 % of the nominal bus
  and B is fenced by the perplexity budget at about −8 ms. +0.20 of acceptance on Llama-2 and DeepSeek is worth more
  than every byte lever that is still open, added together.
- "Paid for rejected second positions": half of every pass serves the guessed position, and 0.54 to 0.65 of those
  guesses are thrown away. At an even split of the pass that is 27.8 / 24.9 / 23.6 ms per token on X1s at 2,150, and
  40.1 ms on Llama-2 on the scored prompt. It is the same term seen from the other side.
- Ebony's `ebony_bn21.py` (her step 1, read 22:33) prints the same split from the same model; her cross-cut
  "pass ÷ tau − pass ÷ 2" is my "rejected" row with tau 2 as the reference instead of an even split.

- **The bus term is not bytes alone.** On X1s the engines deliver 43.3 / 41.8 / 36.8 GB/s (Llama-2) of weights (cool / 2,150 / cap)
  against the bus sum 45.2: the GPU is arithmetic-bound at two columns (20.1 GB/s against a bus share of 24.5) and the
  CPU's arithmetic (26.3 to 27.1 GB/s at 2,150) sits one step above its bus share (25.2) (block 6). So a byte cut pays less
  than its share: bytes × 0.944 gives −1.9 ms on Llama-2 at 2,150 (B15's row), not the −3.1 of its share. **The quantity is weight touches per committed token
  (bytes and arithmetic together), and tau divides both.** That is why tau is the lever and B is not.

## 3. Methods against it (mine; Ebony's are priced in §4 as they appear)

Δ = ms per metric token on X1s (set tokens per pass), cool | 2,150 | cap. P = judgement that it holds near this price on
all three. Everything *estimated* unless marked.

| # | method | bytes | Δ cool | Δ 2,150 | Δ cap | exact? | P | state |
|---|---|---|---|---|---|---|---|---|
| B11 | **Copy-or-head proposer.** A prompt-and-reply lookup proposes when its match is long enough, the head otherwise. Known: memo-09 `ah`, my r24 "rule T" (*host*, 2026-11-24: set 1.332 → 1.391 / 1.453 → 1.486, scored prompt 1.455 / 1.333). **memo-19 and memo-20 priced the head alone; this was left out of the centre.** Ebony's V1 of today is the same idea with a gate on the head's probability, measured on T3's dumps; her numbers replace mine (§4) | 0; a table of a few integers and thresholds | −3.2 / −3.4 / −3.1 at her counts | −3.3 / −3.5 / −3.3 | −3.8 / −4.1 / −3.7 | exact output | 0.7 | measured on the host dumps; no lane decode |
| B12 | **A draft layer with attention** (memo-19's B6, now with numbers): one decoder layer plus a fusing layer, reading the model's own final states and the tokens shifted by one, proposes the guess (EAGLE's form). *Published* first-token acceptance at temperature 0, chain drafts, LLaMA2-Chat 7B: 0.76 (MT-bench), 0.73 / 0.75 / 0.81 (Alpaca / GSM8K / HumanEval); Vicuna 7B 0.79; 0.24 B trainable weights for a 7B target; trained on 68,000 ShareGPT dialogues with teacher-forced features. Our heads: 0.349 / 0.449 / 0.457 | sidecar 133 MB at Q4_0 (0.24 B × 4.5 bits) per subject; read once per pass | at 0.65 on all three and +6.5 ms per pass: −12.0 / −7.9 / −6.7; at 0.55: −7.9 / −3.3 / −2.0; at 0.73: −15.0 / −11.2 / −10.0 | −12.5 / −8.3 / −7.0; −8.1 / −3.5 / −2.1; −15.6 / −11.8 / −10.5 | −14.9 / −10.5 / −8.4 at 0.65 | exact output (the model verifies) | 0.2 for 0.65 on all three from a laptop; 0.4 for 0.55; Llama-2 alone at 0.65 with the published weights on our states: 0.55 | a checkpoint for Llama-2-chat-7B is public (`yuhuili/EAGLE-llama2-chat-7B`); none for Yi or DeepSeek |
| B13 | **More rows for the head by teacher forcing** (memo-10 T12, never run): fixed chat text at `-b 512`, keep the rows whose next text token is the model's own argmax, train in one streamed pass so nothing is stored. Tom's slopes: +0.02 (Yi) and +0.04 (Llama-2) of top-1 per doubling (*host*, memo-09); 16 × the rows | 0 on the phone | slope held (+0.08 / +0.16 / +0.12): −4.4 / −8.1 / −6.1; half: −2.3 / −4.3 / −3.2 | −4.6 / −8.5 / −6.4; −2.4 / −4.5 / −3.3 | −5.3 / −10.0 / −7.2; −2.7 / −5.3 / −3.8 | exact | 0.35 for the half-slope row | DeepSeek's slope is assumed (0.03); the same dumps feed B12 |
| B14 | Progressive planes on `gate‖up`: every row gets a dot on the top two bit planes, only rows with a large estimate read the low planes (static threshold per layer). Differs from memo-13's two-stage FFN (closed): an unrefined row keeps its estimate instead of zero | body × 0.942 / 0.950 / 0.950 at 50 % refined per position (union of two positions 0.75); × 0.870 / 0.889 / 0.889 at 25 % | −2.8 / −2.5 / −2.4 with a free kernel; **+14.4 / +15.1 / +13.5** with the second plane's dot on both engines | −1.7 / −1.8 / −2.2; **+19.6 / +20.5 / +18.8** | – | numerics, not screened | – | **closed by its own arithmetic**: the engines are arithmetic-limited one step behind the bus (§2) |
| B15 | UD on the lane (half of `down` per position; R3's rule) | body × 0.935 / 0.944 / 0.944 at width 2 (union 0.75) | −3.1 / −2.9 / −2.5 with a free column kernel | −1.8 / −1.9 / −2.2 | −0.2 / −0.7 / −0.5 | numerics (+1.3 to +2.5 %, *host*, E-T25) | – | **closed**: under 2.2 ms before the column kernel's cost (K1 1.04 to 1.70 × plain, *device* R79); memo-19's line "UD under width 2" stands with these numbers |

Tokens per pass that 12 needs on X1s (steady; cool | 2,150 | cap), block 5: with a free guess 1.31 / 1.53 / 1.55 | 1.36 / 1.61 /
1.61 | 1.56 / 1.89 / 1.83; with B12's +6.5 ms the acceptance needed at 2,150 is **0.45 / 0.71 / 0.71** on X1s and 0.39 / 0.62 /
0.63 on X3es (G2 + E3). Measured head top-1: 0.349 / 0.449 / 0.457; *published* for an EAGLE layer on Llama-2-chat 7B: 0.73 to 0.81.

### 3.1 B12 priced in bytes and ms

- **Bytes.** Fusing layer 8,192 → 4,096 (33.6 M weights) + one decoder layer of the subject's shape (attention 67.1 M, FFN
  135.3 M) = 236 M = the *published* 0.24 B. At Q4_0: 133 MB (Q8_0: 251 MB). Embedding and output head are the served
  model's own. It also keeps its own key and value rows per position (one layer's worth).
- **ms per pass** (2,150): read by the CPU alone at 29.9 GB/s 4.4 ms, arithmetic for one position about 3 ms, coupled 4.9;
  attention over the history 0.2 to 0.4; read-out through the rank-512 sketch for one position 2 + the 256 exact rows;
  less the guess head it replaces (1.9). **+5 to +8 ms, centre 6.5.** With both engines on it (one more join pair) the
  read is 2.9 ms. It is serial: it needs the token and the final state the pass just produced.
- **Why it could be more than our heads:** it attends over the whole history (the head sees one state), and it was
  trained on about 30 M positions against the heads' 0.2 to 0.4 M. The `tok` head is EAGLE's input without the attention.
- **Risks.** (1) The published values are fp16 states on the authors' benchmarks; ours are Q4_0 states with the lane's
  half precision. (2) Yi and DeepSeek need training on the laptop: dumps at `-b 512` are the cost (rows per second not
  measured, memo-10 T12), the layer itself is small. (3) The scored prompt: unmeasured for any draft layer. (4) 133 MB
  more resident memory beside the body and the GPU shard; R81's stall came with a 49 to 61 MB lock. (5) A published
  checkpoint is not "trained by a committed script from the served file" (owner's 2026-11-22 reading): as a ceiling
  test on the host it needs no decision, as a sidecar it does.
- **The cheapest decisive test (host, hours):** run the public Llama-2 checkpoint over T3's Llama-2 dumps (set, official,
  phone text) and count first-token agreement with the greedy token. Kill: under 0.60 on the set.

### 3.2 Stacks (32 tokens, tok/s; block 7)

| stack | cool | 2,150 at the first token | 1,555 cap |
|---|---|---|---|
| X1s (memo-20) | 11.68 / 10.80 / 10.87 | 11.54 / 10.61 / 10.77 | 10.20 / 9.21 / 9.61 |
| X1s + V1 (Ebony's fused proposer, her *host* counts) | 12.13 / 11.21 / 11.26 | 12.00 / 11.02 / 11.16 | 10.61 / 9.57 / 9.97 |
| X1s + V1 + B13 at half the slope | 12.44 / 11.73 / 11.65 | 12.32 / 11.54 / 11.55 | 10.90 / 10.03 / 10.32 |
| X1s + V1 + B13, slope held for four doublings | 12.76 / 12.23 / 12.03 | 12.64 / 12.06 / 11.94 | 11.19 / 10.49 / 10.68 |
| X1s + B12 at 0.55 | 12.86 / 11.21 / 11.12 | 12.74 / 11.02 / 11.01 | 11.36 / 9.64 / 9.89 |
| **X1s + B12 at 0.65 (plan centre)** | **13.59 / 11.82 / 11.73** | **13.49 / 11.64 / 11.63** | 12.03 / 10.19 / 10.46 |
| X1s + B12 at 0.73 (the published Llama-2 value on all three) | 14.16 / 12.30 / 12.21 | **14.08 / 12.13 / 12.12** | 12.56 / 10.62 / 10.90 |
| X3es + V1 (G2 + E3, spends budget) | 12.60 / 11.71 / 11.74 | 12.53 / 11.55 / 11.66 | 11.83 / 10.74 / 11.09 |
| **X3es + B12 at 0.65** | 14.04 / 12.28 / 12.20 | **14.05 / 12.17 / 12.12** | 13.31 / 11.36 / 11.57 |
| X3es + B12 at 0.55 | 13.29 / 11.65 / 11.57 | 13.27 / 11.52 / 11.48 | 12.58 / 10.76 / 10.95 |
| centre base + B12 at 0.65 (none of X1s's pieces) | 11.33 / 10.11 / 9.87 | 11.02 / 9.90 / 9.57 | 9.58 / 8.71 / 8.30 |
| X1s with B7 at its low end + B12 at 0.65 | 12.05 / 10.66 / 10.65 | 11.95 / 10.49 / 10.53 | 10.75 / 9.28 / 9.53 |
| X1s without N1 + B12 at 0.65 | 11.03 / 9.61 / 9.64 | 10.89 / 9.41 / 9.48 | 10.13 / 8.65 / 8.93 |

On the scored prompt (X1s; head alone → V1 at Ebony's counts, host text): 12.23 / 9.13 / 10.14 → 12.75 / 10.15 / 10.53 at
2,150; on the phone's own text 12.75 / 8.84 / 10.53 → 12.23 / 9.79 / 10.96 (Yi loses 0.06 of tokens per pass there).

## 4. Ebony's methods, priced (from her scripts and outputs as of 22:45; her note was not written yet)

| # | method | her *host* number | my price on X1s, 2,150 | review |
|---|---|---|---|---|
| V1 | fused proposer: copy when the match is long enough and the head's probability is under a per-length threshold; fitted on the even prompts of the set | tokens per pass, set 1.306 / 1.402 / 1.426 → 1.362 / 1.464 / 1.485 (odd prompts, held out: 1.310 / 1.413 / 1.421 → 1.378 / 1.492 / 1.474); scored prompt 1.391 / 1.185 / 1.333 → 1.455 / 1.333 / 1.391; phone's text 1.455 / 1.143 / 1.391 → 1.391 / 1.280 / 1.455; selector's ceiling (either source right) 1.420 / 1.527 / 1.548 | −3.3 / −3.5 / −3.3 on the set; −3.3 / −10.9 / −3.7 on the scored prompt; +3.3 / −10.9 / −3.7 on the phone's text | **Agreed; it is the first acceptance gain that is measured, exact and free.** Same finding as r24 on new heads and three subjects. Two cautions: thresholds fitted on half of the 32 prompts (the held-out half gains as much: good); on the phone's text Yi loses 2 of 31 guesses, which is inside one prompt's noise but is the direction to watch. Her width-3 burst at long matches adds +0.01: agree it is not worth a third column |
| V2 | richer training target for the `tok` head (distribution or next-state regression) at equal data | running (`logs/kd21-llama2.log`) | per +0.01 of top-1: −0.55 ms | no number yet |

## 5. Addendum after Ebony's note (`ebony-inventions.md`, read 23:05)

- **C1 accepted:** V1's plan value is rule T's form (copy at a match of 2 or more, nothing fitted): set 1.359 / 1.450 / 1.472,
  scored prompt 1.524 / 1.333 / 1.391 (host text), 1.524 / 1.280 / 1.455 (phone's text) (*host*, her counts). Re-priced in
  block 9 of the output: X1s + V1 12.10 / 11.12 / 11.17 cool, 11.97 / 10.93 / 11.07 at 2,150, 10.59 / 9.49 / 9.89 at the cap;
  scored prompt at 2,150 13.30 / 10.15 / 10.53. §3.2's and §4's V1 rows above used her per-length thresholds, which she
  withdrew; the joint memo has the corrected rows.
- **C3 accepted:** §3.1's "run the public Llama-2 checkpoint over T3's dumps (hours)" was wrong: those dumps hold decode
  rows only. The test needs a dump of every position (joint memo T19, T20).
- **C5 accepted:** P(0.65 on all three from a laptop) 0.1, not 0.2; P(0.55 on all three) 0.25.
- **C2 not resolved:** both row rules for B13 go into the test (joint memo T21).
- **V4** (her new method) priced on X1s + V1 with +5 ms per pass: +0.05 costs +1.0 / +0.8 / +0.9 ms at 2,150; +0.15 gives
  −4.1 / −4.3 / −4.1 (12.60 / 11.46 / 11.59 tok/s); +0.25 gives −8.7 / −8.7 / −8.4 (13.36 / 12.08 / 12.21).
- X3es + V1 + B13 at half the slope: 12.90 / 12.15 / 12.05 cool, 12.84 / 12.00 / 11.98 at 2,150, 12.13 / 11.16 / 11.40 at the cap.
- The joint memo is `../memo-21-tokens-per-pass.md`.
