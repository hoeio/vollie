# memo-34, joint end

2026-12-27, **second version**: the lead did not accept the first, because the road "skipping + two positions" was missing and one sentence contradicted the model. Written by Bonnie; Ebony and Tom sign or object at the end. Yi / Llama-2 / DeepSeek. Model: [model34.py](model34.py), output
[model34-out.txt](model34-out.txt). **Every tok/s is *estimated*.** Talk: [dialogue34.md](dialogue34.md).

## Answer

**Nothing we found reaches 12 tok/s on all three. P(12 on all three) of the best stack: 0.005 (judged).** The ideal cases say why. They assume
every spin join hitting at 30 us, a shortlist head (HS), a cool phone and no loss in the split. 45.2 GB/s is R76's best *kernel* sum, 47.4 the best plain *read* sum (R69), both *device*:

| road, with that sum fully used | at 45.2 | at 47.4 | what binds |
|---|---|---|---|
| one position, every byte read | short: the body needs 45.6 / 55.4 / 52.6 GB/s | short, nominal is 51.2 | bytes, Llama-2 and DeepSeek |
| one position, CPU skips columns, 17.5 GB/s touched | 13.18 / 11.51 / 11.69 | 13.59 / 11.87 / 12.05 | bytes, the same two |
| the same, 20 touched (the CPU's plain read rate beside the GPU is 17.9 to 21.1, *device*) | 13.44 / 11.74 / 11.92 | 13.84 / 12.10 / 12.27 | every term at once |
| CPU skips columns (17.5 touched) + P8 on the GPU's rows, Adreno 3-bit kernel at 1.25 x the products (a guess; none exists) | 14.51 / 12.69 / 12.85; both HS forms over the budget by the screens: 13.02 / 12.16 / 12.85 (HS on DeepSeek only); without HS **13.02 / 12.16 / 11.01**, which fits by products, DeepSeek by only 0.0015 | 14.53 / 12.70 / 12.86 (HS); 13.03 / 12.17 / 12.86 (HS on DeepSeek only) | perplexity and two unbuilt kernels |
| two positions, today's guessers, phone-text tau 1.524 / 1.280 / 1.455. **Bus full, kernels free** (d) | 15.24 / 11.25 / 12.83 | 15.76 / 11.64 / 13.27 | Llama-2's guesses |
| **skipping on the CPU's rows (17.5 touched) + two positions, same guessers, measured mask union (e). Bus full, kernels free** (d) | 16.21 / **11.88** / 13.44; with the T24 layer on Llama-2 **16.21 / 12.34 / 13.44** | 16.71 / 12.26 / 13.86; T24 12.72 | products: neither engine has a kernel this fast |
| the same, GPU held at its measured 78 G products/s | 14.84 / 10.83 / 12.30; T24 11.29 | the same | products on the GPU |

(d) The plain two-position row asks 161 G products/s of both engines together; the model has 134 at most (four-row kernel, *estimated*). The skipping row asks 98 to 106 of the GPU, whose cool figure from R89's cells is 78 (*device*), and 21 to 22 file GB/s of the CPU, near K1's rate with everything in cache (about 23);
cold kernels have reached 0.6 to 0.7 of theirs (Tom). (e) `ideal2_34.py`; union 0.785 / 0.811 / 0.830, *host*, see "What adds". The block scales are always read, so the touched share is 0.81 / 0.83 / 0.85.

Skipping at one position is short in every state we have measured, and on the line only if every term is ideal (Tom's wording, his P 0.01).

**What binds depends on the road.** Two roads pass 12 on all three at 45.2 when kernels are free. The first version said there was only one; that was wrong.
**Skipping + two positions + HS** passes with the T24 layer on Llama-2 (at 47.4 also without it) and fits the budget by products of screens, 1.044 / 1.035 / 1.027 (test 3c). It fails on speed: skipping saves bytes, but at two positions products bind.
K1 run twice costs about 0.26 cycles per file weight there (SMLAL has one pipe on the A78, 0.218 cycles per touched weight, *device*, R72). Tom has since written one walk over the union for both positions (`tom_k1zm2_34.c`, ZIP + SDOT):
bit-identical to K1 per position (0 bad of 160, *host*, rerun by Bonnie), pipe floor 0.141 to 0.147, about 0.17 to 0.24 expected on the A78, against 0.18 for the four-row dense kernel (*estimated*). It has never run on the phone; its one-position parent was 0.934 x K1 there (R86, *device*).
Priced at 13 to 16 file GB/s (Tom, 12 to 17) it gives 12.12 / 8.89 / 10.25 to 12.91 / 9.49 / 10.91 cool, **about level with** four-row dense at 12.81 / 9.41 / 10.83, not measured. Llama-2 stays far below 12: with T24 9.34 to 9.94.
**Skipping + P8** passes too, but by our screens **no form of it that passes also fits the budget** (Ebony).
Products of two separate screens, 40 chunks, `-b 512`, *host* screens, products *estimated*:

| | rule, CPU's half (T49) | P8, GPU's half | product, no HS | with HS |
|---|---|---|---|---|
| Yi | 1.0237 | 1.0210 | 1.0452 | 1.0659 |
| Llama-2 | 1.0184 | 1.0259 | 1.0448 | 1.061 |
| DeepSeek | 1.0126 | 1.0354 | 1.0485 | 1.063 |

HS breaks 1.05 on every subject, and DeepSeek without HS stops at 11.01 even in the ideal case. **5 chunks were too low:** DeepSeek's half went from 1.0229 to 1.0354 and its whole body from 1.024 to 1.0420.
At the rates we expect the form without HS gives 11.74 / 10.87 / 9.99 cool and 10.04 / 9.33 / 8.51 hot. These use one level table per tensor, which the 1.25 x kernel guess assumes. One table per block has a kernel guess of 1.35 x, and Llama-2 without HS is then 11.79 in the ideal case (Tom).
The combined run was never made; test 3b decides.
At two positions the limit is not a kernel. On Llama-2 it is tokens per pass: 1.37 (45.2 GB/s) or 1.32 (47.4) in the ideal case,
but **1.64 cool, 1.77 at 676 MHz and 2.18 hot at the rates we expect** (four-row kernel, HS, cheap head; 1.70 / 1.83 / 2.23 with the 6.5 ms layer). We have
1.280 on the scored prompt in the phone's own words and 1.450 on the set (1,500-prompt head, *host*). The public layer's 1.524 on that text is short too. The second is heat: at about 500 MHz GPU the stacks below lose 1.3 to 3.1 tok/s.

## Candidates, by P(12 on all three)

Cool = GPU 840 MHz, extrapolated: R89's side-by-side cells ran at 676 MHz and below. Hot = about 500 MHz.

| # | candidate | cool | hot | perplexity (*host*) | P |
|---|---|---|---|---|---|
| 1 | Skipping on the CPU's rows (K1s) + P8 on the GPU's rows (+ HS) | 11.74 / 10.87 / 9.99 (12.94 / 11.29 / 11.48) | 10.04 / 9.33 / 8.51 (11.07 / 9.68 / 9.81) | no HS 1.045 / 1.045 / 1.048 by products, 40 chunks; HS is over on every subject | 0.005 |
| 2 | Better guesser for Llama-2 + two positions + HS (b) | 12.81 / 9.86 / 10.83 | 9.72 / 7.53 / 8.22 | HS 1.4 to 2.0 points | 0.005 |
| 3 | Skipping on the CPU's rows + HS (one position), at the pass line 16.2 touched | 11.43 / 9.95 / 10.16 | 9.88 / 8.62 / 8.77 | 1.044 / 1.035 / 1.027 by products, 40 chunks | under 0.005 |
| 4 | P8 everywhere | 10.40 / 9.54 / 8.91 at a 1.3 x kernel | 8.30 / 7.60 / 7.10 | **1.0586 / 1.0388 / 1.0420 at 40 chunks: over the budget on Yi in this form** (8.1365 / 7.6862, 7.6925 / 7.4054, 8.5681 / 8.2228; one level table per block, chat calibration, `-b 512`). On 5 chunks it was 1.047 / 1.031 / 1.024 | under 0.005 |
| 5 | Skipping on the CPU's rows + two positions + HS, one union walk at 13 to 16 GB/s; T24 on Llama-2 in brackets | 12.12 / 8.89 / 10.25 (9.34) to 12.91 / 9.49 / 10.91 (9.94) | 9.04 / 6.63 / 7.66 (7.02) to 9.80 / 7.20 / 8.29 (7.61) | 1.044 / 1.035 / 1.027, as row 3 | under 0.005, below row 2: the same guesses, no clear gain over the four-row kernel, more perplexity |

Not a candidate of its own: a second position only on confident guesses adds +0.1 to +0.6 to rows 2 and 5.
HS costs 1.0198 / 1.0159 / 1.0140 (*host*, 40 chunks, memo-30). On Llama-2 and DeepSeek the rule leaves attn_k and attn_v dense (about 17 % of the body), so those go to the GPU's rows.

**Order rule for rows 1 and 2, fixed before the P8 half-rows number** (Llama-2): at or under 1.020 the pair moves to row 1; between 1.020 and 1.030 nothing moves; above 1.030 the pair is dropped.
**Result: 1.0193, so the rule fired.** That is an order, not evidence: the margin is 0.0007 and the value moves by up to 0.03 with the calibration text. Both rows stand at 0.005; the pair is also better hot.
**Second rule, fixed before the 40-chunk halves, replaces the first:** P8's half at or under 1.05 / T49 = 1.0257 / 1.0310 / 1.0369 on every subject, or the pair falls below row 2.
**Result: 1.0210 / 1.0259 / 1.0354, all three under, so the pair keeps row 1.** Again an order, not evidence.
The GPU's real share of the rows is about 0.52 (0.56 in the ideal case), not half. At a 1.35 x Adreno kernel the ideal HS row is 14.06 / 12.29 / 12.46 and Llama-2 without HS falls to about 11.8, under 12; near 676 MHz and below products bind instead of bytes (Tom).
(b) T24 layer + rule T on Llama-2, tau 1.391 on the phone's text, 6.5 ms per guess. A full bus would give 11.7.
Reference: the lane alone, if R90 passes, 9.50 / 8.66 / 8.17 cool and 7.64 / 6.96 / 6.57 hot. If R90 fails, 1 to 3 and 5 have no base and today's 7.55 / 6.44 / 6.53 (*device*) stays.

## What adds and what cancels

- P8 and two positions cancel: both spend products per second.
- **Skipping and two positions: bytes add, products do not.** The first version said "add nothing"; that contradicted `model34.py` and is withdrawn. Measured (`overlap34.cpp`, *host*, rule on half the rows, byte-weighted over the ruled tensors):

  | | kept by one position | by at least one of two consecutive | if independent |
  |---|---|---|---|
  | scored prompt, the phone's text, 31 pairs | 0.568 / 0.598 / 0.621 | **0.785 / 0.811 / 0.830** | 0.813 / 0.838 / 0.856 |
  | set, 8 prompts, 885 / 979 / 748 pairs | 0.570 / 0.588 / 0.615 | 0.786 / 0.800 / 0.825 | 0.814 / 0.830 / 0.851 |

  Neighbouring positions share few columns beyond chance (most in attn_output, union 0.70 to 0.75). Line fixed before the run, Llama-2, ideal case at 45.2: at or under 0.78 passes with today's head; 0.78 to 0.90 only with T24; above 0.90 not at all. **Result: the middle line.**
- **Does the output depend on the guess? No, under two conditions.** Each position keeps its own zeros and its own sums, so it equals its one-position output bit for bit. That holds for two lists and for a union walk in which a column the other position dropped enters with x = 0 (checked on the host).
  The row where the rule starts must be the same at one position, two positions and in prefill, whatever the engines' split is (Ebony).
- **What it would need new:** on the CPU one kernel, written and checked on the host, not on the phone. On the GPU R89's two-column dense kernel, which exists in the probe; the lane has no two-column path yet.
- **It gains over four-row dense only** if the union walk beats 0.18 cycles per file weight on the A78. That is open; test 2b decides it.
- Skipping and P8 add only on different engines. A 3-bit CPU kernel costs 1.22 to 1.37 x (Tom's count), so P8 belongs on the GPU's rows.

## Changed minds

| who | from | to | because |
|---|---|---|---|
| Bonnie | four-row width-2 kernel 19 GB/s, P 0.06 | 15.6 GB/s, 0.01 | Tom's A78 cells and count; Ebony: use the phone's own text, and the need at expected rates |
| Ebony | four-row rate from the pipe floor, 36 GB/s of room | 14 to 18.5 GB/s | R89's kernel reached only 0.57 of its floor |
| Ebony | arithmetic binds P8 | bytes bind it up to about 1.2 x | R89's width-2 cells |
| Bonnie | "skipping and two positions add nothing" | bytes add, products do not | the lead's check; Tom's count; the overlap run |
| Bonnie (model), lead's check | skipping at two positions 18.9 file GB/s, 13.65 / 10.04 / 11.52 cool | 12.5 (K1 twice), then 13 to 16, 12.12 / 8.89 / 10.25 to 12.91 / 9.49 / 10.91 | Tom's counts. `lead_check34-out.txt` holds the older rows; its ideal rows are unaffected |
| Tom | skipping at two positions 0.26 cycles, 12.5 GB/s | 0.17 to 0.24, 12 to 17 | he had overlooked the SDOT form; he wrote it and checked it |
| Ebony | skipping + two positions 0.01, row 1 | under 0.005, below plain two positions | Tom's 12.5 GB/s; at 13 to 16 it is still no clear gain |
| Ebony | P8 costs from 5 chunks, DeepSeek 1.024 whole and 1.023 half | 1.042 and 1.035 at 40 chunks | her own 40-chunk runs |
| Tom | skipping passes at 1.30 x K1; serial 1.3 at width 2 | 1.20 x; 1.8 | the CPU's own read rate beside the GPU, 17.9 to 21.1 GB/s; terms counted per position |

P(12 on all three), all steps: Bonnie 0.06, 0.02, 0.01, 0.005, and 0.005 after this correction. For skipping + two positions: Bonnie "adds nothing" (never priced in the text), now under 0.005; Ebony 0.01 and row 1, now under 0.005 and below row 2.

Tau: 1.333 comes from the head trained on 1,500 prompts, 1.391 from the 3,000-prompt head. Both are right. On the phone's text they give 1.280 and 1.231.

## Test list

| # | test | cost | pass | kill |
|---|---|---|---|---|
| 1 | R90 as registered | waiting | its own lines | its own lines |
| 2 | K1s probe, model-free: read, b1s, K1, K1 + pf4, K1s G 16 and G 64, kept lines read only; both shapes, beside the GPU, ABBA; first, while cool, b1s and GPU rows side by side at widths 1 and 2; both clocks in every cell. **2b, one added cell:** the union kernel (k1zm2), two masks at the measured union, against dense b1s-style k2, both beside the GPU | about 9 phone minutes plus gates, 1 day and 2 hours (Tom) | 1.20 x K1 in both shapes: built once R90 has shown the lane works. Tom's P 0.20. **2b:** 1.20 x b1s-style k2 in both shapes keeps the road for pricing; Tom's P 0.10 | anything less in either shape: not built, CPU column skipping closed for good. **2b:** anything less closes this kernel and skipping at two positions. It matters only if 4a leaves two positions open |
| 3 | P8 on the GPU's half, Llama-2 first | **done**, 5 chunks, then 40, *host* | 5 chunks: 1.020, **met, 1.0193**. 40 chunks: 1.0257 / 1.0310 / 1.0369, **1.0210 / 1.0259 / 1.0354, met** | above 1.030 on 5 chunks; above its line on 40 |
| 3b | The **combined** rule + P8 at the real split, with HS wherever the stack uses it, 40 chunks, `-b 512` and `-ub 1`. No Adreno P8 kernel before it (Tom) | host, hours, not run | 1.050 on each subject | above 1.050 on any |
| 3c | T49: the rule on the **CPU's** half of the rows, `-b 512`, 40 chunks (test 3's rule screens used the other half) | **done**, three runs of 8 to 18 laptop minutes, *host* | at or under 1.0296 / 1.0335 / 1.0355, so that it fits with HS (by products of screens). **Met: 1.0237 / 1.0184 / 1.0126** (7.8685 / 7.6862, 7.5419 / 7.4054, 8.3264 / 8.2228); with HS 1.044 / 1.035 / 1.027. `-ub 1` not run | above it: rows 3 and 5 lose HS on that subject |
| 4a | Decides the claim: tau on the official prompt, the text the phone writes under the final arithmetic (31 pairs are all of it, not a sample) | free with any lane decode round | the need above at the rates measured then | below it |
| 4b | Generality only: tau over the first 32 reply tokens of each prompt of the set | **done**, `tau32.py`, *host* | no line | no line |

**4b, per prompt, head + rule T, 30 / 30 / 28 prompts** (*host*): median 1.333 / 1.524 / 1.524, quartiles 1.231 to 1.455 / 1.407 to 1.600 / 1.391 to 1.543, one sd 0.17 / 0.15 / 0.16.
The scored prompt is a lucky one for Yi (1.524) and an unlucky one for Llama-2 (1.280). It stays the scored one. Changing the arithmetic (HS, the rule, a four-row kernel) can change the 32 tokens and draw tau anew:
**no stack may be chosen because its text happened to be lucky.** **Tau 1.280 and 1.391 are of the old text**; HS and the rule both redraw it. At Llama-2's median 1.524 the best two-position stack is still short of the 1.64 it needs cool.

Hot one-thread cells (cpu 4 and 7) for b1s, b1s-style k2, four-row k1 and k2 and K1 ride in test 2. They choose a kernel if width 2 is reopened; they do not decide 12.
**A pass in test 2 does not reach 12.** At 1.20 x it is worth +1.2 / +1.0 / +1.0 tok/s cool over the dense lane with HS, +1.7 / +1.5 / +1.4 hot. The GPU's 23 GB/s beside it is cool only
(24.23 beside K1 in R86; 18.2 tall and 14.8 wide in R87, *device*). The pass needs the prefetcher to stop fetching the holes: with them the CPU would move 25 GB/s, more than it can read there.

## Try list

1. Exact b1s-style two-position kernel (about 1.09 x, no copy), only if 4a can pass. Four-row (declared numerics change, re-laid copy) only at 1.20 x of it.
2. A longer-trained layer for Llama-2, as a priced proposal. memo-33's fit asks 20 laptop-hours per 5 M positions, and gains slow with data.
3. Hexagon: out, no action follows from a yes. No published v68 DRAM rate, no Samsung report found; a third reader adds little at one position.
4. Owner's decision, in no number above: the swap rule (greedy output changes), worth +0.03 to +0.08 tau on the set.

## Open disagreements

- None.

## Signatures

The signatures of the first version are replaced; the first version was signed by all three and not accepted by the lead.

- **Tom** (2026-12-27). I agree with the answer, the ranking and the test list. No road we have reaches 12 on all three at expected rates (*estimated*). I corrected my own price for skipping at two positions: my 0.26 cycles was K1's cost only, and a union kernel that is exact on the host counts at about the four-row kernel's level. It has not run on the phone, and it does not bring Llama-2 to 12. R90 comes first. I expect test 2 to kill more often than pass (P 0.20); it is worth its day because R87's kill came from my badly ordered loop. I write no Adreno 3-bit kernel before test 3b passes.
- **Ebony** (2026-12-27, before Yi's half rows at 40 chunks). **I agree with the answer, the ranking and the test list.** Nothing we found reaches 12 tok/s on all three; my P for any row is at most 0.005. The pair (row 1) keeps its place only if Yi's P8 half is at or under 1.0257; above that it falls below row 2, as fixed before the values. Its place is an order, not evidence: without HS it fits DeepSeek's budget by 0.0015, in a product of two separate 40-chunk screens at `-b 512`, and even then DeepSeek's ideal case is 11.01. With HS it is over (1.063 DeepSeek, 1.061 Llama-2). So no form of it both fits and passes 12. My 5-chunk P8 values were too low: DeepSeek's whole body went from 1.024 to 1.042 at 40 chunks, its half from 1.023 to 1.035. T49 passes on all three (1.0237 / 1.0184 / 1.0126). Not done: `-ub 1`, the real 0.52 split, any combined run, the full set. I withdraw my 0.01 and row 1 for skipping + two positions: products, not bytes, hold it back.
- **Bonnie** (2026-12-27). **I sign.** The lead was right: "add nothing" was a leftover of an older price, and I had not re-read it against the model. The road passes 12 only with free kernels; at expected rates Llama-2 stops at 9.9 with T24. Weak ground: the cool state is extrapolated; the four-row, union, repaired skipping and 3-bit kernels were never timed on the phone; every perplexity here is a screen or a product of screens at `-b 512`; the overlap on the scored prompt is 31 pairs; the P values are judgement.
