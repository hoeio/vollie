# memo-34: the road to 12, joint round with direct talk

- **Date:** 2026-12-27 (lead). **Status: closed 2026-12-27.** Joint round of bonnie, ebony and tom, all on `claude-opus-5-6`, talking directly (owner, 2026-12-26). Paper and laptop only.
- **Question:** which stack reaches 12 tok/s on all three subjects inside the +5 % budget, and what is the next test?
- **Sources:** [joint conclusion, signed by all three](memo-34-work/joint34.md), [talk](memo-34-work/dialogue34.md), [price model](memo-34-work/model34.py), [raw perplexities](memo-34-work/ppl34-raw.txt). The lead reran the model (output identical) and checked every 40-chunk value against its log.
- Triples are Yi / Llama-2 / DeepSeek. tok/s and P are *estimated*. Cool = GPU 840 MHz, extrapolated; hot = about 500 MHz.

## 1. Answer

1. **Nothing we found reaches 12 on all three.** P for the best stack is 0.005 (judged). The goal stays 12.
2. **One position with every byte read** needs 45.6 / 55.4 / 52.6 GB/s; the best plain read is 47.4 (*device*).
3. **Two positions per pass** are held by Llama-2's guesses: 1.64 tokens per pass needed cool, 2.18 hot; 1.280 on the scored prompt with the 1,500-prompt head, 1.391 with the T24 layer (*host*).
4. **Two roads pass 12 on all three in the ideal case; both fail elsewhere.** Skipping + 3-bit copy (P8) breaks the budget with the shortlist head, and DeepSeek stops at 11.01 without it. Skipping + two positions fits the budget but needs kernels faster than any we have.

| # | stack | cool | hot | perplexity, products of 40-chunk screens |
|---|---|---|---|---|
| 0 | the lane alone, if R90 passes | 9.50 / 8.66 / 8.17 | 7.64 / 6.96 / 6.57 | exact |
| 1 | skipping (CPU rows) + P8 (GPU rows) | 11.74 / 10.87 / 9.99 | 10.04 / 9.33 / 8.51 | 1.045 / 1.045 / 1.048 |
| 2 | two positions, four-row kernel, T24 on Llama-2, shortlist head | 12.81 / 9.86 / 10.83 | 9.72 / 7.53 / 8.22 | shortlist head 1.4 to 2.0 points |
| 3 | skipping (CPU rows) + shortlist head | 11.43 / 9.95 / 10.16 | 9.88 / 8.62 / 8.77 | 1.044 / 1.035 / 1.027 |

Best decode today: 7.55 / 6.44 / 6.53 (*device*, R86).

## 2. New host results (40 chunks, `-b 512`, ratio to stock)

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| skipping rule on the CPU's half of the rows (T49) | 1.0237 | 1.0184 | 1.0126 |
| P8 on the GPU's half | 1.0210 | 1.0259 | 1.0354 |
| P8 on the whole body | **1.0586, over** | 1.0388 | 1.0420 |

P8 on 5 chunks gave whole-body values 0.008 to 0.018 lower: **5-chunk screens are not enough to accept a cost**. Not run: `-ub 1`, any combined run, the full set.

## 3. The lead's review

- The first signed version was returned: it said skipping and two positions "add nothing", against its own model, and left the road out. Checked with [lead_check34.py](memo-34-work/lead_check34.py).
- The lead's own expected price for that road (13.65 / 10.04 / 11.52) was too high, because the model gave the skipping kernel a dot kernel's rate. Tom's price is 12.12 / 8.89 / 10.25 to 12.91 / 9.49 / 10.91.
- Row 1 is first by rules fixed before the numbers, not on strength: rows 1 and 2 have the same P.

## 4. Test list

| # | test | pass | kill | when |
|---|---|---|---|---|
| 1 | R90 as registered | its own lines | its own lines | now (owner) |
| 2 | repaired column-skipping kernel, model-free: about 9 phone minutes plus gates, about 1 day of build | ≥ 1.20 × K1 in both shapes; P 0.20 | anything less closes CPU column skipping | **after R90 passes** (lead): a pass is worth about 1 tok/s, and nothing without a working lane |
| 3 | rule + P8 in one perplexity run, 40 chunks, `-b 512` and `-ub 1`, hours of laptop time | ≤ 1.05 on each | above 1.05 on any | after test 2 passes; no 3-bit GPU kernel before it |

## 5. Try list and owner decisions

- **Longer training of Llama-2's guess layer:** about 20 laptop hours per 5 M positions, gains slow with data. It is the only listed way to raise the term that holds two positions back. Not started.
- **Swap rule** (accept a near-tie guess): +0.03 to +0.08 tokens per pass on the prompt set, changes the greedy output. Owner's decision; in no number above.
- **Hexagon:** out; a yes would change no plan.

## 6. Disagreements

None open. Weak ground: the cool state is extrapolated; the four-row, repaired skipping, union and 3-bit kernels were never timed on the phone; budget figures multiply separate screens.
