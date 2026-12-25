# memo-32: what breaks the bottleneck

- **Date:** 2026-12-25 (lead). Joint round opened after the owner kept the goal at 12 tok/s. Agents: bonnie, ebony (`claude-fable-5-2`).
- **Labels:** *device* / *host* / *published* / *estimated*. Triples are Yi / Llama-2 / DeepSeek, at 2,150 MHz unless said. Every tok/s here is *estimated*; every P is judgement.
- **Sources:** [Bonnie, requirements and prices](memo-32-work/bonnie-bottleneck32.md), [Ebony, methods](memo-32-work/ebony-bottleneck32.md).

## 1. Answer

1. **No known combination reaches 12 on all three at a useful probability.** Bonnie: under 0.001. Ebony: about 0.002 without draft-type methods, 0.01 with width 2. The two models are independent in form but share the lane's base terms.
2. **The bottleneck is bytes and joins together.** Llama-2 on the first lane build: bytes 90.9 ms, joins 25.6, the rest 18.4, total 134.9; 12 allows 83.3.
   Fewer bytes alone, free joins alone, or a faster bus alone cannot close it. Free joins and every byte at the full bus still give 11.62 / 10.22 / 9.97.
3. **12 needs three things at once on Llama-2 and DeepSeek:** skipped columns that are really not read, joins at about a third of today's cost, and one more lever.
4. **Two unknowns move the result most, and neither has been measured:** the join gap inside one GPU submission, and whether hole-proof strips (K1g) return the bytes they skip. Memory residency gates everything.

## 2. Stacks (Bonnie's medians)

| stack | tok/s | perplexity product | rests on |
|---|---|---|---|
| (b) first lane build | 7.73 / 6.80 / 6.88 | 1.000 / 1.001 / 1.000 | residency |
| NS2 = rule on GPU rows + K1g + one join per FFN (FF) | 9.46 / 8.01 / 7.89 | 1.039 / 1.035 / 1.039 | K1g on the phone, FF's perplexity |
| ND2 = NS2 + single-submission joins (SF) | 11.30 / 9.55 / 9.24 | the same | also SF, P 0.05 to 0.25 |
| C8 (3-bit copy) + FF | 8.85 / 7.67 / 7.73 | not measured | C8's perplexity; saves about 0.8 GB |
| width 2 + FF + B1 + HS (**owner's word**) | 10.13 / 7.76 / 8.51 | 1.020 / 1.017 / 1.014 | two-column GPU kernel |

Today's best, *device*: 7.55 / 6.44 / 6.53.

## 3. Lead's reading of the disagreements

- **"Arithmetic is a wall" is not established for the GPU** (Ebony's rate is a lower bound), and it is not needed: with the GPU bound doubled, zero bytes and launched joins still leave DeepSeek under 12.
- **Ebony's W3 to W5, the width-2 stacks above 12, are not used.** They leave out that two positions keep the union of both masks (about 0.84, assumed independent), and they use the set's tokens per pass, not the scored prompt's. Bonnie prices both.
- **Width 2 does not rescue Llama-2.** 12 needs 1.66 or more tokens per pass; the scored prompt gives 1.333 and the ceiling on the set is 1.53 (*host*, memo-21, 31 pairs). The lead no longer recommends reopening it for the goal.
- **Lossless coding is closed.** Counted on the served files: nibble entropy 3.77 bits, floor bytes × 0.895 (*host*).
- **C8 is not on the road to 12** (it competes with the rule for the budget). It is the fallback if the copies do not stay in memory.

## 4. Test list (lines as written in the work files, before any run)

**One phone round, R87, for the four questions that decide the road:**

| # | test | pass | kill |
|---|---|---|---|
| D1 | copies resident at design size, 30 s (patch 0038 `res`) | written in the pre-registration | the same |
| D2 | four joins in one GPU submission | mean gap ≤ 100 us and misses ≤ 5 % | mean ≥ 180 us, or misses > 20 % at a 100 us pad |
| D3 | dense CPU rows beside the GPU row kernel | ≥ 20.0 GB/s | < 17.0 GB/s |
| D4 | K1g (E31-2) | ≥ 1.30 × K1 beside the GPU and ≥ 1.10 × alone | < 1.08 × beside the GPU |
| E32-3 | zigzag-form GPU column kernel | kg ≤ 1.15 on both shapes | kg > 1.40 on either |

Host: H1 (FF, pass ≤ 1.002, kill > 1.005), then H3 (C8, pass ≤ 1.025, kill > 1.040). H2, H4 and E32-5 wait for their conditions.
Not run without the owner's word: H5, H6, E31-4, E31-5 / D6.

## 5. Try list

1. Lane (b) with four grouped joins. 2. FF. 3. Rule on the GPU's rows. 4. K1g if D4 passes. 5. One submission per layer if D2 passes. 6. B1. 7. C8 if D1 fails.

**If D2 and D4 are both killed, the best priced stack without draft-type methods or a GPU attention kernel is about 8.9 / 7.5 / 7.9 (rule on the GPU's rows + FF + HS), and the lead will tell the owner so.** The goal is the owner's and is unchanged.
