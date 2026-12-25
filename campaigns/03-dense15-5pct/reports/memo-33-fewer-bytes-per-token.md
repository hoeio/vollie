# memo-33: fewer bytes per committed token at no quality loss

- **Date:** 2026-12-25 (lead). **Status: closed 2026-12-25.** Joint round (bonnie, ebony: `claude-fable-5-2`), draft-type methods in scope (owner, 2026-12-25). Paper only.
- **Question:** which method, exact or inside the +5 % budget, lowers the bytes read per committed token enough for 12 tok/s on all three subjects, given what R87 and E32-1 closed?
- **Sources:** [Bonnie, requirements and prices](memo-33-work/bonnie-perpass33.md), [Ebony, methods](memo-33-work/ebony-methods33.md); each reviews the other. The lead reran both scripts; the outputs are identical.
- Triples are Yi / Llama-2 / DeepSeek. tok/s, needs and P are *estimated*; acceptances are *host*.

## 1. Answer

1. **No known combination reaches 12 on all three.** P for the best stack: Bonnie 0.0005 (0.0001 to 0.002), Ebony 0.001.
2. **Drafting divides bytes, not arithmetic.** From two positions per pass both engines become arithmetic-bound. Width 2 is the plan value; wider passes do not lower the requirement when joins are cheap.
3. **The CPU alone cannot reach 12 at any width.** With every guess right it is 11.09 / 9.56 / 9.48.
4. **The best stack needs three things at once:** nearly free joins, a cheap second column on the GPU, and a good draft layer per subject. None exists today.
5. **No public draft weights were found for Yi-1.5-6B-Chat or DeepSeek-LLM-7B-chat.** Llama-2 has the known EAGLE-1 layer.

## 2. Numbers that carry the answer

| first-guess acceptance needed at width 2 (layer, shortlist head) | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| launched joins, 45.2 GB/s | 0.65 | 0.89 | 0.85 |
| free joins, 45.2 | 0.33 | 0.59 | 0.53 |
| free joins, R87 `Pb` rates | 0.48 | 0.64 | 0.67 |
| **measured, own layers** (set) | 0.342 | 0.534 | 0.387 |
| measured, public Llama-2 layer (set) | | 0.680 | |

| stack, scored prompt | centre | median |
|---|---|---|
| width 2 on today's CPU path, existing heads, output identical | 8.97 / 6.79 / 7.13 | not given |
| the same on the lane, with FF and HS | 11.82 / 9.13 / 9.88 | 11.1 / 8.4 / 9.1 |
| the lane, free joins, a layer at 0.68 on all three | 14.70 / 12.55 / 12.98 | 13.8 / 11.5 / 12.0 |

Lane rows are at 45.2 GB/s, which R87 did not sustain (32 to 42). The first row compares with 7.55 / 6.44 / 6.53 today (*device*).

## 3. Test list (lines fixed here; copied into the pre-registration before any run)

| # | test | pass | kill | cost |
|---|---|---|---|---|
| T33-B | two-column kernels: GPU rows sharing the load (cg), and the CPU's two-position kernel, alone and together | cg ≤ 1.35 on both shapes **and** CPU ≤ 1.75 | cg > 1.70 on either shape | 8 phone minutes |
| T33-A | done-flag join: the GPU writes the flag, the host polls it, four joins per submission | mean ≤ 60 us, misses ≤ 5 %, no wrong output | mean ≥ 150 us, or misses > 20 % | 5 phone minutes |
| T33-C | sibling and depth-2 acceptance; tokens per pass on about 300 pairs | Bonnie section 6 | the same | 2 to 3 laptop hours |
| ET24 | DeepSeek layer trained on the model's own answers | ≥ 0.447 on the set | < 0.407 | about 8 laptop hours |
| T33-D | full layers for DeepSeek, then Yi | ≥ 0.60 on the set | < 0.55 | about 57 + 114 laptop hours |

- **T33-A and T33-B go into one kit, first.** Both killed closes the draft road on Llama-2 and DeepSeek. One kill alone does not (Bonnie's review corrects Ebony here).
- ET24 and T33-D are training: only after A and B, and only with the owner's word.

## 4. Lead's reading

- The two unmeasured costs decide everything that follows, and they take about 15 phone minutes. No training before them.
- The CPU cell of T33-B also prices the one step that is exact, needs no GPU and no training: width 2 on today's path, about +19 / +5 / +9 % on the scored prompt. It is a gain below the goal, not a road to 12.
- Every memo-32 row that contains C8 is void. Perplexity is not priced from weight error energy again.
