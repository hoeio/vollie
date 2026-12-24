# memo-30: results of the night's host screens (lead, 2026-12-24)

All perplexities and ratios are *host* (laptop); all tok/s are *estimated* from the rows of `ebony-night.md` 9.3. Lines are those written before the runs.

| test | verdict | main number | output |
|---|---|---|---|
| T53, LV | pass not met; kill not met | Llama-2: 1.0153 at the smallest eps (line 1.004); DeepSeek 1.0016 with 32-step reads 0.540 | [lead-t53-out.txt](lead-t53-out.txt) |
| T48, the rule on k or v alone | **KILL** | v adds +2.08 to +3.65 points, k +2.65 to +4.12 (pass 0.5, kill 1.5), both subjects, both settings | [lead-t48-out.txt](lead-t48-out.txt) |
| T54, DT | **KILL (DT closed)** | DeepSeek oracle ratio 0.62 (kill over 0.6); no real-signal class passes on either subject | [lead-t54-out.txt](lead-t54-out.txt) |
| E30-3, HS | **between** | no form at or under 25 % of the bytes is within 1.005; DeepSeek 1.0014 at 43.8 % of the bytes, so the kill line is not met | [lead-e303-out.txt](lead-e303-out.txt) |
| E30-1, LV's form | descriptive | DeepSeek, eps 0.010: self 0.482 of reads 0.576 (0.84); rows first asked at lag 64 or more: 1.2 % | [lead-e301-out.txt](lead-e301-out.txt) |

## Limits of these results

- **T54's kill is narrow** (0.62 against 0.60) and its standard errors are large (DeepSeek 0.084 ± 0.032 against 0.136 ± 0.054). The line stands as written. The pass line fails clearly: the best class adds 0.080 (Llama-2) and 0.097 (DeepSeek) at the deeper level, against 0.037 and 0.026 for all tokens at the shipped level.
- **T48's references were run again** because memo-07's logs come from another build. The same cell differs between the builds by 0.4 to 0.6 point on these 40 chunks: do not compare cells across builds.
- **E30-3 head arithmetic.** Llama-2 was analysed with the float state, Yi with scale -128, DeepSeek with the runtime's -127. All three passed check B as run (end difference 0.007 / 0.052 / 0.001 %). Each form is compared with the exact head in the same arithmetic.
- E30-3 is an offline screen: no runtime code, 40 chunks, not combined with the column rule. Products of ratios below are an assumption.

## HS per subject (form chosen on train, at or under 25 % of the head's bytes)

| subject | form, tail | bytes read | ratio (SE) |
|---|---|---|---|
| Yi | sk256:4096:1, flat | 17.0 % | 1.0198 (0.0045) |
| Llama-2 | sk256:4096:0, screen | 24.3 % | 1.0159 (0.0048) |
| DeepSeek | sk512:4096:1, screen | 22.4 % | 1.0140 (0.0036) |

## What is left (`ebony-night.md` 9.3 with these numbers in)

| R86 outcome | combination | Yi / Llama-2 / DeepSeek, tok/s | ratio to stock (limit 1.05) |
|---|---|---|---|
| K alive, kg 1.5, 2,150 MHz | HS on DeepSeek only, with three column points given back there | 14.79 / 12.13 / about 12.6 | 1.0390 / 1.0335 / 1.0403 |
| K alive, kg 1.5, 1,555 MHz | HS on Llama-2 and DeepSeek, two skipped sublayers on Llama-2, three points back on DeepSeek | 13.96 / about 12.3 / about 12.2 | 1.0390 / **1.0491** / 1.0403 |
| K dead, 2,150 MHz | needed LV and DT on Llama-2 | Llama-2 about 11.6 without them | no combination left |
| K dead, 1,555 MHz | needed all four parts | already missed with them | no combination left |

- Without the three points given back, DeepSeek with HS is at 1.0531: over the budget.
- The 1,555 MHz row passes the budget on Llama-2 by 0.09 %, less than HS's own standard error (0.48 %). It is not a safe pass.
- The K-dead rows are closed only for the levers priced so far; T49 (unmasked GPU rows) and F were not tested here.
- So **R86's K result decides**: 12 on all three stays open on paper only if the persistent GPU kernel is alive. The HS table question for the owner matters only in that case, and only for DeepSeek at 2,150 MHz.
