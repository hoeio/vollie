# memo-29: what 12 requires, and two new ways to read less

**Date:** 2026-12-23. **Joint memo by the lead** (`claude-opus-5-6`) from lane A (Bonnie, `memo-29-work/bonnie-need12.md`) and lane B (Ebony, `memo-29-work/ebony-fewer-bytes.md`), both `claude-fable-5-2`. Desk work: no model was run, nothing was built or measured.
All tok/s are *estimated*, triples Yi / Llama-2 / DeepSeek at 2,150 MHz unless marked. Probabilities are judgement.

## 1. Answer

1. **Llama-2 and DeepSeek have a byte problem, not only a kernel problem.** With 34 us joins at the 45.2 GB/s bus sum (*device*, R76) the body may read 2.94 / 2.93 / 2.65 GB per token; the best measured-parts stack reads 2.47 / 2.99 / 2.83. Dense k and v are the largest gap on both (0.60 / 0.57 GB). Yi's gap is the joins.
2. **One new idea aims at exactly those bytes: LV, lazy value rows.** `attn_v` of a new token is not computed until a later query gives that position a weight of at least eps. It needs no weight copy and no new kernel form. Its cost in perplexity and the share it still reads (f) are unknown.
3. **LV would relax what R86 must deliver.** Without it 12 on all three needs the GPU column kernel at kg 1.3 or better. With it the centre value 1.5 is enough (section 2).
4. **If R86 kills GPU column sparsity, nothing priced here reaches 12** on Llama-2 or DeepSeek, with or without LV.

## 2. LV and DT on the middle stacks (lead, `lead_mid29.py`, lane B's script unchanged)

Lane B priced four stacks and concluded that no DeepSeek miss turns into a pass at 2,150. That holds for those four. The stacks between them were left out. K1 rate 20.8 GB/s and 34 us chain unless marked:

| stack | base | LV, f 0.7 | LV, f 0.5 | LV f 0.5 + DT 2 points |
|---|---|---|---|---|
| dense GPU rows (R86 K kills) | 13.09 / 11.13 / 10.81 | 13.09 / 11.42 / 11.05 | 13.09 / 11.58 / 11.21 | 13.11 / 11.78 / 11.32 |
| S2 kg 1.67 | 14.26 / 11.80 / 11.32 | 14.26 / 12.19 / 11.65 | 14.26 / 12.38 / 11.81 | 14.60 / 12.65 / **12.04** |
| S2 kg 1.5, K1 16.6 (measured rate) | 14.01 / 11.52 / 11.11 | 14.01 / 12.03 / 11.53 | 14.01 / 12.17 / 11.65 | 14.32 / 12.40 / 11.84 |
| **S2 kg 1.5** | 14.79 / 12.13 / 11.65 | 14.79 / 12.60 / **12.05** | 14.79 / 12.80 / **12.21** | 15.10 / 13.03 / **12.41** |
| S2 kg 1.3 | 15.60 / 12.60 / 12.06 | 15.60 / 13.18 / 12.56 | 15.60 / 13.39 / 12.73 | 15.91 / 13.62 / 12.92 |

- At 1,555 only kg 1.3 with both LV and DT passes (14.99 / 12.97 / 12.05). So a pass still means a cool phone.
- Part of LV's gain is placement: taking `attn_v` out of the q, k, v join gives up to +0.27 with no skipping. Lane A has not confirmed that part.
- P(12 on all three): about 0.02 (it was 0.01). R86's K, Z and J, LV, the budget and an unbuilt lane runtime must all hold.

## 3. The other ideas

- **DT:** deeper column skipping on tokens the model is sure about. Worth 0.1 to 0.3 tok/s for 2 points. P 0.3.
- **T48:** the column rule on k alone or v alone. Same bytes as LV by another route; v is the likelier of the two.
- **FF:** each engine owns a range of FFN neurons, 96 joins instead of 128. Insurance if the cheap join fails (+0.3 to +0.5); nothing at 34 us.
- **Budget:** no reallocation of the 5 % clearly beats today's; one candidate is two skipped attention sublayers on Llama-2 (0.9992, *host*, T15; about 2.2 ms).
- **Ruled out:** see lane B section 4 and lane A sections 3.1 and 4. No unused engine or memory path of the SD888 that an app can reach, and no 2025 to 2026 paper with perplexity evidence beyond input-column sparsity for these models.

## 4. Tests (host; lines from the lanes, fixed now, before any run)

| order | test | pass | kill |
|---|---|---|---|
| 1 | **T53 = E29-1**, LV screen, `ebony_lazyv29.py`, 4 chunks, Llama-2 and DeepSeek, eps 0.005 to 0.05 | some eps with 32-step reads ≤ 0.60 at ratio ≤ 1.004 on both | 32-step reads > 0.80 at every eps with ratio ≤ 1.010, on either |
| 2 | **T48**, rule on k alone and v alone, 40 %, 40 chunks, Llama-2 and DeepSeek | one of them adds ≤ 0.5 point at both settings on both subjects | both add > 1.5 points on either subject |
| 3 | **T54 = E29-2**, DT oracle from logits | lane B section 7 | lane B section 7 |

- **T48's reading:** the rule is on at `-b 512` and at `-ub 1`, as in P1's gates. That is the stricter reading; it is kept.
- T53 is a screen in float activations, not llama.cpp's numerics. A pass opens a runtime version (E29-3); it proves nothing for the gate.
- All three load a model, so they run one at a time after the b1s gates. T49 to T52 and D-FF wait for R86.

This round ends here (owner, 2026-11-26: no automatic follow-up).

## Correction, 2026-12-23 22:25 (lead; memo-30 lane A, `memo-30-work/bonnie-r86-table.md`)

- **The LV columns of section 2 are wrong, and so are section 1's points 2 and 3 as far as they give LV a gain on a lane.** The price read `attn_v` at the CPU's alone rate while the GPU was running, and before the attention scores existed. On its real schedule LV reads after the softmax, by the CPU alone, and it takes away the GPU time that hid the attention.
- Corrected, S2 kg 1.5, 2,150 MHz, Yi / Llama-2 / DeepSeek (*estimated*): base 14.79 / 12.13 / 11.65; LV f 0.5 **14.79 / 11.31 / 10.94** (was 12.80 / 12.21). LV loses on every lane row without F, for f from 0.3 to 1.0. It still gains about 0.2 tok/s on the CPU-only path at f 0.5, and about 0.2 with F at f 0.3.
- The "+0.27 from placement" is an artefact. The DT column stands. DT alone is now better than DT with LV in every row.
- P(12 on all three): lane A now judges about 0.005, without HS (this memo said 0.02). Both are judgements.
- The lead read the method and reran `bonnie_lv30.py` and `bonnie_clock30.py`: output identical.
- T53's lines stay as written. A T53 pass no longer opens a runtime version for the lane; it matters for the CPU-only path, for F, and for the `pairs` to `reads` ratio.

## Results, 2026-12-24 (lead, *host*)

T53: pass not met (Llama-2), kill not met. T48: kill. T54: kill, DT closed. The DT columns above are therefore void as a route. Numbers and limits: [memo-30-work/lead-screens.md](memo-30-work/lead-screens.md).
