# memo-31: the GPU lane after R86, and the last search for new ideas

- **Date:** 2026-12-25 (lead). Joint round opened by the owner on 2026-12-24. Agents: bonnie, ebony, tom.
- **Labels:** *device* / *host* / *estimated*. Triples are Yi / Llama-2 / DeepSeek. Today's best is b1s in R86: 7.55 / 6.44 / 6.53 tok/s (*device*).
- **Sources:** [Bonnie, price](memo-31-work/bonnie-lane31.md), [Ebony, ideas](memo-31-work/ebony-ideas31.md), [Tom, checks, plan, probe](memo-31-work/tom-lane31.md).
  The lead reproduced both pricing scripts and recomputed Tom's gates from the raw logs.

## 1. Answer

1. **No route back to 12 tok/s.** No new lever is worth +1 tok/s on the slowest subject at a probability above about 0.2 (*estimated*).
2. **The lane is buildable and its numerics pass a 40-chunk screen.** It is worth about 5 to 13 % on the slower two subjects, not more.
3. **The first speed build (dense GPU rows, dense CPU rows) has a median of 7.73 / 6.79 / 6.87** (*estimated*, 2,150). It does not reach 7.0
   on two subjects by itself. The column rule on the GPU's rows (GD) or K1g has to be added for that.
4. **Whether the copies stay in memory is not known**, and decides more than any kernel. It is the first thing the phone must answer.

## 2. What was checked

| check | result | label |
|---|---|---|
| 0037, knob unset = base build | identical, 40 of 40 chunks in 9 of 9 cells | *host* |
| GPU rows = emulation, served models, 2 chunks | 0 mismatches on three subjects (Apple GPU; says nothing about the Adreno) | *host* |
| emulated lane ÷ stock, 40 chunks, `-ub 1` | 0.9982 / 1.0010 / 0.9995; DeepSeek at split 1.0 0.9991 | *host*, a screen, not the full-set gate |
| K1g = K1 (E31-1) | 54 of 54 cells identical, control caught 27 of 27 | *host* |
| 0038 (first phone cell) | off by default, patch reproduces its tree, both broken controls caught | *host* |

**Open caution:** the stock `-ub 1` perplexity depends on the thread count (Yi chunk 1: 5.0319 at `-t 8`, 5.0028 at `-t 6`). Cause not
looked for. From now on both sides of a `-ub 1` gate use the same `-t`, and the value is written in the pre-registration.

## 3. Design choices for the lane (lead)

- Dense CPU rows, no CPU strip copy. K1's strips beside the GPU pass the matrix at 20.1 GB/s dense-equivalent, no better than dense rows (R86, *device* rates).
- Joins 7 → 4 per layer in the first speed build. GPU copy about 1.5 to 2.2 GB; its size follows the measured split.
- Full-set gates (31 to 34 h) wait until the phone shows which arithmetic mode the Adreno kernel has; on the Apple GPU upstream's build equals the fma mode, not 0037's.

## 4. Test list

| # | test | state |
|---|---|---|
| T1 | first phone cell 0038: bit identity, copy at design size, CPU rows beside the GPU, 30 s residency | written; needs app wiring, parser, pre-registration |
| T2 | E31-3: rule on the GPU's rows only. Pass ≤ 0.65 × the full rule's points, kill > 0.9 × | running since 2026-12-25 04:41, *host* |
| T3 | E31-2: K1g cells on the phone. Pass ≥ 1.30 × K1 beside the GPU, kill < 1.08 × | not built; must not lengthen T1 |
| T4 | single-flush chain (does a join inside one submission cost less than 200 us?) | proposed, not built |
| T5 | E31-4, E31-5: cost of a second column on CPU and Adreno (width 2) | only on the owner's word |

## 5. Try list

| # | lever | *estimated* tok/s, 2,150 | condition |
|---|---|---|---|
| 1 | stack (b): dense GPU rows from a re-laid copy, 4 joins | median 7.73 / 6.79 / 6.87 | T1 resident |
| 2 | GD: + column rule on the GPU's rows | centre 9.03 / 7.96 / 7.93 (on the same scale (b) is 8.24 / 7.41 / 7.47) | T2 passes |
| 3 | K1g strips on the CPU | centre 9.87 to 10.08 / 8.61 to 8.79 / 8.52 to 8.68 | T3 passes, and memory allows |
| 4 | W2b, width 2 on the lane | centre 9.4 to 10.6 / 8.5 to 9.2 / 8.8 to 9.2 at cost 1.5 ×; nothing at 2.0 × | owner, then T5 |

Centres are not medians: Bonnie's medians are about 0.5 to 0.9 tok/s below her centres.

## 6. Goal number put to the owner (not decided here)

**7.0 tok/s on each of the three subjects, arm L, gated start; stretch 7.5.** Given residency, P(7.0 on all three) is 0.35 for stack (b) and 0.65
for Bonnie's stack (d) (*estimated*). GD lies between (lead's judgement: about 0.5). Residency on all three is about 0.5, so the joint chance is about 0.25 for GD.
The alternative is "at least 5 % over R86's b1s on each subject" (7.93 / 6.76 / 6.86).

## 7. E31-3 scored (2026-12-25, *host*, 40 chunks, `-t 6`, lead from the raw logs)

Share = (rows rule − stock) ÷ (full rule − stock) at chunk 40. Lines as written: pass ≤ 0.65 on each subject at both settings, kill > 0.9.

| subject, setting | stock | full rule | GPU rows 0.5 (÷ stock) | GPU rows 0.65 (÷ stock) | share 0.5 | share 0.65 |
|---|---|---|---|---|---|---|
| Yi `-b 512` | 7.6862 | 7.9913 | 7.7818 (1.0124) | 7.8149 (1.0167) | 0.313 | 0.422 |
| Yi `-ub 1` | 7.6897 | 7.9021 | 7.7685 (1.0102) | 7.7955 (1.0138) | 0.371 | 0.498 |
| Llama-2 `-b 512` | 7.4054 | 7.7182 | 7.5890 (1.0248) | 7.6156 (1.0284) | 0.587 | **0.672** |
| Llama-2 `-ub 1` | 7.4035 | 7.6961 | 7.5767 (1.0234) | 7.5831 (1.0243) | 0.592 | 0.614 |
| DeepSeek `-b 512` | 8.2228 | 8.4813 | 8.3347 (1.0136) | 8.3296 (1.0130) | 0.433 | 0.413 |
| DeepSeek `-ub 1` | 8.2259 | 8.4745 | 8.3509 (1.0152) | 8.3537 (1.0155) | 0.503 | 0.514 |

**Verdict: PASS at a GPU share of 0.5 (6 of 6 cells); BETWEEN at 0.65 (Llama-2 `-b 512` 0.672; 5 of 6 cells pass).** No cell is near the
kill line. The largest cost of the rows rule is 1.0284 against the +5 % budget. These are 40-chunk screens, not full-set gates, and the
lane's own half-precision numerics are not in them. GD stays on the try list; its GPU share on Llama-2 is chosen after the phone's measured split.
