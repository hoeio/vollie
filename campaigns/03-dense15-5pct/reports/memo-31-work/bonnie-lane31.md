# memo-31, Bonnie's lane: the GPU lane priced again with R86's numbers, with bands for a goal number

- **Date / author:** 2026-12-24, bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-24 and its addition (arm L: copies allowed and counted).
  Not committed. No verdict here.
- **Labels:** *device* = quoted from a named round's report; *host* = quoted; *estimated* = arithmetic of this memo.
  **Every tok/s, ms and GB priced here is *estimated*; every probability is a judgement.** No model was loaded, nothing was built, nothing ran on the phone.
  Triples are Yi / Llama-2 / DeepSeek.
- **No web search:** nothing is said about upstream llama.cpp or about models beyond what the repository's own files say.
- **Files (this folder):** `bonnie_lane31.py` → `bonnie-lane31-out.txt`. It loads memo-30's `bonnie_lv30.py` unchanged and replaces two functions of
  its own instance (per-shape GPU rates, one launch per tensor). Self-test: the lead's 10.39 / 8.88 / 8.71, R81's base arm, memo-28's dense-lane row.
  Run: `taskpolicy -b nice -n 19 python3 -I -B bonnie_lane31.py` (about one minute).
- **Ebony's `ebony-ideas31.md` did not exist when this was finished** (checked twice, last at the end). Section 7 is therefore empty.

## 1. Answer

1. **The lead's 10.39 / 8.88 / 8.71 is too high. Priced again: 9.30 / 8.15 / 8.05 at 2,150 and 8.96 / 7.89 / 7.72 at 1,555** (stack d, GPU at 840 MHz, joins
   grouped 4 per layer). R86's join **is** comparable with the model and agrees with it; what the lead's row lacks is the join's tail.
   With the judgement factors of section 4 the median is **8.45 / 7.26 / 7.25** (80 %: 7.72 to 9.36 / 6.48 to 8.10 / 6.52 to 8.03).
2. **Validation: the model's CPU-only pass is 7 to 11 % too slow against R86 part 2** at 1,785 and 2,150 (tok/s ratio 0.92 / 0.89 / 0.90), and exact at
   1,555 by construction. The lane's own parts have missed the other way (K1 beside the GPU: 0.78 of the model's rate). Both go into the band.
3. **Stacks, 2,150 state, median and 80 % band; the 1,555 state is in section 4:**

   | stack | tok/s | extra memory over today, GB | perplexity cost | P(faster than today on all three) | P(resident on all three) |
   |---|---|---|---|---|---|
   | (a) stage 1 as built | today's or lower | 0, or a hidden copy | half-precision rows | about 0.05 | not priced |
   | (b) dense GPU rows from a copy | 7.73 (7.16–8.38) / 6.79 (6.15–7.46) / 6.87 (6.26–7.51) | +0.27 / +0.32 / +0.30 | half-precision rows only | 0.64 | about 0.5 |
   | (c) b + column rule on CPU strips | 8.10 (7.53–8.82) / 7.03 (6.37–7.76) / 7.05 (6.40–7.74) | +0.25 / +0.31 / +0.29 | at most the full rule's; not measured | 0.83 | about 0.55 |
   | (d) c + S2 on the GPU | 8.45 (7.72–9.36) / 7.26 (6.48–8.10) / 7.25 (6.52–8.03) | +0.27 / +0.32 / +0.30 | full rule, ratio 1.019 to 1.039 (*host*) | 0.89 | about 0.55 |

4. **Memory does not choose between the stacks; it chooses between the subjects.** All three stacks need the same total, 3.6 / 4.1 / 4.1 GB, if the served
   pages of the GPU's rows are left cold. The largest footprint this phone has held is 4.11 GB (R75 x4r); 4.2 GB anonymous was not held (R72). Yi fits;
   Llama-2 and DeepSeek sit at the edge. **If the GPU's served rows had to stay resident too (5.2 to 7.7 GB), every stack is dead.**
5. **Build (b) first, then go to (d).** (b) is the base of the others and costs no perplexity. Grouping the joins is worth more than either column form.
6. **Goal number, stack (d), given that it is resident: 7.0 tok/s on each subject** (P about 0.65 from a gated start, 0.29 in the 1,555 state);
   the P 0.3 number is **7.5**. With P(resident on all three) at about 0.55 the joint chance of 7.0 is about 0.36, so
   **no number above today's has a joint chance of 0.6 until one phone cell shows the copies resident.** Today's slowest subject is 6.44 (*device*).

## 2. Question 1: what the model charges per join, and whether R86's number is comparable

**The model's constants** (R76 `x4sg` p50 and R75, *device*): launch and flush 34 µs warm or 206 cold; activation write 13.3; host wait less device time 111;
slack 50.

**In R86's definition** (gemv n END to gemv n+1 START, which is the GPU's idle gap) these add to **208 µs per warm join** (380 cold).
R86 block J measured 199.9 and 232.2 µs (p50, *device*; mean of the two 216). Model ÷ measured 0.96. **So R86's median is the same quantity and the model
already has it.** Of the 208 µs every CPU thread stalls for 97; during the other 111 the CPU still reads its own rows. That is why memo-28 lane C
quotes 135 to 153 µs of loss per join: a different definition of the same join, not a different join.

**What the lead's row does not have:**

| step | 2,150 | 1,555 |
|---|---|---|
| the lead's row (S2 kg 1.614 on every shape, K1 12.95 beside and alone, 4 joins) | 10.39 / 8.88 / 8.71 | 9.99 / 8.60 / 8.32 |
| + K1 alone at 17.41 (R86 Z) and beside S2 at 14.39 (*estimated* from P's cells 2 and 3) | 10.76 / 9.20 / 9.01 | 10.33 / 8.88 / 8.59 |
| + S2 by shape from the measured µs: tall 1.428, wide 1.801 (so `down` stays on rows), square 1.614 | 10.53 / 9.08 / 8.90 | 10.10 / 8.77 / 8.49 |
| + 14 µs per further kernel queued in a grouped join (R76) | 10.38 / 8.97 / 8.79 | 9.96 / 8.66 / 8.40 |
| **+ the join's tail, 85 µs per join = stack (d), centre** | **9.30 / 8.15 / 8.05** | **8.96 / 7.89 / 7.72** |
| the same with one launch per tensor (7 per layer, as patch 0037 does today) | 8.42 / 6.97 / 6.98 | 8.08 / 6.70 / 6.63 |

- **The tail.** The model is built on p50 values. R76 already showed the difference: one join's stage was 1.212 ms as a sum of p50s, 1.296 ms as a mean,
  and the model gives 1.202 (94 µs under the mean). R86's launched cells have p90 534 and 740 µs; a log-normal through p50 and p90 has a mean 68 and
  117 µs above the p50 (*estimated*; the report does not print the mean). I charge +85 µs per join, 10 % and 90 % values +160 and +30. It costs
  1.1 / 0.8 / 0.75 tok/s and is the largest single correction.
- **By shape.** S2 on the wide tensor takes 1,043 µs against 966 for dense rows (*device*), so `down` is better left on rows. The square shape
  (4096 × 4096: q, k, v, o) was not measured; I use R86's scored median 1.614, with 1.801 and 1.428 as the 10 % and 90 % values.
- **The chain's hits (235 / 279 / 419 µs)** are the margin plus about 200 µs. A kernel that was already queued waited as long as a launched one.
  The chain is not priced in any stack here. See open question 3.

**Sustained state** (GPU clock as in block P's later cells: 676 MHz in the second 10 s cell, 540 in the third, *device*):

| state | stack (d) | stack (b) |
|---|---|---|
| 2,150, GPU 840 | 9.30 / 8.15 / 8.05 | 8.24 / 7.41 / 7.47 |
| 2,150, GPU 676 | 8.76 / 7.68 / 7.60 | 7.90 / 7.09 / 7.17 |
| 2,150, GPU 540 | 8.24 / 7.25 / 7.17 | 7.95 / 7.13 / 7.22 |
| 1,555, GPU 676 | 8.46 / 7.49 / 7.29 | 7.59 / 6.86 / 6.84 |
| 1,555, GPU 540 | 7.98 / 7.07 / 6.87 | 7.56 / 6.83 / 6.82 |

S2 follows the GPU clock: beside k1zm at 540 to 676 MHz it took 1,011 µs per matrix (*device*, 9,894 kernels in 10 s) against 767 alone at 840; the clock
ratio alone predicts 1,006. Dense rows are bound by the bus and hardly move. **At 540 MHz stack (d) is no better than stack (b).** A PD prefill through
the lane lasts 10 to 19 s, and block P lost 840 MHz after about 12 s of joint load, so the decode most likely runs at 676.

## 3. Question 2: validation against R86 part 2 (*device*)

| subject, A78 clock | model token ms | measured (tokens) | model ÷ measured |
|---|---|---|---|
| Yi, 2,227 | 143.6 | 133.5 (166) | 1.076 |
| Llama-2, 1,881 | 169.2 | 152.6 (159) | 1.109 |
| Llama-2, 2,227 | 162.1 | 149.5 (21) | 1.084 |
| Llama-2, 1,555 | 178.2 | 173.0 (6) | 1.030 |
| DeepSeek, 1,881 | 169.5 | 152.5 (140) | 1.111 |
| DeepSeek, 2,227 | 161.8 | 151.2 (43) | 1.070 |

- **Decode tok/s at the measured clock mix:** model 6.68 / 5.61 / 5.66 (token-1 excess 0), measured 7.23 / 6.27 / 6.29. Ratio 0.92 / 0.89 / 0.90.
  With the token-1 excess as R81 had it the model gives 6.53 / 5.40 / 5.45 (0.90 / 0.86 / 0.87); R86's runs show almost none of that excess.
- **Reading.** The model is exact at 1,555 because it was fitted there (R81). Above it the CPU gains more from the clock than the model's coupling
  allows: the measured decode moves Q4_0 bytes at 27.0 / 26.7 / 26.7 GB/s, the model's CPU-alone rate in the lane is 25.4 at 2,150.
- **The lane's own parts erred the other way.** The model's bus rule left K1 its 16.6 GB/s beside the GPU; block P measured 12.95 (0.78).
- **Not validated at all:** any lane decode. No one exists. The CPU's dense rate beside a GPU row kernel was not in R86 (R76: 20.7 with a packed
  kernel; the model uses 18.1; Tom's bracket in `tom-lane31.md` B.3 is 12.95 to 19.5).
- **Carried into the band:** ±5 % on ms per token (10 % and 90 % values), centre not moved up; and a factor for the share of the modelled gain over
  CPU-only that a first lane decode realises, 0.60 / 0.85 / 1.00. The second is judgement. Its basis: b1s realised 0.3 to 0.55 of its predicted decode
  gain (R85 to R86), K1 beside the GPU 0.78 of its rate, and all five of R86's misses leaned optimistic.
  The 2,150 band is anchored on today's measured 7.55 / 6.44 / 6.53, so a lane that realises nothing ends there, not at the model's 6.81 / 5.88 / 6.02.

## 4. Question 3: the four stacks

Inputs moved in the band (10 % / centre / 90 %): join tail 160 / 85 / 30 µs; GPU rows beside the CPU 22.5 / 24.23 / 25.5 GB/s; bus sum 41.3 / 45.2 / 46.5;
K1 beside the GPU 11.5 / 12.95 / 14.5; S2 as above; one launch per tensor with probability 0.3; GPU clock 840 with 0.4 and 676 with 0.6 in the 2,150
state, 840 / 676 / 540 with 0.2 / 0.5 / 0.3 in the 1,555 state. Method: each input alone, changes in ms added over 20,000 seeded draws.

**(a) Stage 1 as built** (plain blocks wrapped in place, one launch per tensor, no KS). The design gives the GPU no rows until the plain kernel reaches
about 17 to 20 GB/s; R69's plain kernel ran at 1.88 (*device*). At 24.23 GB/s it prices 7.62 / 6.50 / 6.61, which is today's. It is a function check,
not a speed arm.

**(b), (c), (d):**

| | state | model centre (GPU 840, grouped) | median (80 % band) | slowest subject: P 0.6 / P 0.3 value | P(slowest ≥ 6.5 / 7.0 / 7.5 / 8.0) |
|---|---|---|---|---|---|
| (b) | 2,150 | 8.24 / 7.41 / 7.47 | 7.73 (7.16–8.38) / 6.79 (6.15–7.46) / 6.87 (6.26–7.51) | 6.66 / 7.07 | 0.71 / 0.35 / 0.09 / 0.01 |
| (b) | 1,555 | 7.90 / 7.15 / 7.12 | 7.15 (6.58–7.85) / 6.36 (5.71–7.05) / 6.38 (5.78–7.03) | 6.22 / 6.64 | 0.40 / 0.11 / 0.01 / 0.00 |
| (c) | 2,150 | 8.51 / 7.60 / 7.59 | 8.10 (7.53–8.82) / 7.03 (6.37–7.76) / 7.05 (6.40–7.74) | 6.89 / 7.32 | 0.84 / 0.52 / 0.20 / 0.04 |
| (c) | 1,555 | 8.24 / 7.39 / 7.30 | 7.49 (6.86–8.28) / 6.57 (5.88–7.36) / 6.49 (5.84–7.23) | 6.35 / 6.79 | 0.49 / 0.19 / 0.04 / 0.00 |
| (d) | 2,150 | 9.30 / 8.15 / 8.05 | 8.45 (7.72–9.36) / 7.26 (6.48–8.10) / 7.25 (6.52–8.03) | 7.08 / 7.57 | 0.89 / 0.65 / 0.34 / 0.11 |
| (d) | 1,555 | 8.96 / 7.89 / 7.72 | 7.77 (7.02–8.73) / 6.77 (5.99–7.66) / 6.65 (5.95–7.46) | 6.49 / 6.98 | 0.60 / 0.29 / 0.09 / 0.02 |

- **P(faster than today's 7.55 / 6.44 / 6.53 on all three), 2,150 state:** (b) 0.64, (c) 0.83, (d) 0.89. **At least 5 % faster on all three:** 0.33 / 0.59 / 0.74.
  Today's numbers come from gated starts at mostly 2,150 (Yi) and 1,785 (the other two), so the 2,150 state is the like-for-like one.
- **One launch per tensor** costs 0.6 to 1.2 tok/s: (b) 7.62 / 6.50 / 6.61, (d) 8.42 / 6.97 / 6.98 at the centre. A lane that does not group its
  joins is not faster than today on Llama-2 and DeepSeek.
- **(c) adds little to (b).** K1 beside the GPU reads 12.95 GB/s of touched bytes, which is 20.1 dense-equivalent at keep 0.6; dense rows beside the GPU
  are 18.1 in the model and were 20.7 in R76. The +0.3 tok/s comes mostly from K1's rate after the GPU kernel has ended.

**Perplexity cost** (budget: ratio 1.05 at both settings):

| stack | cost | source |
|---|---|---|
| (a), (b) | Yi −0.085 %, Llama-2 +0.017 % at `-b 512`, GPU arithmetic on all rows | *host*, T-N1, memo-12. **DeepSeek was never checked.** |
| (c) | the rule on about half of the rows | not measured (T49 was never run); the full rule is the upper reading, not a bound |
| (d) | Yi 1.0390 / 1.0187, Llama-2 1.0323 / 1.0335, DeepSeek 1.0267 / 1.0386 (`-ub 1` / `-b 512`) | *host*, P1 gates, CPU arithmetic. The GPU's half precision on top is not measured |

## 5. Memory

**Evidence (*device*):**

| round | footprint | result |
|---|---|---|
| R72 anon34 | 3.4 GB anonymous | held |
| R72 anon42 | 4.2 GB anonymous | not held (read rate fell while zram moved) |
| R74 | 0.85 GB GPU buffers + 2.6 GB anonymous | held; late passes slowed with MemAvailable at 0.59 GB |
| R75 x4r | 1.50 GB GPU buffers (1.75 GB of kgsl pages) + 2.6 GB anonymous, VmRSS 4.11 GB | held, major faults median 0; MemAvailable 0.41 to 0.51 GB after |
| R86 part 2 | served file, 3.33 / 3.75 / 3.77 GB resident | 36 of 36 scored runs resident at the decode's start, under the rest, touch and hold steps |
| R86 part 1 headers | no model loaded: MemAvailable 2.07 to 2.37 GB, zram 0.9 to 1.0 GB free of 4.19 | |

**Need per stack** (*estimated*; GPU share from each design, about 0.5 of the body; kgsl overhead 1.17 from x4r):

| stack | GPU copy as kgsl pages | CPU strips, anonymous | served pages still read | total | pinned or anonymous |
|---|---|---|---|---|---|
| (b) | 1.90 / 2.27 / 2.11 | 0 | 1.70 / 1.81 / 1.96 | 3.60 / 4.08 / 4.07 | 1.90 / 2.27 / 2.11 |
| (c) | 1.77 / 2.19 / 2.05 | 1.59 / 1.77 / 1.66 | 0.22 / 0.11 / 0.35 | 3.58 / 4.06 / 4.06 | 3.37 / 3.96 / 3.71 |
| (d) | 1.91 / 2.24 / 2.11 | 1.47 / 1.72 / 1.61 | 0.22 / 0.11 / 0.35 | 3.60 / 4.07 / 4.07 | 3.39 / 3.96 / 3.72 |

- **The GPU copy is 1.5 to 2.0 GB, not the 1.1 to 1.2 GB written in arm L.** The GPU is the faster engine, so the best share is near 0.5, not 0.34
  (Tom's B.3 says the same). At 0.34 the total is 3.51 / 3.96 / 3.96 GB and the speed is lower; that trade is not priced here.
- **Can the served pages of the GPU's rows be left cold? They must be.** After the copy is built the lane never reads them; they are clean file pages
  and may leave memory. If they had to stay, the totals are 5.2 / 6.0 / 5.9 GB for (b) and 6.7 / 7.7 / 7.5 GB for (c) and (d), far above anything held.
  Arm L's gate says "the served pages it reads", which allows it. Three consequences for Tom and the lead:
  1. The kit's touch, hold and "MB missing" steps cover the whole file today. They must cover only the CPU's ranges, or the hold itself pulls
     1.5 to 2 GB back in.
  2. Patch 0037's fallback computes the GPU's rows from the served pages. After a GPU fault those pages are cold; such a run is "not resident".
  3. In (c) and (d) the CPU's served rows are cold too once the strips exist; only the head and the embeddings stay file-backed.
- **Per subject.** Yi (3.6 GB) is inside what was held. Llama-2 and DeepSeek (4.06 to 4.08 GB) are 0.03 to 0.05 GB under x4r's 4.11 and 0.1 under the
  4.2 that failed. That is no margin.
- **Between stacks the total is equal; the kind differs.** In (b) 1.7 to 2.0 GB stay file-backed, and with zram nearly full the kernel takes file pages
  first (STATUS, R73's thrashing). In (c) and (d) almost everything is pinned or anonymous, which is the kind x4r held, but 3.96 GB on Llama-2 is above
  x4r's 2.6 + 1.75 only by kind, and it has to be allocated while the build still reads the file.
- **P(resident through a run), judgement:** (b) 0.85 / 0.60 / 0.60, all three about 0.5; (c) and (d) 0.85 / 0.65 / 0.65, all three about 0.55.
  **No stack is killed and none is safe.** One phone cell settles it (section 8, question 1).

## 6. Question 4: what to build first, and a goal number

**Order.**

1. **(b), with grouped joins (4 per layer) and KS.** It is the base of (c) and (d), costs no perplexity budget beyond the half-precision rows, and its
   two scheduling items are worth more than the column forms: grouping 0.6 to 1.2 tok/s, against +0.4 to +0.7 for (d) over (b).
2. **Then (d) directly.** (c) alone buys about +0.3 for the strips' memory and the rule's perplexity; its strips are only worth building as part of (d).
3. **Before either: the first phone cell** should give the copies' residency on Llama-2 and DeepSeek, the no-sub CPU rate beside the GPU row kernel,
   and the mean join inside a real graph. These three move the price more than anything left on the host.

**Goal number** (slowest subject; stack d; arm L):

| | from a gated start (2,150 state, GPU 840 or 676) | sustained (1,555 state, GPU mostly 676 or 540) |
|---|---|---|
| value with P about 0.6, given resident | **7.1** | 6.5 |
| value with P about 0.3, given resident | **7.6** | 7.0 |
| P(7.0 on all three), given resident | 0.65 | 0.29 |
| the same times P(resident on all three) 0.55 | 0.36 | 0.16 |

- **Defensible: 7.0 tok/s on each of the three, in arm L, from the kit's gated start.** The stretch number is 7.5.
- **7.0 is 9 % above today's slowest subject (6.44) and below today's Yi (7.55).** A single number binds only Llama-2 and DeepSeek. If the lane is to
  count on all three, a goal in the form "each subject at least 5 % above its R86 b1s median" (7.93 / 6.76 / 6.86) has P about 0.74 for (d) and 0.33 for
  (b), given resident.
- **With (b) alone** the P 0.6 value is 6.7 and the P 0.3 value 7.1: a goal of 7.0 would then rest on a 0.35 chance.
- **Out of reach:** 8.0 on each has P 0.11 for (d) from a gated start; 8.5 has 0.02.

Two biases pull against each other and are not resolved: the model's CPU side is 7 to 11 % pessimistic above 1,555 (section 3), and every lane part
measured so far came in below its prediction. I did not move the centre for either.

## 7. Review of Ebony's list

`ebony-ideas31.md` did not exist when this memo was finished. Nothing is reviewed.

## 8. What I could not check

- The **mean** launched join: R86 prints p50 and p90 only. The 85 µs tail rests on a log-normal through two quantiles and on one R76 cell.
- The **CPU's no-sub rate beside the GPU row kernel**: not in R86. (b) rests on the model's 18.1 GB/s.
- **kg on the 4096 × 4096 shape**, S2's rate at 676 MHz in a clean cell, and K1 beside S2 at equal caps (P's cells 2 and 3 differ in caps).
- The **GPU clock during a lane decode**: taken from probe blocks whose load is not a decode.
- Whether **kgsl pages** count in the 4.11 GB of x4r as I added them, and how Adreno accounts the re-laid image.
- The **perplexity of the rule on the CPU's rows only** (T49), and the half-precision arithmetic on DeepSeek.
- Whether block J's chain was enqueued in the same flush as the kernel before it. I did not read patch 0036's J code.
- The share of the gain realised (0.60 / 0.85 / 1.00) and every P(resident) are judgement, not arithmetic.

## 9. Open questions, ranked (input to the lead, not a queue)

1. **Do the copies stay resident on Llama-2 and DeepSeek?** One phone cell: build the GPU copy at the design share from the real file, leave the GPU's
   served rows cold, run the pair for the length of a prefill and a decode, and read major faults, kgsl, VmSwap and MemAvailable. For (d) add the strips.
2. **What is the no-sub CPU rate beside the GPU row kernel, and the mean join in a real graph?** Tom's Part C asks the first; the second needs the
   per-join mean printed, not only p50 and p90.
3. **Why did a queued kernel wait 200 µs in block J?** If the chain went out in its own flush, a chain inside one flush is still untested, and it is
   the only priced way to take most of the 208 + 85 µs away (worth up to about 1.3 tok/s on (d)).
4. **Does the GPU hold 840 or 676 MHz through a lane prefill and decode?** It decides whether S2 is worth its perplexity: at 540 MHz (d) equals (b).
5. **Is a GPU share of 0.34 with a 0.1 GB smaller footprint a better trade than 0.5 for the two large subjects?** Price it once question 1 has a number.
6. **T49:** the rule on the CPU's rows only, for (c)'s and a mixed (d)'s perplexity.
