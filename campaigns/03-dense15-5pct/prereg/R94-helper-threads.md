# R94: who pushes the main thread off its core, and the KV lock without the band

**Status: lines and predictions fixed 2027-01-01, before the code was written. No R94 device data exists.** Section 7 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R94`.
Choices the built code leaves open are settled in a dated note (section 6) before the kit is built. No line of section 3 moves in that note.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** none; the lead writes the code of this round.
- **Source:** [R93](../reports/R93-result.md) sections 2, 3 and 5; the owner agreed to the round on 2027-01-01.
- **Goal:** 12 tok/s on each subject (unchanged). This round does not reach it.
- **Arm L** (owner, 2026-12-24): derived in-memory copies allowed and counted, with the residency gate.

Triples are Yi / Llama-2 / DeepSeek.

## 1. What is known before this round (*device*, R93)

- In lane runs the main thread, pinned to core 4, waits for its core: 13 ms per token on Llama-2 and DeepSeek in the slow clock state, 3 on Yi. In today's decode it is 0 to 2. Each ms of wait goes with about 1.4 ms per token (20 runs of R90 and R93).
- **New reading of the same report** ([lead_threads.py](../reports/r93-work/lead_threads.py)): in lane runs threads of our own process that are not the four compute threads use about 0.05 to 0.08 of a core more than in today's decode.
  The process goes to sleep and wakes 1,030 to 1,490 times a second, and the compute threads are pushed off their cores 880 to 1,450 times a second (today's decode: 7 to 88).
- **The suspect** is a helper thread of the phone's OpenCL driver. The lane starts the driver from the main thread, and a new thread inherits its maker's allowed cores, so a helper made there may use only cores 4 to 7, or only core 4. This is a reading, not a fact: no kit recorded which thread it is, or where it runs.
- The KV lock removed the swap-ins of the first token, but ran only together with the band, whose pages do not stay in memory.

## 2. What is new against R93

1. **Helpers moved (arm H).** The lane notes the threads that appear while it starts the driver. In arm H they may run on cores 0 to 3 only. In arm K they keep the cores they were born with.
2. **Thread record, every arm.** At the start of decode token 1 and again 30 tokens later the runtime reads every thread of the process: name, allowed cores, last core, CPU time, time waited, times run. It prints the difference.
3. **KV lock without the band.** K and H hold R93's fixed shares, no band, and the lock.
4. R93's start rule, stop rule, slow-submission rule, prompts, rests and primers are unchanged.

**Numerics:** unchanged. Helpers, lock and record change placement and memory only. K and H must give the same tokens, and R93's F tokens. With every new knob unset nothing changes, bit for bit.

## 3. The round

One button. Yi, Llama-2, DeepSeek; two warm-ups and three blocks **T K H H K T** each, 32 tokens. 60 runs, about 1.6 hours (R93: 1 h 36 min, *device*). Battery at least 80 % at the start.

- **T** = today (b1s). **K** = R93's F + KV lock. **H** = K + helpers on cores 0 to 3.

Clock classes, usable run, residency gate, class choice, void rules and the scoring of several reports are R93's, word for word, with K in the place of F and H in the place of G.

### Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **H** helpers moved | K ÷ H, median ms per token over tokens 2 to 32, same class | ≥ 1.03 on two or more and ≥ 0.99 on the third | < 1.01 on two or more: the helpers keep their cores |
| **W** who it is | share of the main thread's extra wait (K minus T, ms per token) that is gone in H, on Llama-2 and DeepSeek, medians of usable runs | ≥ 0.50 on both: the helpers are the cause | < 0.20 on both: they are not |
| **KL** KV lock alone | K and H together: major faults in decode token 1, without the sampled check's | ≤ 200 in at least 10 of 12 runs on each subject | two or more runs with token 1 above 600 ms, and more such runs than in T: the lock is dropped |
| **LK** lane, K ÷ T | tok/s over the whole decode, medians, same CPU class | ≥ 1.10 on all three, gated runs | < 1.00 on two or more, usable runs |
| **LH** lane, H ÷ T | the same | ≥ 1.10 on all three, gated runs | < 1.00 on two or more, usable runs |

- **H scored in a GPU-fast class** counts like any other class (the line is about the CPU).
- **W needs** a K minus T wait of at least 4 ms per token on the subject; below that the subject is "nothing to explain", and W is decided by the other one alone. If neither has it, W is "not measured".
- **KL** needs at least eight usable lane runs on a subject.
- **Output:** all K and H runs of a subject give the same tokens; every sampled product matches the emulation bit for bit. Otherwise that arm is void on that subject.
- **The record decides nothing.** It is reported: which thread ran on cores 4 to 7, for how long, and how often. If H kills or W fails, it names the next suspect; time that no thread of ours explains points to the kernel.
- **Quality:** no K or H speed is a campaign result before the full wikitext-2 gate (≤ +5 % at `-b 512` and `-ub 1`).

## 4. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| H, K ÷ H | 1.02 / 1.05 / 1.05 (each -0.06 / +0.07) | 0.50 | 0.30 |
| W, share gone, Llama-2 / DeepSeek | 0.55 / 0.55 (-0.50 / +0.35) | 0.50 | 0.25 |
| KL, faults in token 1 | 20 (0 to 400) | 0.65 | 0.02 |
| LK, K ÷ T | 1.11 / 1.09 / 1.09 (each -0.08 / +0.08) | 0.08 | 0.03 |
| LH, H ÷ T | 1.13 / 1.14 / 1.14 (each -0.10 / +0.10) | 0.25 | 0.04 |
| the round runs to its end | | 0.88 | |

Basis: R90's and R93's equal-clock ratios; the fitted wait cost; the risk that a helper on a small core hands work to the GPU too late.
LK and LH are held down by the gate: Llama-2 had 320 to 960 faults after token 1 in R93 even with the CPU's pages resident, and the lock may not remove them.

## 5. What each outcome leads to

- **LK or LH passes:** the owner is asked for the full quality gate of one arm: H if line H passes, else K.
- **LH reaches 1.10 on all three in usable runs but not in gated ones:** no gate by rule. The numbers go to the owner with the faults that broke the gate.
- **H passes:** helpers on cores 0 to 3 become part of the lane. **H kills:** they keep their cores.
- **H passes and W fails, or the reverse:** both are reported as written; the record is used to say why.
- **KL passes:** the lock becomes part of the lane, without the band. The moving share then needs a form that holds no extra pages, or is dropped.
- **The kit stops the round:** the subjects finished before the stop are scored; no repeat without the owner.
- **In every case** the distance to 12 is restated.

## 6. Settled 2027-01-01, after the code and before the kit was built (no R94 data exists)

No line, prediction or kill rule moves here.

1. **Helper threads** are the threads of our process that appear between the start of the OpenCL driver and the end of the first GPU build. That build sends work to the GPU. A helper the driver makes later is not noted and not moved; the record lists it with role `-`.
2. **An H run counts only if the helpers were really moved:** the last mask line before it says cores 0 to 3, at least one thread set and none failed. Otherwise the run is not usable. If the driver starts no thread of its own, lines H, W and LH are "not measured", and the record answers the question instead.
3. **The helpers get their own cores back** in K and whenever the lane is off, so in T too. The switch happens in the unscored primer.
4. **Record:** every arm, T included, reads all threads twice, at decode token 1 and at token 31. Each reading is part of that token's time in all three arms. Line H uses medians over tokens, so it hardly moves; the lines LK and LH carry it in both arms.
5. **W** uses all usable runs of the two subjects, hot ones too, because the line says so and it is not a speed line. The wait is the decode total from the scheduler's counter for the main thread, divided by the tokens.
6. **KL with fewer than 12 usable lane runs** keeps the line's share: at most one run in six may be over 200 faults. The kill counts all three subjects together, as in R93; T has half as many runs.
7. **Different tokens:** if only K's or only H's runs differ among themselves, that arm is void. If each arm agrees with itself but K and H differ, both are void.
8. **Line H** is read as R93's S was, without S's demand for a GPU-slow class.
9. The scorer is `tools/c3_r94_parse.py`, with a self-test on made-up reports. Fed with R93's report (F read as K, G as H) it gives R93's numbers again.
