# R93: R92's decode part again, with a lane that survives one slow GPU submission

**Status: lines and predictions fixed 2026-12-28, before the code was written. No R93 device data exists.** Section 7 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R93`.
Choices the built code leaves open are settled in a dated note (section 6) before the kit is built. No line of section 3 moves in that note.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** none; the lead writes the code of this round.
- **Source:** [R92](../reports/R92-result.md) sections 2, 3 and 6; the owner agreed to the repeat on 2026-12-28.
- **Goal:** 12 tok/s on each subject (unchanged). This round does not reach it.
- **R92's lines S, K and L stay "not measured".** This round has its own lines.
- **Arm L** (owner, 2026-12-24): derived in-memory copies allowed and counted, with the residency gate.

Triples are Yi / Llama-2 / DeepSeek.

## 1. What is known before this round (*device*, R92, Yi only, hot phone)

At equal clock the lane was 1.14 times today's decode. The moving share was slower than the fixed one, 0.96 and 0.90. All lane runs held the band's 0.3 GB, and all lost about a tenth of the CPU's pages.
The predictions below use this. It is one subject in a bad state, so the question stays open.

## 2. What changes against R92

1. **One slow submission does not switch the GPU off.** A submission or product over the 16 ms cap whose event completed without an error keeps its rows and is counted. The fourth one in one run switches the GPU off, as do a missed deadline, an error, a lost flag or a wrong row at once, as before.
2. **When the GPU is off, its copies are freed** at the start of the next graph, once the queue is idle.
3. **The kit stops the round** after a gated run in which the GPU went off, or whose decode is below 1 tok/s, in any arm. The report is saved and the hashes of the files used so far are taken.
4. **No kernel probe.** The round starts only with the battery at 30.0 °C or less and the thermal status at "none" or "light". The kit waits up to 60 minutes for that, then gives up without starting.
5. **F no longer holds the band.** So S now asks whether the whole package of G pays, its memory included.

**Numerics:** unchanged from R92: GPU rows use the lane's arithmetic. R92's pre-screen at the lower share limit stands (0.99967 / 0.99989 / 0.99965, *host*, 40 chunks).
With the lane off nothing changes, bit for bit.

## 3. The round

One button. Yi, Llama-2, DeepSeek; two warm-ups and three blocks **T F G G F T** each, 32 tokens, R90's prompts, rests and primers. 60 runs, about 1.8 hours (*estimated* from R92's 32 minutes on Yi). Battery at least 80 % at the start.

- **T** = today (b1s). **F** = R90's lane, fixed share, no band. **G** = F + band 0.10 + moving share + KV lock.

**Clock classes.** By the median A78 clock over the decode: *hot* below 1,500 MHz, *CPU-slow* 1,500 to 1,899, *CPU-fast* from 1,900. By the mean GPU clock: *GPU-slow* at most 500 MHz, *GPU-fast* at least 650, else *mixed*. **Hot and mixed runs are not used in S; hot runs are not used in L.** (R92's single slow class mixed 1,075 and 1,440 MHz.)
A class counts if both arms have two usable runs in it. The choice among classes is R92's: for S a GPU-slow class first; then the one whose smaller arm has more runs; at a tie the slower. If none counts, that subject is "not measured".

### Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **S** moving share, net | F ÷ G, median ms per token over tokens 2 to 32, same class | ≥ 1.04 on all three, scored in a GPU-slow class | < 1.01 on two or more: the moving share and its band are dropped |
| **K** first token | G: major faults in decode token 1, without the sampled check's | ≤ 200 in at least 5 of 6 runs on each subject | two or more G runs of the round with token 1 above 600 ms, and more such runs than in F: the lock is dropped |
| **LF** lane, fixed share | F ÷ T in tok/s over the whole decode, medians, same CPU class | ≥ 1.10 on all three, gated runs | < 1.00 on two or more, usable runs |
| **LG** lane, moving share | G ÷ T, the same | ≥ 1.10 on all three, gated runs | < 1.00 on two or more, usable runs |

- **Usable run and residency gate:** as in R92. A run with one to three slow submissions is usable. F's CPU ranges have no band.
- **S scored in a GPU-fast class** cannot pass or kill; it is reported.
- **Output:** all F runs of a subject give the same tokens; every sampled product matches the emulation bit for bit. Otherwise that arm is void on that subject.
- **Void:** charger in, power saving on, wrong library hash: report void. A lost pin voids the run. A subject whose file hash at the end is missing or wrong is "not measured". Scored: per subject, the earliest valid report with its 18 runs, else the earliest with any.
- **Quality:** no F or G speed is a campaign result before the full wikitext-2 gate (≤ +5 % at `-b 512` and `-ub 1`).

## 4. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| S, F ÷ G | 0.98 / 1.00 / 1.00 (each -0.06 / +0.06) | 0.08 | 0.60 |
| K, faults in token 1 | 30 (5 to 1,500) | 0.50 | 0.25 |
| LF, F ÷ T | 1.10 / 1.13 / 1.15 (each -0.10 / +0.10) | 0.30 | 0.04 |
| LG, G ÷ T | 1.08 / 1.12 / 1.14 (each -0.12 / +0.12) | 0.20 | 0.06 |
| the round runs to its end | | 0.80 | |

Basis: R90's equal-clock T ÷ F of 1.09 / 1.13 / 1.16; R92's Yi values; R90's Llama-2 runs, of which only one quad held the residency gate.

## 5. What each outcome leads to

- **LF or LG passes:** the owner is asked for the full quality gate of one arm: G if S passes, else F.
- **S kills:** the share stays fixed, the band's 0.3 GB is given back, and share tuning is closed.
- **K's kill:** the lock stays off; the next candidate must not hold pages by force. **K passes while S kills:** the lock goes to F without the band.
- **The kit stops the round:** the subjects finished before the stop are scored; the cause goes into the result. There is no second repeat without a new decision of the owner.
- **In every case** the distance to 12 is restated.

## 6. Settled 2026-12-28, after the code and before the kit was built (no R93 data exists)

No line, prediction or kill rule moves here.

1. **Correction to section 2, item 1:** a wrong row does not switch the GPU off. As in R92 it voids that run, and by section 3 the arm on that subject. A missed deadline, an error and a lost flag do switch it off at once.
2. **The band is now read at every lane graph.** Until now the runtime read it once per model load. With F first and without a band, G would have kept "no band" and its share could not have moved. The change renews the row limits, the page ranges and the page drop in the unscored primer; the weights stay (patch 0046).
   The first G primer of each model also rebuilds the GPU copies once (about 6 s in R92, *device*). That runs the load check of the shortened kernel, which Llama-2 and DeepSeek have never had on the phone.
3. **A slow submission** is one prompt submission or one decode product whose GPU time is over 16 ms. The limit of three is per run; primers count for themselves. The counter is `slow=`, with the longest time in `slow_max_us=`.
4. **Stop rule:** "the GPU went off" is checked after every run, primers and warm-ups included. "Below 1 tok/s" is checked on gated runs only. All three model files are hashed after a stop.
5. **Start rule:** read every 10 seconds. An unreadable battery temperature is not cool. Charger and battery level are checked again when the wait ends.
6. **Classes:** hot runs count for no speed line (S, LF, LG); they still count for K. LF and LG each choose their CPU class on their own.
7. **K** is read as in R92: at least four usable G runs per subject, at most one of them over 200 faults.
8. The scorer is `tools/c3_r93_parse.py`, with a self-test on made-up reports. Run on R92's report it reads the same runs and finds nothing to score, as R92-result says.
