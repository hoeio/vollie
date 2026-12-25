# R89: the CPU + GPU lane in real decode, with flag joins

**Status: lines and predictions fixed 2026-12-25, before the code was written. No R89 device data exists.** Section 6 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R89`.
Choices the built code leaves open are settled here in a dated note before the kit is built.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-5` (code).
- **Sources:** [R88](../reports/R88-result.md) (flag joins 56.6 us), [R87](../reports/R87-result.md) (residency, rates, bit identity), [memo-31 stage 2 plan](../reports/memo-31-work/tom-lane31.md) part B.
- **Goal:** 12 tok/s on each subject (unchanged). This build is priced below it; R89 asks whether the lane beats today's decode at all.
- **Arm L** (owner, 2026-12-24): derived in-memory copies allowed and counted, with the residency gate.

## 1. What is built

- Rows [0, g) of every one-column product on the Q4_0 body run on the GPU from a re-laid copy built at load; the CPU keeps rows [g, n) on the served pages (b1s dot, bit-identical). Batches stay on the CPU.
- Four joins per layer: q+k+v, output, gate+up, down. Head, attention and norms stay on the CPU. No column rule, no draft, no FF, no shortlist head.
- **GPU share g, fixed per subject:** 0.46 / 0.48 / 0.45 (Yi / Llama-2 / DeepSeek), rounded to the kernel's row unit. From R87's rates beside each other. Copies about 1.4 / 1.75 / 1.55 GB (*estimated*), inside what R87 held resident.
- **Join.** One submission carries the products of a layer. After each product the GPU writes a done flag into shared memory. Before the next one it waits for the host's input with a **bounded spin** on a sequence number.
  A fixed pad cannot serve here: the CPU's attention and its own rows sit between two products and take a varying time. The spin was not measured in R88 (the probe's cap refused it), so part 1 measures it first.
- **Miss or fault:** a spin that gives up marks its product; the host launches it again. An error or a cap trip gives the emulated rows (patch 0006) and turns the GPU off for the process. Output never depends on timing.
- Off unless switched on by an environment variable; unset = bit-identical to today's build.

## 2. One button, two parts

**Part 1, probe, synthetic weights (a few minutes).**

| block | cells |
|---|---|
| `r89s` spin joins | R88's `r88j` harness at two joins per submission, so that the spin fits the 16 ms cap: launched reference, pad 30, spin; the host answers after 0, 60 and 200 us of its own work |
| `r88w` again | GPU second column, both faults of R88 fixed. It fills R88's B-GPU, with R88's lines, and nothing else in R88 |

**Part 2, decode, after a cool-down gate.** Yi, Llama-2, DeepSeek; 2 warm-ups and three ABBA quads each. Arms: **T** (today, b1s, R86's shipped-path settings) and **F** (lane with flag joins). One descriptive run per subject of **J** (lane with launched joins) after the quads.
Each run prints tokens, tok/s, clocks, misses, relaunches, wait on each side, faults, and the residency lines.

## 3. Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **S** spin join | mean gap over all joins, host work subtracted, at each of the three host delays | ≤ 80 us at all three, misses ≤ 1 %, no wrong output | > 200 us or misses > 20 % at any |
| **L** lane decode | F ÷ T in tok/s, median of quad ratios, per subject | ≥ 1.10 on all three | < 1.00 on two or more |

- Between the lines: reported, stays open.
- **Residency gate:** a run of F counts only if the CPU's ranges are ≥ 0.99 resident at start and end and major faults in the timed decode are ≤ 200. Otherwise it is "not resident" and no speed.
- **Output:** all F runs of a subject give the same tokens. One GPU product in 4,096 is recomputed by the emulation and must match bit for bit. A mismatch voids F on that subject. F's tokens may differ from T's (the lane changes numerics).
- **Quality:** no F speed is a campaign result before the full wikitext-2 gate (≤ +5 % at `-b 512` and `-ub 1`, both sides at the same `-t`). The 40-chunk screen gave 0.9982 / 1.0010 / 0.9995 at `-ub 1` (*host*). The full gate takes about 31 to 34 laptop hours and is run only if L does not kill.
- **Void:** charger in, power saving on, wrong APK hash: round void. A lost pin voids the run. Fewer than 2 complete quads: that subject is "not measured". Scored: the earliest valid report by `started`, per part and subject. All files are sent.
- If F's pre-flight refuses the spin, F runs with launched joins, says so, and L is "not measured", not a kill.

**Settled 2026-12-26, after the first code and before the kit** (lead's review of patch 0041; no device data; no line or prediction moves):

- **Copies exist only while F or J runs.** The app loads each model once, so T would otherwise decode with 1.4 to 1.7 GB of GPU copies in memory and look slower than today. They are freed when the lane goes off and built again when it comes back.
- **Primer.** Every change of arm is followed by one short, ungated, unscored run in the new arm. Building, freeing and paging fall there, not in a scored run.
- **"Built at load"** means at the first decode graph after the lane comes on, inside a primer or warm-up.
- **Residency:** the fraction is read at the start and end of a run; "major faults in the timed decode" counts from the first decode graph after the prompt, without the faults of the sampled check, which are printed apart.
- **q+k+v is one GPU product** but k and v reach their own tensors at their own graph nodes (llama.cpp reuses Q's memory for V).
- **Spin limit 500 us** in the lane, so that a layer of given-up spins stays under 16 ms at a third of the GPU clock (*estimated*). `r89s` keeps R88's 1,000 us. **Join deadline 200 ms**, with a last look at the flag before the GPU is given up.
- **Kernels are compiled in a child process** (`libvollie_clc.so`), as in every probe so far: this phone's compiler can crash the process it runs in.

**Settled 2026-12-26, second note, before the kit** (lead, while joining the code and the app; no device data; no line or prediction moves):

- **CPU ranges of the residency gate** are all served weight pages the CPU reads in a decode step. The token embedding is left out (one row per token is read), and so are the rows the GPU owns in F.
- **Who measures.** The app reads the fraction at the true start and end of each run. Decode faults are the major faults of the per-token lines from the second token on, minus those of the sampled check. The lane's own lines print later and are only a cross-check.
- **Dropped pages.** In F the served pages of the GPU's rows are dropped after a prompt batch. That happens in the first decode graph and its time counts against F.
- **Share per model.** All three subjects run in one process, so the share is read again at each model load and printed.
- **Spin limit calibration** uses the shortest of 32 short samples, so that 500 us still holds when the GPU clock is raised.

## 4. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| S | worst delay 75 us (35 to 400) | 0.40 | 0.25 |
| L, F ÷ T | 1.05 / 1.12 / 1.04 (each ± 0.15) | 0.15 | 0.30 |
| F, tok/s | 7.9 / 7.2 / 6.8 (each ± 1.0) | | |
| residency holds on all three | | 0.60 | |

The arithmetic says 1.14 / 1.27 / 1.15 at R87's `Pb` rates and 0.99 / 1.14 / 1.01 at its hot rates (*estimated*). Both assume perfect balance, so the centres are lower.

## 5. What each outcome leads to

- **L passes:** full quality gate, then the shortlist head, one join per FFN and the column rule on GPU rows are priced on the measured base.
- **L between:** the wait counters say whether balance, joins or heat took the gain; one fix, new lines.
- **L kills:** the lane is not the base for 12, and the lead says so to the owner.
- **S kills:** launched joins only; the lane is priced at or below today and stops.
- **B-GPU:** scored in R88's result as a dated addition. A pass alone does not reopen the draft road ([R88](../reports/R88-result.md) section 4).

## 6. Build under test

To be filled when kit r56 exists. Run steps for the owner are added with the hashes.
