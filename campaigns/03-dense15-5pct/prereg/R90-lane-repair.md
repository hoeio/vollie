# R90: the CPU + GPU lane repaired: cheap misses, and the prompt's GPU rows on the GPU

**Status: lines and predictions fixed 2026-12-26, before the code was written. No R90 device data exists.** Section 6 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R90`.
Choices the built code leaves open are settled here in a dated note before the kit is built.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-5` (code).
- **Source:** [R89](../reports/R89-result.md): spin joins work in the probe (30 us), the lane decode was slower than today.
- **Goal:** 12 tok/s on each subject (unchanged). This round repairs the base; its price is at most 8.59 / 8.21 / 7.53 cool (*estimated*), below the goal.
- **Arm L** (owner, 2026-12-24): derived in-memory copies allowed and counted, with the residency gate.

## 1. What changes against R89's F

1. **A miss stops costing GPU work.** A product whose spin gave up, and every product queued behind it, returns at once instead of computing on old input.
2. **Longer spin.** 500 us becomes 2,500 us, at most two products per submission, still under the 16 ms cap by the same projection.
3. **The prompt's GPU rows run on the GPU.** In a batch, rows [0, g) come from the same copies, two columns per launch (R88 / R89 kernel, 1.27 times one column), one column for an odd rest. The CPU does rows [g, n). The served pages of the GPU's rows are then never read while the lane is on, so they are dropped once, after the copies are built.
4. **Counters:** per product kind (q+k+v, output, gate+up, down): misses, which engine ended last, and by how much; the GPU clock where the phone lets us read it.

**Unchanged:** shares 0.46 / 0.48 / 0.45, four joins per layer, one-column arithmetic, head and attention on the CPU, copies freed while the lane is off, primers, kernels compiled in the child. No column rule, no draft.

**Numerics:** batches now use the lane's arithmetic too, so `-b 512` changes. A 40-chunk *host* screen at `-b 512` through the emulation runs before the kit: a ratio to stock above 1.01 on any subject stops the kit.

## 2. The round

One button, decode only. Yi, Llama-2, DeepSeek; two warm-ups and three ABBA quads each, 32 tokens, R89's prompts. **T** = today (b1s). **F** = the repaired lane. One descriptive run of **J** (launched joins) after the quads.
The app does not start a round below 80 % battery.

## 3. Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **L** lane decode | F / T in tok/s over the whole timed decode, first token included; median of quad ratios, per subject | ≥ 1.10 on all three | < 1.00 on two or more |
| **M** misses | F: misses per token, median over runs, per subject | ≤ 0.5 on all three | none |
| **P** prompt | time to first token F / T, median of quad ratios, per subject | ≤ 0.90 on all three | none |

- **The kill of L uses every complete run, resident or not.** R89 showed that a gate can hide a loss. **The pass uses gated runs only.**
- **Residency gate (pass only):** CPU ranges ≥ 0.99 resident at start and end, and ≤ 200 major faults **from the first decode graph after the prompt**, without those of the sampled check. This settles R89's two readings.
- **Output:** all F runs of a subject give the same tokens. Sampled GPU products (1 in 4,096 decode products, and at least one batch product per prompt) must match the emulation bit for bit. A mismatch voids F on that subject.
- **Quality:** no F speed is a campaign result before the full wikitext-2 gate (≤ +5 % at `-b 512` and `-ub 1`, about 31 to 34 laptop hours), run only if L passes.
- **Void:** charger in, power saving on, wrong APK hash: round void. A lost pin voids the run. Fewer than 2 complete quads: that subject is "not measured". Scored: the earliest valid report by `started`, per subject.

## 4. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| L, F / T | 1.15 / 1.04 / 1.03 (each -0.20 / +0.12) | 0.08 | 0.30 |
| M, misses per token | 0.2 (0 to 5) | 0.55 | |
| P, TTFT F / T | 0.70 (0.50 to 1.05) | 0.65 | |
| gate holds for at least 2 quads on all three | | 0.45 | |

Basis: R89's fit at no misses against T at the same CPU clock gives 1.21 / 1.04 / 1.01 at steady state (*estimated*). In a prompt the GPU's rows cost about 37 ms per token beside the CPU, against 87 ms per token for the whole CPU path today on Yi (*estimated* from *device* rates).

## 5. What each outcome leads to

- **L passes:** the full quality gate; then the shortlist head, one join per FFN and the column rule on GPU rows are priced on this base.
- **L between:** the per-kind counters decide between one share change and stopping; new lines either way.
- **L kills:** the width-1 lane is closed as the base for 12, and the lead says so to the owner.
- **P passes but L does not:** the lane may stay as a faster prompt, as a proposal of its own.

## 6. Build under test

To be filled when kit r57 exists.
