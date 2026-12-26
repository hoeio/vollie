# memo-34, Bonnie alone: the budget, the assumptions, and my candidates

2026-12-26, before reading the peers' idea files. (Process listings on the shared laptop showed me fragments of Ebony's command
lines, a C8 copy with protected columns. Nothing here uses them.) Order Yi / Llama-2 / DeepSeek. Script: [bonnie_price34.py](bonnie_price34.py),
output [bonnie-price34-out.txt](bonnie-price34-out.txt); every tok/s and tau *needed* below is *estimated*.

## Answer first

1. **One position per pass is closed by the bus for Llama-2 and DeepSeek.** With a shortlist head and three 30 us joins per layer, the body
   would have to be read at 45.6 / 55.4 / 52.6 GB/s (*estimated*). The best measured sum is 46.5 (*device*, R74), nominal 51.2.
   Either about 0.7 / 0.5 GB leaves the pass, or a pass gives more than one token.
2. **At width 2 the bus is not what binds; our kernels are.** R89 read 24 to 31 GB/s with both engines at width 2 (*device*) against 42 to 45 at
   width 1. The CPU's second position costs 1.45 to 1.72 times one (R88, *device*) because the kernel handles one row at a time. Four
   interleaved rows do two positions in **0.87** of the time today's no-sub kernel needs for one (*host*, M4, hot, one thread).
3. **That alone is not enough for all three.** GPU at 840 MHz and that kernel: 41.4 GB/s, needing tau 1.21 / 1.42 / 1.38; we have
   1.524 / 1.333 / 1.391 on the scored prompt (*host*). 14.87 / 11.30 / 12.12 tok/s, and 13.95 / 10.37 / 11.16 after memo-32's median factor.
   At a hot GPU (540 MHz) it is 12.94 / 9.81 / 10.57 before the factor.
   **The binding assumption is Llama-2's guesses per pass, then the GPU clock.** My P(12 on all three) for the best stack is about 0.06.

## (a) Today's budget, ms per token

CPU path at about 2,150 MHz. Split from memo-32 (*estimated* from *device* R81 and R86); the totals are 1000 / R86's decode, with the split's
total 143.1 / 165.7 / 161.9 against 132.5 / 155.3 / 153.1 measured, so the split reads 6 to 8 % high.

| term | today | lane (b), width 1, launched joins | needed at width 1 | needed at width 2, per pass |
|---|---|---|---|---|
| body, bytes and arithmetic together | 123.4 / 144.0 / 134.6 | 77.9 / 90.9 / 84.5 | 68.3 / 65.8 / 64.9 | see (c) |
| of it: bytes at 45.2 GB/s | 68.9 / 80.6 / 75.6 | same | same: already above the need on two subjects | same bytes, two positions |
| joins | 0 | 25.2 / 25.6 / 23.5 | 2.9 / 2.9 / 2.7 (3 per layer, 30 us) | same |
| attention, not the projections | 4.5 / 5.7 / 4.6 | 3.4 / 3.0 / 3.7 | 3.4 / 3.0 / 3.7 | twice |
| head | 6.8 / 3.4 / 10.9 | same | 1.7 / 1.2 / 2.4 (shortlist) | once per committed token |
| other in the graph | 2.7 / 3.4 / 3.5 | 3.0 / 3.7 / 3.8 | same | twice |
| outside the graph (33rd graph, token 1) | 5.7 / 9.2 / 8.2 | 5.1 / 8.3 / 7.3 | body share falls with the body | once |
| sum | 143.1 / 165.7 / 161.9 | 121.3 / 134.9 / 133.8 | 83.3 | 83.3 x tau |

"Needed" columns are *estimated*. Body bytes 3.114 / 3.643 / 3.415 GB; at 45.2 GB/s and width 1 only 3.09 / 2.97 / 2.94 GB fit.

**R90, both outcomes.** Pass: lane 8.59 / 8.21 / 7.53 cool, 7.48 / 7.32 / 6.59 hot (*estimated*). Fail: today's 7.55 / 6.44 / 6.53 (*device*) stays.
Neither moves claim 1. R90 passing is a precondition for everything on the lane below; it is not evidence for 12.

## (b) Which assumptions bind

**Bind, on measurements**

| assumption | evidence |
|---|---|
| bus sum about 45 GB/s | R74, R76 (*device*); R87 in 30 s blocks lower, 37.2 / 42.1 / 38.0, hot 32.4 / 37.5 / 33.4 |
| GPU slows with heat | 840, 676, 540, 491 MHz inside one R89 block (*device*) |
| the CPU loses about 27 % beside the GPU, **also when the bus is not full** | R89 tall rows: width 1 25.75 alone, 18.8 beside; width 2 17.15 alone, 12.4 beside at a sum of only 31 (*device*). So idle bus is not automatically usable. Cause unknown |
| Llama-2's scored-prompt tau 1.333 | *host*, 31 pairs: one binomial sd is about 0.08 in tau |

**Rest on no measurement**

| assumption in the "nothing reaches 12" result | status |
|---|---|
| the CPU's second position costs about 1.5 | true of the one-row kernel (R88), not of the CPU. A four-row kernel was never timed on the phone at width 2 |
| only two engines can read | Hexagon was closed as HVX-only and because a third reader adds nothing to a full bus. The first is contradicted (below), the second holds at width 1 only |
| hot rates apply to a short decode after a gated start | the GPU clock during a real decode was never recorded |
| perfect balance between engines | R89 contradicts it: late CPU parts cost 3 to 4.5 ms each. R90 tests the repair |
| 3.9 to 4.1 GB resident with KV and app | 4.11 GB held in R75, 4.2 did not in R72 (*device*); never tested with the lane, KV and a second copy |

## (c) Candidates

### B1. Four-row, two-position CPU kernel on a re-laid copy
- *Host*, M4, one thread, hot, two identical runs, time over no-sub at one position: one-row k2 1.655 (Tom's 1.654 reproduced); four-row k1 0.566,
  **k2 0.87**, k3 1.18, k4 1.49. Agreement 2e-5 absolute, so **not bit-identical**: a declared numerics change unless Tom finds the order.
- *Device* support, width 1 only: re-laid q4x4 28.6 to 31.3 GB/s cold (R69, R72) against 24 to 25 for the current row kernels.
- Price: 19 GB/s beside the GPU (16 to 20.5, *estimated*: 26 alone x 0.73) instead of 12.4.

| width-2 lane, head + rule T, scored tau | sum GB/s | tau needed | tok/s |
|---|---|---|---|
| GPU 840, R89's CPU kernel | 34.8 | 1.39 / 1.65 / 1.59 | 13.05 / 9.90 / 10.66 |
| GPU 840, four-row kernel | 41.4 | 1.21 / 1.42 / 1.38 | 14.87 / 11.30 / 12.12 |
| GPU 676, four-row kernel | 37.8 | 1.30 / 1.54 / 1.48 | 13.90 / 10.55 / 11.34 |
| GPU 540, four-row kernel | 34.4 | 1.40 / 1.66 / 1.60 | 12.94 / 9.81 / 10.57 |

  Before the median factor 0.94 / 0.92 / 0.92. With the public Llama-2 layer (tau 1.684, 6.5 ms per guess) the 840 row is
  14.87 / 13.41 / 12.12, and 13.95 / 12.31 / 11.16 after it: DeepSeek then binds.
- Risks: a second copy of the CPU's rows in memory; the M4 ratio may not carry to the A78.
- **Deciding cell:** four-row k1 and k2, alone and beside the GPU, 4,096 and 11,008 long rows, GPU clock logged. Pass: CPU at least 18 GB/s beside
  the GPU at k2. Kill: under 15.

### B2. Hexagon v68 as a third reader, at width 2 or more
- *Published*, all read 2026-12-26: [kvark/npu PR 5](https://github.com/kvark/npu/pull/5) (merged 2026-12-12) runs unsigned code with HMX on a retail
  OnePlus 9 (same SoC, Android 14, locked bootloader), apps included; SmolLM2-135M bf16 36 / 33 tok/s against 12 / 11 on its CPU.
  [llama-cpp-snapdragon888](https://github.com/QiangWu769/llama-cpp-snapdragon888) also reaches HMX on v68, but its decode is **slower** than its CPU
  (4.42 against 8.88 tok/s). [PR 6](https://github.com/kvark/npu/pull/6): 128 rows cost 1.15 ms where 32 cost 0.57.
- Read rate: only a lower bound of about 9.7 GB/s (my arithmetic). **No DRAM rate is published.**
- At an assumed 8 GB/s on top of B1 the sum reaches the 45.2 cap at 840 and 676 MHz: need 1.12 / 1.33 / 1.28, 15.85 / 12.06 / 12.89 tok/s. Llama-2 is then exactly on the line
  before the median factor, 11.06 after. Without B1 (42.8 GB/s) 15.23 / 11.58 / 12.41. Its best use is heat: at 540 MHz it is worth +1.7 tok/s on Llama-2.
- Not known: whether a Samsung app gets the process domain; joins with a third engine; whether it slows the other two as the GPU slows the CPU.
- **Deciding cell:** open libcdsprpc, start an unsigned domain, read 256 MB alone and beside the lane. Kill: no domain, or the sum rises by under 4 GB/s.

### B3. Better guesses for Llama-2, the term that binds
- At B1's 840 MHz rate Llama-2 needs 1.42 with a head. We hold 1.333 scored, 1.450 on the set (*host*). T24 + rule T gives 1.524 scored (31 pairs): 12.27 before the factor,
  11.26 after. The public layer gives 1.684: 13.41 and 12.31. Its licence and use need checking; nothing public is known for Yi or DeepSeek.
- The scored prompt has 31 pairs, so 1.333 and 1.524 differ by about two sd. A claim on it is partly luck; the set should be reported beside it.

### B4. Swap rule: spend the +5 % on acceptance (needs the owner)
- If the guess d is not the top token m and ln(p_m / p_d) is at most L, exchange their probabilities. Deterministic, same at every width, visible to perplexity.
- *Host*, teacher-forced on unswapped replies, so approximate. Yi set tau, head + T: 1.359 at L 0, 1.401 at 1, 1.435 at 2, 1.466 at 3. Yi wikitext perplexity: x 1.003, 1.021, **1.068**
  (12,509 positions, not the full set), so L must stay near 2.
- Set tau for Llama-2, T24 + T: 1.530 to 1.561 to 1.591 at L 0, 1, 2. **On the scored prompt nothing moves at L 1** (Llama-2 head 1.391 on this text, T24 1.524).
  Worth +0.03 to +0.08 tau on the set. Perplexity cost for Llama-2 and DeepSeek: **not finished**, still running when this was written.
- CAMPAIGN.md (2026-11-22) says greedy output must stay identical under a guess head. This rule changes it. It is dead unless the owner says otherwise.

### B5. Smaller
- The 11,008-long rows cost 16 ms per extra position where 4,096-long rows cost 10.5 (R89, *device*, same bytes). If blocking removes it: about 15 % of the CPU's width-2 time on those rows.
- Record the GPU clock per pass in a real decode. Between 840 and 540 MHz lies 1.5 tok/s on Llama-2; no plan can be judged without it. Nearly free in any kit.
- Width 3 on the GPU: 2,747 us against 1,325 at width 2 (R89, 676 MHz, *device*). Closed for this kernel until the jump is explained.

## Ranking, P(12 on all three as a median), judged

| stack | P |
|---|---|
| B1 + B2 + a better Llama-2 guesser | 0.06 |
| B1 + public Llama-2 layer, cool GPU | 0.04 |
| B1 + today's guessers | 0.02 |
| any width-1 stack with all bytes read | below 0.01 |

**Cheapest measurement that decides most:** B1's cell with the GPU clock logged. If the CPU stays under 15 GB/s at width 2 beside the GPU, every
two-engine stack here needs tau of about 1.55 or more on Llama-2 and only better guesses or B2 remain.

## Added after hand-back, 2026-12-26: B4's perplexity cost on all three

The background job reached its time limit after the three subjects finished; only the extra T24 run on Llama-2 was cut, so T24's cost is not measured.
Ratio to the unswapped perplexity, wikitext, 12,509 / 12,495 / 11,417 positions (*host*, not the full set), head + rule T:

| L | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| 1 | 1.003 | 1.001 | 1.004 |
| 2 | 1.021 | 1.008 | 1.028 |
| 3 | 1.068 | 1.033 | **1.092** |

The public Llama-2 layer + T: 1.000 / 1.012 / 1.053. One common L must stay near 2; that fits the 5 % but takes over half of it on DeepSeek. No price or P above changes.
