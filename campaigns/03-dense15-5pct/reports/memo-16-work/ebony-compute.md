# c3 memo-16 work (Ebony): arithmetic per weight on the plain Q4_0 path, and the clock cap

- **Date:** 2026-12-05. **Author:** ebony, `claude-fable-5-2`. Not committed. No verdict here.
  **Bonnie has not reviewed this file.** Her memo (`bonnie-compute.md`) did not exist when I finished (only her
  script `bonnie_caps16.py` was in the folder, not read), so §8 has no review of her prices.
- **Question (owner, 2026-12-05):** while the clock is capped, decode is compute-bound. What cuts arithmetic per weight
  on the plain Q4_0 decode path, or avoids or raises the cap from the runtime side?
- **Labels.** *device* (phone, quoted from R73b / R78 / R79), *host* (this laptop, Apple M4 Pro, one thread, relative
  only), *estimated* (arithmetic or an instruction count), *published* (a paper's number, read status in §9), judgement.
  Triples are Yi / Llama-2 / DeepSeek.
- **Measured by me this round (*host*):** one scratch bench, [ebony_nosub.c](ebony_nosub.c) (§2). Nothing else is
  measured. Nothing here is a phone number of mine.
- **Base:** choice A stock 6.24 / 4.67 / 4.75 tok/s (*device*, R73b). Prices use Bonnie's memo-15 token at the 1,555 MHz
  cap (185.6 / 212.8 / 214.3 ms, *device* R78) and her model `body = max(B, K) + 0.32 × min(B, K)` with
  K = 122.5 / 143.2 / 136.1 ms (compute) and B = 104.0 / 121.7 / 114.4 ms (bus), unchanged. Goal line 83.3 ms.

## 1. Answer first

1. **The question has a low ceiling, and it should be said first.** At the cap the compute term is only 18 % above the
   bus term. Removing **all** arithmetic from the body gives 7.5 / 6.6 / 6.4 tok/s at the cap (*estimated*, the model
   above) and 8.3 / 7.3 / 7.2 uncapped (Bonnie, memo-15). A compute cut and a higher cap are substitutes: both stop at
   the bus line (about 1,830 MHz, or compute × 0.85). **P(12 tok/s on all three) stays under 0.001** (judgement);
   nothing below changes it. What the question can buy is about +0.5 to +0.8 tok/s per subject.
2. **One new lever, bit-identical, no copy, choice A: a "no-sub" plain kernel (§2).** ggml's in-place Q4_0 × Q8_0 dot
   subtracts 8 from every nibble in every row. The same integers come out if the nibbles stay unsigned and the
   accumulator starts at −8 × (sum of the activations), which depends only on the input vector and is computed once
   per mat-vec. It is the `bsums` idea ggml already uses for its K-types, applied to Q4_0 × Q8_0, which lacks it.
   - *host*: output bit-identical on every row; time ÷ stock **0.87** (one row at a time), **0.74** (four rows at a time,
     still in place).
   - A78 count (*estimated*): 24 → 16 vector-pipe µops per two blocks, **0.67 to 0.73**.
   - Price at the cap (*estimated*): **−16 / −19 / −18 ms** at the host ratio 0.87, −23 / −27 / −26 ms at 0.74
     → about 5.9 to 6.1 / 5.2 to 5.4 / 5.1 to 5.3 tok/s against 5.39 / 4.70 / 4.67 at the same cap.
   - P(at least −8 ms on all three on the phone): **0.45** (judgement). The main risk is R79 itself: skipping 30 % of
     `gate` rows saved only 5 to 7 % of `gate` time, which a purely arithmetic-bound loop would not do (§2.4).
3. **The cap, from the runtime side (§3):** an app cannot set clocks. What it can change is the heat it makes. Two
   things are testable and nobody has measured them here: (a) the **thread set at thermal equilibrium** once the
   kernel is cheaper (drop the X1, or add the uncapped A55s), and (b) a **cool prefill** (fewer or smaller cores before
   the timed decode). (b) flatters a 32-token metric the same way prefix reuse does and needs the owner first.
4. **Closed again by this round's reading, no new test:** LUT kernels at 4 bits (Tom's U2 stands; the 2026 follow-up
   Vec-LUT is ternary and for batched work), GPU / DSP (owner closed the GPU lane 2026-11-26; Hexagon closed by
   arithmetic in memo-11 §3.7), upstream in-place Q4_0 work (none found), the frequency itself (no unprivileged API).

## 2. Lever N: the plain Q4_0 dot without the per-nibble subtract

### 2.1 What the phone runs today (*source*: `lab/llama.cpp-c3r43a/ggml/src/ggml-cpu/arch/arm/quants.c`, lines 534 to 575)

Choice A maps the file and does not repack, so each row goes through `ggml_vec_dot_q4_0_q8_0` (NEON, `nrc == 1`).
Per pair of 32-weight blocks, as NDK r28 compiles it for `-mcpu=cortex-a78`: 2 `AND`, 2 `ADD` (the −8 on the low
nibbles), 2 `MOVI #248` + 2 `USRA` (shift and −8 on the high nibbles), 2 `MOVI #0`, 4 `SDOT`, 2 `SCVTF`, 2 `FMLA`,
and on the scalar FP side 4 `FCVT` (both scales from fp16) and 2 `FMUL`; 9 loads; 38 instructions.
Tom should confirm that no campaign patch replaces this function on the decode path (I read the tree, not the build).

### 2.2 The change

For one input vector y (already quantised to Q8_0 once per mat-vec), per block b:

    c_b[j] = −8 × Σ (y_b.qs[4j .. 4j+3] + y_b.qs[16+4j .. 16+4j+3]),  j = 0..3     (int32 × 4)
    dy_b   = (float) y_b.d

Per row and block: `p = SDOT(SDOT(c_b, x & 0x0F, y_lo), x >> 4, y_hi)`, then the same `SCVTF` and multiply-add with
`(float) x.d × dy_b`. Each int32 lane equals stock's lane exactly (Σ (q − 8) y = Σ q y − 8 Σ y in integers; no
overflow: |lane| ≤ 8 × 127 × 15 + 8 × 8 × 128). The float operations and their order are unchanged. So the result is
**bit-identical by construction**; the table is 2.5 KB per 4,096 inputs and lives in the thread's scratch.
The "four rows" form loads y, c and dy once for four rows of the file (rows are one row-stride apart in the mapping);
no layout change, no copy.

- Arm: **choice A** (no derived copy of weights; the table is per-token scratch, like the Q8_0 input).
- Label: **bit-identical**, to be shown by per-chunk perplexity at `-ub 1`, `-ub 32`, `-b 512` (the batched path calls
  the same function once per position, so one table per position).
- Generic: any Q4_0 tensor of any model; nothing model-specific. The same fold exists for Q5_0 / Q8_0-weight types but
  the subjects' bodies are Q4_0.

### 2.3 What I measured (*host*, M4 Pro, one thread, quiet machine, min of 9 trials, three runs)

`clang -O3 -march=armv8.2-a+dotprod+fp16 ebony_nosub.c`; 4,096 columns; the program asserts `memcmp` equality of every
output row for all three kernels.

| rows (bytes) | stock ns/w | no-sub ÷ stock | no-sub, 4 rows ÷ stock |
|---|---|---|---|
| 448 (1.0 MB) | 0.0217 | 0.869 / 0.873 / 0.871 | 0.741 / 0.740 / 0.740 |
| 11,008 (25.4 MB) | 0.0217 | 0.819 / 0.865 | 0.742 / 0.740 |

- Stock plain here is 1.74 × Tom's packed 4x4 figure (0.0125 ns/w, memo-11 U2, contended), in line with the phone's
  one-thread 1.83 to 1.94 (*device*, R77).
- A78 count (*estimated*; `tools/c3_a78_pipes.py` on the NDK r28 assembly, plus the scalar `FCVT` / `FMUL` the tool
  files under "scalar" although they use the vector pipes): stock 24 µops per two blocks (22 if `MOVI #0` is free),
  no-sub 16, four-row form 15.5 to 19.5 per row pair (it adds register copies). Ratio **0.67 to 0.73**.
  Instructions per two blocks: 38 → 32 → about 25 (four-row), which matters on a 4-wide core.
- The M4 has four vector pipes and a wide front end, so the host ratio is the conservative one for the mechanism and
  the count is the optimistic one. R72's lesson holds: a count is a prior, not a price.

### 2.4 Price (*estimated*) and what kills it

k = compute per weight against stock plain, applied to K:

| k | ms per token at the cap | tok/s at the cap (stock 5.39 / 4.70 / 4.67) |
|---|---|---|
| 0.95 | −6.1 / −7.2 / −6.8 | 5.57 / 4.86 / 4.82 |
| **0.87** (*host*, one row) | **−15.9 / −18.6 / −17.7** | 5.89 / 5.15 / 5.09 |
| 0.80 | −20.4 / −23.8 / −23.5 | 6.05 / 5.29 / 5.24 |
| **0.74** (*host*, four rows) | **−22.8 / −26.5 / −26.1** | 6.14 / 5.37 / 5.31 |
| 0.70 (A78 count) | −24.3 / −28.4 / −27.8 | 6.20 / 5.42 / 5.36 |
| 0 (no arithmetic at all) | −51.8 / −60.4 / −58.3 | 7.47 / 6.56 / 6.41 |

- Below k ≈ 0.85 the body is on the bus side and each further point of k is worth 0.32 of what it was. That is why the
  rows flatten, and why this lever and a higher clock do not add.
- Uncapped (bus-bound) the lever is worth about a third of the above: −5 to −9 ms.
- On R73b's base (Yi decoded partly at 1,785): Yi about 6.6 to 6.9, Llama-2 5.1 to 5.3, DeepSeek 5.2 to 5.4 (*estimated*).
- **Kills / risks:**
  1. **R79's `gate` reading.** 70 % of the rows took 93.5 to 95.6 % of the time (*device*). If the plain loop at four
     threads were bound by arithmetic alone, it would have taken about 70 %. Either patch 0015's row list breaks the
     prefetch streams (each kept row then starts cold), or the four-thread plain path is closer to the bus than the
     0.32 model says. In the second case k buys little. R77 / R78 point the same way: plain ÷ packed is 1.83 to 1.94 on
     one thread and 1.30 at four. I cannot separate the two on the host.
  2. The X1 (four vector pipes) gains less than the A78s.
  3. Identity depends on the build fusing the multiply-add the same way in both forms; it must be checked on the
     kit's build, not assumed from my scratch build.
- **Kill line I propose (the lead writes the real one):** decode arm, ABBA quads as in R79, no-sub ÷ stock median
  under 1.04 on two subjects → closed.
- P(bit-identical on all three at all three batch settings) 0.9. P(≥ −8 ms on all three, *device*) 0.45.
  P(≥ −16 ms on all three) 0.25.

### 2.5 Why this was not found before

memo-13 and memo-15 priced the plain path as a fixed 1.30 packed units and looked for ways around it (Y1b, K1, row
skips). Upstream has no reason to tune it: its fast path is the repack (the offset is folded at pack time there), and
its 2025-2026 ARM work is all on repacked types (§9). Choice A is the unusual constraint.

### 2.6 Things next to it that I priced and do not propose

| idea | why not |
|---|---|
| Drop the `AND` as well (signed-byte or `USDOT` forms) | the A78 has no i8mm; every variant I wrote needs a third `SDOT` or a per-row byte sum that only a weight-side table (a copy, about 1/9 of the body) could supply |
| Vectorise the per-block scale multiply across rows | the fp16 scales sit 18 bytes apart inside each row; gathering them costs more than the four scalar ops saved |
| Integer accumulation across blocks, one float step per row | each block has its own scale; exact only with a re-encode. A declared-numerics variant (one activation scale per vector) saves two scalar µops of sixteen: not worth budget |
| The same fold on the Q6_K head | ggml's K-type kernels already use `bsums` for this |
| LUT / TBL at 4 bits | Tom's U2 (memo-11): slower than `SDOT` at 3 bits and above. Unchanged by §9 |

## 3. The cap

### 3.1 What is known (*device*, quoted)

- From an uncapped start the first step comes after a median 8 s of four-thread load, then one step per 10 s
  (2,150 → 1,785 → 1,555); no 60 s rest lifted it; prefill is 23 to 33 s, so every decode on record began at 1,785 or
  lower (Bonnie, memo-15). The A55s stayed at 1,804 MHz throughout.
- So the claim-shaped decode (about 6 s) runs at whatever state the prefill left, and a long reply would reach the
  same state by itself within about 30 s.

### 3.2 What an app can and cannot do (general knowledge plus one documentation read; **not checked on this phone's One UI build**)

- It cannot write `scaling_max_freq` or a cooling-device state (root or system only). ADPF's `getThermalHeadroom` is a
  read-out (the kit already records it); a performance-hint session steers the governor's target, not the thermal
  limit. Android's sustained-performance window flag exists since API 24 but few vendors implement it; one boolean
  (`PowerManager.isSustainedPerformanceModeSupported()`) tells. Declaring the app a game hands it to Samsung's game
  service, which is known for lowering limits, not raising them. **No runtime call raises the cap.** (judgement 0.95)
- What is left is physics: the limit follows heat, so tokens per second at equilibrium = sustainable power ÷ joules per
  token. A runtime can lower joules per token.

### 3.3 Lever H: the thread set at equilibrium (bit-identical, choice A)

- *Published* (MNN-AECS, arXiv 2506.19884, read through the fetch tool): choosing decode cores for energy, with speed
  held within 8 %, picks **two mid cores and drops the prime core** on three of four Android phones tested and cuts
  energy per token by about 20 % at equal speed; the stated reason is that decode is bus-bound. It cooled the phones
  before each run and did not measure throttling. No chosen set includes little cores.
- Here the plain path at the cap is compute-bound **today**, so four threads are right today. After lever N it sits at
  or under the bus line, and then a thread is partly wasted heat. Three candidates, none measured on this phone for a
  dense model:
  - **4-6 only (drop the X1):** the X1 draws the most power per unit of work. If the cap then settles one step higher
    (1,785), the model gives the same or a better token than four threads at 1,555 (*estimated*: three A78s at 1,785
    are 0.86 of four cores at 1,555 in compute, so this pays only together with lever N).
  - **4-7 plus two or four A55s (Bonnie's Y2):** the A55s are not capped. By count an A55 at 1,804 MHz does roughly
    0.4 to 0.6 of a capped A78 on this loop (two vector pipes, but a 2-wide in-order core; judgement, no measurement).
    ggml's mat-mul takes rows from a shared counter, so a slow thread does not hold the others. Why this is not R18
    again: R18 was a sparse model on a bus-bound path with three threads; here the big cores are capped and
    compute-bound. Why it may still lose: the extra heat can cost a cap step, and after lever N the bus is the limit.
  - **Spin time:** about 15 to 20 ms of each token is single-threaded (attention, graph, sampler, Dart; *device* R78)
    while three workers poll. If the pool's polling is on, that is 3 cores × 10 % of the token at full power for no
    work. Worth reading the pool's poll setting before pricing; I did not.
- Price: 0 to about −10 ms (*estimated*, judgement); P(any thread set beats 4-7 by 3 % on two subjects, with lever N
  on) 0.25. It is one decode-kit cell, not a build.

### 3.4 Lever C: a cool prefill (bit-identical; **owner decision first**)

- The decode's clock is set by the prefill's heat. A prefill on fewer big cores, or on the A55s, or paced, spreads the
  same joules over more seconds and may leave the A78s under their first step. TTFT gets longer by the same factor
  (four A55s: roughly 3 × , *estimated*).
- Price if the decode then runs at 1,785 or above: Bonnie's clock table, +0.6 to +1.2 tok/s. P(a 2-thread or A55
  prefill leaves 6 of 10 decodes at 1,785 or above) 0.3 (judgement; the limit's sensor and thresholds are unknown).
- **It flatters the metric exactly as prefix reuse does:** the claim counts 32 decode tokens and not the wait before
  them, and a reply longer than about 30 s reaches the capped state anyway. I list it because the question asks; I
  would not put it in a claim without the owner's written agreement, and I would report TTFT beside it.

## 4. Scout: what 2025-2026 work says (details and read status in §9)

| area | finding | effect here |
|---|---|---|
| llama.cpp ARM kernels | recent work is on repacked K-types with dotprod (PR #17494 Q4_K, #19360 Q6_K) and KleidiAI / SME2; nothing found that speeds the in-place Q4_0 row dot (search summary only) | lever N is not upstream; nothing to adopt |
| LUT mat-vec | Vec-LUT (arXiv 2512.06443, MobiSys 2026): ternary only, gains in prefill and batched decode; says scalar LUT is the choice for single-token decode; its own Graviton run has llama.cpp Q4_0 beating it on one model | U2's verdict stands |
| core selection | MNN-AECS (§3.3). "LLMs in your pockets" (arXiv 2410.03613 v5): little cores help prefill by about 10 % on a Snapdragon 8+ Gen 1 and do nothing for decode (4.11 tok/s flat, CPU path); on a Snapdragon 8 Gen 3 the big-core clocks fall to about half within 99 rounds | supports "decode is bus-bound uncapped"; no data for a capped, compute-bound decode |
| thermal control | EnerInfer (arXiv 2606.23001, abstract only): its knobs are NPU and DDR frequency, i.e. privileged. arXiv 2603.23640 (read in memo-12 r16): plateau, not peak, is the sustainable number | no app-level knob found |
| MNN, mllm, ExecuTorch, PowerInfer-2 | not re-read this round; memo-03 and memo-11 covered them (NPU or repacked int8 / 4-bit paths) | none |
| GPU / DSP | GPU lane ended by the owner (2026-11-26, after R76); Hexagon closed in memo-11 §3.7 | not proposed |

## 5. P(12 tok/s on all three)

**Under 0.001** (judgement), unchanged. Best stack from this memo at the cap, if everything lands at its centre: lever N
(k 0.80) plus one cap step from H or C: about 6.5 / 5.7 / 5.7 tok/s (*estimated*). The body's bus term alone
(104 / 122 / 114 ms) is above the 83.3 ms goal line; no compute or clock lever touches it.

## 6. Test list (for Tom, through the lead)

| id | test | where, cost | closes when |
|---|---|---|---|
| E-T33 | **Lever N identity.** Put the no-sub form behind an env switch on the plain Q4_0 path (one row and four rows); per-chunk perplexity identical to the freeze build at `-ub 1`, `-ub 32`, `-b 512`, three subjects, 40 chunks; greedy tokens identical on the official prompts | host, about half a day; scratch code in `ebony_nosub.c` | any chunk differs → not bit-identical → closed (it would not be worth budget) |
| E-T34 | **Lever N host ratio in the real loop.** `llama-bench`-style decode on the host, one and four threads, switch on and off, three subjects; plus the A78 instruction count of the kit's own build (confirm §2.1's function is what choice A calls) | host, with E-T33 | host decode ratio above 0.95 at one thread → closed before any device cell |
| E-T35 | **Why 70 % of rows cost 94 % (R79).** Host: plain loop over all rows, over a contiguous 70 %, and over R77's real 70 % row list, cold (ring of copies), one and four threads | host, two hours; the masks exist (`memo-13-work/r38_mkmask.py`) | the scattered list costs about the same per row as the contiguous one on the host → the cause is phone-side (bus), and lever N's P falls to about 0.25 |
| E-T36 | **Lever N on the phone.** Decode arms stock / N in ABBA quads as R79 did for R1, inside ggml's pool (not the probe's threads; R79's lesson) | device, one kit, about 65 min; needs a pre-registration and the owner | N ÷ stock median under 1.04 on two subjects → closed |
| E-T37 | **Thread set at the cap.** In the same kit: arms 4-7, 4-6, 4-7 + 0-1, 4-7 + 0-3, with N on; record cap, tok/s, per-thread rates | device, same session as E-T36 | no set beats 4-7 by 3 % on two subjects → lever H closed |
| E-T38 | Read-outs only, in the same kit: `isSustainedPerformanceModeSupported()`, the pool's poll setting, which thermal zone moves when the cap steps | device, no extra time | instrument |

Order: E-T33 and E-T34 first (they decide whether a kit is built at all), E-T35 beside them. E-T36 to E-T38 are one kit.

## 7. Try list (env-gated, off by default, model-generic, measured on at least two subjects)

| id | lever | after | label | arm | price at the cap, ms per token (*estimated*) | P |
|---|---|---|---|---|---|---|
| N | no-sub plain Q4_0 dot, four-row form | E-T33, E-T34 | **bit-identical** | A | −16 to −27 (k 0.87 to 0.74); 0 bytes | 0.45 for ≥ −8 on all three |
| H | decode thread set chosen at load by a 0.2 s self-timing under the current cap | E-T37 | bit-identical | A | 0 to −10 | 0.25 |
| C | cool prefill (thread set or pacing for the prefill only) | owner decision; then a decode-kit cell | bit-identical | A | −15 to −35 if the decode starts at 1,785 or above; TTFT about × 2 to × 3 | 0.3; flatters a 32-token metric |

Nothing here spends perplexity budget. Nothing here needs A′.

## 8. Review of Bonnie's prices

Not possible: `bonnie-compute.md` was not in the folder when this file was finished. Points I would check in it,
from her memo-15 model that I reuse here:
1. The coupling 0.32 is one subject and two clock states; every price in §2.4 below k 0.85 leans on it.
2. R79's `gate` reading (§2.4, risk 1) is evidence against "75 % compute" at four threads that neither of us has
   explained. If her memo prices any compute lever at its full count, the same haircut applies.
3. Y2's 15 % (A55 helpers) was judgement; by count it could be 40 to 60 % of an A78 each, but only until the bus line.

## 9. Sources (read 2026-12-05)

- Repository: `lab/llama.cpp-c3r43a/ggml/src/ggml-cpu/arch/arm/quants.c` (the kernel), `ops.cpp` (chunking, read in part);
  `tools/c3_a78_pipes.py`; memo-11 (`tom-u2.md`, `memo-11-bytes.md`, `memo-11-exotic.md`); memo-15 and
  `memo-15-work/bonnie-rebase.md`; `R73-result.md` §7; `R79-result.md`; `docs/negative-results.md`; CAMPAIGN.md.
- llama.cpp PRs #17494 (2025-11), #19360, #21559: **search summary only**, not opened:
  <https://github.com/ggml-org/llama.cpp/pull/17494>
- Vec-LUT, arXiv 2512.06443v2 (2026-04-14), fetched, first 100,000 characters: <https://arxiv.org/html/2512.06443v2>
- MNN-AECS, arXiv 2506.19884v1 (2025-06), fetched: <https://arxiv.org/html/2506.19884v1>
- "Understanding LLMs in Your Pockets", arXiv 2410.03613v5, fetched, first 100,000 characters: <https://arxiv.org/html/2410.03613v5>
- EnerInfer, arXiv 2606.23001 (2026-06): **abstract only**: <https://arxiv.org/abs/2606.23001>
- HybridInfer, arXiv 2609.30270: **search summary only**; tier routing to edge and cloud, outside the rules: <https://arxiv.org/pdf/2609.30270>
- Android ADPF thermal API page: **search summary only**: <https://developer.android.com/games/optimize/adpf/thermal>
- "LLM Inference at the Edge … Under Sustained Load", arXiv 2603.23640 (read in memo-12 r16, not re-read).

## 10. Next questions (ranked; input to the lead, not a queue)

1. Is lever N bit-identical in the kit's build and does it move a real host decode (E-T33, E-T34)? One day, decides a kit.
2. Why did 70 % of `gate` rows cost 94 % on the phone (E-T35)? It decides whether "compute-bound at the cap" is true
   at four threads, and with it every compute price in this round, Bonnie's included.
3. Which thread set is fastest at the cap once the kernel is cheaper (E-T37)?
4. Does the owner want a cool prefill (lever C) or prefix reuse in a claim at all, given both flatter a 32-token metric?
5. After N, the token is bus-bound at every clock. Is there any route to fewer bytes per token under choice A that
   memo-11 to memo-15 did not close? I found none this round.

## 11. Not done, limits

- No device run. The host bench is one thread on an M4; no four-thread or cold-ring run; the A78 figure is a count.
- I did not build lever N into ggml or run perplexity; identity is shown on random blocks only (with the extreme
  activation values −128 and 127 included).
- I did not read the campaign's patched `ops.cpp` path for choice A end to end, nor the pool's poll setting.
- §3.2 is general Android knowledge; no statement there was verified on this phone.
- KleidiAI's pack-time offset fold is recalled, not re-read.
- No review of Bonnie (§8).
