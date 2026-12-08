# c3 memo-19 work (Ebony): inventions on top of the whole-SoC lane + width-2 base

- **Date / author:** 2026-12-08, ebony (`claude-fable-5-2`). Not committed. No verdict here. Nothing ran on the phone; nothing was built.
- **Owner, 2026-12-08:** the whole SoC (CPU + GPU) and two-token verification are the base; on top of it, entirely new methods.
  Base = memo-18 paradigm 1 (band 8.6 to 11.3 / 8.1 to 10.5 / 8.0 to 10.4 tok/s, *estimated*). Goal 12 on each = 83.3 ms per metric token.
- **Labels:** *device* (phone values quoted from R74, R75, R76, R80, R81 and memo-16), *host*, *published* (another group's number, with
  how much of it I read, §8), *estimated* (arithmetic). **Every tok/s, every ms saving and every probability below is *estimated* or
  judgement.** Triples are Yi / Llama-2 / DeepSeek.
- **Script:** [ebony_inv19.py](ebony_inv19.py) (`python3 -I -B`). Part A prices in memo-18's form (it asserts memo-18's three band rows);
  part C applies deltas to Bonnie's centre budget table ([bonnie-base.md](bonnie-base.md) §2 as she corrected it at 22:49, her values
  typed in; it asserts her metric line). Bonnie's time-resolved model ([bonnie_base19.py](bonnie_base19.py)) is the better base; she prices my N1 to N6 in it
  (`bonnie_inv19.py`). Where the two differ, hers stands.
- Numbers N1 to N6 keep the labels Bonnie's script already uses. N7 and N8 were added after she read the first list.

## 1. Answer first

1. **Five mechanisms survive their own arithmetic; one more is a re-price; twenty ideas are discarded in one line each (§5).**
   None is a route to 12 alone. Stacked on Bonnie's centre, from a decode that runs before the cap, the paper price is
   **12.1 / 11.2 / 11.0**, and **14.1 / 12.7 / 12.4** with the persistent kernel F as well (a known design, unbuilt; §4).
   My P(12 on all three in a claim round) stays small: **0.01 to 0.02** (five unbuilt things must hold at once). P(at least 10 on
   all three): about 0.12.
2. **The base has four weak points that are not kernels' arithmetic.** In Bonnie's centre, cool pass (125 / 134 / 140 ms):
   the clock state the decode starts in (20 to 25 ms per token), the GPU's second position (17 to 19 ms per token if it is a second
   launch), CPU-only work during which the GPU and the bus are idle (head, attention, small ops, guess: 27 / 24 / 37 ms of the
   pass) and joins (22 to 24 ms of the pass). The inventions attack the first three; I have nothing new on joins.
3. **Ranked (§6):** N2 one thermal window, N1 shared-unpack two-position GPU kernel, N7 head in the GPU's shadow, N3 two-precision
   lane, N4 serial phase once per pass.
4. **Two of my own first ideas failed their arithmetic and are recorded as such:** N6 (Hexagon as a third reader: the joins eat
   the bus it adds) and position packing in one multiply (exact, but 8 multiplies per word against 2 integer dot products).

## 2. What the base is short of (my reading; Bonnie's table is the reference)

    tokens per second = tokens per pass x sweeps per second;  a sweep needs bus (45 GB/s sum) and arithmetic for every position

| resource (GB/s of Q4_0 rows, one position) | value | label |
|---|---|---|
| bus sum through kernels | 41.3 (R74, warm), 45.2 (R76 cool arms), 46.5 raw | *device* / *estimated* from *device* |
| CPU arithmetic at the 1,555 cap; at the 2,150 state; uncapped | 30.6 to 31.5; 43.5 to 44.7; 49.7 to 51.1 | *estimated* (memo-18 fit KQ) |
| CPU arithmetic that two positions need at its bus share (22 x 1.625) | 35.8 | *estimated* |
| GPU arithmetic, one column | 28 to 30 | *estimated* from *device* (R74, R76) |
| GPU, second column as built (`_mc3`) | fixed step 2.3 x, then 0.61 per column | *device* (R75), cause in the kernel (*host*, tom-mc3-check) |

- At the cap the CPU cannot carry two positions at its bus share (31 against 35.8); from the 1,785 state up it can (36.5 to 37.6).
  **So the decode does not need "uncapped"; it needs "not yet at the 1,555 step".**
- The GPU's arithmetic equals its bus share. A second position by a second launch reads the shard twice (Bonnie's correction of
  memo-18's low band; I agree and my part A's "base low, uncapped" row has the same flaw and is marked).
- Tokens per pass 1.33 / 1.45 / 1.39 (*host*; DeepSeek *estimated*). +0.10 of acceptance is worth 6 to 7 ms per token (Bonnie).

## 3. Inventions

Each: mechanism; constraint removed; exact or numerics; composition; price; risk; cheapest falsifying test.

### N1. Shared-unpack two-position kernel for the Adreno, integer form (attacks: GPU second column)

- **Mechanism.** One read of the GPU's rows serves both positions. Two forms:
  - **N1a, float, dequantise once** (Tom's open note in tom-mc3-check §5): per weight mask, shift, − 8, × scale once; then one
    multiply-add per position. `_mc3` redoes the dequantisation per column (that is its 0.61).
  - **N1b, integer, exact.** Per 32-bit word (8 nibbles): `lo = w & 0x0F0F0F0F`, `hi = (w >> 4) & 0x0F0F0F0F` (3 operations,
    shared by the positions), then two 4 x 8-bit integer dot products per position against the CPU's own q8_0 activation bytes
    (`cl_qcom_dot_product8` is on this phone, *device*, R72; signed x unsigned, which is exactly the no-sub bias form
    Σ q·y − 8 Σ y with q unsigned). Block sums are int32; the float step (convert, × d_w·d_y, accumulate) runs once per block
    and position, as on the CPU. The activations are quantised once on the CPU and handed over (4,096 or 11,008 bytes).
- **Count (*estimated*).** Per 32-weight block: 12 unpack + 8 dot + about 4 float for one position; + 12 for the second.
  **Second column 0.50 of the first by count (N1b); 0.2 to 0.4 (N1a).** Priced at 0.45, band 0.35 to 0.60. Bonnie's centre
  assumes a two-column kernel at 20.15 GB/s, which needs ≤ 0.49: **N1 is the design under her centre, and by count N1b sits on
  her line, not inside it.**
- **Constraint removed.** The low band's largest term: +16.5 / +19.6 / +18.9 ms per metric token (Bonnie, centre, cool).
- **Exact or numerics.** N1a: the lane's half-precision numerics, as the base. N1b: the dot is integer-exact and equal to the
  CPU's; the lane is bit-identical to the CPU path only if the float step reproduces patch 0017's order on the Adreno
  (no fused multiply-add). If it does not, it is a float-reorder change of the Y1c size (±0.02 % PPL, *host*, memo-05). The
  budget gain over the base is small either way: the half-precision lane measured −0.085 % / +0.017 % (*host*, tom-numerics).
- **Composition.** It is the base's GPU kernel. With k columns it is also the GPU half of a batched prefill (N2).
- **Price (*estimated*).** Part A, memo-18 form, cap: base low 8.59 / 8.10 / 7.99 → 10.27 / 9.60 / 9.50 at 0.45 (9.93 / 9.30 / 9.20
  at 0.60; 10.52 / 9.83 / 9.73 at 0.35). In Bonnie's model: low → centre on that term (her script, N1 rows).
- **Prior art.** BitLLM (arXiv 2611.00547, ASPLOS '27; HTML read to 100,000 characters): integer-native W4A8 decode on Adreno
  740 / 750 and Mali with `dot8_acc` / `udot8_acc`, unpack "about one shift and two masks per word", conversion at tile ends;
  1.59 × over llama.cpp at W4A8 on 1B to 2B models; **batch 1 only, no Adreno 6xx.** HiKonv (arXiv 2112.13972, search summary)
  for packing low-bit products into one multiplier. My own r16 note priced a `dot8` two-column kernel at +0.1 to +0.2 tok/s when
  the second column was believed to cost 1.25; after R75 (3.3 ×, two launches 2.0 ×) it is the base's deciding term. That is
  why it is reopened.
- **Risk.** `dot8` speed on the 660 is unknown; BitLLM's own motivation table has INT8 slower than FP16 on an Adreno 750 before
  its fixes. The `_mc3` step (2.3 ×) was a resource effect (local memory, registers); a new kernel can hit the same wall.
  P(second column ≤ 0.5 on the 660): 0.3.
- **Test.** Host (PoCL, Tom's `tom_mc3t.cpp` harness): N1a and N1b (dot8 emulated by four byte products) bit-equal per column to
  the one-column kernel (N1a) and to `vec_dot_q4_0_q8_0`'s sums with 0017's float step (N1b); operations per extra column.
  Device, one cell, no model (replaces memo-18 D2): one and two columns, alone and beside four CPU threads, with
  `CL_KERNEL_LOCAL_MEM_SIZE` and `PRIVATE_MEM_SIZE` printed. **Kill: two columns above 1.5 × one.**

### N2. One thermal window: prefill and decode both before the 1,555 step (attacks: heat)

- **Mechanism.** Today's prefill has no batch kernel: 5.6 to 8.6 tok/s, 18 to 33 s of four-core load (*device*, memo-16), and it
  alone takes the clock to 1,555 before the first decoded token. A batched prefill (the same k-position kernels the base needs
  for width 2, at k = 16 per tile: CPU 5 of 8 vector operations per extra position, GPU N1) does the same work in
  **6.1 / 8.5 / 6.7 s on the CPU alone, 3.4 / 4.8 / 3.8 s on both engines** (*estimated*, arithmetic only; I would plan with
  5 to 9 s). The decode (2.9 to 3.2 s at the centre) then ends 8 to 12 s after the run began.
- **Why that is inside the window (*device*).** From a released start the first step (2,150) comes after 2 to 22 s of four-thread
  CPU load (median 8.5 s, memo-16), then one step per 10 s; under lane load R76 saw 2,150 at 14.0 s, 1,785 at 24.0 s, 1,420 at
  34.0 s. §2: two positions fit the CPU's arithmetic down to the 1,785 state. So the window that matters ends at the 1,555 step,
  about 22 to 34 s after the load starts, and the run needs 8 to 12 s.
- **Constraint removed.** The largest single term of the base: 21.9 / 19.9 / 24.6 ms per metric token (Bonnie: 1,555 start against
  cool). It also removes the first-second ramp from the decode (2.2 ms per token: the prefill absorbs it).
- **Exact or numerics.** Nothing new: each position keeps stock's accumulation order on the CPU (memo-16 C2); the GPU rows carry
  the lane's label.
- **Composition.** It is not a protocol change: no prefix reuse, no rest before the decode, no slowed prefill (memo-16's C5,
  rightly rejected). TTFT falls from 18 to 33 s to 5 to 9 s. It makes memo-18's owner question 3 unnecessary.
- **Price (*estimated*).** Bonnie's cap → cool rows, steady state: centre 8.16 / 8.07 / 7.35 → 9.93 / 9.63 / 8.97; top 11.35 / 10.52 / 10.47 →
  14.13 / 12.99 / 12.81. Part A agrees in direction (N1 at the cap 10.96 / 10.15 / 10.07; at the 2,150 state 12.25 / 11.30 / 11.11).
- **Prior art.** Computational sprinting (Raghavan et al., HPCA 2012, search summary): run above the sustainable power for a
  bounded time on thermal capacitance. Prefill and decode on different engines: llm.npu, HeteroLLM. I found no paper that sizes
  an LLM prefill to a measured cap window (two searches, 2026-12-08).
- **Risk.** (a) R76's heat pass ran a bus-bound packed kernel; a batched prefill is arithmetic-bound on four cores and draws more
  power, so the steps may come sooner than 14 s (the CPU-only median is 8.5 s; one run stepped at 2 s). (b) A claim session is
  ten runs; rests of 60 s released the cap in 25 of 102 cases after 23 to 40 s loads (*device*); nobody knows the share after
  10 s loads. (c) Llama-2's prompt is 186 tokens; it is the subject on the edge. P(decode tokens at 1,785 or above in 9 of 10
  runs, all three): 0.5.
- **Test.** No cost: Bonnie's `bonnie_caps16.py` on the committed R73b / R79 JSONs: clock state 10, 12 and 15 s after load start
  in every run that started released. Host: memo-18's T1 at k = 16 (identity per position, time per position ≤ 0.70 of k = 1).
  Device: memo-18's D1 plus one block: 8 s of four-thread arithmetic-bound load, then the split cell for 4 s. **Kill: 1,555
  before second 12 in more than 2 of 10.**

### N7. The head in the GPU's shadow (attacks: idle engine time; the head)

- **Mechanism.** After the last layer the base waits for the exact output head on the CPU (12.9 / 6.4 / 20.7 ms for two
  positions, cool; 19.6 / 9.7 / 31.3 at the cap) while the GPU and the bus are idle; and in every layer the GPU is idle again
  while the CPU does attention and the small operations (14.2 / 17.5 / 15.9 ms per pass, cool). Swap them:
  1. A **sketch head** gives the argmax in about 1 to 2 ms: the head's rows rotated (PCA of the rows) and cut to 256 int8
     dimensions (16 / 8 / 26 MB, a sidecar derived from the served file), then the top 16 rescored on the real Q6_K rows.
  2. The next pass **starts at once** on the sketch's token.
  3. The **exact head** of the finished pass runs on the GPU in chunks inside the idle slots of the next pass (upstream has Q6_K
     Adreno kernels, *source*, unrun on the 660). It reads 0.2 / 0.1 / 0.3 GB while nothing else is reading.
  4. If the exact argmax differs from the sketch's, the pass that started on it is thrown away and redone. Tokens are handed to
     the app only after the exact head, so the text is identical; the stream lags by one pass (about 0.1 s).
- **Constraint removed.** The head leaves the critical path, and its bytes leave the contended bus. The chunks also keep the
  GPU busy through attention, so the launch after it is warm (see § review, point 2).
- **Exact or numerics.** Greedy output identical by construction (every token is confirmed by the full head). The GPU head's
  own arithmetic carries the lane's label unless it is done in the N1b integer form.
- **Composition.** Needs the lane (an idle second engine); better with width 2 (the head is dearer there). Supersedes Bonnie's
  B2 (lazy second head), B3 (H1) and B4 (head at the lane's rate) where it holds; B3 can still shorten the GPU's chunks.
- **Price (*estimated*, part C on Bonnie's centre; Q6_K GPU rate 27 GB/s assumed, second column 0.45, sketch 2 ms, 0.5 % of
  passes redone).** Cool: 100.7 / 103.9 / 111.5 → 92.6 / 100.9 / 100.4 ms (9.93 / 9.63 / 8.97 → **10.80 / 9.91 / 9.96**);
  if the chunks are placed at the end of each idle slot, the launch after attention is warm as well: 88.4 / 97.1 / 96.7 ms
  (**11.31 / 10.30 / 10.34**). Cap: 122.6 / 123.8 / 136.1 → 110.1 / 119.1 / 115.9 (8.16 / 8.07 / 7.35 → 9.08 / 8.39 / 8.63;
  9.44 / 8.67 / 8.91 with warm launches). DeepSeek's head does not fit the idle time (18.5 ms needed, 13.7 available); the
  rest is charged at the lane's rate. At a GPU rate of 20 GB/s: cool 10.62 / 9.91 / 9.69. Bonnie's model gives the same
  deltas (−8.2 / −3.1 / −11.0 cool) and −2.4 / −1.5 / −2.7 at 15 GB/s with 2 % of passes redone: the Q6_K rate decides.
- **Prior art.** None found for an optimistic argmax with a deferred exact head on a second engine. Related: llama.cpp PR
  #26477 (quantised lm_head GEMV on Adreno, Bonnie's source), exact shortlist heads (our H1).
- **Risk.** The sketch's agreement with the exact argmax (needs ≥ 0.98; unknown); the Q6_K kernel's rate on the 660; chunking
  the head into 0.2 ms pieces without delaying the lane's own launch; the app's streaming contract. P 0.35.
- **Test.** Host, added to memo-18's T4 re-dump: sketch argmax against the exact argmax on the prompt set and the official
  prompt, three subjects, ranks 128 / 256 / 512, int8; one-thread time. **Kill: agreement under 0.98 at rank 256 on any subject.**

### N3. Two-precision lane (attacks: bytes, on the engine where a re-encode has no kernel penalty)

- **Mechanism.** The GPU's shard is a derived copy in GPU buffers in any case. Store it at 3 bits per weight (10 weights per
  32-bit word, blocks of 40 with one fp16 scale: 3.6 bpw, × 0.80; or 32-weight blocks: 3.5 bpw, × 0.78), and choose the GPU's
  rows by measured sensitivity (a calibration-derived table, the sidecar class the owner defined on 2026-11-19). The CPU keeps
  the frozen Q4_0 rows. In the float kernel a 3-bit field costs the same shift and mask as a 4-bit one.
- **Why it is not the closed re-encode.** U2 closed runtime re-encoding on the **CPU's** table-kernel cost (3-bit at 1.21 to
  1.34, *host*). The GPU kernel has no such penalty, the copy already exists, and only about 43 % of the rows change.
- **Constraint removed.** The GPU's two-column kernel is arithmetic-bound at about 20 GB/s of rows, so its bus draw falls from
  20.2 to 15.7 GB/s and the cool CPU (arithmetic to spare) takes the difference: row rate 42.2 → 46.6 (*estimated*).
- **Exact or numerics.** **Numerics change, one budget, both batch settings.** *Published* ladder (memo-11 bytes §4): a whole
  Llama-2 at 3.44 bpw is +2.2 % (imatrix) to +5.3 % (uniform) over Q4_0. My guess for 43 % of the rows, ranked, re-encoded from
  Q4_0: +1.5 to +3.5 %. Not measured.
- **Composition.** Only with a cool CPU (N2): at the cap the CPU cannot use the freed bus and the gain is 0 (part A and C).
  Compatible with N1a, not with N1b's byte lanes.
- **Price (*estimated*).** −4.6 / −5.0 / −4.9 ms per metric token at the centre, cool (about +0.6 tok/s; Bonnie's model:
  −3.8 / −4.0 / −4.0); 0 at the cap at the centre.
- **Risk.** PPL; the bus sum staying constant when the GPU draws less (Bonnie's limit, no arm tested it at two positions);
  3-bit blocks of 40 need their own identity check. P 0.3.
- **Test.** Host: Tom's lane-numerics knob (patch 0006) extended to re-encode the chosen rows; 40 chunks at `-b 512` and
  `-ub 1`, three subjects, ranked rows against the first rows. **Kill: above same-build stock × 1.035 on any subject** (UD's line).

### N4. The serial phase once per pass (attacks: idle engine time)

- **Mechanism.** Attention and the small operations are charged k times (7.9 / 10.0 / 8.1 + 4.7 / 5.9 / 6.2 ms per two-position
  pass, cool) while both readers wait. Run position 2's share beside position 1's: its attention on the GPU (upstream has a
  q8_0 flash-attention kernel, *source*, unrun here) or on the A55s, its small operations on the A55s.
- **Exact or numerics.** Exact on the CPU cores; the lane's label on the GPU.
- **Price (*estimated*).** With Bonnie's reading (second position's attention × 0.7, other × 0.3): −1.1 / −2.5 / −1.0 ms per
  metric token on top of N7 (part C); −2.4 / −2.7 / −2.6 alone at 0.5 for both. About +0.2 to +0.3 tok/s.
- **Risk.** 32 more launches per pass (1.1 ms warm); it shrinks the idle time N7 lives in. P 0.3. **Test:** per-op times of a
  batch-2 decode on the host with position 2's small operations pinned to other threads; device only inside a later kit.

### N5 + N8. Agreement-gated width, with a hindsight draft as the second opinion (attacks: acceptance)

- **Mechanism.** N8: when a guess was wrong, the rejected position still produced the model's own next token for a nearly
  right context. Keep it as a free second guess for the next pass (Jacobi decoding at window 2; lookahead decoding's n-gram
  pool is the same idea at width 30 to 60, *published*, search summary). N5: run width 2 only when the head and the second
  source agree. Agreement of the head with a store marked the head right in 0.795 / 0.839 of cases on 0.26 / 0.38 of rows
  (*host*, memo-11 exotic §3.1); the hindsight draft needs no store.
- **Exact.** Output identical; it only chooses the width.
- **Price (*estimated*, part A).** It pays only where the second position is dear: base low at the cap 8.59 / 8.10 / 7.99 →
  10.00 / 9.01 / 9.04; with N1 at the cap 10.96 / 10.15 / 10.07 → 11.40 / 10.33 / 10.29. **Cool, with N1, always-width-2 is
  better (12.46 / 11.51 / 11.30 against 12.16 / 11.15 / 10.99).** So it is insurance for a decode that ends up capped.
- **Test.** Host, in the T4 re-dump: hindsight-draft top-1, its agreement share with the head and the head's accuracy inside
  it. **Kill: accuracy inside agreement under 0.7 or share under 0.2.**

### N6. Hexagon as a third reader (my own arithmetic closes it)

- The bus has at most 51.2 − 46.5 = 4.7 GB/s left; llama.cpp's Hexagon backend did about 5 GB/s of Q4_0 on a v68 chip
  (*estimated* by me from the *published* 7.2 to 8.9 tok/s on a 1B model, PR #17394, read for memo-18). In the lane that is −6.5 to −7.6 ms per pass of bus, and 128 more joins
  per pass at 50 µs or more cost 6.4 ms. **Net about 0 without F-class joins. Closed; not reopened by the new base.**

### Re-priced by the base, not new: a draft layer on the cool CPU's idle arithmetic

- memo-10 E5 (owner question, parked): an EAGLE-size draft layer (about 113 MB at Q4_0). In the cool lane its read costs 2.5 ms
  of bus per pass and its arithmetic is free (the CPU has 50 against a bus share of 22). At +0.2 to +0.3 of acceptance it is
  worth 12 to 20 ms per metric token (Bonnie's 6 to 7 ms per 0.10), the largest lever after N2. The blocker is unchanged: training
  one per subject on a laptop (Tom's heads were still gaining 0.02 to 0.04 per doubling of data). P(0.7 on all three) 0.1.

## 4. Stacks (*estimated*, part C, Bonnie's centre; tok/s)

| on Bonnie's centre, steady state | decode at the 1,555 cap | decode before the cap (N2) |
|---|---|---|
| centre as printed (already has a two-column kernel = N1) | 8.16 / 8.07 / 7.35 | 9.93 / 9.63 / 8.97 |
| + N7 | 9.08 / 8.39 / 8.63 | 10.80 / 9.91 / 9.96 |
| + N7 with warm launches | 9.44 / 8.67 / 8.91 | 11.31 / 10.30 / 10.34 |
| + N4 | 9.76 / 8.98 / 9.23 | 11.45 / 10.57 / 10.45 |
| + N3 | 9.76 / 8.98 / 9.23 | **12.09 / 11.16 / 11.01** |
| + persistent kernel F (known design, unbuilt; memo-12) | 11.24 / 10.09 / 10.37 | **14.11 / 12.68 / 12.44** |

- Reading: with N1, N2, N7, N3 and N4 all at their centres the stack is at 12 on Yi and one tok/s short on the other two; the
  remaining gap is the joins (22 to 24 ms of the pass), for which I have no new mechanism; Bonnie's B1 (function split) is one.
- Bonnie's own stack in her model (B1, lazy head, H1, N4, N3; cool): 12.51 / 11.74 / 11.11, and 13.51 / 12.53 / 11.80 with F.
  N7 replaces her head rows (B2 to B4) and is worth more than them on Yi and DeepSeek; the two stacks are not additive.
- The last row needs seven unbuilt things. It is a ceiling on paper, not a forecast.

## 5. Discarded (one line each, so that they are not proposed again)

| idea | why its own arithmetic fails |
|---|---|
| Split by bits (CPU high planes, GPU low planes) | both engines touch every weight: arithmetic × 2 where the GPU is already arithmetic-bound; needs a whole-body copy |
| Relay, phase-shifted sweeps, GPU owns FFN and CPU owns attention | engines are concurrent only if positions are out of phase, and then each weight is read once per position; best case equals the width-1 lane (memo-18 S6) |
| Late binding of the guess (board position 2 after position 1's shallow layers) | every position boards at layer 1 of a sweep; two positions in one sweep means the second is guessed before the first has any layer: the guess is always two ahead |
| Cancel a wrong position 2 mid-sweep | at most 6 % of a pass's arithmetic at the cap, 0 when cool (bus-bound); the check needs head bytes |
| Tournament (two candidates for the first m layers) | a third half-position on the GPU costs about 7 ms per pass for +0.06 of acceptance (4 ms per token): net 0 to −2 ms |
| Certified approximate argmax through the body (interval bounds) | bounds explode over 30 layers; committed KV rows must be exact anyway |
| Two positions packed into one multiply (`mul24`, 16-bit fields) | exact (asserted in the script), but 8 multiplies per word against 2 `dot8`; only a fallback if `dot8` is slow |
| Scalar packed multiplies on the CPU's integer units | 8 products per cycle against 32 for SDOT on two pipes |
| Texture-unit tricks (4-bit texel formats, bilinear filter as a 2-tap dot, ASTC) | filter weights are 8-bit; BitLLM already aligns texel fetches for W8A8; no gain shown at 4 bits; P under 0.02 |
| DRAM bank colouring of the two shards | ceiling is 51.2 ÷ 46.5 = +10 % of bus; an app cannot place physical pages |
| A GPU load that only holds the DDR vote high | the lane's GPU already votes 3,196 MHz (r19) |
| ISP, video encoder, modem DSP as arithmetic | no programmable path that returns sums to an app |
| Overlap attention with later weight reads by linearity | W(x + Oa) = Wx + W(Oa) doubles the touches |
| Overlap attention with the k‖v part of the q‖k‖v read | at most 2 to 3 ms per pass on Llama-2 and DeepSeek, 0 on Yi (4 KV heads) |
| UD (gate-row skip, half of `down`) under width 2 | the skip set must hold for both positions (0.3² ≈ 9 % of rows); K1's cost stands (R79). Not reopened |
| Exact skipping of activation bytes that quantise to 0 | needs the column-major kernel (1.698, R79). Not reopened |
| Lossless fixed-rate recode of the GPU shard | every Q4_0 block holds an extreme nibble by construction; sub-block escapes save under S7's 5 to 9 % |
| A55s for the second position at the cap | memo-16: a substitute for no-sub, worse on top of it |
| Width 3 | the third guess must be right in 0.35 to 0.45 at three ahead and the GPU needs a third column; memo-10 stands |
| GPU-only prefill with the big cores parked | the cap follows headroom, not a core's zone (memo-16): only total energy counts, so batching (N2), not placement |

## 6. Ranked top 5

Ranked by ms per metric token at Bonnie's centre × probability (judgement).

| # | invention | ms per metric token | P it holds on all three | label | first test |
|---|---|---|---|---|---|
| 1 | **N2 one thermal window** (batched prefill, decode before the 1,555 step) | −21.9 / −19.9 / −24.6 | 0.5 | exact (base's label) | caps at 10 to 15 s in R73b / R79 (no cost); host k = 16 kernel |
| 2 | **N1 shared-unpack two-position Adreno kernel** (N1a float, N1b integer) | −16.5 / −19.6 / −18.9 against a second launch | 0.3 | N1a lane numerics; N1b integer-exact dot | host PoCL identity and count; one device cell |
| 3 | **N7 head in the GPU's shadow** | −8.1 / −3.0 / −11.1 cool (−12.3 / −6.8 / −14.8 with warm launches); −12.5 / −4.7 / −20.2 cap | 0.35 | exact output | sketch agreement in the T4 re-dump |
| 4 | **N3 two-precision lane** | −4.6 / −5.0 / −4.9 cool; 0 at the cap | 0.3 | **numerics, budget** | host PPL, 40 chunks, both settings |
| 5 | **N4 serial phase once per pass** | −1.0 to −2.7 (Bonnie: −2.1 / −2.5 / −2.4 cool) | 0.3 | exact on CPU cores | host batch-2 per-op times |
| – | N5 + N8 gated width with a hindsight draft | 0 cool; −4 to −12 if the decode is capped | 0.3 | exact | T4 re-dump column |

### Tests and builds I propose for the joint lists (the lead decides; nothing is a reason for a kit by itself)

| # | test (host unless said) | for | cost | closes when |
|---|---|---|---|---|
| E-T45 | caps 10, 12 and 15 s after load start in every released-start run of R73b / R79 (`bonnie_caps16.py`, committed JSONs) | N2 | minutes, no run | 1,555 before second 12 in more than 2 of 10 → N2's window is too short |
| E-T46 | k-position plain-row CPU kernel at k = 2 and 16 (memo-18 T1 extended): identity per position, time per position | N2, base | one bench arm | per-position time above 0.70 of k = 1 at k = 16 → the batched prefill does not fit |
| E-T47 | N1a and N1b in the PoCL harness: per-column identity (N1b against the CPU's integer sums and 0017's float step), operations per extra column | N1 | half a day | no identity, or more than 0.6 of a column by count → N1b closed, N1a only |
| E-T48 | sketch-head argmax against the exact argmax, ranks 128 / 256 / 512, prompt set and official prompt (rides memo-18 T4's re-dump) | N7 | one column in the dump tool | under 0.98 at rank 256 on any subject |
| E-T49 | hindsight-draft top-1, agreement share with the head, head accuracy inside agreement (same re-dump) | N5 + N8 | one column | accuracy under 0.7 or share under 0.2 |
| E-T50 | 3-bit re-encode of the 43 % least sensitive rows through the lane-numerics knob: PPL, 40 chunks, `-b 512` and `-ub 1`, three subjects | N3 | a night | above same-build stock × 1.035 on any subject |
| E-D3 (device, one probe kit, no model) | (a) N1 kernels at one and two columns, alone and beside four CPU threads; (b) upstream Q6_K gemv rate; (c) 8 s of arithmetic-bound four-thread load, then the split cell for 4 s | N1, N7, N2 | one short run | two columns above 1.5 × one; Q6_K under 15 GB/s; 1,555 inside (c) |

Builds, each env-gated and off by default, model-generic, in this order if its test passes: N1 (it is the base's GPU kernel),
the batched prefill of N2 (bit-identical per position), N7 (exact output), N4, N3 (numerics, its own budget check).

## 7. Next questions (ranked; input to the lead, not a queue)

1. Does a 10 s arithmetic-bound four-core load from a released start leave the clock at 1,785 or above (N2)? The committed
   R73b / R79 JSONs answer the CPU-only half at no cost.
2. What does a second column cost on the Adreno 660 when the unpack is shared (N1; one device cell, no model)?
3. How often does a 256-dimension int8 sketch of the head pick the exact argmax (N7; host)?
4. What does 3-bit on the 43 % least sensitive rows cost in PPL at both batch settings (N3; host)?
5. Can N7's chunks keep every launch warm (4 ms per token), and does Bonnie's B1 leave N7 enough idle time on the GPU?
6. Joins are 17 to 19 % of the centre pass. Beyond G and F the only mechanism on the table is Bonnie's B1.
7. Why does one processor stop near 0.6 of the nominal bus? Still unexplained; nothing found today.

## § review (of Bonnie's `bonnie-base.md` and `bonnie_inv19.py`; first read 22:44, re-read and re-run 22:52)

Agreed and adopted: the time-resolved model as the base; the second-launch re-read; the cool start as the largest term; the
budget table; "past 20 GB/s a faster GPU kernel buys little"; her prices of N1, N3 (centre), N4, N5 and N7, which agree with
mine within 1 ms per token.

Settled during the round:

- **The cold launch after a CPU-only group.** Her first centre sent `o` to the CPU and charged no cold launch after it. I
  checked it with her script (+5.5 ms per pass); she corrected the base the same day (centre, cool 10.37 / 10.00 / 9.29 →
  9.93 / 9.63 / 8.97, steady state). Every number of mine above is on the corrected table.

Written down as open between us:

1. **The window is wider than "cool".** Her states price 2,150 and 1,785 as 5 to 6 % slow for the lane, and §2 above shows two
   positions fit the CPU's arithmetic down to 1,785. So the condition for her cool column is "no 1,555 step before the decode
   ends", not "gate passed, no prefill heat". That is what makes N2 possible without a protocol change. Her script prices
   N2 only as the cap and cool columns; a row "decode from second 8 of lane power" would show it directly.
2. **N1 at her line.** Her centre needs the second column at ≤ 0.49; my count for the integer form is 0.50. Her N1 rows at 0.45
   are my centre, not a measured value; the float form may be lower (0.2 to 0.4) and the integer form higher. At her centre
   the band 0.35 to 0.60 moves the result by −1.0 to +4.6 ms per token: the centre is not robust to this one count.
3. **N6.** Her row gives the Hexagon −4.1 ms cool. It adds 4.7 GB/s of bus and no join; a third engine in every split group
   adds a join per group (128 per pass). At 50 µs each the gain is gone. I close N6; her row should carry the joins or go.
4. **N3 at the cap.** Agreed at the centre (−0.8, about 0). At the low end her model gives −8 to −10 at the cap because a
   second launch is byte-bound; that is right for that kernel, and it disappears with N1.
5. **Her B1 (function split by heads and neurons)** is the round's only new join mechanism and I think it is the most
   valuable entry on either list after N2 and N1 (−14.3 / −13.8 / −13.0 cool in her model). Three points against its centre:
   Yi has 4 KV heads for 32 query heads, so ownership moves in quarters of the attention block (she prices one share);
   a `down` row split by column ranges changes the float order of each row sum, so it is a small numerics change and not
   bit-identical; and its full value needs the GPU attention kernel (unrun on the 660): without it her own row is
   −7.2 / −6.3 / −6.4. With attention on the GPU for the GPU's heads, N7 loses part of the idle time it lives in.
6. **B6 (a heavier guesser, +8 ms serial).** In the cool lane the CPU has arithmetic to spare during the weight reads, so a
   guesser that needs few bytes can run beside the pass instead of before it; the +8 ms need not be serial.
7. **Tokens per pass on the official prompt** is unmeasured for the heads (she says so); prompt lookup there gave 0.42 on
   Llama-2 and 0.065 on Yi (*host*, tom-head), so the per-model spread may be wider than 1.33 / 1.45 / 1.39.

No disagreement on the verdict: on paper the base passes 12 only with every piece at its best at once.

## 8. Sources (2026-12-08)

- BitLLM, arXiv 2611.00547v1, ASPLOS '27 (HTML read, first 100,000 of 115,982 characters): <https://arxiv.org/html/2611.00547v1>
- HiKonv, arXiv 2112.13972 / 2208.00763 (search summary only): <https://arxiv.org/abs/2112.13972v1>
- Computational sprinting, Raghavan et al., HPCA 2012; testbed ASPLOS 2013 (search summary only): <https://acg.cis.upenn.edu/sprinting>
- Lookahead decoding, arXiv 2402.02057; Token Recycling, arXiv 2408.08696 (search summaries only):
  <https://arxiv.org/abs/2402.02057>, <https://arxiv.org/html/2408.08696v3>
- `cl_qcom_dot_product8`: listed in the Adreno OpenCL SDK notes and a device extension dump (search summaries only; **the
  extension text itself was not found**, so "signed × unsigned" rests on my r16 note): <https://developer.qualcomm.com/software/adreno-gpu-sdk/faq>
- Mixed precision across processors: EdgeFlow, arXiv 2604.09083; llm.npu, arXiv 2407.05858; HeteroLLM, arXiv 2501.14794 (search
  summaries only; none splits one matrix's rows by precision between a CPU and a GPU): <https://arxiv.org/html/2604.09083>
- Thermal behaviour of phone LLMs: arXiv 2410.03613, MNN-AECS arXiv 2506.19884, arXiv 2605.27435 (search summaries only):
  <https://arxiv.org/html/2410.03613v5>
- Repository: memo-18 and its work files; bonnie-base.md, bonnie_base19.py, bonnie_inv19.py (this folder); R74, R75, R76 results;
  memo-16 and `memo-16-work/bonnie-compute.md`; `memo-12-work/tom-mc3-check.md`, `ebony-joins-r16.md`, `-r19.md`;
  memo-11 exotic; `memo-09-work/tom-head.md`; bottlenecks-2026-12-08.md.

**Not done:** no device run, no host run, no build. No kernel was written; the counts in N1 are mine, not a compiler's. The
sketch head, the 3-bit shard and the hindsight draft have no measurement. The Q6_K and flash-attention Adreno kernels were not
run anywhere. Part C types Bonnie's corrected table in by hand (asserted against her metric line to 0.15 ms); it is a steady-state price without the first-second ramp. BitLLM's last 16,000
characters, and every source marked "search summary", were not read. The `dot8` extension's semantics were not verified today.
