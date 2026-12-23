# memo-28 lane D: fresh eyes on the whole goal, outside the GPU strip route (Ebony, second instance, 2026-12-23)

Author: Ebony (`claude-fable-5-2`). Desk work and web search only; no model loaded, nothing built, nothing run on the phone.
Labels: *device* (phone reports in `reports/device/`), *host* (laptop, relative), *published* (a paper; how it was read is
said), *estimated* (my arithmetic). Triples are Yi / Llama-2 / DeepSeek. Not a verdict; the lead decides.
Read for this file: CAMPAIGN.md, STATUS.md from 2026-12-08, memo-18 to memo-27 closure sections, R72, R79, R84, R85 results,
and lane A's output file `bonnie-price28-out.txt` (seen as an output only, after my sections 1 and 3 were drafted).

## 0. Short answers

1. **One closure is worth reopening, and it sits on the input that lane A's model says binds:** the CPU strip kernel's rate
   (K1, 16.6 GB/s of touched bytes, *device*). K1's family was closed on the phone with only its SMLAL forms measured (R72);
   the SDOT form with the magic convert ("k1z with k1m4's float step") was never built. R85 has since shown that exactly this
   recipe (SDOT on both pipes, magic convert) takes the row kernel from 6.75 to 4.14 cycles per block on the A78 (*device*).
2. **No published work since June 2026 reports a dense 7B-class model on a phone above bandwidth ÷ bytes without a draft or
   a changed file.** The new measurements agree with ours (decode is a memory-bound mat-vec; NPUs add 1.05 to 1.20 x).
3. **Three ideas, all small against the gap:** k1zm (strip kernel in b1s form), A55 helpers on the strip kernel only, and a
   dense-prefix gate that would lift DeepSeek's share by 2 to 4 points. Best case they move the CPU side by 10 to 25 %.
4. **The goal is not reachable. P(12 on all three, terms as written) about 0.01; CPU-only 0.** Section 5 lists the owner's
   real choices.

## 1. Closed levers: reason, number, and whether new data touches the closure

"Flag" column: **R** = worth reopening (assumption contradicted by R83 to R85, or closed by an estimate only);
**w** = the closing number is weak but reopening would not change a stack; blank = closure stands.

| # | lever | closed by | number that closed it | flag |
|---|---|---|---|---|
| 1 | K1 variants k1m, k1m4 (float step off V0) | R72, *device* | k1m4 ÷ K1 0.983 on the A78 (line 0.90) | stands for these two |
| 2 | **K1 variants k1z (ZIP + SDOT), k1x2, k1t** | *host* M4 and a pipe count only (memo-08 `tom-k1.md`) | k1z +0.03 to +0.12 over K1 on the M4, which "cannot tell them apart"; "only becomes interesting combined with k1m4's float step, which is not built" | **R**. Never on the phone. The pipe model that closed it mispredicted k1m4 (R72) and no-sub (0.69 against 0.84 to 0.87), and R85 shows the SDOT + magic form wins on the A78 by total pipe work (h 0.819, *device*). Section 4, idea 1 |
| 3 | R3: `down` at keep 0.5 through K1, four threads | R79 T1, *device* | K1 ÷ plain 1.698 (line 1.00) | **w**. One or two of four probe threads ran on a little core in every arm; the corrected on-core figure is about 1.04 (*estimated*). R85 shows the probe's pins still fail (cpus 4 and 7 refused). Against b1s rows the corrected figure becomes about 1.04 x 1.33 = 1.38 (*estimated*), so K1 as built stays dead on a CPU-only path; only idea 1 reopens it |
| 4 | CPU column rule as a CPU-only speed lever (K1 at 36 / 29 / 30 % of bytes saved) | R72, *device* | K1 ÷ stock time 1.084 / 1.050 / 1.133 on 4-7; 16.2 to 17.3 GB/s against 25.8 to 26.1 | stands, and is now worse: the comparator is b1s. Lane A prices it below b1s (6.63 / 5.48 / 5.50 against 6.67 / 5.72 / 5.77 at the cap, *estimated*). **The P1 patch (0032) has quality gates only; its speed on the phone is unmeasured and the existing cells say "no gain without the GPU".** |
| 5 | R1: up-first `gate` row skip | R79, *device* | `gate` ÷ stock 0.935 / 0.945 / 0.956 for 30 % of rows (line 0.85); rule op 3.5 to 3.7 ms + search 1.4 to 1.5 ms | **w**. Measured at the 1,555 cap with the Y1b-rows kernel (1.48 hot, 2.57 cold per touched weight, *host*). At 2,150 with b1s rows the upper bound is 0.243 GB of `gate` = about 8 ms (*estimated*) for +1.1 to +1.7 % of perplexity; scattered rows break the prefetch stream (36 lines per row). Not recommended |
| 6 | UD (R1 + R3) | owner, 2026-12-04, on R79 | rows 3 and 5 | follows rows 3, 5 |
| 7 | Block-granular input skip (32, 64 columns) | *host*, memo-02 §8 | 2 to 5 % model-wide inside +4.5 % against 35 to 40 % per element | stands. A quad (4-column) unit, which would let SDOT apply natively, was dropped for the element rule (97 % of quads kept). For a quad-norm rule my iid Gaussian arithmetic gives about 12 % of quads at the dropped energy of 40 % of elements (*estimated*): closed |
| 8 | Exact zeros of the Q8_0 activation | *host*, memo-04 | 0.9 to 6.1 % of inputs | stands (inside the rule's share already) |
| 9 | GPU strip kernel v2; E6 on the GPU | R84 A, A-E6, *device* | kg 3.162 (kill 2.0); k6 1.328 (kill 1.10) | lane B's subject |
| 10 | B4: head on the GPU with upstream `q6k4g` | R84 C, *device* | `wg_max` 128 under the local size 256 | **w**: `q6k2` ran correct at 26.1 GB/s alone on Llama-2's share and 23.2 on Yi's; it fell to 4 to 6 GB/s above about 59,000 rows. A two-dispatch head for DeepSeek is unpriced. Lane A carries it as a scenario |
| 11 | F: persistent dispatch | void in R83, R84 and R85's rerun (`hang at=pers exit=4`) | never measured; P 0.25 (memo-20) | **the prior is stale.** Three runs, the dispatch never completed. I would not carry P above 0.1. Every row above 12 in lane A's table needs F |
| 12 | "At the cap nothing reaches 12 on the CPU" (memo-18 §1, memo-15) | *device* R80, R81 at 1,555 | arithmetic term about equal to the bus term | **assumption moved twice**: R83 C held 2,150 or more in 8 of 8 (lane proxy, with PD), and b1s cuts the A78's arithmetic by 18 % hot. The conclusion survives (section 5); the per-lever closures below that cite "engines with no arithmetic slack" lose that argument on a CPU-only path |
| 13 | X4: deferred exact k, v | memo-24, arithmetic and rule | "same multiplies as dense, 0 to 7 % slack"; "needs a new attention operation for the `-b 512` gate" | **w**. The second reason fell on 2026-12-15 (a rule off in prefill is judged at single-token decode only). Price on the MHA subjects at a window of 8: 0.136 GB, about 4.5 ms at 29.9 GB/s (*estimated*), nothing on Yi, and recent keys stay approximate. Too small to open |
| 14 | H1 + KV1 (memo-17 set) | R81, the set closed as written | set ratio 0.946 / 1.130 / 1.155, the loss being the token-1 stall of memo-17's lock lever | **R (cheap, exact)**: H1 −3.2 / −1.6 / −5.1 ms and KV1 x 0.42 / 0.92 / 0.93 on flash attention are *device* gains that never shipped; R82 was paused 2026-12-08, not dropped. Lane A already has H1 and KV1 (Yi) in S1 |
| 15 | A55 helper threads | R69, *device* | 3 A78 + 4 A55 = 0.823 of 3 A78 on packed dense rows (bus-bound, static slices) | **R for one case only**: a compute-bound kernel on a shared counter. K1 leaves 13 GB/s of the CPU port unused. Section 4, idea 2 |
| 16 | Big pages (THP) | never measured; riders missed kits r32, r33 | x 1.0 to 1.15 (*estimated*) | **w**. Only anonymous memory can be huge on kernel 5.4; choice A is file-backed. Leave |
| 17 | Read rate as a route | memo-23, *device* | CPU 28.6 to 31.4, GPU 30.9, both 46.5 raw, 51.2 nominal | stands |
| 18 | Hexagon, other idle units | memo-23, arithmetic; upstream backend is v73 and later | CPU + GPU already take 91 % of nominal | stands; checked again today (section 3) |
| 19 | Lossless re-coding | *host*, memo-18 | 3.76 bits of entropy per nibble (x 0.91 at best) | stands |
| 20 | Low rank, delta or output reuse, shared reads, progressive bounds | *host*, memo-20 §6 | 0.02 bit per weight; 1 to 4 % of codes repeat; cosine 0.006 or less; 0.00 to 0.02 % certified | stands |
| 21 | Bit planes by row (B14), by column (X1), by token (C9); GR on the CPU | arithmetic; ET22 *host* count | +15 to +20 ms; CPU count 1.20 against 1.10 | stands. b1s does not help: the second dot remains |
| 22 | Hold rule, static centring, prompt-mean reference, weight-norm scores, rotations | *host*, memo-24 | within 0.1 to 0.7 point of the plain rule | stands |
| 23 | Per-group, per-layer, per-matrix levels; position guard | *host*, memo-08 T3, memo-25, T-A1 | +0.017 of share; chunk 156 worse at `dense_first` 8 (+4.84 nat) | stands as tested (idea 3 is a different gate, not a guard) |
| 24 | HR hot-row head, N7 sketch, certified argmax | *host*, T40 | 0.080 to 0.258 nat (kill 0.01) | stands |
| 25 | Static head, RoPE-pair, value pruning; 4 or more attention sublayers skipped; MoE-ification; per-token depth; FFN surrogates | *host* screens and *published* | +2 to +34 %; ToMoE +25 % at 70 % active | stands |
| 26 | LS: linear surrogates for attention sublayers | not closed; sidecar allowed 2026-12-14 | Llama-2 four 0.995, DeepSeek four 1.038 (*host* screens, about 0.03 low against the gate); Yi not run | open, small, and it shares the one budget with the column rule. On the MHA subjects a replaced sublayer frees dense k and v: about 25 MB, 1.1 ms each on a CPU-only path (*estimated*) |
| 27 | Lower-bit served file | priced only, memo-18 | 7.0 to 8.8 / 6.3 to 7.8 / 6.2 to 7.6 at the cap (*estimated*; kernel s 0.84 *host*) | owner decision; b1s makes the Q4_0 comparator stronger, so the case is weaker than in memo-18 |
| 28 | Draft and speculation family | owner, 2026-12-13 (set aside, not killed by a number) | B12 0.5343 against 0.55 on open text; best paper stack 11.97 / 11.82 / 11.07 with a third-party layer and F | owner decision; it does not multiply with the column rule (two positions keep the union of their masks) |
| 29 | DD (unused 32nd graph) | owner refused, 2026-12-14 | −3 ms per metric token, bit-identical | owner decision |
| 30 | Response or continuation caches, logit temperature for the gate | not proposed | they measure something else | stands |

Reading of the table. Nothing from R83 to R85 overturns a closure in a way that opens a route to 12. Two things change the
CPU-side picture and are cheap: row 2 (a strip kernel in the form that just won on rows) and row 14 (measured gains that
never shipped). Row 11 should lower every stack that assumes F.

## 2. What R85 says about the strip kernel (the argument behind row 2)

- Row kernel on the A78, hot, cycles per 32-weight block: stock 6.75, no-sub 5.06, b1s 4.14 (*device*, R85). Pipe counts had
  said 6.5 / 4.5 / 3.375, so the phone runs these at 1.04 to 1.23 x the count.
- K1 on the A78, hot: 1.43 per kept weight against plain stock rows (*device*, R79 cpu 4), so about 9.65 cycles per 32 kept
  weights (*estimated*, two reports combined), 2.33 x b1s. Its count was 0.177 cycles per weight, so the phone runs K1 at
  about 1.7 x its count. K1's column loop is 16 SMLAL per column of 128 rows; SMLAL issues on one pipe only on the A78.
- Beside the GPU, K1 read 16.61 GB/s (*device*, R84 A2), the same 16 to 17 as alone in R72: K1 is arithmetic-bound in both
  places. Lane A's bisection puts the 12-line for AS + KS + F at 37.0 / 40.0 GB/s of touched bytes on Llama-2 / DeepSeek,
  with Yi met. So the strip kernel's arithmetic is the largest single CPU-side input, and it has an unbuilt variant.
- At keep 0.60 a strip touches 0.65 of the bytes. Against b1s rows, a strip kernel gains nothing on a compute-bound CPU
  unless it costs under 1.54 per kept weight; K1 is at 2.33.

## 3. Recent work (searched 2026-12-23; each row says how it was read)

| source | date | hardware, model | claim | what it means here |
|---|---|---|---|---|
| "When NPUs Are Not Always Faster", [arXiv 2605.27435](https://arxiv.org/html/2605.27435) (HTML fetched, summarised by the fetch tool) | 2026-05 | Snapdragon 8 Gen 3, Hexagon v75, 16 GB; Llama-3.1-8B and Qwen3-8B, Q4_0, llama.cpp | decode is a memory-bound mat-vec; NPU path ÷ CPU path 1.05 to 1.20 x on decode (Table V: 40,011 against 33,441 ms for Llama-3.1-8B); CPU wins prefill by up to 1.6 x; asks for dispatch under 10 µs | an independent measurement of our two findings (bus-bound decode, dispatch cost) on a phone two generations newer. No tokens per second table; no method |
| llama.cpp Hexagon backend docs, [snapdragon README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/snapdragon/README.md) (search summary only) | 2026 | libraries `libggml-htp-v73/v75/v79/v81` | experimental; v68 is named only in a pull-request question about DMA descriptors | memo-23's closure stands: nothing for the 888's Hexagon 780 |
| llama.cpp OpenCL docs, [OPENCL.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md) (search summary) | 2026 | Adreno 7xx, 8xx, X2 | "A6x GPUs in phones are likely not supported due to the outdated driver and compiler"; new Q8_0 and Q4_K kernels (PRs 18871, 20919) mention compiler workarounds for older devices | consistent with R84 C (`wg_max` 128). No A6xx work to borrow |
| WiSparse, [arXiv 2602.14452](https://arxiv.org/html/2602.14452v1) (HTML fetched) | 2026-02 | H20 GPU; Llama-3.1-8B, Mistral-7B, Qwen2.5-7B | weight-aware scores plus evolutionary per-block ratios; Llama-3.1-8B average accuracy 65.57 dense, 64.70 at 40 %, 63.57 at 50 % (TEAL 63.81, 59.62); +17.2 % tokens per second at 50 % on Llama-3.1-8B (the abstract's 21.4 % is Mistral) | no perplexity table. Its two parts were both closed here on the frozen files (weight-norm score +0.03 to +0.13 point; per-layer levels, memo-25). The gain at 50 % is where our budget does not reach |
| Prox, [arXiv 2607.27591](https://arxiv.org/abs/2607.27591) (abstract only) | 2026-07-30 | not stated in the abstract; "ten LLMs from six families" | a quantised proxy builds a shared FFN channel mask, then the kept channels are computed exactly; "up to 1.99 x end-to-end decoding speedup at 70 % FFN sparsity"; no quality number in the abstract | the two-stage ranker class, closed here by memo-13 S5 (1-bit ranker +8 to +37 %, a 2-bit one costs what it saves). 70 % FFN sparsity is far outside +5 % on our own oracle. Hardware unknown: not a phone claim |
| MoBiQuant, [arXiv 2602.20191](https://arxiv.org/html/2602.20191) (HTML fetched, first 100,000 characters) | 2026-02, NeurIPS 2026 poster | A100; LLaMA2-7B and others | per-token router picks residual bit slices; LLaMA2-7B wikitext-2 5.47 FP16, 5.82 at 4 bits, 6.07 at 3, 10.91 at 2; throughput up to 1.34 x over other any-precision methods | needs its own quantisation from full precision and a trained router: a new file. The frozen-nibble version of the idea is our C9 and GR (closed on the CPU by the second dot) |
| GRINQH, [arXiv 2606.23419](https://arxiv.org/pdf/2606.23419) (search summary today; read in memo-24) | 2026-06 | desktop GPUs | bit widths per input channel, 2-bit planes | memo-24's GR; ET22 closed it on the CPU |
| Cassandra, [arXiv 2605.26558](https://arxiv.org/html/2605.26558) (search summary) | 2026-05 | RTX 4090, Llama3-8B | training-free self-draft by pruning values and truncating mantissas; 1.81 x tokens against EAGLE-3 under a fixed memory budget | draft family (set aside 2026-12-13); a desktop GPU with batch economy |
| Sustained-load study, [arXiv 2603.23640](https://arxiv.org/html/2603.23640v1) (HTML fetched) | 2026-03 | S24 Ultra (8 Gen 3, MLC, Adreno 750), iPhone 16 Pro; Qwen2.5-1.5B only | iPhone 37.58 → 22.56 tok/s (−44 % from peak) under sustained load; S24 Ultra GPU clock 629 to 680 → 231 MHz at iteration 6 | heat on newer phones looks like R76. No 7B number |
| PowerInfer-2, [arXiv 2406.06282](https://arxiv.org/html/2406.06282v3) (search summary; read in memo-01) | 2024, v3 2024-12 | OnePlus 12 (8 Gen 3) | CPU 43.9 GB/s, NPU 56, both 59.6 on a 7B model | no successor found in two searches. The same split on our phone is 29.9 / 30.9 / 46.5 (*device*): the 888 has about 0.7 of that bus |

Not found: any 2026 result for a dense 7B-class model on a Snapdragon 888-class phone; any exact, draft-free method that
reports more tokens per second than read rate ÷ bytes per token; any kernel-level activation-sparsity work on a phone CPU
with a perplexity number. Two searches per topic; a miss is not proof of absence.

## 4. Ideas that combine with b1s and the column rule

All prices *estimated*; lane A's model governs the tok/s. "Ruled mat-vecs" = FFN, q and o (0.97 / 0.81 / 0.83 of the Q4_0
bytes); k and v stay dense on the MHA subjects.

### Idea 1: k1zm, the strip kernel in b1s's form (bit-identical; the top item)

- **What.** Tom's `k1z` (four kept columns zipped into row quads, then SDOT, so the column loop leaves the single-pipe
  SMLAL) joined to `k1m4`'s float step (magic convert and the two-operation scale, no SCVTF or FCVTL). Both halves exist in
  `tools/c3_k1v_bench.c` with identity checks; the join was named in memo-08 and not built. Same strip layout as P1 (0032),
  so no new copy and no new numerics.
- **Count.** Per 128-row tile and 32-column block at keep 0.60: 5 quads x 4 groups x 24 operations + 16 x 13 + 13 for the
  float step = about 700 operations for 2,458 kept weights: 0.142 cycles per weight on two pipes, against K1's counted 0.177.
  The phone ran b1s at 1.23 x its count and K1 at 1.7 x. With that band k1zm lands at 0.175 to 0.24 cycles per kept weight:
  **1.35 to 1.87 per kept weight against b1s** (K1: 2.33).
- **Price.** Strip time ÷ b1s dense time at keep 0.60: 0.81 to 1.12 where the CPU is compute-bound, 0.65 where it is
  bus-bound. Rate of touched bytes 16.6 → 20.8 to 28.5 GB/s if the bus allows (beside the GPU the CPU's share caps it near
  20). In lane A's table that is the "K1 at 20.0 GB/s" row: AS + KS 10.91 / 9.53 / 9.37 at 2,150 without F. CPU-only, from
  her S1 (6.85 to 7.02 / 5.72 to 5.95 / 5.77 to 6.02 at the cap): at best about +16 %, 8.1 / 6.9 / 6.9 at the cap; if a
  CPU-only decode holds 2,150 and the strips reach the bus, my crude figure is 9.5 to 11 / 7.9 to 9.0 / 7.9 to 9.0.
  It does not reach 12 on the MHA subjects in any row.
- **Risk.** Quality none (identity). Speed: P(pass) 0.45. The quad padding costs 4 % at keep 0.60; ZIP is two levels per
  quad; the kept lines are scattered 64-byte reads, so once the arithmetic falls the prefetcher may become the limit.
- **Host test (Tom, half a day):** build `k1zm`; identity by `memcmp` against stock on masked inputs (three shapes, keeps
  0.58 / 0.60 / 1.0, the adversarial scales of memo-08 §1) with a broken control; A78 operation count from the NDK assembly.
  Pass: 0 mismatches and count ≤ 0.15 cycles per weight at 0.60. Kill: count above 0.165 (no better than k1m4).
- **Device cell (rides the next probe kit, no round of its own):** pinned A78, hot: k1zm ÷ b1s per kept weight, pass ≤ 1.40,
  kill > 1.70. Four threads in ggml's pool, cold, keep 0.60, against b1s dense rows: time ratio pass ≤ 0.85, kill ≥ 0.97.
  One arm with software prefetch driven by the kept list (the list is known before the tile starts). The pool must refuse
  or report a failed pin (R85).

### Idea 2: A55 helpers on the strip kernel only (bit-identical; the fallback if idea 1 fails)

- **What.** R69 closed A55 helpers on a bus-bound kernel with static slices (0.823). K1 is the opposite case: it leaves about
  13 GB/s of the CPU port unused. R79's off-core threads ran K1 at 0.20 to 0.23 of an A78 thread (*device*, by accident) and
  the shared counter absorbed them. Four A55 on the counter add about 0.85 of an A78: strips x 1.21 (16.6 → about 20 GB/s).
- **Price.** About the same as the low end of idea 1 on the ruled mat-vecs (−10 to −18 ms on the MHA subjects on a K1
  path). With k1zm at the bus it is worth nothing. It does nothing for b1s rows (u 0.71 to 0.97 already).
- **Risk.** memo-17's worry, unmeasured: a busy A55 cluster may pull the big cores' cap down inside the window.
- **Device cell (same kit):** K1 strips, cold, keep 0.60, threads 4-7 against 0-7 on the shared counter, 3 s each, ABBA.
  Pass: rate ≥ 1.12 x with no big-core cap step during the cell. Kill: < 1.05 x, or a cap step in 2 of 4 arms.

### Idea 3: a dense-prefix gate for a decode-only column rule (numerics; needs an owner reading)

- **What.** DeepSeek's share is 38 % because 40 % fails at `-b 512` (1.0470), and memo-25 traced that to two chunks (156,
  267) that begin with whitespace on a file without BOS. T-A1's guard (first 8 positions dense) did not cure chunk 156. On
  the phone the rule could be off for every prompt position (the owner's 2026-12-15 reading covers a rule that is off in
  prefill); then the cache the decode attends to is exact. The matching gate is the rule off on the unscored first half of
  each perplexity chunk (`dense_first 256`) and on in the scored half, with the all-positions `-ub 1` value kept beside it.
- **Price.** DeepSeek 38 → 40 to 42 %: 0.05 to 0.10 GB, 1.7 to 3.4 ms on a CPU path, +0.1 to +0.2 tok/s on the subject
  that binds every stack; +0.2 to +0.4 in lane A's terms (0.10 tok/s per point). Llama-2 and Yi do not move (they bind at
  `-ub 1`). Prefill stays exact and may stay batched.
- **Risk.** The gate form is new; without the owner's word it is not a gate. The `-ub 1` evidence for DeepSeek at 40 % is
  40 chunks that do not contain 156 or 267.
- **Host test (about 1 h, then 6 h if it passes):** DeepSeek 40 % and 42 %, `-b 512`, `dense_first 256`, chunks 156, 267
  and controls 1, 32, 89. Pass: both chunks within 0.10 nat of stock, controls within ±0.03. Kill: either above 0.5. On a
  pass, the full set with T42's line (x 1.045).

### Tests that are not ideas but decide open questions

| # | test | cost | closes |
|---|---|---|---|
| T-a | P1 as built (K1 strips, keep 0.58 to 0.62) against b1s dense rows, four threads in ggml's pool, cold, same cell | one cell in the next kit | whether the CPU column rule is a speed lever at all without the GPU. My prediction: time ratio 0.95 to 1.15 (no gain) |
| T-b | E6 strip scales on the CPU: time per touched byte with and without | one cell | lane A's "+E6" rows assume the rate is unchanged; the GPU form cost 1.328 |
| T-c | H1 + KV1 folded into the next real decode arm with b1s (the paused R82) | no new code | −6.9 / −2.2 / −5.6 ms of measured, exact gain |

### Review of lane A's pricing (output file only; her memo not seen)

1. I agree with the structure and with her 12-lines. Her own bisection makes my point 2: no single input reaches 12 on
   Llama-2 or DeepSeek without F, and with F the strip rate must be 37 to 40 GB/s of touched bytes, above the CPU's bus
   share beside the GPU (about 18 to 20). So AS + KS + F cannot reach 12 on those two by the strip kernel alone.
2. **b1s at c 1.125 on every Q4_0 mat-vec is an upper value.** c was measured on two A78 + two A55 and on two A78 + X1 + one
   A55, at caps of 2,419 / 2,841, never on cpus 4 to 7 and never at 1,555. The precedent: no-sub's cold microbench ratio was
   1.17 to 1.18 and its decode time ratio 0.956 / 0.852 / 0.944 (R80), so about half to all of the microbench gain arrived.
   I would carry b1s in decode as x 0.89 to 0.96 on the Q4_0 body, centre 0.92 (her low pair, 1.091, is close to that).
3. F at any probability above 0.1 (table row 11).
4. Her CPU-only block is at the 1,555 cap; whether a CPU-only decode after a PD prefill holds 2,150 is unmeasured for this
   path (R83 C was the lane proxy). Both states should be printed for S1, as she does for the lane.

## 5. Is the goal reachable?

**No.** My probabilities (judgement, not measurement):

| statement | P |
|---|---|
| 12 tok/s on all three, terms as written | about 0.01 |
| the same on a CPU-only path | 0 (bytes ÷ 29.9 GB/s alone is 84 to 87 ms on Llama-2 and DeepSeek with the column rule at zero arithmetic cost; the budget for the whole graph is 73 to 74 ms) |
| 12 on Yi alone | 0.15 (needs F, or k1zm at the bus with a 2,150 window) |
| 10 on each | 0.07 (needs F and one more gain) |
| 8 on each | 0.5 (needs the lane without F as lane A prices it, or k1zm) |
| 7 on each, exact, CPU only | 0.35 (S1 with the token-1 excess gone is 7.0 / 5.95 / 6.0 at the cap; it needs the 2,150 state on the MHA subjects) |

Why, in four lines:
1. Bytes: 3.33 / 3.75 / 3.76 GB per token. The column rule leaves about 0.63 / 0.67 / 0.69 of them (k and v dense).
2. Rate: one processor reads 29.9 GB/s; two read 41 to 46 only if the second is the GPU on its row kernel, which gains
   nothing from the rule (R84), and only with joins that have never completed (F).
3. Arithmetic: the one kernel that turns the rule into fewer bytes on the CPU runs at 16.6 GB/s; its best unbuilt form
   reaches the CPU's bus share at most.
4. Nothing published since June moves any of the three.

The owner's real choices, each stated without softening:

- **(a) Record "no, with numbers" for 12 on all three and report the below-goal result per model** (decision 1(a) of
  2026-12-10 already asks for this). The honest headline is about 7 exact on the CPU, about 9 to 10 with the lane and the
  column rule without F (lane A: 10.23 / 9.03 / 8.90, *estimated*), Yi 1 to 2 above the other two.
- **(b) A lower goal.** 8 on each is a real target (P 0.5); 10 on each is not (P 0.07).
- **(c) Different subjects.** The two MHA models carry 0.60 GB of dense k and v that Yi does not. Three grouped-attention
  models of the same class would sit near Yi's row (10 to 12.7 in lane A's table). It changes what the campaign claims
  (generality across families), and only the owner replaces a subject.
- **(d) A larger budget.** +10 % buys roughly 50 % of columns instead of 40 % (*published* frontier, memo-04 table), about
  +0.5 to +1 tok/s. Budgets do not move inside a campaign (rule 3); it would be a new campaign, and it still does not reach 12
  on the MHA subjects.
- **(e) Reopen what was set aside.** DD: +3 %. The draft family: it does not multiply with the column rule, its best paper
  stack was 11.07 on DeepSeek with F and a third-party layer. Both together do not reach 12 on all three.
- **(f) A different served file** (lower bits): 7 to 10 by memo-18's price, weaker now that b1s exists for Q4_0.
- **(g) A different phone.** On an 8 Gen 3 class bus (43.9 CPU / 59.6 both, *published*) the same runtime with the column
  rule is about at 12. That is a statement about the 888, not a route.

## 6. Next questions (input to the lead's plan, not a queue)

1. Does k1zm pass its host count (half a day)? If not, idea 2 is the only CPU-side strip gain left.
2. T-a: is P1 a speed lever without the GPU? If the answer is no, P1 stays a lane-only piece and should be said so in STATUS.
3. Does a CPU-only decode after a PD prefill hold 2,150 MHz (one arm in the next real decode round)?
4. What P does the team now give F after three hangs, and is there a join design that needs no persistent dispatch (lane C)?

## 7. Sources (fetched or searched 2026-12-23)

- arXiv 2605.27435, stage-level CPU / NPU analysis: https://arxiv.org/html/2605.27435 (HTML, tool summary)
- arXiv 2602.14452, WiSparse: https://arxiv.org/html/2602.14452v1 (HTML, tool summary)
- arXiv 2607.27591, Prox: https://arxiv.org/abs/2607.27591 (abstract only)
- arXiv 2602.20191, MoBiQuant: https://arxiv.org/html/2602.20191 (HTML, first 100,000 characters)
- arXiv 2603.23640, sustained load on phones: https://arxiv.org/html/2603.23640v1 (HTML, tool summary)
- arXiv 2606.23419, GRINQH: https://arxiv.org/pdf/2606.23419 (search summary; read in memo-24)
- arXiv 2605.26558, Cassandra: https://arxiv.org/html/2605.26558 (search summary only)
- arXiv 2406.06282, PowerInfer-2: https://arxiv.org/html/2406.06282v3 (search summary; read in memo-01)
- llama.cpp Snapdragon / Hexagon docs: https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/snapdragon/README.md (search summary only)
- llama.cpp OpenCL docs: https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md (search summary only)
- IWOCL 2026 slides on the Adreno backend (PDF fetched, text not extractable today; read in memo-12): https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf
- Repository: R72, R79, R84, R85 results; memo-08 `tom-k1.md`; memo-02 §8; memo-04, memo-13, memo-20, memo-21, memo-23 to memo-27 work files; `memo-28-work/bonnie-price28-out.txt`.
