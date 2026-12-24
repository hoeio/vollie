# memo-31, Ebony's lane: new ideas after R86

- **Date / author:** 2026-12-24, ebony (`claude-fable-5-2`). Lead's brief of 2026-12-24. Not committed. Not a verdict; the lead decides.
- **Labels:** *device* = quoted from a named round's report or raw JSON; *host* = quoted; *published* = a paper or page, with how it was read;
  *estimated* = my arithmetic. **Every tok/s and every probability below is *estimated* or judgement.** No model was loaded, nothing was built,
  nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **Files (this folder):** `ebony_price31.py` → `ebony-price31-out.txt`. It loads `memo-30-work/bonnie_r86_table.py` and `bonnie_lane31.py`
  unchanged and reproduces the lead's 10.39 / 8.88 / 8.71 and Bonnie's 9.30 / 8.15 / 8.05 before changing an input.
  Run: `taskpolicy -b nice -n 19 python3 -I -B ebony_price31.py` (under a minute).
- **Read:** STATUS (last six updates), CAMPAIGN (end), R86-result and its raw report, memo-28, memo-29, memo-30 `lead-screens.md`, memo-18 to
  memo-21 (answers, rankings, closures), bottlenecks-2026-12-08, `docs/negative-results.md`, campaign 2's `knowledge.md`, memo-05's work files
  on strip layouts, and `bonnie-lane31.md` and `tom-lane31.md` (both existed when I finished; section 6 reviews Bonnie's).

## 0. Answer

1. **No new lever is worth 1 tok/s on the slowest subject with a probability above about 0.2.** Three items survive, and none is a route back to 12.
2. **The useful result of this round is a reading of R86, not a lever.** K1's strips pass over a matrix at the dense rate: 27.7 GB/s
   dense-equivalent alone, 20.1 beside the GPU, and 20.1 + 24.2 = 44.3, which is the bus sum (45.2, *device*, R76). Its rate fell 5 % when
   the clock fell 22 %. So K1 is bound by memory traffic, not arithmetic, and it draws the bus almost as if it skipped nothing. memo-05 named
   this risk ("b_eff, prefetch into holes") and it was never measured. It explains R72, R79's T1, R86's Z kill and R86's P in one line (section 1).
   **This corrects my memo-28 lane D, section 2:** I wrote that K1 is arithmetic-bound in both places and proposed k1zm on that premise. The
   premise was wrong, and that is why k1zm lost.
3. **Kept (section 4):**
   - **K1g, hole-proof strips** (new): the same K1 arithmetic on a strip copy whose lines are ordered by column inside groups of 8 or 16
     tiles, with an exact prefetch from the kept list. Bit-identical to K1. On Bonnie's stack (d): 9.30 / 8.15 / 8.05 →
     9.87 to 10.08 / 8.61 to 8.79 / 8.52 to 8.68 at 2,150. P(the device cell passes) 0.35.
   - **GD, the rule on the GPU's rows only** (new combination): CPU rows stay dense stock rows. About 9.0 / 8.0 / 7.9, no strip copy, and
     about half the rule's perplexity cost (unmeasured). It is what stack (d) becomes if K1g fails.
   - **W2b, width 2 on the lane's idle arithmetic** (known family, set aside by the owner on 2026-12-13; priced again because two of its
     inputs moved). On stack (b): 8.24 / 7.41 / 7.47 → 9.4 to 10.6 / 8.5 to 9.2 / 8.8 to 9.2 if a two-column GPU kernel costs 1.5 x one
     column; nothing if it costs 2.0 x. Output identical, no budget. Needs the owner's word to reopen.
4. **P(adds at least 1 tok/s on the slowest subject):** K1g 0.03 alone, 0.08 on the lane (0.3 for +0.5); GD 0 and 0.03; W2b 0.03 and 0.2.
5. **Literature (section 2):** nothing from the last 12 months reports a dense 7B-class model on a phone above read rate ÷ bytes without a
   draft or a changed file. One July 2026 paper finds on Apple chips what R86 found here: CPU + GPU co-execution helps prefill and not decode.

## 1. R86's cells read as bus traffic

A K1 strip at keep 0.6 touches (4 + 32 × 0.6) ÷ 36 = 0.644 of the dense bytes (*host*, memo-05 T7, exact count). Touched rate ÷ 0.644 is
the rate at which K1 passes over the matrix ("dense-equivalent").

| cell (*device*) | A78 clock | K1 touched, GB/s | dense-equivalent | beside it |
|---|---|---|---|---|
| R86 Z, pos 1, alone | 2,419 | 17.87 | 27.7 | – |
| R86 Z, pos 6, alone | 1,881 (cap 1,785) | 16.95 | 26.3 | – |
| R86 P, GPU row beside K1 | 2,419 throughout (`mhz_range` in the raw line) | 12.95 | 20.1 | GPU 24.23; sum **44.3** |
| R86 P, GPU row beside k1zm | 1,996 to 2,419 | 11.87 | 18.4 | GPU 23.93; sum 42.3 |
| R84 A2, beside the slow GPU strip kernel | – | 16.61 | 25.8 | GPU share 0.34 of a small sum |
| dense kernels in R86 Z | both | b1s 25.76, read 24.60 | – | – |

- **K1 does not follow the clock.** From 2,419 to 1,881 MHz (−22 %) it lost 5 %; the plain read lost 3 %. An arithmetic-bound kernel would
  have lost about 22 %. So its arithmetic costs at most 16.95 × 2,419 ÷ 1,881 = 21.8 GB/s at full clock, and something else stops it at 17.9.
- **It passes over the matrix 1 to 9 % faster than the dense kernels**, where skipping 36 % of the bytes should have given 55 %. So 85 % or
  more of the skipped bytes still cost bus time (*estimated*).
- **Beside the GPU its pass rate plus the GPU's rate is the bus sum.** "The CPU falls to 12.95" is the bus being shared, with the CPU
  charged for bytes it does not use. The CPU was at full clock in that cell.
- **Why (*inferred*, not measured).** At TR 128 a kept column is one 64-byte line and 83 to 90 % of the skipped lines sit in holes of 1 to
  3 lines (*host*, memo-05 T7). A prefetcher that runs two or more lines ahead fetches them (Tom's sentence in memo-05). The A78's
  prefetchers are not documented (one search today found only patents). A second reading fits the same cells: the kept lines are demand
  misses and the kernel is bound by miss latency, which rises when the GPU loads the bus. Both readings say the limit is the access pattern,
  and both are attacked by the same change (section 4.1). Probability of the first 0.55, of the second 0.25.
- **One cell fits neither reading cleanly.** S2 beside k1zm (GPU at 540 to 676 MHz) moved 16.17 GB/s on the GPU and 13.19 on the CPU. If S2
  drew only what it touched, the bus was at 36.7 of 45.2 and k1zm should have kept its 16.3. Either S2 also drags skipped bytes, or the CPU
  loses rate beside any busy GPU. The caps differ between P's cells, so this is a question for the next probe, not a finding.
- **What the same data already says about row skipping:** R1's skipped rows are holes of 36 lines, and the kernel returned about two thirds
  of the saving there (*estimated* from R79's *device* 0.935 to 0.956 with the rule's 5 ms taken out). Longer holes return more.

Consequences, before any new lever: (1) no arithmetic improvement of a strip kernel can help above about 1,900 MHz, so k1zm's kill is
explained and the family of "cheaper strip arithmetic" is closed with it; (2) as measured, strips on the CPU are worth no more than dense
rows beside the GPU (20.1 against R76's 20.7 for a packed dense kernel), so the rule on the CPU buys nothing for its perplexity; (3) A55
helpers on strips (my memo-28 idea 2) would add nothing if the first reading holds, and are the cheapest way to tell the readings apart.

## 2. Recent work (searched 2026-12-24; each row says how it was read)

| source | date | what it says | meaning here |
|---|---|---|---|
| FusionML, [arXiv 2607.22785](https://arxiv.org/abs/2607.22785) (abstract page through a summarising fetch) | 2026-07-24 | row-split CPU + GPU on five Apple chips, Qwen2.5-7B: prefill 1.15 to 1.38 x, time to first token 1.18 to 1.25 x, "decode cannot benefit, bound by shared bandwidth" | an independent statement of R86's P and of part 2's time-to-first-token observation. No join numbers, no method for decode |
| Sereno, [OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/xin) (search summary only) | 2026 | the SoC gives NPU memory traffic priority over the CPU's; LLM inference crowds out foreground apps | a hardware priority between bus masters is a possible cause of the unexplained P cell; nothing an app can set |
| "When NPUs Are Not Always Faster", [arXiv 2605.27435](https://arxiv.org/html/2605.27435) (read in memo-28) | 2026-05 | decode is a memory-bound mat-vec; NPU 1.05 to 1.20 x | unchanged |
| HeteroLLM / HeteroInfer, [arXiv 2501.14794](https://arxiv.org/html/2501.14794v2) (search summary; read in memo-11, memo-12) | 2025, SOSP 2025 | GPU-NPU synchronisation about 400 µs; fast sync through unified memory on the 8 Gen 3 | R86's 200 to 232 µs launched join is in the published range; their sync needs a driver path the 660 did not give (R83 to R85) |
| llama.cpp build b13532, [release notes](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b13532) (through a summarising fetch; no absolute date on the page) | December 2026 | OpenCL work is all for the Adreno 850: cooperative-matrix GEMMs for prefill, MoE kernels, a fused gate/up GEMV | nothing for the 660 and nothing for decode; no two-column gemv |
| llama.cpp PRs [#20773](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/20773/overview), #20919, #20089, #18871 (search summary) | 2026-03 and before | flattened Q4_K, Q6_K and Q8_0 kernels for Adreno | known in memo-28; no new Q4_0 gemv form |
| WINA (ICLR 2026) and WiSparse, [arXiv 2602.14452](https://arxiv.org/abs/2602.14452) (search summary; WiSparse read in memo-28) | 2026 | weight-informed column scores, +2.9 points over TEAL at equal sparsity | the weight-norm score was closed here on the frozen files (+0.03 to +0.13 point, memo-24) |
| SVD sparsity predictors, [arXiv 2603.14110](https://arxiv.org/html/2603.14110v1) (search summary) | 2026-03 | training-free predictors of the gate, for ReGLU models | not SwiGLU; the ranker class is closed here (memo-13 S5) |
| DIP and cache-aware masking, [arXiv 2412.01380](https://arxiv.org/abs/2412.01380) (search summary) | 2024-12, MLSys 2025 | the mask prefers columns already in DRAM; simulated hardware | the nearest published idea to "choose the mask for the memory system"; section 3, C5 is its analogue here and is closed |
| D3, [arXiv 2503.08524](https://arxiv.org/html/2503.08524v1); LoRA-Drop, [arXiv 2601.02569](https://arxiv.org/abs/2601.02569); ConfLayers, [arXiv 2604.14612](https://arxiv.org/pdf/2604.14612) (search summaries) | 2025 to 2026-04 | per-token depth, temporal reuse with trained LoRA, layer-skip self-draft | per-token depth and layer-skip drafts are closed here by *host* screens (memo-11, memo-20); LoRA-Drop needs training |
| Parallel Token Prediction, [arXiv 2512.21323](https://arxiv.org/abs/2512.21323); FreeDave, [arXiv 2510.00294](https://arxiv.org/html/2510.00294) (search summaries) | ICLR 2026; NeurIPS 2026 | trained multi-token prediction; lossless parallel decoding for diffusion models | not training-free, or not autoregressive |
| Samsung GameSDK boost mode, [Unity provider changelog](https://docs.unity3d.com/Packages/com.unity.adaptiveperformance.samsung.android@4.0/changelog/CHANGELOG.html), [Samsung FAQ](https://developer.samsung.com/galaxy-performance/faq.html) (search summary) | 2021; deprecated from Android 16 | an app can ask for a short CPU or GPU boost; throttling may then come sooner | section 3, C8; whether it moves this phone's caps is not known |

Not found in two searches per topic: an exact, draft-free method above read rate ÷ bytes; a CPU + GPU decode split with a measured gain on
an Android phone since HeteroInfer; a published description of the A78 or X1 prefetchers. A miss is not proof of absence.

## 3. Candidates

"New" = in no earlier memo that I could find by search of the repository. Prices are rough and *estimated*; base for lane rows is Bonnie's
memo-31 centre at 2,150: (b) 8.24 / 7.41 / 7.47, (d) 9.30 / 8.15 / 8.05. CPU-only base is R86 part 2: 7.55 / 6.44 / 6.53 (*device*).

| # | candidate | new? | why earlier closures do or do not apply | rough price | kept |
|---|---|---|---|---|---|
| C1 | **K1g**, strips ordered by column inside tile groups, exact prefetch | new | R72, R79 and R86 Z closed K1's *arithmetic* variants; none changed the order of lines. memo-05 closed TR 512 on the M4 for its memory accumulators; K1g keeps TR 128's registers | on (d): +0.5 to +0.8 on each; CPU-only +0.2 to +0.7 at 2,150, nothing at 1,555 | **yes** |
| C2 | **GD**, column rule on the GPU's rows only, CPU dense | new combination (T49 is its mirror, never run) | "CPU-only column rule" (memo-28) is closed for speed; this uses the rule only where a kernel returns it (S2, tall shape) | about 9.0 / 8.0 / 7.9; frees about half the rule's points | **yes** |
| C3 | **LX**, lagged exchange: each engine sees the other's partial sum one sublayer late, so no engine waits | new | the nearest closure is the parallel block (+24 % / +2.3 % / +34 % for a quarter of the layers, *host*, memo-20). LX is half the rows missing half an update in all 64 sublayers, about twice that perturbation | would remove most of 24 to 29 ms of joins (+2 tok/s), at a cost far over 5 %; P(inside the budget) 0.03 | no |
| C4 | **EP**, one engine per token: the GPU runs the guessed next token as a whole pass while the CPU runs the current one; no row joins | new | speculation closures (R20) do not apply (two engines), but the GPU then needs attention and a head kernel, and campaign 1's whole-model OpenCL ran at 0.7 to 2.9 tok/s | two passes share 45.2 GB/s: 8.3 to 9.3 / 7.1 to 7.7 / 7.5 to 7.9 with every missing GPU kernel assumed at the row kernel's rate: about (b), under (d) | no |
| C5 | **RS**, run-shaping masks: fill short holes, drop isolated kept columns (the analogue of DIP's cache-aware mask) | new | block-granular masks are closed (2 to 5 % inside +4.5 %, memo-02). Filling holes of 1 to 3 lines keeps 83 to 90 % of the skipped lines: the mask becomes dense | 0 | no |
| C6 | **L0**, layer 0's q, k, v by token id (its input is the embedding alone) | new | – | 28 MB of 3.6 GB: under 0.6 ms, +0.04 tok/s; a full table is 0.79 GB | no |
| C7 | (row, block) skipping by the Q4_0 block scale times the block's input norm | new | block-granular input skip closed; here a line holds 3.5 blocks, so a saved line needs 4 skipped blocks in a row, and section 1 says even whole skipped lines are fetched | 0 | no |
| C8 | boost hint from the app (Samsung GameSDK boost, or a game-mode declaration) | new | memo-16 C8 closed ADPF because it only reads; a boost call writes. Thermal caps may not follow it | at most +0.3 (A78 1,555 → 2,150) and +0.45 (GPU 676 → 840) by Bonnie's table; P 0.1; phone-specific | rider only |
| C9 | **W2b**, width 2 where arithmetic is idle | memo-18 #1, memo-19 to 21; set aside by the owner 2026-12-13 | two inputs moved: b1s cut the A78's arithmetic by 18 % (*device*, R85) and R86 D showed that arithmetic is idle in decode; the column lane that replaced the family measured poorly | on (b) at 2,150: +1.1 to +2.9 at cg 1.5; −0.2 to +0.9 at cg 2.0. CPU-only: +0.2 to +2.3 on Yi, −0.6 to +0.6 on the other two | **yes**, for the owner |
| C10 | FF and B1: one join per FFN, one per attention block | memo-19, memo-29 (Bonnie's) | priced as insurance "if the cheap join fails"; it failed (R86 J) | 32 joins fewer at 208 + 85 µs: about +0.4 to +0.6 (flat arithmetic; Bonnie's model governs) | Bonnie's list |
| C11 | N3, the GPU's copy at 3 to 3.5 bits | memo-19, never screened | E5 (8 levels on all weights) cost +3 to +8 % (*host*, memo-20); on half the rows about +1.5 to +4 %: it competes with S2 for the same budget | up to +0.5 if the GPU is load-bound | no |
| C12 | HS, shortlist head | memo-30, "between" | E30-3: 1.014 to 1.020 at 17 to 24 % of the head's bytes | about +0.4 / +0.2 / +1.0; fits beside S2 only with the points GD frees | with GD |
| C13 | A55 helpers on strips | memo-28 lane D idea 2 | its premise (K1 leaves bus unused) is contradicted by section 1 | 0 if the first reading holds | as a probe cell |
| C14 | DD, the unused 32nd graph | owner refused 2026-12-14 | unchanged | about +3 %, +0.25 on a lane | owner's |

Fourteen candidates, eight new. Also checked and not listed as candidates: static column order by keep frequency (memo-05 T5: keep
frequency is 0.4 to 0.8 for 97 % of columns, h 0.002 to 0.005, so no order makes runs), rotations to a fixed subspace (memo-20, memo-24),
entropy coding with the idle arithmetic (a table decoder costs many times the 4 cycles per block there are), Hexagon and other units
(memo-23; nothing new today).

## 4. The kept items

### 4.1 K1g: hole-proof strips (bit-identical to K1)

**Mechanism.** K1 stores, per tile of 128 rows and per block of 32 columns, 4 lines of scales and then 32 lines, one per column. A kept
column's line sits between dropped columns' lines. K1g groups G tiles (G = 8 or 16) and stores, per group and block, the G × 4 scale lines
and then, per column, that column's G lines one after the other. The kernel is K1's, tile by tile, with the same registers and the same
order of integer and float sums; only the address of line (column c, tile t) changes: base + (4G + c·G + t) × 64. While it reads line
(c, t) it issues one `PRFM` for (c, t + 1), which the kept list says will be needed one tile pass later (about 10 µs).

- If a prefetcher runs N lines ahead, what it fetches is now the same column's next tiles, which are needed. Waste is left only at a
  group's end: about 0.4 × N ÷ G of the kept lines (5 to 10 % at G = 8, N = 1 to 2), against about 50 % today.
- If no prefetcher runs, the `PRFM` covers every line with zero waste.
- Costs to watch: a tile pass now sweeps a region of cols × G × 72 B (2.4 MB tall, 6.3 MB wide at G = 8) and touches one line in
  eight. On the wide shape that is 1,548 pages per pass against the A78's 1,280-entry second-level TLB (*from memory of Arm's manual, not
  checked today*), so the wide shape may need G = 4. The lines waiting for the next pass are 157 KB (tall) and 423 KB (wide) in a 512 KB L2.

**Bytes and milliseconds (*estimated*).** No new copy: the strips of stacks (c) and (d) in another order. Ceiling of the CPU rate: K1's
arithmetic, at least 19.4 GB/s touched at 2,150 and 14.0 at 1,555 (from Z's 16.95 at 1,881); beside the GPU the bus leaves 45.2 − 24.2 = 21.

| | 2,150 | 1,555 (model's rates; K1's arithmetic caps it nearer the first row) |
|---|---|---|
| (d) as measured: K1 12.95 beside, 17.41 alone | 9.30 / 8.15 / 8.05 | 8.96 / 7.89 / 7.72 |
| (d), K1g 16.5 beside, 19.4 alone | 9.87 / 8.61 / 8.52 | 9.50 / 8.37 / 8.11 |
| (d), K1g 19.0 beside, 19.4 alone | 10.08 / 8.79 / 8.68 | 9.68 / 8.50 / 8.30 |
| (c), K1g 19.0 beside (dense GPU rows) | 9.49 / 8.41 / 8.35 | 9.12 / 8.16 / 7.98 |

So (c) with K1g would pass (d) as measured, without a GPU column kernel. CPU-only: strips at 19.4 to 21.8 touched are 30 to 34
dense-equivalent against 25.8 to 29 dense, about +0.2 to +0.7 tok/s at 2,150 and a loss at 1,555.

**Perplexity.** None of its own: output equals K1's for the same mask (checked by `memcmp` on the host). The column rule's cost is P1's,
already gated (1.019 to 1.039, *host*).

**Cheapest test.** On existing data it is done: section 1 is that test, and it did not kill (a kill would have been K1 following the clock,
or a sum beside the GPU well under 40). The M4 cannot decide the rest (its prefetcher differs; memo-05). One device cell decides: E31-2
in section 7. **Pass:** best K1g ÷ K1 ≥ 1.30 beside the GPU row kernel (≥ 16.8 GB/s touched) and ≥ 1.10 alone, A78 cap ≥ 2,150.
**Kill:** < 1.08 beside the GPU. Prediction: 1.25 (80 %: 0.98 to 1.55); P(pass) 0.35, P(kill) 0.35.

**P(at least +1 tok/s on the slowest subject):** alone 0.03; on the lane 0.08. P(at least +0.5 on the lane) 0.3.

### 4.2 GD: the rule on the GPU's rows only

**Mechanism.** The lane splits every tensor by rows. The GPU's rows run S2 under the column rule where S2 pays (tall shape, kg 1.43);
the CPU's rows are stock dense rows from the served file (b1s applies). No strips, no strip copy, no CPU-side numerics change.

**Why now.** Section 1: the CPU returns at most about 15 % of what the rule skips, and R86 K: S2 returns 14 % on the tall shape and loses on the
wide one. The rule's cost should then be paid only on rows where a kernel returns it.

**Bytes and milliseconds (*estimated*, by differences in Bonnie's table: (d) − ((c) − (b)); her model has one keep for both engines, so
this stack is not in it):** about 9.03 / 7.96 / 7.93 at 2,150. If dense CPU rows beside the GPU run at R76's 20.7 instead of the
model's 18.1, it equals (d). Memory: the 1.5 to 1.7 GB of anonymous strips of (c) and (d) are not built; the CPU's rows stay file-backed
as in (b), so the total is (b)'s 3.6 / 4.1 / 4.1 GB.

**Perplexity (unmeasured).** The rule's error lands on about half of the rows of the tall tensors only. Expected about 0.5 to 0.65 of the
full rule's added points (1.9 to 3.9 points full, *host*, P1 gates), so 1.0 to 2.5 points. The freed points could carry HS on DeepSeek
(+1.4 points for about +1 tok/s there, E30-3 and R86-result) or a deeper keep on the GPU's tall rows (keep 0.5: about −3 ms, +0.25 tok/s).

**Cheapest test (host, perplexity; existing patch 0032 with a row bound):** E31-3. **Pass:** GPU-rows-only adds ≤ 0.65 × the full
rule's added points on each subject at both settings. **Kill:** > 0.9 ×.

**P(at least +1 on the slowest):** alone 0 (it is a lane form); on the lane 0.03. Its value is the budget and the memory, not the speed.

### 4.3 W2b: width 2 on idle arithmetic (exact; set aside 2026-12-13, the owner's to reopen)

**What moved since it was set aside.**
- b1s: 5.06 → 4.14 cycles per block on the A78 (*device*, R85). R86 D then showed the gain in decode is 2 to 5 %: the arithmetic it
  frees is idle, because decode is bus-bound above about 1,800 MHz.
- R86 P: beside the GPU the CPU has about 20 GB/s of bus and, with b1s, arithmetic for about 39 GB/s at 2,150 (*estimated*: 4.2 core
  equivalents × 2,150 MHz ÷ 4.14 cycles × 18 B). A second position on the CPU's rows is nearly free there.
- The column lane that replaced the family: CPU strips return 15 % or less of what they skip, S2 returns 14 % on one shape.

**Mechanism (memo-19's base, unchanged):** each pass carries the current token and a guessed next one (trained head plus the copy rule,
memo-21 V1); weights are read once for both. A right guess commits two tokens for one pass of bytes and one pass of joins.

**Price (*estimated*, `ebony-price31-out.txt`; a = cost of two columns ÷ one on the CPU, cg the same on the GPU; tokens per pass *host*,
memo-21: set 1.359 / 1.450 / 1.472, scored prompt 1.524 / 1.333 / 1.391):**

| on stack (b), 2,150 | set | scored prompt |
|---|---|---|
| base | 8.24 / 7.41 / 7.47 | |
| a 1.75, cg 1.5 | 9.66 / 9.18 / 9.18 | 10.63 / 8.53 / 8.78 |
| a 1.5, cg 1.5 | 10.17 / 9.69 / 9.65 | 11.18 / 9.02 / 9.24 |
| a 1.75, cg 2.0 (two launches) | 8.28 / 7.91 / 8.05 | 9.14 / 7.34 / 7.69 |
| a 1.75, cg 1.5, at 1,555 (base 7.90 / 7.15 / 7.12) | 8.34 / 7.93 / 7.93 | 9.20 / 7.36 / 7.58 |

- My decomposition of the base into body, joins, serial work and head is crude (body at 44 GB/s, the rest by subtraction); read the
  deltas, not the second decimal.
- CPU-only it stays closed: at R86 part 2's clocks, a 1.75 gives 7.71 to 8.75 / 5.81 to 6.25 / 6.02 to 6.30 against 7.55 / 6.44 / 6.53.
- **The deciding unknown is the one memo-19 named and nobody measured: the cost of a second column in an Adreno 660 row kernel** (D2).
  Upstream's `_mc3` cost 3.3 x (*device*, R75); a kernel that shares the weight load was never built.

**Perplexity.** None: greedy tokens identical by construction (a wrong guess is discarded). The lane's half precision is the lane's.

**Cheapest tests.** E31-4 (host count of a two-column b1s: **pass** a ≤ 1.6, **kill** > 1.85) and E31-5 (device rider: **pass**
cg ≤ 1.5, **kill** > 1.8). Both only if the owner reopens the family. Also needs a head sidecar per subject (memo-21), which adds to a
footprint Bonnie already puts at the edge on two subjects.

**P(at least +1 on the slowest):** alone 0.03; on the lane 0.2 (P(cg ≤ 1.6) 0.35, P(a ≤ 1.75) 0.7, and the decode above about 1,900 MHz).

## 5. If the lead wants one sentence per closed new idea

LX costs perplexity far over the budget by the parallel-block screen. EP is no faster than the row split and needs GPU kernels that do not
exist. RS turns the mask dense. L0 and C7 are under 1 ms. A boost call is worth at most 0.8 tok/s if it moved both caps, and is a one-line
rider on the next probe, not a lever.

## 6. Review of Bonnie's pricing (`bonnie-lane31.md`)

1. **The join tail (+85 µs, her largest correction) is sound, and charged the right way.** I reproduce 68 and 117 µs from a log-normal
   through R86's p50 and p90. A fixed split cannot absorb a late GPU, so the mean is the right statistic. Weak point, hers too: two
   quantiles. The next probe should print the mean.
2. **Stack (c) should leave the list, and (d) should be priced without strips.** Her note under the table says it: K1 beside the GPU is
   20.1 dense-equivalent and dense rows were 20.7 in R76. Section 1 says why. Her +0.3 for (c) comes from K1's rate after the GPU kernel has
   ended and from the model's 18.1 for dense rows, which is under both measured values. If dense b1s rows beside the GPU measure 20 or more,
   (c) − (b) is about zero and (b) rises by about 0.25 tok/s. The missing fourth combination, dense CPU with S2, is section 4.2.
3. **Her model cannot price that combination**: one keep value serves both engines (I tried: with `d` = 1 the S2 term drops out). A second
   keep is a small change and belongs to her.
4. **P cell 3 is not explained by her bus rule either.** The rule gives the CPU (S − GPU traffic); with S2 at 16.2 that leaves k1zm
   uncapped, and it ran at 0.81 of its alone rate. She anchors on the measured 14.39, which is the right thing to do, but the cause is open
   and decides whether S2's gain is real beside a busy CPU.
5. **The 2,150 band is anchored on today's decode, and the centre is not moved for the model's 7 to 11 % pessimism.** I agree with not
   moving it: the lane's CPU side is bus-bound beside the GPU, so the clock gain the model misses in CPU-only decode would mostly not carry over.
6. **Goal 7.0:** I have nothing against it. K1g's centre would move her (d) to about 8.5 to 8.7 on the slowest subject, which is inside her
   90 % value; it does not justify a higher number before its cell runs.

Not checked: her memory table, her P(resident), her 20,000-draw band (I ran her script only for the centre rows).

## 7. Lists for Tom (through the lead)

### 7.1 Test list

| # | test | where, cost | pass | kill | closes |
|---|---|---|---|---|---|
| E31-1 | K1g in `tools/c3_k1v_bench.c`'s harness: `memcmp` against K1 on three shapes, keeps 0.58 / 0.60 / 1.0, G 4 / 8 / 16, with and without `PRFM`, a broken control; print lines touched and 4 KB pages per tile pass | host, half a day, no model | 0 mismatches; lines touched equal K1's | a mismatch unfixed | whether K1g can go into a probe. Speed is not read on the M4 |
| E31-2 | probe cells, model-free, in Tom's Part C kit. Z form on cpus 4 to 7, ABBA, cold image: read, b1s, K1, K1g G8, K1g G8 + `PRFM`, K1g G16 + `PRFM`, and K1 on eight threads. P form: GPU row kernel beside b1s dense, beside K1, beside the best K1g; one cell S2 beside b1s. Caps and GPU MHz per cell | device, about 4 min; own lines in the pre-registration | best K1g ÷ K1 ≥ 1.30 beside the GPU (≥ 16.8 GB/s touched) and ≥ 1.10 alone, cap ≥ 2,150 | < 1.08 beside the GPU | K1g; the dense CPU rate beside the GPU (Bonnie's and Tom's open input); which reading of section 1 holds (eight threads faster than four = latency, not bus); the P cell 3 question |
| E31-3 | perplexity of the rule on rows [0, g) only, g ÷ n = 0.5 and 0.65, and its mirror (T49), same build as the full rule's reference; three subjects, 40 chunks, `-b 512` and `-ub 1` | host, about 2 to 3 laptop hours per subject | adds ≤ 0.65 × the full rule's points on each subject, both settings | > 0.9 × | GD's budget; (c)'s cost |
| E31-4 | two-column b1s: `memcmp` against two one-column calls; A78 issue count per block (`tools/c3_a78_pipes.py`) | host, half a day; **only if the owner reopens width 2** | a ≤ 1.6 | a > 1.85 | W2b's CPU side |
| E31-5 | GPU row kernel with two activation columns sharing the weight load, against one column, two shapes (memo-19's D2) | device rider; same condition | cg ≤ 1.5 | cg > 1.8 | W2b |
| rider | call the boost API if the class exists, print CPU and GPU caps before and 2 s after | device, seconds; observation, no line | – | – | C8 |

Order: E31-1 and E31-3 can start now (E31-3 loads a model, so after Tom's own checks). E31-2 rides on the first lane cell.

### 7.2 Try list

| # | lever | label | generic | price (*estimated*, 2,150) | build when |
|---|---|---|---|---|---|
| 1 | K1g strips | **bit-identical** to K1 for the same mask (the rule is 0032's declared numerics change) | yes: layout from the tensor shape only | (d) 9.30 / 8.15 / 8.05 → 9.87 to 10.08 / 8.61 to 8.79 / 8.52 to 8.68; no extra memory over (d) | after E31-2 passes |
| 2 | GD: S2 under the rule on the GPU's rows, stock dense CPU rows | **numerics change**, smaller than P1 | yes | about 9.03 / 7.96 / 7.93; 1.5 to 1.7 GB of strips not built; about half the rule's points | it is (d)'s form if E31-2 kills K1g; needs E31-3 |
| 3 | W2b on the lane | **bit-identical output** (greedy tokens); lane numerics unchanged | yes, with a head trained per subject by the committed script | (b) 8.24 / 7.41 / 7.47 → 9.66 / 9.18 / 9.18 (set) at a 1.75, cg 1.5; nothing at cg 2.0 | only on the owner's word, after E31-4 and E31-5 |

## 8. Next questions (ranked; input to the lead, not a queue)

1. Does K1g pass E31-2? It also settles the dense CPU rate beside the GPU, which moves stack (b) by about 0.25 tok/s.
2. Why did k1zm lose 19 % beside an S2 that moved only 16 GB/s?
3. Does the owner want width 2 priced into the lane's goal, or kept aside?
4. What does a second column cost on the Adreno 660 (memo-19's D2)? It has been the deciding unknown of the width-2 family since 2026-12-08.

## 9. Not done, limits

- The prefetcher explanation is inferred from rates. No counter was read; the A78's prefetchers are undocumented in what I could find.
- K1's arithmetic ceiling (19.4 at 2,150) is a lower bound from one cell at 1,881.
- GD's speed is taken by differences from Bonnie's table, not from a model that has it.
- W2b's base decomposition is crude; a and cg are assumed; tokens per pass come from memo-21's host runs (31 pairs on the scored prompt).
- Papers were read as abstracts or search summaries unless a row says otherwise. The TLB size in section 4.1 is from memory.
- Bonnie has not reviewed this file; her section 7 says it did not exist when she finished.
