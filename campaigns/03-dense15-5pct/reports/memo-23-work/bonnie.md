# memo-23 (Bonnie): the system and hardware side. How bytes reach the compute, without a guess

- **Date / author:** 2026-12-13, bonnie (`claude-fable-5-2`). Own lens this round (system and hardware); Ebony has the
  inference and model-math lens and has not read this. Not committed. No verdict here; the lead decides.
- **Owner, 2026-12-13:** the draft / speculation family is set aside as the main line; invent a different method for 12 tok/s
  on each of Yi-1.5-6B-Chat / Llama-2-7b-chat / DeepSeek-LLM-7B-chat (83.33 ms per metric token).
- **Labels:** *device* (phone, quoted from R69 to R81), *host* (the owner's Apple M4 Pro; relative only), *published*,
  *estimated* (arithmetic). **Every tok/s and every ms priced here is *estimated*; every probability is judgement. Nothing
  ran on the phone; nothing was built.** Triples are Yi / Llama-2 / DeepSeek.
- **Work files here:** `bonnie_price23.py` (output `bonnie-price23-out.txt`; loads memo-20's `joint20.py` unchanged, asserts
  memo-20's X1s row, adds width-1 rows and a per-stage byte share), `bonnie_spread23.py` (output `bonnie-spread23-out.txt`;
  reads R81's committed JSON with the parser's own token reader). Both run in seconds. No long job.

## 1. Answer

1. **Nothing on the system side reaches 12 on all three with evidence behind it.** P(12 on all three in a claim round) stays
   about **0.01** (judgement).
2. **Without a guess, the memory interface itself forbids 12 on Llama-2 and DeepSeek at stock bytes.** One position per pass,
   best dense lane (B7, head at the lane's rate, E6): 9.54 / 8.26 / 8.44 tok/s at 2,150 MHz; with the persistent kernel F
   10.75 / 9.16 / 9.31; with F and the bus at the LPDDR5 nominal 51.2 GB/s (no protocol loss at all) **11.84 / 10.04 / 10.23**.
   So every idea whose mechanism is "read the same bytes faster" (third reader, bank or page order, big pages, streams) ends
   at about 10 on two subjects. The read-rate question is answered in section 2.
3. **So a method without a guess must touch fewer bytes per token, and the only large byte cut with *host* evidence is the
   campaign's own first lever: column (input) sparsity.** It was closed on the CPU's kernel cost (R69 rule A, R79), never on
   perplexity, and never priced on the lane at one position per pass, because the lane's base was width 2 from 2026-12-08
   until today (two positions' masks union: memo-19, memo-21 B15).
4. **Top idea, B16: the column-sparse lane.** Both engines read only the kept input columns of a column-major shard; the GPU's
   float kernel has no row or column preference (*published*: 1.10 to 1.12 per touched weight on Apple GPUs), and beside the
   GPU the CPU has idle arithmetic to pay its column kernel's cost. Body bytes touched 0.627 / 0.703 / 0.703 at the measured
   frontiers (*host*, 40 chunks, both settings).

   | stack, one position per pass, tok/s | cool | 2,150 at the first token | 1,555 cap |
   |---|---|---|---|
   | L1 + E6: best dense lane, exact | 9.63 / 8.36 / 8.54 | 9.54 / 8.26 / 8.44 | 9.16 / 7.91 / 8.11 |
   | **C1 = L1 + column rule** | **12.50 / 10.16 / 10.24** | **12.39 / 10.05 / 10.14** | 11.74 / 9.53 / 9.68 |
   | C2 = C1 + F | 14.61 / 11.52 / 11.52 | 14.53 / 11.41 / 11.43 | 13.64 / 10.75 / 10.85 |
   | C2 with strip scales through E6's index | 15.19 / 11.88 / 11.85 | 15.11 / 11.76 / 11.76 | 14.17 / 11.07 / 11.15 |
   | **C2b = function split (B1) + F + E6 strips** | 15.80 / 12.34 / 12.22 | **15.82 / 12.29 / 12.19** | 15.07 / 11.75 / 11.71 |
   | for scale: memo-20's X1s (width 2, head's guess) | 11.68 / 10.80 / 10.87 | 11.54 / 10.61 / 10.77 | 10.20 / 9.21 / 9.61 |

5. **One paper route to 12 at 2,150 without any guess exists (C2b), with 0.2 to 0.3 tok/s of margin and about eight unbuilt
   things.** It is a ceiling, not a forecast. What it does not need: a guesser, training, a second GPU column (N1, memo-19's
   deciding cell D2). What it needs is in section 3.4. P(at least 10 on all three) about 0.10 (judgement).
6. **Two findings on the way.** At one position per pass the lane is nearly clock-insensitive (L1: 9.39 / 8.15 / 8.32 cool
   against 8.94 / 7.73 / 7.92 at the cap), so heat as a schedule is worth under 0.5 tok/s there. And R81's token-time spread
   is bursts of slow mat-vecs, not page faults (section 4, *device* data).

## 2. Why the device reads 29.9 GB/s, and what "closer to the peak" is worth

- **Facts.** CPU alone 28.6 to 31.4 GB/s, three cores as four, more streams worse (0.92 / 0.86), A55s added worse (0.82),
  insensitive to the core clock (*device*, R69). GPU alone 30.9. Both together 46.5 to 47.4 raw, 41.3 to 45.2 through kernels
  (*device*, R69, R74, R76). Nominal 51.2 (4 × 16-bit LPDDR5 at 3,200 MHz; DDR vote at 3,196 MHz, *device*, memo-12 r19).
- **Reading (unchanged from memo-11 exotic section 3.6, one source added).** The limit is per processor, on the SoC's memory
  path, not in the DRAM: the same 0.6 of nominal is *published* for one processor on a Snapdragon 8 Gen 3 (HeteroInfer). A
  downstream device tree for this SoC family lists the DDR table up to the 3,196 step (*published*, search summary), which
  fits "the DRAM is already at its top step". No source gives the root cause.
- **Consequence.** Only a second consumer raises the rate, and the lane already has it: 46.5 of 51.2 is 91 %. The rest is
  refresh, arbitration and turnarounds; an app cannot place physical pages or choose banks (memo-19).
- **Price of the whole family at one position per pass** (`bonnie-price23-out.txt` block 1):

  | | cool | 2,150 | cap |
  |---|---|---|---|
  | L1 + E6, bus sum 45.2 (kernels today, *device*) | 9.63 / 8.36 / 8.54 | 9.54 / 8.26 / 8.44 | 9.16 / 7.91 / 8.11 |
  | the same at 48.0 (a perfect third reader or perfect ordering) | 10.03 / 8.70 / 8.90 | 9.95 / 8.61 / 8.81 | 9.55 / 8.24 / 8.45 |
  | with F, at the nominal 51.2 | 11.90 / 10.12 / 10.32 | 11.84 / 10.04 / 10.23 | 11.30 / 9.57 / 9.79 |
  | with F and a free lossless decoder at the nibble entropy (bytes × 0.88) | 11.66 / 9.94 / 10.12 | 11.56 / 9.82 / 10.00 | 11.06 / 9.36 / 9.56 |

- **A principle that closes the "idle unit as decompressor or reader" ideas.** A unit helps the bus only if it *consumes* the
  weights. Anything that hands bytes back (video decoder, ISP, JPEG block, a DSP that decompresses, flash) returns them
  through DRAM: one write and one more read on the same bus. The consumers on this SoC are the CPU port, the GPU port and
  the Hexagon; the first two already take 91 %.

## 3. B16: the column-sparse lane at one position per pass

### 3.1 Mechanism

- **Rule (exists, *host*):** before each mat-vec, an input element under a fixed per-input threshold is treated as 0, so its
  weight column is not read (TEAL's rule; memo-02 H3, `tools/c3_colskip.py`). Thresholds are a calibration-derived sidecar
  table of the class allowed on 2026-11-19. Element-wise, the same in prefill and decode.
- **Layout:** each tensor re-laid column-major in strips of 32 columns (K1's layout, memo-05; SpQt's "zigzag" is the same
  idea on Q4_K). Values are the served file's own nibbles and scales. A kept share d of columns touches (4 + 32 d) ÷ 36 of
  the bytes (*host*, memo-05 T7); with E6's 11-bit scale index (2.75 + 32 d) ÷ 36.
- **GPU shard:** the lane's shard is a derived copy already; it is written in strips instead of rows. Kernel: one work item
  per tile of output rows, looping over the kept-column list. Arithmetic per touched weight equals the row kernel's (unpack,
  multiply, add); only the access pattern differs.
- **CPU shard:** K1's strip-register kernel inside ggml's pool. One thread measured 1.43 per kept weight against ggml plain
  (*device*, R79 cpu 4); against the leaner no-sub rows I take 1.6 (1.43 to 2.1). The re-laid CPU shard can be a mapped
  sidecar file, so it stays file-backed as the served file is today.
- **Why the CPU's kernel cost stops mattering.** R69's rule A compared a column kernel with the CPU's own port. Beside the
  GPU the CPU has 19.5 to 25 GB/s of bus and 31 (cap) to 50 (cool) GB/s of row-kernel arithmetic (*estimated* from *device*
  fits). memo-19 spent that slack on a guessed second position; B16 spends it on the column kernel. In the model C1 falls
  back to the dense lane only at a GPU cost of 3.6 to 4.0 per touched weight.
- **Shape of a token:** unchanged graph, four groups per layer, one position. No guess, no verification, no redo. Text is a
  function of the prompt (static thresholds), not of the phone's state.

### 3.2 Evidence that exists

| input | value | label |
|---|---|---|
| frontier inside the budget, k and v dense on the MHA models | Yi 42 % of columns: +2.63 % (`-b 512`), +3.95 % (`-ub 1`); Llama-2 40 %: +3.97 / +3.95 %; DeepSeek 40 %: +2.95 / +3.54 % | *host*, 40 chunks, SE about 0.7 (memo-07 `tom-split.md`; DeepSeek screened on the BOS copy, not the served file) |
| body bytes touched at those cells | 0.627 / 0.703 / 0.703 | *estimated* from shapes and the strip rule |
| GPU sparse mat-vec against dense | 1.22 / 1.51 / 1.78 × at 25 / 40 / 50 % skipped on Apple GPUs (Metal): 1.10 to 1.12 per touched weight; a naive sparse kernel under 0.2 × | *published* (SpQt v1, as read for memo-01) |
| the same, end to end | 1.45 to 2.15 × over llama.cpp at 50 %, five devices "from a phone to a desktop", Apple and NVIDIA GPUs | *published* (SpQt v2 abstract, summarising fetch today) |
| CPU strip kernel, one A78 | 0.713 of plain time at keep 0.5 | *device*, R79 T1b |
| CPU strip kernel, four threads | 1.698 of plain time with one or two threads off-core; about 1.04 on-core | *device*; *estimated* |
| UD (E-T25), for comparison | +1.8 to +2.5 %, bytes 0.806 / 0.834 / 0.834: L1 + UD 10.56 / 8.97 / 9.11 at 2,150 | *host*, full set; *estimated* |

No Adreno number exists for a strip kernel. No lane decode exists at any width.

### 3.3 Prices (`bonnie-price23-out.txt` block 2; centre kernels: GPU 1.15, CPU 1.6 per touched weight, select 0.3 ms)

| row | cool | 2,150 | cap |
|---|---|---|---|
| C1 centre (gap to 12, ms) | 12.50 / 10.16 / 10.24 (−3.3 / +15.1 / +14.3) | 12.39 / 10.05 / 10.14 (−2.6 / +16.2 / +15.3) | 11.74 / 9.53 / 9.68 |
| C1, free kernels: the byte cut alone | 12.63 / 10.27 / 10.37 | 12.53 / 10.16 / 10.26 | 11.96 / 9.69 / 9.83 |
| C1, GPU at 1.5 / at 2.0 | 12.26 / 10.00 / 10.09; 11.97 / 9.74 / 9.82 | 12.13 / 9.84 / 9.94; 11.66 / 9.51 / 9.64 | 10.97 / 8.92 / 9.03; 9.99 / 8.14 / 8.24 |
| C1, CPU at 2.1 | 12.36 / 10.06 / 10.16 | 12.25 / 9.94 / 10.04 | 11.09 / 8.99 / 9.12 |
| C1, Llama-2 one grid step back (35 %) | 12.50 / 9.84 / 10.24 | 12.39 / 9.72 / 10.14 | 11.74 / 9.24 / 9.68 |
| C1 with B7 at its low end | 11.54 / 9.43 / 9.55 | 11.29 / 9.27 / 9.41 | 10.48 / 8.69 / 8.86 |
| C1 on the centre base (no B7, head on the CPU) | 11.10 / 9.33 / 9.07 | 10.82 / 9.16 / 8.90 | 9.73 / 8.42 / 8.05 |
| C1b = column rule on B1 (function split, GPU attention) | 13.55 / 10.93 / 10.95 | 13.49 / 10.86 / 10.86 | 12.78 / 10.32 / 10.36 |
| **C2 = C1 + F** (gap) | 14.61 / 11.52 / 11.52 (−14.9 / +3.4 / +3.5) | 14.53 / 11.41 / 11.43 (−14.5 / +4.3 / +4.2) | 13.64 / 10.75 / 10.85 |
| C2, both kernels at the bad end (1.5, 2.1) | 14.06 / 11.11 / 11.13 | 13.45 / 10.65 / 10.70 | 11.64 / 9.24 / 9.26 |
| C2 + E6 strips | 15.19 / 11.88 / 11.85 | 15.11 / 11.76 / 11.76 (−17.2 / +1.7 / +1.7) | 14.17 / 11.07 / 11.15 |
| C2 + E6 strips, kept share 0.54 on the MHA models (scenario) | 15.19 / 12.46 / 12.39 | 15.11 / 12.34 / 12.30 | 14.17 / 11.59 / 11.64 |
| **C2b + E6 strips, measured frontier** | 15.80 / 12.34 / 12.22 | **15.82 / 12.29 / 12.19** (−20.1 / −2.0 / −1.3) | 15.07 / 11.75 / 11.71 |

- **Kept share of columns that 12 needs at 2,150** (measured frontier 0.58 / 0.60 / 0.60): C1 0.62 / 0.36 / 0.36; C2
  0.79 / 0.54 / 0.53; C2 with both kernels at the bad end 0.70 / 0.45 / 0.45.
- **Where a C2 token goes at 2,150 (ms per pass):** mat-vecs with joins 50.7 / 65.3 / 61.2, head 5.1 / 2.6 / 8.2, attention
  4.5 / 5.7 / 4.6, other 2.7 / 3.4 / 3.5. On C1 the mat-vec term is 62.5 / 77.1 / 72.3: at one position per pass the 128 joins
  per token cost 12 ms, which is why F is worth 1.4 tok/s here and B1 (64 joins) 0.8.
- **What generalised and what did not.** The rule holds on all three subjects at both settings (*host*), with different
  shapes: Yi (4 KV heads) takes 42 % everywhere; the two MHA models need k and v dense (plain 30 % costs Llama-2 +5.69 %).
  Yi passes 12 on C1 without F; Llama-2 and DeepSeek do not pass without F in any row.

### 3.4 What C2b needs, all unbuilt; and the single unknown

- The lane inside the decode graph; strip kernels on both engines; the re-laid shards; B4 (Q6_K head on the Adreno 660,
  unrun); B1's GPU attention (unrun on the 660) or B7's queue-ahead; a fast F (R75: the flag works, the fast kernel does not
  exist; P 0.25); E6's index on strip scales; the frontier confirmed on the frozen files; a batched strip kernel for the
  prefill (the rule applies there too; cost unknown).
- **The single unknown that decides B16:** the Adreno 660's cost per touched weight on a strip kernel (kg). Under 1.5 the
  byte cut survives almost whole; at 2.0 C1 loses 0.5 to 0.7 tok/s at 2,150 and 1.4 to 1.8 at the cap. Device only (D6); a
  PoCL count on the host screens it (T32).
- **The second unknown, host-testable now:** whether the frontier holds on the frozen served files (Llama-2's 40 % cell is
  0.5 point under the pass line; DeepSeek was screened with BOS) and how much a per-group allocation adds (memo-02: `down`
  and the attention inputs tolerate 50 %, `gate‖up` is the sensitive input). T30, T31.
- Not known: realised sparsity on chat text (thresholds are calibrated on wikitext-2 train; realised sparsity was within 1.5
  points on the test text, *host*, memo-02). T35.

### 3.5 Why B16 is not one of the closures

| closure | why it does not cover B16 |
|---|---|
| R69 rule A (column kernel k 3.06 against 1.67); bottleneck report "sparsity was closed in memo-02 / R69" | a CPU kernel against the CPU's own port. Beside the GPU the CPU's bus share is 0.65 to 0.83 of its port and its arithmetic is idle; the GPU has no column penalty by construction |
| R79 R3 dead, UD line closed (2026-12-04) | K1 on `down` on four CPU threads, CPU-only path, compute-bound at the cap, before no-sub and before the lane was reopened (2026-12-08). The perplexity side passed (E-T25) |
| memo-19 discard list, memo-21 B15: "UD under width 2", "zero-byte skipping needs the column kernel" | width 2: two positions' masks union (0.75 at keep 0.5). B16 runs one position |
| memo-18 section 2: "sparsity inside the budget 20 to 40 %" against a needed touch share of 0.40 / 0.34 / 0.29 | that need is for the CPU alone at the cap. On the lane with F the need is 0.79 / 0.54 / 0.53 kept |
| the draft / speculation family (set aside 2026-12-13) | no guess, no draft, no verification, no trained sidecar |
| memo-20 section 6 (low rank, delta reuse, progressive precision, shared reads, factored scales) | none is input sparsity; B16 re-codes nothing (the nibbles and scales are the served ones) |

Prior art, so that novelty is not overstated: the rule is TEAL's, the layout and the GPU kernel are SpQt's (Q4_K, Metal),
the two-engine split of a sparse model is PowerInfer-2's (hot neurons dense on the NPU, cold sparse on the CPU, ReLU models).
New here: the pairing with this phone's lane, where the CPU's idle arithmetic beside the GPU pays the column kernel.

## 4. Finding: what R81's token-time spread is made of (*device* data, read on the host)

`bonnie_spread23.py` on `reports/device/vollie-research-r45-2026-12-08T1445.json`, base arm, 18 runs, tokens 2 to 32.
"Slow" = above 1.10 × the run's median.

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| slow tokens of 186; clusters; runs with any | 13; 5; 4 of 6 | 13; 9; 3 of 6 | 15; 8; 3 of 6 |
| their excess, ms per metric token | 1.91 | 2.09 | 2.11 |
| share of the excess inside MUL_MAT | 0.91 | 0.77 | 0.71 |
| major faults per slow token / per other token | 1.6 / 8.9 | 7.3 / 14.3 | 3.9 / 5.4 |
| ms per major fault, within-run least squares | 0.018 | 0.026 | −0.047 |

- The spread is bursts of 1 to 7 consecutive slow tokens (0.2 to 1.2 s), with the mat-vecs 20 to 28 ms slower at the same
  reported A78 clock, in about half the runs.
- Major faults are not the cause: slow tokens have fewer than the others, and a fault prices at about 0.02 ms. The decode
  does take 5 to 14 major faults per token on the base arm (under 0.4 ms per token at that price).
- Candidates left: a worker off its core or sharing it for a second, a clock step between the two samples, a bus vote dip.
  The JSON has `thread_samples` and `clk_1hz` per run; T34 joins them. Worth at most 2 ms per metric token.

## 5. Ranked table

| # | idea | mechanism | price (tok/s at 2,150 unless said) | the unknown that decides it | cheap check: pass / kill | P |
|---|---|---|---|---|---|---|
| 1 | **B16 column-sparse lane, one position** | section 3 | C1 12.39 / 10.05 / 10.14; C2 14.53 / 11.41 / 11.43; C2b + E6 strips 15.82 / 12.29 / 12.19 | kg on the Adreno 660 | T32 (PoCL count): pass ≤ 1.25 operations per touched weight against the row kernel, kill > 1.5 or any element off. D6: pass kg ≤ 1.3, kill > 2.0 | C1 centre on all three 0.15; 12 on all three 0.01 |
| 2 | B17 strip scales through E6's index | 4 → 2.75 nibbles of scale per 32 weights; exact (at most 2,017 distinct scales per tensor, *host*, memo-20) | on C2: −2.7 / −2.6 / −2.5 ms (11.41 → 11.76 on Llama-2) | the table load inside a strip kernel | with T33: pass ≤ 1.05 × the strip kernel, kill > 1.10 | 0.5 |
| 3 | B18 remove the slow bursts | section 4 | at most −1.9 / −2.1 / −2.1 ms per metric token (+0.25 to +0.3 tok/s on C2) | what a burst is | T34: pass if placement or clock explains at least half of the 22 clusters; kill otherwise (no lever) | 0.3 |
| 4 | B19 "closer to the peak": third reader, bank or page order, big pages on a re-laid copy, streams | section 2 | ceiling at 48.0 GB/s: +0.35 to +0.41; with F at nominal 11.84 / 10.04 / 10.23 | none: priced at its ceiling | none proposed | closed by price as a route to 12 |
| 5 | B20 lossless decode-on-load on an idle unit | section 2 principle; entropy 3.76 bits per nibble (*host*, memo-18) | with a free decoder and F: 11.56 / 9.82 / 10.00 | none | none | closed (memo-18 S7 stands) |
| 6 | B21 clock and heat as a schedule | a self-chosen lower clock in bus-bound phases; a cooler prefill | L1 cool against cap: 0.40 to 0.45; C1: 0.56 to 0.76. Phases are 0.2 to 1.5 ms, shorter than a governor step | none | none | closed by price at width 1; N2 (memo-19) stays as it is |
| 7 | B22 idle units as arithmetic or decompressors | Hexagon 780 (v68), ISP, video decoder, flash | Hexagon: upstream's backend lists v73, v75, v79, v81 only (*published*); bus left 9 %. Video decoder: 8K at 30 fps class (*published*), about 1.5 GB/s, output through DRAM. Flash: about 2 GB/s through DRAM | none | none | closed |

## 6. Test list (host, for Tom; numbers continue memo-22's T29)

| # | test | decides | pass / kill (written now) |
|---|---|---|---|
| T30 | the column rule on the **frozen served files**, existing tools (`c3_colskip.py`, `c3_h3_grid.sh`), KleidiAI-build stock beside it: Yi 42 %; Llama-2 40 % and 35 %, k and v dense; DeepSeek 40 %, k and v dense, served unmodified. `-ub 1` 40 chunks, `-b 512` full set (E-T25's form) | B16's bytes | pass: at or under same-build stock × 1.045 at both settings (0.5 point left for the lane). Kill: Llama-2 above × 1.05 at 35 %, or Yi or DeepSeek above × 1.05 at their cell |
| T31 | per-group allocation on Llama-2 and DeepSeek: q and o 50 %, `gate‖up` 35 %, `down` 60 %, k and v dense, and its neighbours; thresholds from train text only | whether C2 reaches 12 without B1 (needs kept 0.54) | pass: at least 38 % of the body skipped at or under × 1.045, both settings, both subjects. Kill: nothing above 33.4 % inside |
| T32 | GPU strip kernel under PoCL (Tom's `tom_mc3t.cpp` harness): shard re-laid from served rows; output against a scalar reference in the same summation order; operations per touched weight against the noshuffle row kernel; 11008 × 4096 and 4096 × 11008, keep 1.0 and 0.6 | kg by count; identity | pass ≤ 1.25; kill > 1.5 or any element differs |
| T33 | K1 inside ggml's pool against no-sub rows (`tools/c3_k1v_bench.c`): one thread, hot, per touched weight at keep 0.6, k = 1 and k = 16 (prefill); with and without E6's index | kc; B17; the prefill | pass ≤ 1.6; kill > 2.5 (at 2.1 the model loses 0.1 tok/s at 2,150, 0.5 to 0.65 at the cap) |
| T34 | no build: join the 22 slow clusters of R81's base arm (and R80's) with `thread_samples`, `clk_1hz`, `workers_after` | B18 | as row 3 of section 5 |
| T35 | realised kept share per input on the prompt set and the official prompt (dump with the thresholds applied); a page of greedy replies beside stock's | B16's bytes on the scored text | kill: kept share above 0.65 on Llama-2 or DeepSeek on the official prompt |

T30, T34 and T35 need no new code. T30 is the largest (laptop hours). Every build is env-gated, off by default, model-generic.

## 7. Try list (device candidates; none is proposed for a kit; each needs the owner's exception and a pre-registration)

| # | cell (model-free probe) | what a pre-registration would test | kill |
|---|---|---|---|
| D6 | Adreno 660 strip kernel at keep 1.0 and 0.6, both shapes, alone and beside four CPU threads on K1; GPU at 840 and 676 MHz | kg; bus sum in touched bytes | kg above 2.0 at keep 0.6, or sum under 38 GB/s |
| D7 | K1 in ggml's pool on the four big cores beside the GPU, at 2,150 and a held 1,555 | kc beside the GPU; that every thread stays on-core (R79's failure) | kc above 2.5, or any thread off-core |
| D8 | residency: GPU strip shard plus the CPU shard as a mapped sidecar file, 40 passes | major faults per pass; the body held | not held (R75 x4r's rule) |

This route does not need memo-19's D2 (second GPU column). memo-20's ED1 (B7's start gap) and F's fast kernel still decide
the join term, which is larger here than at width 2.

## 8. Owner decisions this would need

1. **Base width.** The 2026-12-08 base is width 2. B16 runs one position per pass. Is that base wanted now that the guess
   family is set aside?
2. **Budget.** The column rule spends most of the +5 % (+2.6 to +4.0 % measured on 40 chunks). Nothing else that changes
   numerics fits beside it (G2, N3, E3 are out on Llama-2).
3. **Copies and sidecars.** A threshold table per model (allowed class, 2026-11-19); the GPU shard in strips; a re-laid CPU
   shard, in memory (the 2026-12-10 allowance) or as a derived sidecar file of about 1.4 to 1.6 GB on flash (*estimated*).
4. **Probe.** D6 would replace D2 in the lead's planned model-free probe.

## 9. Next questions (ranked; input to the lead, not a queue)

1. Does the column rule hold on the frozen files at both settings, and does a per-group allocation reach 38 % of the body on
   Llama-2 and DeepSeek (T30, T31)? It decides whether C2 or only C2b prices at 12.
2. What does a strip kernel cost per touched weight on the Adreno 660 (T32, then D6)?
3. Joins at one position: 128 per token, 12 ms. F, B1 or B7: which exists first? F is worth 1.4 tok/s here.
4. How sparse is the scored prompt under wikitext thresholds (T35)?
5. What are the slow bursts (T34)?
6. What does the prefill cost under the rule with a batched strip kernel, and what clock does the decode then start in?
7. Why do Llama-2 and DeepSeek need k and v dense, and is a cheaper protection enough (v only)? Ebony's lens.

## 10. Sources (2026-12-13)

- SpQt, "Practical activation sparsity for quantized LLMs on personal devices", arXiv 2511.04477 (abstract through a
  summarising fetch today; v2 listed 2026-11-20; kernel numbers as recorded from v1 in `memo-01-work/bonnie-draft.md` and
  `ebony-draft.md`): <https://arxiv.org/abs/2511.04477>
- ActiveFlow, arXiv 2504.08378v2 (summarising fetch today; top-k sparsity with self-distillation, so not usable on stock
  weights; TEAL at 50 % on LLaMA-3-8B 6.09 → 7.78): <https://arxiv.org/html/2504.08378v2>
- PowerInfer-2, arXiv 2406.06282v3 (search result today, read for earlier memos): <https://arxiv.org/html/2406.06282v3>
- llama.cpp Hexagon backend documents (search summary today: experimental; v73, v75, v79, v81; no v68):
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/snapdragon/README.md>,
  <https://sources.debian.org/src/llama.cpp/7593%2Bdfsg-3/docs/backend/hexagon/README.md>
- Snapdragon 888 video (search summary today; 8K at 30 fps, 4K at 120 fps in secondary tables; Qualcomm's own brief was not
  opened): <https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/prod_brief_qcom_sd888_5g_0.pdf>,
  <https://www.cnx-software.com/2020/12/03/qualcomm-snapdragon-888-specifications-cortex-x1-a78-a55-processor-with-snapdragon-x60-5g-modem/>
- Downstream DDR bandwidth table for the Lahaina family (search summary today; the 3,196 entry):
  <https://gitlab.e.foundation/e/devices/android_kernel_fairphone_fp5/-/commit/3a2d0a2e08966a94c7219677ba0644fca4c95200>
- Repository: bottlenecks-2026-12-08.md; memo-18 to memo-21; memo-22-work (both); memo-11-exotic section 3.6; memo-02 H3;
  memo-05 (K1, T7); memo-07-work (`tom-split.md`, `bonnie-reprice.md` addendum); memo-13-work `bonnie-ud-check.md`; R69, R79,
  R81 results; `results.csv` (E-T25); `tools/c3_decode_parse.py`.

**Not done:** no device run, no build, no kernel, no `llama-perplexity` run. The frontier cells are 40-chunk *host* screens
from 2026-11-22, not on the frozen DeepSeek file. kg 1.15 is another vendor's GPU; kc 1.6 is one A78 in a probe pool scaled
by a guess for no-sub. In the script kc also slows the dense k, v rows and the head (slightly pessimistic), and the GPU share
of each strip tensor is chosen as for rows. The prefill under the rule is not priced. Realised sparsity on chat text is not
measured. The joins, B7, B1 and F constants are memo-19's and memo-20's, fitted at width 2 on one matrix size. The spread
analysis is one session. Every source marked "search summary" was not read; SpQt v2's body was not read. Ebony has not
reviewed this.
