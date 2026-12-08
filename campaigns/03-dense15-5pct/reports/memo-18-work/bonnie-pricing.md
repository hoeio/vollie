# c3 memo-18 work (Bonnie): one pricing model for every paradigm

- **Date / author:** 2026-12-08, bonnie (`claude-fable-5-2`). Not committed. No verdict here. Nothing was measured this round.
- **Labels.** *device* = phone values quoted from R69, R72, R74, R75, R80, R81 and `bottlenecks-2026-12-08.md`; *host* = laptop,
  relative only; *estimated* = arithmetic. **Every tok/s, every "needed" value and every pass time below is *estimated*.**
  Triples are Yi / Llama-2 / DeepSeek.
- **Script:** [bonnie_price18.py](bonnie_price18.py) (`python3 -I -B`). It asserts that k = 1 gives R81's graph medians and that it
  reproduces the bottleneck report's floor 8.49 / 7.39 / 7.42 and needed read rate 43.3 / 51.1 / 50.6.
- **Base:** R81 base arm: choice A, plain Q4_0 rows, no-sub on, A78 at 1,555 MHz; 5.92 / 5.13 / 5.11 tok/s (*device*).

## 1. The model

    ms per committed token = pass(k) ÷ tau + O                                   goal: ≤ 83.3 (12 tok/s)

    pass(k)  = Q(k) + H(k) + k × (fa + oth) × cl + (k − 1) × draft_ms + joins
    Q(k)     = max(bus, cpu) + 0.32 × min(bus, cpu)
               bus = bytes_q × b ÷ R          cpu = KQ × s × cl × (1 + e × (k − 1))
    H(k)     = the same form for the head (bytes_h, KH, e_h)
    cl       = 1,555 ÷ effective MHz;   tau = committed tokens per pass (chain of k − 1 drafts: (1 − a^k) ÷ (1 − a))

| symbol | meaning | value | label |
|---|---|---|---|
| bytes_q | Q4_0 mat-vec bytes per pass (FFN + projections) | 3.114 / 3.643 / 3.415 GB | *estimated* from shapes |
| bytes_h | head bytes per pass (Q6_K) | 0.215 / 0.108 / 0.344 GB | *estimated* |
| R | CPU read rate | 29.9 GB/s | *device* (R69, R72) |
| Q(1), H(1) | Q4_0 mat-vecs, head, per token at 1,555 | 136.7 / 159.4 / 148.9; 11.9 / 5.9 / 19.0 ms | *device* (R81 base) |
| fa, oth | flash attention; all other ops (with the per-op median residue) | 6.4 / 8.1 / 6.6; 3.8 / 4.8 / 5.0 ms | *device* |
| KQ, KH | arithmetic terms solved from Q(1), H(1) | 101.7 / 117.4 / 108.4; 9.6 / 4.7 / 15.3 ms at 1,555 | *estimated* (fit) |
| bus term of Q | bytes_q ÷ R | 104.1 / 121.8 / 114.2 ms | *estimated* |
| O | per metric token outside the graph: 32nd graph + spread (token-1 excess 3.6 / 6.7 / 7.0 assumed removed) | 6.4 / 9.9 / 9.0 ms | *device* |
| **graph budget** | 83.3 − O (the bottleneck report's line) | **76.9 / 73.4 / 74.3 ms** | *estimated* |
| b, s | bytes and kernel arithmetic per weight against the no-sub Q4_0 dot | 1, 1 at stock | – |
| e | arithmetic of each extra position ÷ the first position | see §2 | – |

Reading of the fit: with no-sub on at 1,555 MHz the bus term and the arithmetic term are about equal (KQ ÷ bus 0.95 to 0.98). So
**any change that adds arithmetic to a pass is paid in full from the first unit, and any byte cut is paid only 0.32 unless
arithmetic falls with it.** This is what every paradigm meets first.

Clock check: the model's graph at the 2,150 state is 143.6 / 162.1 / 161.8 ms against thin *device* rows 145.1 / 156.1 / 148.2
(7 / 10 / 4 tokens). It is conservative for DeepSeek. No decode has ever run uncapped (memo-16), so the "uncapped" columns
(A78 2,419, X1 2,841) are the model's, not the phone's.

## 2. Verifying k positions in one pass on the CPU

**What the phone says about batched arithmetic (*device*):**
- The plain path has no batch economy. R80's no-sub prefill is 19.65 / 28.16 / 21.58 s for 156 / 186 / 156 prompt tokens: 126 / 151 /
  138 ms per position at batch 156 and mixed clocks (much of it above 1,555), against a 1,555 MHz decode graph of 159 / 178 / 180 ms.
  Taking attention and other ops out, a batched position costs 1.15 to 1.19 × KQ. **e ≈ 1.0 or worse as built.** ggml shares the weight
  read (16 × 16 tiles) but repeats the whole dot per position.
- Campaign 1 R20 (*device*): verifying k tokens costs about k × one token.
- No k-position kernel has run on the phone for these files. The GPU's multi-column kernel `_mc3` cost 3.3 / 3.9 / 4.5 × one column
  at 2 / 3 / 4 columns (*device*, R75).

**e for a kernel that would have to be built (*estimated*, counts):**
- Plain rows, unpack once, then per position 2 SDOT + SCVTF + FMUL + FMLA: 5 of the no-sub kernel's 8 vector operations repeat.
  **e = 0.625 (0.50 to 0.75).** Bit-identical if each position keeps stock's accumulation order (memo-16 C2, not built, H3 not run).
- Packed layout (KleidiAI class): e = 0.45 (memo-10). It needs a copy of the whole body, which arm A′ does not contain.
- The per-block scales force a float step per block per position, so the two SDOT are not the whole floor; I do not price e under 0.45.
- Head: e_h = 0.8 (0.6 to 1.0). An exact verify needs the argmax at every position.

**Pass time and tokens per pass needed for 12** (dedicated kernel, e 0.625, e_h 0.8, a free draft):

| k | pass ms at the 1,555 cap | tau needed, cap | pass ms uncapped | tau needed, uncapped |
|---|---|---|---|---|
| 1 | 158.8 / 178.2 / 179.5 | 2.06 / 2.43 / 2.41 | 139.6 / 157.5 / 157.2 | 1.81 / 2.14 / 2.12 |
| 2 | 238.6 / 265.2 / 267.1 | 3.10 / 3.61 / 3.59 | 162.2 / 181.7 / 183.9 | 2.11 / 2.47 / 2.47 |
| 3 | 320.1 / 355.3 / 358.7 | 4.16 / 4.84 / 4.83 | 210.8 / 234.3 / 236.4 | 2.74 / 3.19 / 3.18 |
| 4 | 401.5 / 445.3 / 450.3 | 5.22 / 6.06 / 6.06 | 261.0 / 289.7 / 292.8 | 3.39 / 3.95 / 3.94 |
| 6 | 564.4 / 625.4 / 633.5 | 7.34 / 8.52 / 8.52 | 361.4 / 400.7 / 405.7 | 4.70 / 5.46 / 5.46 |
| 8 | 727.4 / 805.6 / 816.7 | 9.45 / 10.97 / 10.99 | 461.7 / 511.6 / 518.5 | 6.00 / 6.97 / 6.98 |
| 12 | 1,053 / 1,166 / 1,183 | 13.7 / 15.9 / 15.9 | 662.4 / 733.5 / 744.2 | 8.61 / 9.99 / 10.01 |
| 16 | 1,379 / 1,526 / 1,550 | 17.9 / 20.8 / 20.9 | 863.1 / 955.4 / 969.9 | 11.2 / 13.0 / 13.1 |

**At the cap tau needed exceeds k at every k: a perfect draft does not reach 12.** The reason is the price of one more position:

| ms per extra position (arithmetic side) | 1,555 cap | 1,785 state | 2,150 state | uncapped | budget |
|---|---|---|---|---|---|
| e 0.625 (plain, dedicated kernel) | 81.5 / 90.1 / 91.6 | 68.2 / 75.4 / 76.7 | 57.4 / 63.4 / 64.5 | 50.2 / 55.5 / 56.4 | 76.9 / 73.4 / 74.3 |
| e 0.45 (packed class) | 61.7 / 68.6 / 69.6 | 51.7 / 57.4 / 58.3 | 43.5 / 48.3 / 49.0 | 38.0 / 42.2 / 42.9 | same |
| e 1.0 (as built) | 121.5 / 135.0 / 135.3 | – | – | 74.9 / 83.2 / 83.4 | same |
| largest e whose extra position fits the budget | 0.58 / 0.48 / 0.47 | 0.73 / 0.60 / 0.60 | 0.90 / 0.75 / 0.75 | 1.05 / 0.87 / 0.89 | – |

**Break-even chain acceptance (per-token a, draft free; "none" = no k reaches 12 even at a = 1):**

| kernel, clock state | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| e 0.625, 1,555 cap (every decode on record) | none | none | none |
| e 0.625, 1,785 state | 0.99 at k 16 | none | none |
| e 0.625, 2,150 state | 0.95 at k 6 (tau 5.3) | 0.99 at k 14 | 0.99 at k 14 |
| e 0.625, uncapped | **0.89 at k 4 (tau 3.39)** | **0.96 at k 7 (tau 6.2)** | **0.96 at k 7 (tau 6.2)** |
| e 0.45, 1,555 cap | 0.98 at k 12 | none | none |
| e 0.45, uncapped | 0.79 at k 4 (tau 2.92) | 0.89 at k 5 (tau 3.98) | 0.88 at k 5 (tau 3.97) |
| e 1.0 (as built), any state | none | none | none |

Draft cost moves the uncapped e 0.625 row to 0.91 / 0.97 / 0.97 at 3 ms per drafted token, 0.95 / 0.99 / 0.99 at 10 ms, none at
25 ms. Measured guessers: head top-1 0.379 / 0.497 / 0.438 (*host*, tom-head.md; DeepSeek *estimated*); retrieval is below the head
(*host*, memo-11). A longer batched pass also carries more heat than a width-1 decode, and width-1 decodes already sit at the cap.

**Rule for a paradigm of the "more tokens per weight read" kind:** it must show (1) tau, measured on the host on the prompt set,
(2) its arithmetic per extra position, and (3) which clock state it assumes. On the CPU alone at the cap it needs e ≤ 0.47 to 0.58
before tau matters at all; that is below the packed kernel's count on two of three subjects.

## 3. More than one engine on the bus

*Device* inputs: CPU alone 29.9 GB/s read; GPU alone 30.9 to 31.1 read; CPU + GPU together 46.5 read (R72), 41.3 with the real
kernels (19.8 + 21.5, R74); GPU Q4_0 gemv alone 17.5 to 18.3 (R74); join 162.3 µs effective (R75); nominal LPDDR5 51.2 GB/s
(*published*). GPU-lane work ended by owner decision on 2026-11-26; using the GPU or the DSP again is an owner decision.

| width 1, whole graph at the aggregate rate, attention and other ops kept | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| read rate that 12 needs, zero joins, nothing but bytes (bottleneck report) | 43.3 | 51.1 | 50.6 GB/s |
| the same with fa + oth kept | 49.9 | 62.0 | 59.9 |
| the same with 64 joins (10.4 ms) | 59.1 | 74.8 | 71.8 |
| tok/s at 41.3 GB/s, joins 0 / 10.4 ms | 10.29 / 9.29 | 8.80 / 8.06 | 8.96 / 8.20 |
| tok/s at 46.5 GB/s, joins 0 / 10.4 ms | 11.34 / 10.14 | 9.66 / 8.78 | 9.86 / 8.94 |
| tok/s at 51.2 GB/s (nominal; a third engine cannot pass it), joins 0 / 10.4 ms | 12.25 / 10.87 | 10.41 / 9.39 | 10.64 / 9.58 |

- **No number of engines reaches 12 at width 1 on stock bytes for Llama-2 or DeepSeek:** they need more than the nominal bus. Yi needs
  49.9 of 51.2 with free joins. CPU + GPU already read 0.91 of nominal; HeteroInfer (*published*, memo-11) saw 0.875 for GPU + NPU on
  a later chip. A DSP as a third reader can add at most about 10 % of bytes.
- **Engines plus k positions.** rate(k) = min(bus sum, CPU(k) + GPU(k)), 64 joins:

| | k | pass ms | tau needed | chain a needed |
|---|---|---|---|---|
| bus 41.3, GPU 21.5 GB/s, an extra position = a second launch (cg 2.0, R75's fallback) | 1 | 101.2 / 114.1 / 113.0 | 1.32 / 1.55 / 1.52 | none |
| | 2 | 143.3 / 161.9 / 158.3 | 1.86 / 2.20 / 2.13 | 0.86 / none / none |
| | 4 | 259.0 / 294.0 / 286.9 | 3.37 / 4.00 / 3.86 | 0.89 / none / 0.98 |
| bus 46.5, GPU extra position at 0.25 (cg 1.25, never built; measured `_mc3` 3.3) | 1 | 92.2 / 104.0 / 102.8 | 1.20 / 1.42 / 1.38 | none |
| | 2 | 123.2 / 139.5 / 136.3 | 1.60 / 1.90 / 1.83 | **0.60 / 0.90 / 0.83** |
| | 3 | 160.2 / 182.5 / 177.9 | 2.08 / 2.48 / 2.39 | 0.65 / 0.82 / 0.78 |

  The second block is the only place in this file where a guesser near 0.8 would do, and it stands on a GPU kernel that R75 measured
  2.7 × dearer than assumed and on a join design that R76 did not build. This table has no heat term; R76 saw the first cap at 14 s.

## 4. Re-encoding at runtime to b bits

Bytes of the Q4_0 mat-vecs scale with b ÷ 4.5; the head is kept. s = arithmetic per weight of the new kernel ÷ the no-sub dot.

| kernel s, clock | bits per weight that 12 needs | tok/s at 3.0 bpw | tok/s at 2.0 bpw |
|---|---|---|---|
| 1.0, cap | none | 6.56 / 5.81 / 5.80 | 6.89 / 6.12 / 6.09 |
| 0.75, cap | none | 7.87 / 7.01 / 6.88 | 8.36 / 7.46 / 7.29 |
| 0.5, cap | 0.53 / none / none | 8.76 / 7.77 / 7.51 | 10.62 / 9.55 / 9.09 |
| 0.25, cap | 2.01 / 1.67 / 1.38 | 9.43 / 8.38 / 8.04 | 12.06 / 10.84 / 10.10 |
| 1.0, uncapped | none | 8.99 / 7.89 / 7.80 | 10.08 / 8.93 / 8.80 |
| 0.75, uncapped | 1.96 / 0.77 / none | 9.41 / 8.27 / 8.14 | 11.97 / 10.64 / 10.26 |
| 0.5, uncapped | 2.22 / 1.82 / 1.65 | 9.88 / 8.68 / 8.51 | 12.81 / 11.35 / 10.86 |
| 0.25, uncapped | 2.44 / 2.03 / 1.86 | 10.39 / 9.14 / 8.92 | 13.69 / 12.15 / 11.52 |

- The bottleneck report's "69 / 59 / 59 % of the bytes" (3.1 / 2.6 / 2.65 bpw) is the bus term alone. With arithmetic counted,
  **12 needs about 1.4 to 2.4 bpw and a kernel at a quarter to a half of the no-sub dot.**
- What is known about the two inputs:
  - s: Tom's U2 (*host*, contended): a faithful 2-bit table kernel at 0.84 to 0.96 and a 3-bit one at 1.21 to 1.34 of the packed Q4_0
    gemv. ggml's Q3_K ran at 1.73 on the phone (*device*, R72). No kernel under 0.8 has been seen at any bit width.
  - PPL: the repo has no host perplexity of any re-encoded subject (memo-11 U1 was never run). *Published* Llama-2-7B ladder
    (memo-11 §4, a third party, train split): against Q4_0, 3.44 bpw is +2.2 % (imatrix codebook) to +5.3 % (uniform), 2.5 to 2.7 bpw
    +13 to +20 %. A re-encode of already-quantised weights is not better than that.
  - So the budget ends near 3.3 to 3.9 bpw and the goal starts under 2.4: **a factor of about 1.5 in bits is missing before the
    kernel question is asked.**
- Any re-encoded copy of the body is a derived copy outside arm A′ (owner decision needed) and a numerics change (one budget, both
  batch settings).

## 5. What 12 tok/s needs, per model (the table to judge paradigms with)

| lever alone, everything else as R81's base | Yi | Llama-2 | DeepSeek | what is known |
|---|---|---|---|---|
| graph ms per committed token | ≤ 76.9 | ≤ 73.4 | ≤ 74.3 | now 158.8 / 178.2 / 179.5 (*device*) |
| tokens per pass at k = 1 cost (a free second opinion) | ≥ 2.06 | ≥ 2.43 | ≥ 2.41 | nothing commits more than 1 token for a width-1 pass |
| tokens per pass, CPU, dedicated kernel, cap | impossible at any k | impossible | impossible | – |
| tokens per pass, CPU, dedicated kernel, uncapped | ≥ 3.39 at k 4 (a ≥ 0.89) | ≥ 6.2 at k 7 (a ≥ 0.96) | ≥ 6.2 at k 7 (a ≥ 0.96) | best guesser top-1 0.38 / 0.50 / 0.44 (*host*); no uncapped decode on record |
| arithmetic per extra position, if tau is to matter at the cap | e ≤ 0.58 | e ≤ 0.48 | e ≤ 0.47 | counts: 0.625 plain, 0.45 packed; as built 1.0 |
| aggregate read rate, width 1, zero joins | ≥ 49.9 GB/s | ≥ 62.0 | ≥ 59.9 | 41.3 with kernels, 46.5 read, 51.2 nominal |
| CPU + GPU at 46.5 with a cheap GPU second position, k 2 | a ≥ 0.60 | a ≥ 0.90 | a ≥ 0.83 | the GPU kernel measured 3.3 ×, not 1.25 × |
| bits per weight, kernel s 0.5, uncapped | ≤ 2.2 | ≤ 1.8 | ≤ 1.65 | budget ends near 3.3 to 3.9 bpw (*published*); no kernel under s 0.8 |
| bytes **and arithmetic** together, width 1 (weights never touched, as a share of the body) | ≤ 0.44 | ≤ 0.36 | ≤ 0.36 (at the cap, head screened to half) | column / row sparsity inside the budget: 20 to 40 % (*host*), UD closed (R79) |

Last row: with touches cut to a share x of the body in bytes and arithmetic at once, graph = x × Q(1) + H + fa + oth; solving for the
budget gives x = 0.40 / 0.34 / 0.29 with the head kept and 0.44 / 0.36 / 0.36 with the head screened to half.

**Three sentences for the joint memo.**
1. Bytes are not the only floor. At the cap the arithmetic term equals the bus term, so a paradigm must cut **weight touches**
   (bytes and arithmetic together) to about 0.3 to 0.44 of the body per committed token, or it does not reach 12 whatever else it does.
2. "Several tokens per pass" divides the bytes by tau but multiplies the arithmetic by 1 + e (k − 1). On this CPU that trade only
   pays above about 2,150 MHz and with acceptance at 0.9 or more.
3. A second engine adds bus (to 41 to 46 GB/s) and arithmetic, and is the only route in which a 0.6 to 0.9 guesser is enough; its
   two measured costs (join 162 µs, GPU second position 3.3 ×) are what closed it in R75 and R76.

## 6. Limits of this model

- KQ and KH come from a two-term fit (0.32 coupling, memo-15); the split between bus and arithmetic at 1,555 is not measured directly.
- e 0.625 and 0.45 are operation counts. R72 and R80 both showed the A78 landing 10 to 20 % above a count.
- "Uncapped" has no decode on record; the 1,785 and 2,150 rows rest on 5 to 24 tokens per model.
- O is held per metric token. With several tokens per pass the unused last pass grows with k; that is against the paradigm, not for it.
- tau as a chain with one acceptance per token; a tree or a block draft needs its own tau, which the script takes directly.
