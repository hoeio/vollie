# c3 memo-18 work (Ebony, scout): paradigms that change tokens per byte or bytes per second

- **Date / author:** 2026-12-08, ebony (`claude-fable-5-2`). Not committed. No verdict here. **Bonnie has not reviewed this**; §6
  lists what I ask her to attack. She prices and writes `memo-18-paradigms.md`.
- **Question (owner, 2026-12-08):** research continues "destructive creative": a new compute system, framework or inference method,
  not another kernel tweak. Base: `reports/bottlenecks-2026-12-08.md` (R81 base arm, no-sub on).
- **Labels:** *device* = phone values quoted from R69 / R72 / R74 / R75 / R76 / R81; *host* = this laptop (Apple M4 Pro), my own
  measurement today (§3 S7 only); *estimated* = arithmetic; *published* = another group's number, with how much of it I read (§7).
  Triples are Yi / Llama-2 / DeepSeek. Goal 12 tok/s = 83.3 ms per metric token.
- **Work files (untracked, this folder):** [ebony_ceil18.py](ebony_ceil18.py) (every *estimated* number of §2 and S1, self-checked
  against the bottleneck report's 8.49 / 7.39 / 7.42 floor); [ebony_q4ent.py](ebony_q4ent.py) (nibble entropy of the served files).
- Nothing ran on the phone. Nothing was built.

## 1. Answer first

1. **I found no paradigm that reaches 12 tok/s on all three subjects under the terms, and I can now say why in one table (§2).**
   On the frozen Q4_0 bytes, with zero arithmetic and zero overhead, 12 on Llama-2 and DeepSeek needs 51 GB/s: the LPDDR5 data-sheet
   peak (51.2). The most the phone has shown from all its engines together is 46.5 GB/s as a raw read and 41.3 GB/s through real
   kernels (*device*). So the stock-bytes route is closed for two subjects by measurement, not by a missing idea.
2. **"More tokens per byte" does not escape it.** Every exact multi-token method (lookahead, Jacobi, prompt lookup, mask probing,
   self-speculation, draft heads) shares the weight *read* between positions but pays the *arithmetic* of every extra position. At
   the 1,555 MHz cap the four big cores are already at their arithmetic limit (compute term about equal to the bus term, *device*,
   S1), and the GPU's arithmetic (17.5 to 18.3 GB/s of Q4_0, *device*) is no larger than its share of the bus. The SoC has no idle
   arithmetic to spend on a second position. Width 2 with the measured heads prices at 5.6 / 5.4 / 5.2 capped and 7.1 / 6.9 / 6.5 at
   2,227 MHz (*estimated*).
3. **"Fewer bytes from the frozen file" has a new hard number:** the served Q4_0 nibbles carry 3.76 bits of entropy (*host*, all
   three), so a lossless re-coding saves at most 5 to 9 % of the bytes, before any decode cost. Closed.
4. **New facts found today that close doors:** llama.cpp's Hexagon backend gained v68 support (2025-11-24), and on a v68 chip it
   generates 3 times slower than the CPU on a 1B model with a 2,048 MiB session (*published*, PR text). Training-free mask probing
   (ESP, ICML 2026) gets 1.5 to 1.7 tokens per call only by verifying 30 to 60 candidate positions per call. Diffusion language
   models (Dream-7B, LLaDA-8B) run in llama.cpp but pay the arithmetic of the whole window at every step.
5. **What is left is a change of terms, and I priced each one honestly (§4):** a lower-bit served file with a table-lookup kernel
   (8.7 at 3 bits, about 10 at 2 bits, and no post-training file of Llama-2 inside F16 × 1.20 is small enough for 12 on the CPU port); the whole-SoC
   lane the owner closed on 2026-11-26 (ceiling 11.5 / 9.9 / 10.0 at 41.3 GB/s before heat); accepting drafts that are not
   identical (at most × 1.25, blocked by the metric clause). None reaches 12 on all three.
6. **P(12 on all three, frozen files, terms as written): under 0.001** (judgement, unchanged). P(a term change of §4 reaches 12 on
   all three): about 0.01 to 0.02.

## 2. The ledger: what the phone can do if everything else were free (*estimated* from *device* inputs)

`ebony_ceil18.py`. Bytes 3.33 / 3.75 / 3.76 GB per token; the 32nd graph and spread (6.4 / 9.9 / 9.0 ms) kept, token-1 excess removed.

| assumption (zero arithmetic, zero overhead, exact output) | tok/s | source of the rate |
|---|---|---|
| today, measured | 5.92 / 5.13 / 5.12 | *device*, R81 base |
| CPU port, 29.9 GB/s | 8.49 / 7.39 / 7.42 | *device*, R69 / R72 |
| CPU + GPU through real kernels, 41.3 GB/s | 11.49 / 9.93 / 10.00 | *device*, R74 (1.611 ×) |
| CPU + GPU raw read sum, 46.5 GB/s | 12.82 / 11.04 / 11.13 | *device*, R72 |
| LPDDR5 nominal peak, 51.2 GB/s (never seen) | 14.00 / 12.03 / 12.13 | data sheet |
| rate that 12 needs at stock bytes | 43.3 / 51.1 / 50.6 GB/s | arithmetic |

Three facts bound every idea below:

- **F1, bytes.** One processor reads about 0.6 of nominal (29.9 CPU, 31.1 GPU, *device*; the same ratio is *published* for a
  Snapdragon 8 Gen 3 in HeteroInfer, and Qualcomm's own MLC numbers, 11.2 tok/s for Llama-2 on an Adreno 740, are that ratio again).
- **F2, arithmetic.** Each committed token needs one full pass of arithmetic for its own position (its KV rows must exist). An exact
  method can share reads, never arithmetic. The CPU's arithmetic at the cap equals about one pass per bus-limited read; the GPU's is
  17.5 to 18.3 GB/s (*device*, R74), and a second column on the GPU cost 3.3 × (*device*, R75 `_mc3`).
- **F3, heat.** CPU + GPU together cap at 14 s (*device*, R76); the decode already runs at the 1,555 cap in nearly every token (R81).

A paradigm reaches 12 on all three only if it breaks F1 by 1.7 ×, or cuts bytes **and** arithmetic per token together to about
0.36 to 0.44 of the body (Bonnie's re-price on the R81 base, `bonnie-pricing.md` §5; memo-11 bytes §3 had 0.5 to 0.6 on the old
base), or finds arithmetic the SoC does not have.

*Note after reading `bonnie-pricing.md` (written before this file existed):* the table above follows the bottleneck report and
drops flash attention and the small ops (9 to 13 ms). Her §3 keeps them: 10.29 / 8.80 / 8.96 at 41.3 GB/s, 11.34 / 9.66 / 9.86 at
46.5, 12.25 / 10.41 / 10.64 at the nominal 51.2. **Hers is the tighter ledger and I adopt it;** it makes point 1 of §1 stronger
(Llama-2 and DeepSeek miss 12 even at the nominal bus).

## 3. Ideas

Each entry: mechanism; why it would beat the floor; evidence; fit with the terms; expected tok/s (*estimated*); risk; first cheap test.

### S1. Lossless multi-token decode on the CPU (width-2 lookahead, Jacobi, prompt lookup, n-gram, draft head)

- **Mechanism.** One pass carries the committed token and W − 1 guessed positions; guesses that match are committed. Output identical.
- **Why it could beat the floor.** Tokens per GB read rise to 1 + p at width 2 (p = guess top-1).
- **Evidence.** p = 0.379 / 0.497 / 0.438 for the trained head (*host*, tom-head.md; DeepSeek a mean); n-gram and prompt-lookup arms
  0.23 to 0.33 (*host*). Jacobi and lookahead decoding need tens of positions per pass (*published*). New since memo-10: the decode is
  compute-bound at the cap. From the R81 base, with Bonnie's coupling form t = max(bus, cpu) + 0.32 min(bus, cpu), the Q4_0 compute
  term is 101.9 / 117.5 / 108.4 ms against a bus term of 104.1 / 121.8 / 114.2 ms (*estimated* from *device*). No-sub removed work
  that positions shared, so a second position now costs about 0.68 of a pass's arithmetic (5.4 of 8 vector ops; band 0.55 to 0.85;
  memo-10 had 0.45 of 12).
- **Terms.** Bit-identical output, no budget; the head is the sidecar the owner allowed (2026-11-22).
- **Expected.** Capped: 5.64 / 5.39 / 5.22 against the same model's width 1 at 6.09 / 5.34 / 5.34: **no gain**. At 2,227 MHz:
  7.14 / 6.86 / 6.52 against 6.48 / 5.69 / 5.66: +10 to +20 %. It is a lever only for a decode that starts cool (S11).
- **Risk.** The 0.68 is an op count, not a measurement; R72 and R79 showed counts miss on the A78.
- **Test.** Host: time KleidiAI-free two-position no-sub rows against one position (Tom's E-T34 bench, one more arm). Kill: ratio
  above 1.75. Not worth a kit unless S11 is admitted.

### S2. Mask-token probing (ESP, "Embedding-Space Probing", ICML 2026; new, not in our memos)

- **Mechanism.** Append one or two synthetic mask embeddings (mean of the prompt embeddings) after the last token; the frozen model's
  output at the mask position is a guess for the token after next. No training, no file.
- **Why.** A full-depth guess made by the model itself, for the price of one more position in the same pass.
- **Evidence (*published*, HTML read 2026-12-08).** Llama-3.1-8B: 1.62 to 1.71 tokens per call, against 1.30 for prompt lookup and
  1.38 to 1.51 for lookahead decoding, on an A100, **with 30 to 60 candidate positions verified per call**. Top-1 of a single probe is
  not reported.
- **Terms.** Exact; no sidecar; model-generic. Fits better than a trained head.
- **Expected.** A mask position costs a position (F2). A pass [token, mask] yields one token and a guess; the next pass
  [token, guess] yields one more plus p. Tokens per pass 1 + p/2 against the head's 1 + p at the same width, so it loses to the head
  unless its top-1 is twice the head's. As a second opinion beside the head: +0.0 to +0.2 tok/s at best, and only uncapped.
- **Risk.** Dominated by arithmetic. **Closed by price** unless a host count shows mask top-1 above 0.75.
- **Test.** Host, a few lines in the dump tool: greedy-token agreement of the mask position on the prompt set (the 2026-11-22 dumps
  were deleted on 2026-12-06, so this costs a re-dump of 30 to 45 min per model). I do not ask for it.

### S3. Self-speculation from the frozen file (layer skip, early exit, prefix-exit ring)

- No new fact. Layer-skip drafts are closed by price (memo-11 exotic §3.3: a draft token's bytes cross the bus). The ring (§3.4, test
  E-T3) was never run; with F2 at the cap it now needs the same uncapped clock as S1, and its best cell was 8.6 / 7.9 / 7.7 on a
  base that no longer exists. **I withdraw E-T3 from the open list.**

### S4. Whole-SoC concurrent bandwidth: CPU + GPU (+ DSP) on disjoint weight shards

- **Mechanism.** Two or three bus masters read disjoint parts of each matrix (or disjoint matrices) at once.
- **Why.** The only measured way past F1: 46.5 GB/s raw, 41.3 through kernels (*device*).
- **Evidence.** §2 rows 3 and 4. Design F (a persistent GPU kernel, one launch per token) priced 9.59 / 8.93 / 8.68 alone and 11.86 /
  11.66 / 11.24 in the full stack (*estimated*, ebony-joins-r19; the stack used a head at a width the cap no longer pays for).
  *Published*: MNN's OpenCL kernel is 2.2 × llama.cpp's on an Adreno 750 (11.7 against 5.4 tok/s, Qwen2.5-7B, arXiv 2607.05475), so
  the GPU share could be 25 to 31 GB/s instead of the 17.5 to 18.3 of the upstream kernel; the sum is still capped near 41 to 46.
- **Terms.** Half-precision GPU arithmetic is a numerics change (Tom's host emulation exists, memo-12); A or A′ depending on the
  copy. **GPU-lane work was ended by the owner on 2026-11-26 (R76, option 1).** Nothing I found is a new fact that reopens it: the
  ceiling was known, and R76 added the 14 s heat cap.
- **Expected.** Ceiling 11.5 / 9.9 / 10.0 at 41.3 GB/s; realistic 9.2 to 9.6 / 8.5 to 8.9 / 8.3 to 8.7 cool (r19's F rows at
  rate 0.9 to 1.0, priced on the packed base), lower after 14 s.
  **Below 12 on two subjects even at its ceiling.**
- **Risk.** Heat (F3), launch cost, a large build. P(≥ 9 on all three in a claim round) 0.1.
- **Test.** None proposed; the deciding fact (the sum) is already measured.

### S5. Hexagon 780 as a third bus master or as the engine (new fact)

- **Evidence (*published*, PR page read 2026-12-08).** llama.cpp PR #17394, "Initial Hexagon v68/v69 support", merged 2025-11-24.
  On a v68 device, Llama-3.2-1B Q4_0: NPU 7.2 to 8.9 tok/s generation against the CPU's 18.0 to 26.9; HTP session 2,048 MiB; the
  maintainer: v68 has no HMX in the kernel library yet and "the performance is not going to be that good". No Snapdragon 888 was
  tested (8cx Gen 3 and QCM6490 are named).
- **Why it cannot matter.** As an engine: a third of the CPU, and 2 GiB cannot hold a 7B body. As a third reader: at most
  51.2 − 46.5 = 4.7 GB/s is left on the bus (§2), worth +0.9 to +1.2 tok/s on S4's ceiling and nothing without S4.
- **Closed** (memo-03 closed it on a published HVX ratio; this is a direct llama.cpp measurement of the same chip family).

### S6. Speculative pipeline across engines ("relay": CPU runs the lower layers of the guessed next token while the GPU finishes the upper layers of the current one)

- **Mechanism.** Layer-split, one join per token, a mid-depth exit head supplies the guess. Both engines always busy, no per-matrix join.
- **Why.** Uses the aggregate rate and both engines' arithmetic without S4's launch costs.
- **Expected.** Throughput = (r_cpu + r_gpu) ÷ bytes × 1 ÷ (1 + (1 − p) × speculative share). At 41.3 GB/s, p 0.7, share 0.55:
  9.9 / 8.5 / 8.6 graph-and-rest; at p 1.0 it equals S4's ceiling. **Dominated by design F**, which uses the same aggregate rate
  with no speculation loss. Closed by arithmetic; recorded so that it is not proposed again.

### S7. Lossless re-coding of the frozen Q4_0 weights (entropy coding; Huff-LLM / DFloat11 / ZipServ class)

- **Mechanism.** Store the nibbles entropy-coded in a load-time copy; decode in the kernel. Output bit-identical.
- **Evidence (*host*, today, `ebony_q4ent.py`, five layers per file, 0.8 to 1.0 × 10⁹ weights each).**

  | | Yi | Llama-2 | DeepSeek |
  |---|---|---|---|
  | nibble entropy, order 0 / with the neighbour as context (bits) | 3.762 / 3.760 | 3.758 / 3.756 | 3.760 / 3.757 |
  | exact-zero weights (nibble 8) | 12.3 % | 12.2 % | 12.1 % |
  | bytes if nibbles are entropy-coded, fp16 scales kept | × 0.947 | × 0.946 | × 0.947 |
  | zlib level 9 on raw blocks | × 0.946 | × 0.948 | × 0.950 |

  With the scales as an 11-bit index (memo-13: at most 1,949 distinct per tensor) the floor is about 4.10 bits per weight, × 0.91.
- **Expected.** Zero decode cost, zero arithmetic: 9.28 / 8.06 / 8.10 at × 0.91. A real entropy decoder runs far below 30 GB/s on
  four A78s and the decode is already compute-bound. **Closed by measurement.** The published lossless results (DFloat11 30 % on
  BF16, ZipServ) compress float formats on GPUs; they say nothing against this.

### S8. Runtime re-encode to fewer bits inside +5 % (new: EntQuant)

- **Evidence (*published*, first 100,000 characters read).** EntQuant (arXiv 2601.22787, v2 2026-05-29): data-free, scale tuning for
  low entropy, then an ANS coder. Llama-2-7B C4 perplexity 6.98 at 16 bits, 7.55 at 3 bits (+8 %), 10.59 at 2.1 bits (+52 %). It
  decodes each block on a GPU with nvCOMP and is 1.5 to 2 × slower than BF16.
- **Fit.** +8 % at 3 bits from float weights is outside +5 %, and ours would start from Q4_0. The decoder is the opposite of what a
  compute-bound CPU needs. Adds nothing to memo-11 bytes §4 and U2 (**closed**, stays closed).

### S9. A lower-bit served file with a table-lookup kernel (propose-only: a new file)

- **Mechanism.** Re-freeze each subject at a 2-bit class type (the terms let the served quantisation be chosen "inside F16 × 1.20";
  it was frozen at Q4_0 on 2026-11-23) and run a T-MAC-style kernel.
- **Evidence (*published*; T-MAC numbers as quoted in memo-11 bytes §5, Vec-LUT HTML read today).** T-MAC on a OnePlus 12
  (Snapdragon 8 Gen 3), Llama-2-7B: 2-bit 16.62 tok/s against llama.cpp 4-bit 8.24. Scaled by our Llama-2 ratio to that phone
  (5.13 capped to 6.21 uncapped ÷ 8.24): **10.3 to 12.5 tok/s on this phone** (*estimated*; a ratio of two different phones'
  numbers, the weakest kind of estimate). Vec-LUT (arXiv 2512.06443 v2, 2026-04): up to 2.1 × T-MAC for *parallel* tokens; no
  single-token gain claimed; scalar LUT uses "≤ 40 %" of the memory bandwidth in parallel inference.
- **Two things against it.**
  - Quality: T-MAC's 2-bit Llama-2 is an EfficientQAT model (retrained; not stock weights). Post-training, the published Llama-2
    ladder (memo-11 bytes §4) has Q2_K at +15.5 % and IQ2_M at +14.8 % over F16 (inside × 1.20) but at 0.62 to 0.66 of the Q4_0
    bytes; 12 on the CPU port needs ≤ 0.59 on Llama-2 and DeepSeek (0.69 on Yi) **at zero arithmetic** (bottleneck report §3) and about 0.51 with a kernel at half cost.
    The next step down, IQ2_S at 0.57, is +22 %: outside the ceiling. **No published post-training file of Llama-2 is both small
    enough and inside the ceiling.**
  - Kernel: Tom's U2 measured a faithful 2-bit LUT at 0.84 to 0.96 of `sdot` (*host*), against the 0.5 implied by T-MAC's phone
    numbers. The two disagree; see §6.
- **Expected.** 8.7 / 8.0 / 7.8 at 3 bits (Bonnie, memo-11). At 2 bits with T-MAC's kernel and the quality rule waived: 10.3 to
  12.5 on Llama-2 by the phone ratio, about 9 to 10 by our own model (bytes × 0.5 and kernel × 0.5 in the S1 form, capped). Not 12
  on all three under any reading I can defend.
- **Test.** Host, one afternoon: T-MAC's own build and its 2-bit Llama-2 against our base llama.cpp Q4_0 on the same machine, one
  and four threads. It settles the 0.5 against 0.84 question, which is the only number that could move this entry.

### S10. Diffusion language models (propose-only: a new model; Dream-7B, LLaDA-8B)

- **Mechanism.** Denoise a window of N tokens in S steps; one weight read per step serves all N positions.
- **Evidence.** llama.cpp has `llama-diffusion-cli` (Dream-7B merged 2025-07-16, PR #14644; LLaDA in the example's README; *published*,
  search summary). A third-party CPU engine reports 17.5 to 24.4 tok/s for LLaDA-8B Q4_K_M on 12 desktop threads against 8.5 for
  an autoregressive 8B (*published*, self-reported, search summary).
- **Why it fails here.** It is the extreme of F2: every step pays the arithmetic of all N positions (and of the prompt, with no exact
  KV cache). Our batched rate is the prefill's: TTFT 20 to 43 s for about 160 tokens (*device*, memo-14), 4 to 8 positions per
  second. A 32-token window alone costs 4 to 8 s per step; 8 steps give about 0.5 to 1 tok/s (*estimated*). It also is not
  "decoder-only", and the metric is defined on the decode loop. **Closed by arithmetic.**

### S11. A decode that starts cool (not a paradigm; the multiplier for S1)

- The cap is made by the prefill (memo-16). All tokens at 2,227 MHz would give 6.45 / 5.79 / 6.09 (bottleneck report, thin rows).
  It is the precondition for any multi-token method on the CPU. Still waiting on memo-16's owner question 3. No new evidence.

### S12. Compute-in-cache and tiling

- A width-1 decode streams each weight once; there is nothing to tile (the reuse that tiling exploits is across positions).
  Vec-LUT's tiling is for parallel tokens. Activations and tables already sit in L1/L2. **Nothing to build.**

### S13. Other runtimes (PowerInfer-2, llm.npu, sd.npu, Lever, MNN, MLC, ExecuTorch)

- PowerInfer-2 (*published*, abstract and search summary): for a 7B model that fits in memory it reports the *same speed* as
  llama.cpp and MLC with 40 % less memory; its speed comes from activation sparsity on re-trained (TurboSparse) models. Our
  subjects' sparsity is closed (memo-02, R69, R79).
- Lever (arXiv 2605.16786, 2026-05-16, HTML read): speculative decoding for a *flash-resident* 8B target on Snapdragon 8 Gen 3 /
  8 Elite with an EAGLE-3 draft, verification batched on the NPU; 1.2 to 2.9 tok/s. It states that verification cost grows with
  the number of verified tokens on phones. Not our regime, and it needs an NPU that batches.
- sd.npu, llm.npu: NPU graphs on 8 Gen 2 and later (converted files). Hexagon 780: S5.
- MNN, MLC: GPU engines; their best case is F1 for one processor (S4).
- **None changes F1 to F3 on a Snapdragon 888.**

### S14. Accepting drafts that are not identical (propose-only: a change of the metric clause)

- **Mechanism.** Commit a guessed token when the verify pass gives it nearly the top probability; spend the +5 % budget on it.
- **Terms.** The metric clause says a multi-token method "keeps greedy output identical"; `llama-perplexity` cannot score it. Blocked.
- **Expected even if allowed.** Acceptance 0.8 at width 2: 1.8 tokens for 1.45 to 1.5 passes of capped time, × 1.2 to 1.25, about
  7.3 / 6.4 / 6.4. **Not worth asking the owner.**

### S15. A natively low-bit dense model as a new subject (propose-only)

- Search summary, 2026-12-08: the largest natively trained 1.58-bit model with released weights is BitNet b1.58 2B4T (2B). The 8B
  ternary models on Hugging Face are fine-tunes of Llama-3-8B, which the campaign's definition excludes ("no fine-tune").
  **No candidate exists in the 6.0 to 8.5 B class.**

## 4. What a change of terms would buy (*estimated*; for the lead, not a recommendation)

| change (owner's to make) | best honest price | reaches 12 on all three? |
|---|---|---|
| reopen the whole-SoC lane (S4, design F, MNN-class GPU kernel) | 9.2 to 9.6 / 8.5 to 8.9 / 8.3 to 8.7 cool; ceiling 11.5 / 9.9 / 10.0 | no |
| re-freeze at a 3-bit class file + LUT kernel (S9, memo-11) | 8.7 / 8.0 / 7.8 | no |
| re-freeze at a 2-bit class file inside F16 × 1.20 + LUT kernel | bytes 0.62 to 0.66 of Q4_0: CPU-port floor 12.5 to 13.3 / 10.8 to 11.4 / 10.9 to 11.5 **at zero arithmetic** | no |
| allow a retrained 2-bit model (EfficientQAT class) | Llama-2: 10.3 to 12.5 by T-MAC's phone ratio; about 9 to 10 by our own model (bytes × 0.5, kernel × 0.5, capped) | not shown; and it is not the stock model |
| cool-start decode + width 2 (S11 + S1) | 7.1 / 6.9 / 6.5 | no |
| replace Llama-2 and DeepSeek by 6.0 B models | their floors rise to Yi's (8.5 at the CPU port) | no |
| non-identical acceptance (S14) | 7.3 / 6.4 / 6.4 | no |

## 5. Ranked top 5, and next questions

Ranked by expected tok/s × probability, with the honest note that **none of the five reaches 12 on all three**.

1. **S4, whole-SoC lane (design F with an MNN-class GPU kernel).** The only route with a measured rate above the CPU port.
   Ceiling 11.5 / 9.9 / 10.0. Closed by the owner (2026-11-26); I found no new fact that reopens it.
2. **S9, lower-bit served file + LUT kernel.** 8.7 / 8.0 / 7.8 at 3 bits; about 10 at 2 bits only with a retrained model. Needs the owner (new file) and one host test (T-MAC against our
   llama.cpp, same machine).
3. **S11 + S1, cool-start decode with width-2 lookahead and the existing head.** 7.1 / 6.9 / 6.5. Needs memo-16's owner question
   and one host kernel arm.
4. **S2, mask probing as a training-free guesser.** Only as a replacement for the head if the owner prefers no sidecar; loses to
   the head on price.
5. **S7, lossless re-coding.** Listed fifth only because it is the last exact byte cut and is now measured: at most × 0.91. Closed.

**Test list (all host; none is a reason for a kit by itself).**

| # | test | cost | closes when |
|---|---|---|---|
| E-T42 | T-MAC's build with its 2-bit Llama-2 against base llama.cpp Q4_0, same host, 1 and 4 threads (S9) | half a day, about 6 GB of downloads | ratio above 0.75 → the 2-bit file route has no kernel; at or under 0.55 → U2 is re-read |
| E-T43 | two-position no-sub rows against one position, plain Q4_0 path (S1) | one bench arm in Tom's E-T34 harness | ratio above 1.75 → width 2 is closed at every clock |
| E-T44 | `ebony_q4ent.py` on all layers (S7) | minutes | done on five layers per file; rerun only if someone doubts 3.76 bits |

**Try list:** empty. I propose no build from this round.

**Next questions (ranked; input to the lead, not a queue).**

1. Owner: is any row of §4 wanted as a below-goal result? If not, the campaign's question is answered as "no, with numbers", and
   the remaining honest work is the record, not a lever.
2. Does a 2-bit table-lookup kernel run at 0.5 or at 0.85 of `sdot` on an A78-class core (E-T42)? It is the one number in this memo
   where a published device result and our host screen disagree by a factor.
3. Does the decode stay uncapped for 32 tokens after a cool or reused prefill (memo-16 question 3)? It decides S1 and nothing else.
4. Why does one processor stop at 0.6 of the nominal bus on two Snapdragon generations? Still unexplained (memo-11 exotic §3.6,
   r19: not the DDR clock). I found no 2026 source on it.

## 6. For Bonnie's review

1. §2 as the frame: is "zero arithmetic, zero overhead at the measured aggregate rate" a fair ceiling, or does her coupling model
   allow more than 41.3 GB/s through kernels when the CPU is capped (R75/R76 said less, not more)?
2. S1: the 0.68 for a second position after no-sub (I rescaled memo-10's 0.45 of 12 ops to 5.4 of 8), and the factor 1.5 on head
   and attention time per extra position. Her model has KQ; mine is the same form with one clock ratio.
3. S9: T-MAC's phone ratio (2-bit 16.62 against 4-bit llama.cpp 8.24 on an 8 Gen 3) implies k near 0.5 at four threads; U2 measured
   0.84 to 0.96 for a *faithful* Q2_K. Is the gap the Q2_K layout (4-bit scales and mins per 16 weights) or the old llama.cpp
   baseline (b2794)? If the layout, a 2-bit file in a LUT-friendly layout is a different object from the one U2 closed.
4. S9: my reading that no post-training Llama-2 file is both ≤ 0.59 of the Q4_0 bytes and inside F16 × 1.20 rests on one
   third-party ladder (wikitext-2 train). Is there a better one for any subject?
5. S4: whether an MNN-class kernel (2.2 × upstream on an Adreno 750, *published*) changes design F's price, given that the sum is
   bus-capped.

## 6b. My review of Bonnie's pricing (`bonnie-pricing.md`, read after writing §1 to §6)

Agreed, and used above: her model form; KQ about equal to the bus term at the cap (my S1 solved the same 101.9 / 117.5 / 108.4); the
second position at e 0.625 (I had 0.68 from the same count; the difference is one vector op and inside both bands); her §3 ledger;
her §5 last row (weight touches to 0.36 to 0.44).

Written down as open between us:

1. **Kernel cost at 2 bits (her §4: "no kernel under 0.8 has been seen at any bit width").** T-MAC's published phone numbers
   (Llama-2-7B, Snapdragon 8 Gen 3: 2-bit 16.62 against llama.cpp 4-bit 8.24 tok/s) are a kernel-plus-bytes result at about 0.5 of
   the Q4_0 token time on an A7xx-class phone at four or more threads. Her statement holds for what *we* measured (U2, *host*,
   a faithful Q2_K). Both can be true if the cost sits in Q2_K's layout; E-T42 decides. Her s 0.5 rows (2.0 bpw: 10.62 / 9.55 /
   9.09 capped) then are the right price of that file, and they are still under 12.
2. **"As built e ≈ 1.0" from the prefill (her §2).** The prefill runs at batch 156 with the attention term growing with position
   and at mixed clocks; she corrects for attention but the clock mix is not separable from R80's JSON. I read it as "e is between
   0.9 and 1.2 as built", which changes nothing in her tables.
3. **Uncapped column.** Her effective 2,524 MHz gives the X1 thread its full clock; on the plain path the threads claim chunks from
   a shared counter, so that is fair, but no decode has run there: every decode on record is capped (R81), and R76 saw the first cap 14 to 45 s into its
   CPU + GPU blocks. Every
   "uncapped" cell in either file is a model value for a state the phone has not held for 32 decode tokens.
4. **Missing from her file, supplied here:** the lossless byte floor (S7, × 0.91, *host*), the Hexagon v68 llama.cpp numbers (S5),
   diffusion models (S10), and the note that her §3 second block assumes a GPU second position at 1.25 × where R75 measured 3.3 ×
   (she says so herself; I would drop that block from the joint memo's summary so that a = 0.60 is not quoted without it).

No disagreement on the verdict.

## 7. Sources (read 2026-12-08 unless said)

- ESP, "Efficient Training-Free Multi-Token Prediction via Embedding-Space Probing", arXiv 2603.17942, ICML 2026 (HTML v1 read):
  <https://arxiv.org/html/2603.17942v1>
- llama.cpp PR #17394, "ggml-hexagon: Initial Hexagon v68/v69 support", merged 2025-11-24 (PR page read):
  <https://github.com/ggml-org/llama.cpp/pull/17394>
- llama.cpp diffusion support, PR #14644 (merged 2025-07-16) and `examples/diffusion/README.md` (search summary only):
  <https://github.com/ggml-org/llama.cpp/pull/14644>
- LLaDA-8B CPU numbers, third-party engine (search summary only; self-reported):
  <https://huggingface.co/diffuse-cpp/LLaDA-8B-Instruct-GGUF/blob/main/README.md>
- Vec-LUT, arXiv 2512.06443 v2, 2026-04 (first 100,000 characters read): <https://arxiv.org/html/2512.06443v2>
- T-MAC, arXiv 2407.00088 (numbers as quoted in memo-11-bytes.md §5; not re-read today): <https://arxiv.org/html/2407.00088v2>
- EntQuant, "Float8@2bits", arXiv 2601.22787 v2, 2026-05-29 (first 100,000 characters read): <https://arxiv.org/html/2601.22787>
- Lever, "Speculative LLM Inference on Smartphones", arXiv 2605.16786, 2026-05-16 (HTML read): <https://arxiv.org/html/2605.16786>
- PowerInfer-2, arXiv 2406.06282 (search summary only): <https://arxiv.org/abs/2406.06282v3>
- Qualcomm, MLC on Adreno, IWOCL slides (search summary only; Llama-2 11.2 tok/s on 8 Gen 2, 14.2 on 8 Gen 3):
  <https://www.iwocl.org/wp-content/uploads/1494-siva-reddy-qualcomm.pdf>
- sd.npu, arXiv 2510.15312; DFloat11, arXiv 2504.11651; ZipServ, arXiv 2603.17435; BitNet b1.58 2B4T, arXiv 2504.12285 (search
  summaries only): <https://arxiv.org/abs/2510.15312v4>, <https://arxiv.org/html/2504.11651v3>, <https://arxiv.org/pdf/2603.17435>,
  <https://arxiv.org/abs/2504.12285>
- HeteroInfer, arXiv 2501.14794 v2; "Is Your NPU Ready for LLMs?", arXiv 2607.05475 (read on 2026-11-22 for memo-11, not re-read).
- Repository: bottlenecks-2026-12-08.md, memo-03, memo-10, memo-11 (both), memo-13 work, memo-14, memo-16, memo-17, R69 / R72 /
  R74 / R75 / R76 / R81 results, memo-12-work/ebony-joins-r19.md, STATUS.md.

**Not done:** no device run; no build; S2's mask top-1 was not measured (dumps deleted 2026-12-06); T-MAC's paper and the two
memo-11 sources were not re-read today; Vec-LUT's and EntQuant's last third were not read; the Hexagon PR names no Snapdragon 888;
MNN's kernel was not run on any Adreno 660; Bonnie's `bonnie-pricing.md` was read after §1 to §6 were written (§6b), her script was not run.
