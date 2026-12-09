# c3 memo-20 work (Ebony): inventions that compute a different thing

- **Date / author:** 2026-12-08 to 09, ebony (`claude-fable-5-2`), two sessions (the first ended on a usage limit with only this
  header; the second, 2026-12-09 17:55 to 19:30, finished the screens and wrote the body). Not committed. No verdict here.
  Nothing ran on the phone; nothing was built.
- **Owner, 2026-12-08:** invent further techniques jointly; turning the computation itself around, or computing the model
  differently, is welcome. Base = memo-19: whole-SoC lane (CPU + Adreno 660) with width-2 lookahead, centre from a cool start
  9.73 / 9.43 / 8.81 tok/s, stacks S1 to S3 up to 13.6 / 12.4 / 12.2 (*estimated*, nine unbuilt things). Goal 12 on each = 83.33 ms per metric token.
- **Labels:** *device* (phone values quoted from R72 to R81), *host* (this laptop, Apple M4 Pro; perplexity ratios are from my own
  float32 forward pass, a screen, **not** `llama-perplexity` and not the gate), *source* (code in the repository's trees),
  *published* (another group's number, with how much of it I read, §10), *estimated* (arithmetic). **Every tok/s and every ms
  below is *estimated*; every perplexity ratio is a *host* screen on 2 or 6 chunks (510 or 1,530 scored tokens).** Triples are
  Yi / Llama-2 / DeepSeek.
- **Scripts (this folder):**
  - [ebony_sf20.py](ebony_sf20.py): re-encodes of the Q4_0 block scales (E1, E2, E4, E5), perplexity screen.
  - [ebony_att20.py](ebony_att20.py): static rules on the attention block and on the block order (E3 and the closed ones).
  - [ebony_scales20.py](ebony_scales20.py): distinct fp16 block scales per tensor (E6).
  - [ebony_inv20.py](ebony_inv20.py): prices. **Rewritten on 2026-12-09 to run inside Bonnie's model** (`bonnie_inv20.py` →
    `memo-19-work/bonnie_base19.py`, both loaded unchanged; her knobs `cbytes`, `gbytes`, `att_skip`, `head_shadow`); one knob
    added (CPU arithmetic per weight). Output: [ebony-inv20-out.txt](ebony-inv20-out.txt). It reproduces her centre and her R1.
  - Screen outputs: [ebony-logs/](ebony-logs/) (`s1.*` = first session, including the failed runs; `s2.*` = second session).
    In the `s2.sf20.*` files the "per chunk" line stands **above** the variant it belongs to (print order, fixed in the script since).
  - Both screens are PyTorch on Metal with gguf-py; each asserts that its dense chunk-1 perplexity is within 1 % of
    `llama-perplexity`'s (5.8104 / 5.0145 / 5.1429 Llama-2 / Yi / DeepSeek, *host*, memo-13). Measured: 5.7928 / 5.0138 / 5.1100.
- **Labels of this round:** E1 to E6 (below). N1 to N8 and B1 to B6 are memo-19's; B7 to B10 are Bonnie's of this round. My
  grouped-scale variants are called **G2, G4, G8** here (script names `B2`, `B4`, `B8`; renamed in the text because Bonnie's B8 is
  something else). `bonnie_inv20.py` calls the attention skip "E2" in a comment; in this note it is **E3**.

## 0. Answer first

1. **Nothing I screened lowers the bytes per token by more than about 5 % inside the budget on all three subjects**, which agrees
   with Bonnie's five closed families. Yi is the binding subject in every numerics screen: the same re-encode costs Yi +3 to +8 %
   and the other two +0.2 to +3 % (*host*).
2. **Two things survive, and they are small:**
   - **E6, a lossless scale index (new, exact).** No Q4_0 tensor of the three served files holds more than 2,017 distinct fp16
     block scales (*host*, all 661 tensors), so the 16-bit scale of every block can be an 11-bit index into a per-tensor table:
     body bytes × 0.965 with bit-identical arithmetic. **−1.6 / −1.7 / −1.7 ms per metric token cool, −1.4 / −1.6 / −1.7 at 2,150,
     about 0 at the cap** (*estimated*). It spends no budget. memo-18 closed lossless re-coding as "no decoder fast enough"; this
     one has no sequential decoder (a fixed-width field and one table load per block), which is why it is different.
   - **E2 in its grouped form G2 (one block scale per 64 weights instead of per 32; numerics change).** It removes half of the
     per-block float steps of the CPU kernel (6 of 8 vector operations per 32 weights by count, not yet built) and 5.4 % of the
     bytes. Screen: **+3.4 % / +0.6 % / +0.4 %** (± 1.4 / 0.7 / 0.5, *host*, 1,530 tokens). Price **−4.1 / −4.2 / −4.1 cool,
     −4.0 / −4.2 / −4.2 at 2,150, −9.3 / −9.5 / −9.2 at the 1,555 cap**: it is the only numerics lever of the two rounds that
     pays in the capped state, where N3 is worth −0.8. On Yi it uses two thirds of the budget; P(inside the budget on all three
     at about this price) 0.3.
3. **E3 (skip the attention sublayer of two non-adjacent layers, chosen per model on calibration text)** is a re-screen of an
   item memo-11 closed without running it on the three subjects. Held-out chunks: **+0.9 % / −2.8 % / +2.2 %** (± about 2,
   *host*) for −1.9 / −2.4 / −2.5 ms on the centre and −1.3 / −1.9 / −1.7 on Bonnie's R1 (B7 already hides the joins it
   removes). Adjacent layers must never both be skipped (Llama-2 layers 10 + 11: +35 %; each alone −2 to −3 %). Four layers cost
   +2 to +5 % on Yi and +8.5 % on DeepSeek. Marginal; kept as a test, not as a build.
4. **Closed tonight with numbers:** E1 (factored scales with a magnitude code: dominated by E6, and +3.8 % on Yi at 0.012 % weight
   error), E4 (one integer scale per activation vector with the column factor folded in: +4.6 to +6.4 %, Llama-2), E5 (11 or 8
   levels: +3 to +8 %), scale-free rows SF0 (+7.9 % on Yi), G8 (+5.8 % on Yi), static RoPE-pair pruning, value-dimension
   pruning, the parallel block, and twenty smaller ideas (§5).
5. **The `ebony_att20.py` failure on Llama-2 (dense PPL 32,009 instead of 5.81) was not a logic bug.** Metal ran out of memory
   while Tom's dumps and Bonnie's forward pass shared the GPU (`kIOGPUCommandBufferCallbackErrorOutOfMemory` on stderr, 9 to 35
   times per run) and returned zeros without raising; two `ebony_sf20.py` runs died the same way without any message. Rerun
   alone today: dense 5.7928, the self-check passes, 0 Metal errors. Both scripts now stop at the first layer whose dense
   stream is dead and free the Metal cache per layer (§1).
6. **My stack** (on Bonnie's R1 = B7 + B4 + N4, her model, 32 tokens): X1 = R1 + E6 (output identical) **12.08 / 11.13 / 10.99
   cool, 11.90 / 10.97 / 10.82 at 2,150**; X2e = R1 + G2 12.37 / 11.39 / 11.25, 12.25 / 11.26 / 11.11, and **11.41 / 10.54 /
   10.43 at the cap** (R1: 10.35 / 9.60 / 9.49). With N3 instead (X2) 12.63 / 11.64 / 11.51 cool. No stack without the
   persistent kernel F reaches 12 on Llama-2 or DeepSeek; with F, X4 is 13.14 / 12.08 / 11.94 at 2,150. Same verdict as Bonnie's:
   **a route to 12 on all three still needs F or more acceptance.**
7. **The largest number in the folder tonight is not a lever.** Tom's T3 files (in progress, not in his note yet, read in
   `lab/c3/head/m19/*/t3-report.txt`, *host*) give tokens per pass on the **official prompt** of 1.391 / **1.185** / 1.333
   (31 pairs each) against the base's 1.326 / 1.448 / 1.385. At those values R1 is 12.35 / **9.17** / 10.39 cool. It is one
   prompt and 31 pairs; it is Tom's to report; but −0.26 of acceptance on Llama-2 is worth +17 ms per token, more than every
   lever of this note together. And his sketch numbers meet N7's written kill line on Yi and DeepSeek (§4).
8. **Disagreements with Bonnie (§7):** B7's centre assumes the `o` launch stays warm, which her own step 5 cannot deliver on Yi
   (−6.2 instead of −10.3 there); B8 should not move the boundary inside a decode without an integer-exact GPU; B9 reads its
   sub-block scales too (× 1.28 of her bytes) and, after T3's sketch numbers, is no longer only a fallback; B10 is about 0.5 %
   of the prefill, not 2.8 % (upstream already drops the last layer's FFN for positions without output, *source*).

## 1. What ran, and the failed self-check

- **Screen.** A float32 forward pass of the served Q4_0 GGUF (weights dequantised from the file; activations in float unless a
  variant says otherwise), wikitext-2 test tokens from `llama-tokenize`, `llama-perplexity`'s chunks (512 tokens, the second 255
  scored). 2 chunks = 510 scored tokens, 6 chunks = 1,530. "±" is the standard error of the per-chunk log ratio. It is a screen:
  the gate is `llama-perplexity` on the full set at `-b 512` and `-ub 1`, and a 1,530-token ratio has ± 0.5 to 2 %.
- **Controls.** `RQ` (re-round every block to its own scale) reproduces the file exactly: ratio 1.0000 on all six chunks, error 0
  (Yi). `Q8` (activations quantised as the kernel does) 0.9989 (Llama-2).
- **The Llama-2 failure.** `s1.att20.llama2-7b.A*.out`: dense running PPL 32,009 / 166,237 / 31,982 in three attempts (the
  vocabulary has 32,000 entries: a dead residual stream gives a uniform output). The stderr of those runs holds Metal
  "Insufficient Memory" command-buffer errors ([one kept](ebony-logs/s1.att20.llama2-7b.A2.metal-error.txt)); the same script on
  the same variant set passed on DeepSeek (same 32 / 32 head layout) an hour later when the laptop was free. `s1.sf20.yi15-6b.a`
  and `s1.sf20.deepseek7b.a` died the same way (PPL 64,000.6 and 102,400.0 = their vocabularies) with no message at all.
  **Cause: Metal under memory pressure from other agents' jobs returns garbage silently. Fix:** after every layer both scripts
  assert that the dense stream is finite and non-zero, and call `torch.mps.empty_cache()`; `ATT_DEV=cpu` forces the CPU. Rerun
  alone (`s2.att20.llama2-7b.A.out`): 148 s, no error, dense 5.7928 6.3326. Every `s2` run was sequential, one model at a time;
  no Metal error in any of them.
- **A flaw found in my own escape rule.** The first-session runs escaped a block (kept its own fp16 scale) only when its squared
  error exceeded 3 % of its own energy. A block of massive weights passes that with an error many ordinary blocks large. The
  second session adds an absolute rule (`SF_ESCA`: error above 3 % of the tensor's mean block energy). On Yi's chunks 1 and 2 it
  moved SF6 from +3.9 % to +2.2 %; it did not remove Yi's loss (§2, E1).

## 2. The six E-levers

Prices: `ebony_inv20.py`, Bonnie's model, 32-token metric, Δ ms per metric token against the centre (cool; 2,150 at the first
token; 1,555 cap), *estimated*. Screens: *host*.

| # | lever | what changes | screen, ratio to dense (Yi / Llama-2 / DeepSeek) | Δ cool | Δ 2,150 | Δ cap | label | state |
|---|---|---|---|---|---|---|---|---|
| E1 | factored block scales with a code (SF4, SF6) | scale = r_row × c_block × m[code]; 16.5 or 16.75 bytes per block | SF6, 6 chunks: 1.0375 ± 0.010 / 1.0024 ± 0.004 / 1.0040 ± 0.002 | −3.4 / −3.6 / −3.5 | −3.0 / −3.3 / −3.2 | −0.7 / −0.5 / −0.5 | numerics | **closed** (E6 gives half of it exactly; Yi) |
| E2 | fewer or no block scales, integer sums across blocks (SF0, SF1, G2, G4, G8) | bytes and CPU arithmetic | G2: 1.0341 ± 0.014 / 1.0064 ± 0.007 / 1.0038 ± 0.005 | −4.1 / −4.2 / −4.1 | −4.0 / −4.2 / −4.2 | −9.3 / −9.5 / −9.2 | numerics | **open as G2**; SF0, G4, G8 closed on Yi |
| E3 | skip the attention sublayer of two non-adjacent layers | no q, k, v, o, no attention, two joins fewer per layer | held-out chunks: 1.009 / 0.972 / 1.022 (± 0.02) | −1.9 / −2.4 / −2.5 | −2.0 / −2.5 / −2.5 | −2.3 / −2.9 / −2.9 | numerics | open, marginal |
| E4 | one integer scale per activation vector, column factor folded in | integer row sums (4 of 8 operations) | Llama-2: SF4g 1.0460, SF0g 1.0644 (2 chunks) | (−8.3 with E2) | (−8.5) | (−14.7) | numerics | **closed** |
| E5 | 11 or 8 levels on factored scales (L11, L8) | 14.5 or 12.5 bytes per block | L11 1.060 / 1.081 / 1.074; L8 1.064 / 1.040 / 1.031 (2 chunks) | – | – | – | numerics | **closed** |
| E6 | lossless 11-bit scale index | 17.375 bytes per block, same numbers | exact by construction; ≤ 2,017 distinct scales per tensor | −1.6 / −1.7 / −1.7 | −1.4 / −1.6 / −1.7 | −0.3 / −0.1 / −0.4 | **bit-identical** | **open** |

### E1. Factored scales with a magnitude code: closed

- **Mechanism.** Q4_0 spends 2 of 18 bytes per block on an fp16 scale. Replace the scale of block b of row i by
  r_i × c_b × m[code]: r one number per row, c one per 32-column block of the matrix (both in a small table; c folds into the
  activations, r into one multiply per row), code 4 or 6 bits per block (sign and 8 or 32 magnitudes). The nibbles are re-rounded.
  A static re-encode at load: the same at every batch size.
- **The scales are close to rank one but not close enough.** Standard deviation of log(scale ÷ (r_i c_b)) per tensor: mean 0.196
  (0.188 to 0.455), the same on all three.
- **Without escapes it destroys the model:** Llama-2 SF4 × 2,681, SF0 × 2,828 at 0.2 % and 1.2 % mean weight error (first run).
  The few blocks that hold massive weights must keep their own scale (4 bytes per escaped block, 0.04 to 0.08 % of blocks for
  SF4 and SF6).
- **Screen.**

  | variant (body bytes) | Yi | Llama-2 | DeepSeek | chunks, escape rule |
  |---|---|---|---|---|
  | SF4 (−8.3 %) | 1.0477 ± 0.006 | 1.0242 ± 0.001 | 1.0097 ± 0.001 | 2, relative |
  | SF6 (−6.9 %) | 1.0391 | 1.0137 ± 0.008 | 1.0069 ± 0.005 | 2, relative |
  | SF6 (−6.9 %) | **1.0375 ± 0.010** | 1.0024 ± 0.004 | 1.0040 ± 0.002 | 6, relative + absolute |
  | SF6, Yi, attention matrices left as served / FFN left as served | 1.0079 ± 0.003 / 1.0277 ± 0.010 | | | 6 |
  | SF4 with Q8_0 activations (SF4q); SF6q | | 1.0231; 1.0161 | | 2 |
  | SF2 (2 magnitudes at the 0.3 % and 99.7 % quantiles: a bad placement, not re-run) | | 1.1069 | | 2 |

- **Why Yi loses 3.8 % at a mean squared weight error of 0.012 %.** The error of SF6 is not rounding noise. Most nibbles keep
  their code and the whole block is scaled by c ÷ d, about ± 1 %: a coherent gain error that hits the largest weight of every
  block in full. Yi's loss sits in its attention matrices (2.8 % with the FFN left as served, 0.8 % with attention left as
  served, *host*). I did not find a cheap exemption (k and v left as served: still 1.0264).
- **Why it is closed.** E6 takes 3.5 % of the bytes exactly. What SF6 adds is 3.4 % more bytes (1.8 ms cool, nothing at the
  cap) for +0.2 to +3.8 %. Its kernel keeps every float step (the code is a table load instead of an fp16 load).
- **Prior art** (search summaries only): OneBit and LittleBit factor a weight matrix into a sign or low-rank part with learned
  row and column scale vectors, with training. I found no post-training re-encode of Q4_0-style block scales as row × column.

### E2. Fewer block scales, integer sums across blocks: open as G2

- **Mechanism.** 0017's no-sub kernel spends 8 vector operations per 32 weights (*source*, Tom's T1 count): AND, USHR, 2 SDOT,
  then four float steps per block (SCVTF, FCVT of the scale, FMUL, FMLA). The float steps exist because every block has its own
  weight scale and its own activation scale. If n consecutive blocks of a row share one weight scale **and** the activations
  share one scale over the same 32 n values, the n block sums add up as integers and the float steps run once per group:
  (4 n + 4) ÷ n operations per 32 weights: **6 for n = 2, 5 for n = 4, 4.5 for n = 8**; an extra position repeats (2 n + 3) of
  (4 n + 4). The SCVTF that limits the A78 (V0 only, T1 §1.2) halves with n = 2. Bytes: 16 + 2 ÷ n per block plus escapes.
  This is a count on paper in T1's method; no kernel is written.
- **Forms screened.** G<n>: one fp16 scale per n blocks by Q4_0's own rule on the group, nibbles re-rounded, escapes by both
  rules; "q" = with the activation scale per group as well (the kernel's form). SF0 / SF1: no magnitude at all, the scale is
  r_i × c_b (SF1 keeps Q4_0's sign bit).

  | variant (body bytes; escaped blocks) | Yi | Llama-2 | DeepSeek |
  |---|---|---|---|
  | **G2** (−5.4 %; 0.8 to 1.0 %) | **1.0341 ± 0.014** | **1.0064 ± 0.007** | **1.0038 ± 0.005** |
  | **G2q** | 1.0322 ± 0.013 | 1.0063 ± 0.008 | 1.0041 ± 0.005 |
  | G4 (−7.8 %; 2.1 to 2.6 %) | 1.0459 ± 0.013 | – | – |
  | G4q | **1.0525 ± 0.012** | 1.0030 ± 0.017 | 1.0125 ± 0.013 |
  | G8 (−8.7 %; 4.3 to 5.1 %) | **1.0578 ± 0.011** | 1.0062 ± 0.019 | 1.0285 ± 0.015 |
  | G8q | 1.0626 ± 0.015 | 1.0074 ± 0.019 | 1.0305 ± 0.015 |
  | SF1 (−9.5 %; 3.8 to 4.2 %) | 1.0081 ± 0.015 | 1.0055 ± 0.009 | 1.0317 ± 0.013 |
  | SF0 (−10.2 %; 3.8 to 4.3 %) | **1.0792 ± 0.022** | 1.0139 ± 0.011 | 1.0195 ± 0.012 |
  | activations alone, one scale per 256 values, file weights (Q8h) | – | 1.0023 ± 0.001 | – |
  | G2, Yi, attention left as served / FFN left as served | 1.0233 ± 0.010 / 1.0087 ± 0.006 | | |

  (6 chunks, both escape rules. First session, 2 chunks, relative rule: SF0 1.1404 / 1.0271 / 1.0267, SF0q Llama-2 1.0297,
  G8 Llama-2 1.0045 ± 0.056.)
- **Reading.** The activation-side grouping is free (G2q = G2 within 0.2 %; Q8h +0.2 %). The weight-side regrouping costs
  Llama-2 and DeepSeek under 1 % at n = 2 and Yi 3.4 %. With ± 1.4 % on Yi the screen cannot say whether Yi is at +2 or +5.
  SF1 looks better than G2 on Yi and worse on DeepSeek; at these errors I do not rank them, and SF1's kernel saves one
  operation of 8, not two.
- **Price** (bytes on both shards, CPU arithmetic by the operation count; the GPU kernel is priced unchanged):

  | form | Δ cool | Δ 2,150 | Δ cap | tok/s with it, cool / 2,150 / cap |
  |---|---|---|---|---|
  | G2, 6 of 8 | −4.1 / −4.2 / −4.1 | −4.0 / −4.2 / −4.2 | −9.3 / −9.5 / −9.2 | 10.13 / 9.82 / 9.14; 9.82 / 9.57 / 8.83; 8.83 / 8.75 / 7.88 |
  | G2 on the CPU shard only | −3.1 / −3.2 / −3.2 | −3.1 / −3.2 / −3.2 | −8.5 / −8.6 / −8.2 | |
  | G4, 5 of 8 (Yi outside the budget) | −6.1 / −6.1 / −6.2 | −6.1 / −6.5 / −6.4 | −12.2 / −12.4 / −11.9 | |
  | SF1, 7 of 8 | −5.3 / −5.6 / −5.5 | −4.9 / −5.3 / −5.1 | −3.2 / −3.2 / −3.2 | |
  | N3 (memo-19), for scale | −3.8 / −4.0 / −4.0 | −3.1 / −3.7 / −4.0 | −0.8 / −0.8 / −0.7 | |

- **Why it matters although it is small.** Every other byte or numerics lever (N3, E1, E6) is worth nothing at the cap, because
  the capped CPU is bound by arithmetic, not by the bus. G2 is the first one that moves the cap column, and T7 says the plan
  column is 2,150 with a real chance of 1,785 on Llama-2. It needs no sidecar table and no new format idea: it is Q4_0 with a
  block of 64. It competes with N3 for the budget (N3's cost is still a guess, +1.5 to +3.5 %); on Yi the two do not both fit.
- **Unknowns.** The operation count is not a build (T1 found the host ratio within 2 % of its count at k = 2, and the A78 count
  worse than the plain count). Escaped blocks (1 %) need a fix-up path after the row. The GPU kernel for the format is new.
  The screen's ± on Yi.
- **P** (inside the budget on all three and within 30 % of the price) 0.3; on Llama-2 and DeepSeek alone 0.55.

### E3. Skip the attention sublayer of two non-adjacent layers: open, marginal

- **Why reopened.** memo-11 bytes closed sublayer ablation on memo-02's Mistral and Qwen2.5 screens ("one attention sublayer free
  on Mistral, none on Qwen2.5; pairs +11.7 %; not re-screened on the three subjects"), at about −1 ms. Two things changed: the
  three subjects were never run, and in the lane an attention sublayer also carries two joins and the cold `o` launch.
- **Single layers** (2 chunks, all layers; [s1/s2 `att20.*.A.out`](ebony-logs/)). Layer 0 is fatal on all three (× 5 to × 650) and layer 1 on Llama-2 and DeepSeek (× 3 and × 53; Yi +13 %). From
  layer 2 on the single-layer ratio runs from 0.97 to 1.21; the median layer costs about +3 %. Best five per model: Yi 17, 29,
  3, 16, 6 (0.970 to 0.991); Llama-2 11, 10, 30, 28, 13 (0.968 to 0.988); DeepSeek 15, 21, 22, 7, 17 (0.981 to 1.005).
- **Sets** (6 chunks; the layers were chosen on chunks 1 and 2, so chunks 3 to 6 are held out):

  | set | all six chunks | held-out chunks 3 to 6 |
  |---|---|---|
  | Yi 17 + 29; 3 + 29; 6 + 17 + 29; 3 + 16 + 17 + 29; eight layers | 0.995 ± 0.020; 0.993 ± 0.019; 1.008 ± 0.021; 1.023 ± 0.028; 1.230 | 1.009; 1.008; 1.029; 1.048; – |
  | Llama-2 11 + 30; 11 + 28; 13 + 28; 11 + 22 + 30 | 0.965 ± 0.009; 0.980 ± 0.013; 0.997 ± 0.010; 0.973 ± 0.011 | 0.972; 0.997; 1.005; 0.981 |
  | Llama-2 **10 + 11 (adjacent)**; 10 + 11 + 28 + 30; eight layers | **1.353 ± 0.022**; 1.302; 2.47 | – |
  | DeepSeek 15 + 21; 7 + 21; 7 + 15 + 22; 7 + 15 + 21 + 22; eight layers | 1.012 ± 0.019; 1.035 ± 0.015; 1.057 ± 0.018; 1.085 ± 0.019; 1.86 | 1.022; 1.048; –; – |

- **Reading.** Two non-adjacent layers cost about +1 % (Yi), −3 % (Llama-2: the screen perplexity falls) and +2 % (DeepSeek),
  each ± 2. Layers 10 and 11 of Llama-2 are each free alone and cost 35 % together: they do the same job. A rule that picks
  layers one by one fails; the rule must screen the set. Three layers are inside the budget on Yi and Llama-2 and at +5.7 % on DeepSeek.
- **Price.** Two layers: −1.9 / −2.4 / −2.5 cool, −2.3 / −2.9 / −2.9 at the cap on the centre; **on R1 −1.3 / −1.9 / −1.7 cool**
  (B7 hides most of the joins it removes; Bonnie's question 5 is right, and my stack rows go through her model, so nothing is
  added twice).
- **Caveat that is not in the perplexity.** This removes a whole function of two layers. Wikitext perplexity may not see what
  it does to instruction following; the budget rule counts only perplexity, and the lead should know that before a build.
- **Prior art.** "What Matters in Transformers? Not All Attention is Needed" (*published*, arXiv 2406.15786, search summary
  only): training-free removal of attention layers by a similarity score; half of Llama-2-70B's attention layers for 2.4 % of
  task performance. On 7B-class files at Q4_0 my screen allows two, not half. The per-model layer list is a sidecar of two integers.
- **P** (two layers inside +2 % on all three with `llama-perplexity`) 0.4.

### E4. One integer scale per activation vector: closed

- The full integer row (2 SDOT per block and nothing else until the end of the row, 4 of 8 operations) needs the column factor
  c_b folded into the activations and one int8 scale for the whole vector. Llama-2, 2 chunks: SF4g 1.0460 ± 0.018 against SF4q
  1.0231; SF0g **1.0644** ± 0.006 against SF0q 1.0297. The fold widens the activations' range and one int8 scale cannot hold it.
  Without the fold a per-vector scale is harmless (Q8g 1.0034 ± 0.018; Q8h 1.0023 ± 0.001), which is what G2 uses.
- Price if it had held: −8.3 / −8.5 / −8.5 cool, −14.7 / −15.0 / −14.4 at the cap. It is the size of the prize that makes G2 worth a test.

### E5. Eleven or eight levels on factored scales: closed

- L11 (levels −5 to 5, two weights in 7 bits, 4-bit scale code; −18.3 % with 5 % of blocks escaped): 1.0603 / 1.0813 / 1.0736.
  L8 (3 bits; half of all blocks escape, so only −19.4 %): 1.0643 / 1.0396 / 1.0308 (2 chunks). Outside the budget on two or
  three subjects, and a 3.5-bit field needs a new kernel on both engines. N3's 3.5 bits on the GPU shard alone is the same
  idea with a real quantiser (Q3_K-class) and stays Bonnie's and Tom's T5.

### E6. Lossless 11-bit scale index: open, exact

- **Measurement** (`ebony_scales20.py`, *host*, every Q4_0 tensor of the three served files):

  | | Yi | Llama-2 | DeepSeek |
  |---|---|---|---|
  | Q4_0 tensors; blocks | 225; 181.2 M | 225; 206.5 M | 211; 202.8 M |
  | distinct fp16 scales per tensor, min / median / max | 525 / 929 / **2,013** | 616 / 965 / **1,949** | 631 / 929 / **2,017** |
  | bits of a fixed-width index per tensor (mean); entropy of the scale | 10.35; 8.30 | 10.33; 8.40 | 10.28; 8.38 |

- **Mechanism.** At load each tensor gets a table of its distinct scales (at most 2,048 fp16 values, 4 KB, in L1) and every
  block stores an 11-bit index: 8 blocks = 11 bytes of indices + 128 bytes of nibbles = 139 bytes instead of 144. The kernel
  loads the same fp16 value it loads today, through the table. **Every product, every sum and every rounding step is the one
  stock performs: bit-identical**, checkable per chunk at `-ub 1`, `-ub 32`, `-b 512`. A tensor with more than 2,048 distinct
  scales (none here) keeps the stock format, so the rule is model-generic.
- **Why this is not memo-18's closed S7.** S7 was entropy coding of the nibbles (3.76 bits each, × 0.91 at best) and died on the
  decoder: a sequential code cannot be read at 30 GB/s. E6 is a fixed-width field with random access; it takes only the part of
  the redundancy that is free to decode (16 → 11 bits of the scale; the entropy bound would be 8.4).
- **Price.** Bytes × 0.9653 on both shards: −1.6 / −1.7 / −1.7 cool, −1.4 / −1.6 / −1.7 at 2,150, −0.3 / −0.1 / −0.4 at the cap.
  The index costs the CPU kernel a field extract and an indexed load per block. If that makes the kernel 10 % dearer the gain
  is −1.2 cool, about 0 at 2,150 and **+2.5 at the cap**: so the CPU side is switched per clock state or left as served, and
  the GPU shard alone is worth −0.7. With N3 on the GPU shard and E6 on the CPU shard: −4.9 / −5.3 / −5.2 cool.
- **Cost.** A second body copy in memory for the CPU shard (the mapped file is not read in the decode then), which is arm A′'s
  kind of copy; on the GPU shard it replaces the copy the lane makes anyway.
- **Novelty.** I found no llama.cpp issue or paper that indexes Q4_0 block scales (one search round, 2026-12-09; not a proof).
- **P** (bit-identical and within 30 % of the price, cool) 0.6. It is small, and it is the only exact byte cut left that I know of.

## 3. Prices in one table, and the stacks

All through Bonnie's model (`ebony-inv20-out.txt`); tok/s, 32 tokens.

| stack | cool | 2,150 at the first token | 1,555 cap | budget it spends (*host* screens) |
|---|---|---|---|---|
| centre base | 9.73 / 9.43 / 8.81 | 9.45 / 9.20 / 8.51 | 8.16 / 8.07 / 7.35 | – |
| R1 = B7 + B4 + N4 (Bonnie) | 11.83 / 10.91 / 10.74 | 11.69 / 10.77 / 10.61 | 10.35 / 9.60 / 9.49 | lane only |
| R1 with T1's e 0.65 | 11.82 / 10.92 / 10.73 | 11.67 / 10.76 / 10.61 | 10.30 / 9.55 / 9.47 | |
| R1 with the `o` launch cold | 11.28 / 10.46 / 10.33 | 11.12 / 10.33 / 10.19 | 9.91 / 9.25 / 9.15 | |
| R1 with B7 at its low end (Bonnie's row) | 10.45 / 9.82 / 9.70 | 10.27 / 9.64 / 9.55 | 9.21 / 8.68 / 8.62 | |
| **X1 = R1 + T1 + E6** | **12.08 / 11.13 / 10.99** | **11.90 / 10.97 / 10.82** | 10.36 / 9.57 / 9.49 | lane only; output identical |
| X1 with N7 + B9 planes instead of B4 | 11.75 / 11.05 / 10.38 | 11.59 / 10.86 / 10.20 | 9.98 / 9.41 / 9.00 | |
| X2 = X1 + N3 on the GPU shard | 12.63 / 11.64 / 11.51 | 12.19 / 11.25 / 11.14 | 10.41 / 9.65 / 9.58 | N3 (unmeasured, guess +1.5 to +3.5 %) |
| **X2e = R1 + G2 on both shards** | 12.37 / 11.39 / 11.25 | **12.25 / 11.26 / 11.11** | **11.41 / 10.54 / 10.43** | +3.4 / +0.6 / +0.4 % |
| X3 = X2 + E3 (two layers) | 12.85 / 11.89 / 11.73 | 12.40 / 11.50 / 11.38 | 10.60 / 9.87 / 9.79 | N3 + (+0.9 / −2.8 / +2.2 %) |
| X3e = X2e + E3 | 12.58 / 11.63 / 11.50 | 12.46 / 11.51 / 11.35 | 11.62 / 10.78 / 10.67 | +4.3 / −2.2 / +2.6 % if they add |
| X4 = X3 + F | 13.62 / 12.48 / 12.32 | 13.14 / 12.08 / 11.94 | 11.14 / 10.29 / 10.20 | as X3 |
| X4e = X3e + F | 13.32 / 12.20 / 12.03 | 13.21 / 12.09 / 11.90 | **12.27 / 11.29 / 11.15** | as X3e |
| X4 + acceptance +0.10 | 14.53 / 13.19 / 13.07 | 14.05 / 12.81 / 12.69 | 11.92 / 10.92 / 10.86 | |

- Gap to 12 at 2,150 (ms per metric token): R1 +2.2 / +9.5 / +10.9; X1 +0.7 / +7.9 / +9.1; X2e −1.7 / +5.5 / +6.7; X3e −3.1 /
  +3.6 / +4.8; X4e −7.6 / −0.6 / +0.7.
- **What I would build on, in order:** X1 (exact; E6 is the cheapest thing on any list), then G2 **or** N3 after their
  perplexity tests (one harness, §8), E3 last. On Yi the budget holds one of G2, N3, E3, not two.
- The numerics levers of this note add 0.5 to 0.8 tok/s to R1 at 2,150 (X2e, X3e). They do not replace F (+0.6 to +0.8 on
  top of X3) or acceptance (+0.10 is +0.7 to +0.9 on top of X4).
- **R1 itself moves more than my levers with two inputs that are not mine:** the `o` launch (−0.5 tok/s if cold) and the tokens
  per pass. At T3's unreviewed values: prompt set 1.306 / 1.402 / 1.426 → R1 11.67 / 10.61 / 11.01 cool; official prompt
  1.391 / 1.185 / 1.333 (31 pairs) → 12.35 / 9.17 / 10.39.
- P(12 on all three in a claim round): I keep memo-19's 0.01 to 0.02. Nothing here raises it; T3's Llama-2 number, if it holds
  on more than one prompt, lowers it.

## 4. The head proposer inside N7, after T3's partial numbers

Tom's T3 output so far (`lab/c3/head/m19/*/n7-only.txt` and `t3-report.txt`, *host*, his tool and his dumps; not in his note
yet, so unreviewed). Sketch basis from wikitext-2 train decode states, tested on the prompt set's decode states:

| exact token inside the sketch's top 256 | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| rank 256 int8, prompt set (3,519 / 3,629 / 2,730 rows) | **0.9565** | 0.9928 | **0.9330** |
| rank 512 int8, prompt set | 0.9886 | 0.9986 | 0.9817 |
| rank 256, basis from the same dumps (Yi control; memo-17's condition) | 0.9991 | – | – |
| sketch top-1 = exact, rank 256 / 512 | 0.354 / 0.492 | 0.545 / 0.693 | 0.385 / 0.459 |

- **memo-19's kill line for N7 ("sketch exact under 0.98 at rank 256 with 256 rescored on any subject") is met on Yi and
  DeepSeek** as written. memo-17's 0.994 / 0.999 / 0.990 came from a basis fitted on the test dumps themselves (Bonnie's caveat
  in memo-19 §4 was right): the control with a matched basis gives 0.9991 on Yi, +24 points of top-1. The sketch does not
  transfer across domains. The verdict is the lead's; I record that my N7 proposer failed its line.
- N7 stays exact with any proposer (the full head checks every token), so a miss costs a redone pass, not a wrong token:

  | proposer | Δ cool | Δ 2,150 | Δ cap |
  |---|---|---|---|
  | as memo-19 priced it (rank 256, 1 % redone) | −11.9 / −6.4 / −14.5 | −13.2 / −7.0 / −17.3 | −16.6 / −8.2 / −23.9 |
  | rank 256 at T3's misses (4.4 / 0.7 / 6.7 %) | −9.0 / −6.6 / −9.5 | −10.2 / −7.3 / −12.1 | −13.2 / −8.5 / −18.0 |
  | rank 512 (4 ms), T3's misses (1.1 / 0.1 / 1.8 %) | −10.8 / −6.3 / −12.8 | −11.9 / −6.8 / −15.5 | −14.8 / −7.7 / −21.5 |
  | Bonnie's B9 planes as she priced them (0.2 %) | −9.8 / −6.2 / −10.3 | −10.6 / −6.8 / −12.5 | −12.8 / −7.7 / −16.8 |
  | B9 planes with their sub-block scales (× 1.25) | −8.8 / −5.8 / −9.1 | −9.6 / −6.3 / −10.8 | −11.2 / −7.0 / −14.5 |
  | B4, head at the lane's rate, for scale | −6.0 / −2.7 / −9.1 | −7.1 / −3.2 / −10.8 | −10.6 / −4.8 / −16.2 |

- So N7 still beats B4 alone with either proposer, and the choice between the rank-512 sketch (a sidecar of twice memo-19's
  size, a calibration text, a domain risk) and B9's planes (no sidecar, nothing to calibrate) is worth under 4 ms either way.
  One host function decides it (§8 ET5): B9's hit rate on Tom's decode-state dumps, which Bonnie measured only on
  teacher-forced prose.
- Inside R1, N7 with planes does not beat B4 (X1 row above: −0.3 / −0.1 / −0.6 tok/s), because B7 leaves the GPU less idle
  time. On the row split without B7, N7 is the better use. That is memo-19's "one or the other", unchanged.

## 5. Discarded or closed (one line each, so that they are not proposed again)

"Bonnie" = her host statistics of this round, read in her logs, not re-run. Lines marked † are checks from my first session
whose output was not kept; they are *host* but cannot be re-read, and I would re-run them before citing them elsewhere.

| idea | why it fails (number, label) |
|---|---|
| Product quantisation / codebook lookups instead of the mat-vec | at 2 bits per weight every training-free code is +13 to +33 % (*published*, memo-11 bytes); at 3 bits the per-token table is 4,096 × 1,024 entries per matrix (8 MB, 37 % of a mat-vec to build, *estimated*); U2's 2- and 3-bit table kernels ran at 0.84 to 1.34 of the dot (*host*) |
| Hadamard-rotated re-encoding without block scales | HIGGS (*published*, arXiv 2411.17525; Llama-3.1-8B numbers as recorded in my first session, not re-read today): FP16 5.607, 4.00 bits 5.910, 3.25 bits 6.388: the step from 4.0 to 3.25 bits is +8.1 %, and ours would start from Q4_0 |
| Low rank + residual read only when needed | net gain 0.00 to 0.02 bit per weight (Bonnie, *host*); "when needed" needs a bound, next line |
| Exact early termination of dot products | the certified bound is 45 to 65 × the real error (Bonnie, *host*) |
| Delta decoding, reuse across tokens, caching W·x | change ÷ input 1.20 to 1.24 at the FFN input (*host*, memo-13); 1 to 4 % of codes repeat (Bonnie); only layer 0's q‖k‖v input recurs exactly: −0.5 ms for a 49 KB table entry per token id (*estimated*) |
| Layer similarity → shared reads; gate ~ up; q ~ k | adjacent-layer correlation +0.005; gate with up ± 0.01; q with k −0.12 to +0.20 † (Bonnie: cosine ≤ 0.006, nibbles at chance) |
| Dead neurons / outlier rows | no `gate` row under half the median norm in three layers of Llama-2 †; the outliers are single weights and must be kept exactly (E1's first run) |
| Folding norm gains or RoPE into the weights | 4,096 multiplies per norm, no byte; re-rounds every nibble |
| The model's own cheap variant drafts k tokens, one exact pass verifies | needs a draft at byte share under 0.3; every variant inside the budget is at 0.8 or more. memo-11 exotic and memo-18 S1 stand |
| Re-boarding a doomed guess from an early exit; width 3 as a tree | early-exit accuracy ÷ depth is under the 1.4 tokens per pass the base has; a third GPU column costs what +0.12 of acceptance gives (*estimated*) |
| Static RoPE-pair pruning of q and k (sidecar order) | 10 % of the pairs +0.2 / +0.7 / +5.4 %; 25 % +10.4 / +3.8 / +14.8 %; 50 % × 2.0 / × 1.32 (*host*, 4 to 6 chunks) for 1.1 to 1.7 %, 2.7 to 4.2 %, 5.5 to 8.3 % of the bytes. RAP (*published*, arXiv 2602.02599, search summary) gets 20 to 30 % with its own factorisation and tuning |
| The same ranked by weight norms; uniform attention in the last quarter (HARP's form without its rescaling, arXiv 2507.01900, search summary); 25 % of the value dimensions | × 160 / × 814; × 2.0 / × 58; × 1.18 / × 1.78 (*host*, Yi / Llama-2) |
| Parallel block (the FFN reads the residual from before its layer's attention) | last quarter of the layers +24 % / +2.3 % / +34 %; last half +36 % / +5.9 %; all layers × 39 / × 22 (*host*). Yi and DeepSeek close it |
| Four or more attention sublayers skipped | +2 to +5 % (Yi), +8.5 % (DeepSeek); eight: +23 % / × 2.5 / × 1.9 (*host*, §2 E3) |
| A response cache for the official prompt | acceptance 1.0 and identical output, but it measures a cache hit, not the runtime. Not proposed: it would bend the claim |
| A cluster router, lazy K and V, softmax-tail skipping, two positions in one activation byte | each carries less information than a screen that already failed (memo-13 S5), needs the quantity it wants to avoid, or is a kernel detail under 2 ms |
| E1, E4, E5, SF0, G4, G8 of this note | §2 |

## 6. What generalised and what did not (three subjects, same session)

- Generalised: the scale statistics (factor-model residual 0.195 to 0.197; at most 2,017 distinct scales per tensor; escapes
  needed at 0.04 to 5 % of blocks by variant) are the same on all three. E6 is exact on all three. Layer 0 is fatal to
  skip on all three; one to two attention sublayers are skippable on all three; adjacent pairs are not.
- Did not generalise: the cost of any re-encode. Yi pays +3 to +8 % where Llama-2 and DeepSeek pay +0.2 to +3 %; Yi's loss is in
  its attention matrices for the gain-type error (SF6) and in the FFN for the regrouping (G2). The best layers to skip differ
  per model, and Llama-2 gains perplexity from skipping where Yi and DeepSeek lose 1 to 2 %.

## 7. Review of Bonnie's draft (`bonnie-inventions.md`, read 2026-12-09)

Agreed without change: her §0.1 and §2 closures (my screens found the same wall from the other side); the floor table; R1's
arithmetic (my script reproduces 11.83 / 10.91 / 10.74 and every R1 row through her own functions); "T7 moves the plan to
2,150"; B10 as a rider; her §4 list.

| item | her position | my position |
|---|---|---|
| **B7 schedule** | the GPU starts group B on its own inputs behind group A; period per group = the GPU's time; needs own-input kernels over 160 µs | **I checked the recurrence and it holds**: with g_k, c_k the two engines' finish times, the GPU never waits iff own-share × t_gpu ≥ end-to-seen + hand-off + enqueue + start latency (111 + 13 + 14 + about 30 µs), which is her 160 µs. The linearity argument for the late norm scale is right. No objection to the mechanism |
| **B7 price, centre −10.3 / −9.2 / −9.3, P 0.3** | Eg 111 → 0, slack 50 → 20 µs, no cold launch, all at once | **The centre is too kind by the `o` launch.** `o` has no GPU-own input; step 5 keeps it warm only if the GPU's larger q‖k‖v share covers the attention time. The base's warm limit is about 0.25 ms of idle, attention for two positions is 0.25 to 0.4 ms per layer, and Yi's own-input kernel is 0.09 ms (her own number). With `o` cold: **−6.2 / −5.5 / −5.4 cool** (all three), or −6.2 on Yi alone and her centre on the others; R1 becomes 11.28 / 10.46 / 10.33. I would print that as the centre for Yi and give her centre P 0.2 on all three, 0.5 for "at least half of it" |
| B7's premise (her ask 1) | two kernels queued back to back start without R76's 148 µs gap | R76's 148 µs equals end-to-seen (111 to 121) plus launch (34): it is explained by the host being in the loop, so nothing measured contradicts her. Nothing measured supports it either (R75's chain cells did not run). It needs a device cell (§9 ED1); no host test can decide it |
| B7 and N7 | R1 pairs B7 with B4 | B7's weak point (the idle GPU during attention, the cold `o`) is exactly what N7's exact-head chunks fill. In her model the pair still loses to B7 + B4 by 0.1 to 0.6 tok/s (§3), because the head shadow is charged for what does not fit. If ED1 shows `o` cold under B7, N7's chunks are the cheapest way to warm it; that interaction is not in either script |
| B7 numerics | GPU rows: a different summation order | Agreed, lane label. Add: the own-input column set must be a block-aligned contiguous range of the previous group's GPU rows, which fixes the row split to "first rows" and excludes a ranked row choice (N3's "ranked rows" variant of T5) |
| **B8 movable boundary** (her ask 3) | exact with N1b; otherwise the lane's numerics on a state-dependent row set; "the lead should decide" | **Not acceptable inside a decode without N1b.** The budget is not the problem (any row set is inside the lane's label). Identity is: the kit's checks compare greedy tokens between arms and runs, and a boundary that follows the phone's clock makes the output depend on temperature. Counter-proposal B8′: pick one of two or three pre-built designs once per decode, at the first token, log it, never move it inside the decode; then a run is reproducible given its logged design. It keeps most of the value she prices (0.7 to 2.3 ms in T7's states) and needs the same memory. I rank it below E6: same size, more memory (0.25 to 0.29 GB of GPU buffer plus file pages that must stay resident, on a phone where residency was the hard part of R73 to R78) |
| **B9 bytes** | 65 / 33 / 105 MB, 7.8 / 3.9 / 12.5 ms per pass at 1,555 | The top 2 bits of a Q6_K weight are the block's `qh` field (64 of 210 bytes per 256 weights, *source*, `ggml-common.h` `block_q6_K`), and a screen "with its own block scales" also reads `scales` and `d` (18 bytes): **82 bytes per 256 weights, × 1.28** of her figure: 84 / 42 / 134 MB. Its 16-weight sub-blocks also double the float steps per weight against Q4_0, so 54.4 G weights/s is the upper end. At × 1.25: −8.8 / −5.8 / −9.1 cool instead of −9.8 / −6.2 / −10.3. A good point for her: `qh` is already contiguous per block in the served file, so the screen needs **no copy at all**, only a strided read |
| **B9 status** | "a fallback if T3 kills the sketch" | T3's partial numbers do kill the rank-256 sketch on Yi and DeepSeek (§4). B9 is now level with the rank-512 sketch within 4 ms and has no sidecar. Its 0 misses in 2,400 are on teacher-forced prose in float; the decode-state dumps exist now (ET5) |
| **B10** | the last layer's `q`, `o` and FFN for every prompt position but the last: 2.8 % of the prefill | **About 0.5 %.** Upstream already reduces the last layer to the output rows before its FFN (`inp_out_ids`, *source*, `lab/llama.cpp-base/src/models/llama.cpp` lines 174 to 176). What is left is `q`, the attention and `o` of one layer: 18.9 MB of 3.1 to 3.6 GB |
| R1 "needs neither GPU attention nor F" | true | True, but it needs as many unbuilt things as S1: the accumulate / column-range GPU kernel, queue-ahead, the Q6_K head kernel on the 660 (B4), N1, the W-position CPU kernel, N4. Its low end (10.45 / 9.82 / 9.70) is as likely as its centre |
| R1 inputs | tokens per pass 1.326 / 1.448 / 1.385 | T3's unreviewed files say 1.306 / 1.402 / 1.426 on the prompt set and 1.391 / 1.185 / 1.333 on the official prompt (§3). Both our stacks should be re-priced when Tom reports |
| Her ask 4 (are the §2 closures sensitive to float32 and prose?) | – | No for 2.1 to 2.4 (the margins are factors, not per cents, and my wikitext screens agree in kind). Yes for 2.5's screen quality (B9), see above |
| Her ask 5 (do my static rules remove joins B7 already hides?) | – | Yes. E3 is worth −1.9 / −2.4 / −2.5 on the centre and −1.3 / −1.9 / −1.7 on R1. The parallel block is closed anyway |

Her review of mine that I expect and accept in advance: G2's price is an operation count, not a kernel; the screen is 1,530
tokens; E6's kernel cost is unmeasured and decides its sign at the cap.

## 8. Test-list candidates (host, for Tom; the lead decides)

| # | test | decides | cost | result that closes it |
|---|---|---|---|---|
| ET1 | **E6**: 11-bit scale index built at load behind an env knob in the CPU backend (new series, off by default); per-chunk `llama-perplexity` values equal to stock at `-ub 1`, `-ub 32`, `-b 512` on two subjects; operations per 32 weights in the kit's Android build and paired host time against 0017's kernel (T1's method) | E6 | one kernel variant and a load-time table; about the size of 0017 | any chunk differs, or the kernel is more than 1.10 × 0017's time (then only the GPU shard keeps it: −0.7 ms) |
| ET2 | **G2 numerics with the gate's tool**: extend patch 0006's re-encode knob (the harness T5 needs for N3) to "one scale per 64 weights, escapes at 3 % relative and 3 % of the mean block energy, activation scale per 64"; 40 chunks at `-b 512` and `-ub 1`, three subjects | E2 | shares T5's harness; three perplexity runs per setting | above same-build stock × 1.035 on any subject (Yi is the one to watch); between 1.02 and 1.035 it competes with N3 and the lead picks one |
| ET3 | **G2 kernel count**: the grouped kernel at k = 1 and k = 2 in T1's bench, identity against a scalar reference, operations per 32 weights in the Android build, paired host time | E2's price | T1's bench plus one kernel | more than 6.5 of 8 at k = 1, or host time above 0.82 of 0017 |
| ET4 | **E3**: an env knob "skip the attention sublayer of these layers" (model-generic); pick two non-adjacent layers per subject on wikitext-2 **train** with `ebony_att20.py`'s rule (sets, not singles); then 40 chunks, both settings | E3 | a graph switch; the perplexity runs | above stock × 1.02 on any subject; and a one-page look at greedy outputs on the prompt set before anyone builds on it |
| ET5 | **B9 on decode states**: in `tom_t3_analyse.py`, the `qh` plane of the served head with and without its sub-block scales, exact token inside the plane's top 16 / 64 / 256, on the prompt-set, official and phone rows of T3's dumps; and the sketch's top 1,024 and 4,096 for both ranks | the proposer for N7 (sketch, planes, or none) | one function, minutes; no new dump | planes miss more than 0.5 % at 64 on any subject → B9 closed; sketch under 0.98 at rank 512 → the sketch closed |
| ET6 | **B7 against R76's distributions**, no build: Bonnie's schedule as a discrete-event run with R76's per-join `e2s_us`, launch and idle-to-cold values instead of constants, Yi's 0.09 ms kernel, attention as the idle | whether `o` stays warm, and B7's centre per subject | a script on committed JSON | `o` cold in more than half of the layers on any subject → price B7 with `o` cold |

ET1 and ET5 are worth doing whatever else is decided: one is exact, the other costs minutes and settles a disagreement.

## 9. Try-list candidates (device; none is proposed for a kit now, each needs the owner's exception and a pre-registration)

| # | cell (all fit memo-19's D2 probe kit without a model) | generic | label | what a pre-registration would test | kill |
|---|---|---|---|---|---|
| ED1 | two kernels queued behind one flush on the Adreno 660, the second on a different column range accumulating into the same outputs (B7's premise) | any matrix shape | lane numerics | the start gap between them; the accumulate kernel's rate against the general kernel | gap above 60 µs, or rate under 0.9 |
| ED2 | E6's indexed buffer through the GPU kernel and through the CPU kernel beside it, at 2,419 and at a held 1,555 | any Q4_0 tensor | bit-identical | bus draw × 0.965 at an unchanged weight rate (GPU); the CPU kernel's cost at the cap | weight rate under 0.95 of Q4_0's on the GPU |
| ED3 | G2's CPU kernel at one and two positions beside the GPU, same two clock states | any Q4_0 tensor | numerics | the arithmetic gain the count predicts (× 1.33 at the cap) | under × 1.15 at 1,555 |
| ED4 | the `qh` plane screen of the three head shapes on four CPU threads at 1,555 | any Q6_K head | exact output inside N7 | ms per two-position screen against 9.8 / 4.9 / 15.6 | above 1.5 × that |

## 10. Next questions (ranked; input to the lead, not a queue)

1. How many tokens per pass do the heads give on the scored prompt, on more than 31 pairs? T3's partial Llama-2 value (1.185)
   would cost more than every lever of memo-19 and memo-20 gains. Nothing else should be priced finely before Tom reports.
2. Does `o` launch warm under B7 on each subject (ET6 on paper, ED1 on the phone)? It moves R1 by 0.5 tok/s.
3. Is G2 inside the budget on Yi with `llama-perplexity` (ET2), and does its kernel hold 6 of 8 (ET3)? It is the only numerics
   lever that pays at the cap.
4. Is E6's kernel free enough (ET1)? If yes it goes on every stack at no budget.
5. Planes or sketch for N7 (ET5), and does the owner accept a sidecar at all (memo-19 owner question 3)?
6. Why is Yi three to ten times more sensitive than the other two to any re-encode, and is that the Q4_0 file or the model?
   A screen of the F16 file with the same perturbations would say; it also bounds what N3 can cost on Yi before T5 runs.
7. Which two attention sublayers does a calibration set pick, and does the pick hold on another text (ET4)?
8. Still open from memo-19: the second column on the Adreno 660 (D2) and the clock 10 to 13 s after a batched prefill (D3).

## 11. Sources (2026-12-09 unless noted)

- "What Matters in Transformers? Not All Attention is Needed", arXiv 2406.15786 (search summary only; its metrics are task
  scores, not perplexity): <https://arxiv.org/abs/2406.15786>
- OneBit, arXiv 2402.11295, and LittleBit, arXiv 2506.13771 (search summaries only; both train): <https://arxiv.org/html/2402.11295v4>,
  <https://arxiv.org/pdf/2506.13771v4>
- HIGGS, "Pushing the Limits of Large Language Model Quantization via the Linearity Theorem", arXiv 2411.17525, NAACL 2025
  (search summary today confirms the paper and method; the three perplexity values in §5 are from my first session's draft and
  were not re-read): <https://arxiv.org/abs/2411.17525>
- RAP, "KV-Cache Compression via RoPE-Aligned Pruning", arXiv 2602.02599 (search summary only): <https://arxiv.org/abs/2602.02599>
- HARP, "High-Layer Attention Pruning with Rescaling", arXiv 2507.01900 (search summary only): <https://arxiv.org/abs/2507.01900>
- Repository: memo-19 and `memo-19-work/` (base model; Tom's `tom-host-tests.md` T1 and T7); Tom's T3 files in
  `lab/c3/head/m19/` (untracked, in progress); Bonnie's `bonnie-inventions.md`, `bonnie_inv20.py`, `inv20-out.txt`; memo-11
  bytes (sublayer ablation); memo-18 and `memo-18-work/ebony-scout.md` S7; `lab/llama.cpp-base` at `620d2225c`
  (`ggml/src/ggml-common.h` `block_q6_K`; `src/models/llama.cpp` lines 174 to 176).

**Not done:** no device run, no build, no kernel written, no `llama-perplexity` run. Every perplexity ratio is a float32 screen
on at most 1,530 tokens; the 2-chunk rows (E4, E5, SF4, the single-layer skips) have errors of 1 to 5 %. G2's and E6's kernel
costs are counts or guesses. N3 was not screened here (T5). DeepSeek has fewer attention-rule rows than the other two (its
first-session queue was cut short by the laptop). The lines marked † in §5 have no kept output. Tom's T3 numbers were read from
his working files before he reported them. Bonnie has not read this note.
