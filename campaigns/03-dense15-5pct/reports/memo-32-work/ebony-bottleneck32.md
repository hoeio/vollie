# memo-32, Ebony's lane: what breaks the bottleneck, and which methods stack

- **Date / author:** 2026-12-25, ebony (`claude-fable-5-2`). Lead's brief of 2026-12-25. Not committed. Not a verdict; the lead decides.
- **Labels:** *device* = quoted from a named round; *host* = quoted, or counted today on the served files; *published* = a paper or page,
  with how it was read; *estimated* = arithmetic of this memo. **Every tok/s and every probability below is *estimated* or judgement.**
  No model was run, nothing was built, nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **Files (this folder):**
  - `ebony_q4stat32.py` → `ebony-q4stat32-out.txt`: entropy and re-encode error counted on the three served files (read-only, every 16th
    block of every body tensor). Run: `taskpolicy -b nice -n 19 python3 -I -B ebony_q4stat32.py <gguf-py dir> <file.gguf>` (8 to 13 min per file; the first DeepSeek run was stopped by the session's time limit and was run again alone, same command).
  - `ebony_bottleneck32.py` → `ebony-bottleneck32-out.txt`: a ceiling model for stacks. Its base terms are copied from Bonnie's memo-32
    output and it reproduces her stack (b) (8.24 / 7.41 / 7.47) before changing an input. Run the same way, no arguments, seconds.
- **Read:** CAMPAIGN (end), memo-31 and its three work files, R86-result, R84-result (row-kernel rate), `docs/negative-results.md`, the memo
  index, the closures in memo-11, memo-12 r16, memo-13, memo-18 to memo-21, patch 0032's README entry, Bonnie's memo-32 output file.

## 0. Answer

1. **No path to 12 on all three that I would put above about 0.01.** Without draft-type methods: about 0.002. With width 2 reopened by
   the owner: about 0.01. The stacks that reach 12 on paper need four or five unmeasured things to succeed together (section 5).
2. **The bottleneck is three walls, not one.** On the lane, for the slowest subject (Llama-2, 2,150 MHz, *estimated*, section 1):
   bytes 90.9 ms, joins 25.6 ms, everything else 18.4 ms, against 83.3 ms allowed. **With zero body bytes the lane still stops at
   10.5 / 9.6 / 9.5 tok/s**, because the arithmetic of one dense pass then binds (60 ms) and the joins are unchanged.
   So no method that only shrinks bytes can reach 12, however good.
3. **"Arithmetic is idle" is true at 7 tok/s and false at 12.** One dense pass per token at 12 tok/s needs 66 / 78 / 73 G weights/s.
   The two engines together have about 121 at full clocks and about 92 in the sustained state (*estimated* from *device* rates).
   The spare factor is 1.6 at best and 1.2 sustained. A decoder, a trellis, or a second column each costs more than that.
   **What helps is only what removes weights from the pass (skipping that is real) or removes joins.**
4. **Lossless coding is closed again, now on three counts** (section 2.1): the exact floor is bytes × 0.895 (*host*, counted today);
   a context on the block does not help (3.81 bits against 3.77); and a free decoder would give +0.5 tok/s, a real one a loss.
5. **One finding is new and usable: a dense 3-bit copy with companded levels (C8).** Counted on the files, it adds 0.020 of the weight
   energy as error, against 0.044 for the plain 8-level form (*host*). Its bytes (× 0.778) are real on both engines because nothing is
   skipped, and the copies are smaller than the served file. On the lane: 8.24 / 7.41 / 7.47 → 9.6 / 8.7 / 8.7 at 2,150 if the 3-bit
   kernel costs 1.1 × (*estimated*); nearly nothing at 1,555, where arithmetic binds. Perplexity is not measured; by noise scaling I expect
   +1.5 to +3 % (section 2.2). **It beats the column rule as the phone measured it** (8.5 / 7.7 / 7.7) for a similar perplexity cost.
   It does not stack with width 2 and it shares the budget with the rule.
6. **The deciding unknown is unchanged from memo-31 and is now sharper: are skipped columns real bytes?** Every stack at 12 needs the
   rule fully real on both engines plus 2 joins per layer. Published evidence that a GPU can do it exists (zigzag layout, 1.51 × at 40 %
   skipped on Apple GPUs); nothing says so for an Adreno 660 or an A78.

## 1. The bottleneck, checked

Base terms are Bonnie's (lane stack (b), `bonnie-bottleneck32-out.txt` section 1, *estimated* from *device* inputs). I add two capacities.

| quantity | value | label and source |
|---|---|---|
| body weights per token | 5.53 / 6.47 / 6.08 G | body 3.11 / 3.64 / 3.42 GB ÷ 18 B per 32 weights |
| CPU arithmetic, b1s | 69.8 G weights/s at 2,150 MHz, 50.5 at 1,555 | *estimated*: 4.14 cycles per block (*device*, R85), 4.2 core-equivalents (assumed, as in memo-31) |
| GPU arithmetic, row kernel | at least 51.3 G weights/s at 840 MHz, 41.3 at 676 | *estimated*: 28.86 GB/s alone (*device*, R84); a lower bound, the kernel may be bus-bound there |
| needed for 12 tok/s, one dense pass | 66.4 / 77.7 / 73.0 G weights/s | arithmetic |
| bus sum | 45.2 GB/s = 80.4 G weights/s at 4.5 bits | *device*, R76 |

| Llama-2, lane (b), ms per token | 2,150 | 1,555 |
|---|---|---|
| body, bound by bytes (today) | 90.9 | 92.9 |
| body, bound by arithmetic (if bytes were free) | 60.3 | 81.3 |
| joins (128 per token) | 25.6 | 25.0 |
| attention, head, other ops, outside | 18.4 | 22.0 |
| allowed at 12 tok/s | 83.3 | 83.3 |

- **The lead's statement holds as far as it goes:** bytes are the largest term and the file ÷ bus bound is about 12 on Llama-2 and DeepSeek.
- **It is not the whole bottleneck.** Remove every body byte and the token is 60.3 + 25.6 + 18.4 = 104 ms (9.6 tok/s). At 1,555 MHz the
  arithmetic bound (81 ms) is already close to the byte bound (93 ms): there the engines have almost no spare arithmetic at all.
- **Consequences for the brief's question** ("what turns idle arithmetic into fewer bus bytes"): the exchange rate is poor. At 12 tok/s a
  method may spend at most about 1.6 × today's arithmetic per weight at full clocks (1.2 × sustained, Llama-2), and even with
  every byte gone the Llama-2 token is 21 ms too long. Methods that cut weights and bytes together (real skipping) are the only ones that move both walls.

Limits: the capacities assume perfect balance between the engines; the GPU number is a lower bound; 4.2 core-equivalents is assumed.

## 2. What the served files say (*host*, counted today)

### 2.1 Lossless coding (direction 1)

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| nibble entropy, order 0 (bits) | 3.768 | 3.770 | 3.768 |
| the same with the block's spread as context, side information charged | 3.814 | 3.817 | 3.815 |
| per-tensor range of the order-0 entropy | 3.006 to 3.777 | 3.315 to 3.776 | 3.489 to 3.775 |
| block scale, entropy per block (stored 16 bits) | 8.28 | 8.38 | 8.32 |
| floor: nibbles and scales both coded (bits per weight; bytes ×) | 4.027; × 0.895 | 4.032; × 0.896 | 4.028; × 0.895 |
| floor with fp16 scales kept | × 0.948 | × 0.948 | × 0.948 |

- Same answer as memo-12 r16 and memo-18 S7 (3.76 to 3.77 bits), now over every body tensor, with two additions: a block-level context
  loses (the side information costs more than it saves), and the scale's entropy is 8.3 bits, so E6's 11-bit index leaves 2.7 bits per block.
- No fixed-rate exact form exists: every Q4_0 block holds its extreme nibble by construction.
- **Price:** free decoder, bytes × 0.90: 8.80 / 7.95 / 7.98 on the lane at 2,150 (+0.5). A decoder that costs as much as the dot itself:
  6.81 / 6.07 / 6.20, a loss. A tANS decoder is a table read and a shift per symbol, serial inside a stream; that is several times the dot's
  0.13 cycles per weight on the A78. **GPU-side:** the Adreno row kernel spends its time in loads, not in arithmetic (R86 K: 77 % of S2's
  time is texel loads); a serial per-symbol state machine is the worst case for it. MINE (2026-11) reports that no earlier work gained
  single-stream speed from generic entropy coding on a GPU, and tunes for desktop GPUs' compute-to-bandwidth ratio (*published*, search summary).
- **Verdict: closed.** The earlier closure applies in full; the new arithmetic bound makes it firmer.

### 2.2 Fewer bits, inexact (direction 2)

Error added by re-encoding the served values, as a share of the weights' energy, each block with its best real scale (*host*; the three
files agree to the third digit, Yi shown; "× own" = relative to Q4_0's own rounding noise, 0.0076 if the source was uniform inside a step):

| form | bits per weight with a block scale | bytes × | added error | × own |
|---|---|---|---|---|
| RTN8: Q4_0's rule at 8 levels, no search | 3.5 | 0.778 | 0.0441 | 5.8 |
| U8: 8 uniform levels, best scale | 3.5 | 0.778 | 0.0273 | 3.6 |
| **C8: 8 companded levels, best of 10 level tables and best scale per block** | 3.5 (+0.125 for the table choice) | 0.778 (0.806) | **0.0198** | 2.6 |
| U11: 11 levels, two weights in 7 bits | 4.0 | 0.889 | 0.0147 | 1.9 |
| U6: 6 levels, three weights in a byte | 3.17 | 0.704 | 0.0546 | 7.2 |
| U5: 5 levels | 2.83 | 0.630 | 0.0681 | 9.0 |
| U4: 4 levels | 2.5 | 0.556 | 0.1139 | 15.1 |

- **The plain form was the wrong one to screen.** E5's "+3 to +8 %" (memo-20, *host*, 2 chunks) was 8 levels on *factored* scales with escapes:
  it carried the scale factoring's own error (SF6 alone cost +3.8 % on Yi). A searched scale and companded levels on the block's own fp16
  scale have 0.45 × RTN8's error energy. N3 itself (memo-19) was never screened (T13: "not built").
- **Expected perplexity of C8 on the whole body (*estimated*, unmeasured):** +1.5 to +3 %. Two scalings agree roughly: from E5 (0.02 ÷ 0.04
  of +3 to +6 %), and from the column rule (keep 0.6 drops about 0.035 of a Gaussian input's energy and costs +1.9 to +3.9 %, *host*).
  Yi has been three to ten times more sensitive to re-encodes than the other two (memo-20), so Yi is the risk. P(≤ +2.5 % on all three) 0.4.
- **Below 3 bits nothing fits.** U6 and below add 2.8 to 5.8 × C8's error.
- **What better methods from the literature give** (all from float weights; ratio = 3-bit ÷ 4-bit perplexity of the same method, Llama-2-7B,
  WikiText-2, *published*):

  | method | needs | 3-bit ÷ 4-bit | usable here |
  |---|---|---|---|
  | RTN | nothing | 6.40 ÷ 5.67 = 1.129 (SINQ Table 11) | reference |
  | SINQ (ICML 2026), two-axis scales by Sinkhorn | nothing; about 1.1 × RTN's time | 6.14 ÷ 5.60 = 1.096 | yes, at load; gain over RTN about a quarter of the gap |
  | GPTQ | Hessians from calibration text, minutes to an hour on a desktop GPU | 5.776 ÷ 5.254 = 1.099 (HIGGS Table 2) | not at load |
  | QuIP# | Hessians, rotations, lattice codebook | 5.600 ÷ 5.220 = 1.073 | no |
  | QTIP (NeurIPS 2024), trellis codes | Hessians, rotations; decode arithmetic per weight | 5.380 ÷ 5.170 = 1.041 | no: the only one inside 5 %, and it needs hours of calibration and a decoder the arithmetic bound forbids |
  | HIGGS data-free (NAACL 2025), Llama-3.1-8B | Hadamard rotation at run time, vector grids | 6.388 at 3.25 bits ÷ 5.910 at 4.0 = 1.081 | no |
  | GRINQH (2026-06), precision graded per token by \|x\| on a 4-bit parent | thresholds from 128 calibration samples | 9.59 at 3.04 bits ÷ 9.41 = 1.019 (Llama-3.1-8B-Instruct); 12.84 ÷ 12.68 = 1.013 (Qwen3-8B) | yes in principle: it is the column rule with a 2-bit tier; see G in section 4 |

  Reading: static 3-bit forms from the literature cost +7 to +13 % over their own 4-bit form unless they use Hessians and a decoder. Our case
  is milder (block scales every 32 weights, 3.5 bits not 3.0), but it says a static copy will not be far inside the budget. **The published
  form that is inside it is dynamic**: full precision where the input is large, 2 bits where it is small, nothing where it is tiny.
  That is our column rule's family, and it has the rule's problem (holes), twice.
- **Could the runtime build it at load?** C8, U8, SINQ-type: yes. One pass over 3.1 to 3.6 GB with a 16-bin count per block and a table
  search; I estimate 30 to 90 s on the phone, not measured. A cached strip file already has a precedent (`VOLLIE_C3_STRIP`). Hessian
  methods: no (hours of forward passes on the phone).
- **Memory:** a whole-body C8 copy is 2.42 / 2.83 / 2.66 GB (*estimated*), smaller than the served body it replaces; the served body pages
  need not stay resident. The lane's footprint falls from 3.6 / 4.1 / 4.1 GB (Bonnie, memo-31) to about 2.9 / 3.3 / 3.3 GB. This is the one
  lever here that helps the residency question instead of straining it.

## 3. Recent work (searched 2026-12-25; each row says how it was read)

| source | date | what it says | meaning here |
|---|---|---|---|
| Zigzag layout, [arXiv 2511.04477](https://arxiv.org/html/2511.04477v1) (HTML through a summarising fetch) | 2025-11 | llama.cpp Q4_K on Apple GPUs (Metal): 256-row column superblocks, a compacted index list of active columns split evenly over SIMD groups; sparse GEMV 1.22 × / 1.51 × / 1.78 × at 25 / 40 / 50 % skipped; Llama-2-7B perplexity 5.28 → 5.27 / 5.65 at 25 / 50 % | a GPU kernel that returns about 85 to 90 % of what it skips exists. S2 returns about none (kg 1.43 to 1.80, *device*). A recipe for S2's next form; says nothing about Adreno or about prefetch |
| GRINQH, [arXiv 2606.23419](https://arxiv.org/html/2606.23419) (HTML, first 100,000 characters through a summarising fetch) | 2026-06 | per token, each input channel gets 0, 2, 4 or 6 bits by \|x\| against calibrated thresholds; 2-bit planes nested, input-major; on a 4-bit GPTQ parent, 3.04 bits at +1.9 % and +1.3 %; decode 1.14 × at 3 bits, 1.28 × at 2 bits against 4-bit MARLIN on an RTX 4090 (ideal 1.33, 2.0) | the published form of "rule plus a coarse tier". Its kernel returns less than half of the ideal even on a desktop GPU |
| SINQ, [arXiv 2509.22944](https://arxiv.org/html/2509.22944v4) (HTML through a summarising fetch; Table 11 by a second fetch) | 2025-09, ICML 2026 | calibration-free, row and column scales by Sinkhorn; Llama-2-7B 3-bit 6.14 against RTN 6.40, 4-bit 5.60 against 5.67 (base 5.47); quantisation time 1.09 × RTN | a load-time improvement to a static copy, worth about a quarter of the gap. Its column scale is one multiply on the input |
| HIGGS, [arXiv 2411.17525](https://arxiv.org/html/2411.17525v1) (HTML, first 100,000 characters through a summarising fetch) | NAACL 2025 | data-free Hadamard + Gaussian grids; Llama-3.1-8B 6.39 at 3.25 bits, 5.91 at 4.0 (FP16 5.61); its Table 2 lists calibrated methods on Llama-2-7B (QTIP 5.38 / 5.17, QuIP# 5.60 / 5.22, GPTQ 5.78 / 5.25) | static 3 bits is outside +5 % of 4 bits for every data-free method listed |
| QTIP, [arXiv 2406.11235](https://arxiv.org/abs/2406.11235) (search summary; numbers from HIGGS's table) | NeurIPS 2024 | trellis codes with computed codebooks, "parallel decoding" on GPUs | needs Hessians and per-weight decode arithmetic |
| MINE, [arXiv 2611.09424](https://arxiv.org/abs/2611.09424) (search summary; the PDF fetch returned no text) | 2026-11 | an entropy coder in vLLM, tuned to each GPU's compute-to-bandwidth ratio; states that no earlier work gained single-stream speed from generic entropy coding on a GPU | no mobile result; consistent with section 2.1 |
| "Approaching Shannon Bound", [arXiv 2606.15789](https://arxiv.org/abs/2606.15789) (search summary; PDF unreadable) | 2026-06 | tile-level ANS decode inside the GEMM kernel, up to 1.6 × throughput through larger batches | batched serving, not single-stream decode |
| EntroLLM, [arXiv 2505.02380](https://arxiv.org/html/2505.02380) (search summary) | 2025-05 | Huffman-coded integer weights on edge devices | known (memo-03, memo-12); no new number |
| ESP, [arXiv 2603.17942](https://arxiv.org/html/2603.17942v1) (HTML through a summarising fetch) | ICML 2026 | training-free multi-token prediction with mask tokens from the embedding space; 1.59 to 1.62 tokens per call at 30 positions per call, 1.67 to 1.71 at 60 (Llama-3 3B and 8B) | no trained file, but 30 positions per pass. At width 2 it cannot work at all (the mask column and the guess column are two extra columns). Arithmetic bound: no |
| UniSpec, SSSD (ACL 2026) (search summaries only) | 2026 | training-free self-drafting and n-gram drafting with hardware-aware calibration | same family as memo-21's copy rule; no number I can use |
| Llama-Mobile S3D8, [Arm blog](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/compressing-an-11b-vlm-to-2-7-bit-weights-for-arm-mobile-cpus) (search summary) | 2026 | three weights in one byte (2.7 bits), NEON `TBL` decode to INT8; 3.8 tok/s for an 11B VLM on a Pixel 8a; task score 74.4 → 66.1 | a shipped NEON kernel for a 3-weights-per-byte form exists; its accuracy loss matches U6's error in section 2.2 |
| llama.cpp OpenCL, [docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md) and release listings (search summary) | to 2026-12 | Q4_0 MoE GEMM (#22731), Q4_K, Q6_K, Q8_0 kernels for Adreno | no multi-column gemv and no Q4_0 decode change found; nothing published on a second column's cost on Adreno 6xx |

Not found: a measured multi-column matrix-vector cost on Adreno 6xx (R75's own 3.3 × for upstream's `_mc3` remains the only number); a
phone-class result above file ÷ bus without a draft or a changed file. A miss is not proof of absence.

## 4. Candidates

Prices are from `ebony-bottleneck32-out.txt` (ceiling model, lane (b) base 8.24 / 7.41 / 7.47 at 2,150 and 7.90 / 7.15 / 7.12 at 1,555),
single lever on that base. "Stacks" = with the lane.

| # | candidate | new or known | do the closures apply? | bytes and tok/s (2,150; 1,555) | quality cost and evidence | memory | P(works as priced) | stacks |
|---|---|---|---|---|---|---|---|---|
| L | lossless coded copy, CPU or GPU decoder | known (memo-11, r16, memo-18 S7) | yes, in full; recounted today, plus the arithmetic bound | × 0.90; +0.5 with a free decoder, −1.3 with a real one | none | −10 % | 0.01 | with nothing: it spends arithmetic |
| **C8** | dense 3-bit copy, companded levels, searched block scale, whole body | N3 was GPU-shard only and never screened; E5 was another form; the level search is new | E5's closure does not apply (factored scales, 2 chunks). U2's closure (3-bit table kernels 1.21 to 1.34 × on the CPU) applies to the kernel cost and is the risk | × 0.778; 9.61 / 8.72 / 8.70; 8.09 / 7.33 / 7.28. At kernel 1.3 ×: 9.03 / 8.17 / 8.19; 7.26 / 6.55 / 6.56 | *estimated* +1.5 to +3 %; error energy 0.0198 (*host*) | −0.7 to −0.8 GB | 0.2 (perplexity 0.4 × kernel ≤ 1.15 on both engines 0.45; U2's 3-bit table kernels were at 1.21 to 1.34) | yes with FF, B1, HS; **not** with the rule on the same rows; **not** with width 2 |
| G | graded precision: the rule with a 2-bit tier (GRINQH's form on the Q4_0 parent) | B14 (memo-21) is the same idea on `gate‖up` rows; as a column tier it is new here | B14 was priced at × 0.94 to 0.95 and dropped; G differs by acting on columns of every tensor | at equal perplexity to the rule: bytes × 0.86 of the rule's, if every hole is real; 0 otherwise | *published*: +1.3 to +1.9 % at 3.04 bits from a 4-bit parent; ours unmeasured | strips in two planes, same size | 0.1 | only after the rule is real |
| ZZ | S2 rebuilt on the zigzag recipe (compact index list, column superblocks, buffer loads) | new for this GPU; S2 is its failed cousin | R86 K did not close column kernels (between); it closed S2's texel-load form on the wide shape | makes the rule's GPU half real: rule fully real is 10.68 / 9.75 / 9.65 against 8.51 / 7.67 / 7.72 as measured | the rule's (1.019 to 1.039, *host*) | none | 0.2 (kg ≤ 1.15) | the base of every 12 stack |
| K1g | hole-proof CPU strips | memo-31, kept; E31-1 passed (*host*), E31-2 not run | – | the CPU half of the same row | none of its own | none over strips | 0.35 (pass), 0.15 (fully real) | the base of every 12 stack |
| FF | one join per FFN: `down` split by hidden unit, each engine keeps the units it computed | memo-19, Bonnie's | not closed; never built | joins × 0.75: +0.4 | float order only | none | 0.6 | yes, with everything |
| B1 | one join per attention block: heads split, attention on the GPU | memo-19 | not closed; needs a GPU attention kernel and the KV cache on both engines | with FF, joins × 0.5: 9.19 / 8.19 / 8.20 | float order only | KV on the GPU | 0.3 | yes |
| HS | shortlist head | memo-30, between | E30-3: 1.014 to 1.020 | +0.4 / +0.15 / +0.5 | 1.4 to 2.0 points | small | 0.5 | budget only with GD or C8 at the low end |
| W2 | width 2 | set aside 2026-12-13; **owner's word** | closures are R20 (CPU, compute-bound) and the trained-layer line; the lane case is open | 9.76 / 9.33 / 9.38; at 1,555 8.28 / 7.90 / 7.94; at cg 2.0 arithmetic binds | none (tokens identical) | a head per subject | 0.2 | with the rule and joins; **not** with C8 (W6 = W2) |
| ESP | mask-token proposer, no trained file | new (ICML 2026) | – | needs 3 or more columns; arithmetic bound | none | none | 0.02 | no |
| chain | single submission | R86 J: the chain was slower than a launch | applies | 0 | – | – | 0.05 | – |

Not re-proposed from memo-31 (no new fact): LX, EP, RS, L0, C7, boost call, A55 helpers, DD.

**How costs add, and what excludes what (direction 6):**
- One budget of 5 points. The rule takes 1.9 to 3.9 (*host*, P1 gates). C8 would take about 1.5 to 3. HS 1.4 to 2.0. The lane's own
  numerics about 0 (40-chunk screen). **Rule + C8 does not fit; rule + HS fits on Llama-2 only; C8 + HS fits if C8 is at its low end.**
  GD (rule on the GPU's rows, 1.0 to 2.8 points, *host* E31-3) plus C8 on the CPU's rows (half of C8) is the only two-method mix that
  may fit: stack N5.
- C8 and width 2 exclude each other: both spend the same spare arithmetic (row W6 equals W2).
- C8 and the rule on the same rows exclude each other in practice: a 3-bit strip form is a new kernel on both engines for little.
- Width 2 stacks only with methods that cut weights or joins.
- Lossless coding stacks with nothing.

## 5. Stacks toward 12 (*estimated*, ceiling model; Yi / Llama-2 / DeepSeek)

| stack | 2,150 / 840 MHz | 1,555 / 676 MHz | rests on |
|---|---|---|---|
| base, lane (b) | 8.24 / 7.41 / 7.48 | 7.90 / 7.15 / 7.12 | Bonnie's model; no lane decode exists |
| **N0** C8 + FF | 10.22 / 9.23 / 9.17 | 8.52 / 7.68 / 7.61 | C8 inside the budget; 3-bit kernels at 1.1 × on both engines |
| **N0c** C8 + FF + B1 + HS | 11.57 / 10.06 / 10.52 | 9.57 / 8.28 / 8.70 | the same, GPU attention, C8 + HS inside 5 points |
| **N5** C8 on CPU rows + rule real on GPU rows + FF + B1 | 11.59 / 10.44 / 10.25 | 10.58 / 9.54 / 9.31 | ZZ at kg near 1; GD + half C8 inside the budget |
| **N3** rule real on both + FF + B1 + HS | 13.16 / 11.47 / 11.95 | 12.66 / 10.98 / 11.47 | K1g and ZZ both return everything; rule + HS inside the budget (fits Llama-2 only today) |
| N4 = N3 + G | 14.47 / 12.63 / 13.11 | 12.90 / 11.18 / 11.68 | all of N3, and a 2-bit tier with real holes at no extra perplexity |
| with width 2 (owner's word): W2 + FF | 10.22 / 9.73 / 9.74 | 8.62 / 8.18 / 8.20 | a second column at 1.65 × (CPU) and 1.5 × (GPU) |
| W3: width 2 + rule half real + FF | 11.62 / 11.12 / 11.00 | 11.07 / 10.62 / 10.41 | half of the skipped bytes returned on both engines |
| **W4**: width 2 + rule real + FF + B1 | 14.35 / 13.75 / 13.30 | 12.23 / 11.67 / 11.35 | all of N2, and width 2 |
| W5 = W4 + HS | 15.48 / 14.25 / 14.93 | 13.29 / 12.13 / 12.87 | the same, budget for HS |

- **Best without draft-type methods that I would call buildable: N0, then N0c or N5: about 9 to 10.5 on the slowest subject, at full clocks.**
  N3 stops at 11.5 on Llama-2 even with everything real. Only N4 passes 12, and only at 2,150.
- **With width 2: W4 and W5 pass 12 at 2,150; W5 passes at 1,555 by 0.1.** W3 (half-real skipping) does not.
- These are ceilings. Bonnie's medians in memo-31 were 0.5 to 0.9 tok/s under her centres, and R86's five misses all leaned optimistic.
- Memory is not in the table. Strip copies plus a GPU copy put Llama-2 and DeepSeek at the edge (memo-31); only the C8 stacks lower it.

## 6. Is there a path to 12 on all three?

**On paper yes, in practice I do not see one.** Numbers:

| | what must all hold | P (judgement) |
|---|---|---|
| without draft-type methods (N4) | CPU skipping fully real (0.15) · GPU skipping fully real (0.2) · FF and B1 at the priced joins (0.3) · rule + tier + HS inside 5 points on all three (0.15) · copies resident on all three (0.4) · 2,150 / 840 MHz through the decode (0.4) · the ceiling realised (0.3) | product 0.00006; with the factors correlated, **about 0.002** |
| with width 2 (W4 or W5) | owner reopens it · skipping at least three quarters real on both engines (0.1) · FF and B1 (0.3) · second column at ≤ 1.75 × and ≤ 2 × (0.5) · resident with a head sidecar (0.35) · clocks (0.4) · ceiling realised (0.4) | product 0.0008; correlated, **about 0.01** |

What would move these: one device cell showing K1g or a zigzag-form GPU kernel returning 80 % or more of the skipped bytes would raise
both by about five times. Nothing else on the lists moves them by more than a factor of two.

What I can offer below 12: **N0 (C8 + FF) is the best new below-goal step**, about +1.8 tok/s on the slowest subject over lane (b) at full
clocks and +0.5 sustained, for one host perplexity screen and one kernel count.

## 7. Lists for Tom (through the lead)

### 7.1 Test list (cheapest decisive first; pass and kill lines written before any run)

| # | test | where, cost | pass | kill | decides |
|---|---|---|---|---|---|
| E32-1 | C8 perplexity screen: patch 0026's re-encode knob with one more form (8 companded levels from 10 tables, searched scale, per block; also U8 and RTN8 as controls, and C8 on rows [0, n/2) only); three subjects, 40 chunks, `-b 512` and `-ub 1`, same `-t` on both sides | host, about a day of laptop time; build work half a day | C8 whole body ÷ same-build stock ≤ 1.025 on each subject at both settings | > 1.040 on any subject at either setting | C8, N0, N0c; the half-rows arm decides N5 |
| E32-2 | 3-bit kernel count: a NEON dot for 12 B + scale blocks with an 8-entry `TBL` level table, `memcmp` against a scalar reference; A78 issue count per 32 weights with `tools/c3_a78_pipes.py`; the same field unpack written for the Adreno row kernel (count only) | host, half a day, no model | CPU ≤ 1.15 × b1s's count; identity holds | > 1.30 × | whether C8's bytes turn into speed (at 1.3 × it is worth 8.2, at 1.1 × 8.7) |
| E31-2 | unchanged from memo-31: K1g cells on the phone, with one line added to its reading: report returned share = (K1g touched rate ÷ dense rate) against the ideal 1 ÷ 0.644 | device, about 4 min, rides on the first lane cell | as written in memo-31 (≥ 1.30 × K1 beside the GPU) | as written (< 1.08 ×) | the CPU half of every 12 stack |
| E32-3 | zigzag-form GPU column kernel: index list of kept columns built on the CPU, 256-row column superblocks in a plain buffer, work split evenly over the list; identity against S2; kg on two shapes | host build a day (Apple GPU for identity only); device cell about 2 min in the same probe | kg ≤ 1.15 at keep 0.6 on both shapes at 840 MHz | kg > 1.40 on either | the GPU half of every 12 stack; closes GPU column skipping on this phone if killed |
| E32-4 | FF identity and join count: `down` split by hidden unit on the emulated lane; perplexity ÷ stock on 40 chunks; count joins per layer | host, half a day | ratio within 1.002; 3 joins per layer | ratio > 1.005 | FF (and the base of B1) |
| E32-5 | graded tier screen, only if E31-2 or E32-3 passes: 0032 with a 2-bit tier (keep 0.35 at 4 bits, next 0.30 at the top 2 bits with the mid-point offset), against the rule at keep 0.6 | host, a day | perplexity ≤ the rule's on each subject, both settings | > rule + 1.0 point on any | G |
| E31-4, E31-5 | unchanged: second-column cost on the CPU and on the Adreno | only on the owner's word | a ≤ 1.6; cg ≤ 1.5 | a > 1.85; cg > 1.8 | every W stack |

### 7.2 Try list

| # | lever | label | generic | price (*estimated*, ceiling, 2,150) | memory | build when |
|---|---|---|---|---|---|---|
| 1 | FF: one join per FFN | **numerics change** (float order), expected under 0.2 % | yes | 8.24 / 7.41 / 7.48 → 8.69 / 7.78 / 7.82 | none | with the lane; after E32-4 |
| 2 | C8 copy of the whole body, built at load (or cached like the strip file), with its CPU and GPU row kernels | **numerics change**, declared; off unless switched on | yes: level tables and search from the weights alone | → 9.61 / 8.72 / 8.70; with FF 10.22 / 9.23 / 9.17; at 1,555 about +0.2 to +0.5 only | −0.7 to −0.8 GB against lane (b) | after E32-1 and E32-2 pass |
| 3 | K1g strips (memo-31's item) and the zigzag-form GPU kernel | **bit-identical** to K1 and to S2 for the same mask; the rule is 0032's declared change | yes | rule fully real: → 10.68 / 9.75 / 9.65; as measured 8.51 / 7.67 / 7.72 | strips as in stack (d) | after E31-2 and E32-3 |
| 4 | B1: attention block on both engines by heads | **numerics change** (float order) | yes | with FF: joins × 0.5, → 9.19 / 8.19 / 8.20 on the base | KV on the GPU | after FF runs on the phone |
| 5 | G: 2-bit tier on the rule | **numerics change** | yes, thresholds in the rule's sidecar | × 0.86 on the rule's bytes | none over strips | only after 3 is real and E32-5 passes |
| 6 | width 2 on the lane | **bit-identical output** | yes with a head per subject | W2 + FF 10.22 / 9.73 / 9.74; with 3 real, W4 14.35 / 13.75 / 13.30 | head sidecar | **owner's word**, then E31-4 and E31-5 |

Items 2 and 3 compete for the same budget; build the one whose tests pass, and if both pass, 3 (it leaves the road to 12 open; 2 does not).

## 8. Review of Bonnie's memo-32 file

Her memo file (`bonnie-bottleneck32.md`) did not exist when I finished (checked three times, last at the end). I read her script's output,
`bonnie-bottleneck32-out.txt`, as regenerated at 10:26. So this reviews her numbers, not her text.

1. **Agreed: the term table.** Her section 1 is the base of my ceiling model; I changed nothing in it. Her "no single term reaches 12" is right.
2. **Her bytes-against-tokens table has no arithmetic bound, as far as I can tell from the output.** It treats "fewer bytes or a faster bus"
   as one thing and lets the read time fall to x = 0.43 on Llama-2. By section 1 above, bytes without fewer weights stop paying at
   x = 60.3 ÷ 90.9 = 0.66 at 2,150 and at 0.88 at 1,555 (*estimated*, perfect balance, GPU bound a lower bound). Cells under those values
   can be reached by skipping (fewer weights) and not by coding or fewer bits. If her model does carry the bound, the table's caption should say so.
3. **SF, single-submission joins at 90 us, is her largest lever (+1.6 tok/s on Llama-2, GD → GD + SF) and R86 J measured the opposite**:
   the chain's median join was 443 to 1,288 us against 200 and 232 launched, with a delay nobody has explained. Her best stack without
   draft-type methods (ND 14.05 / 11.23 / 11.71) and its neighbours rest on it. I would list SF as blocked behind that explanation and show
   every ND row without it (ND without SF is not in the output; from the size of her GD → GD + SF step I put it at least 1.5 tok/s lower on Llama-2, *estimated*).
   FF and B1 remove joins without asking the driver for anything; that is why my stacks use them.
4. **N3: her +0.24 and my +1.3 are different levers.** Hers shrinks the GPU's copy only, so the bus-bound CPU half is unchanged. Mine (C8)
   shrinks every row on both engines. Her model has the engine balance mine lacks; I ask her to price the whole-body form in it. I expect
   it between her number and mine.
5. **Width 2 agrees.** Her b + W2 at a 1.65, cg 1.5 on the set is 9.50 / 9.06 / 9.14; mine 9.76 / 9.33 / 9.38. Her finding that the tokens
   per pass needed for 12 are 1.4 to 1.7 even on her best base matches my W rows: width 2 passes 12 only on top of real skipping.
6. **Not checked:** her bands, her memory table, her P values, and anything she wrote after 10:26.

## 9. Next questions (ranked; input to the lead, not a queue)

1. Does K1g (E31-2) or a zigzag-form kernel (E32-3) return 80 % of the skipped bytes on this phone? Every route to 12 runs through it.
2. What does C8 cost in perplexity on Yi (E32-1)? It decides the best below-goal stack.
3. What is the GPU row kernel's true arithmetic bound (a cell with the matrix inside the GPU's cache, or at keep 1.0 on a hot buffer)?
   My ceiling uses 28.86 GB/s as a lower bound; the arithmetic wall of section 1 moves with it.
4. Does the owner want width 2 priced into a build, given that it passes 12 only on top of real skipping?

## 10. Not done, limits

- No perplexity was run. C8's +1.5 to +3 % is a scaling from two other forms' measurements, not a measurement.
- C8's error is with a per-block choice among 10 level tables (0.125 bits per weight more, bytes × 0.806) and a real-valued scale; one table
  per tensor and an fp16 scale would land between U8 and C8. The sampled blocks are every 16th.
- The ceiling model assumes perfect balance, Bonnie's terms, 4.2 core-equivalents, and a GPU bound that is a lower bound. It is not her model
  and has no band. It reproduces her stack (b). Its width-2 row (9.76 / 9.33 / 9.38) is 0.2 to 0.3 above her model's at the same inputs (9.50 / 9.06 / 9.14): a ceiling.
- The rule's byte share (0.644) is applied to the whole body; tensors left dense in the rule's table would lower the saving.
- 30 to 90 s for building C8 on the phone is a guess. The zigzag paper was read through a summarising fetch; its kernels are Metal.
- GRINQH and HIGGS were read to 100,000 characters; MINE and the Shannon-bound paper only as search summaries.
