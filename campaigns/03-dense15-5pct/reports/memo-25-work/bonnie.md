# memo-25 (Bonnie): Z5 at the measured shares, and the build plan after R83 by outcome

- **Date / author:** 2026-12-15, bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-15 (interactive). Ebony has not read
  this. Not committed. No verdict here; the lead decides.
- **Labels:** *device* (phone, quoted), *host* (the owner's Apple M4 Pro; relative only), *estimated* (arithmetic).
  **Every tok/s, ms and byte figure priced here is *estimated*; every probability and every effort figure is judgement.**
  Nothing ran on the phone, nothing was built, no perplexity was run. Triples are Yi / Llama-2 / DeepSeek.
- **Work files here:** `bonnie_z5_25.py` (output `bonnie-z5-25-out.txt`; loads memo-24's `bonnie_price24.py` unchanged;
  asserts memo-24's row 16.22 / 12.26 / 12.70, the lead's reference 16.22 / 12.26 / 12.50 and the lead's kg line 1.40;
  6 s of one core). A first version scanned grids instead of bisecting and was stopped by me after about 3 min of one
  core; no other process was touched.
- **No web source was used.** Nothing here states the current state of a model or of upstream llama.cpp; every runtime
  fact is from the repository at base `620d2225c` (Tom's T41 reading, kit r46's record).

## 1. Answer

1. **Z5 exactly, in my model** (C2 + KS + PD, E6 strip scales, kg 1.15, kc 1.6, F 4.7 µs, token-1 excess 0; nominal
   cells 42 / 35 / 38 % skipped, k and v dense on Llama-2 and DeepSeek):

   | start state | tok/s | margin to 83.33 ms, ms per metric token |
   |---|---|---|
   | cool | 16.19 / 12.32 / 12.55 | 21.57 / 2.15 / 3.63 |
   | **2,150 MHz** | **16.22 / 12.26 / 12.50** | **21.68 / 1.75 / 3.32** |
   | cap (1,555) | 15.43 / 11.71 / 11.98 | 18.51 / −2.09 / −0.11 |

   The lead's interpolated DeepSeek value 12.50 is confirmed to the second decimal.
2. **Without E6 strip scales:** cool 15.53 / 11.93 / 12.17, 2,150 **15.55 / 11.88 / 12.13**, cap 14.80 / 11.35 / 11.64;
   margins at 2,150 19.02 / **−0.85** / 0.89 ms. E6 is worth 2.4 to 2.7 ms per metric token on every subject in every
   state. Llama-2 does not reach 12 without it in any state.
3. **Three things the reference does not show, each larger than Llama-2's 1.75 ms** (sections 3 and 4):
   - **The bus sum.** Z5 assumes 45.2 GB/s. Llama-2 needs 43.7 to 44.0 and DeepSeek 42.4 to 43.0. R83's A2 pass line is
     38 and its predicted centre 43. At 43, Z5 is 15.57 / 11.77 / 12.00; at 38, 14.12 / 10.69 / 10.87.
   - **B4** (the Q6_K head on the lane's GPU side) is inside Z5 and outside R83. With the head on the CPU, Z5 is
     15.15 / 11.94 / 11.50.
   - **PD's own start state.** After a 13.3 s lane prefill Llama-2's decode starts in R76's slow stretch (11.2 to
     14.0 s, *device*, one session), not at 2,150: 12.05 tok/s, margin 0.32 ms.
4. **R83's pass lines do not add up to 12.** With every cell at its pass edge (kg 1.30, k6 1.05, join 10 µs, rate 0.90,
   token-1 excess 50 ms) Z5 is 15.13 / **11.54 / 11.79** at 2,150. The pre-registration says so in its section 7 (joint
   price from the script); the number is given here.
5. **Build plan (section 5):** the first three items are the same in every branch, kills included: **PD knob**, then
   **the column rule on the runtime's CPU path**, then **the lane in the decode graph on the upstream row kernel**. The
   branches differ only after that.

## 2. Z5 at the measured shares

All rows `bonnie-z5-25-out.txt` blocks 1 and 2. States cool | 2,150 | cap.

| row | tok/s | margin, ms per metric token |
|---|---|---|
| Z5, nominal shares, E6 | 16.19 / 12.32 / 12.55 \| 16.22 / 12.26 / 12.50 \| 15.43 / 11.71 / 11.98 | 21.57 / 2.15 / 3.63 \| 21.68 / 1.75 / 3.32 \| 18.51 / −2.09 / −0.11 |
| Z5, nominal shares, no E6 | 15.53 / 11.93 / 12.17 \| 15.55 / 11.88 / 12.13 \| 14.80 / 11.35 / 11.64 | 18.96 / −0.46 / 1.18 \| 19.02 / −0.85 / 0.89 \| 15.78 / −4.74 / −2.59 |
| Z5, realised `-ub 1` shares per input, E6 | 16.19 / 12.32 / 12.52 \| 16.22 / 12.26 / 12.47 \| 15.43 / 11.71 / 11.96 | 21.58 / 2.14 / 3.47 \| 21.69 / 1.74 / 3.16 \| 18.52 / −2.10 / −0.28 |
| Z5, realised shares, no E6 | 15.54 / 11.93 / 12.15 \| 15.55 / 11.88 / 12.11 \| 14.80 / 11.35 / 11.62 | 18.97 / −0.47 / 1.02 \| 19.02 / −0.86 / 0.72 \| 15.79 / −4.75 / −2.75 |
| Z5, E6 on the CPU shard only (approximate) | 15.79 / 12.11 / 12.40 \| 15.77 / 12.04 / 12.31 \| 14.83 / 11.40 / 11.69 | 20.01 / 0.77 / 2.68 \| 19.93 / 0.27 / 2.11 \| 15.92 / −4.38 / −2.20 |

- **Realised shares.** The gate cells skip slightly less than their nominal level on three of four inputs (*host*,
  `-ub 1`, 40 chunks; down / gate‖up / o / qkv): Yi 0.4300 / 0.4142 / 0.4335 / 0.4137, Llama-2 0.3598 / 0.3462 / 0.3471 /
  0.3453, DeepSeek 0.3886 / 0.3720 / 0.3828 / 0.3711. That costs DeepSeek 0.16 ms and the others nothing.
- **E6 on the CPU shard only** is the row the lead's script could not price. It is approximate: the CPU's bytes are
  scaled by 0.945 / 0.950 / 0.948 on every stage, the GPU keeps fp16 scales. It is the price of "A-E6 killed, E6 kept on
  the CPU": Llama-2 keeps 0.27 ms.
- **Terms at 2,150** (nominal, E6), ms per metric token:

  | | graph | of which head / attention / other | last graph ÷ 32 | spread (*device* R81, CPU path, carried over) | metric | margin |
  |---|---|---|---|---|---|---|
  | Yi | 58.39 | 5.1 / 1.9 / 2.7 | 1.82 | 1.44 | 61.66 | 21.68 |
  | Llama-2 | 74.91 | 2.6 / 2.4 / 3.4 | 2.34 | 4.33 | 81.58 | 1.75 |
  | DeepSeek | 74.30 | 8.2 / 1.9 / 3.5 | 2.32 | 3.39 | 80.01 | 3.32 |

  The 32-token decode takes 1.87 / 2.40 / 2.38 s, so it stays in its start state.
- **Kept share that 12 needs on Z5 at 2,150** (k, v dense): Llama-2 0.676, DeepSeek 0.673 with E6 (measured 0.65 and
  0.62, inside); 0.637 / 0.634 without E6 or at kg 1.5 (Llama-2's 0.65 is outside).
- **KS on Yi.** My analytic term credits Yi with 0.69 tok/s for KS. Tom's schedule run (T38a) says Yi loses 2.1 to
  3.5 ms. Yi's row should be read without KS: **C2 + PD + E6 = 15.61 / 15.53 / 14.54** (cool / 2,150 / cap). On Llama-2
  Tom's gain is 3.15 ms against my 3.33, which takes 0.18 ms off the 1.75.

## 3. Pieces taken out, and R83's cells moved (2,150 unless said)

| row | tok/s cool \| 2,150 \| cap | margin at 2,150, ms |
|---|---|---|
| without KS (C2 + PD) | 15.61 / 11.88 / 12.18 \| 15.53 / 11.76 / 12.08 \| 14.54 / 11.06 / 11.43 | 18.96 / −1.69 / 0.52 |
| without PD, token-1 excess × 0.5 | 15.73 / 11.83 / 12.02 \| 15.76 / 11.77 / 11.97 \| 15.01 / 11.26 / 11.50 | 19.88 / −1.60 / −0.18 |
| without PD, token-1 excess × 1.0 (R81's CPU-path value) | 15.30 / 11.38 / 11.53 \| 15.32 / 11.33 / 11.49 \| 14.61 / 10.86 / 11.06 | 18.08 / −4.95 / −3.68 |
| without F, `o` cold | 13.65 / 10.77 / 11.04 \| 13.60 / 10.70 / 10.97 \| 13.04 / 10.28 / 10.58 | 9.80 / −10.12 / −7.79 |
| without F, `o` warm | 14.75 / 11.46 / 11.71 \| 14.74 / 11.39 / 11.65 \| 14.08 / 10.91 / 11.21 | 15.48 / −4.45 / −2.47 |
| **without B4 (head on the CPU)** | 15.22 / 12.01 / 11.60 \| **15.15 / 11.94 / 11.50** \| 13.95 / 11.26 / 10.59 | 17.32 / −0.42 / −3.65 |
| CPU strip kernel at kc 2.1 | 15.98 / 12.16 / 12.43 \| 16.01 / 12.10 / 12.35 \| 14.45 / 10.94 / 11.20 | 20.87 / 0.67 / 2.35 |
| in-kernel threshold test (kg × 1.03) | unchanged | unchanged |
| GPU strip kernel closed: GPU on dense rows, CPU on strips (AS + KS + F + PD) | 13.21 / 11.02 / 11.27 \| 13.09 / 10.88 / 11.12 \| 12.51 / 10.40 / 10.63 | 6.91 / −8.60 / −6.56 |

- **kg has a flat region.** The GPU is bus-bound up to kg 1.23 (arithmetic 30.1 ÷ kg against a 24.5 GB/s bus share).
  Below that nothing moves, which is why kg × 1.03 costs nothing and why F's rate only matters under 0.935.
- **Lines for 12 at 2,150, one cell moved** (block 5): Llama-2 under 12 above kg 1.41, F join 18.0 µs, token-1 excess
  56 ms, kc 2.32; DeepSeek above kg 1.64, join 31.5 µs, excess 106 ms, kc 2.53. Without E6: DeepSeek above kg 1.32 or
  excess 28 ms; Llama-2 at the centre already. These agree with the lead's lines (1.40, 1.63, 58 ms).
- **R83's cells** (block 4), cool | 2,150 | cap:
  - kg 1.30: 16.06 / 12.22 / 12.48 | 16.05 / 12.14 / 12.39 | 15.02 / 11.43 / 11.68. kg 1.50: … | 15.69 / 11.88 / 12.13 | ….
    kg 2.00: … | 14.85 / 11.31 / 11.62 | 12.52 / 9.56 / 9.79.
  - S1 (scale late, × 0.8, a count by eye, not compiled): a measured kg of 1.5 returns to the centre; 2.0 gives
    15.57 / 11.79 / 12.05. With S1 Llama-2 holds 12 up to a measured kg of 1.76 and DeepSeek up to 2.05.
  - F join 10 µs: 16.04 / 12.15 / 12.40. 18 µs: 15.77 / 12.00 / 12.25. Rate 0.90: 16.12 / 12.19 / 12.44. Rate 0.80:
    15.82 / 11.97 / 12.23.
  - Token-1 excess 50 ms: 15.82 / 12.03 / 12.26. 107 ms: 15.38 / 11.77 / 12.00.
  - Clock held at 1,785: 15.89 / 12.02 / 12.28. At 1,555: 15.43 / 11.71 / 11.98.
  - **Every cell at its pass edge:** 15.15 / 11.66 / 11.90 | **15.13 / 11.54 / 11.79** | 13.61 / 10.42 / 10.69 (margins at
    2,150: 17.26 / −3.30 / −1.45 ms). Without E6: 14.65 / 11.29 / 11.53.

## 4. Three findings the lead should weigh before scoring R83

### 4.1 The bus sum binds harder than kg (block 9)

| A2 sum, GB/s of touched bytes | both engines' shares scaled | the CPU's share takes the loss |
|---|---|---|
| 45.2 (the reference) | 16.22 / 12.26 / 12.50 | the same |
| 43.0 (R83's predicted centre) | 15.57 / **11.77** / 12.00 | 15.70 / **11.87** / 12.09 |
| 41.3 (R76's low end, *device*) | 15.07 / 11.41 / 11.63 | 15.30 / 11.57 / 11.78 |
| 38.0 (R83's pass line) | 14.12 / 10.69 / 10.87 | 14.48 / 10.96 / 11.13 |
| **needed for 12 at 2,150** | Llama-2 44.0, DeepSeek 43.0 | Llama-2 43.7, DeepSeek 42.4 |

- The pre-registration's pass text ("kg ≤ 1.30 and sum ≥ 38: Z5 ≥ 16.05 / 12.14 / 12.39") prices the kg part only. Its
  own predicted centre for the sum, 43, puts Llama-2 under 12.
- Caveat on the reading: in my model 45.2 is the sum in the cool state; beside the GPU at 2,150 the CPU's share is
  divided by 1.06, so the model's own A2 reading would be about 44.0 at 2,150 and 45.2 cool. Whether A2's "sum of
  touched bytes" is this quantity is the lead's reading; the kit runs K1 at keep 0.6 on an anonymous arena, which is
  the right kernel.
- No line of the pre-registration changes. This is how I would price the result: the measured sum enters as `S`, with
  the GPU's measured rate as `gbus`.

### 4.2 B4 is a required piece that R83 does not measure

- Z5 = C2 = L1F carries B4: the Q6_K head read at the lane's rate (CPU and GPU together), unrun on the Adreno 660
  (memo-23 section 3.4). It is not in the brief's piece list and not in R83.
- Worth 4.36 / 2.17 / 6.97 ms per metric token. Without it Z5 is 15.15 / 11.94 / 11.50: under 12 on both MHA subjects.
- The model's CPU-head term is memo-18's fit; I did not check whether it includes H1 (patch 0019). If it does not, the
  loss without B4 is smaller than stated.
- It needs its own device cell (a Q6_K kernel's cost on the 660), which can ride in the first served-model round.

### 4.3 PD moves the start state (block 7)

Lane prefill from a cool start through R76's trajectory (slow stretch from 11.2 s, caps at 14.0 / 24.0 / 34.0 s,
*device*, one session), then the decode:

| | prefill, s | decode starts in | tok/s | margin, ms |
|---|---|---|---|---|
| E6: Yi / Llama-2 / DeepSeek | 9.72 / 13.29 / 9.99 | cool, then the slow stretch for the last 5 tokens / slow stretch for 10 tokens, then 2,150 / cool, then the slow stretch for 15 tokens | 16.55 / **12.05** / 12.52 | 22.90 / **0.32** / 3.45 |
| no E6 | 10.19 / 13.78 / 10.35 | the same | 15.62 / 11.70 / 12.04 | 19.31 / −2.13 / 0.25 |

- At 35 % skipped Llama-2's prefill is 13.3 s, not 12.9 s (memo-24's 12.9 s was the 40 % cell on C2b). Its decode then
  spends 10 of 32 tokens in the slow stretch, where the model divides the CPU's bus share by 1.12 instead of 1.06.
- The slow stretch is one R76 session. R83 block C records ms per pass through exactly this window (load phase to
  16.0 s), so it can show whether the stretch exists under lane-shaped load. That is a reading of data R83 already
  collects, not a new line.
- Prefix reuse is allowed in the claim protocol (CAMPAIGN.md). With a reused prefix the decode starts cool:
  16.19 / 12.32 / 12.55.

## 5. Build plan after R83

### 5.1 The pieces (host gates written now; effort in Tom-days, judgement)

Every piece is off unless its environment variable is set, keeps per-chunk perplexity identical to the previous build
with the variable unset at `-ub 1`, `-ub 32` and `-b 512`, and is checked on **two subjects at least** (Llama-2 and
Yi: one MHA, one GQA; DeepSeek added for full-set cells). That common gate is not repeated below.

| # | piece | what Tom builds | host gate beyond the common one | effort | bytes / ms (*estimated*) |
|---|---|---|---|---|---|
| P0 | **PD knob** `VOLLIE_C3_PD` | one line in `llama_context::decode` (T41 section 2.3): ubatch 1 for the prompt, app untouched | knob on: `-b 512` and `-ub 32` per-chunk values equal `-ub 1`'s, 10 chunks | 0.5 | prefill 9.7 / 13.3 / 10.0 s on the lane; removes the batched strip kernel; token-1 term 1.8 / 3.35 / 3.5 ms if the excess goes |
| P1 | **Column rule on the CPU path** (B16's CPU half) | the K1 strip kernel (memo-05) inside ggml's pool (memo-23 T33); threshold table as a sidecar; the re-laid strip shard built once on the phone and cached; E6's index on strip scales (patch 0025's table, strip form) | (a) strip kernel against the stock kernel on masked inputs: per-chunk identical at `-ub 1`; (b) full-set perplexity at 42 / 35 / 38 % reproduces T30 and T42 within rounding and is ≤ stock × 1.045 at both settings; (c) E6 on against off: identical | 3 to 4 | shard: the body once more in strips, about 2.2 GB for the CPU's part on Llama-2 (R83 block C's size); sel 0.3 ms per token |
| P2 | **Lane in the decode graph, row kernel** (LG) | every mat-vec group split by rows between the CPU and the Adreno, launched joins (R76's form), B7's order, GPU on the upstream dense row kernel reading masked inputs, CPU on P1's strips | per-chunk values equal the GPU-row emulation's (patches 0006, 0023) at `-ub 1`; full-set cells ≤ × 1.045 with the rule on (one budget: lane numerics and rule together) | 6 to 8 | GPU buffers about 1.5 GB (R75 x4r); this stage is AS: 13.09 / 10.88 / 11.12 with F and KS, less without |
| P3 | **GPU strip kernel in the lane** (B16's GPU half) | kit r46's `tom_t32_strip.cl` as the lane's GPU kernel, kept list built on the CPU; GPU shard re-laid in strips | 0 differing elements against the scalar reference in the kernel's order (T32's harness); lane per-chunk equal to P2 on masked inputs within fp16 rounding, full-set cells ≤ × 1.045 | 2 to 3 | GPU bytes × 0.645 at keep 0.6 |
| P4 | **F in the runtime** | kit r46's persistent kernel carried over a whole token (4 groups × layers, then the head), SVM flags, watchdog that falls back to launched joins | per-chunk identical to P3's launched form; an injected stall ends in the fallback with identical output; no hang in 1,000 tokens (host shim) | 4 to 6 | join 206 / 34 µs → 4.7 µs; worth +2.41 / +1.44 / +1.43 tok/s against the launched lane (C1 + PD + E6 → C2 + PD + E6) |
| P5 | **KS** | (b) of T38 first: two-part softmax knob in the CPU attention loop; then the `q‖k‖v` group split by function in the lane. Enabled by shape (k‖v share of the group), not by model name; measured on all three | (b): every chunk within 0.02 % of stock, greedy text identical on the prompt set; kill at 0.1 % (memo-24 T38) | 3 | −3.15 / −2.71 ms on Llama-2 / DeepSeek (T38a, with F); Yi +2.1 to +3.5 ms, so off there by the shape rule |
| P6 | **E6 strip scales on the GPU** | kit r46's `tom_r46_e6.cl` in P3's place; index stream in the GPU shard | 0 differing against the plain strip kernel (r46's gate, 12 cases); lane per-chunk identical E6 on against off | 1 | 2.4 to 2.7 ms per metric token with P1's CPU half; GPU strip bytes × 0.946 |
| P7 | **B4**, Q6_K head on the lane | a Q6_K row kernel for the Adreno, head rows split like a body group | logits against the CPU head within fp16 rounding; argmax identical on the prompt set | 2 to 3 | 4.36 / 2.17 / 6.97 ms |
| P8 | **GPU threshold test** inside the strip kernel | T39 (ii) count first, then the kernel variant | count ≤ +5 % over the list form (kill > +15 %); output identical to the list form | 1.5 | 0 at the centre (GPU bus-bound); needed only without F |
| P9 | **S1**, scale-late strip kernel | T39 (i) count first, then the kernel | ≤ 0.90 operations per touched weight against the row kernel (kill > 1.0); declared lane numerics: full-set cells ≤ × 1.045 | 1.5 | kg × 0.8 if the count holds |

Sum for Z5 with B4: P0 to P7, about 22 to 29 Tom-days. P1's gate (b) costs about 1 h per `-b 512` cell and about 3.7 h
per full-set `-ub 1` cell on the laptop (T42's times scaled), so the laptop, not the code, sets its calendar time.

### 5.2 Common trunk (every branch, kills included)

**P0, then P1, then P2.** None of them depends on an R83 number:

- P0 is needed by every stack that carries the rule (it is what removes the batched strip kernel), also when block C's
  token-1 cell kills its speed term.
- P1 is the CPU half of every stack below, including the A-kill fallback (AS) and the B-kill stack.
- P2 uses only kernels that already ran on the phone (R74 to R76) and is the carrier of everything else.

After P1 the rule exists in the real runtime and its gate cells are re-measured there. Until then the shares 42 / 35 /
38 % rest on `tools/c3_colskip.py`.

### 5.3 Branches

Outcome names follow the pre-registration's lines. "Ends the line" means: no priced stack reaches 12 on the subject
named; work then continues to a below-goal result (owner decision 1(a), 2026-12-10).

| R83 outcome | next pieces after the trunk, in order | priced result at 2,150 | first served-model device round (candidate; needs the owner's exception and a pre-registration) |
|---|---|---|---|
| **A pass** (kg ≤ 1.30, sum ≥ 38) | P3 as written. No S1, no P8 if F passes. **But re-price at the measured sum first:** below 43.7 to 44.0 the line ends on Llama-2, below 42.4 to 43.0 on DeepSeek, whatever kg is | 16.05 to 16.22 / 12.14 to 12.26 / 12.39 to 12.50 at sum 45.2 | D9, below |
| **A between** (1.30 < kg ≤ 2.0) | T39 (i) on the host (0.5 day) before P3; if it passes, P9 replaces P3's kernel. The S1 kernel's kg is measured as an in-run arm of D9 (strip against S1), not by a second model-free probe | plain: Llama-2 under 12 above 1.41, DeepSeek above 1.64. With S1 at × 0.8: up to 1.76 / 2.05 | D9 with a kernel arm |
| **A kill by kg** (> 2.0) | T39 (i), P9. If S1 fails its count: P3 is dropped and the lane stays on P2 (AS) | S1 at kg 2.0: 15.57 / **11.79** / 12.05. AS: 13.09 / 10.88 / 11.12. **Ends the line on Llama-2**; DeepSeek keeps 0.3 ms only if S1's × 0.8 is real | D9 on AS or S1, as a below-goal round |
| **A kill by sum** (< 38) | none: no kernel piece changes the bus. Trunk, then P4 and P5 for the below-goal result | at 38: 14.12 to 14.48 / 10.69 to 10.96 / 10.87 to 11.13. **Ends the line on Llama-2 and DeepSeek** | below-goal round |
| **B pass** (join ≤ 10 µs, rate ≥ 0.90) | P3, **P4**, P5, P6, P7. P8 is not built | join 10 µs: 16.04 / 12.15 / 12.40; rate 0.90: 16.12 / 12.19 / 12.44 | D9 with F |
| **B between** | as B pass; re-price. Llama-2 under 12 above 18.0 µs or under a rate of about 0.82 (at kg 1.15); DeepSeek above 31.5 µs | 18 µs: 15.77 / 12.00 / 12.25 | D9 with F |
| **B kill** (join > 18 µs or rate < 0.80) | P4 is not built. P3, P5, **P8** (needed without F), P6, P7 | `o` cold 13.60 / 10.70 / 10.97; `o` warm 14.74 / 11.39 / 11.65. **Ends the line on Llama-2 and DeepSeek.** A join between 18 and 31.5 µs at full rate ends it on Llama-2 only | D9 without F; it also answers D10 (share of cold `o` launches under KS) |
| **B void** (watchdog) | trunk and P3 first; F stays unmeasured (P 0.25). The fixed F cell rides as a model-free block in D9's kit before P4 is built | as B kill until F is measured | D9 without F, with the F cell beside it |
| **C token-1 pass** (≤ 50 ms, ≤ 1,000 faults) | P0 is the prefill form. `VOLLIE_KV_LOCK` stays unset (R81) | 50 ms: 15.82 / 12.03 / 12.26 | D9 scores the real token 1, PD on against off |
| **C token-1 between** | P0; re-price. Llama-2 under 12 above 56 ms, DeepSeek above 106 ms | – | the same |
| **C token-1 kill** (> 107 ms or > 5,000 faults) | P0 is still built (one kernel path for the rule); its speed term is dropped | × 0.5: 15.76 / **11.77 / 11.97**. **Ends the line on Llama-2 and DeepSeek** on the proxy's evidence; the model's own token 1 is D9's to measure | D9, PD on against off, decides |
| arm W also ≤ 50 ms | PD is not needed for token 1. Ebony's variant (dense batched prefill, rule off above batch 1; owner's reading of 2026-12-15) becomes the shorter prefill: about 7 to 10 s against 9.7 to 13.3 s | the decode starts earlier on the heat curve (section 4.3) | – |
| **C clock pass** (no step below 2,150 in ≥ 8 of 10) | nothing | the 2,150 column; check block C's per-pass ms in 11.2 to 14.0 s against section 4.3 | – |
| **C clock kill** (≤ 1,555 in ≥ 3 of 10) | nothing priced restores the clock after a 13 s lane prefill. What remains inside the rules: a reused prefix (allowed in the claim protocol) and the shorter prefill above | at 1,555: 15.43 / **11.71 / 11.98**. **Ends the line on Llama-2 and DeepSeek for a decode that follows its own prefill**; from a reused prefix 16.19 / 12.32 / 12.55 | D9 from a reused prefix and from a fresh prompt, both reported |

### 5.4 The first served-model round (D9), in every branch that reaches it

- **When:** after P3 at the earliest; in the B-pass and B-between branches after P4, so that one round carries the
  arms that attribute each lever. Every lever is an environment knob, so the arms are ABBA inside one session (kit
  r16's protocol, r45's gate and per-block save).
- **Subjects:** all three, same session (COMMON_RULES: every lever on at least two models, reported per model).
- **Arms** (each from a passed gate, the prompt's prefill included): today's CPU path (the control, R81's state);
  the launched lane with the rule and PD (P0 to P3); the same with F; the same with KS; PD off on the fullest arm
  (token 1 and major faults); the head on the CPU against B4 when P7 exists.
- **What it measures:** median tok/s per arm and subject; ms per pass; token-1 excess and major faults at token 1;
  spread per token (the 4.33 ms carried over from the CPU path); clocks per second; kg and kc as they come out in the
  graph.
- **Rough pass lines** (the lead writes the real ones; each is the re-priced estimate at R83's measured cells, not at
  my centre):

  | arm | my centre at 2,150, tok/s | rough line |
  |---|---|---|
  | launched lane + rule + PD, fp16 scales | 12.67 / 10.05 / 10.38 | within −8 % of the re-priced value on each subject: the model holds |
  | + E6 | 13.12 / 10.32 / 10.65 | the same |
  | + E6 + KS, no F | 13.60 to 14.74 / 10.70 to 11.39 / 10.97 to 11.65 (`o` cold to warm) | inside the bracket |
  | + F (C2 + PD + E6) | 15.53 / 11.76 / 12.08 | within −5 % |
  | Z5 without B4 | 15.15 / 11.94 / 11.50 | within −5 % |
  | Z5 | 16.22 / 12.26 / 12.50 (Llama-2 12.05 after its own prefill) | **median ≥ 12.0 on Llama-2 and DeepSeek and Yi in this session** is the go line for a claim round (10 plain runs per subject, the campaign's claim rule) |

- D9 is a probe-class round with a model, not a claim. A claim round follows only if the Z5 arm reaches 12 on all
  three there.

### 5.5 Where the line ends, in one place

| condition (one cell, the others at the reference) | subject it ends on |
|---|---|
| A2 sum under 43.7 to 44.0 / 42.4 to 43.0 GB/s | Llama-2 / DeepSeek |
| kg above 1.41 / 1.64 (1.76 / 2.05 with S1 if its count holds) | Llama-2 / DeepSeek |
| F join above 18.0 / 31.5 µs, or no F | Llama-2 / DeepSeek |
| token-1 excess above 56 / 106 ms | Llama-2 / DeepSeek |
| E6 scales missing on both engines / on the GPU only | Llama-2 (−0.85 ms) / nobody, Llama-2 keeps 0.27 ms |
| B4 missing | Llama-2 (−0.42 ms) and DeepSeek (−3.65 ms) |
| clock at 1,555 at the first token | Llama-2 (−2.09 ms), DeepSeek (−0.11 ms) |
| Llama-2 decoding after its own 13.3 s lane prefill | margin 0.32 ms, not yet under |
| every R83 cell at its pass edge | Llama-2 (−3.30 ms) and DeepSeek (−1.45 ms) |

At 2,150 Yi stays above 12 in every row of this memo (lowest: 13.09 with a dense GPU, 12.67 on the bare launched lane,
12.01 with the head on the CPU as well). At the cap the bare launched lane is 11.99 and 11.08 without B4.

## 6. What generalised and what did not

- Generalised (all three): E6's worth (2.4 to 2.7 ms); the flat kg region; the trunk P0 to P2; the bus sum's slope.
- Did not: KS (off on Yi by shape); B4 (three times larger on DeepSeek than on Llama-2); the PD start state (only Llama-2's
  prefill reaches the slow stretch); the realised-share correction (DeepSeek only).

## 7. Next questions (input to the lead, not a queue)

1. What does A2 read, and is it the model's `S`? It decides more than kg does.
2. Does block C's per-pass time rise between 11.2 and 14.0 s? If yes, Llama-2's margin after its own prefill is 0.3 ms.
3. B4: who prices a Q6_K kernel on the 660 before D9? No host count exists (T32 covered Q4_0 only).
4. Does the model's CPU-head term include H1? It changes the "without B4" row.
5. For Ebony: review section 4.1's reading of A2 and the shape rule that switches KS off on Yi.

**Not done:** no device run, no build, no perplexity, no web search. Every price is the memo-19 to memo-24 model with
its constants; KS is the analytic `attn_lane` term, not Tom's schedule. The bus-sum rows scale `S` and `gbus` by hand in
two ways and bracket, they do not model why a sum would be low. "E6 on the CPU only" and the AS row scale the CPU's
bytes on every stage, dense k and v included (slightly optimistic). S1's × 0.8 is a count by eye. The PD start-state
rows use one R76 session's trajectory. Effort figures are judgement, not measured. Ebony has not reviewed this.
