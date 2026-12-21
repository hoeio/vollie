# memo-26 (Bonnie): B4 priced, the Q6_K head on the lane's GPU side

- **Date / author:** 2026-12-21, bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-21. Ebony has not read this. Not
  committed. No verdict here; the lead decides.
- **Labels:** *device* (phone, quoted), *host* (quoted), *source* (read in `lab/llama.cpp-base` at `620d2225c`,
  2026-10-15), *estimated* (arithmetic). **Every tok/s, ms, GB/s and byte figure priced here is *estimated*; effort
  and probabilities are judgement.** Nothing ran on the phone, no model file was loaded, nothing was built or compiled,
  no perplexity was run. Triples are Yi / Llama-2 / DeepSeek.
- **Work files here:** `bonnie_b4_26.py` (output `bonnie-b4-26-out.txt`; loads memo-25's `bonnie_z5_25.py` unchanged;
  asserts memo-25's 16.22 / 12.26 / 12.50 and its "without B4" row 15.15 / 11.94 / 11.50; pure arithmetic, about 1 min
  of one core, tens of MB).
- **The operation count in section 2 is by hand from the source, not from LLVM IR** as T32 was. The hand method gives
  6.75 arithmetic operations per weight on the Q4_0 row kernel against T32's 6.91 (*host*), so it is calibrated to
  about 2 % on that kernel; on Q6_K it is unchecked.

## 1. Answer

1. **Open question 4: the model's CPU-head term does not include H1.** It is memo-18's fit to R81's base arm
   (`h1 0`): 11.9 / 5.9 / 19.0 ms at 1,555 (*device*). H1 (patch 0019) is bit-identical and measured 0.731 of that
   (*device*, R81), but it was not adopted (the set closed on K1's stall; R82 is paused). With H1 the "without B4"
   row is 15.27 to 15.68 / 11.98 to 12.10 / **11.61 to 11.99**: DeepSeek stays under 12, so **H1 does not replace B4**.
2. **Upstream has the kernel.** At our base the OpenCL backend carries Q6_K decode gemv kernels in four forms
   (*source*); the 660 would take the plain two-row kernel for Llama-2 (vocab 32,000 is under upstream's 32,768
   gate) and the four-row `o4_global` kernel for Yi and DeepSeek. None was run on the Adreno 660.
3. **Per byte, Q6_K costs the GPU about what Q4_0 costs:** 1.02 to 1.15 times the operations per byte (1.5 to 1.6
   times per weight, but a Q6_K weight is 1.46 times the bytes). Arithmetic rate 26 to 29.5 GB/s against a bus share
   of 24.5: **bandwidth-bound in the lane, ALU-bound alone, with 7 to 20 % headroom** (Q4_0 has 23 %).
4. **Z5 at 2,150** (memo-25's cells; Llama-2 at 40 % in brackets):

   | head | tok/s | margin, ms per metric token |
   |---|---|---|
   | on the CPU, stock dot (no B4) | 15.15 / 11.94 [12.43] / 11.50 | 17.32 / −0.42 [2.90] / −3.65 |
   | on the CPU + H1 | 15.27 to 15.68 / 11.98 to 12.10 [12.47] / 11.61 to 11.99 | 17.9 to 19.6 / −0.15 to 0.68 / −2.78 to −0.09 |
   | B4, floor case 8.6 GB/s | 15.85 / 12.15 [12.66] / 12.15 | 20.23 / 1.01 [4.33] / 1.02 |
   | **B4 low, 15 GB/s** | 16.13 / 12.23 [12.75] / 12.41 | 21.32 / 1.55 [4.88] / 2.76 |
   | **B4 centre, 27.4 (24.5 in the lane)** | 16.22 / 12.25 [12.78] / 12.50 | 21.67 / 1.73 [5.06] / 3.33 |
   | **B4 high, 30.1 (24.5 in the lane)** | the same | the same |

   Centre and high are equal because the GPU is bus-bound from 24.5 GB/s up. Memo-25's Z5 row stands.
5. **Break-even.** B4 beats the CPU head from about 1.2 GB/s with F and 1.5 to 2.4 GB/s with a launched cold join.
   **DeepSeek needs 5.7 GB/s for 12.0**; Llama-2 needs 1.0 at 35 % and nothing at 40 %; Yi needs nothing.
6. **Worth a build: yes, for DeepSeek, and it is cheaper than P7's 2 to 3 days suggests** because the kernels and
   the layout converters are upstream. But the phone has never run them, so **a model-free Q6_K cell should run
   before P7 is built** (section 5).

## 2. Head bytes and the CPU head term (questions 1 and open question 4)

| | Yi | Llama-2 | DeepSeek | label |
|---|---|---|---|---|
| vocab × hidden | 64,000 × 4,096 | 32,000 × 4,096 | 102,400 × 4,096 | shapes |
| Q6_K bytes (6.5625 bit per weight: 210 B per 256) | 215.0 MB | 107.5 MB | 344.1 MB | *estimated*; equals the model's `BH` |
| CPU head at 1,555, stock dot | 11.90 ms | 5.90 ms | 19.00 ms | *device*, R81 base arm, `h1 0` |
| the same with H1 | 8.64 ms | 4.35 ms | 13.98 ms | *device*, R81 m17 arm (0.726 / 0.731 / 0.734) |
| CPU head at 2,150, stock dot (the model's term) | 9.35 ms | 4.68 ms | 14.96 ms | *estimated* |
| CPU head at 2,150 with H1 | 7.19 to 8.83 ms | 3.61 to 4.42 ms | 11.51 to 14.12 ms | *estimated*, bracket below |
| bus floor at 29.9 GB/s | 7.19 ms | 3.61 ms | 11.51 ms | *estimated* |
| CPU Q6_K arithmetic at 1,555 (memo-18's `KH`) | 22.4 GB/s | 22.8 GB/s | 22.5 GB/s | *estimated* from *device* |

- **The term is the stock dot.** `TH = (11.9, 5.9, 19.0)` in `memo-18-work/bonnie_price18.py` is R81's base arm, and
  every later script calls the head with `head_x = 1.0`. So memo-25's "without B4" row has no H1 in it.
- **H1's bracket at 2,150.** Upper end: H1's 0.757 operation ratio (*host*, memo-17 T2) put inside the model's
  coupling, which gives 0.94 of the stock head because the head is close to bus-bound at this clock. Lower end: R81's
  0.731 applied flat, floored at the bus term. At 1,555 the coupling form predicts 0.80 against the measured 0.73, so
  the truth is nearer the lower end than the form says; it cannot go under the floor.
- **H1 is not adopted.** Using it needs a new pre-registration (R82's subject, paused by the owner on 2026-12-08).
  Inside B4 it is worth 0.01 tok/s (the CPU's rows are bus-bound there), so it is an alternative to B4, not an addition.

## 3. A Q6_K row gemv on the Adreno 660 (question 2)

### 3.1 What upstream has (*source*, `lab/llama.cpp-base` at `620d2225c`, 2026-10-15; origin `ggml-org/llama.cpp`)

| kernel file | form | upstream's routing at ne1 = 1 |
|---|---|---|
| `gemv_noshuffle_q6_k_f32.cl` | two rows per work item, weights from `image1d_buffer` | default for ne01 < 32,768: **Llama-2's head** |
| `gemv_noshuffle_q6_k_f32_o4.cl` (`o4`, `o4_global`) | four rows per work item, one activation fetch per four rows, scale product hoisted; `_global` reads weights from a global buffer | default on for ne01 ≥ 32,768 and ne01 % 4 = 0: **Yi's and DeepSeek's heads** |
| `gemv_noshuffle_q6_k_f32_tiled.cl` | canonical 6-bit layout, 64-row tiles, private arrays of 48 words | default on only for X2E and A8X; the source says A7X "regresses hard"; not for the 660 |
| `mul_mv_q6_k_f32_flat.cl` | flat | opt-in for large M; has old-compiler workarounds |

- All three vocabularies are multiples of 128, so none hits upstream's alignment escapes (#25464).
- GPU bytes are the file's bytes: `ql` 4 bit, `qh` 2 bit, scales 8 bit per 16, `d` 16 bit per 256 = 6.5625 bit.
- Upstream's own note on the head: "the texture cache caps the streaming lm_head read bandwidth" on image buffers,
  which is why `o4_global` exists. That was measured on A8X and X2E. On the 660 the Q4_0 image kernel reached
  28.76 GB/s (*device*, R83), so the note may not apply; it is one reason for the low end.
- Web check (2026-12-21): the Q6_K Adreno kernels came with PR #20089; large-head routing #26427; the head and decode
  gemv work #26477 (search summary, PR pages not read). `docs/backend/OPENCL.md` at master lists Q6_K as supported and
  says A6x GPUs in phones are "likely not supported due to the outdated driver and compiler"; the verified list starts
  at Adreno 750. This project's R74 to R76 and R83 ran upstream's Q4_0 kernels on the 660 (*device*), so the backend
  works there; the Q6_K kernels are untested on this driver.

### 3.2 Operations per weight and per byte (T32's classes; Q4_0 from T32, *host*; Q6_K by hand, *estimated*)

| | Q4_0 row (T32) | Q6_K two-row | Q6_K `o4_global` |
|---|---|---|---|
| arithmetic per weight | 6.99 | about 11.7 | about 10.6 |
| memory + broadcast + address + control per weight | 0.77 | about 0.9 | about 0.9 |
| **all per weight** | **7.76** | **about 12.6** | **about 11.5** |
| weights per byte | 1.778 | 1.219 | 1.219 |
| **all per byte** | **13.8** | **about 15.4** | **about 14.0** |
| per byte against Q4_0 (arithmetic only / all) | 1 | 1.15 / 1.11 | 1.04 / 1.02 |

- Q6_K's extra work per weight against Q4_0: a second mask, a second shift, an `or`, a second widening (the 2-bit
  plane) and, in the two-row kernel, a second scale multiply (`* scale_s * scale_d`, not hoisted under
  `-cl-mad-enable` alone). `o4` hoists the product once per block. The offset is a float subtract instead of an
  integer one. No `fma()`; all `+=` under `-cl-mad-enable`, as in the Q4_0 row kernel (Tom's R83 finding does not
  touch these kernels).
- Loads per byte are the same within 10 % (16 weight reads + 2 scale reads per 52.5 B against 8 + 1 per 36 B).

### 3.3 The rate

- **Anchor (*device*):** Q4_0 row kernel alone 881 µs on 11008 × 4096, 28.76 GB/s, 19.6 ps per weight (R83); cold
  17.5 to 18.3 GB/s (R74); the model's constants are arithmetic 30.1 GB/s at 840 MHz and a bus share of 24.5 beside
  the CPU.
- **Centre:** arithmetic 30.1 ÷ 1.10 = **27.4 GB/s** of Q6_K bytes (26.2 on Llama-2's two-row route, 29.5 on `o4`).
  In the lane the GPU runs at min(24.5, arithmetic) = **24.5 GB/s: bus-bound**, as the Q4_0 body is, with less room
  (flat up to 1.23 times Q4_0's cost per byte; the count says 1.02 to 1.15). Alone on the GPU it is ALU-bound.
- **High:** 30.1 (per byte equal to Q4_0). Same 24.5 in the lane.
- **Low: 15 GB/s.** Not from the count. Reasons a count cannot see: more live registers (two 4-word weight sets and
  two scale sets per work item; four in `o4`); an untested compiler path on this driver; the image-read note above;
  upstream's "gemv_noshuffle perf drops for large M" note for the two-row kernel (Llama-2's GPU part is about 62 MB,
  2.6 times the largest matrix R83 timed). 15 is also Ebony's memo-19 kill line.
- **Floor case: 8.6 GB/s**, the rate upstream's `_mc3` kernel reached on this phone against 28.5 for the plain one
  (*device*, R75). It is what a register spill looked like here once.
- Not priced: the GPU's extra duty (5 to 8 ms more work per token) on the heat curve; the head's first launch after
  a prefill.

## 4. Z5 with B4 (question 3)

The head is priced as one lane stage: rows split at the best static share, the GPU at min(24.5, Ag6), the CPU at its
own Q6_K arithmetic (22.4 to 22.8 GB/s at 1,555, scaled by clock) coupled to the bus the GPU leaves, joins from the
stack (F: 4.7 µs). Memo-25 priced the head at the body's Q4_0 rates; the new form gives the same number at the
centre (5.13 / 2.59 / 8.19 ms against 5.1 / 2.6 / 8.2).

**Head ms per pass at 2,150, by GPU arithmetic:**

| Ag6, GB/s | head ms | GPU share of rows | GPU + CPU, GB/s |
|---|---|---|---|
| none (CPU, stock dot) | 9.35 / 4.68 / 14.96 | 0 | 23.0 |
| 5 | 7.34 / 3.70 / 11.73 | 0.17 | 5.0 + 24.5 |
| 10 | 6.27 / 3.16 / 10.01 | 0.29 | 10.0 + 24.5 |
| 15 (low) | 5.48 / 2.77 / 8.75 | 0.38 | 15.0 + 24.5 |
| 20 | 5.28 / 2.66 / 8.42 | 0.48 | 20.0 + 21.1 |
| ≥ 24.5 (centre, high) | 5.13 / 2.59 / 8.19 | 0.58 | 24.5 + 17.7 |

Above 15 GB/s the bus sum, not the kernel, sets the head: from 15 to 24.5 the head gains 0.35 / 0.18 / 0.56 ms only.

**Z5, tok/s (margin to 83.33 ms in ms per metric token):**

| row | cool | 2,150 | cap |
|---|---|---|---|
| head on the CPU (memo-25's row) | 15.22 / 12.01 / 11.60 | 15.15 / 11.94 / 11.50 (17.32 / −0.42 / −3.65) | 13.95 / 11.26 / 10.59 |
| head on the CPU + H1 (coupling form) | 15.31 / 12.05 / 11.71 | 15.27 / 11.98 / 11.61 (17.86 / −0.15 / −2.78) | 14.44 / 11.41 / 11.04 |
| head on the CPU + H1 (R81 ratio, floored) | – | 15.68 / 12.10 / 11.99 (19.55 / 0.68 / −0.09) | – |
| B4 floor case 8.6 | – | 15.85 / 12.15 / 12.15 (20.23 / 1.01 / 1.02) | – |
| B4 low 15 | 16.10 / 12.29 / 12.47 | 16.13 / 12.23 / 12.41 (21.32 / 1.55 / 2.76) | 15.19 / 11.64 / 11.75 |
| B4 centre 27.4 = high 30.1 | 16.19 / 12.31 / 12.55 | 16.22 / 12.25 / 12.50 (21.67 / 1.73 / 3.33) | 15.44 / 11.71 / 11.99 |
| Llama-2 at 40 % (T-B): CPU head / B4 low / B4 centre | – | 12.43 / 12.75 / 12.78 (2.90 / 4.88 / 5.06) | – |
| launched lane without F: CPU head / B4 centre, head launch cold | – | 12.84 / 10.46 / 10.19 → 13.56 / 10.67 / 10.95 | – |

- Llama-2 at 40 % in my script is 12.78, the lead's slope value.
- **B4's worth at the centre: 4.35 / 2.15 / 6.98 ms per metric token, +1.07 / +0.31 (0.35 at 40 %) / +1.00 tok/s.**
- **Bytes:** the GPU's head rows are a second copy in GPU buffers, 0.58 of the head: about 125 / 62 / 200 MB
  (0.38 at the low rate: 82 / 41 / 131 MB), on top of the body's about 1.5 GB (R75 x4r). One conversion at load.

**Break-even GPU arithmetic rate at 2,150 (GB/s at 840 MHz):**

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| B4 equals the CPU head, F joins | 1.2 | 1.3 | 1.2 |
| the same, launched cold join (0.37 ms) | 1.7 | 2.4 | 1.5 |
| B4 equals the CPU head + H1 (coupling form / at the bus floor) | 2.6 / 8.1 | 2.6 / 8.1 | 2.4 / 8.1 |
| **needed for 12.0** (the other cells at the reference) | none: 12 without B4 | 1.0 at 35 %; none at 40 % | **5.7** |

- The break-even rows use one coupling constant (0.32) on both sides. The model couples the lane's CPU at 0.17 and
  the CPU-alone head at 0.32 (memo-19 against memo-18); with the two as they are, 0.3 to 0.6 ms of B4's worth comes
  from that difference and the break-even falls to near zero. With 0.32 on both, the centre head is 5.30 / 2.68 /
  8.46 ms instead of 5.13 / 2.59 / 8.19.
- So B4 stops helping only under about 1 to 2.5 GB/s, a twelfth of the centre. What it can lose is DeepSeek's 12, and
  that needs the kernel to run under 5.7 GB/s, below the floor case this phone has shown (8.6).
- B4 does not widen the thin margins elsewhere: at the centre it restores memo-25's row and no more. DeepSeek's
  margin with B4 (3.33 ms) still falls to the bus sum (under 12 below 42.4 to 43.0 GB/s, memo-25 section 4.1).

## 5. Is it worth a build, and where (question 4)

- **Worth:** yes. It is required for DeepSeek in every row (11.50 without, 11.61 to 11.99 with H1), and all three
  subjects must pass. Per Tom-day it is among the largest remaining items on DeepSeek: about 7 ms for 2 to 3 days.
  On Llama-2 at 40 % it is a cushion (2.2 ms), not a requirement. On Yi it is surplus.
- **Effort:** the row in memo-25 (2 to 3 days) assumed a kernel to write. The kernels and both layout converters are
  in the tree at the base, so P7 is the head as one more lane group plus the row split of the converted buffers:
  2 days is my judgement, 3 if the two-row and `o4` kernels both need the lane's row-range arguments.
- **Where:**
  1. **First a model-free device cell, before any P7 work** (about 0.5 to 1 Tom-day, in the next probe kit after R84;
     R84 is pre-registered and built, so not there): upstream's two-row and `o4_global` Q6_K gemv, unchanged, on
     synthetic 32,000 / 64,000 / 102,400 × 4,096 Q6_K at the GPU's row share, alone and beside four CPU threads
     reading the rest, element identity against the CPU dot, under R84's 16 ms per-launch cap (the largest GPU part,
     200 MB at 24.5 GB/s, is about 8 ms; at 15 GB/s the share falls to 0.38 and it is about 9 ms). This is memo-19's
     D2 cell, never run.
  2. **P7 stays where memo-25 put it:** after P2 (it is a stage of the lane in the graph) and before the first
     served-model round, so that round carries the arm "head on the CPU against B4".
- **Lines the lead may want (not mine to set):** DeepSeek's 12 needs 5.7 GB/s; 15 GB/s keeps every subject within
  0.1 tok/s of the centre; identity is the hard gate (an untested compiler path).
- **If the cell fails** (under 5.7 GB/s or wrong values): the remaining head levers are H1 on the CPU head
  (DeepSeek 11.61 to 11.99) and nothing else priced; HR and the head column rule are closed.

## 6. What generalised and what did not

- Generalised: the head's rate in GB/s is the same on all three (one shape family, 4,096 columns); B4 is bus-bound
  on all three from 24.5 GB/s; H1's 0.73 (*device*, all three).
- Did not: who needs B4 (DeepSeek only; Llama-2 only at 35 %); the upstream route (Llama-2 gets the two-row kernel,
  the other two `o4_global`, by vocabulary size), so the device cell must time both kernels.

## 7. Next questions (input to the lead, not a queue)

1. Does upstream's Q6_K gemv compile, give identical values and reach 15 GB/s on the 660's driver? (The device cell
   above; it decides P7.)
2. Should H1 go back into a pre-registration as the head's fallback? It is built, bit-identical, 0.73 on the phone,
   and worth 0.1 to 0.5 tok/s on DeepSeek without B4.
3. Which coupling constant is right for the CPU beside the GPU, 0.17 or 0.32? It moves B4 by 0.2 to 0.3 ms and every
   lane stage with it; R84's A2 cell can say.
4. Does the head's GPU share (0.58 of the rows, 5 to 8 ms of GPU work per token) move the heat curve? Not priced.
5. For Ebony: review the hand count in section 3.2 (an IR count as T32 did would settle it; it needs a compile, so
   it was not done under today's memory rule) and the low end's reasons.

**Not done:** no device run, no build, no compile, no perplexity, no model file loaded. The Q6_K operation count is by
hand. The low and floor rates are judgement from this phone's history, not from the count. PR pages were not read
(search summaries only). The head stage uses the model's bus sum 45.2 and bus share 24.5 as given; R84 has not
reported. Ebony has not reviewed this.

## Sources

- `lab/llama.cpp-base` at `620d2225c` (2026-10-15): `ggml/src/ggml-opencl/kernels/gemv_noshuffle_q6_k_f32*.cl`,
  `gemv_noshuffle_q4_0_f32.cl`, `ggml-opencl.cpp` (routing near lines 8781 to 9010 and 22628 to 22660).
- https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md (read 2026-12-21)
- https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9933 and
  https://newreleases.io/project/github/ggml-org/llama.cpp/release/b10791 (release notes naming #20089, #26427,
  #25464, #26477; search summary, 2026-12-21)
- Repository: `reports/R74-result.md`, `R75-result.md`, `R81-result.md`, `R83-result.md`,
  `memo-23-work/tom-t32-count-out.txt`, `memo-25-work/tom-r83-strip-defect.md`, `memo-17-work/tom-host-tests.md`,
  `memo-18-work/bonnie_price18.py`, `memo-25-work/bonnie.md`.
