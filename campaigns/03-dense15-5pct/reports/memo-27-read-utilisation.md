*Note 2026-12-22 (lead, on filing): this is an outside draft, written in a cloud session that is not one of the team's pinned
agents, and handed in by the owner as "memo 26". It is filed as **memo-27** because memo-26 is Bonnie's B4 memo
(`memo-26-work/`). The text below is unchanged except for this note. Before use:*
- *The code it names (`kern.c`, `test.c`, `ports.py`, `fit.py`, `dev_parse.py`) is not in the repository or on any remote
  branch, so its *host* checks cannot be re-run. Tom writes b1s again (`memo-27-work/`).*
- *The magic-bias convert is not new: memo-08 (`memo-08-work/tom-k1.md`, `k1m` / `k1m4`) built it for the K1 column kernel;
  on the M4 it gave no gain over K1 (*host*). The new parts are the plain-row form on top of 0017's bias table and the
  four-scale gather.*
- *The port model overrated no-sub (0.75 against 0.84 to 0.87 *device*), so the b1s/b2 bands are likely optimistic.*
- *The 95 % / 98 % utilisation targets are a diagnostic, not campaign 3's goal (12 tok/s on all three subjects).*

# Memo 26 (draft): read-bandwidth utilisation of the plain Q4_0 mat-vec

- **Date / author:** 2026-12-21/22, a cloud session (`claude-mythos-5-2`), on the owner's request of 2026-12-21: make the decode
  mat-vec on the served (plain, mapped) Q4_0 file use at least 95 % of the read rate the CPU shows in a pure read benchmark in the
  same phone state. Base read: repository at `0fa6199`.
- **Labels:** *device* = from the repository's phone JSONs (re-parsed here with `dev_parse.py`); *estimated* = arithmetic or a port
  model; *host* = this session's x86 VM (correctness under `qemu-aarch64` only, no speed). **Nothing here was run on the phone.**
- **Verdict up front:** two new kernels are written and checked for numerics. The model fitted to R80's device rows predicts
  utilisation 0.87 / 0.89 (b1s / b2) at the 1,555 MHz cap (from 0.77 now), 0.91 / 0.93 at 1,881, 0.94 / 0.95 at 2,150 and
  0.96 / 0.97 uncapped; R69's cold q4x4 cell reads more kindly (about 0.94 to 0.96 at the cap). **The 95 % goal is not shown: it
  is predicted met uncapped, and at the 1,555 cap it lies inside the uncertainty (0.87 to 0.96).** Only a phone probe decides.

## 1. Where the 25 % goes (device rows, re-read)

FFN ops (gate + up + down, bytes ÷ time, X1 + 3 A78, tokens 2 to 32, medians; `vollie-research-r44`, *device*):

| kernel | A78/X1 MHz | Yi | Llama-2 | DeepSeek | ÷ R (29.9) |
|---|---|---|---|---|---|
| stock plain | 1,555/1,555 | 19.83 | 19.69 | 19.70 | 0.66 |
| stock plain | 1,881/1,785 | 23.16 | – | 23.00 | 0.77 |
| no-sub | 1,555/1,555 | 23.22 | 23.11 | 22.96 | 0.77 |
| no-sub | 1,881/1,785 | 26.33 | – | 24.01 (31 tokens) | 0.88 / 0.80 |

Stock at 1,881 equals no-sub at 1,555, and both scale almost with the clock: the mat-vec is **compute-bound**, not badly scheduled.
Barrier wait is 1 to 2 % of the op time (same rows). So the lever is arithmetic per byte; scheduling is worth at most 1 to 2 points.

## 2. Why the plain kernels are slow on the A78 (source: Arm's optimisation guides, fetched 2026-12-21)

The A78 has two vector pipes. **SCVTF.4S and FCVTL run only on V0, one per two cycles; scalar FCVT only on V0; USHR only on V1**
(Cortex-A78 Software Optimization Guide, issue 4.0, tables 3-18, 3-24, 3-26; quoted rows checked once). The X1 has four vector pipes
(SCVTF/FCVTL one per cycle on V0/V2). Counting pipe-cycles per 32 weights from the compiled loops (`ports.py`, *estimated*):

| kernel | instructions | V0-only | V1-only | either pipe | A78 cycles/block | X1 cycles/block |
|---|---|---|---|---|---|---|
| stock | 19.0 | 4.0 | 1.0 | 7.0 | 6.0 | 3.0 |
| no-sub (0017) | 16.0 | 3.0 | 1.0 | 5.0 | 4.5 | 2.25 |
| **b1s** (new, bit-identical) | 13.25 | 0.5 | 1.0 | 5.25 | **3.375** | 1.75 |
| **b2** (new, sum reordered) | 12.1 | 0.5 | 1.0 | 4.5 | **3.0** | 1.75 |
| q4x4 repack (not the served layout) | 8.5 | 1.5 | 1.0 | 4.0 | 3.25 (device hot: 3.47) | – |

Checks of the port model against the phone: no-sub ÷ stock 0.75 (*device* 0.84 to 0.87 at matched clock; the model is too kind to no-sub, or the phone's stock build differs from this clang 18 build); q4x4 3.25 against 3.47
(*device*, L2-resident). Half of no-sub's A78 time is the int→float convert and the scalar fp16 convert, both stuck on V0.

## 3. The two kernels (`kern.c`; plain layout, one row at a time, one sequential stream like the read benchmark)

1. **Magic-bias convert (new).** The int32 lane that receives the two SDOTs starts at `0x4B400000 + c` (c = no-sub's −8·Σy bias,
   from the per-column table). After the SDOTs the lane *is* the IEEE bit pattern of 2^23 + 2^22 + p, exact while |p| < 2^22
   (|p| ≤ 8,128 here). One FSUB of 12,582,912.0 gives (float)p with the same bits SCVTF gives. SCVTF (2 V0 cycles) becomes one
   uop on either pipe, and the constant costs nothing because it rides in the bias table.
2. **Scales four at a time, gathered in a general register.** Four fp16 `d` are loaded with LDRH, packed with ORR, moved by one
   FMOV (pipe M0), then one FCVTL and one FMUL by four `dy`: 0.75 vector pipe-cycles per block instead of 2.
3. **b1s** keeps stock's float steps and order (even blocks into `sumv0`, odd into `sumv1`, FMLA by element), so it is
   bit-identical. **b2** adds a block's four int lanes with ADDP first (exact integers), so one FSUB and one FMLA serve four
   blocks; only the order of float additions differs.

Numerics (*host*, `qemu-aarch64 -cpu max`, `test.c`, 117,000 rows; widths 32 to 14,336; random, ±65,504 scales, zero / subnormal /
negative-zero scales, all-0xFF and all-0x00 nibbles with ±127 activations, zero activation blocks): **b1s equals stock bit for
bit in every row** (no-sub too). b2 differs by at most 1.3e-7 of Σ|terms| per row; it is a declared numerics change and needs the
per-chunk PPL check before any use.

Lower bound: AND + USHR + 2 SDOT per block is 2.0 A78 cycles and cannot be reduced with dotprod alone (a raw byte gives its two
nibbles coefficients in the ratio 16:1 from one int8 activation; every 3-op form needs a coefficient outside int8). b2 is at 3.0.

## 4. Prediction (*estimated*, `fit.py`)

T = ((k·C)^−p + R^−p)^(−1/p), C from the port model, R = 29.9 GB/s (*device*, R72 read on 4-6, taken at 2,419 MHz), fitted to the
five rows of §1: k = 1.02, p = 2.6, rms error 3.6 % (a soft knee). Two readings disagree on the knee and both are kept:

- **Decode fit (soft knee):** the table below.
- **R69's cold q4x4 cell (sharp knee):** 28.56 GB/s on 4-7 at 1,555 MHz (*device*) = 0.955 of R at a port-model C/R of 1.41; the
  decode fit predicts 26.3 for it. b2 has C/R 1.47 and b1s 1.37, so on this reading both would sit near 0.94 to 0.96 at the cap.

| kernel (decode fit) | 1,555/1,555 | 1,881/1,785 | 2,150/2,150 | 2,419/2,841 |
|---|---|---|---|---|
| no-sub (now; *device* 0.77 and 0.80 to 0.88) | 0.79 | 0.85 | 0.89 | 0.92 |
| b1s | 0.87 (0.86 to 0.90) | 0.91 (0.90 to 0.94) | 0.94 (0.93 to 0.96) | 0.96 (0.95 to 0.98) |
| b2 | 0.89 (0.88 to 0.92) | 0.93 (0.915 to 0.95) | 0.95 (0.94 to 0.97) | 0.97 (0.96 to 0.98) |

Ranges are over fits within 1.5 × the best error. The fit moves with the port count of stock (5.5 cycles gave p = 3.8 and about
+1 to +2 points), so the knee is the main unknown. Taking both readings, b1s / b2 at the 1,555 cap are **0.87 to 0.96**: the 95 %
line is inside the range, not above it. In tok/s terms b1s is about +11 to +15 % on the Q4_0 ops at the cap, bit-identical.

## 5. What is not known

- **R at the capped state.** Every read cell so far ran with the A78 at 2,419 MHz. Qualcomm's bus governor votes DDR frequency from
  the CPU OPP and measured traffic (bw_hwmon; not verified for this phone's tables), so the read benchmark must run at the same cap
  as the kernel. If R(1,555) is below 29.9, today's utilisation is already above 0.77 and the goal is nearer.
- The port model is not a measurement; real A78 front-end limits could add to b1s/b2 (they have 12 to 13 instructions per block).
- A55 helpers: R69 measured 3 A78 + 4 A55 at 0.82 of 3 A78 on q4x4 (bus-bound case). They could still help in the compute-bound
  case at the cap; unknown, one probe cell.

## 6. Proposed probe (model-free, about 3 min; for a pre-registration, not yet one)

Cells on 4-7 and 4-6, each at the state the phone is in after a real prefill (cap recorded per second, DDR `cur_freq` if readable):
`read`; plain gemv on a 512 MB mapped file image with stock, no-sub, b1s, b2 (cold, shared row counter as in ggml); the same four
hot on cpu 4 and cpu 7 (cycles per block, checks §2); identity lines (b1s `memcmp` against stock; b2 max relative difference);
b1s on 0-7 (A55 helpers). Scored value: kernel GB/s ÷ `read` GB/s of the same set, taken ABBA with the read cell.
Draft lines: **pass** b1s ÷ read ≥ 0.95 at the state of the run; **kill** b1s ÷ no-sub < 1.08 cold on 4-7 (the port model is wrong);
prediction at a 1,555 cap 0.87 (0.86 to 0.96 with the sharp-knee reading), at 2,150 0.94 (0.93 to 0.97).

## 7. Integration (not done here)

`ggml_compute_forward_mul_mat_one_chunk`, exactly where 0017 calls the no-sub dot: same guard, the table from `q4_prep2`
(`cm` for b1s) per `src1_col`, env switch off by default. Per-chunk PPL identity at `-b 512`, `-ub 32`, `-ub 1` is still to run
on the laptop; this session had no model file.

## 8. Addendum 2026-12-22: the goal raised to 98 % (owner, 2026-12-21 23:56)

All *estimated*. The compute headroom C/R that the model needs, and what the kernels have (b2: 1.47 at the 1,555 cap, 1.75 at
1,881, 2.03 at 2,150, 2.43 uncapped; a kernel at the 2.0-cycle integer floor: 1.94 at the cap):

| knee reading | C/R for 0.95 | C/R for 0.98 | b2 at cap / 1,881 / 2,150 / uncapped | floor kernel at cap |
|---|---|---|---|---|
| decode fit (p 2.6) | 2.07 | 3.01 | 0.89 / 0.93 / 0.95 / 0.97 | 0.94 |
| decode fit with stock at 5.5 cycles (p 3.8) | 1.78 | 2.32 | 0.91 / 0.95 / 0.97 / 0.98 | 0.96 |
| R69's cold q4x4 cell (p 5) | 1.28 | 1.57 | 0.97 / 0.99 / 0.99 / 1.00 | 0.99 |

- **98 % is not reachable at the 1,555 cap on the decode fit, by any exact dotprod kernel on X1 + 3 A78**: even zero float work
  (2.0 cycles) gives 0.94 to 0.96. It is reachable there only if the phone's knee is as sharp as R69's cold cell suggests, and
  then only at 0.97 with b2. Above about 1,881 MHz the sharp reading gives 0.99; the decode fit gives 0.98 only uncapped.
- So the kernel is no longer the main unknown; **the knee is**. What makes a knee soft is core time that does not overlap the
  memory wait. Levers on it (none can be priced here; the x86 VM of this session has a weak prefetcher and is no analogue: its
  cold kernel ran at 0.23 of its read rate at C/R 1.23, and a far software prefetch doubled it, *host*):
  1. PRFM ahead of the row stream (the A78 retires a missed PRFM without waiting; TRM), distances 256 B to 2 KB as probe cells.
  2. Contiguous per-thread row ranges with stealing instead of interleaved 16-row chunks, so each core keeps one unbroken stream.
  3. A guided last chunk (smaller near the end) for the 1 to 2 % barrier wait; at 98 % that wait alone is half the budget.
- Routes that add capacity instead: A55 helpers on the shared row counter (R69's static-slice cell says 0.82 when bus-bound;
  untested when compute-bound); a higher clock at the start of decode; and, since the denominator is the CPU's read rate, a GPU
  lane (R74: CPU + GPU read sum 41.3 GB/s *device*, 1.38 × the CPU alone), which would pass 98 % with a few GB/s of GPU Q4_0.
- **Probe additions for 98 %:** b2 with PRFM at 0 / 256 / 512 / 1,024 / 2,048 B; contiguous-range scheduling against ggml's
  chunks; every cell at two cap states so that the knee (p) is measured, not fitted. Pass line 0.98 of `read` in the same state.
