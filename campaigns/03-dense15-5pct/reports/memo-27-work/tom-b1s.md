# memo-27 work: Tom, kernel b1s rebuilt and checked (and b2, kernel only)

Date: 2026-12-22. Author: Tom (`claude-opus-5-5`). Host: the owner's laptop, Apple M4 Pro (`sysctl` checked).

Labels:
- *host*: an M4 timing. Relative only; the M4 is a weak proxy for the phone (memo-08-work/tom-k1.md §4).
- *estimated*: counts from the compiled A78 assembly under the A78 issue rules used in memo-08. Not measurements.
- Nothing here was run on the phone. No runtime code, no patch and no pre-registration was written or changed.

## 0. What was built

- **`tools/c3_b1s_bench.c`** (new). Bench and bit-identity check only; no knob, nothing in `patches/` touched.
  - `stock`: `ggml_vec_dot_q4_0_q8_0`, the NEON + dotprod branch (no i8mm, no SVE: the phone's path) and its scalar
    tail, copied from `lab/llama.cpp-base`.
  - `nosub`: 0017's `ggml_vec_dot_q4_0_q8_0_nosub` and `ggml_vollie_q4_nosub_prep`, verbatim.
  - **`b1s`**: memo-27 §3.
    - The per-column table holds `0x4B400000 + c` (c = 0017's −8·Σy per lane). It is the same prep with the lane
      start set to the constant instead of 0, so it costs the same.
    - After the two SDOTs, one FSUB of 12,582,912.0f replaces SCVTF.
    - Four weight scales go through LDRH ×4 + ORR ×3 into one GPR, then one FMOV, one FCVTL and one FMUL by `dy[ib..ib+3]`.
    - Four blocks per iteration. Stock's float order is kept: blocks 4i and 4i+2 go into `sumv0`, 4i+1 and 4i+3 into
      `sumv1`, each with FMLA by element.
    - A leftover pair (nb mod 4 = 2 or 3) takes 0017's pair step with the magic convert. An odd last block takes
      stock's scalar tail.
  - `b2`: memo-27 §3, as a kernel only.
    - The table carries `M + Σc` in lane 0 of each block and 0 in lanes 1 to 3.
    - ADDP ×3 gives four exact block sums, then one FSUB and one FMLA per four blocks into a single accumulator.
    - It is a numerics change. It has no runtime use and gets no identity claim.
  - **Negative controls**:
    - `bad_m`: b1s with the FSUB constant +1, which is the same as a table offset of `M + 1`.
    - `bad_o`: b1s with blocks 4i+1 and 4i+2 swapped between `sumv0` and `sumv1`. Only the float order changes.
- **Commands** (the binaries and logs sit in the git-ignored `lab/`):
  ```sh
  clang -O3 -Wall -march=armv8.2-a+dotprod+fp16 -o lab/c3/bench/b1s tools/c3_b1s_bench.c
  clang -O3 -Wall -ffp-contract=off -march=armv8.2-a+dotprod+fp16 -o lab/c3/bench/b1s-nocontract tools/c3_b1s_bench.c
  lab/c3/bench/b1s check [rows]                       # exit 1 on any failure
  lab/c3/bench/b1s bench <rows> <width> [reps] [cold_mb]
  NDK=~/Library/Android/sdk/ndk/28.2.13676358/toolchains/llvm/prebuilt/darwin-x86_64/bin
  $NDK/aarch64-linux-android28-clang -O3 -Wall -mcpu=cortex-a78 -static -o lab/c3/bench/b1s-android tools/c3_b1s_bench.c
  $NDK/aarch64-linux-android28-clang -O3 -mcpu=cortex-a78 -S -o lab/c3/bench/b1s-a78.s tools/c3_b1s_bench.c
  ```
  - The phone build is NDK r28 (clang 19.0.1). `b1s-android` has SHA-256 `b50e31b2…d860`; the source has
    `2fdb48e4…6d41`.
  - The phone binary is built but has not been run. The owner can run `b1s-android check` and
    `b1s-android bench 11008 4096` under `adb shell`, for example with `taskset 10` (cpu 4, an A78) and `taskset 80`
    (cpu 7, the X1). The bench does not pin threads itself.
- Logs: `lab/c3/logs/b1s-check-host.log`, `b1s-check-host-1M.log`, `b1s-check-host-nocontract.log`,
  `b1s-bench-host.log`.

## 1. Identity (*host*, M4 native, aarch64)

The M4 runs the same AArch64 instructions as the A78 for these kernels (SDOT, FCVTL, FADD and FMLA by element; IEEE
round-to-nearest, no flush-to-zero). This is a real native check, not emulation.

| check | result |
|---|---|
| magic convert, every integer in [−2²², 2²²] (8,388,609 values) against SCVTF, bitwise | 0 mismatches |
| the first integers outside that range (2²²+1, −2²²−1) | they fail, as they must (the check can fail) |
| rows, default build: 1,000,000 rows | nosub **0**, b1s **0** bit mismatches (`memcmp` of the float result) |
| rows, `-ffp-contract=off` build: 120,000 rows | nosub 0, b1s 0 |
| negative control `bad_m` (1 M rows) | 440,639 mismatches (caught) |
| negative control `bad_o` (1 M rows) | 333,037 mismatches (caught: the float order matters, so the check would see a b2-like reorder) |
| largest \|p\| of any int32 lane seen | **8,192** = 8 × 8 × 128 (the bound is reached; see below) |
| b2, max \|b2 − stock\| ÷ Σ\|terms\| (27,775 random-scale rows) | 3.9e-7 (memo-27 said 1.3e-7, on other data and possibly another measure; same order) |

**Coverage of the row check:**
- **Widths:** 2,000 rows each at 32, 64, 96, 128, 160, 192, 224, 4096, 4128, 11008, 14272, 14304 and 14336. These
  cover every value of nb mod 4: a tail only, a pair only, a pair and a tail, and the 4-block loop. The other rows have
  random widths, multiples of 32 from 32 to 14,336.
- **Weight scales:** random finite fp16 (any bit pattern), ±65,504, ±0, ±subnormal, −0, and a per-block mix of all of these.
- **Nibbles:** random, all 0x00, all 0xFF, and a per-block mix.
- **Activations:** random in [−128, 127], all +127, all −127, all −128, and random blocks set to zero. The activation
  scales use the same scale modes.
- **The grid:** the 6 × 4 × 6 × 6 mode grid is cycled over the rows, so each combination is visited more than 1,000 times.

**Proof that |p| < 2²² holds** (the precondition of the magic trick):
1. A stock lane is the sum of 8 products (q − 8)·y, with q − 8 in [−8, 7] and y in [−128, 127] (ggml's quantizer
   produces only [−127, 127]). So |p| ≤ 8 · 8 · 128 = 8,192 ≪ 2²² = 4,194,304. The check observes 8,192 (nibbles
   0x00 against y = −128).
2. The int32 lane value `M + c + Σq·y` = `M + p` is exact: no overflow, since 0x4B400000 + 8,192 < 2³¹.
3. For every integer i in [−2²², 2²²], the bit pattern `M + i` is the float 12,582,912 + i.
   - For i in [−2²², 2²²), the exponent is 2²³ and the ulp is 1.
   - i = 2²² lands exactly on 2²⁴.
4. The FSUB is exact, and for i = 0 it gives +0, as SCVTF does.
5. fp16 → f32 is exact in both scalar FCVT and FCVTL, subnormals and −0 included. So FMUL lane k of `d4 · dy4` is
   the same single rounding as stock's scalar `d · dy`.
6. FMLA by element (`vmlaq_laneq_f32`) and stock's `vmlaq_n_f32` contract the same way under both contraction settings
   (fused by clang's default, unfused under `-ffp-contract=off`). Both builds pass.
7. Step 3 is also checked exhaustively (first row of the table).

**Not covered:** NaN or Inf scales. Real files have none, and NaN payload bits could legitimately differ under
`memcmp`. GCC builds: GCC treats `vmla*` differently, so a GCC build needs its own check.

## 2. A78 port counts per 32-weight block (*estimated*)

**Build:** NDK r28 clang 19.0.1, `-O3 -mcpu=cortex-a78`. The main loop of each kernel is read from
`lab/c3/bench/b1s-a78.s`.

**Rules** (memo-08's table, from the A78 Software Optimization Guide via Bonnie; not re-checked against the guide by me):
- **V0 only:** SCVTF.4S at 2 cycles, FCVTL at 2 cycles, scalar FCVT at 1 cycle.
- **V1 only:** USHR and USRA, 1 cycle each.
- **Either pipe:** AND, ADD, MOVI, SDOT, FADD, FMUL, FMLA and ADDP, scalar FP included.

The floor is max(V0, V1, total ÷ 2).

| kernel | instr./block | V0-only | V1-only | either | A78 floor (cycles/block) | memo-27 said |
|---|---|---|---|---|---|---|
| stock | 19.0 | 4.0 (SCVTF 2 + scalar FCVT 2) | 1.0 (USRA) | **8.0** | **6.5** | 19.0 / 4.0 / 1.0 / 7.0 → 6.0 |
| no-sub (0017) | 16.0 | 3.0 (SCVTF 2 + FCVT 1) | 1.0 (USHR) | 5.0 | 4.5 | same |
| **b1s** | 13.25 | **0.5** (FCVTL ÷ 4) | 1.0 | 5.25 | **3.375** | same |
| b2 | 12.5 | 0.5 | 1.0 | 4.5 | 3.0 | 12.1 / 0.5 / 1.0 / 4.5 → 3.0 |

**Notes on the counts:**
- **Stock:**
  - clang turns `sub 8` into MOVI #248 + USRA / ADD, and the loop re-zeroes two SDOT accumulators. That is 4 MOVI per
    2 blocks, plus 2 scalar FMUL per 2 blocks.
  - memo-27's "either 7.0" is one op per block lower than this count. Its `ports.py` is lost, so I cannot tell which
    op it left out.
  - With my count, no-sub ÷ stock is 0.69 and b1s ÷ stock is 0.52 (memo-27: 0.75 and 0.56).
  - The device gave 0.84 to 0.87 for no-sub ÷ stock, so the port model overrates the gain even more than memo-27
    said.
- **b1s really takes SCVTF and FCVT off V0.**
  - SCVTF is gone. The FSUB compiles to `FADD v, -12582912.0` (dup of 0xCB400000), which is the same IEEE operation
    and runs on either pipe.
  - Scalar FCVT (1 per block) becomes one FCVTL per four blocks.
  - V0 goes from 3.0 to 0.5. Total pipe work goes from 9.0 to 6.75 per block.
  - **Correction to memo-27 §2:** no-sub is total-bound (4.5 = 9 ÷ 2; its V0 of 3.0 is below the floor), not
    V0-bound. The gain therefore comes from fewer total pipe-cycles (SCVTF 2 → FADD 1; FCVT 1 + FMUL 1 → 0.75), not
    from freeing V0. The size of the predicted gain is the same either way: 4.5 → 3.375 = 0.75.
- **The scale gather needs a compiler pin.**
  - Written plainly (shift and OR of four `uint16_t`), clang 19 for the A78 builds the vector with FMOV + three
    `LD1 {v.h}[k]` lane loads. That is three extra vector uops per 4 blocks (+0.75 either per block) and loses part of
    the gain.
  - An empty `asm("" : "+r"(h))` keeps the value in a GPR, and the loop is then LDRH ×4, ORR ×3, FMOV d, x. The
    counts above are with the pin.
  - A runtime port must keep the pin and recheck the assembly.
  - FMOV GPR→FP is counted off the V pipes, as memo-27 says (pipe M). If it takes a V slot, add 0.25 either per block
    (b1s 3.5).
- **Front end and loads:**
  - b1s has 13.25 instructions per block. At the A78's 4-wide decode that is 3.31 cycles, almost equal to the
    3.375-cycle pipe floor. The loop is small enough for the macro-op cache (wider), but that is not measured. **The
    front end is co-binding on paper**, which memo-27 §5 only mentions as an unknown.
  - Loads are 5.25 per block (no-sub: 6). They do not bind on the A78's load pipes by count.
- **X1:** not counted. memo-27's 1.75 X1 cycles per block is not checked here.

## 3. M4 timings (*host*; one thread, QoS user-interactive, best of 20; relative only)

The figures are ns per 32-weight block (GB/s of Q4_0 bytes). "Cold" round-robins through 1 GB of row copies.

| shape | stock warm / cold | no-sub warm / cold | b1s warm / cold | b2 warm / cold | b1s ÷ no-sub |
|---|---|---|---|---|---|
| 11008 × 4096 (2nd run) | 0.691 / 0.696 | 0.570 / 0.571 | 0.529 / 0.529 | 0.525 / 0.526 | 0.93 |
| 4096 × 11008 | 0.692 / 0.697 | 0.572 / 0.574 | 0.529 / 0.530 | 0.525 / 0.526 | 0.92 |
| 4096 × 4096 | 0.687 / 0.694 | 0.568 / 0.574 | 0.528 / 0.534 | 0.525 / 0.528 | 0.93 |

- **The first 11008 × 4096 run had one outlier.** No-sub cold read 0.520, faster than its warm value. The repeat gave
  0.571; both runs are in the log.
- **On the M4, b1s is about 7 % faster than no-sub and about 24 % faster than stock** (*host*). The M4 runs these
  kernels near their total op count. Here, unlike the K1m case in memo-08, b1s also removes ops (16 → 13.25 per
  block), so the M4 shows a gain.
- **This is not the A78's 0.75 (*estimated*) and says nothing about the phone.** The single core here moves 26 to 34
  GB/s. It is compute-bound, not bus-bound.

## 4. Verdict

1. **b1s is bit-identical to stock and to no-sub.**
   - Shown on 1 M rows with every adversarial case asked for, under two contraction settings, with an exhaustive
     magic-convert check and two negative controls that the check catches.
   - The precondition holds with a margin of about 512× (|p| ≤ 8,192 against 2²²).
2. **Its A78 count matches memo-27's for no-sub, b1s and b2:** 4.5 → 3.375 → 3.0 cycles per block (*estimated*).
   - SCVTF and the scalar FCVT do leave V0: V0 3.0 → 0.5.
   - The gain comes from fewer total pipe-cycles, because no-sub was total-bound, not V0-bound.
3. **What in memo-27 is wrong or unsupported:**
   - (a) Stock is 6.5 cycles in this build, not 6.0. The model's stock ratio is further from the device than memo-27
     says (0.69 against *device* 0.84 to 0.87), so the b1s band in its §4 is, if anything, more optimistic.
   - (b) "Half of no-sub's A78 time is the converts, stuck on V0": the converts are 3 of 9 pipe-cycles, and V0 does
     not bind.
   - (c) The LDRH gather does not happen by itself: clang emits lane loads unless the value is pinned.
   - (d) The front end (13.25 instructions per block at 4-wide) sits at the same level as the pipe floor and could cap
     b1s near 3.3 to 3.4 cycles. It is not a second margin.
   - (e) memo-27 §7 names the table "`q4_prep2`". No function by that name exists in 0017 or any later patch; the
     table comes from `ggml_vollie_q4_nosub_prep`, with lane start `M` for b1s.
   - The b2 relative difference (3.9e-7 here against 1.3e-7) is the same order. It is a declared numerics change, as
     memo-27 says.
4. **Not done:**
   - No runtime patch, no pre-registration, no per-chunk PPL. b1s is bit-identical by construction and by this check,
     but the rule still requires `llama-perplexity` per-chunk values at `-ub 1`, `-ub 32` and `-b 512` once it enters
     a runtime patch.
   - No phone run. Whether 0.75 shows up on the A78 is for a probe: `b1s-android` is ready for one.
