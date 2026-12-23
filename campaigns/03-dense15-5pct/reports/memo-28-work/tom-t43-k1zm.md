# memo-28 work: Tom, T43 — k1zm built and checked on the host

Date: 2026-12-23. Author: Tom (`claude-opus-5-5`). Host: the owner's laptop, Apple M4 Pro (`sysctl` checked), shared with
two other Tom instances (load average about 20); everything here ran at `nice -n 19`, at most two threads.

Labels:
- *host*: a check run on the M4. Identity results only; no timing was taken.
- *estimated*: counts from the compiled assembly under the A78 issue rules of memo-08 / tom-b1s.md. They are not
  measurements.
- Nothing ran on the phone. No runtime code, patch, pre-registration, STATUS or results.csv was touched.

Lines (from the lead, written before the run): pass = 0 mismatches and at most 0.15 cycles per kept weight (keep 0.60);
kill = an unfixable mismatch, or more than 0.165; anything in between is reported.

## Verdict: PASS

| item | result |
|---|---|
| `memcmp` k1zm vs P1's K1 kernel, 6,082,560 output rows (default build) | **0 mismatches** |
| the same, `-ffp-contract=off` build, 1,824,768 rows | 0 |
| A78 count at keep 0.60 (kept list padded to quads, binomial keep) | **0.141 cycles per kept weight** (*estimated*) |
| the same, if LD1R also takes a V slot | 0.146 (*estimated*) |

Both counts are at or below 0.15.

## 1. What was built

`tools/c3_k1zm_bench.c` is a new file. It is a check only: no timing, no knob, and `c3_k1v_bench.c` is untouched. It
contains:
- **`p1_k1`**: 0032's `vollie_c3col_strip` verbatim, in the non-E6 form. It takes the quantised column as input, where
  0032 quantises the masked f32 itself. The kept list is the same: q ≠ 0.
- **`k1zm`**: k1z's quads (2 ZIP levels, AND / USHR, SDOT), the same layout, the same kept list.
  - The int32 lanes start at `0x4B400000 − 8·Σx`, so one FSUB of 12582912 gives (float) p. That removes both the SCVTF
    and the SUB of the correction.
  - The scale uses k1m4's two ops (SSHLL #13 and BIC 0x70000000), multiplied by dx·2¹¹².
  - The float order per row and block is P1's: `fma(acc, p, round(dx·dw))`.
  - The quad loop is a do-while. With a plain `for` loop, clang 19 emitted the 8 accumulator copies twice per 32 rows.
    The first check run (logs `*-v1-forloop.log`, also 0 mismatches) used that form.
- **`stock`**: `ggml_gemv_q4_0_4x4_q8_0` (NEON), as a second reference.
- **Negative controls**:
  - `bad1`: the pad slots carry a real x. It catches 1,694,060 rows.
  - `bad2`: the BIC mask is 0x30000000. It catches 3,974,050 rows.

## 2. Identity (*host*, native AArch64)

**Coverage:**
- **Shapes:** 4096×4096, 11008×4096, 4096×11008, and the tile edges 128×32 (one tile, nb 1), 128×4096, 256×96,
  384×160 and 640×16384 (nb 512, the maximum).
- **Thread split:** k1zm ran in 1, 2 or 3 parts by 0032's tile-split rule.
- **Weight scales:** random finite fp16, ±65504, ±0, subnormal, −0, and a mix.
- **Nibbles:** random, 0x00, 0xFF, and a mix.
- **Activations:** random in [−127, 127], all ±127, and a mix. The activation scales use the same modes.
- **Keep:** 1.0, 0.6, 0.4, a per-block uniform count from 0 to 32 (odd counts and empty blocks), and 0.6 with every
  fifth block empty.

**Results:**
- k1zm vs P1: 0 mismatches. P1 vs stock: 0. k1zm vs stock: 0.

**Exact ranges, with their edges checked:**
- **p:** |p| ≤ 32·8·127 = 32512. The check reaches 32512.
- **K1's int16 lanes:** exact only while p ≤ 32767. At x = −128, which ggml's Q8_0 quantiser never emits, K1 wraps:
  512 of 768 probe rows differ from stock. k1zm matches stock on all of them.
- **k1zm's int32 lane:** M − 8Σx plus partial sums of at most 32·15·128. It cannot wrap.
- **Magic convert:** exact over [−2²², 2²²]; checked exhaustively. It fails at ±(2²²+1), as it must.
- **Signed scale:** checked on every pair of finite fp16 dx and dw (4.03e9 pairs). 0 mismatches.

## 3. A78 count (*estimated*)

**Build:** NDK r28 clang 19.0.1 with the kit's flags (`-O3 -march=armv8.2-a+dotprod+fp16`). `-mcpu=cortex-a78` gives the
same counts. Counted with `tools/c3_a78_pipes.py`; loads are counted apart.

**Per quad (4 kept columns) and 32 rows:**

| ops | count |
|---|---|
| V1 (USHR) | 4 |
| either pipe (8 ZIP, 4 AND, 8 SDOT) | 20 |
| loads (4 LDR q, 2 LDPSW, LD1R) | 7 |

**Per 32 rows:**

| ops | count |
|---|---|
| V1 (SSHLL) | 8 |
| either pipe (MOV, FSUB, AND, FMUL, FMLA, 8 each) | 40 |

**Per block:** about 6 ops (scalar FCVT and FMUL; the constant pins re-made).

The floor is max(V0, V1, total ÷ 2).

| kernel | keep 1.0 | keep 0.60 | keep 0.58 | keep 0.40 | binds |
|---|---|---|---|---|---|
| K1 (P1), same method | 0.156 | 0.177 | 0.179 | 0.203 | V0 (SMLAL, SCVTF, FCVTL) |
| **k1zm**, padded quads | 0.118 | **0.141** | 0.143 | 0.165 | total |
| k1zm, no padding (nk = 32·keep) | 0.118 | 0.134 | 0.135 | 0.154 | total |
| k1zm, with LD1R as one V op | 0.122 | 0.146 | 0.147 | 0.170 | total |
| b1s (dense, per weight) | 0.105 (3.375 per block) | | | | total |

**Notes:**
- The K1 row reproduces memo-08's 0.177. The b1s row reproduces tom-b1s.md: V0 2, V1 4 and either 21 per 4 blocks.
- Padding costs 5.5 % at keep 0.60 (E[nq] = 5.18 against 4.8).
- The front end (about 258 cycles of 4-wide decode per tile-block against a floor of 348) and the loads (about 193 per
  tile-block) do not bind by count.

**Model bias against R85 (*device*):**

| kernel | device ÷ model |
|---|---|
| b1s | 4.14 ÷ 3.375 = 1.23 |
| no-sub | 5.06 ÷ 4.5 = 1.12 |
| K1 | 1.7 (Ebony's figure; I did not re-derive it) |

- **Device band for k1zm:** 0.174 to 0.240 cycles per kept weight at keep 0.60.
- **Ratio to b1s:** 1.34 on the model, and 1.34 to 1.87 per kept weight if the biases hold.

## 4. Not checked

- Speed: no timing was taken, and nothing ran on the phone. `lab/c3/bench/k1zm-android` (static, kit flags) is built but
  not run.
- Whether LD1R takes a V slot on the A78. I did not check this against the guide; the table gives the count both ways.
- The scattered kept-column reads and the prefetcher (Ebony's risk). This is outside the port model.
- GCC builds. NaN or Inf scales: valid files have none.
- E6 strip form: not built.
- Not built: two-L register blocking, which would save the LD1R and the LDPSW per quad, about 2 %.

## Files (sha256)

- `tools/c3_k1zm_bench.c` `0d73aede308439e71cc786c1c95c1ee241daef66b8366ec3af7b6de85ddbd803`
- `lab/c3/bench/k1zm-android` `6136ddc293c0c035635869d9908c1fb4fd6909bb1ecc6b034e179534c53eaefc` (git-ignored)
- `lab/c3/bench/k1zm-kit.s` `8924a983c43f8a5b63679d3fd61cd4cb623186fb3335da13caa0aafe3ac6953b`
- `lab/c3/logs/k1zm-check-host.log` `d5683037c1af940c2be62025abf24f65a3cacea75f8083c6d4b947a0f9b45e40`
- `lab/c3/logs/k1zm-check-host-nocontract.log` `f5ebb77194abae29454a057970306d72f03c01784ab36a900229d715163625fd`

**Commands:**

```sh
clang -O3 -Wall -march=armv8.2-a+dotprod+fp16 -o lab/c3/bench/k1zm tools/c3_k1zm_bench.c
nice -n 19 lab/c3/bench/k1zm check 10 1
<NDK r28>/aarch64-linux-android28-clang -O3 -march=armv8.2-a+dotprod+fp16 -S -o lab/c3/bench/k1zm-kit.s tools/c3_k1zm_bench.c
python3 tools/c3_a78_pipes.py lab/c3/bench/fn-kit-k1zm.s
```
