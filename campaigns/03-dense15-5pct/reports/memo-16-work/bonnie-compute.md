# c3 memo-16 work (Bonnie): arithmetic per weight on the plain Q4_0 path, and the 1,555 MHz cap

- **Date:** 2026-12-05. **Author:** bonnie, `claude-fable-5-2`. Not committed. No verdict here.
  **Ebony has not reviewed this file.** Her scratch kernel `ebony_nosub.c` was already in this folder; I compiled it
  for the A78 to count instructions (§1.2) and used none of her results.
- **Labels.** *device* (phone), *host* (laptop, relative only), *estimated* (arithmetic), *source*, judgement.
  Triples are Yi / Llama-2 / DeepSeek. Goal line: 83.3 ms per token at run level (memo-15).
- **Scripts (this folder, `python3 -I -B`):**
  - `bonnie_caps16.py ../device [runs|tps|first|rest|release|zones|cpu|energy]`: reads the three committed decode
    JSONs (R78 `vollie-residency-r41-…2124`, R73b `vollie-research-r42-…0023`, R79 `vollie-research-r43-…1555`).
  - `bonnie_price16.py`: memo-15's fitted token model with a compute factor `s`; asserts the fit point.
- Nothing was measured this round. Three web searches (§7).

## Answer first

1. **One lever cuts arithmetic per weight for real: a bias-form ("no-sub") single-row kernel (K).** The stock loop
   spends 12 vector-pipe operations per 32 weights; the A78 has two vector pipes. Moving the "− 8" and the activation
   scale out of the row loop leaves 8. It is bit-identical by construction. **Price at the 1,555 cap: −23.6 / −27.5 /
   −27.0 ms per token (5.40 → 6.18, 4.70 → 5.40, 4.67 → 5.34 tok/s); uncapped −6.8 / −7.9 / −7.5 ms** (*estimated*,
   s = 0.72, band 0.62 to 0.85).
2. **Compute levers and cap levers buy the same thing, so they do not add.** Above about 1,830 MHz the plain path is
   on the bus (now *device*: Yi gains 18 % from the 1,555 to the 1,785 state and 4 % from there to 2,150). A kernel
   with factor s at 1,555 MHz behaves like the stock kernel at 1,555 ÷ s MHz. Every compute lever at the cap ends at
   the same line: about 6.2 to 6.5 / 5.4 to 5.6 / 5.3 to 5.5 tok/s.
3. **For a 32-token decode the cap is made by the prefill, not by the decode.** Prefill is 78 to 83 % of each run's
   four-core seconds (*device*). From a released cap the first step comes after 2 to 22 s of load and costs nothing
   (2,150 is on the bus side); the decode itself is 5 to 7 s. A choice-A prefill runs at only 5.6 to 8.6 tok/s
   (*device*), 1.2 to 1.4 times the decode rate: it has no batch kernel.
4. **Runtime levers on the cap** (*estimated*): K also shortens the prefill (× 0.72); a batched in-place prefill
   kernel halves it (× 0.45 to 0.5), which halves the heat a run brings into its decode and its TTFT. Prefix reuse and
   a rest gate are protocol items for the owner. Nothing in the runtime can raise the cap itself (§4.3).
5. **A55 helpers are a substitute for K, not an addition:** −10 to −13 ms at the cap alone, +2 to +4 ms uncapped,
   and worse than nothing on top of K. Fused gate/up is under −1 ms. Multi-row kernels save no vector operations.
   i8mm is not on this SoC. GPU and DSP are out of scope (owner, 2026-11-26; memo-11 §3.7).
6. **Best reachable with everything here (*estimated*): about 6.9 / 6.0 / 6.0 tok/s** (K, decode from a released
   cap). Zero body arithmetic, uncapped: 7.8 / 6.8 / 6.8. The body's bytes alone are 104 / 122 / 114 ms against
   83.3. **P(12 tok/s on all three): under 0.001** (judgement). Nothing in this round closes the gap; K moves the
   stock by about +0.7 tok/s at the cap and makes the cap nearly irrelevant.

## 1. What the committed data adds

### 1.1 Decode rate by clock state (*device*, pooled over R78, R73b, R79; median max A78 cap during the decode)

| cap during decode (A78 / X1 running MHz) | Yi tok/s (n) | Llama-2 (n) | DeepSeek (n) | model (*estimated*) |
|---|---|---|---|---|
| 1,420 (1,440 / 1,420) | – | 4.31 (5) | 4.40 (7) | 5.07 / 4.42 / 4.39 |
| 1,555 (1,555 / 1,555) | 5.26 (29) | 4.61 (35) | 4.59 (27) | 5.40 / 4.70 / 4.67 (fit point, R78 clean) |
| 1,785 (1,881 / 1,785) | 6.23 (5) | – | 5.29 (6) | 6.12 / 5.32 / 5.31 |
| 2,150 (2,227 / 2,150) | 6.48 (2) | – | – | 6.40 / 5.56 / 5.56 |
| uncapped (2,419 / 2,841) | no decode on record | | | 6.60 / 5.73 / 5.73 |

- The pooled rows include R1 arms and runs with reads; they sit 2 to 3 % under the clean fit at 1,555.
- The 1,785 and 2,150 rows were not in memo-15's fit. The model is within 2 % of them. **The bus line is now a
  phone reading:** Yi +18 % for +19 % clock (1,555 → 1,785 state), then +4 % for another +19 %.
- No decode has ever run uncapped. Llama-2 has never decoded above 1,555 (40 runs).

### 1.2 The plain kernel is bound by the A78's two vector pipes

- **Path (*device* + *source*):** the kit loads `libggml-cpu-android_armv8.2_2.so` (dotprod + fp16, no i8mm, no SVE);
  llamafile is off (`android/build_cpu.sh`); choice A has no repack. So every body mat-vec is
  `ggml_vec_dot_q4_0_q8_0`, one row at a time, 64-row chunks claimed from a shared counter.
- **Instruction count (*estimated*, NDK r28 clang `-O3 -mcpu=cortex-a78`, the loop of `quants.c` as copied in
  `ebony_nosub.c`), per 32 weights:**

  | kernel | vector-pipe ops | loads | all instructions | A78 floor, 2 pipes | X1 floor |
  |---|---|---|---|---|---|
  | stock | **12** (AND, USRA, ADD, 2 SDOT, SCVTF, 2 FCVT, FMUL, FMLA, 2 MOVI) | 5 | 19 | 6.0 cycles | about 3.0 |
  | no-sub + activation-scale table | **8** (AND, USHR, 2 SDOT, SCVTF, FCVT, FMUL, FMLA) | 6 | 16 | 4.0 | about 2.2 (front end) |
  | the same, weight scale by table look-up (counted by hand, not compiled) | 7 | 7 | 16 | 3.5 | about 2.2 |
  | no-sub, four rows per pass | 8.0 to 8.75 (6 register copies per 8 row-blocks) | 3 | 12.6 | 4.0 to 4.4 | – |

- **Phone (*device*):**
  - One A78, plain `down`, cold, R79 T1: 6.04 to 6.16 GB/s at 2,419 MHz and 5.62 to 5.66 at 2,227, which is
    **7.1 cycles per 32 weights at both clocks**. It scales with the clock, so it is compute, and it is 18 % over
    the static 6.0.
  - Four threads in a real decode at the 1,555 cap, `gate`, R79: 41.3 / 41.6 / 38.9 ms per token, 19.5 to 19.6 GB/s,
    **5.7 thread-cycles per 32 weights** on all three.
- **Reading (*estimated*):** three A78 at 7.1 cycles leave the X1 at about 3.6 cycles per block, **2.0 times an A78
  per MHz** (four vector pipes against two). On the packed kernel the X1 was 1.44 (r31). This is most of memo-15's
  open question 3 (plain at 1.30 packed units at four threads, 1.9 on one): the one-thread cells were A78 cells.
  It is an inference from two device numbers, not a per-thread reading (try list D4).
- **So s for K:** A78 8 ÷ 12 = 0.67 by count, 0.72 if the 1.1 cycles above the count are a fixed stall; X1 0.60 to
  0.73. **Centre 0.72, band 0.62 to 0.85** (*estimated*). The M4 has more vector pipes than it can fill with this
  loop, so a host timing cannot price it.
- **Floor:** two SDOT per 32 weights cannot be removed (32 products of an 8-bit activation). AND, USHR, SCVTF, FMUL,
  FMLA are needed because the file's scale is per block. 7 of 12 is the end of the single-row road (s 0.58).

### 1.3 How the cap moves (*device*, 120 runs, 102 rests of 60 s)

- **Down:** under four-thread load the cap steps 2,419 → 2,150 → 1,785 → 1,555 (→ 1,420), **one step every 10 s**.
  From a released start the first step came after 2 to 22 s (18 runs; 15 and 22 s on the two coolest starts,
  headroom 0.68 to 0.70; median 8.5 s). It also keeps stepping down for 10 to 20 s after the load ends.
- **Up:** in a rest the cap does not climb by steps; it **jumps back to 2,419 / 2,841**. That happened in 25 of 102
  rests, between 35 and 60 s. At the poll of release the thermal headroom was 0.67 to 0.78 (median 0.725); of 591
  polls after 30 s that were still capped, 2.4 % had a headroom under 0.725. **Release is at headroom about 0.72.**
  (Android's generic guide puts light throttling near 0.85, *source*; this phone is stricter.)
- Release inside the 60 s rest, by session and subject:

  | | Yi | Llama-2 | DeepSeek | load before the rest, s |
  |---|---|---|---|---|
  | R78 (warm session, headroom 0.78 to 1.05 at run start) | 0 of 11 | 0 of 11 | 0 of 11 | 29 / 40 / 34 |
  | R73b | 8 of 11 | 2 of 11 | 3 of 11 | 23 / 39 / 27 to 32 |
  | R79 | 6 of 12 | 1 of 12 | 5 of 12 | 28 / 40 / 33 |

  memo-15's "no 60 s rest lifted it" is true of R78 only.
- **Prefill is the load.** Per run (medians): TTFT 18.2 to 23.2 / 32.5 to 33.2 / 20.9 to 26.8 s, decode 5.0 to 5.9 /
  6.6 to 7.0 / 6.5 to 7.0 s. Prefill share of the run's load 0.78 to 0.83. Prefill rate 6.7 to 8.6 / 5.6 to 5.7 /
  5.8 to 7.5 tok/s against a decode rate of 5.2 to 6.2 / 4.4 to 4.7 / 4.4 to 4.8.
- **A released start is not enough for the long prefill.** Llama-2 started released four times (R73b pos 18, 22,
  26; R79 pos 21): its 27 to 34 s prefill took the cap to 1,555 before the first decoded token every time
  (4.61, 4.54, 4.61, 3.83 tok/s). Yi (18 s) decoded at 1,785 to 2,150; DeepSeek (20 s) at 1,785.
- **What controls it is not in the report.** None of the 82 thermal zones separates capped from released rest ends
  (best 92 % against a base rate of 83 %; CPU zones are 4 to 8 °C hotter in the released group). Headroom is the
  only usable proxy.
- **Rest is not idle.** Per 60 s rest the kit runs 13 touch passes (median 257 ms) and 13 polls (median 527 ms of
  smaps + mincore): about 10 s of one core, 17 %. `RLIMIT_MEMLOCK` is 64 MiB hard (*device*), so `mlock` cannot
  replace the touch for a 3.3 GB body.
- **Energy:** battery level fell 21 / 26 / 35 points in 57 / 57 / 65 min (R78 / R73b / R79). No current or power
  field exists; no per-cluster energy can be read.

## 2. The model used for prices (*estimated*; memo-15 §1, `bonnie_price16.py`)

    f        = (3 × A78 MHz + X1 MHz) ÷ 4
    body     = max(B, s × K × 1555 ÷ f) + 0.32 × min(B, s × K × 1555 ÷ f)
    token    = body + head (same form) + other × 1555 ÷ f + barrier wait + outside the graph

- K (body compute at 1,555): 122.5 / 143.2 / 136.1 ms. B (body bytes ÷ 29.9 GB/s): 104.0 / 121.7 / 114.4 ms.
- **Crossover at the cap: s = 0.85 / 0.85 / 0.84.** The first 15 % of any compute cut is paid in full; beyond it
  each further unit pays 0.32.
- The head (Q6_K, another kernel) and "other" are not touched by K.
- Zero body arithmetic in this file keeps head and other: 7.5 / 6.6 / 6.4 at the cap, 7.8 / 6.8 / 6.8 uncapped.
  memo-15's 8.3 / 7.3 / 7.2 also zeroed those.

## 3. Part (a): levers on arithmetic per weight (*estimated*; ms per token against stock in the same clock state)

| lever | arm, numerics, bytes | cap 1,555: ms → tok/s | uncapped: ms → tok/s | what kills it |
|---|---|---|---|---|
| stock | A | 185.3 / 212.6 / 214.2 → 5.40 / 4.70 / 4.67 | 151.6 / 174.5 / 174.6 → 6.60 / 5.73 / 5.73 | – |
| **K: no-sub single-row kernel + activation-scale table**, s 0.72 | A; bit-identical; 3 to 7 KB scratch per activation vector (20 bytes per block), no copy | **−23.6 / −27.5 / −27.0 → 6.18 / 5.40 / 5.34** | −6.8 / −7.9 / −7.5 → 6.90 / 6.00 / 5.98 | s above 0.90 at four threads in ggml's pool (D1); any per-chunk PPL difference (H1) |
| K at the band ends, s 0.85 … 0.62 | | −18.4 … −27.5 / −21.5 … −32.0 / −20.4 … −31.3 | −3.6 … −9.2 / −4.2 … −10.7 / −4.0 … −10.2 | |
| K2: weight scale through a 256 KB fp16 → f32 table (s 0.58 to 0.63) | A; bit-identical; 256 KB shared | a further −3.5 to −6.4 on top of K | a further −2.2 to −4.0 | table lines miss L1 (scales spread over many values): gain under −1 ms on two subjects |
| multi-row in place (2 or 4 rows share the activation loads) | A; bit-identical | 0 (8.0 to 8.75 vector ops per block, no fewer than K) | 0 | already: Y1b parked (R77); the count says why |
| fused gate/up and q/k/v (one activation quantisation and fewer barriers per layer) | A; bit-identical | −0.5 to −1.0 | −0.5 to −1.0 | whole barrier wait is 1.9 to 2.7 ms (*device*); not worth a kit |
| activation quantised to q8 per token | – | 0: the stock path already does it (`from_float` into `wdata` per mat-vec) | 0 | – |
| activation at fewer bits, or one scale per vector | A; declared | 0: the SDOT count does not fall; the per-block float step stays because the file's scale is per block | 0 | arithmetic |
| i8mm (`SMMLA`, two rows per op) | – | not available: A78 and X1 are Armv8.2 + dotprod (*source*); the loader picked `armv8.2_2` (*device*) | | hardware |
| A55 helpers (4 more threads, small chunks), +15 % compute (10 to 19), 6 ms tail | A; bit-identical | −10.0 / −12.7 / −11.8 → 5.70 / 5.00 / 4.94 (band −5 to −16) | **+2.9 / +2.3 / +2.5** (must switch itself off) | campaign 1 R18 (an A55 in every sync; 5 threads "took minutes"); ABBA ratio under 1.03 |
| A55 helpers on top of K (s 0.72) | | **+2.3 / +1.7 / +1.9 against K alone** | +3.7 / +3.3 / +3.5 | dead if K lands |
| drop the X1 (threads on 4-6) | – | a loss: the X1 does about a third of the mat-vec at the cap (§1.2; R72: +21 to 25 % body on the packed kernel) | | – |
| head copy in the repack type (memo-15 Y4) | A′; exact; 0.22 / 0.11 / 0.34 GB | −2.3 / −1.1 / −3.7 | under −1 | unchanged from memo-15 |
| GPU, Hexagon | – | not proposed: GPU-lane work ended by the owner (2026-11-26); Hexagon closed by arithmetic (memo-11 §3.7) | | scope |

**K in detail.**
- Per activation vector, once: `c[b]` = −8 × (the four lane sums of block b's 32 activation bytes), `dy[b]` =
  the block's scale as f32. Cost about 1 µs per mat-vec (*estimated*); shared by gate and up, and by q, k, v.
- Per row block: SDOT starts from `c[b]` instead of zero and takes the raw nibbles; the two subtractions, two zeroing
  moves and one FCVT go. Integer lanes are equal to stock's, the float steps and their order are unchanged, so the
  result is the same bits (to be shown: H1).
- A55 tail in the table: an A55 holds a 16-row chunk for about 31 µs (4,096-wide rows) to 83 µs (`down`) at an assumed
  1.2 GB/s (R69 packed-hot 0.375 cycles per weight × 1.8 for the plain loop); half of that per mat-vec × 224 or 210
  mat-vecs is 4 to 7 ms.
- **Why I do not trust the count alone:** K1 and Y1b both won on one thread and lost at four in the probe's own
  thread pool (R77, R79 T1). K keeps stock's memory pattern (one row, one stream), which those two did not, but the
  only price that counts is a decode arm inside ggml's pool, like R79's R1 arm.

## 4. Part (b): the cap

### 4.1 What the cap costs, restated on device readings

- R73b's medians are 6.24 / 4.67 / 4.75 because Yi decoded at 1,785 to 2,150 in 8 of 10 runs and the other two at
  1,555. The cap is worth +0.4 / +1.0 / +1.0 tok/s to the uncapped estimate (6.6 / 5.7 / 5.7).
- A decode alone would not meet it: 32 tokens are 5 to 7 s; the first step (2 to 22 s in) lands on the bus side;
  1,555 needs three steps, 22 to 42 s of load. The 18 to 33 s prefill in front is what delivers the decode to the cap,
  and its heat is what stops the 60 s rest from releasing it.

### 4.2 Levers (*estimated*)

| lever | where | decode price, Yi / Llama-2 / DeepSeek | other effect | what kills it |
|---|---|---|---|---|
| C1: K in the prefill (the tile loop calls the same `vec_dot`; weights are in cache, so it is all compute) | runtime, A, bit-identical | none alone if the run starts capped; from a released start Llama-2's decode begins one step earlier (1,785: about 5.3 instead of 4.6) | TTFT × 0.72: 13 to 17 / 23 to 24 / 15 to 19 s; load per run −22 % | s (D1 reads it cleanly on TTFT) |
| **C2: batched in-place prefill kernel** (unpack a weight block once, N positions take 2 SDOT + SCVTF + FMUL + FMLA each: 5.4 to 5.75 vector ops per position-block against 12) | runtime, A, bit-identical if each position keeps stock's two accumulators | from a released start the decode begins at 2,419 or 2,150 on all three: **6.4 to 6.6 / 5.6 to 5.7 / 5.6 to 5.7**; from a capped start 0 | **TTFT × 0.45 to 0.5: 8.5 to 11 / 15 to 16 / 10 to 13 s**; load per run 14 / 22 / 17 s, at or under Yi's today, whose rests released 14 of 23 times in R73b and R79 and 0 of 11 in R78 | not identical to stock `--no-repack` at `-b 512` (H3); TTFT ratio above 0.7 (D2) |
| C3: prefix reuse (memo-15 Y1) | vendored llamadart; **owner decision still open** | the whole uncapped column: 6.6 / 5.7 / 5.7 | load per run 5 to 7 s; every rest releases (judgement) | the owner's reading that it flatters the cap: a user's new prompt always pays the prefill |
| C4: rest gate "released, or headroom ≤ 0.72, at most 180 s" in place of the fixed 60 s | kit protocol, **owner**; COMMON_RULES 8 already asks for a gate | Yi 6.2 to 6.5 in every run, DeepSeek 5.3 (1,785 state), **Llama-2 0** (its prefill reaches 1,555: 4 of 4 released starts) | session longer by up to 2 min per run | warm session: R78's rests never reached 0.72 |
| C5: prefill run slowly or with pauses so the decode starts cool | runtime | would also give the uncapped column | TTFT longer | **not proposed:** it moves time from the metric to the user's wait |
| C6: duty-cycled decode (pause between tokens) | runtime | a loss: speed falls with the duty, and one cap step is worth at most +18 % (1,555 → 1,785) and +4 % after | – | arithmetic |
| C7: spread work over the A55s to delay the cap | runtime | 0 on the cap: the controller follows a slow, skin-like quantity (headroom), not a core's own sensor (§1.3), so joules count, not their place; A55 joules per weight are not better (judgement, no power data) | as A55 helpers in §3 | – |
| C8: ask the system (ADPF hints, thermal API) | runtime | 0: the API reads headroom and status; it sets nothing (*source*). The kit already reads it | the runtime can predict a step from headroom | – |
| C9: lighter rest (fewer polls, touch at 12 s from the start) | kit and runtime | unknown; 17 % of one core through the rest | – | R78 lost 250 to 320 MB per wait on two subjects without touch; `mlock` is capped at 64 MiB |

- C2 and K are the same work twice: the batch kernel is K's unpack shared across positions. K first; C2 only if K's
  device arm shows the ratio transfers.
- **With K, the cap matters little:** K at 1,555 is 6.18 / 5.40 / 5.34; K uncapped is 6.90 / 6.00 / 5.98. The cap
  levers are then worth +0.6 to +0.7 tok/s together, and C2's main product is the TTFT.

### 4.3 Can the runtime raise, avoid or delay the cap?

- **Raise:** no. `scaling_max_freq` is set by the vendor's thermal service; an app has no write path and the public
  API is read-only (*source*).
- **Avoid:** only by bringing fewer joules into the decode: C1, C2 (runtime), C3, C4 (owner's protocol).
- **Delay:** the first step is harmless and the second is 12 to 32 s into a load, so a 32-token decode needs no delay
  once it starts released.

## 5. Best reachable (*estimated*; P is judgement)

| state | Yi | Llama-2 | DeepSeek | ms over 83.3 |
|---|---|---|---|---|
| R73b, stock (*device*) | 6.24 | 4.67 | 4.75 | +77 / +131 / +127 |
| K, today's protocol (Yi mostly at 1,785 to 2,150, where K reads 6.5 to 6.7; the others at 1,555) | 6.6 | 5.4 | 5.3 | +68 / +102 / +104 |
| K + C2, released starts in about half the runs (judgement) | 6.7 | 5.7 | 5.7 | |
| K, decode from a released cap (C2 in a cool session, or C3) | 6.9 | 6.0 | 6.0 | +62 / +83 / +84 |
| the same with K2 | 7.0 | 6.1 | 6.1 | |
| zero body arithmetic, uncapped | 7.8 | 6.8 | 6.8 | +44 / +63 / +65 |

- **P(12 tok/s on all three): under 0.001** on A and on A′. The bytes of the body cost 104 / 122 / 114 ms at the
  bus rate; no lever of this round touches bytes, and the UD line that did is closed.
- P(K is at or under 0.90 of stock decode time at the cap on all three): 0.55. P(under 0.95 on at least two): 0.75.
- P(any subject at 7.0 or more with everything in this file): 0.3 (Yi).
- After K the token is bus-bound at every clock state. That is the end of the compute side.

## 6. For Tom (through the lead)

### 6.1 Test list (host)

| # | test | kill line |
|---|---|---|
| H1 | K behind an environment knob on the plain path (`--no-repack`, one row, `c` and `dy` built once per activation vector): per-chunk PPL at `-ub 1`, `-ub 32`, `-b 512`, three subjects, knob on against off | any chunk differs → K is a declared change and is dropped (it has no budget case) |
| H2 | `llvm-objdump` of the shipped `libggml-cpu-android_armv8.2_2.so`: the `vec_dot_q4_0_q8_0` loop's vector ops per 32 weights, and K's in the same build | shipped stock loop at 10 or fewer, or K at 9 or more → re-price before any kit |
| H3 | C2: batched in-place prefill kernel (N = 4 or 8 positions), per-chunk PPL at `-b 512` and `-ub 32` against stock `--no-repack`; host prefill time ratio (direction only) | not identical; or host ratio above 0.8 |
| H4 | `llvm-mca -mcpu=cortex-a78` (or `neoverse-n1`) on the stock, K and K2 loops: cycles per iteration (not installed here; the NDK has none) | K ÷ stock above 0.85 |
| H5 | K2: fp16 → f32 table look-up for the weight scale; identity as H1; count of distinct scale values per subject (do they fit L1?) | more than about 4,000 distinct values in the body → table misses, drop |
| H6 | only if the owner allows C3: memo-15 T2's host half (greedy tokens identical with reuse on) | any token differs |

### 6.2 Try list (device cells; one kit, one pre-registration)

| # | cell | prediction (*estimated*) | kill |
|---|---|---|---|
| D1 | **K against stock as decode arms**, R79's design (three ABBA quads per subject, real decode in ggml's pool, 60 s rest), with the per-op profile | decode time K ÷ stock 0.87 (0.83 to 0.95) at 1,555 on each; `gate` op 0.78 (0.68 to 0.92); **TTFT ratio 0.72 (0.62 to 0.85)**, the clean reading of s | decode ratio above 0.95 on two subjects → K closed, and with it C1 and C2 |
| D2 | C2 on top of K (after D1 passes): TTFT, cap at the first decoded token, share of rests that release | TTFT ÷ stock 0.45 to 0.55; decode starts at 1,785 or above in at least half of Llama-2's runs in a session like R73b | TTFT ratio above 0.7 |
| D3 | A55 helpers (5 to 8 threads, 16-row chunks for the A55s, on only while `max4` ≤ 1,555), **only if D1 kills K** | ABBA 1.05 (0.98 to 1.09) | under 1.03 |
| D4 | instrument inside D1: chunks claimed per thread in `gate` (the X1's share) | X1 takes 0.38 to 0.42 of the chunks at the cap with stock, about the same with K | none; under 0.30 → §1.2's X1 reading is wrong and s leans to the A78 value |
| D5 | none needed for C4: `gate_ebony` and the rest polls are already recorded; it is an owner decision on the protocol | | |

### 6.3 Next questions (ranked; input to the lead, not a queue)

1. **Does K's count transfer to four threads on the phone?** D1 answers it, and its TTFT ratio gives s without the
   bus in the way. Everything else in this file is priced on it.
2. **Owner: may a claim decode start from a released cap** (C3 prefix reuse, C4 gate)? With K the answer is worth
   +0.6 to +0.7 tok/s; without K, +0.4 / +1.0 / +1.0.
3. **After K the plain path is on the bus at every clock.** Bytes per token are the only term left, and the UD line
   is closed. Is there a byte lever that has not been priced, or is this the campaign's stock to record
   (about 6.9 / 6.0 / 6.0 against 12)?
4. What the cap controller reads: no zone in the report follows it. A per-second headroom and cap trace through one
   run and its rest (already possible with the kit's fields) would give the trip and the release as numbers.
5. The head on choice A (11.5 / 5.8 / 18.6 ms, Q6_K, its own loop): the same count has not been done for it.
6. Rest cost (C9): does a rest with no polls and a 12 s touch release more often? Needs a session with both arms.

## 7. Not done, limits, sources

- No host or device run. s is a count of instructions on one compiler's output and an inference from two device
  rates; the A78's extra 1.1 cycles per block over the count are unexplained.
- The X1's "2.0 times an A78" is derived, not measured per thread.
- The uncapped column is still an extrapolation above 2,150; the model reads 1 to 2 % under the two Yi runs there.
- C2's 0.45 to 0.5 is a count, not a timing; its identity depends on keeping stock's two-accumulator order per
  position.
- Release counts come from three sessions with different starting heat; "half the runs" is a guess between them.
- The A55 plain rate (1.2 GB/s) and the 6 ms tail are estimates from R69's packed hot cell.
- Web (2026-12-05):
  - Cortex-A78 and Cortex-X1 are Armv8.2-A with dotprod and without I8MM in GCC's core table:
    <https://gnu.googlesource.com/gcc/+/33fdbbe4ce6055eb858096d01720ccf94aa854ec/gcc/config/aarch64/aarch64-cores.def>,
    <https://en.wikipedia.org/wiki/ARM_Cortex-A78>, <https://en.wikipedia.org/wiki/ARM_Cortex-X1>. No Arm TRM line was
    found; the loader's choice of `armv8.2_2` on the phone is the device evidence.
  - llama.cpp: no upstream change to the in-place `ggml_vec_dot_q4_0_q8_0` NEON loop was found; Arm Q4_0 work went
    into the repack kernels (<https://github.com/ggml-org/llama.cpp/pull/17494>,
    <https://github.com/ggml-org/llama.cpp/pull/4966>). Not a full survey.
  - Android thermal API: headroom and status are read-only; thresholds are predefined
    (<https://developer.android.com/games/optimize/adpf/thermal>). Nothing Samsung-specific was found.
- Repository: `reports/device/vollie-residency-r41-2026-12-02T2124.json`, `vollie-research-r42-2026-12-03T0023.json`,
  `vollie-research-r43-2026-12-04T1555.json`, `vollie-c3probe-r43-2026-12-04T1707.json`; `R69-result.md`,
  `R72-result.md`, `R77-result.md`, `R78-result.md`, `R79-result.md`, `R73-result.md` §7; `memo-15-next-lever.md`,
  `memo-15-work/bonnie-rebase.md`; `memo-12-work/bonnie-joins-r31.md` to `r33.md`; `android/build_cpu.sh`;
  `lab/llama.cpp-c3/ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml-cpu.c` (chunking); `docs/tuning.md`,
  `docs/runtime-knobs.md` (R18).
