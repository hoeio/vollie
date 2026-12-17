# R83 block A: why the strip kernel ran about 180x slower than the row kernel, the fix, and a per-dispatch cap (Tom, 2026-12-17)

Owner approved this work 2026-12-17 (via the lead). Sources: `reports/R83-result.md`, `prereg/R83-probe-lane.md`,
`reports/device/vollie-c3probe-r46-2026-12-16T1920.json` and its `.report.txt`, `patches/llama.cpp-c3/0027-r46-lane-probe.patch`
(strip source sha256 `4f83a0a9…`, the device's `r46 build` lines confirm it), memo-23 T32 and memo-24 kit r46 work files.
Labels: *device* = the phone's R83 file; *host* = this laptop (Apple M4 Pro, Apple OpenCL 1.2), only for function and
numerics, never for speed; *estimated* = arithmetic. Nothing here was measured on the phone. No kit was built, nothing
uploaded, nothing committed.

## 1. Root cause (short)

The strip kernel's work and memory pattern are right. Each weight byte is read once, the reads are coalesced, and nothing
is redone. The cost is in the column loop. Each kept column costs eight calls to OpenCL's `fma()` under
`#pragma OPENCL FP_CONTRACT OFF`. `fma()` must be correctly rounded, and a GPU without a fused fp32 unit runs it as a
software routine. Upstream llama.cpp's Adreno kernels never call it. Each call also waits behind two dependent loads,
the column index and then the weight. Time scales exactly with the kept-column count. **Leading cause: software `fma()`. It is not
proven on the host. R84 attributes it on the phone with three kernels that differ only in this point (§4).**
The persistent kernel (block B) used the same loop, so one launch held 32 gemvs of about 97 ms each, about 3.1 s
(*estimated*) in one dispatch. Then `clFinish` waited with no deadline.

## 2. Evidence

### 2.1 What the phone says (*device*, R83)

| cell, 11008 x 4096 | device time per launch | touched MB | GB/s |
|---|---|---|---|
| row (upstream `general`) | 881.2 to 960.0 µs (881.9 at 840 MHz) | 24.188 | 28.76 |
| strip keep 1.0 | 159.9 to 164.2 ms | 24.188 | 0.15 to 0.16 |
| strip keep 0.6 | 96.9 to 97.2 ms | 15.590 | 0.17 |
| E6 keep 1.0 / 0.6 | 158.5 to 160.2 / 96.1 to 96.6 ms | 23.348 / 14.750 | 0.15 / 0.16 |

- **Linear in kept columns:** t(0.6) / t(1.0) = 97.0 / 160.1 = 0.606 against kept 2458 / 4096 = 0.600 (arithmetic on *device*).
  Per-strip work cannot matter: every strip is non-empty at both keeps (`nonempty=128`), and E6, which adds eight table reads per
  strip, is no slower (E6's device time is 0.97 to 1.00 of the strip kernel's in every seed and pass; R83's E6/strip 1.050 is the touched-bytes formula, not this ratio). The cost sits in the per-column loop body.
- **Device time equals wall time** (163,859 µs mean device, 163,870 µs wall per launch). There is no host sync and no re-upload
  counted as kernel time: buffers are made once per shape, and the time is the kernel's own (profiling START to END).
- **Numerically right** (`max_err_hw_rms` at most 3.3e-6), so the loop computes the right thing, slowly.
- R75's naive `q4n` kernel (one work-group per row, byte loads, no `fma()`, x from global memory) ran at 1.83 GB/s (*device*).
  The strip kernel has coalesced loads and still runs 12x slower than that kernel.

### 2.2 Work per launch: strip against row (*estimated*, arithmetic on the source)

| | row | strip (R83) |
|---|---|---|
| weights per launch (11008 x 4096, keep 1.0) | 45.09 M | 45.09 M (= M x kept) |
| bytes per launch | 24.19 MB | 24.19 MB (4 B per column per 8 rows + 16 B scales per strip per 8 rows) |
| work items | upstream's shape | 1,408 x 4 = 5,632 (5,504 useful; the 128 clamped items repeat the last 8 rows, 2.3 % on this shape, 0 on 4096 x 11008) |
| column iterations per item | n/a | 32 strips x 32 = 1,024 (keep 0.6: about 614) |
| loads per iteration per item | n/a | `col[i]`, `xk[i]` (uniform), then `q[col*NP+p]` (4 B, 64 lanes contiguous = 256 B), dependent chain index → weight |
| `fma()` calls per launch | 0 (`+=` under `-cl-mad-enable`) | 45.09 M (8 per iteration) |
| device time per weight | 19.6 ps | 3.55 ns (x 181) |

Candidates from the brief, checked against the source:

| candidate | finding |
|---|---|
| serial or redundant loop over rows or columns | no: each (row, kept column) is visited once; 2.3 % clamped duplicates on 11008 rows |
| launch shape leaving lanes idle, or every item redoing the matrix | no: all 64 x 4 lanes of each group work on disjoint rows and strips; global {ceil(NP/64)*64, 4}, local {64, 4} |
| uncoalesced or strided reads | no: adjacent lanes read adjacent `uint`s (weights) and adjacent 16 B (scales); `col`/`xk` are uniform broadcasts |
| local memory or barrier misuse | no: one 6 KB reduction and one barrier per item, after the loop |
| host sync or re-upload counted as kernel time | no: profiling device time = wall time, buffers made once |
| `fma()` under `FP_CONTRACT OFF` | **yes, the leading candidate:** 8 strict `fma()` calls per column iteration (`clang -emit-llvm` of the source: 8 calls to the builtin `_Z3fmafff` in the loop, *host*). Upstream llama.cpp has 182 OpenCL kernel files: 0 call `fma(`, 23 call `mad(` (*host*, grep of `ggml/src/ggml-opencl/kernels`) |
| one load in flight per item | contributes: index load → weight load, no unrolling |
| persistent kernel's atomics and termination | §2.4 |

**A latency-only model falls short (*estimated*).** Take about 1 µs per column iteration for the index and weight chain, so
1,024 iterations come to about 1 ms per wave. There are 88 waves of 64. With 3 to 24 waves resident on the 3 compute units,
that gives about 4 to 30 ms per launch. The measured 160 ms needs a per-column ALU cost 5x to 40x above that, and a
software-emulated fused multiply-add fits it. It could also bloat registers, which lowers occupancy and exposes the latency.
I cannot see the Adreno ISA from here. Whether this driver reports a fused fp32 unit (`CL_DEVICE_SINGLE_FP_CONFIG` bit
`CL_FP_FMA`) is unknown; R83 did not print it. I make no claim about it from memory.

**Why the host counts missed it.** T32's count (memo-23, *host* clang IR) counted each `fma()` call as one operation. Its
prediction of kg 1.056 was right about bytes and op count and blind to the cost of one op. The kit r46 host gates ran on
the Apple GPU, which has a hardware fma (host `single_fp_config=0xbe`, FMA bit set). There the same kernel took 9.4 µs a
launch (*host*), which says nothing about the phone.

### 2.3 Block A did not hang; it ran out of time (*estimated*, from the *device* per-launch times)

Per shape and seed: 2 passes x 220 launches x (0.88 + 161 + 97 + 159 + 96 ms) = 226 s. Seed 1 + A2 (11 s) + seed 2 + seed 3
pass 1 ≈ 576 s, close to the 600 s block limit. The live file ends at seed 3 pass 1, `e6 0.6`, which matches. All of block A
would have taken about 1,360 s if shape 4096 x 11008 ran at similar launch times. About 1,760 dispatches of 96 to 164 ms per
shape and seed held the GPU, and the screen corruption and "System UI not responding" came from these.

### 2.4 Block B (persistent kernel): why it hung

- The child printed 4 lines (builds, setup, alloc) and no `rep` line, so it stopped in repeat 0 (order L, P, N). L is 32
  ordinary launches of about 97 ms each, and every one has a 2 s event deadline. **P and N are the only multi-second single
  dispatches of the round:** 32 groups x about 97 ms ≈ 3.1 s each (*estimated*). Every 96 to 164 ms dispatch of block A finished.
- P (joiner form): the joiner's 2 s watchdog sets the abort flag. The kernel acts on it only at a group boundary, in the go-wait.
  After `spin_ev`'s 2 s deadline the host calls `clFinish(qp)` **with no deadline**.
- N (no-wait form): the go flag is preset, so the kernel never reads the abort flag and runs its full 3.1 s. Again `clFinish`
  has no deadline.
- The in-kernel poll cap is 2^22 = 4.2 M polls of an all-SVM-devices atomic. It is a count, not a time, so it bounds nothing
  useful.
- So the most likely chain is a dispatch of several seconds followed by an unbounded `clFinish`. Either the driver's GPU-hang
  handling hit a dispatch that long and the wait never completed, or a work-group spun on SVM polls. The file cannot tell
  these apart. I recall a 2,000 ms command timeout in the msm KGSL dispatcher, but I have not checked it against this phone's
  kernel (5.4.274-qgki), so it is not a finding. The fix removes every path: §3.

## 3. Fix: `patches/llama.cpp-c3/0029-r84-strip-fix.patch`

480 lines, sha256 `a6a3b452370bb00235aad879d9688273dfb48c0b9728847293955ff7a65462b3`. It changes only
`src/llama-vollie-probe.cpp` and applies after 0027 (kit r46's series + 0029; checked with `git apply`, and the result equals
the work tree `lab/llama.cpp-c3r84`). 0028 touches only `src/llama-context.cpp`, so the two are independent.

**Knobs (all off by default):** `VOLLIE_C3_R46_V2=1` (needs `VOLLIE_PROBE=1` and `VOLLIE_C3_R46_PROBE=1`) switches blocks
r46a, r46b (and its child), and r46c to the v2 kernels and the cap. `VOLLIE_C3_GPU_CAP_MS` sets the cap (default 16). The child
process inherits both. With `VOLLIE_C3_R46_V2` unset, every r46 block builds and launches exactly kit r46's kernels.
*Host* check: r46a's `num` lines are identical to kit r46's host gate file (`tom-r46-host-r46a.txt`), with no new line types.

**Kernels (v2).** They share one header, `HDR2`, and differ from R83's sources in two places only:
1. `mad()` in place of `fma()` in the column loop. That is the native multiply-add, as upstream uses.
2. The column loop is unrolled by 4: the `col` and `xk` loads of four columns and their four weight loads come before the
   arithmetic, so four weight loads are in flight per item.

Layout, kept list, work split, half product, column order of accumulation and reduction are T32's. Kernels and *host* source
hashes:

| kernel | name | sha256 of the built source (*host* build line) |
|---|---|---|
| strip v2 | `kernel_gemv_strip2_q4_0_f32` | `51abc9a9e84c1000238fdeee5420be0c1148b2e808f932a5a2d0ee1173f99d7b` |
| E6 v2 | `kernel_gemv_strip2_e6_q4_0_f32` | `9cb14aeba179eacf9c4672b815a15227f4732ac7125450d180ac29069c9b95d1` |
| persistent v2 | `kernel_strip2_persistent` | `a1986e635ba4bbbd867dfd51164202b01f983c0ce0682c9b63abb1c0aeadd0bb` |
| r83m (attribution: R83's strip source with `fma(` → `mad(`, nothing else) | `kernel_gemv_strip_q4_0_f32` | `061d3661196f39de5b34ed7bf3747049231d6a283c86f5658121e11f28a9ea1a` |
| r83 (R83's strip, unchanged) | `kernel_gemv_strip_q4_0_f32` | `4f83a0a913c7bc2f9e21dc5a5fb223aa4d5c8135b75bdb962bcd631f0d717b9c` |

**Block A with v2.** Cells are row, strip 1.0 and 0.6, E6 1.0 and 0.6, then `r83m` 0.6 and `r83` 0.6, each behind the cap.
New lines:
- `r46 a v2`: cap, `single_fp_config`, `fp_fma`.
- `r46 a kinfo` per kernel: `private_b`, which is the spill and stack signal, plus `wg_max` and `local_b`.
- `r46 a pf` per cell: the pre-flight.
- `r46 a cap` per timed cell: `batch`, `max_us`, `trip`, `hang`, `void`.

The `num` line now also gives `diff_vs_strip` for `r83m` and `r83`. The existing `cell` line format is unchanged. A2 runs only
if 8 x the measured largest strip-0.6 launch is within the cap, because A2 queues 8 launches per wait. Otherwise it prints
`r46 a2 skipped=cap`.

**Block B with v2.**
1. Pre-flight per shape, then one full launch per shape.
2. `ngroups` = the largest even number ≤ 32 with ngroups x (slower launch) ≤ 0.75 x cap. Fewer than 2 makes the block void
   (`r46 b void=cap`).
3. Poll cap 2^16, joiner watchdog 0.1 s.
4. Every wait has a deadline. A missed one, even after the abort flag, prints `r46 b hang at=…` and the child calls `_exit(4)`,
   so the driver frees the stuck queue with the process. The parent's 120 s child timeout stays as a backstop.
5. A persistent dispatch above the cap stops the block (`r46 b cap … trip=1`).

**Block C with v2** only switches to the strip v2 kernel. It has no cap of its own, so rerun it only after A has shown v2 inside
the cap.

## 4. The per-dispatch cap (UI safety)

The GPU is not preempted inside a dispatch. R83 shows what a 100 to 160 ms dispatch does to the display. Since the kernel cannot
stop itself, the rule is enforced from the host before and between dispatches:

1. **Pre-flight before any full-size dispatch.** Two dispatches run over a prefix of the kept list. Stage 1 is the first
   non-empty strip, about 1/128 of the columns at K 4096. If its projection lies between the cap and 16 x the cap, stage 2 runs
   over 1/16 of the columns. Stage 1 over-states a latency-bound kernel: on the host it projected 92 to 377 µs where the real
   launches took 4 to 44 µs. Without stage 2, K 11008 (x344) could trip a healthy v2. Projection = the faster dispatch's time x
   kept / its columns, linear as R83 showed. If the projection is above the cap, the cell is void and not launched at full size.
   The largest pre-flight dispatch is about 1/16 of a full one. For R83's kernel that is about 10 ms (*estimated*).
2. **Batches inside the cap.** The timed loop queues at most floor(cap / projection) launches (1 to 20) before a host wait.
   Each wait has a 2 s deadline (`spin_ev`). Every launch's device time is read, and one above the cap stops the cell
   (`trip=1`, void). `wall_us` in v2 includes the host waits between batches; the scored `dev_us_p50` is unchanged in meaning.
3. **When it trips:** that cell is void (`void=1`), other cells and blocks go on, and the block returns normally, with no hang
   and no 600 s wait. A missed deadline (`hang=1`) stops the rest of block A, which still returns. In block B the child exits.
4. **Persistent kernel:** sized to fit 0.75 x cap in one dispatch (§3). If the launched kernel is too slow for even 2 groups,
   B is void before any persistent dispatch.

Proposal for R84's pre-registration (the lead's call): a tripped or hung cell is void, not a kill. Expect `r83` and probably
`r83m` to trip at pre-flight on the phone. Their `pf_us` x kept / `pf_cols` is then the attribution measure, from a dispatch of
at most about 1/16 of a full one. One more thing is unknown: whether 16 ms dispatches separated by host waits are enough for the
compositor. Only the owner's screen can answer that, so the cap is a knob.

## 5. Expected strip time after the fix (*estimated*)

- **If `fma()` emulation is the cause** (`r83m` fast, `fp_fma=0`): v2's per-weight work equals the row kernel's dequantisation
  (bit extract, subtract, int→half, half multiply, half→float, multiply-add). On top of that it reads two uniform values per
  column. Strip v2 on 11008 x 4096: **keep 1.0 about 0.9 to 2.0 ms, keep 0.6 about 0.6 to 1.3 ms**. That gives kg (keep 0.6) =
  t / (0.881 ms x 0.6) ≈ **1.1 to 2.5, centre about 1.5**, against R83's prior centre of 1.15. The upstream row kernel is tuned
  (subgroup broadcast of x, image reads); the strip kernel repeats uniform index and x loads per lane, and has only 22
  work-groups of 256. On 4096 x 11008 there are only 8 work-groups (32 waves), so kg may be higher there, up to about 3.
- **If `r83m` is as slow as `r83`:** `fma()` is not the cause. Then `private_b > 0` would point at private-memory spills (the
  float8 accumulator). If neither shows, the cause is still open, and v2's unrolling is the only other change to compare.
- **What only the phone can tell:** `fp_fma`; each kernel's private memory; v2's device time and kg at both shapes and keeps;
  how `r83m` compares with `r83` (attribution); the A2 bus sum with v2; the persistent kernel's group count under the cap and its
  join cost; whether a dispatch of several seconds is killed by the driver (no longer exercised); and whether 16 ms
  dispatches keep the UI clean.

## 6. Host checks run (*host*, Apple M4 Pro, Apple OpenCL 1.2, `-DHOST_SHIM -DHOST_FLAGS`; functional and numerics only)

Build: `lab/llama.cpp-c3r84` (= `lab/llama.cpp-c3r46`'s tree with 0029; `diff -rq` shows only the probe file), `build-h84t`
with `-DVOLLIE_R46_HOST_TEST`, driven by `lab/c3/probe_host.py`. Raw outputs are in the session scratchpad, not committed.

| check | result |
|---|---|
| r46a with v2, default cap: numerics against the float64 half-rounded reference (R83's rule, 1e-4) | 36 of 36 `num` lines ok (2 shapes x 3 seeds x strip 1.0/0.6, E6 1.0/0.6, r83m, r83; no row kernel on the host); largest `max_err_hw_rms` 4.85e-6 |
| E6 v2 against strip v2 | 0 differing elements in 12 of 12 (2 shapes x 3 seeds x 2 keeps) |
| r83m against strip v2 (the unroll changes no bit) | 0 differing in 6 of 6 |
| r83 (fma) against strip v2 | 3,521 to 9,224 elements differ (Apple's `mad` is not its `fma`); both inside the rule. Not a gate: R83 checked a rule against the reference, not identity with R83's kernel |
| r46b_c with v2: persistent and no-wait against launched | 0 differing in 10 of 10 repeats, exit 32/32, watchdog not fired; ngroups 32 (host launches are µs) |
| cap paths | cap 5 µs: every cell trips at pre-flight, no full launch, A2 skipped; cap 20 µs on B: `void=cap`, err -3001, block returns; cap 60 µs: stage 2 runs (projections 16 to 33 µs), no trip; cap 40 µs: in-run trip fires (`batch=1 max_us=40.7 trip=1 void=1`) and the block continues |
| v2 unset: r46a `num` lines | identical to kit r46's host gate file |
| knobs unset: probe | `r46a -> -1` (returns off) |
| `hang` paths (`EV_DL`, child `_exit(4)`) | **not exercised** on the host (nothing hangs here) |
| perplexity identity, 0029 build with every knob unset (`tom_r84_ppl.sh`, Llama-2 Q4_0, 10 chunks, settings as kit r46's) | identical per chunk at `-b 512`, `-ub 32`, `-ub 1` (§6.1) |

### 6.1 Perplexity identity (*host*)

Build `lab/llama.cpp-c3r84/build-h84`, with CMake cache values equal to kit r46's `build-h46` for `GGML_NATIVE`, `GGML_METAL`,
`GGML_BLAS`, `GGML_CPU_KLEIDIAI`, `GGML_CPU_ARM_ARCH` and `CMAKE_CXX_FLAGS`. Every r46 and 0029 knob unset. The 0029 values are
compared with kit r46's logs (`lab/c3/logs/r46/r46-*.log`). Output is in `lab/c3/logs/r84/` (`cmp.txt`). **Per-chunk values are
identical at all three settings:**

| setting | chunks | per-chunk [1] ... [10] (0029 = r46) | final |
|---|---|---|---|
| `-b 512` | 10 | 5.7842 6.3194 6.9958 7.9796 8.1223 7.9150 8.0242 8.1743 8.6467 8.9717 | 8.9717 +/- 0.50226 |
| `-ub 32` | 10 | 5.7842 6.3194 6.9958 7.9796 8.1223 7.9150 8.0242 8.1743 8.6467 8.9717 | 8.9717 +/- 0.50226 |
| `-ub 1` | 10 | 5.8076 6.3522 7.0161 8.0064 8.1424 7.9327 8.0374 8.1833 8.6556 8.9812 | 8.9812 +/- 0.50273 |

The first `-ub 1` run was stopped at 3 chunks by the session's 1-hour background limit. The rerun produced all 10 chunks, and
its first 3 match the stopped run's. The laptop was busy with other jobs, so no host time from these runs means anything.

No host time in this file is a phone number. Host device times (4 to 44 µs a launch) only show that the code runs.
