# Campaign 3 patch series for llama.cpp

Base: the campaign 2 phone runtime of kit r28, i.e. `620d2225c` + `../llama.cpp/0001` to `0003` + `../llama.cpp-c1-olmoe/0001`
to `0012`, applied in that order (campaign 3 starts from campaign 2). Every lever is off unless its environment variable
is set.

```sh
for p in patches/llama.cpp/0*.patch patches/llama.cpp-c1-olmoe/0*.patch patches/llama.cpp-c3/0*.patch; do git -C <llama.cpp at 620d2225c> apply "$PWD/$p"; done
```

## 0001-probe.patch: device probes P1, P2, X1, X2 (no numerics change)

New file `src/llama-vollie-probe.cpp` in libllama, built with `-march=armv8.2-a+dotprod+fp16` on arm64 (a stub that returns
-1 elsewhere); `src/CMakeLists.txt` lists it. Design: `campaigns/03-dense15-5pct/reports/memo-02-host-screens.md` §6.

| knob / call | meaning |
|---|---|
| `VOLLIE_PROBE` | unset, empty or `0` = off: `llama_vollie_probe` returns -1 and does nothing |
| `int llama_vollie_probe(const char * block, const char * dir, char * out, size_t cap)` | runs one block (`p2`, `x1`, `x2`, `p1`; `dir` = folder for P1's scratch file) and writes one `c3-probe:` line per cell into `out`; returns the bytes written, -1 off, -2 unknown block |

Nothing in the graph, the kernels or the model path calls the probe, so with the knob unset or set the per-chunk PPL is
the r28 runtime's. Checked (*host*, Mistral-7B-v0.3 Q4_0, `llama-perplexity` running values): identical to the r28
runtime and to stock `620d2225c` at `-b 512` and `-ub 32` (4 chunks) and `-ub 1` (2 chunks), and with `VOLLIE_PROBE=1`
at `-b 512`. The probe itself was run on the host (functional test only; host numbers mean nothing for the phone).
Parser: `tools/c3_probe_parse.py` (`--selftest`).

## 0002-d-rows.patch: D2 rows and D3 header of memo-05 §4 (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (on 0001). Still off unless `VOLLIE_PROBE` is set, and nothing outside the file
calls it. Design: `campaigns/03-dense15-5pct/reports/memo-05-y1-column-kernels.md` §3, §4; kernels as
`tools/c3_colkern_bench.c` (memo-05 work file `tom-host.md` T1, T2, E6).

| call / block | what it adds |
|---|---|
| every block (and the new block `hdr`, header only) | D3 `hdr` lines first: `props` (the readable `ro.lmk.*`, `persist.device_config.lmkd_native.*`, `ro.config.low_ram`, via `__system_property_foreach`; `n=` count), `zram` (`/sys/block/zram0/disksize`, `mm_stat`, legacy `mem_used_total`, `/proc/swaps` line 2), `psi` (`/proc/pressure/memory`, `/proc/pressure/cpu`, one line per `some`/`full`), `mem` (`/proc/meminfo`), `vm` (swappiness, min_free_kbytes, watermark_scale_factor, extra_free_kbytes, the old in-kernel LMK minfree). A source that cannot be read prints `e<errno>` (PSI: `errno=<n>`) |
| `p2` (at its end) and the new block `p2d` (D2 alone) | an identity line on the phone (K1 at keep 1.0 and 0.6, Y1b, Y1b on a row list, each `memcmp` against the stock 4x4 gemv), then one `p2d` line per cell on cpu 4 (one pinned A78), single thread, 1 s warm-up + 2 s measured: inputs 4096 (gate/up) and 14336 (down); hot (one matrix of about 260 to 290 KB, inside the A78's 512 KB L2) and cold (1024-row matrices walked through a 512 MB arena); kernels stock, K1 at TR 128 at keep 1.0 / 0.65 / 0.60 (not hot on 14336: one 128-row tile is 1 MB), Y1b (dense), and Y1b on a sorted half-kept row list (4096 inputs, 2304 B rows; Qwen2.5's are 2016 B) |

Each `p2d` line prints `k` = ns per touched weight ÷ the stock ns per weight of the same shape and regime (the mean of a
stock cell run before and one run after the group, `drift` = after ÷ before), and `t_vs_stock` = k × d, the time against
dense stock. D2 adds about 70 s to `p2` (*host* functional run: 69.5 s).

Checked (*host*, Mistral-7B-v0.3 Q4_0, `llama-perplexity -c 512 -t 8`, knob unset): running values identical to stock
`620d2225c` at `-b 512` and `-ub 32` (4 chunks) and `-ub 1` (2 chunks). The new code compiles with the NDK (API 28,
`-march=armv8.2-a+dotprod+fp16`). Blocks `hdr` and `p2d` ran on the host as a functional test (identity lines all 1;
host timings mean nothing for the phone). Parser: `tools/c3_probe_parse.py` (`--selftest`) reads `hdr` and `p2d`.

## 0003-r72-rows.patch: kit r32 rows for R72 (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (on 0002). Still off unless `VOLLIE_PROBE` is set, and nothing outside the file
calls it. Plan: `campaigns/03-dense15-5pct/reports/memo-08-work/clyde-r72-plan.md`; build notes and limits:
`memo-08-work/tom-r32-build.md`. Kernels K1, K1m, k1m4 as `tools/c3_k1v_bench.c`.

| block | what it runs |
|---|---|
| `a` | R69's p2 read and q4x4 anchors on 4-6, 7+4-5, 4-7 (R69 timing) |
| `l1` | K1 / K1m / k1m4 at keep 1.0, 0.666, 0.65, 0.60, 0.58, 0.50, widths 4096 and 11008, hot and cold, on cpu 4 and cpu 7; stock before and after each group; identity lines first |
| `l23` | 3 and 4 big cores: read, q4x4 and ggml Q4_0 gemv, cold and per-thread hot slices |
| `l4` | one layer of real shapes per subject (Yi-1.5-6B, Llama-2-7B, DeepSeek-7B), stock vs rule (k, v stock; others K1 / K1m), 3 core sets, ABBA, plus a ggml stock layer |
| `l5` | ggml gemv cost of 10 weight types (Q4_0 twice) at 4096 and 11008, hot and cold |
| `l6` | graph barrier cost: chains of 617, 579, 225 nodes on 4 core sets, plus a spin barrier |
| `l7` | Q6_K and Q8_0 output head at vocab 64000, 32000, 102400 |
| `x2` | r29's X2 rows, then a retry built with `-cl-opt-disable` (`x2r`), and an `x2info` line (driver, versions, extensions) |
| `anon34`, `anon42` | 3.4 GB and 4.2 GB of anonymous memory, filled and read back, with faults, swap and RSS |

Every measured cell prints its clock range sampled during the measurement, a ramp check (`ramp_s`, `ramp_ok`, the
policy's max), and per thread CPU time over wall time, involuntary and voluntary context switches and the
`sched_getcpu` off-core count. Checked (*host*, Llama-2-7B Q4_0, `llama-perplexity -c 512 -t 8`, knob unset): running
values identical to stock `620d2225c` at `-b 512` and `-ub 32` (4 chunks) and `-ub 1` (2 chunks). Compiles with the NDK
(`-Wall -Wextra` clean). All blocks ran on the host as a functional test (identity lines all 1; host timings mean nothing
for the phone). Parser: `tools/c3_probe_parse.py` (`--selftest`).

## 0004-pin-guard.patch: placement guard for the c2 pool's workers (no numerics change)

Changes only `ggml/src/ggml-cpu/ggml-cpu.c` (on 0003; it extends c1-olmoe 0010's `ggml_c2_thr_begin`). Off unless set;
placement only (same nth, chunking and kernels). Design and checks: `campaigns/03-dense15-5pct/reports/memo-09-work/tom-host.md` §2.

| knob | meaning |
|---|---|
| `VOLLIE_PIN_GUARD=<us>` | (> 0; Linux; pool graphs, `VOLLIE_POOL=1`, with a `VOLLIE_CPUMASK` entry for the thread) at each graph start, after the mask check: if `sched_getcpu()` is not in the thread's mask (R72: affinity read back as asked, thread on cpus 0-3), re-pin in two steps (mask + current cpu, then the mask, so the kernel migrates it) and spin, re-pinning every 50 us, until on a wanted cpu or `<us>` have passed. At graph end the cpu is read again and an off-mask thread is counted. Unset or 0: nothing runs |
| `VOLLIE_PIN_WARM=<us>` | (default 0) after a recovery, spin that long on the new cpu |
| `GGML_C2_IO=1` | per prompt with the guard set, one `c2-pin` line: `w<i>=<graphs checked>:<off at start>:<recovered>:<failed>:<us in guard>:<off at end>` |

Checked (*host*, Llama-2-7B Q4_0, `llama-perplexity -c 512`, running values): identical to the series without 0004 at
`-b 512` and `-ub 32` (4 chunks) and `-ub 1` (2 chunks), knob unset and set, on macOS (guard compiled out) and on arm64
Linux (Docker, guard running). Compiles for Android with 0 warnings in `ggml-cpu.c`. Not run on the phone.

## 0005-x3-gpu-probe.patch: kit r34 x3 blocks for R74, the GPU lane probe (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (on 0003; it does not touch 0004's file and applies with or without 0004). Still
off unless `VOLLIE_PROBE` is set, and nothing outside the file calls it. Design: `campaigns/03-dense15-5pct/reports/memo-09-work/tom-host.md`
§1.5; build notes, checks and limits: `memo-09-work/tom-r34-build.md`. Kit r34 is built from 0001, 0002, 0003 and 0005
(0004 is not in it).

| block | what it runs |
|---|---|
| every x3 block | `x3 cond` lines first (THP mode, every `/sys/class/devfreq` node, the kgsl clock), then `x3 info` (device, driver, `-cl-std`, A6x, E031) |
| `x3b` | upstream's `gemv_noshuffle_q4_0_f32.cl` and `_spec.cl` (embedded verbatim, sha256 printed) compiled by `libvollie_clc.so` in a child process with upstream's option strings (general; specialised 4096x4096, 4096x11008, 11008x4096), a `-cl-opt-disable` retry when the child crashed or timed out, the compiler log; the binary loaded in-process (create / build / kernel error codes, work-group limits); identity against a float64 reference on six kernel-shape pairs |
| `x3g` | GPU alone, hot and cold (512 MB ring), 4 shapes plus the general kernel on 11008x4096: GB/s, G weights/s, device GB/s; launch + finish round trip at 512, 1024, 2816 and 4096 rows; one layer per subject (Yi, Llama-2, DeepSeek) over a 4-layer ring, finish per layer and per launch |
| `x3c` | ggml Q4_0 gemv on 4-7 (cold, 604 MB) and the GPU (11008x4096 cold) alone and together, ABBA, the GPU fed from a thread on 0-3; row split of 11008x4096 at GPU share 0.25 / 0.35 / 0.50 against the CPU alone, ABBA |
| `x3r` | 0.9 GB of GPU buffers held and read by the GPU while 3 A78 read a 2.6 GB anonymous arena for 15 s, with faults, MemAvailable, swap and RSS per pass |

Timed arms print the CPU policies' clock range against scaling and hardware max, the kgsl GPU clock range, thermal
headroom (AThermal) and per-thread `thr` fields of every thread pinned to one cpu of 4-7 (from `/proc/self/task`, so ggml's
workers get the parser's M / U / P / C labels). Checked (*host*): with the knob unset the probe returns -1; the Android
build of libllama recompiles only `llama-vollie-probe.cpp.o` (559 of 560 objects byte-identical to the 0003 build), and the
CPU module ships byte-identical from kit r33. All four blocks ran on arm64 Linux (Docker) against PoCL as a functional
test; identity passed on all six pairs there with a host-only scale shim (`VOLLIE_X3_HOST_TEST`, never set in a kit).
Parser: `tools/c3_probe_parse.py` (`--selftest`).

## 0006-x3-emu.patch: host emulation of the Adreno Q4_0 gemv's arithmetic (declared numerics change, host check only)

Changes `ggml/src/ggml-cpu/ggml-cpu.c`, `repack.cpp` and `kleidiai/kleidiai.cpp`, adds `ggml/src/ggml-cpu/vollie-x3emu.h` (on 0005; applies with or
without 0004). For memo-12 T-N1, the perplexity check of the GPU lane; not meant for a kit. Results and design:
`campaigns/03-dense15-5pct/reports/memo-12-work/tom-numerics.md`.

| knob | meaning |
|---|---|
| `VOLLIE_X3_EMU` | unset, `0` or any other value = off. `1` or `2`: every `MUL_MAT` with Q4_0 weights and f32 activations, at any batch size, computes each output as upstream's `gemv_noshuffle_q4_0_f32.cl` / `_spec.cl` do: `((q & 0xF) - 8) * d` rounded to half, times the f32 activation (no Q8_0), summed in f32 into four partials (block index mod 4, weights in order inside a block), then `((p0 + p1) + p2) + p3`. `2` = multiply and add rounded separately (reproduces R74's six device identity lines to every printed digit); `1` = fused multiply-add. With the knob set, the repack buffer type declines Q4_0 so the weights stay plain (Q6_K and the other types repack as before) |
| `VOLLIE_X3_EMU_Q6K` | same values, for Q6_K weights (the output head): upstream's `gemv_noshuffle_q6_k_f32.cl`, same work split and reduction; its weight is `((q - 32) * sc) * d` in f32 (the kernel promotes to float before the scales, so nothing is rounded to half). The repack buffer type then declines Q6_K. Independent of `VOLLIE_X3_EMU` |
| (KleidiAI builds) | with either knob set, KleidiAI's buffer type also declines the emulated type, so the emulation runs on a KleidiAI build too (syntax-checked only; no KleidiAI build was run) |

Self-check: `tools/c3_x3emu_check.c` (the NEON tile equals the scalar reference bit for bit, Q4_0 and Q6_K; the Q6_K unpack
follows ggml's `dequantize_row_q6_K` order; the Q4_0 reference replays R74's x3 identity lines). Knob unset: per-chunk PPL identical to the stock build at `-b 512`, `-ub 32` (4 chunks) and `-ub 1`
(2 chunks), Llama-2-7B and Yi-1.5-6B (*host*).

## 0007-x4-join-probe.patch: kit r35 x4 blocks for R75, the GPU join cost (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (on 0005; independent of 0004 and 0006). Still off unless `VOLLIE_PROBE` is set,
and nothing outside the file calls it. Design: campaign 3 memo-12 work (`bonnie-joins.md` §5, `ebony-joins.md` §7.1); line
formats, checks and limits: `campaigns/03-dense15-5pct/reports/memo-12-work/tom-r35-build.md`. Kit r35 is built from 0001,
0002, 0003, 0005 and 0007.

| block | what it runs |
|---|---|
| `x4i` | `CL_DEVICE_EXTENSIONS` in full, SVM capabilities, `CL_DEVICE_RECORDABLE_QUEUE_MAX_SIZE` (qcom), optional entry points; compiles the four upstream kernels (x3b's clc child) |
| `x4a` | launch timeline on the profiling queue: 8 x 2816x4096 then one `clFinish`, one Llama-2 layer (7 launches), the 8 with `clFlush` after each; every event's QUEUED / SUBMIT / START / END; launcher on 0-3 and cpu 4 |
| `x4b` | the x3 round trip at 2816 rows from 0-3, cpu 4, cpu 7 (0.5 s spin to full clock) x wait by `clFinish`, `clFlush` + event status spin, `clFlush` + `clWaitForEvents` |
| `x4f` | launch-ahead behind a user event set 1 ms after the enqueue; round trip with 2 `SetKernelArg` calls instead of 15 |
| `x4c` | stacked gate‖up (22016x4096) and q‖k‖v (12288x4096) on the general kernel: identity and cold rate against 11008x4096 and 4096x4096 |
| `x4d` | recordable queue (`cl_qcom_recordable_queues`): a Llama-2 layer recorded and replayed against sync1, in a child process |
| `x4e` | persistent kernels in child processes: CPU-to-kernel flag round trip, kernel-to-CPU counter (each with 1.x atomics on a mapped `ALLOC_HOST_PTR` buffer and on fine-grain SVM, and with C11 acquire / release atomics on fine-grain SVM), a looped row-claiming gemv |
| `x4m` | upstream's multi-column gemv `kernel_gemv_noshuffle_q4_0_f32_mc3` on 11008x4096 cold at 2, 3, 4 columns against the one-column kernel (identity per column, ABBA); then CPU (ggml Q4_0, 4-7) and GPU together at two columns, at one column, and mixed (CPU one column, GPU mc3 four columns, three if four fails), x3c's ABBA on the profiling queue |
| `x4s` | row split of the fused [gate;up] at batch 1, GPU share 0.20 to 0.60: launch from cpu 4, `clFlush`, CPU rows, event spin; R74's feeder mode at 0.25; then the hand-off of one join (input in, output out) by write/read, map/unmap, `ALLOC_HOST_PTR` map/unmap and kept-mapped `ALLOC_HOST_PTR` |
| `x4r` | residency with 1.5 GB of GPU buffers beside a 2.6 GB anonymous arena (as x3r) |

Small changes to 0005's code, none visible to the x3 blocks' numbers: `Out` can tee every line to a `FILE *` (child
processes only, `VOLLIE_PROBE_TEE=1`); `run_clc`'s spawn/timeout part is `run_proc` (same behaviour); `launch()` takes an
optional wait list; `make_wset()` takes the number of x columns (default 1); `alone()` returns its GB/s; `res()` takes the GPU GB and the line tag; the x3 info line is `info()`; `GClk`
falls back to `devfreq/cur_freq` and `clock_mhz` when `gpuclk` is unreadable and prints `src=`. Riders on every x4 block: `x4 therm` (Android thermal status, kgsl `thermal_pwrlevel`) before and after; `gpu_max_mhz=` in the launcher tail and in `x4 res pass` (an appended field, also in x3r's line); x4i runs a child `x4k_c` that prints `x4 kai` (the KleidiAI primary Q4_0 kernel from ggml's log, the CPU's HWCAP features). `Therm` also resolves `AThermal_getCurrentThermalStatus`. The child process is
`libvollie_x4c.so`, built from `tools/c3_x4child.c` (a loader: it opens libllama.so and calls the probe entry).
Checked (*host*): `clang -fsyntax-only -Wall -Wextra` clean on macOS; Android build without new warnings, libllama only
recompiled; every x4 block ran on arm64 Linux (Docker, PoCL) as a functional test, including the child processes.

## 0008-x4f-fix.patch: kit r36 for R75 amendment 1, the x4f hang fix (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (on 0007). Still off unless `VOLLIE_PROBE` is set. Cause: R75's x4f spun 2.5 h in its
`gate` arm on the phone. The gated command was flushed before its user event was released and not flushed after, and the
event spin had no deadline. Under a host emulation of "a released command is not submitted until the next flush" (an OpenCL
shim on PoCL), r35's x4f hangs and r36's completes. Details: `campaigns/03-dense15-5pct/reports/memo-12-work/tom-r36-build.md`.

| change | where |
|---|---|
| `clFlush` right after `clSetUserEventStatus` | x4f gate arm |
| every event spin (`spin_ev`) gives up after 2 s with err -2001 | x4b / x4f `rt` waits, x4f gate and plain, x4s lead joins, x4s hand-off |
| the same deadline on x4s feeder mode's wait for the feeder | x4s (x3's split is unchanged) |
| rtcell's 100 profiled calls stop at the first deadline | x4b, x4f `rtargs` |
| a deadline stops its x4f mode (gate: one more `clFlush`, `flush_recovered=`); `x4 la` gains `dl= stopped_at= flush_recovered=` | x4f |
| `x4 la nf`: three gated launches released without a flush (2 s), then flushed (2 s): tests the cause on the device | x4f, after the gate/plain arm |
| `x4 dl blk= n=`: the block's deadline count | every parent x4 block |
| parent x4 blocks also write every line to `<dir>/x4-live-<blk>.txt` as it is printed (the app keeps it if the block hangs) | every parent x4 block |
| `x4 pin cpu4= .. cpu7=`: can the thread pin to each big cpu at idle (R75's x4b cpu 7 cells ran on cpu 4) | x4i |

The x3 blocks and every block's cell order and timing windows are unchanged. Kit r36 is built from 0001, 0002, 0003, 0005,
0007, 0008.

## 0009-r37-cells.patch: kit r37 for R76, x4s re-celled (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (on 0008). Still off unless `VOLLIE_PROBE` is set. No new GPU kernel; the arms reuse
x4s's lead and feeder code, `run_arm`, the rings and the general kernel. Details:
`campaigns/03-dense15-5pct/reports/memo-12-work/tom-r37-build.md`.

| block | what |
|---|---|
| `x4sc` | cool pass: triplets cpu 0.5 s \| lead split 1.0 s \| cpu 0.5 s at shares 0.40, 0.45, 0.50, 0.55, then a feeder triplet at 0.25 and the stall triplet (200 us busy stall on the lead before each CPU-alone graph), then 0.55 to 0.40; 6 s rest between triplets; all rings made once |
| `x4sg` | launch + flush of 9856 GPU rows against a host-timed idle gap of 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 5 ms, round robin, 5 s measured |
| `x4sh` | heat pass: lead split at 0.45 in 1 s arms without rests, every 8th arm CPU alone, until 10 s after the second CPU cap step or 45 s; 1 Hz sampler on 0-3 (caps, GPU max, thermal_pwrlevel, headroom) |

Per arm: `t_ms`, p10/p50/p90 over the measured window of launch, flush, CPU rows, END to seen, wait; then a canary line (0.1 s hot
sdot on cpu 5, 20 ms register spins on cpu 7 and 4, `dcvsh_freq_limit` of cpu 0/4/7, `isolated`, `thermal_pwrlevel`). Kit r37
is built from 0001, 0002, 0003, 0005, 0007, 0008, 0009.

## 0010-ud-numerics.patch: UD for E-T25 (declared numerics change, *host* only so far)

Changes only `src/llama-graph.cpp`, on 0001 to 0009 (applies on the README's base; no other c3 patch touches this file). sha256
`330502f09761ba1ed287b832817ec82c67827bb4ec71111e55d8397a60099908` (checked 2026-11-27). Off unless `VOLLIE_UD=1` (exactly `1`, read
once); with the knob unset, per-chunk PPL is bit-identical to stock on Llama-2 at `-b 512`, `-ub 32` and `-ub 1`, repack and KleidiAI
builds (*host*). In `build_ffn`, on the SiLU parallel-gate path after `ggml_swiglu_split`, one `ggml_map_custom2(h, up)` node per row:
keep h where |up| is at least the k-th largest, k = round(0.7 n) (the product of skipped `gate` rows), then keep the values whose |h| is
at least the k-th largest, k = round(0.5 n) (the input of `down` on half its columns). Reference path with `nth_element`, not a kernel:
`gate` and `down` still run dense on the masked values, so *host* seconds per pass are higher and mean nothing for the phone. Every
position carries the rule, prefill and scored tokens alike. Not built into any kit. Results: `campaigns/03-dense15-5pct/reports/memo-13-work/tom-et25.md`.

## 0011-y1b-decode.patch: Y1b in the decode path (bit-identical, off unless `VOLLIE_Y1B=1`)

Changes only `ggml/src/ggml-cpu/ggml-cpu.c` (85 lines). sha256 `89bc4874d90e1436527c8e4b3c45984a45e84125f93b3a1fd36f3287725f3b19`
(checked 2026-11-30). Off unless `VOLLIE_Y1B=1` (exactly `1`, read once; compiled only with NEON + dotprod + fp16 vector arithmetic,
otherwise the knob reads 0). On the generic `mul_mat` path, a Q4_0 `src0` with plain rows (extra buffers off, for example `--no-repack`)
skips both llamafile sgemm calls; in each 16-row tile every position runs Y1b on groups of four rows (a tail group repeats the last row
pointer and stores only the valid rows). Input quantisation is unchanged. Checked (*host*, Llama-2-7B served file, running PPL): with
`VOLLIE_Y1B=1 --no-repack` the per-chunk values are identical to the repack build at `-b 512` (4 chunks), `-ub 32` (4 chunks) and `-ub 1`
(2 chunks); with the knob unset they are identical too, while plain `--no-repack` differs in every chunk. One subject only. Host seconds
mean nothing for the phone. Details: `campaigns/03-dense15-5pct/reports/memo-13-work/tom-ud-kernels.md` §3.

## 0012-r38-cells.patch: kit r38 blocks for R77, UD and Y1b kernel costs (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (717 lines, about 400 of them embedded masks), on 0009. sha256
`a5945fc292af4c8e15506ecdc716a5de1fd51ab5e93cd06bb2534190f430bc13` (checked 2026-11-30). Still off unless `VOLLIE_PROBE` is set; no
kernel of the CPU module changes. Three blocks in a new `namespace r38`, CPU only, random Q4_0 weights of the real shapes, no model:
`udk1` (K1 `down` at 11,008 inputs, keep 0.5), `udr1` (`y1b_rows`), `y1bd` (dense Y1b against stock, ggml plain, repack and KleidiAI).
12 real UD masks are embedded. Details: `campaigns/03-dense15-5pct/reports/memo-13-work/tom-r38-build.md`. Scored in
`campaigns/03-dense15-5pct/reports/R77-result.md`.

## 0013-vocab-control.patch: `VOLLIE_VOCAB_CONTROL` for kit r39 (declared tokenizer change, off by default)

Changes only `src/llama-vocab.cpp` (30 lines). sha256 `7fef37cdb28ee8d1996c2efe33577dfa95d92d46f20a069a42d363289c257659` (checked
2026-11-30). Off unless `VOLLIE_VOCAB_CONTROL=<id>[,<id>...]` is set: those token ids get the control attribute before the special-token
cache is built, so a prompt tokenized with special-token parsing (the app's) matches their text as one token. It prints one info line per
id (`vollie-vocab-control id= text=`). Text tokenized without special parsing (`llama-perplexity`) is unchanged. The kit sets
`VOLLIE_VOCAB_CONTROL=6` only while Yi loads (owner, 2026-11-24: `<|im_start|>` is one token; 167 to 156 prompt tokens, *host*). Kit r39
is built from c3 0001, 0002, 0003, 0005, 0007, 0008, 0009, 0012, 0013. Details: `memo-13-work/tom-r39-build.md`.

## 0014-ud-modes-const-heads.patch: UD modes and constant heads (declared numerics change, off by default)

Changes only `src/llama-graph.cpp` (139 lines), after 0010. sha256 `cec528b01132e9cf2ceee80b81292c29e10e13d2888bff176989a357c10ba2e8`
(checked 2026-12-04). `VOLLIE_UD_MODE` (read only with `VOLLIE_UD=1`): unset is 0010 exactly; `up` is the |up| top-70 % row rule alone
(R1); `down` is the |h| top-50 % column rule alone (R3); `downw` ranks the columns by |h| times the `down` column norm (needs
`VOLLIE_UD_CN=<table>`); any other value aborts. `VOLLIE_HEADS=<table>` replaces the listed heads' attention output by a calibration
constant (KV-cache `build_attn` only; reference path). Host results (*host*): R1 alone and R3 alone fit the budget, the weighted mask and
the constant heads were killed. Details: `campaigns/03-dense15-5pct/reports/memo-15-work/tom-host-tests.md`.

## 0015-r1-gate-skip.patch: R1 skips `gate` rows on the plain path (numerics only inside the existing knob)

Changes `ggml/src/ggml-cpu/ggml-cpu.c` and `src/llama-graph.cpp` (305 lines), on 0014. sha256
`eb6fc4e8ca13fdac70401b5315cffcd2af339f18e29917866ed2ddca3e9807ea` (checked 2026-12-04). With `VOLLIE_UD=1 VOLLIE_UD_MODE=up` the plain
`gate` MUL_MAT at one token runs the stock `vec_dot` only on rows with |up| at or above 0014's threshold (exact radix select per thread);
the other rows are written 0 and their bytes are not read. Values equal 0014's (identity checked, *host*). Before this, 0010 and 0014
computed all rows and zeroed afterwards. `VOLLIE_UD` and `VOLLIE_UD_MODE` are now read at every graph build; under `GGML_CPU_PROF` each
`cpu-prof` line gets per-op columns. Details: `memo-15-work/tom-r43-build.md` §2.

## 0016-r43-t1-cell.patch: probe block `t1` for kit r43 (no numerics change)

Changes only `src/llama-vollie-probe.cpp` (90 lines; the build notes say "on 0012"). sha256
`faeb34d10d9e9b969f996d4396f7831f87f47a757b3c36703c6ec6b4438fdfdf` (checked 2026-12-04). Still off unless `VOLLIE_PROBE` is set. Block `t1`:
K1 `down` (4096 x 11008, keep 0.5, R77's 12 real masks) against ggml's plain mat-vec, chain plain, K1 per model, plain; each K1 arm prints
`rate=`. Kit r43 is built from c3 0001, 0002, 0003, 0005, 0007, 0008, 0009, 0010, 0012, 0013, 0014, 0015, 0016. Scored in R79 (waiting
for the run). Details: `memo-15-work/tom-r43-build.md`. *Note 2026-12-13: R79 was scored on 2026-12-04 (`reports/R79-result.md`).*

*Added 2026-12-13 (Annie): the sections for 0017 to 0026 and app 0014 and 0015 were missing; backfilled from the patch files (line counts, sha256 computed 2026-12-13), the build notes and the STATUS "Update" blocks of 2026-12-05 to 2026-12-12. Numbers are labelled as in those sources.*

## 0017-q4-nosub.patch: no-sub plain Q4_0 x Q8_0 dot (bit-identical, off unless `VOLLIE_Q4_NOSUB=1`)

Changes `ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/quants.h` (158 lines), on 0016. sha256
`7bab72dad65e639149ff00850c5c5995cab1a1b1525752db2d5b217df51f46e9` (checked 2026-12-13). The plain one-row Q4_0 dot in bias form: the nibbles
stay unsigned and each int32 lane starts at -8 times the lane's activation sum (made once per activation column), so every int32 lane equals
stock's and the float steps are stock's; acts only in the dotprod, no-SVE module (the phone's armv8.2_2). Off when `VOLLIE_Q4_NOSUB` is unset.
Host checks (E-T33, E-T34, *host*): per-chunk PPL on = off at `-b 512`, `-ub 32`, `-ub 1`, three subjects; vector ops per 32 weights 12 to 8; host
decode on / off 0.843 / 0.837 / 0.847 at one thread, 0.889 / 0.885 / 0.901 at four. Used in kit r44 (R80) and as the base arm of kit r45 (R81).
Outcome: R80 adopted it by rule (decode time ratio 0.956 / 0.852 / 0.944, identity holds; *device*); switched on by default from the next build by the
owner, 2026-12-05 (carried by the app's environment, `VOLLIE_Q4_NOSUB=1`; the runtime itself still reads the variable and is off when it is unset).
Details: `campaigns/03-dense15-5pct/reports/memo-16-work/tom-host-tests.md`, `tom-r44-build.md`; scored in `reports/R80-result.md`.

## 0018-r44-prof-q4ns.patch: `q4ns=` marker in the per-token profile (no numerics change)

Changes only `ggml/src/ggml-cpu/ggml-cpu.c` (12 lines), on 0017. sha256 `6ab2ea6d3ef08d4c859209abec47e9cecdd62729d9ea8f9fdc9cb99715ac97fd`
(checked 2026-12-13). Appends ` q4ns=0|1` (0017 on in that graph) to the per-token `| ffn` split of the `cpu-prof` line, so the parser can tell stock
runs from no-sub runs. No knob of its own; the print exists only under `GGML_CPU_PROF`. Kit r44 is built from c3 0001, 0002, 0003, 0005, 0007,
0008, 0009, 0010, 0012 to 0018. Used in R80 and R81. Details: `memo-16-work/tom-r44-build.md`.

## 0019-q6k-h1.patch: H1, a leaner exact Q6_K head dot (bit-identical, off unless `VOLLIE_Q6_H1=1`)

Changes `ggml/src/ggml-cpu/arch/arm/quants.c` and `ggml/src/ggml-cpu/ggml-cpu.c` (116 lines), on 0018. sha256
`16b50476de643fb4c34f16f709b6af73eaec1026eb6f59bc019ba3767abadf62` (checked 2026-12-13). Shift-insert builds the 6-bit values and the sub-block sums are
reduced as a vector; every step before the float line is integer, so the bits are stock's. Read at every graph start; 0 or unset = stock; built only
with dotprod and no SVE. Host (T2, *host*): Q6_K dot 68 vector ops per 128 weights in the r44 build against 51.5; head time 0.78 to 0.81 of stock; PPL
equal at `-b 512`, `-ub 32`, `-ub 1` with `-fa on -ctk q8_0 -ctv q8_0`. R81 (*device*, kit r45, arm m17): head ratio 0.726 / 0.731 / 0.734 at
1,555 MHz, but the set (H1 + K1 + KV1) was closed by rule (M1 1.130 / 1.155 on Llama-2 and DeepSeek), so H1 is **not adopted**. R82 (H1 + KV1
without K1) is paused, not dropped (owner, 2026-12-08). Details: `memo-17-work/tom-host-tests.md`; scored in `reports/R81-result.md`.

## 0020-kv-lock.patch: K1, `mlock` of the used KV cells (bit-identical, off unless `VOLLIE_KV_LOCK=1`)

Changes `src/llama-kv-cache.cpp` and `src/llama-kv-cache.h` (150 lines), on 0019. sha256
`d76e124d474d11f96dc908f7281ccb7670c8a27d27dcc47a51e5155016a98690` (checked 2026-12-13). Keeps the KV cells in use out of swap (target: the prefill's
KV swapped back at token 1, memo-17), locking only the pages added since the last call; one stream; the lock grows until `clear()`. Writes one
`c3-kvlock` line per run (bytes, rc, errno, unlock rc). Host (T3, *host*): lock released cleanly; the 64 MiB limit stops at 241 positions on Llama-2,
handled. R81 (*device*, kit r45): 18 of 18 lock lines `fails=0`; locked KV Yi 6.55 MB, Llama-2 60.8 MB, DeepSeek 49.2 MB. Five of twelve m17 runs on
Llama-2 and DeepSeek stalled 1.2 to 2.9 s on token 1 with storage reads; K1 is the suspect, not proven (`memo-17-work/tom-r81-stall.md`, *host*
analysis of *device* JSON: likely memory displacement). Not adopted; the fix is to leave the variable unset. Scored in `reports/R81-result.md`.

## 0021-fa-q8-kv1.patch: KV1, q8_0 flash-attention decode walk (bit-identical, off unless `VOLLIE_KV1=1`)

Changes `ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cpu/quants.h` (251 lines),
on 0020. sha256 `750a546df83cdf068f927fe2e69ba4c0b2708c86725449f61608432be990303f` (checked 2026-12-13). One q8_0 K row against several quantized
queries (GQA-group walk) with the same intrinsics, block order and accumulators as the stock q8_0 dot, so every score equals stock's; built only with
NEON + dotprod and no SVE. Host (T4, *host*): flash-attention time 0.417 / 0.373 (Yi), 0.803 / 0.772 (Llama-2), 0.798 / 0.774 (DeepSeek) at 176 / 464
positions. R81 (*device*): `fa` ratio at 1,555 MHz 0.422 / 0.922 / 0.930 (hit); not adopted with the set (see 0019). Scored in `reports/R81-result.md`.

## 0022-r45-prof-markers.patch: `h1= kv1= fa=` markers in the per-token profile (no numerics change)

Changes `ggml/src/ggml-cpu/ggml-cpu.c` and `ggml/src/ggml-cpu/ops.cpp` (56 lines), on 0021. sha256
`ebd7c5a4b9e55216177991dbb056ce9f58810ea2ba488c5f12bdd1f59fbf302f` (checked 2026-12-13). After 0018's ` q4ns=` the per-token `| ffn` split gets
` h1=0|1 kv1=<n> fa=<compute>+<wait>`: 0019's switch in that graph, the number of flash-attention ops that took 0021's walk, and flash-attention
microseconds. The count is reset at each graph; print only under `GGML_CPU_PROF`. Kit r45 is built from c3 0001, 0002, 0003, 0005, 0007, 0008, 0009,
0010, 0012 to 0022. Used in R81. Details: `memo-17-work/tom-r45-build.md`.

## 0023-b7-emu.patch: B7 "own inputs first" in the GPU-row emulation (declared numerics change, *host* only, off unless `VOLLIE_X3_EMU_B7=<f>`)

Changes only `ggml/src/ggml-cpu/ggml-cpu.c` (110 lines), after 0006. sha256 `2902fb2e518afc8da21a891cfa9bae70816cdeeef08d2f1354c32ef848d48cbc`
(checked 2026-12-13). With `VOLLIE_X3_EMU_B7=f` (0 < f < 1, needs `VOLLIE_X3_EMU`; unset = off) 0006's emulated Q4_0 row becomes two kernels over input blocks
[0, f x blocks) and the rest, summed; when the input is `RMS_NORM(x) * gamma` the kernels read x * gamma and the norm scale is applied last;
`attn_output` stays one kernel. T17 (memo-20, *host*): B7 / same-build stock 0.9982 to 0.9999, not killed; greedy tokens not run. Not in any kit.
Details: `memo-20-work/tom-host-tests-20.md`. The notes say 0023 to 0026 were built and checked on 0001 to 0014 only (c3 0015 did not apply after
0006 in that tree).

## 0024-att-skip.patch: E3, attention sublayers skipped (declared numerics change, off unless `VOLLIE_ATT_SKIP=<l>[,<l>...]`)

Changes only `src/models/llama.cpp` (70 lines). sha256 `6f5b3d011c1e392bca572cf915d835f6ead10d06539caae5a94551ef4434b4d6` (checked 2026-12-13). The
listed layers run without attn_norm and attention (the residual passes through, no KV write for that layer); unset or empty = graph unchanged. T15
(memo-20, *host*, two layers skipped): ratio to stock Yi 1.0153, Llama-2 0.9992, DeepSeek 1.0347 (kill line 1.02): **kill met on DeepSeek**, so E3 is
closed for DeepSeek; greedy replies differ (identical replies 1, 2, 0 of 32). Not in any kit. Details: `memo-20-work/tom-host-tests-20.md`.

## 0025-e6-index.patch: E6, Q4_0 scales through an 11-bit index (bit-identical, off unless `VOLLIE_E6=1`)

Changes `ggml/src/ggml-cpu/arch/arm/quants.c` and `ggml/src/ggml-cpu/ggml-cpu.c` (185 lines). sha256
`9306fece35744f291ca2fa791ff4984873b7529f418e8bd417d7bf1f5b867a76` (checked 2026-12-13). Per Q4_0 tensor, a sorted fp16 table of distinct block scales
(at most 2,048) and an 11-bit index stream built on first use; the one-row Q4_0 dot reads d = table[index], otherwise the stock NEON arithmetic and
order. T12 (memo-20, *host*): per-chunk identity holds at `-b 512`, `-ub 32`, `-ub 1` on Llama-2 and Yi; the per-block form runs at 1.17 to 1.18 x 0017
(CPU side closed for that form); the group-of-8 form measured 0.98 to 1.00 is not yet written into the patch (the hook calls the per-block form).
Not in any kit. Details: `memo-20-work/tom-host-tests-20.md`.

## 0026-g2-reenc.patch: G2, one scale per 64 weights (declared numerics change, off unless `VOLLIE_REENC=g2` / `VOLLIE_ACT64=1`)

Changes `ggml/src/ggml-cpu/arch/arm/quants.c` and `src/llama-model-loader.cpp` (123 lines). sha256
`58cf21f0f7830d825726e5f3b30370917705bb666c102e629c5d688e932dc514` (checked 2026-12-13). `VOLLIE_REENC=g2` re-encodes every Q4_0 tensor at load with one
scale per 64 weights (escapes keep a block pair as is above the error limits; needs `--no-mmap`, else it throws); `VOLLIE_ACT64=1` gives Q8_0
activations one scale per 64 values. T13 (memo-20, *host*): not killed, ratio to same-build stock 1.0124 / 1.0123 / 1.0120 at `-b 512` (Yi / Llama-2 /
DeepSeek), 1.0215 / 1.0078 / 1.0103 at `-ub 1` (10 chunks, a deviation from 40), line 1.035. Not in any kit. Details: `memo-20-work/tom-host-tests-20.md`.

## 0027-r46-lane-probe.patch: R83's lane probe blocks (probe only, off unless `VOLLIE_PROBE=1` and `VOLLIE_C3_R46_PROBE=1`)

Applied after 0022 in kit r46's series (0001 0002 0003 0005 0007 0008 0009 0010 0012-0022, 0027; 0023-0026 are host patches, not in it). Changes
only `src/llama-vollie-probe.cpp` (841 lines). sha256 `abe4bf9d26201a7a67455a6ebf9fe2de3862ade20bfd8daa03e84b828fa79dd2` (checked 2026-12-15).
Blocks `r46a` (strip kernel against the row kernel, E6 strip-scales kernel, A2 beside four CPU K1 threads), `r46b` (persistent strip kernel with
SVM flags, child process, 2 s watchdog) and `r46c0` to `r46c9` (start-state proxy). Kernel sources embedded verbatim: `memo-23-work/tom_t32_strip.cl`,
`memo-24-work/tom_r46_e6.cl`, `memo-24-work/tom_r46_pers.cl`. Not called by any graph; with `VOLLIE_C3_R46_PROBE` unset the r46 blocks return -1 and
per-chunk perplexity equals r45's (*host*). Details: `memo-24-work/tom-kit-r46.md`.

## 0029-r84-strip-fix.patch: v2 strip kernels and a per-dispatch GPU cap for the lane probe (probe only, off unless `VOLLIE_C3_R46_V2=1`)

Applied after 0027 (kit r46's series + 0029; independent of 0028). Changes only `src/llama-vollie-probe.cpp` (480 lines). sha256
`a6a3b452370bb00235aad879d9688273dfb48c0b9728847293955ff7a65462b3` (2026-12-17). Cause and evidence: `campaigns/03-dense15-5pct/reports/memo-25-work/tom-r83-strip-defect.md`
(R83's strip kernel ran about 180x slower than the row kernel; leading cause: eight strict `fma()` per kept column).
With `VOLLIE_PROBE=1`, `VOLLIE_C3_R46_PROBE=1` and `VOLLIE_C3_R46_V2=1`, blocks `r46a`, `r46b` (child included) and `r46c` use the v2 kernels
(`mad()` for `fma()`, column loop unrolled by 4; otherwise T32's), block A adds the attribution kernels `r83` and `r83m` (R83's source with
`fma(` replaced by `mad(`), and every strip dispatch sits behind a cap (`VOLLIE_C3_GPU_CAP_MS`, default 16): pre-flight projection, batches
inside the cap, deadlines on every wait, a tripped cell is void, a stuck child exits. With `VOLLIE_C3_R46_V2` unset the r46 blocks launch
exactly kit r46's kernels (`num` lines identical to kit r46's host gate, *host*). Not called by any graph; identity: see the memo.

## 0030-r84-preflight-stage2.patch: the two-stage pre-flight of 0029's cap (probe only, off unless `VOLLIE_C3_R46_V2=1`)

Applied after 0029 (kit r48's series: kit r46's + 0029 + 0030). Changes only `src/llama-vollie-probe.cpp` (112 lines). sha256
`875cb0f331561aa40d73ecc153105be2430c2e0720ff3f8e3721f1ecd989a52a` (2026-12-18). Not new work: the stage-2 pre-flight that
`memo-25-work/tom-r83-strip-defect.md` §4 and `prereg/R84-probe-lane-v2.md` §2 describe was edited into the work tree after 0029 had been
written, so committed 0029 carries stage 1 only. 0030 is that delta: stage 1 over the first non-empty strip; if its projection lies between
the cap and 16 x the cap, stage 2 re-measures over 1/16 of the kept columns; `r46 a pf` and `r46 b pf` lines gain `stage=`. Kernels are
unchanged (same source hashes). Details: `campaigns/03-dense15-5pct/reports/memo-25-work/tom-kit-r48.md`.

## 0031-r84-q6k-head.patch: block r84c, the Q6_K output head on the GPU (probe only, off unless `VOLLIE_C3_R84_Q6K=1`)

Applied after 0030 (kit r50's series: kit r48's + 0031). Changes only `src/llama-vollie-probe.cpp` (1,080 lines). sha256
`5108d1eb5b1f91778fc83a4bcc84858977f2422f0a46c68645fb0887b74b7117` (2026-12-21). It adds the block `r84c` (R84 amendment 2's block C, memo-19's
D2 cell, memo-26 §5). Upstream's `gemv_noshuffle_q6_k_f32.cl` (two-row) and `gemv_noshuffle_q6_k_f32_o4.cl` (built with `-DQ6K_O4_GLOBAL`) at
620d2225c are embedded verbatim, with upstream's options and launch sizes. They run on synthetic ggml Q6_K heads of 4096 x 64,000 / 32,000 /
102,400 (full rows and the 0.58 GPU share), converted as upstream's `set_tensor` does. Numerics are checked against ggml's `dequantize_row_q6_K`
in float64. The cell runs under 0029's cap (pre-flight, batches, deadlines) and runs beside four CPU K1 threads at the share. The only other
change is that r46's `build()` gets an optional option string (default `OPT46`, so the r46 blocks are unchanged). With the knob unset, `r84c`
returns -1 and nothing else changes (*host*: r46a/r46b lines identical to kit r48's). Details:
`campaigns/03-dense15-5pct/reports/memo-26-work/tom-kit-r50.md`.

## 0032-p1-column-rule.patch: P1, the column rule on the CPU path (declared numerics change, off unless `VOLLIE_C3_COL=<table>`)

Applied after 0031 (kit r50's series; also applies after 0028). Changes `ggml/src/ggml-cpu/ggml-cpu.c`, `src/llama.cpp`, `src/llama-context.cpp`,
`src/CMakeLists.txt` (adds the vendored public-domain sha256) and adds `src/llama-vollie-c3col.cpp` / `.h` (366 lines). sha256
`9586bcee72a42b3bd24f0fa76fe506513bf5480e2bfe9318cbb63f8da78b50cb` (2026-12-22). memo-25 P1 (B16's CPU half).

| knob | meaning |
|---|---|
| `VOLLIE_C3_COL=<table>` | the threshold sidecar made by `tools/c3_col_table.py`. The load fails if the table's own sha256, the served file's sha256, a weight name or type does not match. Every `MUL_MAT` on a listed weight gets its input with \|x\| < t set to 0 (`tools/c3_colskip.py`'s element rule; weights left out, e.g. `--dense attn_k,attn_v`, read the unmasked input), at every batch size, through the stock op (masked scratch input, no added graph node) |
| `VOLLIE_C3_STRIP=<file>` | with the rule: a strip copy of the listed weights, built once into the disk file (mmap'd read-only; rebuilt when its header does not match model size, mtime, table sha256); one-column ops on them run memo-05's K1 kernel over the non-zero Q8_0 columns, bit-identical to the stock repacked 4x4 gemv on the masked input |
| `VOLLIE_C3_E6=1` | with the strip copy: scales as 11-bit indices into a per-weight table of distinct fp16 scales (E6 in strip form), same values |

Host checks (*host*, `campaigns/03-dense15-5pct/reports/memo-26-work/tom-p1.md`): knobs unset identical to the build without 0032 at
`-b 512`, `-ub 32`, `-ub 1` (Llama-2); the masked form equals the tool on the same build; gate (a) strip = stock kernel on masked inputs, 40
chunks at `-ub 1`; gate (c) E6 on = off, 40 chunks; gate (b) Llama-2 40 % (k, v dense) on the phone's path (`--no-repack`): ratio to same-build
stock 1.0323 at `-ub 1` (120 chunks) and 1.0335 at `-b 512` (full set). DeepSeek and Yi gates not yet run. Compiles with the NDK. Not in any kit.

## 0033-r84d-b1s.patch: block r84d, the CPU b1s microbench (probe only, off unless `VOLLIE_C3_R84_B1S=1`)

Applied after 0031 (kit r51's series: kit r50's + 0033; 0032 is not in it). Changes only `src/llama-vollie-probe.cpp` (431 lines, all added
except the `known` list line). sha256 `2ea149dfe014b62d769257af429c5773376b1e8ef220a3e8b235256c36dc0625` (2026-12-22). It adds block `r84d`
(R84 amendment 3's block D, memo-27 §6): the plain one-row Q4_0 x Q8_0 dot as stock (`ggml_vec_dot_q4_0_q8_0`'s NEON + dotprod branch), no-sub
(0017's kernel and prep) and b1s (memo-27 §3), copied from `tools/c3_b1s_bench.c`; cells D-ID (100,000 rows, memcmp), D-HOT (cpu 4 then 7,
ABBA) and D-COLD (cpus 4-7 over a 558 MB file-backed image, ABBA with a read cell). With the knob unset `r84d` returns -1; no other block
changes (*host*: r46a `num` lines identical to kit r46's host gate). Details: `campaigns/03-dense15-5pct/reports/memo-27-work/tom-kit-r51.md`.

## 0034-r46b-b3.patch: block B diagnostic form (probe only, off unless `VOLLIE_C3_R46_B3=1` with `VOLLIE_C3_R46_V2=1`)

Applied after 0033 (kit r51's tree). Changes only `src/llama-vollie-probe.cpp` (227 lines). sha256
`29179e3843d0bd00ee6d2118f9f1e8b69fac0b67de7b4f265175e99ef10b55c6` (2026-12-22). R84's block B ended `r46 b hang at=pers exit=4`
(*device*). With the knob, block B uses the persistent kernel pers3 (pers2 + abort read at every tile, started work-group count, tile
progress in SVM), checks the kernel's `wg_max` (`r46 b void=wg` below 256), prints `r46 b ph rep= ph= step= t_ms=` before every wait,
and its hang line carries the event status and the flags. Unset, block B is 0029's (*host*: r46a, r46b_c, r84c, r84d deterministic lines
identical to the unpatched r51 tree). Not in any kit; the parser does not read the new lines yet. Details:
`campaigns/03-dense15-5pct/reports/memo-27-work/tom-b-exit4.md`.

## 0036-r86-lane-parts.patch: blocks r86k / r86z / r86p / r86j, R86 part 1's lane parts (probe only, off unless `VOLLIE_C3_R86=1`)

Applied after 0033 (kit r51's tree; neither 0032 nor 0034 is in it, so the persistent kernels pers3 / F are absent and no r86 block runs
a persistent kernel). Changes only `src/llama-vollie-probe.cpp` (1,192 lines added, the `known` list line changed). sha256
`7094e0589ef9ab990d1b5034de90b9940d748932af1a16ef14341381aa01dd5d` (2026-12-23). Blocks (prereg `R86-lane-parts-and-b1s-decode`, draft):
K (GPU column kernels S2 and M from T44, copied verbatim, with identity, sub-group size, `wg_max` / `private_b` and the 0029 / 0030
per-dispatch cap and pre-flight), Z (T43's k1zm check, then K1 / k1zm / b1s / read over a 558 MB cold image on cpus 4-7, ABBA), P (GPU
row or S2 beside CPU K1 or k1zm), J (padded join chain with a sequence check; a miss relaunches). Every CPU cell holds and verifies its
pins (T45) and prints `void=placement` with one retry. `VOLLIE_C3_R86_TEST` is a host-check hook (`pinfail:`, `jmiss:`, `kbad:`), never
set by the app. With the knob unset every r86 block returns -1; *host*: hdr, r46a (with and without `VOLLIE_C3_R46_V2=1`), r84c, r84d
deterministic lines identical to the unpatched r51 tree, knob unset and set. Compiles and links with the NDK r28 kit configuration. Not in
any kit. Parser: `tools/c3_probe_parse.py` (r86report). Details: `campaigns/03-dense15-5pct/reports/memo-28-work/tom-r86-probe.md`.

## 0035-q4-b1s.patch: b1s, a leaner exact plain Q4_0 x Q8_0 dot (bit-identical, off unless `VOLLIE_Q4_B1S=1`)

Applied after 0033 (kit r51's series + 0035); also applies after 0034, after 0032, after 0032 + 0034, and 0032 applies on top of
0035 (all checked with `git apply`, 2026-12-23). Changes `ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml/src/ggml-cpu/ggml-cpu.c`,
`ggml/src/ggml-cpu/quants.h` (127 lines). sha256 `9dbce4abe66a77ad3ab35aecca00f487b358d16d69e1c716149ff5ee7677b2cd` (2026-12-23).
memo-27 b1s as checked in `tools/c3_b1s_bench.c` and on the phone in R85 (D-ID 100,000 rows, 0 mismatches, *device*): 0017's no-sub
dot with the magic convert (table = 0017's + `0x4B400000` per lane, one FSUB of 12,582,912.0f for SCVTF) and four fp16 weight scales
gathered with LDRH x4 / ORR x3 / FMOV (the empty `asm` pin is kept) into one FCVTL and one FMUL; stock's float order.

| knob | meaning |
|---|---|
| `VOLLIE_Q4_B1S=1` | read at every graph start, beside `VOLLIE_Q4_NOSUB`. 0017's call site and guard (one-row Q4_0 x Q8_0 in `mul_mat_one_chunk`, dotprod, no SVE, at most 512 blocks) runs b1s instead of the no-sub dot, with or without `VOLLIE_Q4_NOSUB` (both set: b1s). It uses 0017's prep and per-column cache, then adds the magic per lane. Prints `vollie: VOLLIE_Q4_B1S=1, plain Q4_0 dot b1s (c3 0035)` once; 0018's profile marker prints `q4ns=2` |
| unset, `0` or any other value | exactly the runtime without 0035 (`VOLLIE_Q4_NOSUB` behaves as before) |

Host checks (*host*, 2026-12-23/24): the kernels as compiled in `libggml-cpu` equal the runtime's stock dot on 1,000,000 bench rows
(0 mismatches; broken controls caught); per-chunk perplexity on the plain-row path (`--no-repack`, 10 chunks, `-b 512`, `-b 512 -ub 32`,
`-b 512 -ub 1`) identical to the build without 0035, knob unset and knob on, on Yi, Llama-2 and DeepSeek, with byte-identical
`--kl-divergence-base` files; a corrupted b1s build changes chunk 1 in every cell; the NDK module builds with no warning in ggml files and its
b1s loop is LDRH x4 / ORR x3 / FMOV / FCVTL with no lane load and no SCVTF. In kit r52 (R86). The decode parser (`tools/c3_decode_parse.py`,
r86report) checks `q4ns=1` for the no-sub arm and `q4ns=2` for the b1s arm. Details:
`campaigns/03-dense15-5pct/reports/memo-27-work/tom-b1s-runtime.md`.

## 0037-lane-stage1.patch: lane stage 1, GPU and CPU rows of one tensor inside a real decode (declared numerics change, off unless `VOLLIE_C3_LANE` is set)

Applied after 0006 (needs `vollie-x3emu.h`), on kit r51's series; also applies on kit r52's series (0035, 0036) + 0006. Changes
`ggml/src/ggml-cpu/ggml-cpu.c` (19 lines in `ggml_compute_forward_mul_mat`) and adds `ggml/src/ggml-cpu/vollie-lane.h`. sha256
`4c324834eb59a015e92e4b7490f3f7194641b2e8c36557b0d05614622f3d2f32` (2026-12-23). A one-column `MUL_MAT` on plain Q4_0 rows (choice A,
`--no-repack`) gives rows [0, g) to the GPU (OpenCL through dlopen, the served rows wrapped with `CL_MEM_USE_HOST_PTR`, a dense row
kernel computing 0006's mode-2 arithmetic) and rows [g, n) to the CPU threads on the stock kernel. Thread 0 launches before the Q8_0
step and joins after its own rows. Any fault (no device, build or enqueue error, event error, cap trip) computes the g rows on the CPU
with 0006's arithmetic, so the output does not depend on the GPU having run. Knobs: `VOLLIE_C3_LANE` (`1` GPU, `emu` CPU emulation of
the GPU rows), `VOLLIE_C3_LANE_SPLIT` (default 0.34; `f,name=f`), `VOLLIE_C3_LANE_CAP_MS` (50), `VOLLIE_C3_LANE_JOIN` / `_KERN`
(stage 1 has only `launched` / `row`), `VOLLIE_C3_LANE_TEST` (host hook). *Host* checks on a tiny random-weight GGUF: knob unset
equals the build without 0037 at `-ub 1`, `-ub 32`, `-b 512`; split 1.0 equals `VOLLIE_X3_EMU=2`; GPU (Apple) equals the emulation bit
for bit; injected faults give identical per-chunk values. Not in any kit; no served-model check run yet. Details:
`campaigns/03-dense15-5pct/reports/memo-30-work/tom-lane-stage1.md`.

## 0038-l31-lane-cell.patch: block l31, the lane's first phone cell for arm L (probe only, off unless `VOLLIE_C3_L31=1`)

Applied after 0036 on kit r52's / r53's series (r53's native libraries are r52's). Changes only `src/llama-vollie-probe.cpp` (254 lines
added, the `known` list line changed). sha256 `0cce85536bb60da492b499f584fc2000ef8881a5f95c35a7f4caf9dde665fc05` (2026-12-25). Not called by any graph.
Cells: `id` (the re-laid row kernel, upstream's `gemv_noshuffle_q4_0_f32` with upstream's options and an "nm" build without
`-cl-mad-enable` and with `FP_CONTRACT OFF`, against 0006's emulation modes 2 and 1, bit for bit, 6 scale and input configurations x 2
shapes, with a broken control); `src` / `copy` (a served file from `VOLLIE_C3_L31_FILE` cut into 11008 x 4096 chunks, the GPU's rows
re-laid into device buffers at the design size, served GPU pages `MADV_COLD`, CPU ranges touched); `rate` (G, Cn, Cb, Pn, Pb ABBA, then
Gnm: GPU row kernel and / or four CPU threads with 0017 no-sub or 0035 b1s on the file-backed CPU rows); `res` (Pn for 30 s, mem lines
every 5 s: RssAnon, RssFile, VmSwap, MemAvailable, SwapFree, kgsl, zram, `mincore` fractions, faults). Every GPU dispatch goes through
0029/0030's pre-flight and cap. Knobs: `VOLLIE_C3_L31_FILE`, `_SPLIT` (0.5), `_SRC_GB`, `_MINAVAIL_MB` (400), `_DROP` (cold / pageout /
none), `_SECS` (10), `_RES_SECS` (30); host hook `VOLLIE_C3_R86_TEST=kbad:l31`. *Host*: knob unset returns -1, and the old blocks' deterministic
lines (hdr, r46a v2, r84d, r86k) equal the build without 0038; the broken control is caught in 12 of 12 configurations, and the injected
`kbad:l31` gives `match=none` in 12 of 12; the NDK r28.2 arm64 `libllama.so` links. Not in any kit; the parser does not read it yet. Details:
`campaigns/03-dense15-5pct/reports/memo-31-work/tom-lane31.md` Part C.

## 0039-r87-probe.patch: blocks r87s, r87g, r87z (probe only, each off unless its own knob is `1`)

On 0038. Changes only `src/llama-vollie-probe.cpp`. sha256 `8f6fbd2d38348d59f06ce96ca2d570e52f867341f13a31bd067f0d3bf8c9c7e2` (2026-12-25). `VOLLIE_C3_R87S`: four joins per GPU
submission. `VOLLIE_C3_R87G`: K1g strips against K1, b1s and read, alone and beside the GPU row kernel. `VOLLIE_C3_R87Z`: zigzag-form GPU column kernel against S2 and
the row kernel. *Host* checks only. Kit r54 = kit r52's series + 0038 + 0039. Details: `campaigns/03-dense15-5pct/reports/memo-32-work/tom-r87-probe.md`.

## 0040-r88-probe.patch: blocks r88j, r88w (probe only, each off unless its own knob is on)

On 0039. Changes only `src/llama-vollie-probe.cpp`. sha256 `211d172df32fc8f643d3a50d4fc263c1521b4aa3b04b13ff2f324e1b812b7c73` (2026-12-25). `r88j`: joins inside one GPU submission with a done flag in shared
memory, GPU waits by pad or bounded spin. `r88w`: one, two and three input columns on GPU and CPU. *Device* (R88): `r88j` ran; the GPU kernels of `r88w` did not compile on the phone
(variadic macros) and its GPU clock was unreadable, so do not reuse that block as it is. Kit r55 = kit r54's series + 0040. Details:
`campaigns/03-dense15-5pct/reports/memo-33-work/tom-r88-probe.md`, `campaigns/03-dense15-5pct/reports/R88-result.md`.

## 0041-lane-stage2.patch: the CPU + GPU lane in decode (off unless `VOLLIE_C3_LANE` is set)

On 0006 + 0037. Adds `vollie-lane-cl.h`, rewrites `vollie-lane.h` (CPU module). sha256 `bae138eb020ac432362a04d1f4783b58cc2fd01bef31f83b21a79513ce878f59` (2026-12-26). GPU rows from re-laid copies, four joins per
layer in one submission, done flags in shared memory with a bounded spin, launched joins as the fallback, kernels compiled in `libvollie_clc.so`, copies freed while the lane is off. *Host*: knob unset
bit-identical on all three subjects; F repeats bit for bit across arm and model switches. Never run on a phone before R89. Details: `campaigns/03-dense15-5pct/reports/memo-33-work/tom-lane-stage2.md`.

## 0042-r89-probe.patch: block r89s, and r88w with its two faults fixed (probe only)

On 0040. Changes only `src/llama-vollie-probe.cpp`. sha256 `f8776bfea7de8e0d2466412479e65fe8f241796ee0364d201cb46da0eaa51ee7`. `VOLLIE_C3_R89S`: r88j's harness at two joins per submission, so that the spin fits the cap.
Kit r56 = kit r55's series, **then** 0006, 0037, 0041, 0042 in that order (0006 does not apply at its own number, before 0015).

## 0043-lane-repair.patch: a miss costs no GPU work, and the prompt's GPU rows run on the GPU (off unless `VOLLIE_C3_LANE` is set)

On 0041. Changes `vollie-lane.h`, `vollie-lane-cl.h` and one line of `ggml-cpu.c`. sha256 `5a970b2a29666fc061fedbc5bc06d4b873054e11e57a1a61bcae9f5e73a7b6fd`. A product whose spin gave up, and those queued behind it, return at once; the
spin waits up to 2,500 us; batches use the same copies, two columns per launch; a counter line per product kind. Numerics: with the lane on, `-b 512` changes too. Kit r57 = kit r56's series, then 0043. Never run on a phone before R90.
Details: `campaigns/03-dense15-5pct/reports/memo-33-work/tom-lane-repair.md`.

## 0044-lane-moving-share.patch: the GPU's share of a product can move between tokens (off unless `VOLLIE_C3_LANE_BAND` / `_ADAPT` are set)

On 0043. Changes only `vollie-lane.h`. sha256 `ec943b3731c192ffe2238ee79df5cc8984d03f5dc249900d5f8cb8780c62b280` (2026-12-27). A decode product can run only the first rows of its GPU copy (steps of 128 rows, down to a lower limit
`BAND` below the split); with `ADAPT=1` each product kind moves by how late the GPU or the CPU was. The band's rows keep their served pages. At load every copy is also run at its lower limit and compared
with the stored reference, with a canary after its rows; a difference turns the GPU off for the process (code 5). Batches keep the full share. Numerics: with the lane on and `ADAPT=1`, decode changes with the shares. *Host* checks only. Details:
`campaigns/03-dense15-5pct/reports/r92-work/tom-moving-share.md`.

## 0045-skip-kernel-probe.patch: block r92p (probe only, off unless its knob is on)

On 0042; applies with or without 0044. Adds `src/llama-vollie-r92p.h` and five lines in `src/llama-vollie-probe.cpp`. sha256 `91b05b9672ef158d80dc3b2a04dad5c95a14e734257bbaa9ee860d2a03bfb99d` (2026-12-27).
`VOLLIE_C3_R92P=1` with `VOLLIE_PROBE`: R92's kernel probe (memo-34 tests 2 and 2b), K1s and the union kernel beside the GPU. *Host* checks only. Details:
`campaigns/03-dense15-5pct/reports/r92-work/tom-probe-app.md`.

## 0046-lane-slow-submission.patch: one slow GPU submission does not end the lane (off unless `VOLLIE_C3_LANE_SLOW` is set)

On 0044. Changes only `vollie-lane.h`. sha256 `ebfac853dc993c2591714a567bfad03bc588cd052599d6380758f8eeebf33627` (2026-12-28). `VOLLIE_C3_LANE_SLOW=<n>`: up to n submissions or products per run may run over
the cap if they completed; their rows are kept and counted (`slow=`, `slow_max_us=`). Two repairs without a knob, both only with the lane on: with the GPU off for the process its copies are freed at the next graph's start
(R92 kept 1.4 GB until the end), and `VOLLIE_C3_LANE_BAND` is read at every lane graph instead of once per load; the first band of a load rebuilds the copies, so that 0044's check of the shortened runs is made. Numerics: none changed. *Host* checks only.

## 0047-lane-helper-threads.patch: the OpenCL driver's threads, and a per-thread record (off unless a knob is set)

On 0046. Changes `vollie-lane.h` and `ggml-cpu.c`. sha256 `9e38edb3b3238f0c2e630fe50b1ac4aac07c4846c3cd3712566aa204f1fedf11` (2027-01-01). The lane always notes the threads that appear while it starts the driver (name, allowed cores; log lines only).
`VOLLIE_C3_LANE_HELPERS=<hex mask>`: those threads may run on these cores only; unset or 0 gives back the cores they were noted with, and so does a graph without the lane. `VOLLIE_THR_SCAN=<k>` (needs `GGML_C2_IO=1`):
every thread of the process is read at decode graph 1 and again k graphs later; lines `c2-thr-t` (one thread) and `c2-thr` (sums). Linux only; placement and counters, no numerics. *Host* checks and an Android emulator only.
