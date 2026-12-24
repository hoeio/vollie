# memo-31 work: Tom, lane stage 1 served-model checks, stage 2 plan, first phone cell

2026-12-24, night. Code and host checks only: no phone run, APK, upload, tag, commit or push. Every number is labelled *host*
(Apple M4 Pro, function only, never phone speed), *device* (quoted from a named R-round) or *estimated* (arithmetic). Agent model: tom
`claude-opus-5-5`. Logs are in `lab/c3/lane31/` (git-ignored), one file per run.

Owner decision during this work (2026-12-24, arm L, CAMPAIGN.md end, commit `f4522ca`): the lane may hold derived in-memory copies, and
its speed counts for the lowered goal. So Part B plans the branch with copies in full, and Part C's cell is built around the re-laid copy.

## Part A. Served-model checks of patch 0037 (tom-lane-stage1.md section 4)

**Set-up checks.**
- Model files (`lab/c3/lane31/sha256.txt`): Yi `702cc2eb…a299`, Llama-2 `8eb4952f…a4bf`, DeepSeek `f403ddc2…5118`, equal to the
  full hashes in the campaign documents and to the prefixes in `results.csv`.
- Builds: `lab/llama.cpp-c3lane` (0037) and `lab/llama.cpp-c3lane-base` (the same tree without 0037), both on kit r51's series + 0006 at
  HEAD `40b0c01`. `git diff HEAD` of the lane tree hashes to `4c324834…2f32`, which is 0037's sha256. `cmake --build` had nothing to do in
  either tree. Flags: `-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_NATIVE=OFF`, Release.
- Runner `lab/c3/lane31/run_a_c_b.sh`. It writes one log per run, `a-<build>-<model>-<setting>.log`, `c-gpu34-<model>-ub1.log` and
  `b-emu<split>-<model>-ub1.log` (section 4's example loop overwrote its logs across batch settings), plus `progress.txt`. The environment
  is scrubbed of `VOLLIE_C3_LANE` for (a).

**Thread counts (a deviation from section 4's `-t 8`).** At `-ub 1`, `-t 8` ran 226 s per chunk on this laptop. `-t 6` ran 20 s and `-t 4`
24 s (*host*; two other agents' Python processes held whole cores, and 8 spinning threads stalled at the barriers). So `-ub 1` runs use
`-t 6`, and `-b 512` and `-ub 32` runs use `-t 8`. Both sides of every compared pair use the same `-t`. **Observation:** the stock per-chunk
value at `-ub 1` depends on the thread count. Yi chunk 1 is 5.0319 at `-t 8` (as in memo-27's b1s gate) and 5.0028 at `-t 6` (4.9855 at
`-t 4`). So a `-ub 1` gate must fix `-t` on both sides. I did not look for the cause. Logs: `ttest-t4.log`, `ttest-t6.log`,
`a-base-yi15-6b-ub1-t8-aborted.log`.

**(a) knob unset = base build: PASS, 9 of 9.** All 40 per-chunk values are identical in every cell, and no `vollie lane` line was printed (*host*).

| subject | `-b 512` (t 8) | `-b 512 -ub 32` (t 8) | `-b 512 -ub 1` (t 6) |
|---|---|---|---|
| Yi | identical, [40] 7.6862 | identical, [40] 7.6809 | identical, [40] 7.6897 |
| Llama-2 | identical, [40] 7.4054 | identical, [40] 7.4065 | identical, [40] 7.4035 |
| DeepSeek | identical, [40] 8.2228 | identical, [40] 8.2261 | identical, [40] 8.2259 |

Files: `lab/c3/lane31/a-{base,off}-<model>-<setting>.log`. The Llama-2 `-b 512` pair was rerun at `-t 8` after a first base run at `-t 6`
(`a-base-llama2-7b-b512-t6-replaced.log`, kept).

**(c) GPU = emulation on the served rows (host GPU, Apple M4 Pro OpenCL; 2 chunks, `-ub 1`, split 0.34, cap 5,000 ms, `verify`): PASS.**

| subject | GPU ops | emulated | faults (enq / evt / trip) | `verify_mis` | wrapped |
|---|---|---|---|---|---|
| Yi | 228,285 | 0 | 0 / 0 / 0 | **0** | 1,057.5 MB |
| Llama-2 | 228,285 | 0 | 0 / 0 / 0 | **0** | 1,241.0 MB |
| DeepSeek | 213,921 | 0 | 0 / 0 / 0 | **0** | 1,162.4 MB |

Every GPU row equals the emulation bit for bit on the Apple GPU. This says nothing about the Adreno (Part C's `id` cell). `rss_anon_delta_kb`
is -1 on macOS (no `/proc`). Files: `lab/c3/lane31/c-gpu34-<model>-ub1.log`.

**(b) emulated lane at or below same-build stock × 1.05 and the absolute budget, `-ub 1`, 40 chunks (`-t 6`): PASS at 40 chunks on all
three subjects.** `VOLLIE_C3_LANE=emu`, split 0.34. The stock side is (a)'s `a-off-<model>-ub1.log`: same build, same `-t`, knob unset.

| subject | lane (emu, 0.34) [40] | same-build stock [40] | ratio | × 1.05 line | absolute budget, `-ub 1` (full set) | lane ops (all emulated) |
|---|---|---|---|---|---|---|
| Yi | 7.6757 | 7.6897 | **0.9982** | 8.0742 | 8.8048 | 4,557,245 |
| Llama-2 | 7.4107 | 7.4035 | **1.0010** | 7.7737 | 8.1314 | 4,557,245 |
| DeepSeek | 8.2215 | 8.2259 | **0.9995** | 8.6372 | 9.1671 | 4,270,497 |
| DeepSeek, split 1.0 | 8.2188 | 8.2259 | **0.9991** | 8.6372 | 9.1671 | 4,270,497 |

All *host*. The absolute budgets are full-set values (served stock × 1.05, `results.csv` S3 freeze). A 40-chunk value is not a full-set
result, so this is the 40-chunk screen that the lead asked for, not the gate. **The GPU equals the emulation in the served runs too:** (c)'s
chunks 1 and 2 are equal to (b)'s on all three subjects (Yi 4.9768 / 6.9270, Llama-2 5.7924 / 6.3308, DeepSeek 5.1193 / 6.9553).
DeepSeek's half-precision arithmetic (mode 2) is now checked at 40 chunks. Files: `lab/c3/lane31/b-emu34-<model>-ub1.log`,
`b-emu100-deepseek7b-ub1.log`.

**Full-set runs of (b): not started (the lead decides).** Expected time on this laptop, from the 40-chunk runs (*host*, with the other
agents' load as tonight): the emulated lane runs at 41 / 45 / 43 s per chunk (Yi / Llama-2 / DeepSeek), and the same-build stock at `-ub 1`
at about 14 to 21 s. At about 655 chunks per subject (the exact count depends on the tokenizer), that is about 7.5 / 8.2 / 7.8 h for the
lane plus 2.6 to 3.8 h for the stock, per subject. About **31 to 34 h serial for the three subjects**. DeepSeek at split 1.0 adds about
16 h (90 s per chunk). The `-b 512` and `-ub 32` full sets add little (the lane takes only the odd one-column op there; 0037 section 1).
Note that the stage 2 build will compute mode 1 or 2 depending on Part C's `id` result on the Adreno, so a full-set gate is better spent
on the stage 2 build's mode than on 0037's.

## Part B. Stage 2 plan (no build yet)

### B.0 The branch without copies, set aside

Stage 1 wraps the served pages (`CL_MEM_USE_HOST_PTR`) and runs a plain-layout kernel. This is set aside for three reasons. First, every
fast GPU kernel we have measured reads upstream's re-laid layout (R84 row 28.86 GB/s, R86 P row 24.23 GB/s, *device*), while the only
plain-layout kernel ever measured ran at 1.88 GB/s (R69, *device*). Second, upstream's OpenCL backend says `USE_HOST_PTR` is not zero-copy on Adreno, so
the "no copy" may be a hidden anonymous copy anyway. Third, arm L now allows the copy and counts it. Stage 1's code stays: its op hook,
split table, join interface, fault paths and emulation fallback are what stage 2 builds on. Only `vl_weights` and the kernel change.

### B.1 What stage 2 is (arm L)

One-column `MUL_MAT` ops on plain Q4_0 body weights (`attn_q/k/v/output`, `ffn_gate/up/down`) give rows [0, g) to the GPU. The GPU reads
a **re-laid copy** of those rows: upstream's noshuffle layout, q as an `image1d_buffer` (CL_R / UINT32) and d as a half buffer. The
kernel is upstream's `kernel_gemv_noshuffle_q4_0_f32`, the one R84 and R86 P measured. The CPU keeps rows [g, n) on the served mapped pages with the stock or no-sub dot. With
the optional step B.6 it reads CPU strip copies with K1 under the column rule instead.

### B.2 Code needed, and what it reuses

| piece | what | reuses | size (*estimated*) |
|---|---|---|---|
| copy builder | At the first lane op (or at load when `VOLLIE_C3_LANE_EAGER=1`), for every lane weight: one plain upload of rows [0, g) into a temporary device buffer, then upstream's `kernel_convert_block_q4_0_noshuffle` and the two `transpose_16` kernels, as `ggml_backend_opencl_buffer_set_tensor` does for Q4_0 on Adreno. Keep the q image and the d buffer; free the temporary. Concatenate the rows of ops that share one launch (B.4) into one copy. | upstream's convert and transpose kernels verbatim (embedded, as 0005 / 0036 embed upstream's gemv); 0036 `up()` and `make_hmat` as the CPU reference of the layout for the host check | 350 lines |
| GPU row kernel | upstream `gemv_noshuffle_q4_0_f32` (general, plus the `_spec` builds for 4096 / 11008 where they apply), upstream's build options. If Part C shows the Adreno build with `-cl-mad-enable` is not bit-identical to the emulation, build without it and with `#pragma OPENCL FP_CONTRACT OFF` prepended (the "nm" form of Part C). | 0005 / 0036 kernel text, `kopts`, `launch()` argument order and sizes | 120 lines |
| launch / join | 0037's `vollie_lane_launch` / `vollie_lane_join` unchanged in shape. The launch also covers the ops of its group (B.4): thread 0 looks ahead in `threadpool->cgraph` for the next nodes with the same `src1` and lane weights. The join of a later member only checks the shared event. | 0037 (whole), 0029's deadline wait (`spin_ev`, cap) | 200 lines |
| pre-flight at load | One timed dispatch per launch group shape, like 0029/0030's two-stage pre-flight. A group whose projected device time is over the cap (`VOLLIE_C3_LANE_CAP_MS`, 16 ms as 0029 for UI safety; R84 proved long dispatches corrupt the screen) gets no copy and stays on the CPU. | 0029 / 0030 `preflight()` logic, without the strip prefix | 80 lines |
| fallback rows | Unchanged from 0037: a fault computes rows [0, g) with 0006's emulation from the served pages. Under B.5 these pages may be cold, so they fault back in: the fallback is slow, but its output is right. | 0006 (`vollie-x3emu.h`), 0037 | 0 |
| CPU rows | stock dot, or 0017 no-sub (bit-identical), or 0035 b1s (bit-identical; D killed in R86 decode, but 2 to 5 % faster clock-matched) | 0017, 0035 | 0 |
| residency | B.5 | campaign 2's touch (c2 0012), 0020 `mlock` pattern, 0002 `hdr` meminfo lines | 150 lines |
| head | optional: Q6_K head rows on the GPU (0031's r84c kernel, upstream's `gemv_noshuffle_q6_k_f32`), same split rule | 0031 | 200 lines |

Total for stage 2 without the head and without B.6: about 900 lines on top of 0037, plus kit wiring (app env strings and parser). I put it at
3 to 4 working sessions to the first host-checked build: 1 for the builder and kernel, 1 for groups, pre-flight and residency, and 1 or 2
for host gates (bit identity knob unset, emulation = GPU on the host, perplexity gates).

### B.3 Split formula with R86's pair rates

For a launch group of B bytes, the GPU takes a share f of its rows. GPU time f·B/R_g + t_j equals CPU time (1 − f)·B/R_c when

  f = R_g/(R_g + R_c) − t_j·R_g·R_c / ((R_g + R_c)·B),   group time = (B + t_j·R_g)/(R_g + R_c).

Inputs: R_g = 24.23 GB/s (GPU row kernel beside K1, R86 P, *device*), R_c = 12.95 GB/s (K1 beside it, *device*), and t_j = 200 us
(R86 J launched join, the lower of 200 and 232, *device*). **The CPU rate for stock or no-sub rows beside the GPU was not measured.** K1's
12.95 counts touched bytes of a strip kernel. Part C measures the no-sub figure. Until then I give a bracket: 12.95 (the bus is shared
and saturated: P's pair moved 37.2 GB/s) to 19.5 (no-sub alone about 25 GB/s, R86's b1s cell 25.76, times K1's loss beside the GPU,
12.95 / 16.6 = 0.78). Both bracket ends are *estimated*.

Base share R_g/(R_g + R_c) = 0.652 at R_c 12.95, or 0.554 at 19.5. The join term is t_j·R_g·R_c/(R_g + R_c) = 1.69 MB at 12.95, or
2.16 MB at 19.5. It is divided by the group's bytes. Group bytes per layer (*estimated* from the GGUF shapes, 18 B per 32 weights):
q, o 9.44 MB; k, v 1.18 MB (Yi) or 9.44 MB (Llama-2, DeepSeek); gate, up, down 25.36 MB each.

| group (4 joins per layer) | B, Yi / Llama-2 and DeepSeek | f at R_c 12.95 | f at R_c 19.5 |
|---|---|---|---|
| q+k+v | 11.80 / 28.31 MB | 0.509 / 0.592 | 0.371 / 0.478 |
| o | 9.44 MB | 0.473 | 0.325 |
| gate+up | 50.72 MB | 0.618 | 0.511 |
| down | 25.36 MB | 0.585 | 0.469 |

The GPU copy at these shares is 1.82 / 2.16 / 2.02 GB (Yi / Llama-2 / DeepSeek) at R_c 12.95, or 1.45 / 1.74 / 1.63 GB at 19.5. That
is more than the 1.1 to 1.2 GB at f 0.34 written in arm L. **The size in the pre-registration has to follow the measured split.** f 0.34
is not the right share for this pair: the GPU is the faster partner (*estimated*). Part C's cell can be run at a larger copy (knob
`VOLLIE_C3_L31_GB`).

Body plus joins per token, from the group time above (*estimated*; head, attention, norms and the rest are not included, and Bonnie's
table is the authoritative price):

| joins per layer | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| 7 (stage 1, each op its own launch) | 113.0 ms | 127.2 ms | 119.2 ms |
| 4 (groups below) | 100.4 ms | 114.7 ms | 107.5 ms |
| 3 (FFN split as tensor parallel, B.4) | 96.3 ms | 110.5 ms | 103.6 ms |
| 2 (attention also split by heads) | 92.1 ms | 106.3 ms | 99.7 ms |

All rows use R_c 12.95. At R_c 19.5 the body term falls by 15 % (37.2 to 43.7 GB/s; 4-join row 85.4 / 97.5 / 91.4 ms). The head adds
5.8 / 2.9 / 9.3 ms if it is also split at the pair rate (215 / 108 / 344 MB Q6_K), and more on the CPU alone. So the 2-join row with the
head on the lane gives at most 10.2 / 9.2 / 9.2 tok/s from body + head + joins alone, before attention, at R_c 12.95. At 19.5 it gives
12.0 / 10.8 / 10.8 (all *estimated*; script `memo-31-work/tom_split31.py`). Part C's no-sub-beside-GPU rate decides
which end holds. Attention and the other terms come on top.

### B.4 Joins per layer: from 7 to 4, 3 or 2

- **7 to 4 (copies make it free).** q, k and v read the same input (the attention norm's output). gate and up read the same input (the
  FFN norm's output). With copies, each group's GPU rows are concatenated into one re-laid copy at load, so the group is one dispatch with
  M = g_q + g_k + g_v (or 2·g), one flush and one join. o and down keep their own launch. The graph is not changed: the first member's
  node launches the group (look-ahead in `threadpool->cgraph` for nodes with the same `src1`), and the others join the same event. Risk:
  the look-ahead must refuse if anything between the members writes `src1` (it does not in llama's graph, but it is checked by pointer).
- **4 to 3 (tensor-parallel FFN).** The GPU computes gate and up for rows [0, g), then SwiGLU on those g elements, then down's partial
  sum over columns [0, g), all in one queue with one flush. The CPU computes rows [g, n) of gate and up, SwiGLU on its elements, and down
  over columns [g, n) (blocks g/32 .. nb of every down row; g a multiple of 32). The join adds the two partial vectors. The GPU's down copy
  holds columns [0, g) of all rows. This is a **further numerics change**: down's sum is split in two, and the GPU's SiLU must match the
  CPU's `ggml_v_silu` bit for bit, or the emulation fallback is no longer identical to the GPU path. The SiLU port uses `fma()` for
  `vfmaq` and `-cl-fp32-correctly-rounded-divide-sqrt`. Feasible, but it is its own gate. The CPU side needs the GLU node and down to run
  on a sub-range (inside ggml-cpu, keyed by node names `ffn_gate-<il>`, `ffn_up-<il>`, `ffn_swiglu-<il>`, `ffn_down-<il>` at `620d2225c`).
  About 300 lines.
- **3 to 2 (attention split by heads).** q, k, v and attention for the GPU's heads, then o's partial sum over those heads' columns.
  This needs a KV cache copy on the GPU and an attention kernel. It is a stage 3 item.

Two joins per layer is the floor for this layout, because each sublayer ends in a norm that needs the whole vector.

**In the first speed build:** 7 to 4 (grouping), as Bonnie's price asks (worth 0.6 to 1.2 tok/s, *estimated*, `bonnie-lane31.md` section 2).
4 to 3 comes later, behind its own perplexity gate.

**The chain in R86 block J (lead's question 3, from 0036's code).** In the chain form, iteration n enqueues `[pad] copy(n+1) gemv(n+1)`
and then calls `XC.Flush(g.qp)` for them alone. `gemv(n)` had gone out in the previous iteration's flush. So **the chain always began a new
submission exactly at the gemv-to-copy boundary.** The launched form is the same: `relaunch` writes the input, enqueues the gemv and
flushes on its own. So both forms measured the gap across a submission boundary. The chain's hits waited the margin plus about 200 us, and
the launched join's p50 was 200 to 232 us. Both fit one fixed cost per new submission on the Adreno (kgsl command-batch start: preamble,
cache maintenance, timestamps) that a queued kernel inside the same submission would not pay. R76 put a further kernel inside one
submission at about 14 us. This is a hypothesis, not a result.

**Proposed cell, single-flush chain (not built).** Block J's harness with one change: one flush carries D joins
(`gemv(n) [pad] copy(n+1) gemv(n+1) [pad] copy(n+2) ...`, D = 4 to 8, as one layer of grouped launches would). The host writes each input
when the gemv before it ends (poll its event, as now), and a miss relaunches as now. It prints the join gap inside a submission and at its
boundary separately, as mean, p50 and p90. If the in-submission gap is near the margin plus 14 us, the runtime should queue a layer's GPU
work in one flush. The pads are still bounded by the cap. About 120 lines on 0036's block J.

### B.5 Building the copies, the served pages, and the residency gate (arm L)

- **Build at load.** The copy is built once per process from the mapped served file (the file is not touched), on the GPU, by
  upstream's convert kernels. Only the GPU's rows of each tensor are uploaded (about 1.5 to 2.2 GB in total, B.3). The time is about 1 to 3 s
  (*estimated*: one read of the rows from the page cache, one GPU conversion). No disk cache: the conversion is cheap, and a cache file would
  write 2 GB to flash for nothing. Any failure (allocation refused, convert error, pre-flight trip) frees what was built and runs the
  process without the lane (stock CPU path, a logged reason). The served pages are touched only after every copy is built and checked.
- **Served pages of rows the GPU owns.** After the copies are built, those byte ranges (each tensor's rows [0, g), shrunk to whole pages) are
  dropped from the decode's working set. They get `madvise(MADV_COLD)` and are left out of campaign 2's touch and keep-warm passes (c2 0001
  `keep-warm`, 0012 `touch-nice`). MADV_COLD needs no I/O and is undone by any access, so the fallback still works. `MADV_PAGEOUT` is a
  knob variant (`VOLLIE_C3_LANE_DROP=pageout`) for when memory pressure shows. Without the drop, the resident set grows by the copy's size
  (served body + 1.5 to 2.2 GB), which campaign 2's page-cache lessons say an 8 GB phone will not hold.
- **The residency gate, printed by every run.** These lines come at run start, after warm-up, and at run end:
  1. `mincore()` over the CPU's served row ranges of every lane tensor, plus the head and the other CPU-read weights: resident fraction. The line is
     ≥ 0.99 at start and end (the threshold goes in the pre-registration).
  2. `ru_majflt` over the timed decode, from `getrusage`. The line is 0 or a small written number, as in R75 x4r.
  3. The GPU copy: kgsl memory of the process, from `/sys/class/kgsl/kgsl/proc/<pid>/` where it can be read, else
     `/sys/class/kgsl/kgsl/page_alloc` (global). The value must not fall during the run. Also `/proc/self/status` RssAnon, VmSwap, and
     `/sys/block/zram0/mm_stat` before and after. kgsl pages are not on the LRU on the SD888's kernel (5.4), so loss would show as a fall
     in kgsl memory or as a device-lost error. Both are printed.
  4. A content check: every N-th GPU op (default 1 in 4096) is recomputed by the emulation and compared (0037's `verify`, sampled). One
     mismatch makes the run void.
  A run that fails 1 to 3 is "not resident", not a speed (arm L). A run that fails 4 is void.
- **Touch and hold cover only the CPU's ranges** (Bonnie section 5). The kit's touch, hold and "MB missing" steps cover the whole file today.
  They must be given the CPU's row ranges, the head and the embeddings, or the hold pulls the GPU's 1.5 to 2 GB back in. This is an app
  change (the kit's residency step reads a range list the runtime writes at load) plus a runtime export of that list.
- **A GPU fault makes the run "not resident".** After a fault the fallback reads the GPU's served rows, which are cold. The run then prints
  `lane_fallback=1` with the major faults it caused. It is scored as "not resident", even when its output is right.

### B.6 Later option: CPU strip copies (K1 under the column rule)

**Stage 2 is planned with dense CPU rows and no strip copy** (lead, 2026-12-24, from Ebony's reading of R86: strips beside the GPU are
worth no more than dense rows). Strips stay a later option that depends on E31-2. The rest of this section is kept as the plan for that option.

This is a separate, later step, because it costs 2.0 to 2.4 GB (*estimated*). 0032's `VOLLIE_C3_STRIP` already builds strip copies
for listed weights. Stage 2 would build them for rows [g, n) only (0032's `to_strip` over a row range) and drop the served pages of those
rows the same way (B.5). The memory then stays about the served body: the GPU copy plus the strips replace the served body pages. The
decision rule is a rate rule: K1 at keep 0.6 moved 12.95 GB/s of touched bytes beside the GPU, which is 21.6 GB/s of dense-equivalent
work (12.95 / 0.6, *estimated*). So strips pay only if no-sub beside the GPU (Part C) is below about 21 GB/s. They also need the column
rule's budget (0032's gates; Llama-2 at 40 % was 1.0323 at `-ub 1`, *host*), and DeepSeek's and Yi's gates are not run.

### B.7 Failure paths

| event | what happens | output |
|---|---|---|
| no OpenCL, no GPU, build error | lane off before any copy, stock CPU path | stock |
| copy allocation or convert error, pre-flight over the cap | everything freed, lane off for the process, reason logged | stock |
| one group refused by pre-flight | that group stays on the CPU, the others run | lane numerics (group stock) |
| enqueue error | that op's GPU rows emulated (0006), lane stays up | identical to the GPU path |
| cap trip or event error | rows emulated, GPU off for the process (sticky), stage buffer leaked (0037) | identical |
| device lost / kgsl reclaim | as an event error; the residency line shows it, the run is "not resident" | identical, slow |
| `verify` sample mismatch | counted, run void | |

"Identical" holds only if Part C's identity cell passes on the Adreno. If it does not, the fallback gives the emulation's rows, which are
within the budget (they are what the perplexity gate ran) but not bit-equal to the GPU's rows. The lead decides whether that is allowed.

## Part C. First phone cell (probe only)

**Patch:** `patches/llama.cpp-c3/0038-l31-lane-cell.patch`, sha256 `0cce85536bb60da492b499f584fc2000ef8881a5f95c35a7f4caf9dde665fc05`,
286 lines (254 added to `src/llama-vollie-probe.cpp`, the `known` list line changed). It applies to kit r52's tree (`lab/llama.cpp-c3r52`), whose
native libraries are r53's, and reproduces `lab/llama.cpp-c3l31` byte for byte (`git apply` in a scratch copy). Probe only: no graph calls it.
**Off unless `VOLLIE_C3_L31=1`** (with `VOLLIE_PROBE` set, as every block). It is built around the re-laid copy, which is the main path
since arm L. The plain-layout and `USE_HOST_PTR` cells were dropped: they are not cheap (they need a 1 GB file-backed wrap), and B.0 sets
that branch aside.

**Cells, in order (one block, `l31`, about 3 to 4 min per subject at the defaults, *estimated*):**

1. `id`: **Adreno bit-identity with the emulation.** The re-laid row kernel is built three ways. "up" is upstream's
   `gemv_noshuffle_q4_0_f32` with upstream's options, the kernel R84 and R86 P measured. "nm" is the same source with
   `#pragma OPENCL FP_CONTRACT OFF` and without `-cl-mad-enable`. "bad" is a broken control: the low nibble is decoded wrong. Each is
   compared row by row (bit for bit) with 0006's emulation, mode 2 (multiply and add rounded apart, what 0037's fallback computes) and
   mode 1 (fma). Shapes K = 4096 and 11008, 512 rows. Scale configurations: file-like, any finite up to 8,188 (so the half product stays
   finite), subnormal, and ±0 / ±8,188 mixed. Inputs: normal, tiny (×1e-30, so products are subnormal in f32), and large (×1e4).
   The line prints `match=mode2|mode1|none`, and `caught=` for the control.
2. `src` / `copy`: **the GPU copy at the design size, built from a real served file.** `VOLLIE_C3_L31_FILE` names the file. The app
   has to pass the subject's served path, so **a real model file is needed** for cells 2 to 4. Without one only `id` runs (`void=nofile`).
   The file is mapped read-only as llama maps it. Its bytes are cut into 25,362,432 B chunks (one 11008 x 4096 Q4_0 matrix each), and
   rows [0, g) of every chunk are the GPU's, g = `VOLLIE_C3_L31_SPLIT` (0.5) × 11008. On a 3.8 GB file that is about 1.9 GB of GPU copy
   and 1.9 GB of CPU-read file pages, the totals of Bonnie's section 5. The GPU's rows are re-laid (0005's noshuffle conversion) into
   device buffers. Building stops early if MemAvailable falls under 400 MB (`VOLLIE_C3_L31_MINAVAIL_MB`), which is printed as
   `stopped=lowmem`. Then the GPU's served pages get `MADV_COLD` (`VOLLIE_C3_L31_DROP=cold|pageout|none`), and the CPU's ranges are
   touched once, as the kit's touch would do for the CPU's ranges only.
3. `rate`: **CPU no-sub and b1s rows beside the re-laid GPU row kernel**, ABBA, 10 s cells: G, Cn, Cb, Pn, Pb, Pb, Pn, Cb, Cn, G, then
   Gnm. G is the GPU kernel alone, cycling over all copies (so it reads 1.9 GB, not a cached 25 MB). Cn and Cb are four CPU threads on cpus
   4 to 7 (pins held and checked, 0036's `pin_hold`) on the CPU's file-backed rows, with 0017's no-sub dot or 0035's b1s (d84's verified copies).
   Pn and Pb are both at once. Gnm is the "nm" build alone, in case the Adreno needs it for identity. Each line prints `gpu_gbs`,
   `gpu_dev_gbs`, `cpu_gbs` per thread, pins, faults and clocks (0036's `clk46`). The GPU side is 0036 block P's feeder: 0029/0030's
   pre-flight, batches inside the cap, a deadline on every wait, and a launch over the cap voids the cell.
4. `res`: **residency.** Pn for 30 s (`VOLLIE_C3_L31_RES_SECS`) with a `mem` line every 5 s. Mem lines also come at start, mapped,
   copied, touched and end: RssAnon, RssFile, VmSwap, MemAvailable, SwapFree, cumulative major and minor faults, the `mincore` resident fraction
   of the CPU's ranges and of the GPU's served ranges, kgsl `page_alloc`, `/sys/class/kgsl/kgsl/proc/<pid>/*` (`e<errno>` if SELinux
   refuses), and zram `mm_stat`. This is Bonnie's open question 1. 30 s covers about one PD prefill plus a short decode. A full decode
   residency check needs the stage 2 runtime.

No cell has a join, so no join mean is printed here. Every join cell from now on prints mean, p50 and p90 (lead's item 2). The
single-flush chain cell (B.4) is proposed, not built. E31-2's K1g cells are not in 0038: they wait for the lead after E31-1's pass, and
must not lengthen this block.

**Host checks (*host*, Apple M4 Pro; function only, no rate on this machine means anything for the phone):**

| check | result | file (`lab/c3/lane31/pc/`) |
|---|---|---|
| builds, host test flags (`-DVOLLIE_R46_HOST_TEST`) | no warning in the new lines (the two `-Wcast-qual` warnings are in the old `Out` struct) | build log not kept |
| knob unset: `l31` returns -1, nothing printed | pass | `knob-unset-l31.txt` |
| knob unset: old blocks equal the build without 0038 (hdr, r46a with `VOLLIE_C3_R46_V2=1`, r84d, r86k; base = `lab/llama.cpp-c3r86p/build-h86t`, whose probe file is byte-identical to r52's) | pass: 504 lines each; after removing timing, clock and count fields, the only differences are the library path and `batch=19` vs `20` in two r86k cells (batch comes from a timed pre-flight). Every identity, sha256 and mismatch field is equal | `unset-old.txt`, `unset-new.txt` |
| `id` on the Apple GPU (HOST_SHIM build of the same source) | "up" **= mode 1 in 12 of 12** configurations (mode 2 differs in 382 to 452 of 512 rows); "nm" **= mode 2 in 12 of 12**; no NaN rows | `nofile-l31.txt` |
| broken control | caught in 12 of 12 (512 of 512 rows differ from both modes) | `nofile-l31.txt` |
| injected broken kernel in place of "up" (`VOLLIE_C3_R86_TEST=kbad:l31`) | `match=none` in 12 of 12 | `kbad-l31.txt` |
| file cells on Yi's file (0.3 GB span, 2 s cells, 5 s res) | every cell runs: 11 chunks, 139.5 MB copy, pre-flight trip 0, all 11 rate cells and res `void=0`, mem lines printed (Linux fields -1 or `e2` on macOS, `dropped=0` without `madvise` COLD) | `file-l31.txt` |
| NDK r28.2, arm64, `android/build_cpu.sh`'s configuration, target `llama` | `libllama.so` links; no warning in the new lines. Never run on a phone | `lab/llama.cpp-c3l31/build-ndk` |

**What the host's `id` result means for stage 2 (*host* only).** Upstream's build of the re-laid kernel matched the **fma** emulation (mode
1), not mode 2, on the Apple GPU. 0037's fallback computes mode 2. If the Adreno behaves the same, the stage 2 runtime must do one of two
things: build its kernel as "nm" (identical to mode 2, rate to be read from Gnm), or switch the fallback to mode 1. Both are one-line
choices. The perplexity gate must then run on that mode: 0006's mode 1 was not gated at full set, while T-N1 gated mode 2. The phone cell decides.

**Not checked:** anything on the Adreno (identity, rates, kgsl lines, whether `MADV_COLD` leaves the GPU's served pages cold under
pressure); the parser (`tools/c3_probe_parse.py` does not read `l31` lines yet); the app wiring (`VOLLIE_C3_L31_FILE` per subject, a
button); the kit.

## E31 items (Ebony's list, through the lead)

### E31-1 K1g identity (host, no model): PASS

`memo-31-work/tom_k1g_check.c` includes `tools/c3_k1v_bench.c` (its `main` renamed) and reuses K1, `to_k1`, `build_lists` and the
bench's weight generator (scales of +-0, subnormal and large values; input blocks with d = 0 and d = 60000). K1g's layout is built from K1's.
The kernel is K1's body with only the line address changed. It runs with and without one `PRFM` of the next tile's line of the same column
(that line is the next 64 B). Output: `lab/c3/lane31/e311-k1g.txt`.

- Shapes 11008x4096, 4096x11008, 4096x4096; keeps 0.58, 0.60, 1.0; G 4, 8, 16; PRFM off and on: **54 of 54 cells, 0 mismatching rows
  against K1 (memcmp), and lines touched equal to K1's in every cell** (*host*).
- Broken control (column line at 4·Gl + t'·32 + j, a wrong address): **caught in 27 of 27** (every row differs).
- 4 KB pages per tile pass, keep 0.60, K1 against K1g (mean / max, from the address arithmetic, not a measurement):

| shape | K1 | G 4 | G 8 | G 16 |
|---|---|---|---|---|
| 11008x4096 | 72 | 285 / 288 | 566 / 576 | 1,084 / 1,133 |
| 4096x11008 | 194 | 774 | 1,547 | 3,012 |
| 4096x4096 | 72 | 288 | 576 | 1,126 |

The wide shape at G 8 gives 1,547 pages per pass, matching Ebony's 1,548. That is above the 1,280-entry L2 TLB she quotes (not checked
here), so the wide shape wants G 4 in E31-2. No speed was read on the M4.

### E31-3 rule on rows [0, g) only (host perplexity)

**Not yet run when this report was handed back.** Build `lab/llama.cpp-c3p1g`: `lab/llama.cpp-c3p1`, which is 0032 on kit r50's tree, plus a lab-only row bound
(`VOLLIE_C3_COL_ROWS=f`). In the masked form, the rule then applies to weight rows [0, g) only, g = floor(f·n/32)·32. Rows [g, n) read the
unmasked input, through two stock calls on row views with a barrier between them, plain rows only. This is not a patch. The runner
`lab/c3/lane31/run_e313.sh` started after Part A (2026-12-25 04:37). It first runs a 4-chunk sanity check on Llama-2: rows 0 must equal
stock, and rows 1.0 must equal the full rule. Then, per subject and at `-b 512` and `-ub 1`, 40 chunks, `-t 6`: stock, the full rule
(sidecars `yi-42`, `llama2-40kv`, `deepseek-38kv` of memo-26), rows 0.5 and rows 0.65. Logs go to `lab/c3/lane31/e313/`, with
`progress.txt` there. Expected about 5 to 6 h (*host*). The score is (rows − stock) ÷ (full − stock) at chunk 40 on each subject and setting:
pass ≤ 0.65, kill > 0.9.
**Sanity check, done (*host*, Llama-2, `-b 512`, 4 chunks):** rows 0 = stock (5.7960 / 6.3465 / 7.0095 / 7.9912), and rows 1.0 = the full rule
(5.8034 / 6.6009 / 7.2866 / 8.3315). So the rule is active, and the row bound adds nothing at its two ends. Files: `e313/san-*.log`.
