# Lane repair (0043) for R90 (Tom, 2026-12-26)

Pre-registration: [prereg/R90-lane-repair.md](../../prereg/R90-lane-repair.md). I did not change any of its lines.
Nothing here is committed. No kit was built or uploaded. Every number below is *host* (Apple M4 Pro laptop, function only) or
*estimated*; none is a phone number. Host timings are not used for anything.

## 1. What is built

| file | what |
|---|---|
| `patches/llama.cpp-c3/0043-lane-repair.patch` | `ggml/src/ggml-cpu/vollie-lane.h`, `vollie-lane-cl.h`, `ggml-cpu.c` (one line). 986 lines, sha256 `8776010382b728c24ab12fcda263064230a2544bd08653826f9a458b0f5e1a90` |
| `lab/llama.cpp-c3lane3` | the tree: a copy of `lab/llama.cpp-c3r89` (kit r56's tree) + 0043. `c3r89` and `c3lane2` are untouched |
| `lab/c3/lane3/` (git-ignored lab files) | kernel sources `lane_gemv.cl`, `lane_ctl.cl`, `lane_w88.cl`, the generator `mkclh.py`, host scripts `ident.sh`, `gpuemu.sh`, `gpuemu-ub1.sh`, `tiny.sh`, `armswitch.sh` + `armswitch3.cpp`, `screen.sh`; logs in `t/` |

**Series.** Kit order: r55's series, then 0006, 0037, 0041, 0042, 0043. 0043 applies on kit r56's tree as it is (0041 with the lead's
section-9 changes, sha256 `bae138eb…8f59`). Checked: a fresh copy of `lab/llama.cpp-c3r89` + `git apply 0043` equals
`lab/llama.cpp-c3lane3` (`diff -rq`, builds and `.git` excluded). No private path in the patch. The older patches are not edited.
`patches/llama.cpp-c3/README.md` has no 0043 section yet (not asked; the lead or Annie can add one from section 2).

## 2. What changed

### 2.1 Cheap miss (prereg 1.1)

- `lane_copy` takes two more arguments, `want` (the product's sequence number) and `spin` (the slot of the spin before it, or -1).
  Work item 0 reads the host's number; if it is not `want`, or the spin before it ended below 0 (gave up = -1, discarded = -2), the
  copy writes **-4** into the product's seen word, copies nothing and returns. Otherwise it copies the input and writes the number
  it saw, as before.
- `kernel_gemv_noshuffle_q4_0_f32` takes two more arguments, `skip_slot` and `want`, and starts with
  `if (skip_slot >= 0 && ((volatile global int *) dst)[skip_slot] != want) return;`. Nothing else in the kernel changed, so a
  gemv that runs does the same arithmetic. `dst` is the shared memory's base (the output offset is applied later, as upstream does).
- **Visibility on the Adreno.** The seen word is written by the copy kernel (an `atomic_store_explicit` with release,
  `memory_scope_all_svm_devices` in the `svm_c11` form) and read by the gemv, which is the next command in the same in-order queue.
  Kernel completion in an in-order queue makes the copy's global writes visible to the next kernel, for fine-grained SVM as for
  buffers; no one writes that word while the gemv runs (the host writes a slot only when it hands out a fresh id from the 1,024-id
  ring, and at most about 16 ids are in flight). So every work item reads the same value and takes the same branch (no work item
  can be stranded at a barrier). The read is a plain `volatile` load: the gemv program is built with the gemv's options, not with
  `LANE_C11`. This is an argument from the OpenCL memory model, not a phone measurement; the phone's load identity runs the new
  gemv with the test active (it must see its own number and compute) before any product is used.
- **Host.** A product's rows are taken only when its seen word equals its sequence number (unchanged rule). A given-up spin, a
  discarded spin or a stale number all end as -4, so the old miss path runs: bump the epoch (queued spins leave at once, their
  copies write -4, their gemvs return), drop the queue, publish again, relaunch the product alone as `[copy gemv flag]`. The host
  learns of the miss when the flag after the empty gemv comes, a few tens of us after the spin gave up instead of after a whole
  gemv and the products queued behind it.
- **Miss definition (a choice, 5.1):** a spin that gave up skips its product even if the input arrives before the copy runs.
- The launched join (J) and the relaunch pass `spin = -1`; the load identity and the pre-flight pass their own numbers.

### 2.2 Spin and submissions (prereg 1.2)

`VOLLIE_C3_LANE_SPIN_US` defaults to 2,500 (R89: 500). `vl_queue_layer` puts at most two products in one submission, still under
the cap by the same projection (`sum(proj x 1.5 + 60 + spin_us) <= cap`); the existing rule that lowers the spin when one product with
its spin would not fit the cap is unchanged. Two layers stay queued ahead (now four submissions of up to two products).

### 2.3 Batches on the lane (prereg 1.3)

- **Every graph with the lane on uses it, batch or not.** A lane op is now a lane weight times contiguous f32 columns (any number)
  with a contiguous output. The weight table, the served ranges and the copies are built at the **first lane graph, batch or not**
  (0041: the first decode graph). Products first met later get late copies as before, in any graph. The plan (grouping q+k+v and
  gate+up by shared input) is the same in batch and decode graphs; the prompt's last layer, whose FFN has one column, is planned
  and run the same way.
- **GPU rows of a batch product.** At the product's first op thread 0 writes the K x N input into a lane device buffer
  (non-blocking `clEnqueueWriteBuffer`), then launches R88's two-column kernel on column pairs and its one-column build on an odd
  last column, all on the product's copy, then a non-blocking read of the M x N output into a lane-owned host buffer. Launches are
  packed per submission under the cap from the copy's measured projections (`proj2 x 1.5 + 60` per two-column launch,
  `proj x 1.5 + 60` per one-column launch); the first and last launch of each submission carry an event. At the join (thread 0,
  after its CPU rows) the host waits for the read's event (asked every 50 us; deadline `VOLLIE_C3_LANE_DEADLINE_MS + 3 x the
  projected total`), checks each submission's first-start to last-end time on the GPU's clock against the cap, and scatters rows
  [0, g) of every column into every member's output (member 0) or stage (later members).
- **The kernel** is `SRC_W88` of 0040 / 0042 (the source R88 / R89 compiled on the phone, `vl_src_w88` in `vollie-lane-cl.h`) with
  three changes: the no-contraction switch is `LANE_NOCONTRACT` (the lane's "nm"), the negative control `W88_BROKEN` is gone, and
  `offset1` (unused upstream) is the texel of column 0, so one input image holds all columns. Built in the child as programs `w2`
  (`-DNC=2`) and `w1` (`-DNC=1`) with the gemv's options. If either fails to build, the decode lane stays on and batch rows are
  emulated (same arithmetic).
- **Batch identity at every copy build.** For each fresh or rebuilt copy, input columns [x, -x] (x = the load identity's input):
  the two-column kernel on both columns must give the copy's reference rows (`ref`, the one-column GPU output, which equals the
  emulation) and `-ref` (IEEE rounding is sign-symmetric; +0 / -0 accepted as equal), and the one-column kernel on column 1 alone
  (input from texel K / 4, output at float M) must give `-ref`. The two-column launch's GPU time is the copy's `proj2_us`. A
  difference or a failed run turns the batch kernels off for the process (batch rows emulated).
- **CPU rows.** The CPU does rows [g, n) of every column on its existing path: single-member products (output, down) on the stock
  chunk loop from row g; multi-member products on 0041's one dynamic chunk list, now over every column (`ggml-cpu.c`: the column
  range of `mul_mat_one_chunk` is `[0, ne11)` instead of `[0, 1)`).
- **Stages.** A later member's stage is its whole output (every column). Stages are reused: a product whose first node comes after
  the last member of every earlier product starts again at offset 0 (side by side, a 512-token prompt's stages would need about
  1.3 GB on Llama-2; reused, the largest is about 22.5 MB, *estimated* from the shapes). Only the CPU writes stages.
- **Emulation arm and fallbacks.** `VOLLIE_C3_LANE=emu` now runs the same products as the GPU arm (0041 ran single ops in emu), and
  computes rows [0, g) of every column through 0006 (`vl_emu_cols`: 16-row tiles per column; for one column the tiles of 0041).
  Without a GPU the device limits do not enter the grouping (they do not bind for these subjects). Every fallback (no copy, batch
  kernels off, too many columns, a fault) uses the same emulation, so `-b 512` through `emu` equals the GPU path bit for bit
  (checked, 4.3).
- **Pages.** The GPU-owned served pages are dropped once after each copy build (load, rebuild after T, late copies) and **not**
  again after a batch (0041 did, because batches read every row on the CPU). While the lane is on, they are read only by the
  sampled checks (decode and batch; counted in `check_majflt`) and by emulation after a fault.
- **Faults in a batch:** enqueue error, read event error, the read over its deadline, a submission over the cap, the test hook
  `bfail`: the GPU is off for the process (`void=fault`), thread 0 emulates the product's GPU rows (all columns, one thread: slow,
  seconds on a 7B prompt), later products are emulated by all threads. The read target, the events and the device buffers are then
  never freed (the GPU may still write them). A dead GPU never writes graph memory: reads land in the lane's host buffer first.
- **Columns per batch product on the GPU: at most 1,024** (`VL_BMAXN`); more are emulated. llama's ubatch is 512 by default.
- Device and host buffers for batches grow on demand and are freed with the copies (lane off / emulated / context freed).

### 2.4 Counters (prereg 1.4)

A second line, printed right after every `vollie lane run=` line (same `run` and `end`). The old line keeps every field; `ops`,
`products`, `gpu_products`, `emu_products`, `subs` and the miss counters count decode graphs only (as in R89, where batches had no
lane), `graphs` still counts every lane-on graph. `void` is now also `check` when a **batch** check mismatched.

Per kind `k` in `qkv`, `out`, `gu`, `down` (decode products that ended on the GPU):

- `k_prod`, `k_miss` (products of the kind, and how many needed a relaunch),
- `k_gpu_last` (the flag was not up when thread 0 came to the join), `k_gpu_late_us` (mean host wait in those joins, us; a missed
  product counts here, with its relaunch),
- `k_cpu_last` (the flag was already up), `k_cpu_late_us` (mean of: thread 0's arrival minus (the input's publish time + the
  product's copy-start to flag-end time on the GPU's clock), clamped at 0; -1 when no profiling time was available).

Then `skipped` (misses whose seen word was -4), `skip_wrote` (test hook `canary`: a skipped product's output region was written),
`discarded` (queued products dropped behind a miss), and batches: `b_graphs`, `b_prod` (batch products on the GPU), `b_emu`
(emulated), `b_cols`, `b_launches`, `b_subs`, `b_gpu_us` (sum of the submissions' GPU time), `b_wait_us` (thread 0's wait at batch
joins), `b_faults`, `b_checked`, `b_check_mis`, `b_check_us`. GPU clock: `gpu_mhz` (last), `_min`, `_max`, `_mean`, `_n` and `_src`,
sampled every fourth lane graph from the first readable of kgsl's `gpuclk` (Hz), `devfreq/cur_freq` (Hz), `clock_mhz` (MHz) (the
probe's r35 order); `-1` and `src=none` when none is readable (then not tried again).

"Which engine ended last" is thread 0's view: it joins after its own chunks; the other threads may still be on their last chunk.

### 2.5 Sampled check (prereg 1.5)

Decode: unchanged, one GPU product in `VOLLIE_C3_LANE_CHECK` (4,096). Batches: in every batch graph one GPU batch product is checked,
the first one at or after plan index `(batch graph count) mod (products)` (so the kind rotates from prompt to prompt), on columns 0,
1, a middle pair and the last column (deduplicated): the emulation of the served rows, bit for bit, and the emulation's rows are kept.
A mismatch counts in `b_check_mis` and voids the run. Not the whole product: on one thread that would take seconds (choice 5.4).

## 3. Log lines

All on stderr. Unchanged lines keep their format (`knobs` shows the new default `spin_us=2500`).

| line | format |
|---|---|
| compile (new programs) | the 0041 compile line with `%s` = `w2` or `w1` (child files `vollie-lane-w2.*`, `vollie-lane-w1.*` in `VOLLIE_C3_LANE_TMP`) |
| batch kernels not built | `vollie lane: batch kernels not built: batch GPU rows emulated for this process` |
| batch identity (after every `copies built` line) | `vollie lane: batch kernels %s: %ld rows checked in all copies so far (two columns and one column), %ld differ` (`on` / `off`) |
| batch identity failed | `vollie lane: batch kernels %s on a copy of M=%lld K=%lld (%ld rows differ): batch GPU rows emulated for this process` (`failed` / `differ from the reference`); `vollie lane: batch buffers refused: batch GPU rows emulated for this process` |
| kinds | `vollie lane kinds run=%s end=%s` + for each of `qkv out gu down`: ` %s_prod=%lld %s_miss=%lld %s_gpu_last=%lld %s_cpu_last=%lld %s_gpu_late_us=%.1f %s_cpu_late_us=%.1f`, then ` skipped=%lld skip_wrote=%lld discarded=%lld b_graphs=%lld b_prod=%lld b_emu=%lld b_cols=%lld b_launches=%lld b_subs=%lld b_gpu_us=%.0f b_wait_us=%.0f b_faults=%lld b_checked=%lld b_check_mis=%lld b_check_us=%.0f gpu_mhz=%ld gpu_mhz_min=%ld gpu_mhz_max=%ld gpu_mhz_mean=%.0f gpu_mhz_n=%lld gpu_mhz_src=%s` (`gpu_mhz_src` = `gpuclk`, `devfreq/cur_freq`, `clock_mhz` or `none`) |
| batch check | `vollie lane: CHECK MISMATCH (batch, %lld columns) on %s: %ld rows differ from the emulation (run void)` (at most 8 per process) |
| GPU off, new reasons | `enqueue error (batch)`, `batch over its deadline`, `batch event error`, `a batch submission ran over the cap`, `test: batch fault` in 0041's `vollie lane: %s (%d) on %s: GPU off for this process, rows emulated` |
| dropped | unchanged format; now only after a copy build, never after a batch |

Real examples (*host*, `lab/c3/lane3/t/`; private paths replaced by `<TMP>`):

```
vollie lane: knobs split=0.460 (+0 overrides) cap_us=16000 spin_us=200 deadline_ms=1000 check=16 drop=1 res_every=0 kopt=nm emu_mode=2 clc=<TMP>/libvollie_clc.so tmp=<TMP>/tmp3 test=noflight
vollie lane: compile w2 how=clc rc=0 s=0.03 bin_bytes=7615 create_err=0 bin_status=0 build_err=0 exe=<TMP>/libvollie_clc.so opts="-cl-std=CL1.2 -DHOST_SHIM -DLANE_NOCONTRACT -DSIMDGROUP_WIDTH=64 -DNC=2"
vollie lane: compile w1 how=clc rc=0 s=0.03 bin_bytes=7615 create_err=0 bin_status=0 build_err=0 exe=<TMP>/libvollie_clc.so opts="-cl-std=CL1.2 -DHOST_SHIM -DLANE_NOCONTRACT -DSIMDGROUP_WIDTH=64 -DNC=1"
vollie lane: copies built: 128 (1415.3 MB live) in 1148.9 ms; verified 514048 rows (0 against the stored reference, 128 against the emulation) in 1647.6 ms: 0 differ, code 0
vollie lane: batch kernels on: 1542144 rows checked in all copies so far (two columns and one column), 0 differ
vollie lane: pre-flight: us_per_poll=0.0023 spin_polls=85961 spin_us=200 flag joins DO NOT WORK: the waiting spin was not seen while its submission ran
vollie lane run=run1-F end=off mode=gpu join=flag gpu=up graphs=25 ops=3072 products=3072 gpu_products=3072 emu_products=0 misses=1951 spin_gaveup=1951 relaunches=1951 subs=9141 host_wait_us=39129472 gpu_spin_us=396297 cpu_tail=264 faults=0 lost=0 trips=0 errs=0 unplanned=0 checked=192 check_mis=0 check_us=863354 check_majflt=0 decode_majflt=0 run_majflt=0 last_look=0 copy_mb=1415.3 void=0
vollie lane kinds run=run1-F end=off qkv_prod=768 qkv_miss=449 qkv_gpu_last=709 qkv_cpu_last=59 qkv_gpu_late_us=11510.6 qkv_cpu_late_us=3166.0 out_prod=768 out_miss=591 out_gpu_last=750 out_cpu_last=18 out_gpu_late_us=15367.4 out_cpu_late_us=989.0 gu_prod=768 gu_miss=379 gu_gpu_last=712 gu_cpu_last=56 gu_gpu_late_us=13081.2 gu_cpu_late_us=1302.2 down_prod=768 down_miss=532 down_gpu_last=722 down_cpu_last=46 down_gpu_late_us=14970.5 down_cpu_late_us=1342.6 skipped=1951 skip_wrote=0 discarded=10480 b_graphs=1 b_prod=128 b_emu=0 b_cols=3908 b_launches=2018 b_subs=128 b_gpu_us=9108 b_wait_us=404710 b_faults=0 b_checked=1 b_check_mis=0 b_check_us=4979 gpu_mhz=-1 gpu_mhz_min=-1 gpu_mhz_max=-1 gpu_mhz_mean=-1 gpu_mhz_n=0 gpu_mhz_src=none
vollie lane: CHECK MISMATCH (batch, 2 columns) on blk.0.attn_output.weight: 1 rows differ from the emulation (run void)
vollie lane: test: batch fault (0) on blk.1.ffn_down.weight: GPU off for this process, rows emulated
```

The parser `tools/c3_r89_parse.py` keys on lines starting `vollie lane run=`; the new line starts `vollie lane kinds run=` and does
not collide. No parser for the new line was written (not asked).

## 4. Host checks

Subjects `lab/c3/models/{yi15-6b,llama2-7b,deepseek7b}-q4_0.gguf`, text `lab/c3/text/wiki.test.raw`, `-c 512 --chunks 2 --no-repack`
unless named; tiny model `lab/c3/lane/tiny.gguf` (2 layers) with `lab/c3/lane/text.txt`. Host child compiler: a host build of
`tool/clc.c` (`VOLLIE_C3_LANE_CLC`). GPU runs use `VOLLIE_C3_LANE_KOPT=nm` (Apple's GPU then computes as emulation mode 2) and the
`hostptr` form (Apple has no SVM). Shares 0.46 / 0.48 / 0.45, tiny 0.5. Builds: `build-h2` is the code in the patch; rows marked
`build-h` ran on the build before the last two changes (the batch join's event poll every 50 us instead of a tight loop, and the
`bwrong` hook; neither touches arithmetic).

All numbers in this section are *host* (Apple M4 Pro laptop, CPU and Apple GPU through OpenCL); they say nothing about speed. Scripts
are in the git-ignored `lab/c3/lane3/` (`ident.sh`, `gpuemu.sh`, `armswitch.sh` + `armswitch3.cpp`, `tiny.sh`, `screen.sh`); logs in
`lab/c3/lane3/t/`. Common lane env for GPU / emu runs: `VOLLIE_C3_LANE_KOPT=nm VOLLIE_C3_LANE_DEADLINE_MS=1000 VOLLIE_C3_LANE_CHECK=16
VOLLIE_C3_LANE_SPIN_US=200` (200 us on the host: with 2,500 us and no SVM every product waits out the full spin) plus
`VOLLIE_C3_LANE_TEST=noflight VOLLIE_C3_LANE_RES_EVERY=0` for the 7B subjects.

**Static.** `tools/c3_clcheck.py` on the tree: 29 sources, 0 failed (includes the 12 variants of the new `vl_src_w88`). NDK r28.2
arm64 build of `ggml-cpu` (android_armv8.2_2, KleidiAI on): rc 0, no warning in lane code. Patch applied with `git apply` to a copy
of `lab/llama.cpp-c3r89`: tree identical to `lab/llama.cpp-c3lane3` (`diff -rq`, sources). No private path in the patch.

**a. Knob unset vs kit r56 (c3r89).** `ident.sh` (`env -u VOLLIE_C3_LANE llama-perplexity ... -c 512 --chunks 2 --no-repack` with
`-b 512`, `-b 512 -ub 32`, `-b 512 -ub 1`), reference `lab/c3/lane2/t/ident5.txt` (same command on c3r89). All 9 equal to the last
digit: PASS.

| subject | -b 512 | -ub 32 | -ub 1 |
|---|---|---|---|
| Yi-1.5-6B | 5.0304 / 6.9692 | 5.0233 / 6.9392 | 5.0028 / 6.9202 |
| Llama-2-7B | 5.7960 / 6.3465 | 5.7585 / 6.3287 | 5.7792 / 6.3307 |
| DeepSeek-7B | 5.1276 / 6.9581 | 5.1433 / 6.9641 | 5.1305 / 6.9736 |

**b. Arm switch, three models in one process.** `armswitch.sh 24`: one process loads Yi (share 0.46), Llama (0.48), DeepSeek
(0.45) in turn; per model the arms T, F, T, F, J, E (E = emulation arm), each a 31-token prompt as one batch (the batch path) and 24
greedy tokens (decode); logits hashed over all steps. Then each arm alone in a fresh process. Result: per model T has one hash,
F = J = E another, every repeat equal, every fresh process equal to the in-process value (Yi T `872d48bd98a35887`, F/J/E
`63d4fe088f9ae1fd`; Llama T `72c4c8a8bb724a1d`, F/J/E `1d4acedf89d4019d`; DeepSeek T `cdffcaa93aa921ea`, F/J/E `afe27ad3d51090d6`).
Token sequences equal across arms within each model. All 21 lane run lines: `check_mis=0`, `b_check_mis=0`, `void=0`, `faults=0`,
`b_checked=1`. Copies freed at each T and rebuilt at the next F (rebuilt copies vs stored reference: 0 differ; batch kernels: 0 differ).
PASS.

**c. GPU vs emulation in batches.** `gpuemu.sh` with `CASES="b512 ub33"` (`-b 512`: 512 columns, even; `-b 512 -ub 33`: 33 and the
512 mod 33 = 17 rest, odd), 2 chunks, arm `emu` vs arm `1` (GPU, launched joins in decode do not occur at these batch sizes). Every
pair equal per chunk; `b_faults=0`, `b_check_mis=0` on every GPU run. PASS.

| subject | case | emu | GPU | b_prod | b_cols | b_launches | b_checked |
|---|---|---|---|---|---|---|---|
| Yi | b512 | 4.9996 / 6.9346 | 4.9996 / 6.9346 | 384 | 130302 | 65152 | 3 |
| Yi | ub33 | 5.0364 / 6.9438 | 5.0364 / 6.9438 | 4196 | 130302 | 67184 | 33 |
| Llama | b512 | 5.7759 / 6.3326 | 5.7759 / 6.3326 | 384 | 130302 | 65152 | 3 |
| Llama | ub33 | 5.7839 / 6.3337 | 5.7839 / 6.3337 | 4196 | 130302 | 67184 | 33 |
| DeepSeek | b512 | 5.1285 / 6.9590 | 5.1285 / 6.9590 | 360 | 122094 | 61048 | 3 |
| DeepSeek | ub33 | 5.1222 / 6.9570 | 5.1222 / 6.9570 | 3932 | 122094 | 62952 | 33 |

Decode (`-ub 1`, flag joins, 2 chunks) GPU vs emu was run on Yi only (build `build-h`): emu 4.9965 / 6.9236 = GPU 4.9965 / 6.9236;
130,302 GPU products, 80,717 misses, all skipped, `skip_wrote=0`, 8,143 checked, 0 mismatches. The Llama / DeepSeek `-ub 1` pair was
stopped (memory and CPU contention with other checks) and not rerun; decode GPU = emu on those two is covered by (b) only (24 tokens).
Tiny model (`tiny.sh`, 2 layers, share 0.5, `-c 128 --chunks 4`): `-b 128` GPU = emu 450.5250 (b_prod 40, 5 batch checks, 0 mismatches);
`-b 33` GPU = emu 442.7939 (b_prod 74, 10 checks); `-ub 32` GPU = emu 450.3327 (b_prod 120, 13 checks).

**d. Forced misses (tiny model, `-ub 1`, flag joins, `VOLLIE_C3_LANE_TEST=canary,...`).** The canary fills the GPU rows of the
output with `0x7fc0dead` before a product's copy; `skip_wrote` counts skipped products whose rows changed. Reference: emu `-ub 1`
450.3327 (equal to R89's emu value). On the host almost every product misses anyway (no SVM), so the hooks were checked by position:

| hook | final PPL | gpu_products | misses = skipped | skip_wrote | check_mis |
|---|---|---|---|---|---|
| none (flag) | 450.3327 | 3598 | 3342 | 0 | 0 |
| `missk:1` (first of the layer) | 450.3327 | 3598 | 3589 | 0 | 0 |
| `missk:6` (middle) | 450.3327 | 3598 | 3593 | 0 | 0 |
| `missk:8` (last) | 450.3327 | 3598 | 3597 | 0 | 0 |
| `miss:100` (all, many in a row) | 450.3327 | 3598 | 3598 | 0 | 0 |
| launched joins (J) | 450.3327 | | 0 | | 0 |

Per-chunk values equal in every row (509.1869 / 464.7803 / 454.5921 / 450.3327); per-kind misses add up to `misses`; `discarded`
counts the work queued after an epoch move (14,106 to 14,135). Every product at a forced position missed and was skipped; no
skipped product wrote. PASS (within what the host can show: section 7).

**e. Fault hooks (tiny model).** `err:100`, `dead:100`, `captrip:100` (flag) and `err`, `dead` (J): GPU off, rest emulated,
`void=fault`, PPL 450.3327. `lastlook:100`: `last_look=1`, `void=0`, 450.3327. `wrongflag:5` with `CHECK=1`: 168 check mismatches,
`void=check`, PPL 450.3327 (the check keeps the emulated rows); with `CHECK=16`: 174 mismatches, `void=check`, PPL nan (the
unchecked products keep the hook's corrupted rows, as they should). `nodev`,
`clcfail`: lane off, stock CPU, 449.4571 (= stock). New: `bfail:7` (`-b 128`): batch fault, GPU off, rest emulated, 450.5250 (= emu);
`bfail:3` (`-ub 32`): 450.3327; `bwrong`: `b_check_mis` 5 of 5 (`-b 128`) and 10 of 10 (`-b 33`), `void=check`. PASS.

**f. 40-chunk screen, `-b 512`, emu vs stock.** `screen.sh` (`-c 512 --chunks 40 --no-repack -b 512 -t 8`, stock = knob unset, emu =
`VOLLIE_C3_LANE=emu` with the subject's share), one model at a time. Stop line: emu / stock > 1.01.

| subject | share | stock | emu | ratio | result |
|---|---|---|---|---|---|
| Yi-1.5-6B | 0.46 | 7.6862 | 7.6858 | 0.99995 | below 1.01 |
| Llama-2-7B | 0.48 | 7.4054 | 7.4073 | 1.00026 | below 1.01 |
| DeepSeek-7B | 0.45 | 8.2228 | 8.2251 | 1.00028 | below 1.01 |

No subject crosses the stop line. Stock logs have no lane line; each emu log has the lane's lines (7). This is a 40-chunk host
screen, not the full gate.

## 5. Choices the prereg leaves open

1. **Miss = spin gave up**, even if the input came before the copy ran (the prereg's words). Accepting such a product would save a
   relaunch; it would change the meaning of `misses` against R89.
2. **Batch joins wait on the read's event**, asked every 50 us, not on done flags. The prereg allows launched joins with done flags;
   an event is enough at this scale (a batch product is tens to hundreds of ms on the phone, *estimated*). Deadline: the join
   deadline (200 ms) plus three times the product's projected GPU time.
3. **Batch output goes through a lane-owned host buffer**, then is scattered: one extra copy, so that a dead GPU can never write graph
   memory. Size of that traffic: GPU rows x columns x 4 bytes, read once by the driver and once by the scatter: about 1.05 GB each
   way for a 512-token Yi prompt (514,048 GPU rows, *estimated*), perhaps 0.2 to 0.4 s of a 13 to 17 s prompt on the phone
   (*estimated*, from an assumed 5 to 10 GB/s copy rate, not measured).
4. **Batch check on 5 columns of one product per batch graph**, product rotating; not the whole product.
5. **Projections for batches** come from one timed launch at copy build (cold GPU clock, so conservative); the after-the-fact cap
   check per submission is the guard.
6. **At most 1,024 columns per batch product on the GPU**; more are emulated.
7. **Stage reuse** across products (2.3).
8. **"Ended last" from thread 0's arrival**, and the CPU's lateness from host time plus a GPU-clock duration (two clocks).
9. **The GPU clock** is sampled every fourth lane graph (a sysfs read in the timed decode every fourth token, about 10 to 30 us,
   *estimated*).
10. **The emulation arm without a GPU** groups products without the device's image / allocation limits (they do not bind for these
    subjects; if they ever did, emu and GPU would group differently).
11. **The prompt's input write** is non-blocking and reads `src1` from the driver's thread; after a GPU fault a pending write may read
    graph memory that has been reused (a read only, never used). If that memory were unmapped in between, the driver could fault; I
    know of no path that unmaps graph memory while the context lives.

## 6. Environment knobs for the app

No new knob is needed. Everything is still off unless `VOLLIE_C3_LANE` is set, and the arms are set as for R89 (`T` = lane unset,
`F` = `1` + `flag`, `J` = `1` + `launched`, `VOLLIE_C3_LANE_SPLIT` per subject, `_RUN` per run, `_TMP`, `_RANGES`, `_RES_EVERY=0`).
Changed default: `VOLLIE_C3_LANE_SPIN_US` 2500 (leave unset). New host-check-only hooks in `VOLLIE_C3_LANE_TEST`: `missk:<mask>`,
`canary`, `bfail:<n>`, `bwrong` (header comment of `vollie-lane.h`). The child compiler now also writes `vollie-lane-w2.*` and
`vollie-lane-w1.*` into `VOLLIE_C3_LANE_TMP`.

For the run protocol: the copies are now built in the first lane graph, which is the prompt batch of the first F (or J) run of a
subject, and rebuilt in the prompt batch of the first F after a T. The primers of R89 take those builds; the prompt of a scored F run
therefore contains no build if a primer ran before it. Time to first token (line P) includes the prompt's GPU rows now.

## 7. What the host cannot show

- Anything about speed, misses, the 2,500 us spin, the two-products rule, heat, clocks, residency, page drops (Linux only), the
  GPU clock nodes (no kgsl on the Mac: `gpu_mhz=-1`, `src=none` in every host log).
- The Adreno compiling the changed `lane_gemv`, `lane_ctl` and the new `w2` / `w1` programs in the child, and `svm_c11` visibility of
  the seen word at the gemv. On the Mac the `hostptr` form runs, and most spins never see the host (no SVM), so almost every product
  misses there anyway; the forced-miss hooks (4) therefore show that misses are skipped, never used and do not change the output,
  but they cannot show "first / middle / last of a chain" against a background of hits, as the phone would.
- That the Adreno's two-column kernel equals mode 2 on these copies: R88 / R89 showed it on synthetic rows (B-GPU identity exact);
  on the phone the batch identity at copy build decides, and a difference turns the batch kernels off (batch rows emulated).
- The 16 ms cap for batch submissions in practice: projections come from one timed launch; the host's GPU times mean nothing.
- The full wikitext-2 gate (31 to 34 laptop hours, after L passes), run by the owner.

## Lead's note (2026-12-26): one line changed after this report

I reviewed the whole patch and changed one line: `vl_batch_launch` (`vollie-lane.h`) packs a batch submission to `vl_cap_us / 2` instead of `vl_cap_us`. One submission over the cap switches the GPU off for the process, and R89's probe saw the GPU clock fall 840 to 491 MHz (1.71 times), more than the projection's margin of 1.5. The change splits the work differently and does not touch the arithmetic.
New sha256 of 0043: `5a970b2a29666fc061fedbc5bc06d4b873054e11e57a1a61bcae9f5e73a7b6fd` (replaces the hash in section 1; still 986 lines). The re-checks on this version are listed in the pre-registration, section 6.
