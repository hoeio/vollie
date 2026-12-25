# Lane stage 2 (0041) and the R89 probe (0042) (Tom, 2026-12-25)

Pre-registration: [prereg/R89-lane-decode-flag-joins.md](../../prereg/R89-lane-decode-flag-joins.md). I did not change any of its lines.
Nothing here is committed. No kit was built or uploaded. Written 2026-12-25 and 2026-12-26. Every number below is *host* (Apple M4 Pro laptop, function only) or
*estimated*; none is a phone number. Host timings are not used for anything.

## 1. What is built

| file | what |
|---|---|
| `patches/llama.cpp-c3/0041-lane-stage2.patch` | lane stage 2 in the CPU module: `ggml/src/ggml-cpu/vollie-lane.h` (rewritten), `vollie-lane-cl.h` (new: the lane's OpenCL sources as C strings), `ggml-cpu.c` (hooks). 1,679 lines, sha256 `5237e76dda62e4a192588ca035bdd8f966fc2899ce351573e625a0853f9ea40d` |
| `patches/llama.cpp-c3/0042-r89-probe.patch` | `src/llama-vollie-probe.cpp` only: block `r89s`, and r88w fixed. 215 lines, sha256 `f8776bfea7de8e0d2466412479e65fe8f241796ee0364d201cb46da0eaa51ee7` |
| `tools/c3_clcheck.py` | every OpenCL source a kit builds, through `clang -x cl -cl-std=CL2.0 -fsyntax-only -pedantic-errors` (sha256 `7e03273d...`) |
| `lab/llama.cpp-c3lane2` | the tree: r55's series (= `lab/llama.cpp-c3r88`) + 0006 + 0037 + 0041 + 0042 |
| `lab/llama.cpp-c3lane2-base` | an untouched copy of r55's tree, the identity base |

**Series and base.** 0041 applies on kit r55's series **plus 0006 and 0037**. 0037 includes `vollie-x3emu.h` from 0006, and r55's series
does not carry 0006, so "r55 + 0037" alone does not build. The reproduction check (section 4, row 9) applies 0006, 0037, 0041, 0042 in
that order. 0042 changes only the probe file, which 0006 / 0037 / 0041 do not touch, so 0042 also applies directly on r55's probe. The
lab sources of the lane kernels (`lab/c3/lane2/lane_gemv.cl`, `lane_ctl.cl`, `mkclh.py`) are git-ignored. `vollie-lane-cl.h` holds the
same text and is the reference.

### 1.1 Lane (0041), what the code does

- **Knobs.** `VOLLIE_C3_LANE` is read at every graph start: unset, empty or `0` = off; `1` = GPU lane; `emu` = rows [0, g) through 0006's
  emulation, no GPU. When it is unset and was never on, the hook returns after one `getenv`. `VOLLIE_C3_LANE_SPLIT` sets g
  (default 0.34; the prereg's 0.46 / 0.48 / 0.45 must come from the app per subject). Rows are rounded down to 64.
  `VOLLIE_C3_LANE_JOIN` is read per graph: `flag` (default, arm F) or `launched` (arm J). `VOLLIE_C3_LANE_RUN` is a run tag read per graph;
  when it changes, the previous run's counters are printed and reset. Other knobs: `_CAP_MS` 16, `_SPIN_US` 1000, `_DEADLINE_MS` 50,
  `_CHECK` 4096, `_DROP` cold|pageout|none, `_RANGES` path, `_RES_EVERY` 32, `_MINAVAIL_MB` 400. These are host-check knobs only:
  `_KOPT` up|nm, `_EMU_MODE` 2|1, `_TEST`, `_DUMP`. The full list is in the header comment of `vollie-lane.h`.
- **Weights.** The code scans the graph's MUL_MATs: plain Q4_0, 2-D, contiguous, K % 32 = 0, not repacked or KleidiAI (`src0->extra` set:
  new in 0041, see section 5), not 0006's x3emu, not the r1 tag. If any scale in rows [0, g) is subnormal, the tensor is refused (g = 0).
  The table is built at the **first decode graph**, before any worker runs it. Batches never use the lane.
- **Products.** Ops of one layer that read the same input form one product (q+k+v, gate+up). output and down run alone, which gives four
  joins per layer. A product runs whole at its **first** op: thread 0 publishes the input and launches, every thread takes chunks of all
  members' CPU rows [g, n), and thread 0 joins. The rows of a later member (v, k, up) are written to a lane-owned **stage** and copied into
  that member's output at its own op. The reason is that llama's graph allocator gives Vcur the memory of Qcur, which rope(Q) still reads
  between the q op and the v op. The dump showed this on the tiny model (`Vcur-0 cannot run early: node 7 Qcur-0 writes it`). Writing v
  early would corrupt Q. The stage costs one extra copy of the k, v and up outputs per layer (a few thousand to 11,008 floats each).
- **GPU copies.** For each product, rows [0, g) of every member are concatenated, re-laid on the CPU in upstream's noshuffle layout
  (0036's `make_hmat`) and uploaded once: a q buffer + image1d (R / UINT32) and a d buffer. The kernel is upstream's
  `kernel_gemv_noshuffle_q4_0_f32`, built with upstream's options (`-cl-mad-enable`, "up") by default. Each copy runs once at build on a
  fixed input, which gives the time used in the cap projection, and its output is compared bit for bit with the emulation of the served
  rows (**load identity**). If any row differs, the GPU is off for the process and the rows are emulated (void).
  Copy sizes printed by the code (*host*; the same arithmetic on the phone): Yi 1,415 MB, Llama-2 1,720 MB, DeepSeek 1,510 MB at
  0.46 / 0.48 / 0.45. The prereg estimated 1.4 / 1.75 / 1.55 GB.
- **Late copies.** A product first met in a later graph gets its copy (with timing and identity) at that graph's start. In llama-perplexity
  the first decode graph has no last-layer FFN products (n_outputs = 0). In the app's generation the first decode graph should have every
  product, but I did not check that.
- **Flag join (F), one submission per layer.** Each product is `[spin copy gemv flag]`. spin is one work item polling the host's sequence
  number, bounded by `spin_polls` (calibrated at load from two spin lengths), and it leaves at once when the epoch changes. copy reads the
  sequence number first, then the input from shared memory, and records the number it saw. gemv writes the product directly into shared
  memory (R88's "direct" form). flag is one barrier, then `flag = val`. The products of a layer are packed under the cap as
  `sum(proj x 1.5 + 60 us + spin_us) <= 16 ms`, so a layer may take more than one submission. The next layer is queued when the first
  product of a layer is published, so two layers are in the queue. The host polls the flag, never the event: the event is only read
  every 20 us for errors and for a lost flag (kernel ended, flag unseen 1 ms later = fault).
- **Miss.** A spin that gave up (-1), or a copy that saw an older number, is a miss. The host bumps the epoch (every queued spin leaves),
  drops the queue after this product, publishes the input again and launches the product `[copy gemv flag]` alone. Later products are
  queued again with new sequence numbers when they come.
- **Launched join (J).** Each product is its own submission `[copy gemv flag]`, launched at its first op after the input is published.
  If the load-time **pre-flight** fails, J is used for the whole process. The pre-flight does three rounds of two `[spin copy flag]` in
  one submission; the host must see each spin's "waiting" marker (-3) before it publishes, then the flag, a spin that did not give up, and
  the right number. It prints `flag joins WORK` or `DO NOT WORK: <reason>` and `USING LAUNCHED JOINS for this process`.
- **Faults.** These all mean: the product's rows go through the emulation, the GPU is off for the process, and the counters' `void=fault`:
  an enqueue error, an event error, a lost flag, a join over 50 ms, a product whose time on the GPU's clock (copy start to flag end) is
  over the cap, a relaunch or launched join that read a stale input, and a load identity mismatch. Later products are emulated by all
  threads (`unplanned`). Shared memory, stages and copies are never freed while the GPU may still write.
- **Sampled check.** One GPU product in 4,096 is recomputed by the emulation on the served rows and compared bit for bit. The emulated rows
  are kept. A mismatch counts in `check_mis` and gives `void=check`. The check's own major faults are counted apart (`check_majflt`).
- **Pages (Linux).** After the copies are built, the GPU's served pages are marked `MADV_COLD` (or `PAGEOUT`, or left alone). This is done
  again at the first decode graph after a batch, because a batch reads every row. When the lane goes off after a lane run (arm T after F
  in one load), the GPU's served pages are read back in and the time is printed. `VOLLIE_C3_LANE_RANGES=<file>` writes
  `cpu|gpu offset length path` for the app's touch and hold.
- **Counters per run** (`vollie lane run=... end=...`): graphs, ops, products, gpu_products, emu_products, misses, spin_gaveup, relaunches,
  subs, host_wait_us, gpu_spin_us, cpu_tail (flag already up when thread 0 arrived), faults, lost, trips, errs, unplanned, checked,
  check_mis, check_us, check_majflt, copy_mb, void. Residency lines (`vollie lane res`) are printed at run start, every 32 lane graphs, at
  run end and at exit: cpu_resident and gpu_served_resident (mincore), MB, majflt, minflt, majflt_run, RssAnon, VmSwap, MemAvailable.

### 1.2 The five questions of the task

1. **Host late.** The spin waits at most `spin_us` (1 ms at load). After that, copy reads the sequence number before the input. The host
   writes the input and only then the number (release), so a copy that sees the new number has the whole new input. A copy that sees an
   old number has old or mixed input, and it records that old number, so the join counts a miss and relaunches. Rows from a stale input
   are never used. A spin that gives up just before the host publishes can still see the right number; it is counted as a miss anyway
   (as in R88).
2. **Stale numbers after a relaunch.** Sequence numbers and flag values only grow, and each enqueue gets a fresh slot from a 1,024-slot
   ring (at most about 8 are in flight). Discarded kernels still run in queue order before the relaunch (in-order queue). Their flags carry
   old values that never match, and their gemv writes land before the relaunch's own write to the same output region. The host reads an
   output only after its own flag value.
3. **KV or graph rebuilt between tokens.** Products are planned per graph and keyed by node pointers. At each graph start the hook bumps
   the epoch if products are still queued from the last graph, and releases their events. The model fingerprint (64 bytes at row g of each
   weight) is checked on every lane graph; a change rebuilds the table and the copies.
4. **Thread 0 waits while the others work.** Thread 0 takes its CPU chunks first, then spins on the flag; the other threads finish their
   chunks and wait at the op's barrier. Only thread 0 calls OpenCL. The CPU threads never touch GPU state.
5. **Shutdown with a submission in flight.** atexit only prints. Queued spins end by their own bound (≤ 1 ms each, at most two layers'
   products queued) and read only the lane's own buffers (copies, shared memory), never the served file. So an unmapped model is not
   read by the GPU. Nothing is released at exit; the driver tears down the context.

### 1.3 R89 probe (0042)

- **r88w.** The variadic `EACH(X, ...)` is replaced by a one-argument `EACH(X, a)` and a `COL` spelled out per `NC`. Section 4 row 4 shows
  the preprocessed kernel text is identical to R88's for NC 1/2/3 × {plain, HOST_SHIM, W88_BROKEN, W88_NOCONTRACT, HOST_SHIM+W88_BROKEN}.
  The r88w cells now read the GPU clock from `devfreq/cur_freq`, and fall back to `gpuclk` only if that read fails. Nothing else in r88w
  changed. Its source sha256 is now `aa71a473...`.
- **r89s** (off unless `VOLLIE_PROBE` and `VOLLIE_C3_R89S=1`). It is r88j's harness with the same kernels, shared memory, pre-flight, cap,
  pins, three CPU load threads, checks and lines, but its lines start `r89 s` instead of `r88 j`. Changes: D = 2 joins per submission
  (`VOLLIE_C3_R89S_D`), direct output only, and host work of 0, 60 or 200 us (a busy wait on the polling thread) after the host sees a
  flag and before it writes the next input. The launched cells wait the same time after each event.
  Cells: per delay launched, pad 30, spin, mirrored over the delays (0: L P S, 60: S P L, 200: L P S), then a closing launched cell at 0.
  Each cell adds `r89 s net ... host_work_n host_work_s gap_all_mean gap_net_mean miss_pct wrong s_pass s_kill void`, where
  gap_net = gap_all_mean - delay. At the end, `r89 s line delays_us=0/60/200 gap_net_mean=a/b/c miss_pct=... voids=... measured pass kill
  verdict` scores the prereg's S line. Pass: net ≤ 80 us at all three delays, misses ≤ 1 %, no wrong. Kill: net > 200 us or misses > 20 %
  at any delay. A delay without a valid spin cell (cap refusal, void) gives `not_measured`. Added to the `known` list. Not in any kit, and
  `tools/c3_probe_parse.py` does not read the r89 lines yet.

## 2. Host checks (*host*, Apple M4 Pro; function only)

Subjects: `lab/c3/models/{yi15-6b,llama2-7b,deepseek7b}-q4_0.gguf`, `wiki.test.raw`, `-c 512 --chunks 2 --no-repack`. The tiny model is
`lab/c3/lane/tiny.gguf` (2 layers). Logs are in `lab/c3/lane2/t/`.

| # | check | result |
|---|---|---|
| 1 | knob unset, per-chunk PPL, r55 base vs lane tree, `-b 512` (-t 8), `-b 512 -ub 32` (-t 8), `-b 512 -ub 1` (-t 6), 2 chunks, three subjects | **equal in all 9 pairs** (for example Yi `-ub 1` 5.0028 / 6.9202, Llama-2 5.7792 / 6.3307, DeepSeek 5.1305 / 6.9736, both sides). Run 1 (`t/ident-run1.txt`) used a lane binary rebuilt partway through (see row 1b) |
| 1b | the same 9 lane-side runs with the final build (`build-h2`, the code in the patches) | **equal to the base in all 9** (`t/ident2.txt`) |
| 2 | OpenCL syntax: `tools/c3_clcheck.py` on the lane tree: 28 sources (24 probe raw strings, 4 sources the probe derives by text replacement, the 2 lane sources) × every `#ifdef` variant, CL2.0 | **28 / 28 pass** |
| 3 | negative control: r55's tree (R88's r88w) | **SRC_W88 fails**: `variadic macros are a Clang extension in OpenCL [-Werror,-Wpedantic]`, all 15 variants. The other 25 sources pass |
| 4 | r88w token stream old vs new (`clang -E`, 15 configurations) | identical in 15 / 15 |
| 5 | lane on, tiny model, `-ub 1`, split 0.5, Apple GPU "nm" (no contraction = mode 2) against `emu` | GPU = emulation: 450.3327 at chunk 4 in every arm (flag with `noflight`, launched); load identity 0 of 1,536 + 768 (late) rows; check every product (CHECK=1): 3,598 checked, 0 mismatches |
| 6 | lane on, served subjects, `-ub 1`, 2 chunks, CHECK=1, launched joins, "nm" + emulation mode 2 | Yi 4.9965 / 6.9236 = emu; Llama-2 5.7885 / 6.3444 = emu; DeepSeek 5.1321 / 6.9589 = emu. Load identity 0 of 502,080 / 630,656 / 552,832 rows (+ late 0 of 11,968 / 12,416 / 11,648). **Every GPU product checked bit for bit before the GPU went off: 60,032 / 18,252 / 71,231 checked, 0 mismatches.** In all three runs the Apple GPU later took longer than 50 ms once (the join deadline, or the hostptr form's event wait, which the old build printed as `event error (hostptr form) (1)`; laptop busy). The run ended `void=fault` with emulated rows, and the PPL stayed equal to emu (row 7) |
| 6b | Yi, upstream options "up" (fma on Apple) + emulation mode 1 | 5.0127 / 6.9477 = emu mode 1; load identity 0 of 502,080; 11,052 checked, 0 mismatches; later a deadline fault, as in row 6 |
| 7 | fallbacks at scale | after a deadline fault in rows 6 / 6b the PPL is unchanged: emulated rows carry on |
| 8 | forced paths, tiny model, flag (with `noflight`) and launched, CHECK=1, final build | `miss:30` 1,260 misses / 1,260 relaunches, output right, void=0; `late:3000` 747 misses, right; `err:100`, `dead:100`, `captrip:100`: GPU off at join 100, emulated, right, void=fault (both joins); `wrongflag:5`: 167-176 mismatches caught, emulated rows kept, right, **void=check**; `nodev`: lane off before any lane graph, stock rows (= base 449.4571) |
| 9 | patches | a fresh copy of r55's tree + `git apply` 0006, 0037, 0041, 0042 equals `lab/llama.cpp-c3lane2` (`diff -rq`, builds excluded); no private path or token in either patch or the tool |
| 10 | NDK r28.2 arm64, `android/build_cpu.sh` (variant `android_armv8.2_2`, KleidiAI on) | links; `libllama.so` exports `llama_vollie_probe`; the CPU module imports `dlopen`, `madvise`, `mincore`; no warning in lane or probe code apart from the two old `-Wcast-qual` lines |
| 11 | probe host build (`-DVOLLIE_R46_HOST_TEST`), printf-format check of every line | no new warning |
| 12 | r89s on the host (Apple, hostptr) | runs: 10 cells, `r89 s net` and `r89 s line` printed; `host_work_n=600`, `host_work_s` 0.040 / 0.122 at 60 / 200 us (the host work happens); `wrong:50`: every flag cell void=wrong, launched cells 0, verdict `not_measured`; knob unset / `0` / `2` / `yes`, or only `VOLLIE_C3_R88J=1`: -1, no lines |
| 13 | r88w on the host after the fix | CPU identity 8 / 8, control caught 8 / 8; GPU w1 / w2 / w3 match bit for bit on the tall shape, nm builds do not, w2bad caught; 36 cells void=0 (R88's host result) |
| 14 | flag joins on the served subjects (Apple, `noflight`, deadline 1000 ms, CHECK=16), final build, `-ub 1`, 2 chunks | **whole runs on the GPU, 0 faults, PPL = emu**: Yi 4.9965 / 6.9236, 130,302 GPU products, 27,607 misses relaunched, 8,143 checked, 0 mismatches; Llama-2 5.7885 / 6.3444, 130,302, 112,475 misses, 8,143 checked, 0; DeepSeek 5.1321 / 6.9589, 122,094, 119,704 misses, 7,630 checked, 0. On Apple most spins never see the host's number (no SVM), so the miss path carries the run |

**What the Mac GPU checks show, and what they do not.** Apple's OpenCL 1.2 has no SVM, so the lane uses the `hostptr` form (a mapped
`ALLOC_HOST_PTR` buffer, volatile and fences). In that form the host also waits for the flag kernel's event before reading. That wait is
a host-check-only branch: Apple showed a flag before its data. The Adreno uses `svm_c11`, and there the host polls the flag only.
Under "nm" (no contraction) the Apple GPU computes like emulation mode 2, and under "up" (fma) like mode 1. So the checks show:
- The copies' layout, the kernel arguments, the offsets into shared memory, the grouping and staging of products, the scatter into each
  member's output, and the per-row split between GPU and CPU are right: the outputs equal the emulation bit for bit on three 7B models.
- The miss, relaunch, discard, epoch, fault and check paths work and keep the output right.

They do not show:
- That the Adreno's upstream build equals mode 2 on these exact copies. R87 showed it on synthetic rows; on the phone the load identity
  decides, and a mismatch turns the GPU off.
- Anything about `svm_c11` visibility, spin timing, or whether flags are seen mid-submission on the Adreno. The Apple pre-flight said
  `DO NOT WORK` in most runs (and `WORK` in some), so the flag path was exercised with `noflight`, under hostptr semantics.

## 3. What is not checked

- Everything on the phone: Adreno build of `vollie-lane-cl.h` under the driver's compiler (clang's OpenCL front end is not the
  driver), `svm_c11`, the pre-flight's verdict, spin calibration, the 16 ms cap in practice, heat, residency, page drop and touch-back
  (both are Linux only and do not run on the Mac), MemAvailable floor, the ranges file, speed.
- The app: it must set `VOLLIE_C3_LANE=1`, `VOLLIE_C3_LANE_SPLIT=0.46|0.48|0.45` per subject, `VOLLIE_C3_LANE_JOIN` per arm,
  `VOLLIE_C3_LANE_RUN` per run, `VOLLIE_C3_LANE_RANGES`, and add the r89s button. None of that exists; no app patch was written.
- Kit r55 took `libggml-cpu` from r54's APK. R89 needs a freshly built CPU module from this tree.
- The parser for `vollie lane` lines and `r89 s` lines.
- Generation graphs. All host checks used llama-perplexity. A generation graph has every product in its first decode graph (I expect, not
  checked), and its prompt batch triggers the re-drop.

## 4. Points in the prereg the code does not do as written

1. **"Copy built at load."** Copies are built at the first decode graph, before it runs. Late products get theirs at their first graph.
   That build falls inside the first token: about 1.4 to 1.7 GB re-laid on the CPU, uploaded and checked once. On the host this took 2 to
   3.4 s. On the phone it is more (*estimated*, not measured), and the two warm-ups should take it.
2. **g per subject** is a knob, not a constant. The default 0.34 is the 0037 value. The app must pass the prereg's shares.
3. **Residency gate vs the sampled check.** The check reads the GPU-owned served pages, which are cold or paged out, so it can raise major
   faults inside the timed decode. Those faults are counted apart (`check_majflt`), but the gate says "major faults in the timed decode
   ≤ 200". The lead decides whether check faults count. One check reads the GPU rows of one product from the served file: about 5 MB (Yi q+k+v) to 25 MB (Llama-2 gate+up) (*estimated*).
4. **Hostptr form.** If the phone ever lacks fine-grain SVM with atomics, the lane falls back to hostptr. There the host also waits on the
   event, which is not "the flag, never the event". The form is printed in the GPU line (`form=`).

## 5. Open choices for the lead

- **Arm order and pages.** With T and F in one load, F's GPU-owned pages are cold or paged out. 0041 reads them back when the lane goes
  off (the time is printed), and that read lands in the first T graph. Otherwise T would pay those faults. A warm-up after each arm
  switch would keep both costs out of the timed tokens.
- **Repacked weights.** 0041 refuses Q4_0 weights that carry `extra`, meaning repacked or KleidiAI. This was not in 0037; such a weight
  would have been copied from the repacked bytes. If the app runs with extra buffer types on, the lane does nothing and says once:
  `no lane op in the first decode graph (weights repacked, ...): stock rows`.
- **Deadline 50 ms** is kept from the task. Apple tripped it in every long run. On the Adreno, R88's joins took about 57 us.
- **Check faults** (section 4.3), and whether `pageout` or `cold` is the R89 setting.
- Parser and app work for R89 (section 3).

## 6. Which build ran which check

- `build-h2` is the code in the patches. Rows 1b, 8 and 14 ran on it.
- Rows 1 (lane side), 5 and 6 / 6b ran on `build-h`, which I rebuilt during those runs. The later changes touch only the test hooks
  (`captrip`, the `dead` hook's position), one fault label (a hostptr deadline was printed as an event error), the per-product cap
  check after the fact, the page touch-back / re-drop (Linux only), the repacked-weight refusal and the header comment. Rows 1b and 14
  repeat the identity and the GPU path on the final build.
- NDK (row 10) and the patches (row 9) are from the final tree.

## 7. Risks on the phone (screen and hang)

- **GPU time per submission.** It is planned under 16 ms from the load-time projection × 1.5 + 60 us + the spin limit per product, and
  checked after the fact per product on the GPU's clock (over the cap = GPU off). The spin limit is a poll count calibrated at load. If the
  GPU clock falls, a full spin takes longer, so a submission of spins that all give up can run over 16 ms before any check sees it. That
  happens only when the host is late on every product. Worst case: a layer of four products at a third of the calibration clock, about
  3 × 4 × 1 ms = 12 ms of spin plus the gemvs (*estimated*). That is a stutter, not corruption.
- **Hang.** Every host wait is bounded: flag 50 ms, then the GPU is off; load-time waits 200 ms to 2 s. Every GPU spin is bounded by
  polls and by the epoch. No kernel loops without a bound. No host thread waits on an event without a deadline.
- **Memory.** Copies of 1.4 to 1.7 GB, plus the stage and the shared memory (about 2 MB, *estimated*). The build stops below MemAvailable 400 MB (then
  the lane is off, stock rows). On an 8 GB phone with a 3.5 to 4 GB model this is R87's resident state plus the copies; LMK is the risk,
  not corruption.
- **The kernel compile** happens in-process at the first decode graph. A driver compile failure turns the lane off (stock rows) and
  prints the build log.
- **The served file** is only read (mmap) and advised (`madvise`), never written.

## 8. Revision 2026-12-26 (after the lead's review of 0041 / 0042)

Sections 1 to 7 above are the first delivery of 2026-12-25 and are left as written; where this section differs, it wins. The settled
choices are those of the prereg's "Settled 2026-12-26" block (commit `1b4292f`); no line or prediction was moved. Every number here is
*host* (Apple M4 Pro, function only) unless labelled otherwise. Logs are in `lab/c3/lane2/t/` (git-ignored).

### 8.0 Files

| file | sha256 | lines |
|---|---|---|
| `patches/llama.cpp-c3/0041-lane-stage2.patch` | `0e066c67d4f848656a63fe9c35c6895816df1ecd7a2606b87b5f20f4720d8be0` | 1,890 |
| `patches/llama.cpp-c3/0042-r89-probe.patch` | `f8776bfea7de8e0d2466412479e65fe8f241796ee0364d201cb46da0eaa51ee7` (unchanged: the review asked nothing of the probe; `r89s` keeps 1,000 us) | 215 |
| `tools/c3_clcheck.py` | `7e03273d76b8cb81e678cbabe02c27141e2387ae071973281a7f3b9a602c083d` (unchanged) | |

0041 now also touches `ggml/src/ggml-cpu/ggml-cpu.cpp` (two lines: the CPU backend's free calls the lane's context free). A fresh copy of r55's tree + `git apply` 0006, 0037, 0041, 0042 equals the work tree (`diff -rq`, builds excluded); no private path in either patch. NDK r28.2 arm64 (`android/build_cpu.sh`) links; `libggml-cpu` imports `posix_spawn*` (API 28), `waitpid`, `dladdr`, `dlopen`, `madvise`, `mincore`; no new warning. Host harness for the arm switch: `lab/c3/lane2/armswitch.cpp` (git-ignored lab code, links the host build's `libllama`).

### 8.1 What changed in the code

| # | item | what 0041 / 0042 do now |
|---|---|---|
| 1 | kernel compile | Both lane programs ("gemv", "ctl") are compiled by campaign 1's `libvollie_clc.so` in a child process (`posix_spawn`, the probe's method: writable argv copies, stderr to a log file, `LD_LIBRARY_PATH=/vendor/lib64:/system/lib64` on Android, 120 s timeout, exit 3 = built with `-cl-opt-disable`), then `clCreateProgramWithBinary` + `clBuildProgram`. Helper path `VOLLIE_C3_LANE_CLC` (default: `libvollie_clc.so` next to `libggml-cpu.so`), work files in `VOLLIE_C3_LANE_TMP` (default `$TMPDIR`; unset on Android app processes, so the app must set it). On Android there is no in-process compile at all: any failure (no tmp dir, spawn failure, child crash or timeout, no binary, binary refused) prints the compile line and the child's log, and the lane goes off (stock CPU rows) for the process. Off Android, the child is used when `VOLLIE_C3_LANE_CLC` is set (or the `clcfail` hook), else an in-process source build. Device gemv options are the probe's R87 / R88 row-kernel options (`kopts` of SRC_GENERAL): `-cl-std=<CL version> -cl-mad-enable  -DSIMDGROUP_WIDTH=64`, plus ` -DGGML_CL_A6X_CONSTFOLD_FIX` when the device is an Adreno 6xx (the probe's test, as R88 added it). The probe adds ` -DVECTOR_SUB_GROUP_BROADCAST ` for E031 >= 47; the lane's kernel source has only the vsgb = 0 path (the one E031.38 builds), so it does not pass it and prints a note on such a driver. The GPU line prints driver, `a6x`, `vsgb`. |
| 2 | copies only while F / J run | When the lane goes off (T) or is emulated, the hook bumps the epoch, waits for the queue to go idle (a marker and a bounded wait, 200 ms), then releases every copy. If the queue does not go idle the copies are kept, the line says so, and the GPU is off for the process. The stored reference rows (from the first build's emulation check) are kept. When F / J comes back, the copies are rebuilt at the first decode graph and checked bit for bit against the stored reference instead of a new emulation. A freed CPU backend (model unload, change of subject) waits idle, frees the copies, and forgets the weight table, ranges and plan. |
| 2b | batch graphs | New: a batch (prompt) graph never uses the lane and builds nothing, also after the lane was built. Reason: the prompt's last layer has one-column products (only the last token's output is kept); in the first delivery they went to the lane only when an earlier run had built the table, so an arm's first logits depended on history (found by the arm-switch check, 8.2 row 8). Decode graphs are unchanged. |
| 2c | run end at unload | New: when the CPU backend is freed, the current run's counters (`end=free`) and its `at=end` residency line are printed first (before, the last run of a subject printed its counters only at exit, without an end residency). The first lane run of a process has no `at=start` line (the ranges do not exist before its first decode graph); that run is a primer. |
| 3 | join deadline | Default 200 ms (`VOLLIE_C3_LANE_DEADLINE_MS`). After the deadline the flag is read once more; if it is there the join is taken (`last_look` counter), else the GPU is given up for the process (sticky, as pre-registered). |
| 4 | spin limit | Lane default 500 us (`VOLLIE_C3_LANE_SPIN_US`). `r89s` is unchanged at R88's 1,000 us (`VOLLIE_C3_R88J_SPIN_US`, default 1000; its setup line prints `spin_us=1000`). |
| 5 | fault counters | `decode_majflt`: major faults from the first decode graph after the prompt batch (or the run's first graph if it is a decode graph), taken after that graph's copy build and page drop, minus the sampled check's faults (`check_majflt`, printed apart). `run_majflt` (from the run's first graph) is kept as an extra. With `VOLLIE_C3_LANE_RES_EVERY=0` there is no `mincore` inside the decode; the residency line is still printed at run start and run end (and at exit). |
| 6 | timings | Page drop, copy build, verify, queue-idle wait, free and touch-back are each printed in ms (lines in 8.5). |

### 8.2 Host checks of the revision

All rows ran on `build-h2`. Rows 7 (DeepSeek), 8 and 9a to 9e ran on the build with every change except 8.1 row 2c (two print lines at unload); Yi's and Llama-2's row 7 runs ran before rows 2b and the `lastlook` hook. The final code (with 2c) repeated row 8 on Yi and row 9a on all three.

| # | check | result | log |
|---|---|---|---|
| 1 | child compile on the host (`VOLLIE_C3_LANE_CLC` = a host build of `tool/clc.c`) | `compile gemv how=clc rc=0`, `compile ctl how=clc rc=0`, binaries loaded; runs below use it | every lane log below |
| 7 | lane + `VOLLIE_Q4_NOSUB=1 VOLLIE_Q4_B1S=1`, `-ub 1`, 2 chunks, flag joins (`noflight`, deadline 1000 ms, CHECK=16), "nm" | see table 8.3 | `t/b1s.txt`, `t/b1s-ds.txt`, `t/b1s/` |
| 8 | arms T,F,T,F,J in one process, one load, 48 greedy tokens after a 32-token prompt, each arm also alone in a fresh process | every arm equal to the same arm in a fresh process, on all three subjects (FNV hash of all 48 steps' logits, and of the tokens): Yi T `47d519ac...` F `5e223283...` J = F; Llama-2 T `50cb4074...` F `51bc8569...` J = F; DeepSeek T `38250d29...` F `0a2de0c0...` J = F; T in the switching process = T fresh = stock. Copies freed at each T (`copies freed (lane off)`: 1,415.3 / 1,720.5 / 1,509.6 MB, queue idle in 0.1 ms, freed in 11.7 to 14.4 ms) and rebuilt at the next F (`copies built`: all 128 / 128 / 120 checked against the stored reference, 0 differ, verify 98 to 125 ms against 500 to 652 ms for the first emulation check); J reuses F's copies (no build line); `copies freed (context freed)` at the end. `copy_mb` goes 1,415.3 → 0.0 → 1,415.3 (Yi). The process footprint does not show Apple GPU allocations (it moves by about 120 MB), so `copy_mb` and the freed lines are the evidence, not RSS. The final build (with the `end=free` change, 8.1 row 2c) repeated Yi with the same hashes (`t/armswitch-yi-final.txt`) | `t/armswitch.txt`, `t/armswitch/` |
| 9a | knob unset, base vs lane tree, `-b 512`, `-ub 32`, `-ub 1`, 2 chunks, three subjects | **equal in 9 / 9** (Yi `-ub 1` 5.0028 / 6.9202, Llama-2 5.7792 / 6.3307, DeepSeek 5.1305 / 6.9736, `-b 512` and `-ub 32` as in section 2); no `vollie lane` line in any of the 9 logs; repeated on the final code: 9 / 9 equal again, no lane line | `t/ident3.txt`, `t/ident4.txt` |
| 9b | `tools/c3_clcheck.py` on the lane tree | 28 / 28 sources pass | `t/clcheck-rev.txt` |
| 9c | forced deadline (`dead:2000`), Yi, flag | GPU given up at join 2000 (`test: join over the deadline (1000) on blk.27.attn_q.weight`), rest emulated; PPL 4.9965 / 6.9236 = emu; void=fault | `t/hooks3/dead.log` |
| 9d | forced last look (`lastlook:2000`: join 2000 waits for its flag, then takes the past-deadline path) | `last_look=1`, no fault, whole run on the GPU (130,302 products, 8,143 checked, 0 mismatches), PPL = emu | `t/hooks3/lastlook.log` |
| 9e | failed child compile (`clcfail`: helper path made wrong) | `compile gemv how=fail rc=-1000 ...`, `kernel compile failed ...: lane off for this process, stock CPU rows`; PPL 5.0028 / 6.9202 = stock | `t/hooks3/clcfail.log` |

### 8.3 Lane with no-sub and b1s (item 7)

Per-chunk PPL, `-ub 1`, 2 chunks, *host*:

| subject | lane + b1s (GPU) | emu + b1s | b1s, no lane | stock (row 1b, section 2) | emu, no b1s (row 14, section 2) |
|---|---|---|---|---|---|
| Yi | 4.9965 / 6.9236 | 4.9965 / 6.9236 | 5.0028 / 6.9202 | 5.0028 / 6.9202 | 4.9965 / 6.9236 |
| Llama-2 | 5.7885 / 6.3444 | 5.7885 / 6.3444 | 5.7792 / 6.3307 | 5.7792 / 6.3307 | 5.7885 / 6.3444 |
| DeepSeek | 5.1321 / 6.9589 | 5.1321 / 6.9589 | 5.1305 / 6.9736 | 5.1305 / 6.9736 | 5.1321 / 6.9589 |

Lane runs: 130,302 / 130,302 / 122,094 GPU products, 0 faults, 8,143 / 8,143 / 7,630 checked, **0 mismatches**. Each log has the
`VOLLIE_Q4_B1S=1` start line. Expected and seen:
- **lane + b1s = emu + b1s**: expected equal. The CPU rows [g, n) are computed by the same `mul_mat_one_chunk` with the same dot in both;
  the GPU rows equal the emulation bit for bit (load identity and checks).
- **emu + b1s = emu without b1s**, and **b1s alone = stock**: expected equal, because b1s / no-sub are bit-identical to the stock dot
  per row (0017 / 0035), so no row changes.
- **lane (with or without b1s) ≠ stock**: expected different. Rows [0, g) use upstream's GPU arithmetic (0006 mode 2), which is a
  numerics change (the lane is declared one; budget per the prereg's quality line).
Yi's and Llama-2's runs ran before the batch-graph change (8.1 row 2b), which does not touch `-ub 1` perplexity (every graph there is a
decode graph).

### 8.4 For the app (kit r56)

**Env per arm.** `T` is the R86 b1s arm exactly as kit r52 ran it (its stock env plus `VOLLIE_Q4_NOSUB=1 VOLLIE_Q4_B1S=1`), with the
model loaded with extra buffer types off (`use_extra_bufts = false`, as the app already does; repacked weights get no lane). Every lane
variable is unset in T (`VOLLIE_C3_LANE` unset or `0` is enough; the others are then not read). `F` and `J` are T's env plus:

| variable | F | J | note |
|---|---|---|---|
| `VOLLIE_C3_LANE` | `1` | `1` | read at every graph |
| `VOLLIE_C3_LANE_JOIN` | `flag` | `launched` | read at every graph |
| `VOLLIE_C3_LANE_SPLIT` | `0.46` / `0.48` / `0.45` (Yi / Llama-2 / DeepSeek) | same | read once per process, at the first lane graph: set it before the first F / J graph of a subject and do not change it within one process |
| `VOLLIE_C3_LANE_RUN` | a new tag per run (for example `R89-<subject>-F-q2-r1`) | same | a change prints the previous run's counters and starts new ones |
| `VOLLIE_C3_LANE_CLC` | absolute path of `libvollie_clc.so` in the app's native library dir | same | the default (next to `libggml-cpu.so`) works if both are in that dir |
| `VOLLIE_C3_LANE_TMP` | the app's cache dir (writable) | same | required on Android: without it the compile fails and the lane is off |
| `VOLLIE_C3_LANE_RANGES` | a file in the app's files dir | same | written once per build of the table (first lane graph after load) |
| `VOLLIE_C3_LANE_RES_EVERY` | `0` | `0` | no `mincore` inside the timed decode; start / end lines stay |
| `VOLLIE_C3_LANE_CHECK`, `_SPIN_US`, `_DEADLINE_MS`, `_CAP_MS`, `_DROP` | unset (4096, 500, 200, 16, cold) | same | the settled values are the defaults |
| `VOLLIE_C3_LANE_TEST`, `_KOPT`, `_EMU_MODE`, `_DUMP` | unset | unset | host checks only |

**Primer.** After every change of arm (T to F, F to T, F to J, and at the first F of a subject) one short ungated, unscored run in the new
arm, with its own `VOLLIE_C3_LANE_RUN` tag (for example `...-primer`) and the new arm's env. In it: T after F frees the copies
(`copies freed (lane off)`) and reads the GPU-owned pages back (`... read back ...`); F after T builds the copies and verifies them
(`copies built` / `late copies`), drops the GPU-owned pages (`... dropped ...`), and, at the first F of a process, also the compile, the
load identity, the pre-flight and the ranges file. J after F reuses F's copies. The scored run that follows prints none of these lines;
the parser can check that.

**Ranges file.** Plain text, one header line then one line per range:

```
# vollie lane ranges v1: kind file_offset length path (cpu = rows the CPU reads, gpu = rows the GPU copy serves)
gpu 1234567 9175040 /data/.../yi15-6b-q4_0.gguf
cpu 10409607 10747904 /data/.../yi15-6b-q4_0.gguf
```

`kind` is `cpu` or `gpu`, `file_offset` and `length` are decimal bytes in the served file (from `/proc/self/maps`), `path` the mapped
file. Ranges cover every weight tensor that the first decode graph reads; a lane weight gives a `gpu` range (rows [0, g)) followed by a
`cpu` range (rows [g, n)); every other weight (embedding, norms, head, non-Q4_0 tensors) is one `cpu` range. Ranges are not
page-aligned and a `gpu` and a `cpu` range share a page at their border. (The example offsets are made up for the format; the host has
no `/proc/self/maps`, so no host file exists.)

**Touch and hold for F and J.** Use only the `cpu` lines, each rounded outward to whole pages. Do not use the "pages resident at the end of
the previous run" set: after a T run all served pages are resident, and touching them would pull the GPU-owned pages back in, which the
lane dropped on purpose (`gpu_served_resident` in the residency line shows it). The lane's own drop rounds `gpu` ranges inward, so a
border page stays with the CPU. For T, touch and hold stay as in R86 (the whole served set); the lane reads the GPU-owned pages back
itself when it goes off. The residency gate's numbers are the `cpu_resident` of the `at=start` and `at=end` lines of the scored run.

### 8.5 Log lines (for the parser)

All lines go to stderr (the app's log). `%` fields as in C. Examples are real host lines (private paths replaced by `<TMP>` / `<MODEL>`)
except where marked.

`vollie lane` lines. Format first, then one real example.

| line | format | when |
|---|---|---|
| knobs | `vollie lane: knobs split=%.3f (+%d overrides) cap_us=%d spin_us=%d deadline_ms=%d check=%d drop=%d res_every=%d kopt=%s emu_mode=%d clc=%s tmp=%s test=%s` (`clc=-` when unset) | once, first lane graph |
| weights | `vollie lane: %d lane weights, %d refused for subnormal scales, %d Q4_0 ops on repacked weights left to the CPU` | each table build |
| compile | `vollie lane: compile %s how=%s rc=%d s=%.2f bin_bytes=%zu create_err=%d bin_status=%d build_err=%d exe=%s opts="%s"`; `%s` = `gemv` or `ctl`; `how` = `clc` (child, binary loaded), `fail`, or `inproc` (host only: `vollie lane: compile %s how=inproc create_err=%d build_err=%d opts="%s"`); also `... how=fail reason=no_tmp_dir (set VOLLIE_C3_LANE_TMP)` and `... how=fail reason=write_src errno=%d`; on failure the child's log follows as `vollie lane: compile %s child log: %s` | GPU set-up |
| vsgb note | `vollie lane: driver %s has vector sub-group broadcast; the lane kernel is upstream's other path (vsgb = 0, as measured on E031.38)` | only on E031 >= 47 |
| GPU | `vollie lane: GPU %s, %s, driver %s, a6x=%d vsgb=%d svm_caps=0x%llx form=%s gemv_opts="%s" join_opts="%s" img_max=%zu` (`form` = `svm_c11` or `hostptr`) | GPU set-up |
| copies built | `vollie lane: copies built: %d (%.1f MB live) in %.1f ms; verified %ld rows (%d against the stored reference, %d against the emulation) in %.1f ms: %ld differ, code %d` | each build or rebuild |
| load identity | `vollie lane: %d copies, %.1f MB; set-up %.2f s, copies with load identity %.2f s: %ld of %ld GPU rows differ from the emulation (mode %d)` | first build of a process |
| late copies | `vollie lane: late copies for %d products: %.1f MB in %.3f s, identity %ld of %ld rows differ, code %d` (preceded by its `copies built` line) | products first met in a graph, and every rebuild after a free |
| pre-flight | `vollie lane: pre-flight: us_per_poll=%.4f spin_polls=%d spin_us=%d flag joins %s%s` (`WORK`, or `DO NOT WORK: <reason>`) | first build |
| launched fallback | `vollie lane: USING LAUNCHED JOINS for this process (the spin join pre-flight failed)` | pre-flight failed |
| plan | `vollie lane: plan p%d layer=%d %s[+%s[+%s]] M=%lld K=%lld proj_us=%.1f` (first 8 products) | first build |
| ranges | `vollie lane: ranges written to %s: %d of %d` (Mac: `... (no /proc/self/maps)`); `vollie lane: cannot write %s (errno %d)` | each table build, if `VOLLIE_C3_LANE_RANGES` set |
| dropped (Linux) | `vollie lane: GPU-owned served pages dropped (%s): %ld pages, %ld refused, %.1f ms` (`cold` or `pageout`) | after a build, and at the first decode graph after a batch |
| read back (Linux) | `vollie lane: lane off after a lane run: GPU-owned served pages read back, %ld pages, %ld major faults, %.1f ms (%u)` | first graph with the lane off after a lane run |
| copies freed | `vollie lane: copies freed (%s): %d copies, %.1f MB, queue idle in %.1f ms, freed in %.1f ms[, references kept for the rebuild]`; `%s` = `lane off`, `lane emulated`, `model changed`, `context freed` | lane off / unload |
| copies not freed | `vollie lane: copies not freed (%s): the GPU queue did not go idle in 200 ms (%d); %d copies, %.1f MB kept, GPU off for this process` | queue not idle |
| residency | `vollie lane res run=%s at=%s cpu_resident=%.4f cpu_mb=%.1f gpu_served_resident=%.4f gpu_served_mb=%.1f majflt=%ld minflt=%ld majflt_run=%ld check_majflt=%ld copy_mb=%.1f rss_anon_kb=%ld vmswap_kb=%ld memavail_kb=%ld`; `at` = `start`, `end`, `every`, `exit`; `-1` = not available | run start / end; every n lane graphs if `RES_EVERY` > 0 |
| run counters | `vollie lane run=%s end=%s mode=%s join=%s gpu=%s graphs=%lld ops=%lld products=%lld gpu_products=%lld emu_products=%lld misses=%lld spin_gaveup=%lld relaunches=%lld subs=%lld host_wait_us=%.0f gpu_spin_us=%.0f cpu_tail=%lld faults=%lld lost=%lld trips=%lld errs=%lld unplanned=%lld checked=%lld check_mis=%lld check_us=%.0f check_majflt=%ld decode_majflt=%ld run_majflt=%ld last_look=%lld copy_mb=%.1f void=%s`; `end` = `tag` (next run's tag seen), `off` (lane went off), `free` (CPU backend freed), `exit`; `mode` = `gpu`/`emu`/`off`; `gpu` = `up`/`dead`/`none`; `void` = `0`, `check`, `fault`; `copy_mb` is the live copy size when printed  | end of each run |
| GPU off | `vollie lane: %s (%d) on %s: GPU off for this process, rows emulated`; `%s` = `join over the deadline`, `event error`, `flag lost after its kernel ended`, `enqueue error`, `event over the deadline (hostptr form)`, ..., or `test: ...` | first fault |
| lane off | `vollie lane: %s (%d): lane off for this process, stock CPU rows` (for example `kernel compile failed (see the compile lines)`) | set-up failure |
| check | `vollie lane: CHECK MISMATCH on %s: %ld of %lld rows differ from the emulation (run void)` (at most 8 per process) | sampled check |
| other | `vollie lane: %s has no GPU copy, its rows emulated`; `vollie lane: no lane op in the first decode graph (weights repacked, or no plain Q4_0 one-column product): stock rows`; `vollie lane: VOLLIE_C3_LANE=%s not understood, lane off`; `vollie lane: lane weights changed (model reloaded): rebuilding`; `vollie lane: MemAvailable %ld MB under the floor while building copies`; `vollie lane: copy of %s refused (%d)`; `vollie lane: identity run of %s failed (%d)`; `vollie lane: %s projects %.0f us, over the cap`; `vollie lane: GPU rows differ from the emulation: GPU off for this process, rows emulated (void)`; `vollie lane: test noflight: flag joins kept although the pre-flight failed` | rare |

Real examples (*host*; Yi from `t/armswitch/yi15-6b-switch.log` unless named):

```
vollie lane: knobs split=0.460 (+0 overrides) cap_us=16000 spin_us=500 deadline_ms=1000 check=16 drop=1 res_every=0 kopt=nm emu_mode=2 clc=<TMP>/libvollie_clc.so tmp=<TMP>/tmp test=noflight
vollie lane: 224 lane weights, 0 refused for subnormal scales, 0 Q4_0 ops on repacked weights left to the CPU
vollie lane: compile gemv how=clc rc=0 s=0.05 bin_bytes=8279 create_err=0 bin_status=0 build_err=0 exe=<TMP>/libvollie_clc.so opts="-cl-std=CL1.2 -DHOST_SHIM -DLANE_NOCONTRACT -DSIMDGROUP_WIDTH=64"
vollie lane: compile ctl how=clc rc=0 s=0.05 bin_bytes=3277 create_err=0 bin_status=0 build_err=0 exe=<TMP>/libvollie_clc.so opts="-cl-std=CL1.2"
vollie lane: GPU Apple M4 Pro, OpenCL C 1.2 , driver 1.2 1.0, a6x=0 vsgb=0 svm_caps=0x0 form=hostptr gemv_opts="-cl-std=CL1.2 -DHOST_SHIM -DLANE_NOCONTRACT -DSIMDGROUP_WIDTH=64" join_opts="-cl-std=CL1.2" img_max=268435456
vollie lane: copies built: 128 (1415.3 MB live) in 1037.0 ms; verified 514048 rows (0 against the stored reference, 128 against the emulation) in 496.0 ms: 0 differ, code 0
vollie lane: copies built: 128 (1415.3 MB live) in 1083.7 ms; verified 514048 rows (128 against the stored reference, 0 against the emulation) in 122.4 ms: 0 differ, code 0
vollie lane: 128 copies, 1415.3 MB; set-up 0.00 s, copies with load identity 1.53 s: 0 of 514048 GPU rows differ from the emulation (mode 2)
vollie lane: pre-flight: us_per_poll=0.0109 spin_polls=46073 spin_us=500 flag joins DO NOT WORK: the waiting spin was not seen while its submission ran
vollie lane: test noflight: flag joins kept although the pre-flight failed
vollie lane: plan p0 layer=0 blk.0.attn_q.weight+blk.0.attn_v.weight+blk.0.attn_k.weight M=2240 K=4096 proj_us=6.3
vollie lane res run=run3-F at=start cpu_resident=0.9308 cpu_mb=2067.5 gpu_served_resident=1.0000 gpu_served_mb=1418.7 majflt=204379 minflt=88608 majflt_run=0 check_majflt=0 copy_mb=0.0 rss_anon_kb=-1 vmswap_kb=-1 memavail_kb=-1
vollie lane run=run3-F end=tag mode=gpu join=flag gpu=up graphs=49 ops=6144 products=6144 gpu_products=6144 emu_products=0 misses=5782 spin_gaveup=5782 relaunches=5782 subs=17170 host_wait_us=53304597 gpu_spin_us=2890993 cpu_tail=296 faults=0 lost=0 trips=0 errs=0 unplanned=0 checked=384 check_mis=0 check_us=1042150 check_majflt=0 decode_majflt=0 run_majflt=0 last_look=0 copy_mb=1415.3 void=0
vollie lane: copies freed (lane off): 128 copies, 1415.3 MB, queue idle in 0.1 ms, freed in 11.9 ms, references kept for the rebuild
vollie lane: late copies for 128 products: 1415.3 MB in 1.206 s, identity 0 of 514048 rows differ, code 0
vollie lane: copies freed (context freed): 128 copies, 1415.3 MB, queue idle in 0.1 ms, freed in 12.1 ms
vollie lane run=run4-J end=free mode=gpu join=launched gpu=up graphs=49 ops=6144 products=6144 gpu_products=6144 emu_products=0 misses=0 spin_gaveup=0 relaunches=0 subs=6144 host_wait_us=2215918 gpu_spin_us=0 cpu_tail=0 faults=0 lost=0 trips=0 errs=0 unplanned=0 checked=384 check_mis=0 check_us=1046577 check_majflt=0 decode_majflt=0 run_majflt=0 last_look=0 copy_mb=1415.3 void=0
vollie lane: test: join over the deadline (1000) on blk.27.attn_q.weight: GPU off for this process, rows emulated        [t/hooks3/dead.log]
vollie lane: compile gemv how=fail rc=-1000 s=0.00 bin_bytes=0 create_err=0 bin_status=0 build_err=-9999 exe=/nonexistent/libvollie_clc.so opts="-cl-std=CL1.2 -DHOST_SHIM -DLANE_NOCONTRACT -DSIMDGROUP_WIDTH=64"        [t/hooks3/clcfail.log]
vollie lane: kernel compile failed (see the compile lines) (0): lane off for this process, stock CPU rows        [t/hooks3/clcfail.log]
vollie lane: CHECK MISMATCH on blk.1.attn_q.weight: 1 of 256 rows differ from the emulation (run void)        [t/lines/tiny-wrong.log, wrongflag:5]
vollie lane: ranges written to <TMP>/ranges.txt: 0 of 35 (no /proc/self/maps)        [t/lines/tiny-wrong.log]
vollie lane: USING LAUNCHED JOINS for this process (the spin join pre-flight failed)        [first delivery's host logs]
```

No host example exists for `dropped`, `read back` (Linux only), `copies not freed` (not forced), the vsgb note, or a child log (the
failed child never started). On the phone `rc` is the child's exit (0 built, 3 built with `-cl-opt-disable`, 1 failed, 2 setup), `-<n>`
a signal, `-1000` could not start, `-1001` timed out (120 s); `build_err=-9999` means no build was tried.

`r89 s` lines (0042; unchanged in this revision). They are r88j's lines with the prefix `r88 j` replaced, plus `net` and `line`. Each is
printed as `c3-probe: r89 s ...` in the probe's output:

| line | format |
|---|---|
| svm | `r89 s svm caps_err=%d caps=0x%llx coarse=%d fine_buffer=%d fine_system=%d atomics=%d svm_alloc=%d svm_arg=%d` |
| setup | `r89 s setup m=%d k=%d joins=%d d=%d cap_us=%.0f spin_us=%.0f out=%s watch=%d form=%s shm=%s shm_mb=%.1f kernels=%d row=%d arena_mb=%zu err=%d test=%s jmiss=%d fakehit=%d wrong=%d` |
| error | `r89 s error=setup err=%d shm=%d kernels=%d`; `r89 s error=not_ready hang=%d trip_row=%d trip_pad=%d ref=%zu/%zu`; `r89 s hang block_stopped=1` |
| pf | `r89 s pf kern=row stage=%d pf_us=%.2f proj_us=%.1f cap_us=%.0f trip=%d hang=%d err=%d` |
| pad cal | `r89 s pad cal n=%d/%d us=%.2f/%.2f us_per_iter=%.5f icpt_us=%.2f trip=%d` |
| spin cal | `r89 s spin cal n=%d/%d us=%.2f/%.2f us_per_poll=%.5f icpt_us=%.2f cap_polls=%d bound_us=%.0f trip=%d result=%d` |
| cell | r88j's cell line, 100+ `key=value` fields (`wait=` `launched`/`pad`/`spin`, `out=`, `form=`, `d=`, `margin_us=`, ..., `void=`); a cell refused by the cap: `r89 s cell wait=%s out=%s d=%d margin_us=%d sub_proj_us=%.1f cap_us=%.0f spin_trip=%d void=cap_sub` |
| net | `r89 s net wait=%s delay_us=%d attempt=%d host_work_n=%ld host_work_s=%.4f gap_all_mean=%.2f gap_net_mean=%.2f gap_all_p50=%.2f n_all=%zu miss_pct=%.2f wrong=%ld wrong_at_flag=%ld lost=%ld s_pass=%d s_kill=%d void=%s`; refused: `r89 s net wait=%s delay_us=%d void=cap_sub` |
| line | `r89 s line delays_us=0/60/200 gap_net_mean=%s miss_pct=%s voids=%s measured=%d pass=%d kill=%d verdict=%s` (three `/`-separated values each; `verdict` = `pass`, `kill`, `between`, `not_measured`) |

Real examples (*host*, `t/p89/out3.txt`; the gap values are not meaningful on the Mac, 8.6):

```
c3-probe: r89 s svm caps_err=-59 caps=0x0 coarse=0 fine_buffer=0 fine_system=0 atomics=0 svm_alloc=0 svm_arg=0
c3-probe: r89 s setup m=11008 k=4096 joins=600 d=2 cap_us=16000 spin_us=1000 out=direct watch=1 form=hostptr shm=hostptr shm_mb=26.6 kernels=1 row=1 arena_mb=512 err=0 test=none jmiss=0 fakehit=0 wrong=0
c3-probe: r89 s pf kern=row stage=1 pf_us=0.16 proj_us=20.7 cap_us=16000 trip=0 hang=0 err=0
c3-probe: r89 s pad cal n=256/262144 us=0.13/83.35 us_per_iter=0.00032 icpt_us=0.04 trip=0
c3-probe: r89 s spin cal n=16/131072 us=0.10/630.86 us_per_poll=0.00481 icpt_us=0.02 cap_polls=207769 bound_us=1000 trip=0 result=-1
c3-probe: r89 s net wait=spin delay_us=60 attempt=0 host_work_n=600 host_work_s=0.0401 gap_all_mean=10.17 gap_net_mean=-49.83 gap_all_p50=5.02 n_all=600 miss_pct=0.00 wrong=0 wrong_at_flag=0 lost=0 s_pass=0 s_kill=0 void=0
c3-probe: r89 s line delays_us=0/60/200 gap_net_mean=16.37/-49.83/-110.73 miss_pct=0.50/0.00/4.50 voids=0/0/0 measured=1 pass=0 kill=0 verdict=between
```

The full `r89 s cell` example is the first line of `r89 s cell` in `t/p89/out3.txt` (one line, about 2,000 characters).

### 8.6 What host checks cannot show

- The phone's driver compiling the lane sources in the child, and `clCreateProgramWithBinary` accepting the binary (the host child is a
  build of `tool/clc.c` against Apple's OpenCL; R83 to R88 show the path works on the phone for the probe's kernels, not for these two
  sources). The A6X define is not set on the Mac.
- `posix_spawn` with the app's environment and SELinux context; the default helper path inside the APK's native library dir.
- The page drop, the touch-back and the ranges file (Linux only; no line on the Mac). Their ms values will exist only on the phone.
- The queue-idle wait on the Adreno (on the Mac the queue was idle in 0.1 ms every time); the "copies not freed" path was not forced.
- Whether the copies' memory is really returned on the phone (on the Mac, GPU allocations do not show in the process footprint; the
  lane's own `copy_mb` is what 8.2 row 8 shows).
- `svm_c11`, spin timing, misses, the 500 us spin and the 200 ms deadline in practice, heat, residency, speed.
- `r89 s` gap values: on the Mac the launched cells show gaps below the host work (for example 15.5 us at 200 us of host work), so
  Apple's profiling stamps are not usable for the gap; only the phone's numbers count.

## 9. Lead's changes after this revision (2026-12-26)

Found while joining the patch with kit r56's app. All in `vollie-lane.h`; 0042 is unchanged (`f8776bfe…1ee7`).
**0041 is now sha256 `bae138eb020ac432362a04d1f4783b58cc2fd01bef31f83b21a79513ce878f59`;** the hash in section 8 is the revision before these changes.

| found | change |
|---|---|
| the GPU share was read once per process, but the app runs three models with three shares in one process | read again at every weight-table build; printed on the `lane weights` line |
| the spin limit was calibrated on a cold clock, so 500 us could become much shorter at the raised clock | shortest of 32 samples at each of two caps |
| the shared memory was sized for the first model's GPU rows, so a later, larger model lost the lane for the process | sized for all rows of the first model |

`tools/c3_r89_parse.py` (lead) reads both reports; `--selftest` passes. `tools/c3_clcheck.py` on the kit's tree: 28 sources, 0 failed (*host*).
