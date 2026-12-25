# R88 probe: blocks r88j and r88w, kit r55 (Tom, 2026-12-25)

Pre-registration: [prereg/R88-done-flag-join-two-column-kernels.md](../../prereg/R88-done-flag-join-two-column-kernels.md) (lines not changed).
Nothing here is committed; the kit is not built or uploaded. Every number below is *host* (Apple M4 Pro laptop, correctness only) or
*estimated*; none is a phone number.

## 1. What is built

| file | what |
|---|---|
| `patches/llama.cpp-c3/0040-r88-probe.patch` | blocks r88j and r88w in `src/llama-vollie-probe.cpp` (probe only; no graph calls them); on top of 0039 |
| `patches/app-c3/0025-kit-r55.patch` | kit r55, app 1.55.0+55: one button "Run R88 ...", one save button "Save R88 results (kit r55) to Downloads" |
| `tools/c3_probe_parse.py` | `r88report` under "R88", applies the prereg lines; `r88selftest` (4 variants) |
| `lab/llama.cpp-c3r88`, `lab/app-c3r55` | the trees (r87 / r54 copies plus the patches) |

**Knobs.** A block runs only when `VOLLIE_PROBE` is set and its own knob is exactly `1`: `VOLLIE_C3_R88J` (r88j), `VOLLIE_C3_R88W` (r88w).
Cap, deadline, pre-flight and pin rules are the ones of 0036 to 0039 (`VOLLIE_C3_GPU_CAP_MS=16` from the app). Optional knobs (defaults in
brackets, the app sets none): `VOLLIE_C3_R88J_D` [4], `VOLLIE_C3_R88J_SPIN_US` [1000, clamped 50 .. cap/8], `VOLLIE_C3_R88J_OUT`
[both | copy | direct], `VOLLIE_C3_R88J_WATCH` [1], `VOLLIE_C3_R88W_SECS` [3], `VOLLIE_C3_R88W_MB` [512]. Host-check hook only (the app never
sets it): `VOLLIE_C3_R88_TEST` = `wrong:<pct>` | `kbad:w88` | `kbad:k88`; the older hooks also reach r88j: `VOLLIE_C3_R86_TEST=jmiss:<pct>` (forced misses) and `VOLLIE_C3_R87_TEST=fakehit:<pct>`.

**r88j (A).** The r87s harness (M 11008, K 4096, 600 joins per cell, D = 4 joins per submission, two submissions in flight) with a done flag:
each join is `[wait] copy gemv flag`; the flag kernel writes the product's sequence number into shared memory after a work-group barrier,
and the host polls that word, not the event. At flag time the host compares the output with the reference (`wrong_at_flag`; flag before
correct data = `wrong`; `wrong_late` = it was right within 2 ms), then writes input n+1 and the next sequence number. A miss (deadline, or
the spin gave up) bumps an epoch, discards the queue and relaunches (class r).
- Memory form, printed as `form=`: `svm_c11` when the device has fine-grain SVM buffers with atomics and the kernels build as CL 2.0
  (atomics `memory_scope_all_svm_devices`, acquire / release); else `svm_volatile` (volatile + `mem_fence`); else `hostptr`.
  `r88 j svm` prints the queried caps.
- Waits: pads 0 / 30 / 60 / 100 us (calibrated loop), and a spin kernel on the host's sequence number, bounded by `spin_us` (1000 us,
  calibrated to polls; giving up = exit -1 = a miss, `spin_gaveup`; `gaveup_seen` = the copy still saw the right number).
- Outputs: `copy` (the flag kernel copies the product into a per-join slot of shared memory) and `direct` (the product is written there).
- Cell order: launched, copy pads 0/30/60/100, copy spin, direct spin, direct pads 100/60/30/0, launched.
- Per cell: gap = START(gemv n) - END(gemv n-1) mean / p50 / p90 over **all** joins and per class (in, b, r, m); misses, wrong, stale,
  lost; `fe` = host time flag seen -> event seen (all, b, in); `flag_before_subend` / `flag_after_subend` for in / b joins (`_r` for
  relaunches); `flag_after_own_event`; `ln_pass`, `ln_kill`; `void` = hang / err / lost / cap / cap_sub / wrong / placement.

**Known versus inferred (mid-submission visibility).** Known, *device* R75: in `svm_c11` a host write reaches a spinning kernel (flag
round trip p50 0.9 us) and a kernel's counter is visible to the host during the run (3.75 us); the 1.x forms never saw either. Known, *device*
R87: the host sees an event complete only when the whole submission retires. Inferred, not measured: that a flag written by kernel k of a
submission is visible before kernels k+1 .. of the same submission finish. r88j tells the two cases apart: `flag_before_subend` > 0 with small
`fe_b` = visible mid-submission (a long gap is then a slow join); `flag_before_subend` = 0 with misses = "flag never seen before the submission
ended". The parser prints that line.

**r88w (B).** Tall 11008 x 4096 and wide 4096 x 11008, dense Q4_0, 512 MB arena, 10 GPU copies.
- GPU: the upstream row kernel (`gemv_noshuffle_q4_0_f32`) generalised to NC = 1 / 2 / 3 columns with one weight load per column set.
  Identity of every column against the one-column product (bit for bit), builds `w2`, `w3` (upstream options), `w2nm`, `w3nm` (no FP
  contraction) and the broken control `w2bad` (last column reduced in another order). Timed: the upstream-option build if it matches and
  `w2bad` is caught, else the nm build if it matches, else none (cells void=identity).
- CPU: the memo-19 k-position kernel on the 0017 no-sub dot (width 1 = `dot_nosub`), widths 2 and 3, four threads on cpus 4-7; identity on
  cpu 4 over 2,048 rows x 8 configurations, broken control `k2b` (must be caught in 8/8).
- Cells: part 0 alone, ABBA widths 1 2 3 3 2 1, mode gpu then cpu; part 1 both engines side by side, same order; 3 s per cell after 1 s warm;
  GPU MHz sampled per cell (`gmhz_mean / lo / hi / n`), CPU clocks and pins as in 0039.

**Parser scoring.** A: best valid flag cell = lowest `gap_all_mean` among cells with void=0; PASS if that cell has mean <= 60 and misses <= 5 %
and no wrong; KILL if best mean >= 150 or misses > 20 % in every valid flag cell. B: per shape and ABBA half, ratio = t(width 2) / t(width 1),
only if both cells are valid and (GPU) their `gmhz_mean` are within 5 %; the value is the mean of the two halves and exists only if both halves
have one (no mixed-clock means). B-GPU uses `gpu_us_p50`, B-CPU `cpu_pass_ms`, worse shape. Width 3 and side by side are descriptive.

## 2. Choices the prereg leaves open (my default; the lead decides)

1. **Which cell is "best" for A.** I take the lowest mean among valid cells, and the pass line must hold on that cell; the parser also lists
   every cell that meets the full line. If a cell with a higher mean meets the line while the lowest-mean cell has misses > 5 %, my reading
   gives "between". Suggest: keep, or say "any valid cell meeting the line passes".
2. **Spin bound 1000 us, gave-up = miss.** A spin that gives up costs about the bound; counting it as a hit would hide a slow join.
3. **`fe_b` includes relaunches (class r)**; the visibility counters do not (in / b only, `_r` apart).
4. **Output form.** Both copy and direct are measured; neither is preferred by the prereg. Suggest the A line takes the best of both.
5. **cg from the device clock.** `gpu_us_p50` is the profiling time of one product; mean of both ABBA halves, not a pooled median.
6. **Kit models.** The R88 button still appears only when the kit models are present (as R87's), although R88 needs no model.

## 3. Expected run time (*estimated*)

r88j about 1.5 to 2 min (host run 60 to 90 s); r88w about 4 to 5 min (36 cells x 4 s + setup; host run 2 min 27 s). App estimates 120 s and
300 s, budget 20 min including two gates of at most 180 s (worst case 13 min).

## 4. Host checks (*host*, Apple M4 Pro; correctness only, timings not used)

| # | check | result |
|---|---|---|
| 1 | knobs off: no knob, only `VOLLIE_PROBE`, only block knobs, knob `2` / `yes`, the other block's knob | 0 lines, return -1 in every case; r87s still runs (6 cells) |
| 2 | host build (`-DVOLLIE_R46_HOST_TEST`), format check of every new `o.line` with a printf-attributed copy | no warning in new lines (only the old -Wcast-qual at lines 114-115) |
| 3 | r88j plain | Apple OpenCL 1.2, no SVM (`caps_err=-59`) -> `form=hostptr`. Every chained join misses (flags of chained submissions never seen: `flag_before_subend=0`), relaunches hit; launched references void=0. Copy-pad cells void=wrong: flag seen before the copied data (`wrong_at_flag = wrong_late`, right within 2 ms) - the check works; direct cells clean. Spins all give up on Apple (`gaveup_seen=300`), counted as misses. One earlier run (before the watcher fix) had 600/600 spin hits with flags before submission end, so the hit path was exercised. |
| 4 | forced miss `jmiss:100` | 600/600 injected, miss 100 %, no crash |
| 5 | forced fake hit `fakehit:50` | fake hit with wrong data -> `wrong_hit=1`, void=wrong |
| 6 | forced wrong `wrong:50` (NaN from the flag kernel) | wrong = wrong_hit = 150 in every flag cell, void=wrong; launched cells void=0 |
| 7 | r88w plain | CPU identity 8/8 configs, mis_w2 = mis_w3 = 0, control caught 8/8; GPU w1 / w2 / w3 match bit for bit on both shapes, nm builds do not (18,556 of 22,016 rows on tall: contraction matters), `w2bad` caught; 36 cells void=0 |
| 8 | broken GPU kernel `kbad:w88` (w2 swapped with w2bad) | w2 mismatches, control not caught, timed w2 = w3 = none, width 2 / 3 GPU cells void=identity, width 1 and CPU cells void=0 |
| 9 | broken CPU kernel `kbad:k88` | mis_w2=1661, ok=0, every cpu and both cell void=identity, gpu cells void=0 |
| 10 | parser | `--selftest` passes (r88: pass, clock mismatch, wrong, no-flag variants); 8 device reports r43 .. r54 print byte-identical to before |
| 11 | patches | `git apply` of 0040 on c3r87's file and of 0025 on r54's four files reproduces the trees (cmp); no private path or token |
| 12 | app | `flutter test` 52/52; `flutter analyze lib test` 8 findings, all old |
| 13 | NDK r28.2 arm64, `android/build_cpu.sh` configuration, target `llama` | links, exports `llama_vollie_probe`; 15 warnings, same as r87, none in new lines |
| 14 | tree | every file of `git -C lab/llama.cpp ls-files` (3,796) present in c3r88, `build-xcframework.sh` included |

Fixed during the checks: a watcher thread that stamped events crashed Apple's driver (OpenCL calls from two threads); events are now stamped
on the polling thread (no earlier block calls OpenCL from two threads either). Gave-up spins were counted as hits when the copy saw the right
number; now misses. The forced-wrong hook aliased with join parity; it now hashes the enqueue id.

## 5. Not checked

- Anything on the Adreno 660: `svm_c11` build and atomics, whether flags are visible mid-submission, spin behaviour, the GPU MHz read in
  r88w cells (`-1` on the host), identity of w2 / w3 against w1 under Adreno's compiler (on Apple the upstream-option build matched and nm did
  not; on Adreno either may differ, and then width 2 is void, not wrong), CPU timings, pins, heat.
- The APK (not built), the HF upload, the app on a phone.
- Apple's profiling times (`gpu_us_p50` about 4 us for a 22 MB product) are not credible; host ratios are not used for anything.
