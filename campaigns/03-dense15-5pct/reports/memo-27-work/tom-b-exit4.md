# R84 block B, `hang at=pers exit=4`: cause, fix (0034), host checks

Tom, 2026-12-22. Task from the lead (owner approved 2026-12-22: fix B, re-measure it later). Labels: *device* = the R84 file
`reports/device/vollie-c3probe-r50-2026-12-22T1808.json` (block `r46b`, 21 lines) or R83's file; *host* = this laptop (Apple M4 Pro,
Apple OpenCL 1.2, `-DVOLLIE_R46_HOST_TEST`: no SVM, no CPU joiner, GPU self-go), which shows function only; *estimated* = arithmetic.
Nothing here is committed, no kit is built, R85 files and `tools/c3_probe_parse.py` are untouched.

## 1. What the file and the code say (certain)

The child's 8 lines end after `r46 b v2 ... ngroups=6 poll_cap=65536 watchdog_s=0.10 trip=0` with `r46 b hang at=pers exit=4`, then
`x4 child blk=r46b_c rc=4 s=26.43 timeout=0` (*device*). In 0029's `blockB` the tag `pers` is printed in one place only, the lambda
`pers()`:

```
if (!err && ev) { const cl_int s = spin_ev(ev); if (s == EV_DL) { wd = 1; st(fl + 32, 1); if (V2 && spin_ev(ev) == EV_DL) hang_exit("pers"); } }
```

So the timeout that fired was the **wait on the persistent dispatch's event**. It timed out twice. The first time was `spin_ev`'s 2.0 s
`EV_DEADLINE`. The abort flag `fl[32]` was then set, and the second `spin_ev` timed out after another 2.0 s. The dispatch had
6 groups and about 6 x 1.5 to 2.0 ms = about 12 ms of work (*estimated* from the `pf` launch times, *device*). It was still not complete
about 4.0 s after the joiner returned, which is more than 300 times its work.

The phase was **repeat 0**, because no `rep` line was printed and that line is printed only after all three forms. Repeat 0's order is
`LPN`. L finished, because a missed L deadline prints `at=launched` and the sizing launches print `at=size`. So it was **P (joiner) or N
(no-wait)**. Both call the same `pers()` with the same tag, so the file cannot tell them apart.

The sizing worked as designed: `launch_max_us=1965.1`, ngroups 6, no cap trip. **So the hang is not the R83 problem of a dispatch that
was simply too long.**

## 2. Cause

**Certain:** the persistent kernel, once enqueued on the phone, did not complete within about 4 s in P or N of repeat 0. Neither the
in-kernel poll cap nor the abort flag ended it.

**Likely:** the failure is in the persistent dispatch itself, not in its size or the speed of its column loop. The same class happened
twice with different parameters:

| | R83 (kit r46) | R84 (kit r50) |
|---|---|---|
| kernel | pers v1 (fma, about 97 ms a group) | pers2 (mad + unroll, about 2 ms a group) |
| groups, poll cap | 32, 2^22 | 6, 2^16 |
| end | no `rep` line, child killed at 152 s (*device*) | no `rep` line, `exit=4` (*device*) |

If the kernel only had to wait out its poll cap, it would end once every work-group had spun at most 65,536 polls. R75's flag test
(*device*, `pp11`, the same `svm_c11` atomics) shows a CPU-to-GPU round trip of 0.9 µs. At that rate the cap is under 0.1 s. A cap
that holds the kernel for more than 4 s would need more than 61 µs per poll (*estimated*). No measurement shows polls that slow.

**Guess (mechanisms the file cannot separate):**

- (a) In P, the CPU-to-GPU or GPU-to-CPU flag is not seen inside this 11-work-group kernel. R75's flag test used one work item. The
  work-groups then spin until the cap, and in this kernel polls would have to be at least 60 times slower than in R75.
- (b) The dispatch never runs or never retires: a GPU fault, or a context that KGSL stops. In that case the event stays in
  submitted/running state rather than reporting an error.
- (c) In N, the kernel is at least 340 times slower per group than the launched kernel (at least 0.7 s a group, *estimated*). This is
  possible only if the persistent form compiles to something much worse than strip2. In 0029, N cannot be aborted, because it never
  reads `fl[32]`.
- (d) A work-group of 256 above pers2's own `CL_KERNEL_WORK_GROUP_SIZE`. strip2 reports `wg_max=384` with 272 B of private memory
  (*device*, R84 A `kinfo`). pers2 holds more live state, and nobody printed its `wg_max`. A compliant driver would reject the enqueue
  with -54 and the code would carry on, so this is a hang only if the driver accepts the size and launches it anyway.

**Timeline (*estimated*):**

| item | time |
|---|---|
| child start and GPU init | about 1 s |
| builds | 0.23 s |
| buffers for two shapes | about 2 to 3 s (R84 A: `setup_s=1.3` for 1,004 MB) |
| pre-flight | 0.1 s |
| L's CPU ramp (`prep(L4, true)`: 0.5 s warm-up plus up to 2 s) | 0.5 to 2.5 s |
| P's joiner ramp | 0.5 to 2.5 s |
| joiner watchdog and the two deadlines | 4.1 s |
| **total accounted** | **about 9 to 14 s** |

The child took 26.43 s, so about 12 to 17 s are unaccounted. They fall either before the hang line, in a call with no deadline (the
blocking `ctr` write, `clEnqueueNDRangeKernel`, `clFlush`), or after it, in `_exit(4)` tearing down a stuck GPU context. If the time
is in the teardown, (b) gains weight. The file cannot tell which.

## 3. Fix: `patches/llama.cpp-c3/0034-r46b-b3.patch`

- 227 lines, sha256 `29179e3843d0bd00ee6d2118f9f1e8b69fac0b67de7b4f265175e99ef10b55c6`.
- Changes only `src/llama-vollie-probe.cpp` and applies after 0033 (kit r51's tree; `git apply --check` passes on
  `lab/llama.cpp-c3r84`).
- Work tree: `lab/llama.cpp-c3r86b`, an APFS clone of `lab/llama.cpp-c3r84` plus 0034. `lab/llama.cpp-c3r84` itself is unchanged.
- Off by default: it acts only with `VOLLIE_C3_R46_B3=1` **and** `VOLLIE_C3_R46_V2=1`. The parent passes the knob to the child
  `r46b_c`, as 0029 does for V2.

The smallest change that removes guesses (c) and (d) and lets the next run separate (a) from (b):

1. **pers3 kernel (B3 only).** It is pers2 with three additions; the column loop, work split, reduction and order are unchanged.
   - The abort flag `fl[32]` is read at every tile grab, so **every form, including N, stops at the next tile** once the host aborts.
     The go-wait also re-checks the abort, so N ends with `fl[48] = -(G+1)`.
   - `fl[64]` counts the work-groups that started (an SVM atomic at all-SVM-devices scope).
   - `fl[65]` = (group << 8) | tiles done, written at each completed tile.
   - Cost: one extra SVM load and one SVM store per tile, about 8 to 22 tiles a group. This may move P and N by the same small amount.
     J_F is P minus N, so it should mostly cancel (*estimated*, not measured). **Declare this in the re-run's prereg.**
2. **`r46 b kinfo kern=pers3 wg_max= private_b= local_b= need=256`** before any launch. If `wg_max < 256`, the block prints
   `r46 b void=wg` and launches nothing (removes (d)).
3. **A line before every wait**, flushed at once (the child's tee):
   - format: `r46 b ph rep=<r> ph=<-|L|P|N> step=<s> t_ms=<ms since block start>`
   - steps: the order line at repeat start; L `ramp`, `launch`, `finish`; P/N `zero`, `ramp` (P), `enqueue`, `join` (P), `wait`,
     `finish`; `cmp`
   - a `done` line after each persistent dispatch, carrying `err wd` and the snapshot below
   - if the joiner's watchdog fired, a `joiner_watchdog` line; at the first missed deadline, an `abort_wait` line
4. **The hang line carries the state.** It reads `r46 b hang at=<tag> rep= ph= t_ms= ev_status= fl0= fl16= fl32= fl48= wg_started=
   prog_group= prog_tiles= joiner_seen= exit=4`:
   - `ev_status` is the event's own status: 3 queued, 2 submitted, 1 running.
   - `t_ms` against the parent's `x4 child ... s=` splits the time before the exit from the teardown.
   - The exit itself (`_exit(4)`) is unchanged.

With B3 unset, block B prints and launches exactly what 0029 did. The added code is either B3-guarded or does no work that changes
the output (event handles saved, a clock read).

How to read the next file (one line decides; no new run needed to interpret it):

| on the hang line or the last `ph` line | reading |
|---|---|
| stopped at a step with no deadline (`zero`, `enqueue`, `join`, `finish`, `cmp`) | that call blocks, not the kernel |
| `ev_status` 3 or 2, `wg_started=0` | the dispatch never ran (driver or submission, (b)) |
| `ev_status` 1, `wg_started` < 11 and progress stuck | work-groups not running or a GPU stall ((b), residency) |
| P only: `fl0` < groups the joiner should see, or `joiner_seen` = ngroups with the kernel still waiting | flag visibility in a multi-work-group kernel ((a)), split by direction |
| `fl48` < 0 (the kernel returned) but the event not complete | the kernel ended but its event never completed: a driver problem |
| N completes and P aborts cleanly | B gives N's numbers. The rep is void (wd); the protocol is at fault |

## 4. Host checks (*host*; function only)

| check | result |
|---|---|
| builds | 0034 compiles on the host (`build-new`, `-DVOLLIE_R46_HOST_TEST`) and with NDK 28.2 for arm64 (`libllama.so` links, no error). The Android binary is not run anywhere |
| B3 unset: identical to kit r51's tree | Same-session runs of a build of the unpatched r51 tree (`build-base`) and the patched build (`build-new`). Deterministic lines identical (compile time `s=` and `secs=` removed): r46a v1 (26 lines incl. 24 `num`), r46a v2 (44), r46b_c v1 and v2 (`build`/`setup`/`alloc`), r84c (21 `src/build/kinfo/setup/emu/num`), r84d D-ID. r46b_c v1 and v2: every line the same apart from numbers, and outcome fields identical in all 10 reps (`diff_pers=0 diff_nowait=0 wd=0 exit=32/32 err=0/0/0`). No `r46 b ph` line printed |
| B3 set | pers3 builds. `kinfo wg_max=256` on the M4; 10 of 10 reps `diff_pers=0 diff_nowait=0`, `exit_pers=exit_nowait=32`, `wd=0`; 150 `ph` lines (15 a rep). The `done` snapshot (read back after the dispatch on the host) shows `wg_started=11 prog_group=31 prog_tiles=8 fl48=32`, as expected: the last group is 4096 rows = 8 tiles |
| per-tile abort | Temporary local edit, reverted, not in the patch: `fl[32]=1` preset. Both P and N return at once with `fl48=-1`, `prog_tiles=0`, 11 work-groups started. In 0029, N ignores the abort |
| perplexity | not run: 0034 changes only the probe file, which no graph calls |

**Not checkable on the host:**
- fine-grain SVM and C11 atomics at all-SVM-devices scope (Apple OpenCL 1.2 has neither)
- the CPU joiner and the joiner watchdog
- the live flag snapshot: on the host it prints -1 except at `done`
- the abort sent while a kernel is running
- every `EV_DL`/`hang_exit` path (nothing hangs here)
- pers3's `wg_max` on the Adreno 660
- the 26 s timeline

The host's `wg_max=256` says nothing about the phone's.

## 5. Unknowns, and whether a phone re-run of B is likely to measure F

- Unknown: which of P or N hung, which mechanism (a) to (d), and where about 12 to 17 s of the child's 26.4 s went.
- 0034 does not remove an identified root cause. It removes (c) and (d) and makes every other failure self-describing.

Judgements, not measurements:
- P(a B3 re-run's file says where it stopped) about 0.9.
- P(B gives a scored J_F, i.e. P and N complete in at least most reps with ngroups ≥ 4) about 0.3. The two device runs so far both
  hung in the first persistent dispatch, and no change here targets a known fault.
- If (a) or (b) is the cause, the next fix is a different design, not a parameter. Two candidates: no SVM flags (GPU self-go, as on the
  host, which measures the no-CPU form only), or a single-work-group handshake test before the 11-group one.

**Recommendation:** run B3 once as a diagnostic block, pre-registered as such (void and kill rules unchanged; F scored only if it
completes). Plan the fix that follows from its lines rather than expecting F from it.

For a kit carrying 0034:
- the parser needs to know the new `r46 b ph`, `r46 b kinfo`, `r46 b void=wg` lines and the longer hang line. `tools/c3_probe_parse.py`
  is pinned by R85 and was not touched.
- the app must set `VOLLIE_C3_R46_B3=1` next to V2 for r46b.
