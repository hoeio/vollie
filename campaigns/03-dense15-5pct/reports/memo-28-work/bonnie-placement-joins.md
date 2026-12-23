# memo-28 lane C: thread placement on the phone, and CPU-GPU joins without the persistent kernel

Bonnie (second instance), 2026-12-23. Desk work: no model loaded, no phone, no kit, nothing committed. Labels: *device* = read from
a phone report on the host; *published* = a cited source; *estimated* = arithmetic; "guess" is marked as such. A verdict is the
lead's; this file gives findings and recommendations.

Files (all in `reports/memo-28-work/`):

| file | what |
|---|---|
| `bonnie_place28.py`, `bonnie-place28-out.txt` | placement evidence in every device report (63 JSON files in the three `reports/device` folders) |
| `bonnie_joins28.py`, `bonnie-joins28-out.txt` | join arrangements without F, per join, per layer, per token |

Run both from the repository root with `python3 -I -B <script>`.

## 0. Answer first

1. **The refused pins are Qualcomm core control, and the reports already prove it.** The decode kits since r39 store
   `core_ctl/global_state` before and after every run; nobody had read it. Policy 4 (the three A78) runs with `min_cpus 2`,
   `max_cpus 3`, `offline_delay_ms 100`; policy 7 (the X1) with `min_cpus 0`. At rest one A78 is isolated: in **241 of 282** runs
   of R73 to R81 the sample before the run shows one of cpus 4, 5, 6 isolated (*device*). In **209 of 282** runs a worker's
   `sched_setaffinity` to its single cpu failed at its first graph; for cpus 4 to 6 the refused cpu was the isolated one in
   199 of 209 refusals (*device*). The file `/sys/devices/system/cpu/isolated`, which R76 used to close this ("C7 closed"), is
   empty in all 282 samples: it is not where core control shows.
2. **It does not reach the decode as misplacement.** The runtime re-checks the mask at every graph start, and the second attempt
   works: 1 graph start in 33 is off the mask (the prefill graph), never on an A55, and only 10 of 531 scored runs have more than
   one (*device*). So the R81 bursts, the token-1 excess and the slow runs are **not** threads on small cores.
3. **What does reach the decode is waiting, not placement.** Each worker is pinned to one cpu and cannot move when something else
   takes that cpu. Run-queue wait of the worst thread: median 1.83, mean 3.59, p90 8.72 ms per token over 141 scored runs of R78
   to R81 (*device*). Within model and arm, token time rises 2.07 ms per ms of that wait, and the memo-23 slow-token excess
   correlates 0.52 with it. The calling Dart thread on cpu 4 is the largest waiter in 103 of 141 runs. Campaign 2's slowest runs
   show the same (correlation of tok/s with wait −0.88 or stronger in 5 of 14 groups).
4. **The probes are where the refusals cost.** The probe pins once and never retries, with the parent on cpus 0 to 3, so a refused
   thread stays on an A55 for the whole cell: R72 103 of 241 cells, R77 every 4-7 triplet, R85 all 18 D-COLD cells (*device*).
5. **Expected value** (*estimated*): removing the wait is worth 1 to 4 % of token time, about +0.06 to +0.24 tok/s on R81's base
   arm and +0.1 to +0.5 at 12 tok/s; centre 2 %. The larger value is no more void probe cells.
6. **Joins without F.** Per join (*estimated* from *device* parts): R76's form 135 to 153 µs warm and 307 to 325 cold; the same
   kernels with only the lead thread stalled 72 to 96; a new "padded chain" (the next kernel queued behind the running one and a
   pad kernel, checked by a sequence number) 34 to 68; F 4.7. At 4 joins per layer the padded chain is 3.5 to 7.9 ms per token
   above F, against 16 to 19 for R76's form.
7. **F: no device round of its own.** At the measured kg (R84) the priced stack is under 12 on two subjects with F, so F no longer
   decides anything alone, and the chance of a scored J_F is put at 0.3. Recommendation: carry 0034's block as the last block of
   the next kit that goes to the phone anyway (diagnostic only), stop requiring F in priced stacks, and reopen it only if a strip
   kernel puts a stack within reach.

## 1. Placement

### 1.1 What the reports hold

| reports | fields that show placement | used here |
|---|---|---|
| campaign 1, `reports/device/r1` to `r16` (root) | two `cpu-bench ... pinned=1` lines in r13 to r15; nothing per thread | no evidence either way |
| campaign 2, r17 to r26 | `thread_samples` from r23; no runtime line | not enough |
| campaign 2, r27 to r31 (R66 to R71) | `c2-pool`, `c2-sched`, `thread_samples`; mask `0xf0` for every thread, 3 threads | yes |
| campaign 3 decode, r40 to r45 (R73 to R81) | the same plus `core_before` / `core_after` (core control), `clk_1hz`, `workers_after`; masks `0x10,0x20,0x40,0x80`, 4 threads | yes |
| campaign 3 probes, r29 to r51 | `cpu_ok`, `thr=` (off / checks @ cpu), canaries `spin7_pin` / `spin7_at`, `pinned=`, `d_thr`, `off_reps` | yes |

No report has placement **per token**: `c2-pool`'s histogram is one per prompt and sums prefill and decode. So the burst and
token-1 questions can be tested per run only (section 1.4).

### 1.2 Decode runs (*device*, `bonnie-place28-out.txt` parts A, A3, A4)

| kit (round) | runs | a big core isolated before the run | runs with a refused pin | refusals: cpu 4 / 5 / 6 / 7 (isolated before) | graph starts off the mask | on an A55 |
|---|---|---|---|---|---|---|
| r40 (R73, 14:26) | 39 | 31 | 29 | 9 (9) / 6 (6) / 14 (14) / 3 (0) | 32 of 5,148 | 0 |
| r40 (R73, 17:59) | 39 | 34 | 35 | 7 (7) / 15 (14) / 13 (12) / 3 (0) | 38 of 5,148 | 0 |
| r41 (R78) | 39 | 37 | 36 | 4 (4) / 18 (16) / 14 (14) / 0 | 36 of 5,148 | 0 |
| r42 (R79) | 39 | 30 | 28 | 8 (8) / 12 (11) / 8 (7) / 0 | 28 of 5,148 | 0 |
| r43 | 42 | 35 | 26 | 9 (8) / 10 (9) / 7 (7) / 2 (0) | 28 of 5,544 | 0 |
| r44 (R80) | 42 | 37 | 31 | 11 (11) / 11 (10) / 9 (9) / 2 (0) | 33 of 5,544 | 0 |
| r45 (R81) | 42 | 37 | 24 | 6 (6) / 8 (7) / 10 (10) / 2 (0) | 26 of 5,544 | 0 |
| **sum** | **282** | **241** | **209** | 54 (53) / 80 (73) / 75 (73) / 12 (0) | 221 of 37,224 | **0** |

- **State.** It is the resting state, not heat or battery: `core_ctl4` reads need 2 / active 2 in 241 samples and 3 / 3 in 41; the
  isolated cpu is 4, 5 or 6 about equally. Every gated run follows a 60 s rest, so the cluster is idle when the run begins.
  `online` is `0-7` and the cgroup is `cpuset:/top-app` in every sample, so neither hotplug nor a cpuset change shows.
- **The typical run.** `c2-pool ... w2=30249:0x40:s1:e1:c5=1,c6=32`: cpu 6 was isolated, the first call failed, the thread ran the
  prefill graph on cpu 5 beside its owner, and from the second graph it sat on cpu 6. The load itself made core control return the
  cpu. Cost: one worker shares a core for part of the prefill graph. The decode metric does not contain it.
- **The X1.** 12 refusals of cpu 7, none with cpu 7 isolated in the sample before, and `core_ctl7` reads need 1 / active 1 in all
  282 samples. With `min_cpus 0` it can be isolated between the sample and the first graph; that is a guess. `clk_1hz` shows
  policy 7 at or under 1,000 MHz while policy 4 works in 23 of about 10,150 seconds, 20 of them in R73's thrashing runs.
- **Campaign 2 (mask `0xf0`, R66 to R71):** 0 refusals in 336 runs, as expected: a set of four cpus is never all isolated.
  r27 has 31 graph starts on an A55; it is the one kit with runs on mask `0xff` (10 runs).

### 1.3 Probe runs (*device*, part B)

| report | evidence |
|---|---|
| R69 (r29, two runs) | 7 and 8 of 28 cells with a worker off its cpu; the X1 hot cell both times |
| R72 (r33) | 103 of 241 cells; 101 threads off for **all** their checks, last seen on an A55; 95 of them the cpu-7 thread |
| R76 (r37), canaries | cpu 7: pin accepted but thread elsewhere 25 of 59; cpu 4: pin refused 29 of 59 (25 of those on an A55) |
| R77 (r38) | 43 of 68 cells; canaries: cpu 7 refused 53 of 86, cpu 4 refused 29, cpu 5 refused 19 |
| r43 probe | 6 of 9 cells; cpu 7 refused 12 of 21, cpu 5 refused 8, cpu 4 refused 7 |
| R85 (r51, 19:34) | D-HOT cpu 7 `pinned=0`; all 9 D-COLD cells on cpus {2, 5, 6, 1} or similar |
| R85 (r51, 2026-12-23) | D-ID and D-HOT cpu 4 `pinned=0`; all 9 D-COLD cells with the cpu-4 worker on cpus 1 to 3 |

Two forms appear, and both fit core control: **refused** (the cpu is isolated when the call is made) and **accepted, thread
elsewhere** (the cpu is isolated afterwards and the kernel moves the thread off; R72 read the affinity back as asked).
The probe differs from the decode in three ways that make it worse: it pins once (`pin()` in `src/llama-vollie-probe.cpp:121` of
`lab/llama.cpp-c3r84`, one `sched_setaffinity`, the result printed or ignored), its parent waits on cpus 0 to 3 so a refused child
inherits the small cores, and its cells begin from idle (after a gate wait of up to 180 s, or between cells).

### 1.4 Does it reach the decode?

**As threads on the wrong core: no** (section 0, point 2). **As waiting for the right core: yes, measurably.**

Run-queue wait from `c2-sched` (`/proc/thread-self/schedstat`, summed over the decode's graphs), scored runs:

| rounds | runs | worst thread's wait, ms per token: median / mean / p90 / max | wait ÷ token time, median / mean | ms of token time per ms of wait (within model and arm) |
|---|---|---|---|---|
| R79 (r42) | 33 | 1.29 / 1.89 / 4.61 / 10.64 | 0.008 / 0.010 | 2.10 |
| r43 | 36 | 1.86 / 3.80 / 9.70 / 20.94 | 0.009 / 0.017 | 2.32 |
| R80 (r44) | 36 | 1.32 / 4.28 / 13.40 / 37.90 | 0.006 / 0.021 | 1.81 |
| R81 (r45) | 36 | 2.93 / 4.26 / 10.87 / 15.69 | 0.016 / 0.022 | 2.89 |
| all four | 141 | 1.83 / 3.59 / 8.72 / 37.90 | 0.009 / 0.017 | 2.07 |
| campaign 2, r28 to r31 (`0xf0`, 3 threads) | 248 | 0.00 / 0.16 / 0.23 / 12.70 | 0.0001 / 0.003 | 3.09 |

- **R81's bursts (memo-23 section 4, T34).** Over R81's 36 gated runs the slow-token excess correlates **0.52** with the worst
  thread's wait (mean excess 2.00, mean wait 4.26 ms per token; part A6). Three base runs with no slow token and wait under
  0.25 ms are the fastest Yi run (6.21 tok/s) and the two fastest DeepSeek runs (5.47, 5.37) of that arm. So T34's "a worker sharing its core" is
  supported; "a worker off its core" is not. This is a per-run correlation, not a per-token join: the fields do not exist.
- **Who waits.** Mean wait by worker: cpu 4 (the calling Dart thread) 3.15 ms per token, cpu 5 1.16, cpu 6 1.02, cpu 7 0.64.
  The app's other DartWorker threads all run at nice −10, the pool's own value, and were last seen on cpu 4 in 189, cpu 5 in 134,
  cpu 6 in 159 and cpu 7 in 32 of 547 samples. That they are the intruders is a **guess**; no report names the thread that ran.
- **Token-1 excess.** Not testable: token 1 has no placement field of its own, and R81's token 1 carries 5,735 major faults in the
  run I opened, which is I/O. No claim.
- **Slow runs of R70 to R81.** Campaign 2: Granite's slowest runs (9.42 and 12.55 tok/s) have 10.9 and 12.7 ms of wait per 43 ms
  token; correlation of tok/s with wait −0.93, −0.99, −0.91 (Granite), −0.92, −0.88 (OLMoE, r31). Campaign 3: −0.86 to −0.99 in
  12 of 30 groups, weak in the others. Waiting is one cause of slow runs, next to faults and caps; the slope above 1 says the
  two are mixed (a thrashing run both faults and waits), so the slope is an upper reading of what a fix returns.

### 1.5 What the runtime does when a pin fails

| path | file:line | on failure |
|---|---|---|
| VOLLIE pool mask (decode kits, the app) | `patches/llama.cpp-c1-olmoe/0010-c2-pool.patch:100-110` (`lab/llama.cpp-c3r84/ggml/src/ggml-cpu/ggml-cpu.c:6270-6280`) | sets `err = 1` and goes on with the old affinity; retried at the next graph start because `aff != want` still holds. Counted in `c2-pool` (`e<n>`, `:124`, `:156`) only when `GGML_C2_IO=1`. No log otherwise, no fallback mask, no check that the thread is on its cpu |
| pin guard | `patches/llama.cpp-c3/0004-pin-guard.patch:39,50-51` | re-pins in two steps and spins up to `VOLLIE_PIN_GUARD` µs; return values ignored. **Not in any decode kit** (the R81 report says "c3 0004 not applied") |
| ggml threadpool cpumask (stock) | `ggml-cpu.c:4449-4458`, called at `:7024-7025`, `:7735-7736`; `strict_cpu` only chooses masks (`:7132`) | prints `warn: failed to set affinity mask` and returns false; no caller reads it. Unused by the app (no attached threadpool) |
| probe | `src/llama-vollie-probe.cpp:121` (0001), `Aff` / `pin_cpus` in 0003 | one call; R85's block D prints `pinned=`, earlier blocks only `cpu_ok` afterwards |

So a failure is noticed only as a counter in a research line, and never acted on beyond the next graph's retry.

### 1.6 Causes, what an app can read, what the runtime can do

| cause | source | fits the data | readable by the app |
|---|---|---|---|
| **core control isolates idle big cores** (`eval_need`: busy thresholds 60 / 30, clamp to `min_cpus`..`max_cpus`; isolation waits `offline_delay_ms`, un-isolation does not) | *published*: msm `core_ctl.c` [1]; values *device* | yes: 199 of 209 A78 refusals | `cpu{0,4,7}/core_ctl/global_state` is mode 0444 [1] and the kit reads it today |
| **affinity to isolated cpus only is refused** | *published*: downstream msm commit "sched/core: Prevent (user) space tasks from affining to isolated cpus" [2] (seen in the search summary; the page itself returned HTTP 429, and it is a 4.14 tree, not this phone's 5.4) | yes: single-cpu masks fail, `0xf0` never does | `errno` of the call (EINVAL expected; the kits do not record it) |
| cpuset change (top-app to foreground or restricted) | standard `sched_setaffinity` EINVAL [3] | no: `cpuset:/top-app` in every `workers_after` sample; the probes do not record it | `/proc/self/cpuset`, `Cpus_allowed_list` in `/proc/thread-self/status` |
| thermal isolation or hotplug (Samsung or Qualcomm thermal service) | none found for this phone | not seen: `online 0-7` always, and isolation appears at rest in cool runs | `cpu*/online`, `global_state` |

One read separates them: `global_state` "Isolated: 1" for the refused cpu means core control (or a thermal client of the same
kernel call); `Cpus_allowed_list` without the cpu means a cpuset; `online` 0 means hotplug.

Runtime changes, all placement only (bit-identical by rule 4, off unless switched on), none touching the phone:

| # | change | where | why |
|---|---|---|---|
| P1 | **Fall back, then retry.** When the single-cpu call fails, set the class mask at once (the union of the mask list, `0xf0`), count it, and retry at the next graph start as now | `ggml_c2_thr_begin` | removes the dependence on what the caller's thread happened to inherit (in the app it is 4 to 7; in the probe it was 0 to 3) |
| P2 | **Hold, verify, void** in the probe: `pin_hold(cpu)` sets the class mask, works for up to 300 ms, retries the single cpu every millisecond, checks `sched_getcpu()`, prints `pin=ok`, `late:<ms>` or `fail` with `errno`, and voids the cell on `fail` | `llama-vollie-probe.cpp` | R85's "the next kit must refuse, or re-place and say so"; ends void cells |
| P3 | **Let a waiting thread move:** test set masks against single-cpu masks. Needs no code: `VOLLIE_CPUMASK=0xf0`, or `0xf0,0x20,0x40,0x80` (only the caller floats) | kit env | campaign 2's form has a tenth of the wait share; the cost may be two workers on one cpu |
| P4 | **Say who took the core:** per token, each worker's run-queue wait and cpu in the `cpu-prof` line; at run end, cpu time per app thread | runtime line, kit | turns the guess in 1.4 into a finding; if it is the app's own threads, the fix is their mask and nice value in the app |
| P5 | thread count from the allowed big cores | not proposed | core control returns the core within one graph, so a smaller count would lose more than it saves |

### 1.7 Expected value (*estimated*)

Wait 1.83 (median) to 3.59 (mean) ms per token, returned at 1.0 to 2.07 ms per ms: 1.8 to 7.4 ms of 160 to 215 ms, so 1 to 4 %.

| | R81 base median (*device*) | if the wait went, low / centre (2 %) / high |
|---|---|---|
| Yi | 5.92 | 5.98 / 6.04 / 6.16 |
| Llama-2 | 5.13 | 5.18 / 5.23 / 5.34 |
| DeepSeek | 5.11 | 5.16 / 5.21 / 5.31 |

At 12 tok/s (83 ms per token) the same share is +0.12 to +0.5 tok/s; if the wait is per token and not per second it would be
more (1.8 to 7.4 ms of 83 ms), but campaign 2's 40 ms tokens show almost none, so I do not carry that. A floor of zero is
possible: if kernel threads must run on those cpus, set masks only move the wait. The refused pins themselves are worth nothing
in the decode metric. Their value is in the probes: three rounds with void or mislabelled cells (R72, R77, R85).

## 2. Joins without F

### 2.1 Device inputs

| quantity | value (p50) | source |
|---|---|---|
| dispatch overhead per isolated round trip | 452 µs | R74 `x3 rt` |
| launch + flush into a GPU idle under 0.25 ms / over 0.5 ms | 34.3 / 206.1 µs | R76 `x4sg` |
| enqueue to GPU start, lane running | 121.4 µs | R76 `x4sg` `e2s_us` |
| GPU idle gap between two launched kernels | 148.0 µs | R76 `x4sg` `dgap_us` |
| start of a kernel queued behind a running one | 1.0 µs after it (max 2.0) | R75 `x4 tlsum batch8`, cpu 4 |
| activation write | 13.3 µs | R75 `x4 handoff mode=write` |
| flag seen across CPU and GPU with SVM atomics, one work item | 0.9 µs | R75 `x4 pk svm_c11` |
| plain host-pointer or SVM write seen by a **running** kernel | never (0 of 200) | R75 `x4 pk hostptr`, `svm` |

Reading: the cost of a launched join is mostly **latency to start** (121 µs with the GPU idle) and the serial launch, not GPU
work. A kernel that is already queued starts at once.

### 2.2 Arrangements (*estimated*; `bonnie-joins28-out.txt`)

s = the GPU's share of the joint rate: 0.34 (R84 A2, *device*) to 0.50.

| | what | µs per join, s 0.34 / 0.50 | needs |
|---|---|---|---|
| A0 | R76's form as memo-19 prices it: launch and flush serial, GPU late, slack | 135 / 153 warm; 307 / 325 cold | built (kit r37) |
| A1 | same kernels; the lead launches while the other three threads already work; the split sized so the CPU ends last | 72 / 96 warm; 115 / 139 cold | scheduling in the lane only |
| A2 | **padded chain**: at the start of group n the lead also enqueues a pad kernel and kernel n+1 behind kernel n. The pad lasts as long as the CPU needs between groups plus a margin; kernel n+1 copies a sequence number from its input at its start; on a mismatch the CPU launches it again (A1's cost) | 34 / 39 (margin 30 µs, 1 % misses); 58 / 68 (60 µs, 10 %) | a pad kernel, the check, one device cell |
| F | persistent kernel, as modelled | 4.7 (+0.3 ms per token) | has never completed on the phone |

Per token at 4 joins per layer, ms above F, Yi / Llama-2 / DeepSeek, and the measured-kg Z5 (12.99 / 10.32 / 10.17 with F,
*estimated*, STATUS 2026-12-22) with only the join term swapped:

| arrangement | s 0.34 | s 0.50 | tok/s, s 0.34 |
|---|---|---|---|
| A0, `o` cold | 21.9 / 21.9 / 20.5 | 24.2 / 24.2 / 22.7 | 10.11 / 8.42 / 8.41 |
| A0 all warm | 16.4 / 16.4 / 15.4 | 18.7 / 18.7 / 17.5 | 10.71 / 8.82 / 8.79 |
| A1 all warm | 8.3 / 8.3 / 7.8 | 11.4 / 11.4 / 10.6 | 11.72 / 9.50 / 9.42 |
| A2, margin 30 µs, 1 % | 3.5 / 3.5 / 3.3 | 4.2 / 4.2 / 3.9 | 12.42 / 9.96 / 9.84 |
| A2, margin 60 µs, 10 % | 6.6 / 6.6 / 6.2 | 7.9 / 7.9 / 7.4 | 11.96 / 9.66 / 9.57 |

Per layer at s 0.34: A0 541 µs (713 with `o` cold), A1 289, A2 138, F 28. With 3 or 2 joins per layer every row scales by the
count (table in the output), but fewer joins need a column kernel on the GPU, which R84 A killed at kg 3.16.

**Caveat on size.** This is flat arithmetic: every join charged in full. Memo-25's full model, which re-sizes the split and drops
the GPU from small groups, prices "without F, `o` warm" at 6.2 / 9.5 / 5.8 ms, 0.4 to 0.6 of my A0 row. Read my rows as the high
side and that ratio as the low side: A2 then costs about 1.5 to 4 ms per token above F. Stack pricing is lane A's.

**Why A2 is not F.** No kernel waits, none outlives one group, and no flag crosses work-groups, so the three things 0034 was
written to diagnose cannot occur. What is new and untested: a queued kernel must see a write made after its enqueue (plain
memory should allow it, since the read happens at kernel start; R75's "never" is about a kernel already running), and the
pad's timing against a CPU whose threads may be waiting (section 1.4). A miss costs time, not correctness, if the check holds.

### 2.3 F: a diagnostic run, or close it?

- F is worth 6 to 10 ms per token against the launched lane in memo-25's model, and about 16 to 19 in flat arithmetic.
- It has failed to complete four times (R83, R84, two R85 reruns). 0034 targets no known fault; Tom puts P(file says where it
  stopped) at 0.9 and P(scored J_F) at 0.3.
- Since R84, Z5 with F is 12.99 / 10.32 / 10.17 (*estimated*): F is no longer what stands between the stack and 12 on Llama-2
  and DeepSeek. The strip kernel is.

Recommendation: **no device round for 0034 alone.** Put its block last in the next kit that goes to the phone for another reason
(about 40 s, in a child process, declared diagnostic). Price stacks without F from now on (A1 as built, A2 as the candidate).
Reopen F if lane B delivers a strip kernel that brings a stack within about 10 ms of 12 on all three subjects, or if 0034's lines
show a one-line cause. If A2's cell passes, F's remaining value is 1.5 to 4 ms per token and it can be closed.

## 3. Test list (for Tom) and try list

| # | where | what | pass | kill |
|---|---|---|---|---|
| T-C1 | host | P2 `pin_hold` in the probe behind a knob; an injected refusal for cpu 4 | knob unset: every deterministic line of blocks A to D equal to kit r51's; injected refusal prints `late` or `fail` and a `fail` cell prints `void=placement` | any line differs with the knob unset |
| T-C2 | host | P1 fallback mask and P4's per-token wait fields | per-chunk perplexity identical at `-ub 1`, `-ub 32`, `-b 512` on two subjects, knob on and off | any chunk differs |
| T-C3 | device, rider on the next decode round, env only | ABBA: `0x10,0x20,0x40,0x80` against `0xf0` against `0xf0,0x20,0x40,0x80`, three subjects | worst-thread wait median ≤ 0.6 ms per token and tok/s ≥ +1.0 % on at least two subjects | tok/s under +0.5 % on all three, or more than 2 % of graph starts with two workers on one cpu |
| T-C4 | device, same rider | P4: name the thread on cpu 4 | at least half of the caller's wait matched by cpu time of named app threads: fix their mask and nice in the app | no app thread accounts for it: system threads, no lever beyond T-C3 |
| T-J1 | host | A2's logic in the lane shim: sequence check and relaunch with injected misses at 0, 10 and 100 % | output identical to the launched form in all three | any difference |
| T-J2 | device cell, no model, rides with any GPU kit | chain [gemv][pad][gemv], input written after the first kernel's end, four CPU threads working; margins 0, 30, 60, 100 µs | misses ≤ 1 % at a margin ≤ 60 µs and start after the pad ≤ 5 µs | misses > 5 % at 100 µs, or the queued kernel does not see the late write |
| T-F | device, rider, last block | 0034's B3 block as diagnostic | not scored | none |

Try list: (1) A1 in the lane's scheduler when a lane is built (no kernel work); (2) record `errno` and `global_state` beside
every pin from now on; (3) drop `/sys/devices/system/cpu/isolated` from the kits' evidence, it does not show core control.

## 4. Next questions, ranked

1. Is the caller's wait the app's own Dart threads (T-C4)? It decides whether the fix is a mask form or an app change.
2. Does a queued Adreno kernel see a late write (T-J2)? It decides whether A2 exists.
3. Why is cpu 7 refused when its sample shows it not isolated? `errno` and a `global_state` read at the failing call answer it.
4. Does core control isolate a big core inside a lane decode when the CPU threads wait on the GPU for more than 100 ms?

## Sources

1. msm `kernel/sched/core_ctl.c` (Android common msm tree): https://android.googlesource.com/kernel/msm/+/refs/tags/android-t-beta-1_r0.1/kernel/sched/core_ctl.c
2. Downstream msm commit "sched/core: Prevent (user) space tasks from affining to isolated cpus": https://gitlab.e.foundation/e/devices/android_kernel_xiaomi_nabu/-/commit/b9fbf75bb5f170444c29702837fa407f24b09a8d ; a like change in `__set_cpus_allowed_ptr`: https://gitlab.e.foundation/e/devices/android_kernel_sony_msm8998/-/commit/496c2d7a0fe6beac03ccc293c56fa9ad563a49d8
3. `sched_setaffinity(2)`: https://man7.org/linux/man-pages/man2/sched_getaffinity.2.html
