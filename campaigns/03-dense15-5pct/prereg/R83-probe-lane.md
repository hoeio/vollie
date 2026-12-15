# Pre-registration R83: model-free lane probe (strip kernel, E6 strip-scales kernel, F, start state; c3 probe kit r46)

> **Status (2026-12-15).** Owner accepted the draft with four decisions (2026-12-15, "좋습니다. 권고대로 하죠"; §9). The
> decisions are folded in below, written before any build result of kit r46 exists. Artifact hashes in §0 and §8 are
> filled in (2026-12-15, lead, from Tom's `tom-kit-r46.md`, checked with `shasum`), and the commit that carries the hashes is the one the owner tags
> `prereg-R83`. After that commit the file is not edited; changes go into `R83-amendment-1.md`.
>
> *Note 2026-12-15 (clyde): changes from the draft committed in 9b856a6, each required by an owner decision of
> 2026-12-15.* File renamed from `R83-probe-lane-draft.md` (the draft named `R83-probe-lane-device.md` as the final
> path; the final path is `R83-probe-lane.md`). Header, title and the hash note: draft status ended. Decision 1: §9 Q1
> answered; the intro line asking for confirmation is answered. Decision 2: E6 kernel added to §0, §2 A, §4, §5 A-E6,
> the duration line, §7 and §8; `clyde_r83_z5.py` gains the E6 lines (its earlier output lines are unchanged).
> Decision 3: §5 B build gate confirmed; a parallel host gate for the E6 kernel. Decision 4: §1, §2 memory line and §8
> step 3 (other apps closed). The Agent-models line on the script ("uncommitted") is updated. No band, pass or kill line
> of the draft is changed.

- **Date / author:** 2026-12-15, clyde (lead).
- **R-number: R83.** R81 is the last device round (2026-12-08). R82 is the name the owner's 2026-12-08 decision gives
  to "H1 + KV1 without K1". That round is paused, not dropped (STATUS 2026-12-08; it was stopped again the same day
  with the goal decision). It has no pre-registration and no run. Reusing its number would give one name two meanings
  in the R-log. The precedent is R73, which was held for the first real decode while the GPU probes took R74 and R75.
  So this probe is R83, and R82 stays reserved.
- **Why this round exists (exception to the device hold).** Device rounds are held until a real breakthrough (owner,
  2026-11-22); that rule is unchanged. Owner, 2026-12-10, STATUS item 2: after the host tests, the lead proposes
  **one minimal model-free probe** as an exception, with a pre-registration. It holds only the cells that no host test
  can settle and that every remaining stack depends on. Item 2 named D2 and ED1 because they were the width-2 base's
  cells. On 2026-12-14 the owner allowed the width-1 base for B16 (memo-23 decision 1). Under that base D2 (a second
  GPU column) is not needed, and memo-23 §8 item 4 proposes D6 in D2's place. The owner should confirm this
  substitution (§9, Q1). *Owner, 2026-12-15: confirmed; D6 replaces D2 and ED1 is left out (§9).*
- **Agent models** (full IDs):
  - lead (clyde): `claude-opus-5-5`. This draft, and the scoring script
    `reports/memo-24-work/clyde_r83_z5.py` (committed with this file; it loads `bonnie_price24.py` unchanged).
  - bonnie: `claude-fable-5-2`. memo-23 `bonnie.md` (D6 to D8, kg centre, B16 prices) and memo-24 `bonnie.md` (PD,
    Z5, D9, the token-1 term).
  - ebony: `claude-fable-5-2`. memo-24 `ebony.md` (the kg doubt: "steps, not slopes" on the Adreno 660) and `ebony-hr.md`.
  - tom: `claude-opus-5-5`. T32 (`memo-23-work/tom-t30-t32.md`), the desk tests (`memo-24-work/tom-desk24.md`), T42.
    Kit r46 is still to be built.
  - annie: `claude-sonnet-5-5`. Books.
- **Subjects:** none is loaded. Yi-1.5-6B-Chat, Llama-2-7b-chat and DeepSeek-LLM-7B-chat enter only as matrix shapes
  and buffer sizes. Triples are Yi / Llama-2 / DeepSeek.
- **Labels:** every prediction is *estimated* or judgement until the result says *device*. No number from R83 is a token
  rate.

> *Note 2026-12-15 (lead), before upload and before any device data: kit r46 built (`reports/memo-24-work/tom-kit-r46.md`). Host gates: identity with the knob unset (per-chunk perplexity equal to r45 at `-b 512`, `-ub 32`, `-ub 1`, Llama-2, 10 chunks); E6 against the plain strip kernel 0 differing elements in 12 of 12 cases; B persistent form against launched 0 differing in 10 of 10, so the A + C fallback is not used. Changes made now, each reported by Tom and decided by the lead before any phone run:*
> 1. *Correctness rule (§5 A and A-E6): fp16 rounding alone puts correct kernels at 6.8e-4 to 9.3e-4 of the output RMS against the float64 reference (*host*), too close to the 1e-3 line. A kernel is now faulty (cells void, not killed) if its largest error against a **half-rounded** reference (`max_err_hw_rms`) is above 1e-4 of the output RMS (correct kernels: 2.3e-6 to 4.7e-6, *host*). The float64 figure is still reported.*
> 2. *A2 (bus sum) runs plain K1, B16's CPU kernel, not `k1p` as §2 named; K1 is the kernel every Z5 row assumes.*
> 3. *Block C's load phase ends after 188 passes (the prefill length used in Z5), not at a fixed 12.9 s; the clock window is still read at 12.9 to 16.0 s after the load starts.*
> 4. *The report file is `vollie-c3probe-r46-<time>.json` (§8 step 5); the build record is `tom-kit-r46.md` (§0).*
> *No prediction band, pass line or kill line changed. The SVM-flag and CPU-joiner path of B and the fp16 path first run on the phone.*

## 0. Build under test (hashes filled in by Tom after the build, before the upload)

| item | value |
|---|---|
| APK | `vollie-c3-probe-r46.apk`, versionCode 46, same package and debug certificate as r45, sha256 `edd5ca5692e2194781dae222bc33fe0523120a489b447306ae783ac08340d0b8` |
| runtime | kit r45's c3 runtime (patches 0001 to 0022 as shipped in r45) plus a new `patches/llama.cpp-c3/0027-r46-lane-probe.patch`, sha256 `abe4bf9d26201a7a67455a6ebf9fe2de3862ade20bfd8daa03e84b828fa79dd2`, knob `VOLLIE_C3_R46_PROBE` (off when unset) |
| app | r45's `patches/app-c3/` plus the r46 page entry (`patches/app-c3/0016-kit-r46-r83.patch`), sha256 `73aa012f555d79ed305df68e2286a1d6893af366f77409ae1bdb3c0996dd18b5` |
| kernels | strip kernel `memo-23-work/tom_t32_strip.cl` (fp16 path, not `HOST_SHIM`), sha256 `4f83a0a913c7bc2f9e21dc5a5fb223aa4d5c8135b75bdb962bcd631f0d717b9c`. Row kernel: upstream `gemv_noshuffle_q4_0_f32.cl` at `620d2225c` (sha256 `636126fd…`, as embedded in kits). Persistent strip kernel (cell B, `memo-24-work/tom_r46_pers.cl`), sha256 `8bd8b1b12138cc9fae0b301836b8d10d6d4f652c871e8f90f1081e76e367f6ba`. E6 strip-scales kernel (cell A-E6: T32's strip layout with each 32-column strip's fp16 scale replaced by E6's 11-bit index into a per-tensor fp16 table; `memo-24-work/tom_r46_e6.cl`), sha256 `b356af4c8b43349d211edd95966d9007c540d221646a1e12a70015806afa6663` |
| parser | `tools/c3_probe_parse.py` with a new `r46report`; `--selftest` prints `selftest r46 ok` (*host*) |
| record | `lab/dist-c3/BUILD-r46.txt`, `SHA256SUMS`, Tom's `tom-kit-r46.md` |
| scoring | `reports/memo-24-work/clyde_r83_z5.py` (committed with this file) |

Patch 0027 is used, not 0023 to 0026: those numbers are taken by host patches (B7 emulation, attention skip, E6 index,
G2 re-encode).

## 1. Device and state

- The owner's Galaxy Z Flip 3. Power saving **off** and charger **out**, both recorded. The deep-sleeping list label is
  chosen in the app and recorded.
- **True cool start:** at least 30 min rest with the screen off and the phone not in use, and no other probe before
  this one.
- The r16 gate (cap 180 s) runs before block A, before block B and before each of the ten runs of block C.
- No model is loaded. Kit r46 is installed over kit r45 (46 > 45, same certificate).
- At least 3 GB of free internal storage, for block C's 2.2 GB scratch file. The file is deleted at the end.
- **All other apps closed** before the run (recent-apps list cleared), because block C peaks at about 3.9 GB (owner,
  2026-12-15, decision 4).
- GPU and CPU clocks are **recorded, not set**. Nothing on the phone is changed (COMMON_RULES 5). Every line carries
  the clocks of each policy, the GPU's current and maximum frequency, and `thermal_pwrlevel`.
- **Starts from campaign 2 and earlier c3 probes:** kit r45's protocol, R75/R76's per-block save and launcher tails,
  and R69's scratch-file method.

## 2. What is measured (run order A, B, C; the report is saved after every block and after every run of C)

| block | content |
|---|---|
| **A: D6, strip kernel against row kernel on the Adreno 660** | Shapes 11008 × 4096 and 4096 × 11008, Q4_0 blocks from a fixed seed (random nibbles, fp16 scales from N(0,1); cost does not depend on the values). Inputs are N(0,1) from seeds 1 to 3, and the kept set is TEAL's rule (\|x\| at or above the (1 − keep) quantile). Kernels: the row kernel, and the strip kernel at keep 1.0 and 0.6 (T32's layout: one uint per column and 8 rows, scales per 32-column strip). 20 copies of each matrix are cycled, so reads come from DRAM. Each cell has 20 warm-up launches and 200 timed launches, timed by OpenCL profiling events and by wall clock. **A2:** the strip kernel at keep 0.6 runs beside four CPU threads on cpus 4 to 7, each running the K1 strip kernel (`tools/c3_k1v_bench.c` variant `k1p`, keep 0.6) on a 1 GB anonymous arena for 10 s. Recorded: GB/s of touched bytes for each engine and their sum. Numerics: the number of elements where strip at keep 1.0 differs from row, and the largest error of each kernel against a CPU float64 reference (in units of output RMS). **A-E6 (added 2026-12-15):** the E6 strip-scales kernel at keep 1.0 and 0.6, same shapes, seeds, copies, warm-up and timed launches, GPU alone; the 11-bit indices and the table come from the same fixed-seed scales (at most 2,048 distinct per tensor). Recorded: its time, k6 (§4), and the number of elements where it differs from the plain strip kernel at the same keep |
| **B: F, persistent strip kernel** | One launch runs 32 groups: the two shapes alternate, keep 0.6, i.e. 8 layers × 4 groups. Work-groups claim tiles through an atomic counter. At each group boundary the GPU raises an SVM done-counter. A CPU thread on cpu 7 spins on it, then sets the go flag, which stands in for the CPU half of a join. The same 32 groups are also run as 32 ordinary launches, the host waiting on each (R76's join form). A no-wait persistent variant (flags pre-set) gives the compute time. Ten repeats. A watchdog sets an abort flag after 2 s, which voids the block (lesson of R75's x4f hang) |
| **C: start state (token-1 proxy and clock), 10 runs ABBA (W, P, P, W, …)** | Lane-shaped memory first: 1.5 GB of GPU buffers (R75 x4r's size) and a 2.2 GB scratch file, mapped `map=r`, which stands in for the CPU strip shard as a file-backed sidecar. Together they are about Llama-2's 3.75 GB want (R81, *device*). A 110 MB anonymous "KV" buffer is added, sized to Llama-2's f16 keys and values for 220 positions (512 KB per position). **Load phase, 12.9 s** (PD's Llama-2 prefill on the lane, memo-24 §2.1, *estimated*): lane-shaped passes, i.e. the strip kernel over a GPU-buffer slice beside four CPU threads on a file slice, sized to 60 to 80 ms per pass. Pass p writes KV slice p. **Arm W** never re-reads earlier slices (today's batched form). **Arm P** reads every slice written so far in every pass (PD: attention reads every layer's keys and values each pass). **Decode window:** 32 more passes, each reading the whole KV buffer. Recorded: ms and major and minor faults per pass, plus `clk_1hz`, the policy caps and GPU frequency at 1 Hz from the start of the load phase |

Duration (*estimated*): A about 3 min with A-E6, B about 1 min, C ten runs of about 16 s each plus up to ten gates of 3 min. Total
from about 10 min to about 40 min.

Memory peak (*estimated*): about 3.9 GB in C, which is the R75 x4r class, where a low-memory kill was expected. C is
last and saves after every run, so a kill loses at most one run. *Owner, 2026-12-15: accepted as written; other apps
are closed before the run (§1, §8).*

## 3. Budget and hold rule

- **Budget:** no numerics change and no model run, so nothing is spent from the +5 % budget (PPL ≤ stock served × 1.05
  at `-b 512` and `-ub 1`; ceiling F16 × 1.20). The strip kernel's rounding differs from the row kernel's at keep 0.6
  (lane numerics, already declared; T30/T42 measured the rule on the host). A's numerics lines only check that the
  kernel is correct.
- **Identity of the runtime:** with `VOLLIE_C3_R46_PROBE` unset, r46's runtime gives per-chunk perplexity identical to
  r45's at `-ub 1`, `-ub 32` and `-b 512` (*host*, Llama-2, 10 chunks; R69's form). The probe runs outside any graph.
- **Hold rule:** unchanged. R83 is the one exception allowed by STATUS 2026-12-10 item 2. It does not open a model
  round. D9 (the first lane decode with a model), D7, D8 and D10 are not in it.

## 4. Predictions (*estimated* or judgement; source on each line)

| quantity | prediction | source |
|---|---|---|
| A: row kernel GB/s, GPU alone | 24 (20 to 27) | general kernel 24.13 GB/s, *device* (R75-result, x4c) |
| **A: kg at keep 0.6** = (t_strip ÷ t_row) ÷ 0.6, median over both shapes and three seeds | **1.15, 80 % band 1.05 to 1.8**; P(≤ 1.30) 0.55, P(> 2.0) 0.10 | centre: Bonnie memo-23 §3.3 (published Apple GPUs 1.10 to 1.12). Host count 1.056 to 1.064 (T32, *host* clang IR). The floor is 1.074 if the kernel is purely bus-bound (touched bytes 0.6445 ÷ 0.6). Upper tail and the P values: lead's judgement (Ebony's step doubt; the strip kernel has 4 times fewer work items; buffer loads instead of image loads) |
| A: kg at keep 1.0 | 1.05 (0.98 to 1.4) | T32 count 1.056 to 1.058 (*host*); band: lead |
| A2: bus sum in touched bytes | 43 (38 to 46) GB/s | R76 through kernels 41.3 to 45.2 GB/s (*device*); 46.5 to 47.4 raw (*device*, R69/R74/R76) |
| **A-E6: k6** = (t_E6 ÷ t_strip at keep 0.6) ÷ 0.9461, median over both shapes and three seeds (0.9461 = touched bytes with the 11-bit index ÷ with fp16 scales at keep 0.6; k6 is time per touched byte against the plain strip kernel) | **1.03, 80 % band 0.97 to 1.20**; P(≤ 1.05) 0.5, P(> 1.10) 0.25 | P(pass) 0.5: Bonnie memo-23 B17. Centre and tails: lead's judgement (a bus-bound kernel gives 1.0; the cost is the table load inside the strip loop) |
| A-E6: elements, E6 kernel against plain strip kernel at the same keep | 0 differing, P 0.8 | the index is exact (each scale maps to its own table entry, memo-20, *host*); the same accumulation order. Lead's judgement |
| A: elements, strip at 1.0 against row | 0 differing, P 0.5 | same summation order (T32, *host*); the phone builds with `-cl-mad-enable` and native `half`, so this is open |
| **B: join J_F** (per boundary: persistent total minus no-wait compute, ÷ 31) | **6 µs (4 to 30)**; P(≤ 10 µs) 0.4 | R75 V10 (*device*): flag 0.9 µs and counter visible after 3.75 µs. The model assumes 4.7 µs (memo-19 `F`) |
| **B: rate r_F** = launched strip time ÷ no-wait persistent time per group | **0.95 (0.1 to 1.05)**; P(≥ 0.90) 0.35 | P(fast F) 0.25 (memo-20 table). R75's persistent simple gemv ran at 0.076 of the general kernel (*device*); that is the low tail |
| B: block completes without the watchdog | P 0.75 | lead (x4f hang history) |
| **C: token-1 excess, arm P** (pass 1 of the decode window minus the median of passes 2 to 32) | **≤ 50 ms in the median, P 0.6** | Bonnie memo-24 §2.1: P(excess at most a quarter of the CPU path's, with PD) 0.6 |
| C: token-1 excess, arm W | 120 ms (0 to 400); major faults at token 1 above 5,000 in the median, P 0.5 | R81 base (*device*): Llama-2 124 to 176 ms over the median, with 17,192 to 20,162 major faults (zram swap-ins of the prefill's KV). The proxy is shorter (12.9 s against 28.2 s), so this is the lead's judgement |
| **C: clock in the decode window** (12.9 to 16.0 s after the load starts) | no big-core step below 2,150 in ≥ 8 of 10 runs, P 0.6 | R76 heat pass (*device*, one session): 2,150 at 14.0 s, 1,785 at 24.0 s, 1,420 at 34.0 s. memo-19 N2: P 0.5 for "no 1,555 step" |

## 5. Decision rules (scored as written)

The Z5 reference is C2 + KS + PD + E6 strips at the measured shares 42 / 35 / 38 % skipped, at 2,150 MHz:
**16.22 / 12.26 / 12.50 tok/s** (*estimated*; `clyde_r83_z5.py`, which reproduces memo-24's 12.26 row; DeepSeek
12.50 replaces the lead's interpolated "about 12.5"). It assumes kg 1.15, kc 1.6, F with 4.7 µs joins, and a token-1
excess of 0. Each rule below names what its outcome does to Z5. Every effect is *estimated*, with one cell moved and the
others held at the reference.

### A. D6: kg

- **Pass: kg ≤ 1.30 at keep 0.6 and A2 sum ≥ 38 GB/s.** Z5 ≥ 16.05 / 12.14 / 12.39. B16's GPU side stands as priced,
  and S1 (scale late, T39) stays insurance only.
- **Kill: kg > 2.0 at keep 0.6, or A2 sum < 38 GB/s** (memo-23 D6 lines). At kg 2.0, Z5 is 14.85 / 11.31 / 11.62:
  under 12 on Llama-2 and DeepSeek. The GPU strip kernel as written is closed. B16 continues only if S1's form is
  built and passes a new device cell. Without that, B16 is reported as a below-goal stack at the measured kg.
- **In between (1.30 < kg ≤ 2.0): open.** Z5 is re-priced at the measured kg. **Line for 12:** at kg above 1.40,
  Llama-2's Z5 falls under 12 (at 1.5: 15.69 / 11.88 / 12.13); DeepSeek's falls under 12 above 1.63. That is reported
  with the number. S1 (T39 on the host first) becomes the next build.
- **Correctness:** if a kernel's largest error against the float64 reference is above 1e-3 of the output RMS, that
  kernel is faulty and its cells are **void, not killed**.
- The number of differing elements at keep 1.0 is reported. It is not a pass line.

### A-E6. E6 strip-scales kernel (ED2, memo-23 B17; added 2026-12-15, owner decision 2)

Z5 assumes E6's strip scales on both engines at the plain strip kernel's kg (1.15). In `clyde_r83_z5.py` the E6 kernel
enters as kg = 1.15 × k6 with E6's index kept. Without E6 strip scales, Z5 is **15.55 / 11.88 / 12.13** (*estimated*).

- **Pass: k6 ≤ 1.05** (B17's line). Z5 at k6 1.05 is 16.22 / 12.26 / 12.50, i.e. Z5 unchanged (*estimated*). E6's
  scales on the GPU stand as priced.
- **Kill: k6 > 1.10** (B17's line). At k6 1.10 Z5 is 16.15 / 12.21 / 12.45 (*estimated*): still above 12, so the kill
  closes the E6 kernel as written, not the goal line. Z5 is then re-priced at the measured k6 with
  `clyde_r83_z5.py`. **Line for 12:** Llama-2's Z5 falls under 12 above k6 1.216 (Z5 at 1.20: 15.92 / 12.04 / 12.28),
  DeepSeek's above 1.415. If the E6 kernel is dropped and E6's scales go with it, Z5 is the no-E6 row above, under
  12 on Llama-2. (The script cannot price E6 on the CPU alone; that row is the bound, stated now.)
- **In between (1.05 < k6 ≤ 1.10): open.** Re-priced at the measured k6.
- **k6 is scored against the plain strip kernel of the same run.** If cell A's strip kernel is void, A-E6 is void too.
- **Correctness:** the 1e-3 RMS rule of block A applies; a faulty E6 kernel is **void, not killed**. The differing
  element count against the plain strip kernel is reported, not a pass line.
- **Build gate (before the kit freezes):** the E6 kernel must give 0 differing elements against the plain strip
  kernel on the host (Apple OpenCL, or PoCL). If it does not, A-E6 is removed in `R83-amendment-1.md` before the APK is
  uploaded.

### B. F: persistent strip kernel

- **Pass: J_F ≤ 10 µs and r_F ≥ 0.90.** Z5 ≥ 15.94 / 12.09 / 12.34. F is buildable at the rate the stacks assume, and
  it becomes the first runtime build of the lane.
- **Kill: J_F > 18 µs or r_F < 0.80.** At 20 µs Z5 is 15.70 / **11.96** / 12.21; at r_F 0.80 it is 15.82 / **11.97** /
  12.23; at 50 µs it is 14.79 / 11.42 / 11.68. Every Z5 row needs F (memo-24: without F, C1 + E6 + KS is at most
  14.36 / 11.39 / 11.36 at Llama-2 40 %). So a kill here means **no priced stack reaches 12 on Llama-2**, and that is
  stated with the numbers. The best remaining result is below goal.
- **In between: open.** Z5 is re-priced at the measured J_F and r_F.
- **Watchdog fired, or a hang:** block B is void. F stays unmeasured, P 0.25 (memo-20) is unchanged, and the hang is
  reported.
- **Build gate (before the kit freezes, not after):** the persistent kernel must give 0 differing elements against
  the launched strip kernel on the host (Apple OpenCL, or PoCL if Docker answers). If it does not, block B is removed in
  `R83-amendment-1.md` **before** the APK is uploaded, and R83 runs A and C only. *Owner, 2026-12-15 (decision 3):
  confirmed; a round with A and C only is wanted in that case.*

### C. Start state: token-1 proxy and clock

- **Token-1 pass: arm P has a median excess ≤ 50 ms and median major faults at token 1 ≤ 1,000** (R81's non-stalled
  K1 runs had 25 to 994, *device*). The model's Llama-2 term is 6.7 ms per metric token, 214 ms on token 1. At ×0.27
  of that (58 ms), Llama-2's Z5 crosses 12, so 50 ms keeps Z5 at or above 16.0 / 12.0 / 12.2 in the PD form. The
  premise of PD's −3.35 ms holds on the proxy.
- **Token-1 kill: arm P has a median excess > 107 ms (× 0.5 of the model's term), or median major faults at token 1
  above 5,000.** Z5 at × 0.5 is 15.76 / **11.77 / 11.97**: under 12 on Llama-2 and DeepSeek. PD does not remove the
  excess on the lane proxy, and Z5 loses its PD term.
- **In between: open.** Priced at the measured value.
- **Arm W:** reported, not scored. If arm W also has a median excess ≤ 50 ms, the excess does not appear on the lane
  proxy, with or without PD. That is recorded as "PD not needed for the token-1 term (proxy)".
- **Clock pass: no step of the big-core cap (cpus 4 to 6) below 2,150 MHz anywhere in the decode window, in ≥ 8 of
  10 runs.** Z5 at 2,150 holds.
- **Clock kill: a cap at 1,555 or below at any second of the window, in ≥ 3 of 10 runs.** Z5 at 1,555 is 15.43 /
  **11.71 / 11.98**. The decode does not start in the state that Z5 is priced in.
- **A run at 1,785 in the window** counts toward neither line. Z5 at 1,785 is 15.89 / 12.02 / 12.28 (*estimated*),
  with a margin of 0.02 tok/s on Llama-2. The count is reported.
- **What C does not show (stated now):** it is a proxy for one mechanism, the KV written in the prefill being swapped
  out by token 1 under the lane's resident set. It is not the model's token 1 (graph build, sampling, app). The real
  test is D9 with a model, which the hold rule keeps out of this round.

### Void (kit)

- APK hash differs from §0: the whole round is void.
- Power saving on, or charger plugged: every block run in that state is void.
- Process killed during a block: that block, or that run of C, is void. Earlier saves stand.
- Gate timed out: the block or run that follows it is void for the clock rule only.
- Block B's watchdog fired: B is void.
- **Not voids:** cool start not met (reported), clocks below maximum, a low-memory kill in C after five or more runs
  (C is scored on the runs present, with that count stated).
- Misses are written as misses.

## 6. Claim rule

Not a goal claim. No model is loaded, and no R83 number is a token rate. Z5 re-prices are *estimated* from *device*
inputs.

## 7. What a result means (stated now)

- **All of A, B and C pass:** Z5 stays at about 16.2 / 12.1 to 12.3 / 12.3 to 12.5 (*estimated*). Llama-2's margin at
  2,150 is under 2 ms per metric token. Still unmeasured after R83: F built inside the runtime, KS, the PD knob
  (`VOLLIE_C3_PD`, proposed in T41), E6 strip scales inside the runtime's GPU kernel (*2026-12-15: R83 measures the
  E6 kernel's cost alone, cell A-E6, not inside the runtime*), the lane in the decode graph, the
  4.33 ms spread carried over from R81, and the token-1 excess with a model (D9). P(12 on all three in a claim round)
  goes from about 0.01 to 0.02 (memo-24, judgement) to perhaps 0.03 to 0.05 (lead's judgement). It is still not a
  forecast of 12.
- **Any kill:** stated with the number as "no priced stack reaches 12 on Llama-2 (and DeepSeek)". Owner decision 1(a)
  of 2026-12-10 stands: work continues toward a below-goal result per model, priced at the measured cells.
- The outcomes add up. If several cells land in their "open" bands, the joint price comes from `clyde_r83_z5.py` at
  the measured values, not from this table.

## 8. The run, for the owner

1. After the final file is pushed, create tag `prereg-R83` on its commit. Give the lead an HF write token for the
   `r46/` upload, or upload `lab/dist-c3/r46/` yourself (APK, `BUILD-r46.txt`, `SHA256SUMS`) to
   `HoeioUser/vollie-kits` as `r46/`.
2. Download `r46/vollie-c3-probe-r46.apk` and check its sha256: `shasum -a 256 vollie-c3-probe-r46.apk` must print
   `edd5ca5692e2194781dae222bc33fe0523120a489b447306ae783ac08340d0b8`. Install it over kit r45, without uninstalling (`adb install -r vollie-c3-probe-r46.apk`, or tap the file).
3. Phone state: charger out, power saving off, deep-sleeping label chosen, at least 30 min of rest with the screen off,
   no other probe before this one, at least 3 GB of free internal storage, and all other apps closed (recent-apps list
   cleared) just before starting.
4. Research kit page: **Run c3 probe r46 (R83: strip kernel, F, start state)**. Do not use the phone until it finishes
   (about 10 to 40 min).
5. Return the JSON (`vollie-c3probe-r46-<time>.json`) to `campaigns/03-dense15-5pct/reports/device/`.

## 9. Open questions for the owner (before Tom builds)

*Answered by the owner on 2026-12-15 ("좋습니다. 권고대로 하죠"): (1) D6 replaces D2, ED1 left out; (2) the E6
strip-scales kernel is added to block A (§5 A-E6); (3) if B fails its host gate, R83 runs A and C only, by amendment
before upload; (4) block C's about 3.9 GB peak is accepted, other apps closed before the run. The questions are kept
below as asked.*

1. **D6 in place of D2, and ED1 out.** Item 2 of 2026-12-10 named D2 and ED1 for the width-2 base. On the width-1 base
   (allowed 2026-12-14), D2 is not needed. ED1 (B7's start gap between queued kernels) only matters without F, and
   without F no Z5 row reaches 12. The lead proposes D6 + F + start state as written. Confirm, or add ED1 as a fourth
   small block. It uses the same kernels and needs no new memory.
2. **E6 strip scales on the GPU (memo-20's ED2, memo-23's B17).** Every Z5 row assumes them: without them Z5 is
   15.55 / **11.88** / 12.13 (*estimated*). ED2 became eligible once T12 passed and T14 was not killed. It would be a
   third kernel in block A, with lines pass ≤ 1.05 and kill > 1.10 × the plain strip kernel (memo-23 B17). It needs
   Tom to write the indexed-scale strip kernel and its host identity check first. Add it, or keep the probe to the
   three cells?
3. **Block B's build cost.** A persistent strip kernel with SVM flags is the largest piece of r46 and has the hang
   history of R75 x4f. The build gate in §5 B drops it before upload if host identity fails. Is a round with A and C
   only still wanted in that case?
4. **Block C's memory.** It holds about 3.9 GB, the class where a low-memory kill was expected in R75. Accept it as
   written (saved after every run), or shrink the GPU buffers to 1.0 GB at the cost of a less lane-like state?
