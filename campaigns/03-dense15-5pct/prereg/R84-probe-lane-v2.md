# Pre-registration R84: model-free lane probe, v2 (strip kernel fixed, attribution cells, F under a per-dispatch cap; c3 probe kit r48)

> **Status (2026-12-18).** Written by clyde on the owner's approval (2026-12-18, "좋습니다. 진행하십시오"), before kit r48 is
> built and before any R84 data exists. Artifact hashes in §0 and §8 were placeholders, filled by the lead on 2026-12-18 from Tom's
> build record. The commit that carries the hashes is the one the owner tags `prereg-R84`. After that commit this file is not
> edited; changes go into `R84-amendment-1.md`.

- **Date / author:** 2026-12-18, clyde (lead).
- **R-number: R84.** R82 stays reserved (H1 + KV1, paused). R83 (2026-12-16) voided blocks A, A-E6 and B on a strip-kernel
  defect (`reports/R83-result.md`); its block C passed and stands.
- **Why this round exists.** It reruns R83's void cells, the same exception to the device hold (owner, 2026-12-10, STATUS item 2;
  R83 was its first use), with the defect fixed (patch 0029, `reports/memo-25-work/tom-r83-strip-defect.md`). It opens no model
  round. D9, D7, D8 and D10 are not in it.
- **Agent models** (full IDs):
  - lead (clyde): `claude-opus-5-5`. This file and the scoring script `reports/memo-25-work/clyde_r84_z5.py` (new, loads
    `memo-24-work/bonnie_price24.py` unchanged; reproduces R83's reference 16.22 / 12.26 / 12.50 by assertion).
  - tom: `claude-opus-5-5`. Defect analysis and patch 0029 (`tom-r83-strip-defect.md`); kit r48 still to be built.
  - bonnie: `claude-fable-5-2`. memo-25 `bonnie.md` (Z5 at the measured shares; bus-sum 12-line).
  - ebony: `claude-fable-5-2`. memo-25 `ebony.md` (column-rule review). No new input to R84.
  - annie: `claude-sonnet-5-5`. Books.
- **Subjects:** none is loaded. Yi-1.5-6B-Chat, Llama-2-7b-chat and DeepSeek-LLM-7B-chat enter only as matrix shapes. Triples are
  Yi / Llama-2 / DeepSeek.
- **Labels:** every prediction is *estimated* or judgement until the result says *device*. No R84 number is a token rate.

## 0. Build under test (placeholders filled by the lead after Tom's build, before the upload)

| item | value |
|---|---|
| APK | `vollie-c3-probe-r48.apk`, versionCode 48, same package and debug certificate as r47, sha256 `41c04b486541f40349b3df730a3dfe30f32b9e6c0da3ea54dfb556a799b7117a` |
| native libraries | kit r47's (= kit r46's) c3 runtime plus `patches/llama.cpp-c3/0029-r84-strip-fix.patch`, sha256 `a6a3b452370bb00235aad879d9688273dfb48c0b9728847293955ff7a65462b3`, plus `patches/llama.cpp-c3/0030-r84-preflight-stage2.patch`, sha256 `875cb0f331561aa40d73ecc153105be2430c2e0720ff3f8e3721f1ecd989a52a` (the stage-2 pre-flight that §2 A describes; missing from 0029 as pushed, see the dated note below). CPU modules are kit r47's files byte for byte. Per library (15 `.so`, from `BUILD-r48.txt`, `cmp` against r47's unpacked APK): |
| | `libllama.so` `f8b944115df1e674cf9a6a9de875761d658ef8157da924ec439ac79f2f076cbe` (changed: carries 0029 + 0030 against r47) |
| | `libapp.so` `8a52740a31f610c28640d1144e224999dc194489182816b460c14a63f5d8dcaf` (changed: app 0018, no token against r47) |
| | `libggml-cpu-android_armv8.2_2.so` `d1fe2ed10f81d4b254e8575d96dc5541223c8ca9fdfe5382aa3a759904a30556` (identical against r47) |
| | `libggml-base.so` `1fe237c6b68688c4a528fbc16a0e39067ae253d9fefa019a3df21b8581c10191` (identical against r47) |
| | `libggml.so` `2fecc73469675aec0c79611a6546e50e7e9ec0c24a9854914b02af75a59ff122` (identical against r47) |
| | `libggml-cpu-android_armv8.0_1.so` `0ab1eb99289bb6d5608aac897771c8ffd93d6785c492ac08ae3df6195497c972` (identical against r47) |
| | `libggml-cpu-android_armv8.6_1.so` `ba2f8945998c94789e0379873bd851978cbb3a023550c626a30ad948d21fb8d7` (identical against r47) |
| | `libggml-cpu-android_armv9.2_1.so` `a4ac978dd4cffafae1f01961c4f754ea4b219dff2e9f7d5e9518b1b84b92f6b9` (identical against r47) |
| | `libllama-common.so` `968caa9b67ebd6747a450ef395f9bacbc8b7a769529ece3bd7344894b1db8b01` (identical against r47) |
| | `libllamadart.so` `a2b5507464ac0c234b75260657a541fb0663c89c9d84707c61490674c87d4f4d` (identical against r47) |
| | `libmtmd.so` `8c5a7199ebdf03aac66eedb68d45fd44033979b3d0bca4d2342a7ad10f6d2d7b` (identical against r47) |
| | `libvollie_clc.so` `e2c867f769cd854c4f96b475447a2791b55d1d9dbb693ab4e59b50c910e144d6` (identical against r47) |
| | `libvollie_x4c.so` `fb61545acea9990c3bff418682f46970eba24fd92b56af2b256368302779315f` (identical against r47) |
| | `libflutter.so` `3dc5e6f8e06de7dee3d85b584ccaa56114e7a831c78730a58d7ea15aed6a9042` (identical against r47) |
| | `libdatastore_shared_counter.so` `d3e48717c9aa147e0ab21063ba0e8e0211cabf8bf40b222640829519edbf58e1` (identical against r47) |
| knobs set by the r84 page entry | `VOLLIE_PROBE=1`, `VOLLIE_C3_R46_PROBE=1`, `VOLLIE_C3_R46_V2=1`, `VOLLIE_C3_GPU_CAP_MS=16`. Blocks r46a and r46b only (no r46c, §2 C) |
| app | r47's `patches/app-c3/` plus the r48 page entry and the `r84/` upload path, `patches/app-c3/0018-kit-r48-r84.patch` sha256 `8c59dc4d82057c67718b52f8dddc2c476514c83db5fef5aa773dc3fe51e2cc05`; built without `HF_RESULTS_TOKEN`, so no upload (see §8 step 6) |
| kernels (v2, built source hashes from Tom's *host* build lines) | strip v2 `51abc9a9…99d7b`; E6 v2 `9cb14aeb…95d1`; persistent v2 `a1986e63…0bb`; `r83m` (R83's strip with `fma(` → `mad(` only) `061d3661…ea1a`; `r83` (R83's strip unchanged) `4f83a0a9…7b9c`. Row kernel: upstream `gemv_noshuffle_q4_0_f32.cl` at `620d2225c`, as in R83. The *device* build lines must print the same hashes, or the cell is void |
| parser | `tools/c3_probe_parse.py` with `r48report` (or r46report extended to the v2 lines); sha256 `1c4660e35637efbe65f2ab3382c0c2d92ef6126e7d3ab445e67128cbdb3bf830`; `--selftest` prints `selftest r48 ok` then `selftest ok` (*host*) |
| record | `lab/dist-c3/r48/BUILD-r48.txt` (sha256 `d124693d…dd3a6`), `SHA256SUMS` (sha256 `f114a9ef…7628c`), `SHA256SUMS`, Tom's `tom-kit-r48.md` |
| scoring | `reports/memo-25-work/clyde_r84_z5.py` |
| result upload | after the last block, to the private HF repo `HoeioUser/vollie-results` at `r84/<file name>` (R83 amendment 1's mechanism; no network during measurement) |

**Host gates before upload (Tom, *host*; a failed gate stops the upload and goes into an amendment):** with every knob unset,
per-chunk perplexity identical to kit r47's at `-b 512`, `-ub 32`, `-ub 1` (Llama-2, 10 chunks; already shown for the 0029 tree,
`tom-r83-strip-defect.md` §6.1, to be repeated on the r48 build); with `VOLLIE_C3_R46_V2` unset, r46a `num` lines identical to kit
r46's host gate file; with v2 set, numerics 36/36 inside the 1e-4 rule, E6 v2 = strip v2, `r83m` = strip v2, persistent v2 =
launched v2 (0 differing elements).

## 1. Device and state

- The owner's Galaxy Z Flip 3. Power saving **off**, charger **out**, both recorded. Deep-sleeping list label chosen in the app and
  recorded.
- **True cool start:** at least 30 min rest with the screen off and the phone not in use; no other probe before this one.
- The r16 gate (cap 180 s) runs before block A and before block B.
- No model is loaded. Kit r48 is installed over kit r47 (48 > 47, same certificate).
- All other apps closed (recent-apps list cleared). No scratch file is made (block C is not run), so R83's 3 GB storage
  requirement does not apply.
- Clocks are **recorded, not set** (COMMON_RULES 5). Every line carries each policy's clocks, the GPU's current and maximum
  frequency, and `thermal_pwrlevel`.
- **Starts from R83:** same shapes, seeds, keeps, copies, warm-up and timed launch counts, gate and per-block save; only the kernels
  (v2), the two attribution cells and the cap are new.

## 2. What is measured (run order A, B; the report is saved after each block)

| block | content |
|---|---|
| **A: D6 with v2, attribution, A2** | R83's block A at R83's shapes (11008 × 4096, 4096 × 11008), seeds 1 to 3, keeps 1.0 and 0.6, 20 cycled copies, 20 warm-up and 200 timed launches per cell, two passes. Cells: row; strip v2 at 1.0 and 0.6; E6 v2 at 1.0 and 0.6; **`r83m` at 0.6** and **`r83` at 0.6** (attribution). Every non-row cell: pre-flight (stage 1, and stage 2 when stage 1 projects between the cap and 16 × the cap), then batches of at most floor(cap ÷ projection) launches per host wait, every wait with a 2 s deadline. Lines: `cell`, `num` (with `diff_vs_strip` for `r83m` and `r83`), `r46 a v2` (cap, `single_fp_config`, `fp_fma`), `r46 a kinfo` per kernel (`private_b`, `wg_max`, `local_b`), `r46 a pf` per cell, `r46 a cap` per timed cell (`batch`, `max_us`, `trip`, `hang`, `void`). **A2:** strip v2 at keep 0.6 beside four CPU threads on cpus 4 to 7 running plain K1 (as R83 ran it) on a 1 GB arena for 10 s; GB/s of touched bytes per engine and the sum. A2 runs only if 8 × the largest measured strip-v2 keep-0.6 launch ≤ the cap; otherwise `r46 a2 skipped=cap` |
| **B: F, persistent strip kernel v2 under the cap** | Pre-flight per shape, one full launch per shape, then `ngroups` = the largest even number ≤ 32 with ngroups × (slower launch) ≤ 0.75 × cap (12 ms). Groups alternate the two shapes at keep 0.6. Per repeat (10), three forms in rotating order as R83: ngroups ordinary launches each waited (R76's join form), one persistent launch with the joiner on cpu 7, one persistent launch with the go flag pre-set (no wait). Poll cap 2^16, joiner watchdog 0.1 s, a deadline on every wait; a missed deadline prints `r46 b hang` and the child exits; parent child timeout 120 s. Identity: elements where either persistent form differs from the launched kernel |
| **C: not run** | See §5 C |

Duration (*estimated*): A about 2 to 4 min (v2 launches near 1 ms; `r83` and possibly `r83m` stop at pre-flight), B about 1 min,
plus up to two gates of 3 min. Total about 5 to 12 min after the 30-min rest. Memory peak (*estimated*): under 1.5 GB (A's copies
plus A2's 1 GB arena), far below R83's 3.9 GB.

## 3. Budget and hold rule

- **Budget:** no numerics change and no model run; nothing is spent from the +5 % budget (PPL ≤ stock served × 1.05 at `-b 512`
  and `-ub 1`; ceiling F16 × 1.20). The v2 kernels' rounding against the row kernel is lane numerics, already declared; A's
  numerics lines only check that a kernel is correct.
- **Identity of the runtime:** §0 host gates.
- **Hold rule:** unchanged. R84 is a rerun of R83's void cells under the same exception.

## 4. Predictions (*estimated* or judgement; source on each line)

| quantity | prediction | source |
|---|---|---|
| A: row kernel GB/s, GPU alone | 28.8 (25 to 30) | R83 row 881 µs, 28.8 GB/s on 11008 × 4096 (*device*) |
| `fp_fma` (CL_FP_FMA bit in `single_fp_config`) | 0, P 0.6 | lead's judgement, from R83's 181× slowdown (Tom: software `fma()` fits it); not known from any source |
| **A: kg at keep 0.6** = (t_strip v2 ÷ t_row) ÷ 0.6, `dev_us_p50`, median over both shapes and three seeds (as R83) | **1.5, 80 % band 1.1 to 2.5**; P(≤ 1.30) 0.30, P(> 2.0) 0.20, P(> 1.62) 0.40 | Tom's estimate (`tom-r83-strip-defect.md` §5): 0.6 to 1.3 ms at keep 0.6 against 0.881 ms, kg 1.1 to 2.5, centre 1.5; 4096 × 11008 may reach about 3. P values: lead's judgement |
| A: kg at keep 1.0 | 1.4 (1.0 to 2.3) | Tom: 0.9 to 2.0 ms at keep 1.0 against 0.881 ms |
| A: kg per shape | 4096 × 11008 above 11008 × 4096, P 0.7 | Tom: 8 work-groups (32 waves) on that shape |
| A: v2 cells tripping the cap | none, P 0.9 | a 16 ms trip needs kg about 30 at keep 0.6 (*estimated*) |
| **Attribution ρ** = t(`r83m`) ÷ t(`r83`), keep 0.6 (§5 A-ATT) | **ρ ≤ 0.10, P 0.6**; ρ > 0.5, P 0.2 | lead's judgement on Tom's "leading cause, not proven" |
| `r83` stops at pre-flight (projection above the cap) | P 0.95; its projection 97 ms (50 to 190) on 11008 × 4096 | R83 strip keep 0.6, 96.9 to 97.2 ms (*device*) |
| `private_b` of `r83` and `r83m` | 0 on both, P 0.6 | lead's judgement |
| A2: bus sum in touched bytes | 41 (34 to 46) GB/s; P(≥ 38) 0.6 | R83's band 43 (38 to 46), widened down because a kg above 1.3 lowers the GPU's share (lead) |
| **A-E6: k6** = (t_E6 v2 ÷ t_strip v2 at keep 0.6) ÷ 0.9461, median over both shapes and three seeds | **1.03, 80 % band 0.97 to 1.20**; P(≤ 1.05) 0.5, P(> 1.10) 0.25 | R83's prediction unchanged (Bonnie memo-23 B17; lead) |
| A-E6: elements, E6 v2 against strip v2 | 0 differing, P 0.85 | host 12/12 identical (Tom, *host*); the phone's compiler is open |
| A: elements, strip v2 at 1.0 against row | 0 differing, P 0.4 | lead's judgement (`mad` on the phone may round differently from the row kernel's `+=`) |
| B: `ngroups` | 6 to 14 | 12 ms ÷ a slower launch of 0.8 to 1.6 ms (kg 1.5 to 3 at keep 0.6, *estimated*) |
| **B: join J_F** (per boundary: persistent total minus no-wait compute, ÷ (ngroups − 1), median over repeats) | **6 µs (4 to 30)**; P(≤ 10 µs) 0.4 | R83's prediction (R75 V10, *device*: flag 0.9 µs, counter visible after 3.75 µs) |
| **B: rate r_F** = launched time ÷ no-wait persistent time per group, median over repeats | **0.95 (0.1 to 1.05)**; P(≥ 0.90) 0.35 | R83's prediction (memo-20; R75's persistent gemv at 0.076 is the low tail) |
| B completes without a hang | P 0.8 | lead (deadlines on every wait, dispatches ≤ 12 ms) |
| UI faults (screen corruption or "not responding") during R84 | none, P 0.7 | lead's judgement; whether 16 ms dispatches suffice is unknown (Tom §4) |

## 5. Decision rules (scored as written)

**Z5 reference** (C2 + KS + PD + E6 strips at 2,150 MHz, kg 1.15, kc 1.6, F with 4.7 µs joins, token-1 excess 0) at the measured
shares **42 / 40 / 38 %** skipped (Llama-2 40 % from T-B, 2026-12-16): **16.22 / 12.78 / 12.50 tok/s** (*estimated*,
`clyde_r84_z5.py`). R83's reference was 16.22 / 12.26 / 12.50 at Llama-2 35 %. With Llama-2 at 40 %, **DeepSeek is the binding
subject** on every A and B line. Every effect below is *estimated*, one cell moved, the others at the reference.

### A. D6 with v2: kg

- **Pass: kg ≤ 1.30 at keep 0.6 and A2 sum ≥ 38 GB/s.** Z5 ≥ 16.05 / 12.66 / 12.39. B16's GPU side stands as priced; S1 (T39)
  stays insurance.
- **Kill: kg > 2.0 at keep 0.6, or A2 sum < 38 GB/s.** Kept from R83 (memo-23 D6 lines). Reason for keeping 2.0: Tom's band (1.1 to
  2.5) straddles it, which is a reason to measure, not to move the line; and at kg 2.0 Z5 is 14.85 / **11.79 / 11.62**, under 12 on
  Llama-2 and DeepSeek at the new shares too, so the line still marks "the strip kernel as written cannot carry 12". On a kill the
  GPU strip kernel v2 is closed; B16 continues only if S1's form is built and passes a new device cell, else B16 is reported as a
  below-goal stack at the measured kg.
- **In between (1.30 < kg ≤ 2.0): open.** Z5 re-priced at the measured kg with `clyde_r84_z5.py`. **Lines for 12:** DeepSeek's Z5
  falls under 12 at kg 1.63 and above (at 1.5: 15.69 / 12.38 / 12.13); Llama-2's at 1.89 and above. Reported with the number.
  S1 (T39 on the host first) becomes the next build.
- **A2 and the 12-line on the bus:** memo-25 (Bonnie) puts the bus sum needed for 12 at 43.7 to 44.0 GB/s (Llama-2 at 35 %) and
  42.4 to 43.0 (DeepSeek). The 38 line stands as written; the lead reports the measured sum beside 42.4 to 44.0. That 12-line was
  not re-priced for Llama-2 at 40 % and is not a pass line.
- **A2 skipped by the cap** (8 × launch above 16 ms, i.e. a launch above 2 ms, kg about 3.8 or more, *estimated*): A is scored on kg
  alone; a kg pass is then "kg pass, A2 not measured", not a full pass.
- **Correctness (R83's rule as amended before R83's data):** a kernel whose `max_err_hw_rms` (against the half-rounded reference) is
  above 1e-4 of the output RMS is faulty; its cells are **void, not killed**. The float64 figure is reported.
- **Cap trip:** a cell with `trip=1` or `void=1` (at pre-flight or in the run) is **void, not killed**. kg is scored on the non-void
  strip-v2 keep-0.6 cells if each shape keeps at least 2 of its 3 seeds; otherwise kg is void, and the lead reports the pre-flight
  projection (`proj_us`) as the projected kg, unscored.
- **Missed deadline:** any `hang=1` in block A, or block A not returning within R83's 600 s block limit, voids **block A** (A, A2,
  A-E6, A-ATT). Lines printed before it are reported, unscored.
- The number of differing elements of strip v2 at 1.0 against row is reported; it is not a pass line. kg is also reported per shape
  and at keep 1.0.

### A-E6. E6 strip-scales kernel v2

- **Pass: k6 ≤ 1.05.** Z5 unchanged at 16.22 / 12.78 / 12.50.
- **Kill: k6 > 1.10.** Kept from R83 (memo-23 B17). At k6 1.10 Z5 is 16.15 / 12.73 / 12.45: still above 12, so the kill closes the
  E6 kernel as written, not the goal line; Z5 is re-priced at the measured k6. **Lines for 12:** DeepSeek's Z5 falls under 12 at
  k6 1.415 and above, Llama-2's at 1.642. If E6's GPU kernel is dropped with its scales, Z5 is 15.55 / 12.37 / 12.13 (*estimated*,
  no E6 strip scales; the CPU-only E6 form is not priced by the script).
- **In between: open**, re-priced.
- k6 is scored against strip v2 of the same run; if A's strip v2 keep-0.6 cells are void, A-E6 is void. The correctness and cap-trip
  rules of A apply. The differing-element count against strip v2 is reported, not a pass line.

### A-ATT. Attribution of R83's defect (`r83m` against `r83`; written now)

- **Measure:** ρ = t(`r83m`) ÷ t(`r83`) at keep 0.6, per shape, then the median over both shapes and three seeds. Both terms come
  from the **same method**: `dev_us_p50` when both cells ran at full size; otherwise the pre-flight projection (`proj_us` =
  pre-flight time × kept ÷ pre-flight columns) for **both**, also when only one of them tripped. Expected case: both trip at
  pre-flight, or `r83` trips and `r83m` runs; then projections are used for both.
- **Method check first:** `r83`'s value on 11008 × 4096 is compared with R83's 97.0 ms (*device*, keep 0.6). If it lies within
  0.5 × to 2 × (48.5 to 194 ms), the method agrees with R83 and ρ is read as below. If not, ρ is reported but no conclusion on
  `fma()` is drawn ("method in doubt"). If `r83` runs inside the cap (no trip, under 16 ms), R83's defect **did not reproduce** on
  this phone state; that is reported as the finding, and ρ is not read.
- **Reading:**
  - **ρ ≤ 0.10:** strict `fma()` is the main cause of R83's slowness (at least 90 % of `r83`'s time goes away when only `fma(` →
    `mad(` changes). With `fp_fma` = 0 this is "software `fma()` on this GPU"; with `fp_fma` = 1 it is "slow `fma()` although the
    driver reports a fused unit", reported as such.
  - **0.10 < ρ ≤ 0.50:** `fma()` is a large part, not all; `private_b` and v2's unroll ratio (below) are read for the rest.
  - **ρ > 0.50:** `fma()` is **not** the main cause. If `private_b` > 0 on `r83`, spills are the next candidate; otherwise the cause
    stays open and v2's speed is not explained.
- **Unroll ratio u** = t(strip v2, 0.6) ÷ t(`r83m`, 0.6), same method rule: reported, not scored.
- A-ATT is a diagnosis, not a pass/kill on any lever; it moves no Z5 number. It feeds the kernel rules for the runtime lane
  (`mad` versus `fma`, unrolling).

### B. F under the cap

- **Scored only if ngroups ≥ 4** (at least 3 boundaries per repeat). ngroups 2 is reported, not scored; `r46 b void=cap` (fewer
  than 2) makes B void.
- **Pass: J_F ≤ 10 µs and r_F ≥ 0.90.** Z5 ≥ 16.04 / 12.67 / 12.40 (join 10 µs) and ≥ 16.12 / 12.71 / 12.44 (rate 0.90). F is
  buildable at the rate the stacks assume, and it is the first runtime build of the lane.
- **Kill: J_F > 18 µs or r_F < 0.80.** Kept from R83. At the new shares the kill edge is no longer under 12: at 18 µs Z5 is 15.77 /
  12.50 / 12.25, at r_F 0.80 it is 15.82 / 12.48 / 12.23. A kill therefore closes **F as built in this probe**, and Z5 is re-priced
  at the measured values. **Lines for 12:** DeepSeek falls under 12 at J_F 32 µs and above, or at r_F 0.69 and below; Llama-2 at
  44 µs, or at 0.60. "No priced stack reaches 12" is stated only if the measured J_F or r_F crosses those lines (every Z5 row needs
  F; without F Z5 is under 12 on Llama-2 and DeepSeek, memo-25).
- **In between: open**, re-priced.
- **Hang, missed deadline, child exit (`_exit(4)`), the parent's 120 s timeout, a persistent dispatch above the cap
  (`r46 b cap … trip=1`), or any differing element between a persistent form and the launched kernel:** B is void. F stays
  unmeasured, P 0.25 (memo-20) unchanged.
- **What the capped sizing does not show (stated now):** J_F and r_F are measured over at most 12 ms dispatches of about 8 groups,
  not over a token's full graph in one dispatch. Z5's F term was priced without a dispatch-length limit. If the runtime must also cap
  its dispatches for the UI (§7), a token's GPU work is split into several dispatches; that cost is not priced and not measured
  here.

### C. Start state: not run in R84

R83's block C passed as written (token-1 arm P median excess 1.86 ms, median 4 major faults; clock: no step below 2,150 in 8 of 8
scored runs, *device*) and **stands**. It is not repeated: its question (the prefill's KV swapped out by token 1 under the lane's
resident set, and the clock in the decode window) is not changed by the kernel fix, and its rules would score the same mechanism
again at about 30 min, a 3.9 GB peak and a fresh UI risk. Stated now, as a caveat on R83's C, not a re-score: R83's load passes
were sized by time (68.6 ms per pass) and ran the defective strip kernel, so the GPU side touched far fewer bytes than a lane
would (about 0.15 GB/s, *device*, against about 20 to 29 GB/s for a working kernel, *estimated* from R83's row kernel). R83's clock pass was therefore taken under a
light GPU bus load. The clock and token 1 under a real lane load belong to D9 (first lane decode with a model), which the hold
rule keeps out of this round. If the owner wants C repeated now, it is added by amendment before the upload with R83's C rules
unchanged, run only if block A shows every strip-v2 cell inside the cap (§9 Q1).

### Diagnostics (recorded, not scored)

- `fp_fma` and `single_fp_config` (`r46 a v2` line).
- `private_b`, `wg_max`, `local_b` per kernel (`r46 a kinfo`).
- Pre-flight times and projections (`r46 a pf`), batch sizes and `max_us` per cell (`r46 a cap`).
- **UI faults (owner's note):** whether any screen corruption, flicker, or "System UI not responding" / "app not responding"
  dialog appeared, and in which block if known (block A is first; B starts after B's gate). Not scored; it decides whether a
  dispatch cap is needed in the runtime (§7, §9 Q2).

### Void (kit)

- APK hash differs from §0, or a device kernel build line prints a hash other than §0's: the round (or that cell) is void.
- Power saving on, or charger plugged: every block run in that state is void.
- Process killed during a block, or the owner stops the run (§8 step 5): that block is void. Earlier saves stand.
- Gate timed out: the following block is reported; its clocks are noted. (R84 has no clock rule, so this voids nothing.)
- **Not voids:** cool start not met (reported), clocks below maximum, UI faults (reported).
- Misses are written as misses.

## 6. Claim rule

Not a goal claim. No model is loaded and no R84 number is a token rate. Z5 re-prices are *estimated* from *device* inputs.

## 7. What a result means (stated now)

- **A and B pass:** Z5 between the joint pass edges and the reference: 15.63 / 12.35 / **12.10** at kg 1.30, r_F 0.90, J_F 10 µs
  (15.50 / 12.25 / **12.02** with k6 also at 1.05) and 16.22 / 12.78 / 12.50 (*estimated*, `clyde_r84_z5.py`). DeepSeek binds, with
  a margin of 0.02 to 0.5 tok/s. Still unmeasured after R84: F inside the runtime, KS, the PD knob on the phone (`VOLLIE_C3_PD`, patch 0028), E6 strip scales
  inside the runtime's GPU kernel, the lane in the decode graph, the 4.33 ms spread carried over from R81, token 1 and the clock under
  a real lane load (D9), and whether the runtime needs a dispatch cap. P(12 on all three in a claim round) stays small (memo-24 0.01
  to 0.02; R83 §7's 0.03 to 0.05 on a full pass, lead's judgement); it is not a forecast of 12.
- **kg kill or F crossing its 12-line:** stated with the numbers as "no priced stack reaches 12 on DeepSeek (and Llama-2)". Owner
  decision 1(a) of 2026-12-10 stands: work continues toward a below-goal result per model, priced at the measured cells.
- **A-ATT:** settles R83's diagnosis. It moves no Z5 number.
- **UI faults with 16 ms dispatches:** the cap is too long for the compositor; a runtime lane would need shorter dispatches (more
  joins per token, unpriced), and the lead brings it to the owner before any lane build. No UI faults: 16 ms is the working limit
  for the runtime design, as a knob.
- Several cells in "open" bands: the joint price comes from `clyde_r84_z5.py` at the measured values, not from this text.

## 8. The run, for the owner

1. After the final file is pushed, create tag `prereg-R84` on the commit that first adds this file (the lead gives its hash in the hand-over). Kit r48 is uploaded to `HoeioUser/vollie-kits` as
   `r48/` (APK, `BUILD-r48.txt`, `SHA256SUMS`), by the lead with the owner's write token, or by the owner.
2. Download `r48/vollie-c3-probe-r48.apk`; `shasum -a 256 vollie-c3-probe-r48.apk` must print `41c04b486541f40349b3df730a3dfe30f32b9e6c0da3ea54dfb556a799b7117a`. Install over kit r47
   without uninstalling (tap the file).
3. Phone state: charger out, power saving off, deep-sleeping label chosen, at least 30 min rest with the screen off, no other probe
   before this one, all other apps closed (recent-apps list cleared) just before starting.
4. Research kit page: **`Run c3 probe r48 (R84: strip v2, attribution, F under the cap)`** (Run c3 probe r48, R84: strip v2, attribution, F under the cap). Do not use the phone
   until it finishes (about 5 to 12 min, *estimated*), but **watch the screen**.
5. **UI safety:** if the screen corrupts (garbled or frozen image, flicker) or a "not responding" dialog appears, **stop the run**:
   press the kit's stop control; if the app does not respond, choose "Close app" in the dialog or force-stop the app in Settings.
   Write down the time and what you saw. The report saved after the last finished block stands; the running block is void.
6. Kit r48 has no upload token (the app says "this build has no upload token"); the report is saved in Downloads as
   `vollie-c3probe-r48-<time>.json` (`kit` field `r48`). Send back: that JSON file, and a one-line note:
   any screen faults or "not responding" dialogs (yes or no; if yes, when and which block), whether you stopped the run, and the
   deep-sleeping label used.

## 9. Open questions for the owner (before Tom builds kit r48)

1. **Block C.** The lead drops it (§5 C): R83's C pass stands, and the real test of token 1 and the clock under lane load is D9. Keep
   it dropped, or add it back (R83's C rules unchanged, run only if A's v2 cells are inside the cap; about 30 min more, 3.9 GB peak)?
2. **The cap value.** 16 ms (Tom's default, `VOLLIE_C3_GPU_CAP_MS`). A shorter cap (for example 8 ms) is safer for the screen and
   makes B's ngroups smaller (about 2 to 6, *estimated*; under 4 B is not scored). The lead proposes 16 and reads the owner's UI note.

*Decided 2026-12-18 (owner: "1, 2 모두 허용합니다"), before kit r48 is built:* (1) block C stays dropped; (2) the cap is 16 ms
(`VOLLIE_C3_GPU_CAP_MS=16`). No line, band or cell above changes.

*Filled 2026-12-18 (lead), before upload and before any R84 data:* §0 and §8 from `reports/memo-25-work/tom-kit-r48.md`
(hashes re-checked by the lead with `shasum`). Deviation from the draft: the kit carries patch 0030 besides 0029. 0029 as pushed
held only stage 1 of the pre-flight; stage 2, which §2 A and `tom-r83-strip-defect.md` §4 describe, was in Tom's work tree but not
in the patch file (caught by the build script's series check). 0030 adds it, touches only `VOLLIE_C3_R46_V2=1` code, and changes
no kernel hash; it makes the kit match this document, so no line, band or cell changes. Host gates on the r48 tree (*host*):
per-chunk perplexity with every knob unset identical to kit r46/r47 at `-b 512`, `-ub 32`, `-ub 1` (finals 8.9717 / 8.9717 /
8.9812); v2 numerics 36/36 (worst 4.85e-6); E6 v2 = strip v2, `r83m` = strip v2, persistent = launched, 0 differing elements;
cap paths fire. The r46a `num` lines with v2 unset were not re-run on r48 (shown on the 0029 tree; 0030 touches v2 code only).
No upload token in this session's build, so the result comes back by hand (§8 step 6).
