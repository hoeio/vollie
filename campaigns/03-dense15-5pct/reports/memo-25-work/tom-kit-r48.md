# Kit r48 for R84: kit r47 + c3 0029 + 0030, blocks A and B only, cap 16 ms (Tom, 2026-12-18)

Pre-registration: `prereg/R84-probe-lane-v2.md` (draft, owner's decisions of 2026-12-18 in §9: block C dropped, cap 16 ms). This
file is the record that §0 calls `tom-kit-r48.md`. Labels: *host* = this laptop (Apple M4 Pro, Apple OpenCL 1.2), for function
and numerics only; no host time is a phone number. Nothing here is *device*. Not committed, not uploaded, not tagged.

## 0. Deviation first: patch 0030

The committed `0029-r84-strip-fix.patch` (sha256 `a6a3b452…b3`) has **stage 1 of the pre-flight only**. The two-stage pre-flight
that `tom-r83-strip-defect.md` §4 and the prereg §2 A describe ("stage 2 when stage 1 projects between the cap and 16 x the cap")
was edited into the work tree `lab/llama.cpp-c3r84` about 80 s after the patch file had been written (tree file 21:12:46, patch
21:11:24, 2026-12-17), and the patch was not regenerated. `tools/c2_build_kit.sh` caught it: "tree differs from the series:
src/llama-vollie-probe.cpp". My mistake in the 0029 hand-off.

0029 is pushed, so it is not edited. The delta is a new patch, `patches/llama.cpp-c3/0030-r84-preflight-stage2.patch` (112 lines,
sha256 `875cb0f331561aa40d73ecc153105be2430c2e0720ff3f8e3721f1ecd989a52a`). It changes only `src/llama-vollie-probe.cpp`, only
code behind `VOLLIE_C3_R46_V2=1`. It touches no kernel source (the five kernel hashes are unchanged) and adds `stage=` to the
`r46 a pf` and `r46 b pf` lines. Kit r48's series is kit r46's + 0029 + 0030. Without stage 2, a healthy v2 kernel on 4096 x 11008
can trip at pre-flight (stage 1 over-states a latency-bound kernel; *host*: projections 92 to 377 µs against 4 to 44 µs real).
Every host check in `tom-r83-strip-defect.md` §6 except the perplexity identity ran on the stage-2 tree (`build-h84t`, object file
newer than the source edit). The perplexity identity ran on `build-h84`, compiled before the edit, so it is repeated here (§3).
**The lead must name 0030 in §0** (the prereg currently names 0029 alone).

## 1. Hashes for §0 and §8 (sha256)

| artifact | sha256 |
|---|---|
| `lab/dist-c3/r48/vollie-c3-probe-r48.apk` (versionCode 48, versionName 1.48.0, package `com.insaneutils.vollie.c2`, debug certificate `c49dde85…1716`, the same as r47's) | `41c04b486541f40349b3df730a3dfe30f32b9e6c0da3ea54dfb556a799b7117a` |
| `lab/dist-c3/r48/BUILD-r48.txt` | `d124693d7f12182bc2735209426a93cc4175e9f4bc9319f5e3c58f7d7e0dd3a6` |
| `lab/dist-c3/r48/SHA256SUMS` | `f114a9efb16f5fe26163a7efd8be46bc08c7f027d8c16be2bf956cd3ccf7628c` |
| `patches/llama.cpp-c3/0029-r84-strip-fix.patch` (480 lines, unchanged) | `a6a3b452370bb00235aad879d9688273dfb48c0b9728847293955ff7a65462b3` |
| `patches/llama.cpp-c3/0030-r84-preflight-stage2.patch` (112 lines, new) | `875cb0f331561aa40d73ecc153105be2430c2e0720ff3f8e3721f1ecd989a52a` |
| `patches/app-c3/0018-kit-r48-r84.patch` (168 lines, on top of 0017) | `8c59dc4d82057c67718b52f8dddc2c476514c83db5fef5aa773dc3fe51e2cc05` |
| `tools/c3_probe_parse.py` (with `r48report`) | `1c4660e35637efbe65f2ab3382c0c2d92ef6126e7d3ab445e67128cbdb3bf830` |
| `tools/c2_build_kit.sh` (unchanged since r47) | `82b2b6b71f1acd212fe6e72414d78209be45e37243c1c2d6d30605a011e05a65` |

Kernel source hashes (embedded in `libllama.so`; the *host* build lines of the r48 tree print them, and each *device* `r46 build`
line must print the same): strip v2 (`strip2`) `51abc9a9…99d7b`, E6 v2 (`e62`) `9cb14aeb…95d1`, persistent v2 (`pers2`)
`a1986e63…0bb`, `r83m` `061d3661…ea1a`, `r83` (build tag `strip`) `4f83a0a9…7b9c`. These are the same as `tom-r83-strip-defect.md` §3.
The parser checks every build line against them.

## 2. Native libraries: the per-library table for §0

All 15 libraries of `lib/arm64-v8a/` in the r48 APK. r47 and r48 have the same file list. Every entry is byte-identical
(`cmp` of the unpacked APKs) except `libllama.so`, `libapp.so`, `AndroidManifest.xml` and `assets/flutter_assets/assets/kit_build.json`.

| library | bytes | sha256 (r48) | against r47 |
|---|---|---|---|
| `libllama.so` | 5,024,424 | `f8b944115df1e674cf9a6a9de875761d658ef8157da924ec439ac79f2f076cbe` | **changed**: carries 0029 + 0030 (r47: `9a4f2566…13d5`) |
| `libapp.so` | 8,127,408 | `8a52740a31f610c28640d1144e224999dc194489182816b460c14a63f5d8dcaf` | **changed**: Dart code, app 0018, no upload token |
| `libggml-cpu-android_armv8.2_2.so` | 1,782,256 | `d1fe2ed10f81d4b254e8575d96dc5541223c8ca9fdfe5382aa3a759904a30556` | identical (see below) |
| `libggml-base.so` | 1,092,120 | `1fe237c6b68688c4a528fbc16a0e39067ae253d9fefa019a3df21b8581c10191` | identical |
| `libggml.so` | 119,456 | `2fecc73469675aec0c79611a6546e50e7e9ec0c24a9854914b02af75a59ff122` | identical |
| `libggml-cpu-android_armv8.0_1.so` | 1,582,288 | `0ab1eb99289bb6d5608aac897771c8ffd93d6785c492ac08ae3df6195497c972` | identical |
| `libggml-cpu-android_armv8.6_1.so` | 1,622,000 | `ba2f8945998c94789e0379873bd851978cbb3a023550c626a30ad948d21fb8d7` | identical |
| `libggml-cpu-android_armv9.2_1.so` | 1,635,664 | `a4ac978dd4cffafae1f01961c4f754ea4b219dff2e9f7d5e9518b1b84b92f6b9` | identical |
| `libllama-common.so` | 4,060,800 | `968caa9b67ebd6747a450ef395f9bacbc8b7a769529ece3bd7344894b1db8b01` | identical |
| `libllamadart.so` | 145,880 | `a2b5507464ac0c234b75260657a541fb0663c89c9d84707c61490674c87d4f4d` | identical |
| `libmtmd.so` | 1,325,608 | `8c5a7199ebdf03aac66eedb68d45fd44033979b3d0bca4d2342a7ad10f6d2d7b` | identical |
| `libvollie_clc.so` (row-kernel child compiler) | 7,048 | `e2c867f769cd854c4f96b475447a2791b55d1d9dbb693ab4e59b50c910e144d6` | identical |
| `libvollie_x4c.so` | 5,184 | `fb61545acea9990c3bff418682f46970eba24fd92b56af2b256368302779315f` | identical |
| `libflutter.so` | 11,316,480 | `3dc5e6f8e06de7dee3d85b584ccaa56114e7a831c78730a58d7ea15aed6a9042` | identical |
| `libdatastore_shared_counter.so` | 7,112 | `d3e48717c9aa147e0ab21063ba0e8e0211cabf8bf40b222640829519edbf58e1` | identical |

**Why the CPU module is r47's file, not a fresh build.** 0029 and 0030 change only `src/llama-vollie-probe.cpp`, which is linked
into `libllama.so`. `diff -rq` of `lab/llama.cpp-c3r46` against `lab/llama.cpp-c3r84` (builds and `.git` excluded) lists that one
file. A fresh `android/build_cpu.sh` of the r84 tree gives a CPU module that differs from r47's in 30,928 bytes (20,561 in
`.rodata`, 10,347 in `.text`, 20 in the build-id). That is the source-path effect noted for r46: the tree's path string changes the
merged-string layout and with it the references to it. Rebuilt today from r46's own tree path, both libraries equal r46's except
the 20-byte `NT_GNU_BUILD_ID` (`cmp -l`: 20 bytes each). So the kit takes the CPU module byte for byte from `lab/c3/r46libs/c`
(= r47's) and `libllama.so` from the fresh r84-tree build (`LIBS_FROM=lab/c3/r48libs/c`). The build script checked that the APK
carries exactly these two files.

## 3. Host gates (*host*)

| gate (§0) | result |
|---|---|
| tree = HEAD + series (kit r46's 20 c3 patches + 0029 + 0030 on llama.cpp 0001-0003, c1-olmoe 0001-0012) | pass (`c2_build_kit.sh` step 1). A stray deletion of `build-xcframework.sh` in the r84 work tree (not in any patch, not built) was restored first |
| knobs unset, perplexity per chunk equal to kit r47's (= r46's sources) at `-b 512`, `-ub 32`, `-ub 1` (Llama-2 served Q4_0, 10 chunks, `tom_r84_ppl.sh` settings; build `build-h84` rebuilt on the 0029 + 0030 tree; logs `lab/c3/logs/r48/`) | **pass: identical per chunk at all three settings** (`lab/c3/logs/r48/cmp.txt`): `-b 512` and `-ub 32` 5.7842 6.3194 6.9958 7.9796 8.1223 7.9150 8.0242 8.1743 8.6467 8.9717, final 8.9717 +/- 0.50226; `-ub 1` 5.8076 6.3522 7.0161 8.0064 8.1424 7.9327 8.0374 8.1833 8.6556 8.9812, final 8.9812 +/- 0.50273 (= kit r46 logs, which kit r47 shares) |
| `VOLLIE_C3_R46_PROBE` unset: probe | `r46a -> -1` (returns off) |
| `VOLLIE_C3_R46_V2` unset: r46a `num` lines identical to kit r46's host gate | shown in `tom-r83-strip-defect.md` §6 on the stage-2 tree; 0030 changes only V2-gated code, not re-run |
| v2 set, numerics: 36/36 `num` lines within the 1e-4 rule (`max_err_hw_rms`) | pass: 36/36, largest 4.85e-6 (re-run today on `build-h84t` = the r48 tree) |
| E6 v2 = strip v2 | pass: 0 differing in 12/12 |
| `r83m` = strip v2 | pass: 0 differing in 6/6 (`r83` vs strip v2: 3,521 to 9,224 differ, both inside the rule; not a gate, as in §6) |
| persistent v2 = launched v2 (`r46b_c`, 10 repeats) | pass: `reps_with_diff=0`, `wd=0`, ngroups 32 |
| cap paths, re-run today | cap 60 µs: stage 2 ran in 31 pre-flights, A2 `skipped=cap`; cap 20 µs on B: stage 2 in both shapes, `r46 b void=cap` |
| `hang` paths (`EV_DL`, child `_exit(4)`) | not exercised on the host (nothing hangs here), as in §6 |
| r47 -> r48 unchanged libraries | 13 of 15 identical; `libllama.so` (0029 + 0030) and `libapp.so` (0018) differ, as intended |
| no upload token in the APK | `libapp.so` holds no `hf_…` token string (r47's held one) and holds the "no upload token" message |
| `flutter test` | 47 passed (r47: 47; `kit_lines_test` now checks blocks `['r46a', 'r46b']`, cap `16`, report kit `r48`, upload dir `r84`) |
| `flutter analyze lib` | the same 5 warnings + 2 infos as r46 and r47 (none new) |
| parser `python3 -I tools/c3_probe_parse.py --selftest` | `selftest r72 ok`, `selftest x3 ok`, `selftest x4 ok`, `selftest r36 ok`, `selftest r37 ok`, `selftest r38 ok`, `selftest r46 ok`, `selftest r48 ok`, `selftest ok` |
| parser on R83's device file | output byte-identical to the committed parser's (`r46report` unchanged) |
| parser on today's host v2 lines (A, B, and the small-cap runs) | runs; host has no row kernel (`no_clc`), so kg is "not measured", as expected; B `void=cap` path and A2 `skipped=cap` path read as written |

## 4. What changed against r47

- **Native:** `libllama.so` from the r84 tree (0029 + 0030). Everything else native is r47's.
- **App (0018):** kit `r48`, app `1.48.0+48`. `c3Blocks = ['r46a', 'r46b']` (no `r46c*`). Around every native call the app sets
  `VOLLIE_PROBE=1`, `VOLLIE_C3_R46_PROBE=1`, `VOLLIE_C3_R46_V2=1` and `VOLLIE_C3_GPU_CAP_MS=16`, and unsets all four afterwards and in
  `finally`. r46b's child gets the last two from 0029's env pass-through. The r16 gate (180 s), the 600 s block limit, the
  per-block save, the charger refusal and the session-label requirement are r47's. The `r46-scratch.bin` delete stays; it is a no-op
  without C. The report's `design` field describes R84. `c3ProbeKit = 'r48'` and `c3UploadDir = 'r84'`. Kit-page labels r47 -> r48.
- **Research-kit entry:** **"Run c3 probe r48 (R84: strip v2, attribution, F under the cap)"**. Without a session label it reads
  "Run c3 probe r48: choose the session label first".
- **Report file:** `vollie-c3probe-r48-<time>.json` in Downloads, where `<time>` is the start time with colons removed, 15
  characters, e.g. `2026-12-19T0930`. The same bytes go to `HoeioUser/vollie-results` as `r84/vollie-c3probe-r48-<time>.json`. The
  internal copy is `c3probe-r48-<time>.json` next to the models. The report's `kit` field is `r48`.
- **Upload:** built **without** `HF_RESULTS_TOKEN`. After the last block the app saves to Downloads and reports "this build has no
  upload token" in the kit note, so the owner sends the Downloads file by hand, as for R83. §8 step 6 of the prereg should say so.
- **Parser:** `r48report` is used when the report's kit is `r48` or v2 lines are present. Otherwise R83's `r46report` runs unchanged.
  It reads `r46 a v2` (`fp_fma`, `single_fp_config`), `r46 a kinfo` (`private_b`, `wg_max`, `local_b`), `r46 a pf` (with `stage`), `r46 a cap`
  (a cell with `void=1`, `trip=1` or `hang=1` in either pass is void), `r46 a hang`, `r46 a2 … sum_gbs` / `r46 a2 skipped=cap`, the
  `r83` / `r83m` cells and their `diff_vs_strip`, `r46 b pf`, `r46 b v2` (`ngroups`), `r46 b void=cap`, `r46 b cap … trip=1`, `r46 b hang`,
  and the child's `rc` / `timeout`. It prints "block C: not run (prereg §5 C)". It applies §5 as written: the correctness rule is
  `max_err_hw_rms` > 1e-4, so the kernel is faulty and its cells void. kg is void unless each shape keeps at least 2 of 3 seeds; in
  that case the projected kg from `proj_us` is shown, unscored. A pass needs kg ≤ 1.30 and A2 ≥ 38; with A2 skipped the result is
  "kg pass, A2 not measured". A-E6 uses k6 with the 0.9461 divisor. A-ATT uses the same method for both terms (`dev_us_p50` only when
  both ran in full, otherwise `proj_us` for both), checks R83's 48.5 to 194 ms band, reports "did not reproduce" when `r83` ran
  inside the cap, and reports u. B is scored only at ngroups ≥ 4 and is void on `void=cap`, a hang line, child `rc=4` or timeout, a
  cap trip, or differing elements. A build-line hash other than §0's voids that kernel's cells.

## 5. Build command (for the record)

```
sh android/build_cpu.sh lab/llama.cpp-c3r84 lab/c3/r48libs/fresh          # libllama.so taken from here (directory removed afterwards for disk space)
# lab/c3/r48libs/c = r48libs/fresh/libllama.so + r46libs/c/libggml-cpu-android_armv8.2_2.so
env -u HF_RESULTS_TOKEN LIBS_FROM=lab/c3/r48libs/c \
  APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" \
  sh tools/c2_build_kit.sh lab/llama.cpp-c3r84 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe lab/c3/r48series
# lab/c3/r48series = lab/c3/r46series + 0029 + 0030 (symlinks); NDK 28.2.13676358
```

Output: `lab/dist-c2/vollie-c2-1.48.0+48-research-r48.apk`, copied as `lab/dist-c3/r48/vollie-c3-probe-r48.apk`. `BUILD-r48.txt` is
the script's record plus one upload-token line, in r47's form. `SHA256SUMS` covers the APK and the BUILD file.

## 6. For the lead

1. Add 0030 to §0's native row (and to the "kit r47 plus 0029" wording). The kernel hashes in §0 do not change.
2. §8 step 6: this build has no token, so the owner sends the Downloads file `vollie-c3probe-r48-<time>.json`, as for R83. Upload
   to `r84/` only happens if the kit is rebuilt with the token, which would change the APK hash.
3. §0 parser row: `r48report`; selftest prints `selftest r48 ok` and `selftest ok`.
4. The laptop's disk was full during the build (ENOSPC, about 46 MiB free at the worst point). I removed only my own temporary
   files (two llama.cpp exports left by the failed build attempts, the fresh library build directories). Free space is about
   250 MiB now. The owner should know before the next large job.
