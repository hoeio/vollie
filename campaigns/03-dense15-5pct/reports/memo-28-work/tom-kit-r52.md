# memo-28 work: Tom, kit r52 app side (R86), source only

2026-12-23. This covers source and host checks only. Nothing here is a native build, APK, phone run, upload, tag or commit. Every check
below is *host*.

## 1. What is ready

- **App patch `patches/app-c3/0022-kit-r52.patch`.** It applies on top of 0021 (kit r51's app) and changes four files: `pubspec.yaml`
  (1.52.0+52), `lib/research.dart`, `lib/settings_screen.dart` and `test/kit_lines_test.dart`. The patched tree is `lab/app-c3r52`
  (git-ignored), a copy of `lab/app-c3` plus 0022. `lab/app-c3` itself is unchanged.

- **Research page.** It has one run button, "Run R86 (kit r52: part 1 probe K Z P J ~5-15 min, then decode nosub vs b1s ~65 min; no
  charger)", and one save button, "Save R86 results (kit r52) to Downloads".
  - Removed run buttons: research r51 (R73), R78, R73b, R81, c3 probe r51 and the cap probe.
  - Removed save buttons: cap probe, c3 probe, HF upload, copy and save research results, and residency.
  - Kept: the kit model download button, the Stop button and the app's own phone test.

- **`r86Run`.** It starts only with the session label chosen and the charger out. The steps are:
  1. **Earlier reports first** (fix of 2026-12-23):
     - Every r52 report still in prefs is exported to Downloads. A key is deleted only after its export succeeded; a failed export stops
       the press, with a note.
     - Then `Research.r86Plan` (a pure function) decides. A part 1 report without a part 2 report means the last attempt ended in or after
       part 1, for example an app crash or no model after part 1. Part 1 is then kept and skipped, and the run goes to the gate and part 2,
       whose report carries `r86.part1_skipped: true`.
     - Otherwise, either nothing was kept or part 2 was reached, and the round starts fresh.
     - A user stop in part 1 is not a crash: part 1 is exported and its key cleared, so the next press repeats it. A stop at the gate keeps
       part 1, so the next press goes to part 2.
  2. **Part 1:** `c3Probe(r86: true)` runs blocks `r86k`, `r86z`, `r86p`, `r86j`, with `VOLLIE_PROBE=1`, `VOLLIE_C3_R86=1` and
     `VOLLIE_C3_GPU_CAP_MS=16` set only around each native call. The report (kind `c3_probe`, kit r52) is saved after every block under
     `r86_part1_report`. `r86z-image.bin` is deleted in `finally`. There is no upload.
  3. **Cool-down gate:** headroom below the r16 gate, polled every 5 s, for at most 600 s. The series is recorded in part 2's
     `r86.part_gate`.
  4. **Part 2:** `researchRun(r86: true)` with `Research.runsR86`, which is `_runsAB('r86', 'b1s', {VOLLIE_Q4_B1S: 1}, sArm: 'nosub',
     base: {VOLLIE_Q4_NOSUB: 1})`. That is R80's list: Yi, Llama-2, DeepSeek, 2 warm-ups each, three ABBA quads, R73b's rest, touch and
     hold, and `GGML_CPU_PROF` per-token lines carrying `mhz=` (A78 / X1). `clk_1hz` is recorded per run. The report has kind
     `c3_decode_r86`, kit r52, and is saved after every run under `r86_part2_report`.
  5. Each part is copied to Downloads when it ends.

  Each part is wrapped in its own try. A fault in part 1 still runs part 2; part 2 is skipped only if part 1 left no model loaded, and the
  note says so.

- **Save rule.** A report is exported only when its own `kit` field equals `Research.kit` (r52).
  - The file name comes from `Research.r86FileName`, a pure function, and takes the kit from that field:
    `vollie-c3probe-<kit>-<YYYY-MM-DDTHHMMSS>.json` and `vollie-research-<kit>-<time>.json`.
  - The time is to the second, so two runs started in the same minute do not collide. The native save (`MainActivity.kt`, MediaStore
    insert) does not make names unique itself: it always returns `Download/<name>`. The round's reports use their own keys, so an older
  run cannot be exported: the old shared `research_report` key is never read.

- **No upload token.** The R86 path never calls the uploader, so building without `HF_RESULTS_TOKEN` is enough.

- **Arm marker.** Patch 0035 (read only) uses the knob `VOLLIE_Q4_B1S=1` and sets `ggml_cpu_q4_nosub = 2`. 0018's per-token field prints
  that variable, so `q4ns=2` marks b1s and `q4ns=1` marks nosub. No 0037 is needed.

- **Native patch order:**
  1. `patches/llama.cpp` 0001–
  2. `patches/llama.cpp-c1-olmoe`
  3. `lab/c3/r52series`. This is a new directory of symlinks: kit r51's 24 entries (0001 … 0022, 0027, 0029, 0030, 0031, 0033), then
     **0035**, then **0036**, 26 entries in all. 0032 and 0034 are not in it.

  0035 changes the CPU module (`ggml-cpu.c`, `arch/arm/quants.c`, `quants.h`), which goes into `libggml-cpu-android_armv8.2_2.so`, the
  module the decode uses.

- **Decode parser.** `tools/c3_decode_parse.py` gains `r86report`, which prints data only:
  - D = the median of the complete-quad ratios b1s ÷ nosub, decode time per token. Fewer than 2 complete quads prints "not measured".
  - Op ratios per A78 clock and per X1 clock, from the per-token `mhz=`, with a clock-share flag.
  - A run whose per-token lines do not all show its arm's q4ns value is void.
  - TTFT; caps as A78 `clk_1hz[5]` / X1 `clk_1hz[6]`; token equality (text and text_ids).

  The only change to shared code is a new `mhz7` key in `toks81`'s dicts, which no R81 output reads.

## 2. Checks (*host*)

| check | result |
|---|---|
| `git apply` of the whole native series on a clean export of the r51 tree's HEAD | 41 patches, 0 conflicts. 0036's probe equals the lab tree's byte for byte; 0035's knob is present. |
| 0022 reproduces `lab/app-c3r52` from r51's four files | pass (cmp on all four) |
| `flutter analyze` | 61 issues on both r51 and r52 (all pre-existing); no new issue |
| `flutter test -j 1` | 49 passed, including `kit r52: R86 part 2 run list` and `kit r52: R86 press plan … and file names` (plan cases fresh / resume / fresh / fresh; names to the second; an r51 report and malformed fields give no name) |
| decode parser `--selftest` | t1, r42, r43, r73, r80, r81 output identical to before, plus `selftest r86 ok` |
| decode parser on the 6 old device decode reports (r40 ×2, r42, r43, r44, r45) | output byte-identical to the old parser |
| probe parser (from T-R86) | `selftest r86 ok`; old self-tests pass |

## 3. Build steps left once the b1s gates pass

1. Make the native tree.

   ```sh
   rsync -a --exclude '/build-*' lab/llama.cpp-c3r84/ lab/llama.cpp-c3r52/
   (cd lab/llama.cpp-c3r52 && git apply ../../patches/llama.cpp-c3/0035-q4-b1s.patch ../../patches/llama.cpp-c3/0036-r86-lane-parts.patch)
   ```

2. Build the kit.

   ```sh
   APP_SERIES="$(cd patches/app-c2 && ls 00[01][0-9]-kit-r[12][0-9].patch | sed 's#^#patches/app-c2/#' | tr '\n' ' ')patches/app-c3" \
     sh tools/c2_build_kit.sh lab/llama.cpp-c3r52 lab/app-c3r52 patches/llama.cpp patches/llama.cpp-c1-olmoe lab/c3/r52series
   ```

   Leave `HF_RESULTS_TOKEN` unset. Step 1 of the script checks the tree against HEAD plus the series.

3. Copy the APK to a plain name in `lab/dist-c3/r52/`. Write `BUILD-r52.txt` and `SHA256SUMS`, then fill prereg section 6 with the
   hashes.

4. Host-check the built `libllama.so`: an r86 block returns -1 with the knob unset. Check the build log for the 0035 symbol
   `ggml_vec_dot_q4_0_q8_0_b1s` in the CPU module.

## 4. Open points

1. **The gate between the parts** is my choice: the r16 headroom, at most 600 s. The draft says only "a cool-down gate".
2. **Part 2 needs a loaded kit model.** `c3Probe` unloads the model and reloads it at the end. If that reload fails, part 2 does not
   start; the note says so, and part 1 is kept.
3. **What the host could not check.** The plan and the file name are unit-tested. The prefs and Downloads calls around them (export
   before delete, stop handling) were checked only by reading the code. The first real check is on the phone.
4. **Stale wording.** `Research.c3UploadDir` is still r84 and `tool/hf_selftest.dart` still says r51. Neither is used by R86.
5. **The button label's part 1 time (~5-15 min)** follows the draft's corrected estimate (about 4 min of cells plus gates).

## Files (sha256)

- `patches/app-c3/0022-kit-r52.patch` `8f5a30ae1abc3e749868de8ed05c697e243d261331c7ad5cd6bd26e9020c27c2`
- `tools/c3_decode_parse.py` `d87e319efac77599a244e417ad0beaf52df3602a5d398f2bb070589e32cc35c1`
- `patches/llama.cpp-c3/0036-r86-lane-parts.patch` `7094e0589ef9ab990d1b5034de90b9940d748932af1a16ef14341381aa01dd5d` (unchanged)
- `tools/c3_probe_parse.py` `ded2b328cd134744ff7b9caacbc87763241e5448dc27e5f55209f07a282989dd` (unchanged since the probe hand-off)

## 5. Build record (2026-12-24, PROVISIONAL)

The kit is provisional until `memo-27-work/tom-b1s-runtime.md` says the b1s gates (0035) passed. If a gate fails, it is withdrawn.

**Inputs.** Hashes were checked before the build:
- 0035 `9dbce4ab…`
- 0036 `7094e058…`
- app 0022 `8f5a30ae…`

0037 is not in the kit.

**Tree.** `lab/llama.cpp-c3r52` is a copy of `lab/llama.cpp-c3r84` with 0035 and 0036 applied.
- The first attempt stopped at the script's step 1 (the tree check), because my rsync exclude `/build-*` had also dropped the tracked
  `build-xcframework.sh`. I restored it with `git checkout`, and step 1 then passed.

**Build.** `tools/c2_build_kit.sh` ran with the documented arguments under `taskpolicy -b nice -n 19`:
- `CMAKE_BUILD_PARALLEL_LEVEL=2` and `GRADLE_OPTS=-Dorg.gradle.workers.max=2`.
- It started once free memory was at least 40 %, at 01:33, and finished at 02:15 with rc 0.
- The log is `lab/c3/r52-kit-build.log`.
- I stopped the Gradle and Kotlin daemons that the build had started (my PIDs only).

| file | sha256 |
|---|---|
| `lab/dist-c3/r52/vollie-c3-probe-r52.apk` (versionCode 52, versionName 1.52.0, 16,930,390 B, package `com.insaneutils.vollie.c2`) | `90ee99664b42d80ec73ffbf894b5f0b9d12351e46e7aa20eafca292a21925803` |
| `lab/dist-c3/r52/BUILD-r52.txt` (the script's record, plus the provisional and no-token lines) | `7110f865e3c1b60db2a3870e9b156a8777e3f4fc16163bb7c4397762a08f45fb` |
| `lab/dist-c3/r52/SHA256SUMS` | `5d5e8b19b9108dd10f26df51396c934c5bd0687870750634ceade087f4406822` |
| `libllama.so` | `448054f1884440e04a6d9a73c896e7516a25516efd6e5e39083d07eb20b6410f` |
| `libggml-cpu-android_armv8.2_2.so` | `e8271f67937c4e81559937027b4a0c3632c0dac788acee6f61d2abe0769c429f` |

**APK checks (*host*).**
- CPU module:
  - It carries `VOLLIE_Q4_B1S` and the 0035 symbol.
  - It has no r86 strings, by design: R86 lives in the probe.
- `libllama.so`:
  - It carries the r86 probe strings (`VOLLIE_C3_R86`, `r86 z cold`, `r86 j cell`) and r84d's b1s strings.
- 0037 strings (`VOLLIE_C3_LANE*`, `c3 0037`) are absent from both libraries.
- Signature: apksigner verifies it (v2). The certificate SHA-256 is `c49dde85…1716`, the same Android Debug certificate as r51, so the
  kit installs over r51.
- `libapp.so`:
  - The one run button is "Run R86 (kit r52: …)", and the one save button is "Save R86 results (kit r52) to Downloads".
  - None of the older run or save labels remain.
  - The app's own "Run phone test" stays, as before.
- Tests: `flutter test -j 1` passed 49 tests.
