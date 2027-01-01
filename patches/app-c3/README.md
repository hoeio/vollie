# Campaign 3 app patches (research kit)

Apply after `../app-c2/0001` to `0012` (app 2.3.0+45 + kit r28), in order.

## 0001-kit-r29-probe.patch

Kit r29 (version 1.29.0+29, versionCode 29): same package `com.insaneutils.vollie.c2` and debug key, so it installs over
r28 and keeps the downloaded models. The r28 run list is unchanged. New: the button "Run c3 probe r29" (no model; the
loaded model is unloaded first; requires the session label and the charger out). It runs the runtime's
`llama_vollie_probe` (`patches/llama.cpp-c3/0001-probe.patch`) for the blocks p2, x1, x2, p1 in that order, each after the
r16 cool-down gate (headroom below 0.65, read every 5 s, at most 90 s), from an isolate, with `VOLLIE_PROBE=1` set only
around the call. P1's scratch file goes to the internal kit folder (`filesDir/kit-models`) and is deleted by the probe.
Report (`kind: c3_probe`): power state at start, before each block and at the end, battery temperatures, the gate
series, and every `c3-probe:` line; saved in the app and next to the models, and "Save c3 probe to Downloads"
(`vollie-c3probe-r29-<time>.json`). Parser: `python3 -I tools/c3_probe_parse.py <json>`.

Build: `APP_SERIES="patches/app-c2 patches/app-c3" tools/c2_build_kit.sh lab/llama.cpp-c3k lab/app-c3 patches/llama.cpp
patches/llama.cpp-c1-olmoe patches/llama.cpp-c3`, then the APK is copied to a plain name without '+'.

## 0002-kit-r32-probe.patch

Kit r32 (version 1.32.0+32, versionCode 32), applied after 0001; installs over r29. The button "Run c3 probe r32" (no
model needed) runs the blocks a, l1, l4, l23, l5, l6, l7, x2, anon34, anon42 in that order with `patches/llama.cpp-c3/0003`.
The cool-down gate before each block waits at most 180 s (r29: 90 s) and records `max_s` and whether it timed out. The
report is saved before each block (`running_block`) and after it, so a killed run (anon arms) keeps the finished blocks.
The probe's output buffer is 1 MB. File name `vollie-c3probe-r32-<time>.json`.

Build: `APP_SERIES="$(cd patches/app-c2 && ls 00[01][0-9]-kit-r[12][0-9].patch | sed 's#^#patches/app-c2/#' | tr '\n' ' ')patches/app-c3"
tools/c2_build_kit.sh lab/llama.cpp-c3r32 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe patches/llama.cpp-c3`
(app-c2 0001 to 0012 by name: 0013 and 0014 are not in the c3 app copy), then the APK is copied to a plain name without '+'.

## 0003-kit-r33-probe.patch

Kit r33 (version 1.33.0+33, versionCode 33), applied after 0002; installs over r32. It fixes R72 attempt 1, where
r32's c3 probe ended in 5 s with no block: in `c3Probe()` the closure given to `Isolate.run` shared its scope with the
local closures `report()` and `save()`, which use `this`, so the message to the isolate reached the Assistant (with a
ReceivePort) and was refused ("object is unsendable"). r33 starts both isolates (c3 probe and the cap probe's spinners)
through static helpers whose closures capture only their parameters, and catches errors per block: an exception is
written into that block's entry (`error`, `isolate: ...` or `block: ...`) and the next block runs. Buttons and file
names say r33. No runtime change: the llama.cpp series is r32's (`patches/llama.cpp-c3/0003`), and the build takes the
libraries from the r32 APK, so every native library except `libapp.so` (the Dart code) is byte-identical to r32's.

Build: as 0002, with the r32 APK's libraries: unzip `lib/arm64-v8a/*` of `vollie-c3-probe-r32.apk` to `<dir>`, then
`LIBS_FROM=<dir>/lib/arm64-v8a APP_SERIES="$(cd patches/app-c2 && ls 00[01][0-9]-kit-r[12][0-9].patch | sed 's#^#patches/app-c2/#' | tr '\n' ' ')patches/app-c3"
sh tools/c2_build_kit.sh lab/llama.cpp-c3r32 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe patches/llama.cpp-c3`,
then the APK is copied to a plain name without '+'.

## D1 harness (memo-05 §4): design only, no patch yet

D1 loads a real Q4_0 7B body with no repack, maps it executable and touches it, and records residency and kills
over 20 runs per model. It needs no runtime change:

- **No repack:** `--no-repack` is `llama_model_params.use_extra_bufts = false`. The kit already sets it per model
  (`KitModel.repack: false` -> `useExtraBuffers: false`). This is Y1c, a declared numerics change (memo-05 §3.4).
  Its full `-b 512` and `-ub 1` runs go into the round's budget before any device use.
- **Exec map and touch:** use `VOLLIE_EXEC_MAP=1` (c1-olmoe 0011) with the files in internal storage
  (`kitStorageStep`), and `VOLLIE_TOUCH=1`, `VOLLIE_TOUCH_S=12` (0012). These are the existing `execOn` and `touchOn`.
- **Residency:** use the kit's existing records in every run. These are the file's mincore before and after
  (`res_after`), smaps by inode, and the `c2-io` read bytes and major faults per prompt. Add a
  `llama_vollie_probe("hdr")` call (0002) before and after each run. Its PSI totals and zram `mm_stat` give the
  pressure each run caused.
- **Hold off:** the hold refetches lost pages, so it would hide the loss D1 measures.

What a `patches/app-c3/0002-kit-d1.patch` would add. It is off by default: a new button, and the r29 run list is
unchanged.

1. `kitModels` entries for Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct and Yi-1.5-6B, each with `repack: false`.
2. One block per model:
   - load;
   - 2 unscored warm-ups;
   - 20 gated `official32` runs (r16 gate, 3 threads, pin + exec + touch, kv clear, no hold);
   - `hdr` lines before and after every run.
3. A kill record:
   - Before each run, the kit stores `{run id, time}` under an in-progress key. The report is already saved after
     every row.
   - At the next kit start, a stored report without `finished` gets `DeviceProfile.lastExit()` (ApplicationExitInfo:
     reason, importance, pss, rss, time) and `killed_in`.

It is not written yet, for three reasons:

- The campaign-3 served files are not chosen. None of them is hosted with a sha256 in `HoeioUser/vollie2`, and the
  kit needs a URL and a sha256 per file.
- The lab's Qwen2.5 Q4_0 is a two-part split. `KitModel` takes one file.
- D1 runs only if R69 holds 3.4 GB.

## 0004-kit-r34-probe.patch

Kit r34 (version 1.34.0+34, versionCode 34), applied after 0003; installs over r33 (same package and debug key) and keeps
r33's fixes (static isolate helpers, per-block error capture, report saved before and after every block). The button "Run c3
probe r34 (GPU)" runs the R74 blocks x3b, x3g, x3c, x3r (`patches/llama.cpp-c3/0005`), each after the r16 gate (up to 180 s);
no model is needed. `libvollie_clc.so` (campaign 1's `tool/clc.c`, unchanged) is packaged again: the gradle exclude keeps only
`libggml-opencl.so` out. File name `vollie-c3probe-r34-<time>.json`.

Build: the libraries are libllama.so built from the series with c3 0001, 0002, 0003, 0005 (0004 left out) and the CPU module
unzipped from the r33 APK, given as `LIBS_FROM=<dir>`; the c3 series dir passed to the script holds those four patches. Then
`LIBS_FROM=<dir> APP_SERIES="$(cd patches/app-c2 && ls 00[01][0-9]-kit-r[12][0-9].patch | sed 's#^#patches/app-c2/#' | tr '\n' ' ')patches/app-c3"
sh tools/c2_build_kit.sh lab/llama.cpp-c3r34 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005>`,
then the APK is copied to a plain name without '+'. Details: `campaigns/03-dense15-5pct/reports/memo-09-work/tom-r34-build.md`.

## 0005-kit-r35-probe.patch

Kit r35 (version 1.35.0+35, versionCode 35), applied after 0004; installs over r34 (same package and debug key). The button
"Run c3 probe r35 (GPU joins). Cool start: do not run any other probe before this" runs the R75 blocks x4i, x4a, x4b, x4f,
x4c, x4d, x4e, x4m, x4s, x4r (`patches/llama.cpp-c3/0007`), each after the r16 gate (up to 180 s); no model is needed. The app copy
also carries `android/app/src/main/jniLibs/arm64-v8a/libvollie_x4c.so`, the x4d / x4e child process, built from
`tools/c3_x4child.c` (a binary, so not in the patch; command and sha256 in `lab/dist-c3/r35/BUILD-r35.txt`). File name
`vollie-c3probe-r35-<time>.json`.

Build: libllama.so from c3 0001, 0002, 0003, 0005, 0007 and the CPU module unzipped from the r34 APK, as `LIBS_FROM=<dir>`;
then `LIBS_FROM=<dir> APP_SERIES="$(cd patches/app-c2 && ls 00[01][0-9]-kit-r[12][0-9].patch | sed 's#^#patches/app-c2/#' | tr '\n' ' ')patches/app-c3"
sh tools/c2_build_kit.sh lab/llama.cpp-c3r35 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005 0007>`
(new files in the tree marked with `git add -N` so the script's file check sees them), then the APK is copied to a plain
name. Details: `campaigns/03-dense15-5pct/reports/memo-12-work/tom-r35-build.md`.

## 0006-kit-r36-probe.patch

Kit r36 (version 1.36.0+36, versionCode 36), applied after 0005; installs over r35 (same package and debug key). The button
"Run c3 probe r36 (GPU joins, resume)" runs the R75 blocks x4i, x4f, x4c, x4d, x4e, x4m, x4s, x4r (`patches/llama.cpp-c3/0008`;
x4a and x4b were measured in R75), each after the r16 gate (up to 180 s). New: a block that has not returned after 600 s is
recorded with `hang: true` and the lines it wrote to `<dir>/x4-live-<blk>.txt`, plus `c3-probe: x4 hang blk= s= lines=`, and
the run goes on (the native call stays behind in its isolate). File name `vollie-c3probe-r36-<time>.json`.

Build: as r35, with libllama.so from c3 0001, 0002, 0003, 0005, 0007, 0008 and the CPU module unzipped from the r35 APK. Details:
`campaigns/03-dense15-5pct/reports/memo-12-work/tom-r36-build.md`.

## 0007-kit-r37-probe.patch

Kit r37 (version 1.37.0+37, versionCode 37), applied after 0006; installs over r36 (same package and debug key). The button
"Run c3 probe r37 (R76: cool pass, gap sweep, heat pass)" runs the R76 blocks x4i, x4sc, x4sg, x4sh (`patches/llama.cpp-c3/0009`),
each after the r16 gate (up to 180 s), with r36's 600 s per-block limit. r36's other blocks (x4f, x4c, x4d, x4e, x4m, x4s, x4r)
are not run. File name `vollie-c3probe-r37-<time>.json`.

Build: as r36, with libllama.so from c3 0001, 0002, 0003, 0005, 0007, 0008, 0009 and the CPU module unzipped from the r36 APK.
Details: `campaigns/03-dense15-5pct/reports/memo-12-work/tom-r37-build.md`.

## 0008-kit-r38-probe.patch

Kit r38 (version 1.38.0+38, versionCode 38), applied after 0007 (92 lines); installs over r37 (same package and debug key). sha256
`f6ea7c6a9126330451868b1f078a72d253aa2853c48941e6faa4c4061bb287fa` (checked 2026-11-30). The button "Run c3 probe r38 (R77: UD and Y1b
kernel costs)" runs the blocks udk1, udr1, y1bd (`patches/llama.cpp-c3/0012`), each after the r16 gate (up to 180 s), with r37's 600 s
per-block limit. No model is needed. The CPU module is r37's, byte for byte. Details:
`campaigns/03-dense15-5pct/reports/memo-13-work/tom-r38-build.md`.

## 0009-kit-r39-decode.patch

Kit r39 (version 1.39.0+39, versionCode 39), applied after 0008 (613 lines); same package and certificate. sha256
`7f7c9c3f034aa599c28e269a860000c47235d4bc8985e82558e67693cd83b80a` (checked 2026-11-30). Changes `lib/research.dart`,
`lib/settings_screen.dart`, `pubspec.yaml`, `test/kit_lines_test.dart`. The c3 probe button is removed (its code stays). The button
"Run research kit r39 (R73: stock decode, Yi, Llama-2, DeepSeek)" runs choice A stock decode on the three frozen served files (model
table with sizes and sha256 in the patch; each file is sha256-checked before use). The kit sets `VOLLIE_VOCAB_CONTROL=6` while Yi loads
(`patches/llama.cpp-c3/0013`). Parser: `tools/c3_decode_parse.py`. Details: `memo-13-work/tom-r39-build.md`. Superseded by r40 for R73.

## 0010-kit-r40-metered-download.patch

Kit r40 (version 1.40.0+40, versionCode 40), applied after 0009 (119 lines); same package and certificate. sha256
`5eeaecbbe0c8e1429a00b5fe645a85cff273eefc690f4ed7640d4170d9ee7ea4` (checked 2026-11-30). Changes `lib/research.dart`,
`lib/settings_screen.dart`, `pubspec.yaml`. The download button asks first on mobile data ("Use mobile data" / "Wait for Wi-Fi") and then
downloads; `kitStorageStep` still refuses to download on a metered network. Everything else, including every native library, is r39's.
This is the kit for R73 under `campaigns/03-dense15-5pct/prereg/R73-amendment-1.md`. Details: `memo-13-work/tom-r40-build.md`.

## 0011-kit-r41-residency.patch

Kit r41 (version 1.41.0+41, versionCode 41), applied after 0010 (716 lines); same package and certificate. sha256
`cd59a34629f8691cbcc56c7552b8445924d09a772f8cc1d8e55e46e1e7a870a9` (checked 2026-12-04). Changes `lib/research.dart`, `lib/device.dart`,
`lib/settings_screen.dart`, `pubspec.yaml`, `test/kit_lines_test.dart`. The R78 residency probe: a fixed rest per wait (polled every 5 s,
no early exit), touch on against off, recovery arms, per-token I/O records. Native libraries are r40's. Parser:
`tools/c3_residency_parse.py`. Scored in `campaigns/03-dense15-5pct/reports/R78-result.md`. Details: `memo-14-work/tom-r41-build.md`.

## 0012-kit-r42-r73b.patch

Kit r42 (version 1.42.0+42, versionCode 42), applied after 0011 (221 lines); same package and certificate. sha256
`d73327acd07bdedafaf8a35dd935ce3b5d5c013ef5f00752c5eedf09a4b70817` (checked 2026-12-04). Action "c3 decode R73b": R73's 39 runs with a
fixed 60 s rest, touch in the rest, a chunked hold plus a touch pass, no gate void. All 14 native libraries are r41's. This is the kit
for `prereg/R73-amendment-2.md`; scored in `campaigns/03-dense15-5pct/reports/R73-result.md` §7. Details: `memo-14-work/tom-r42-build.md`.

## 0013-kit-r43-r79.patch

Kit r43 (version 1.43.0+43, versionCode 43), applied after 0012 (255 lines); same package and certificate. sha256
`a81f2c433ce9d72396e0683d0a1576c59ef669635ce8a6d26d2c1ded29999a39` (checked 2026-12-04). Changes `lib/research.dart`,
`lib/settings_screen.dart`, `pubspec.yaml`, `test/kit_lines_test.dart`. Two actions for R79: R1 on the plain
path in real decode (ABBA quads, R73b's rest, touch and hold) and the T1 kernel cell (c3 `0016`). The CPU module differs from r42's (c3
0014 to 0016). Pre-registered in `prereg/R79-r1-plain-t1-device.md`; waiting for the run. *Note 2026-12-13: R79 ran and was scored on 2026-12-04 (`reports/R79-result.md`).* Details: `memo-15-work/tom-r43-build.md`.

*Added 2026-12-13 (Annie): the sections for 0014 and 0015 were missing; backfilled from the patch files (line counts, sha256 computed 2026-12-13), the build notes and the R80 / R81 results.*

## 0014-kit-r44-r80.patch

Kit r44 (version 1.44.0+44), applied after 0013 (195 lines); same package and certificate. sha256
`4dda73b99ee602a240be52fc3b15f05fa01415b4505e41538acba9e25ee303ed` (checked 2026-12-13). Changes `lib/research.dart`, `lib/settings_screen.dart`,
`pubspec.yaml`, `test/kit_lines_test.dart`. R80's decode action: R79's design (ABBA quads, R73b's rest, touch and hold) with R1 replaced by the no-sub dot
(`VOLLIE_Q4_NOSUB=1`, c3 0017); the run builder is shared as `_runsAB`. The CPU module is r43's plus c3 0017 and 0018; `libllama.so` is r43's. Scored in
`campaigns/03-dense15-5pct/reports/R80-result.md` (no-sub adopted). Details: `memo-16-work/tom-r44-build.md`.

## 0015-kit-r45-r81.patch

Kit r45 (version 1.45.0+45), applied after 0014 (216 lines); same package and certificate. sha256
`5fb1b9e4c234343b4b3227d3c139d2fee44943be536848ef3197c26c13abdd1e` (checked 2026-12-13). Changes `lib/research.dart`, `lib/settings_screen.dart`,
`pubspec.yaml`, `test/kit_lines_test.dart`. R81's decode action: R80's design, arms base (no-sub on, the adopted default) and m17 = base + c3 0019
(`VOLLIE_Q6_H1`), 0020 (`VOLLIE_KV_LOCK`) and 0021 (`VOLLIE_KV1`); 0022 adds the `h1= kv1= fa=` markers. Scored in `reports/R81-result.md`
(the set closed by rule). Details: `memo-17-work/tom-r45-build.md`.

## 0016-kit-r46-r83.patch

Kit r46 (version 1.46.0+46), applied after 0015 (146 lines); same package and certificate. sha256
`73aa012f555d79ed305df68e2286a1d6893af366f77409ae1bdb3c0996dd18b5` (checked 2026-12-15). Changes `lib/research.dart`, `lib/settings_screen.dart`,
`pubspec.yaml`, `test/kit_lines_test.dart`. R83's model-free probe: the c3 probe runs blocks r46a, r46b, r46c0 to r46c9 with `VOLLIE_PROBE=1` and
`VOLLIE_C3_R46_PROBE=1` set only around each native call, deletes block C's `r46-scratch.bin` at the end, and gets back its kit-page button
"Run c3 probe r46 (R83: strip kernel, F, start state)". Details: `memo-24-work/tom-kit-r46.md`.

## 0017-kit-r47-autoupload.patch

*Added 2026-12-18 (Tom): this section was missing.* Kit r47 (version 1.47.0+47), applied after 0016 (296 lines); same package and certificate. sha256
`33f20cc6cf64fc21530db80fc36abe4b7670da469f4e0a7b0bddc2334107fec2` (2026-12-15). Kit r46's measurement unchanged plus the automatic upload of the c3
probe report to the private HF repo `HoeioUser/vollie-results` as `r83/<report name>` after the last block (`lib/hf_upload.dart`; token compiled in
only from `HF_RESULTS_TOKEN`, never in a file). Details: `campaigns/03-dense15-5pct/reports/memo-24-work/tom-kit-r47.md`.

## 0018-kit-r48-r84.patch

Kit r48 (version 1.48.0+48), applied after 0017 (168 lines); same package and certificate. sha256
`8c59dc4d82057c67718b52f8dddc2c476514c83db5fef5aa773dc3fe51e2cc05` (2026-12-18). Changes `lib/research.dart`, `lib/settings_screen.dart`, `pubspec.yaml`,
`test/kit_lines_test.dart`. R84's model-free probe (`prereg/R84-probe-lane-v2.md`): the c3 probe runs blocks r46a and r46b only (block C dropped,
owner 2026-12-18) with `VOLLIE_PROBE=1`, `VOLLIE_C3_R46_PROBE=1`, `VOLLIE_C3_R46_V2=1` and `VOLLIE_C3_GPU_CAP_MS=16` set only around each native call
(r46b's child inherits the last two through c3 0029); the report is `vollie-c3probe-r48-<time>.json` (kit field r48) and uploads to `r84/<name>`;
kit-page button "Run c3 probe r48 (R84: strip v2, attribution, F under the cap)". Native side: c3 0029 + 0030. Details:
`campaigns/03-dense15-5pct/reports/memo-25-work/tom-kit-r48.md`.

## 0020-kit-r50.patch: kit r50 (R84 amendment 2: block C, the Q6_K output head)

On top of 0019 (kit r49, which has no README entry of its own: kit r48 + the upload token; version 1.49.0+49). sha256
`6741294107b04684383f476e3307086f8d8f17bacce943b45d5dc2711312857a` (2026-12-21). Changes `pubspec.yaml` (1.50.0+50), `lib/research.dart`,
`lib/settings_screen.dart`, `test/kit_lines_test.dart`, `tool/hf_selftest.dart`. Blocks `r46a`, `r46b`, `r84c`; `VOLLIE_C3_R84_Q6K=1` is set and
unset with the other knobs around each native call; report `vollie-c3probe-r50-<time>.json` (kit field r50), uploaded to `r84/<name>`; kit-page
button "Run c3 probe r50 (R84: strip v2, attribution, F under the cap, Q6_K head)". Native side: c3 0031. Details:
`campaigns/03-dense15-5pct/reports/memo-26-work/tom-kit-r50.md`.

## 0021-kit-r51.patch: kit r51 (R84 amendment 3: block D, the CPU b1s microbench)

On top of 0020. sha256 `9644ea344fb0227e5fac520fe62123ecf52c84e04d7dc8826be89203bbeab416` (2026-12-22). Changes `pubspec.yaml` (1.51.0+51),
`lib/research.dart`, `lib/settings_screen.dart`, `test/kit_lines_test.dart`, `tool/hf_selftest.dart`. Blocks `r46a`, `r46b`, `r84c`, `r84d`;
`VOLLIE_C3_R84_B1S=1` is set and unset with the other knobs around each native call; the probe dir's `r84d-image.bin` is deleted in `finally`
(the block unlinks it itself); report `vollie-c3probe-r51-<time>.json` (kit field r51), uploaded to `r84/<name>` when the build carries the
results token; kit-page button "Run c3 probe r51 (R84: strip v2, attribution, F under the cap, Q6_K head, b1s CPU)". Native side: c3 0033.
Details: `campaigns/03-dense15-5pct/reports/memo-27-work/tom-kit-r51.md`.

## 0022-kit-r52.patch: kit r52 (R86: lane parts, then b1s in real decode; one run button, one save button)

On top of 0021. sha256 `8f5a30ae1abc3e749868de8ed05c697e243d261331c7ad5cd6bd26e9020c27c2` (2026-12-23). Changes `pubspec.yaml` (1.52.0+52),
`lib/research.dart`, `lib/settings_screen.dart`, `test/kit_lines_test.dart`. The research page shows one run button, "Run R86", and one save
button, "Save R86 results (kit r52) to Downloads" (owner, 2026-12-23: older rounds' run and save buttons are gone). `r86Run`: part 1 is the c3
probe on blocks `r86k`, `r86z`, `r86p`, `r86j` (`VOLLIE_C3_R86=1` with `VOLLIE_PROBE` and the 16 ms cap around each native call; report saved
after every block). Then the cool-down gate (r16 headroom, at most 600 s, recorded as `r86.part_gate`). Part 2 is R80's run list with arms
nosub (`VOLLIE_Q4_NOSUB=1`) and b1s (+ `VOLLIE_Q4_B1S=1`, c3 0035), kind `c3_decode_r86`, saved after every run. Each part has its own prefs
key (`r86_part1_report`, `r86_part2_report`), so a fault in one keeps the other. Each part is copied to Downloads when it ends. A press first
exports every r52 report still kept (a key is deleted only after its export succeeded; a failed export stops the press); then a part 1 report
without a part 2 report means the last attempt ended in or after part 1, so part 1 is skipped and part 2's report says `part1_skipped: true`;
otherwise the round starts fresh. A user stop in part 1 exports and clears part 1. The save button exports a report only when its own `kit`
field is r52, named `vollie-c3probe-<kit>-<time to the second>.json` / `vollie-research-<kit>-<time>.json` from that field
(`Research.r86Plan`, `Research.r86FileName`, unit-tested). No upload. Native side: series `lab/c3/r52series` (kit r51's + c3 0035 + 0036). Details:
`campaigns/03-dense15-5pct/reports/memo-28-work/tom-kit-r52.md`.

## 0023 to 0029: kits r53 to r59 (one run button and one save button each)

Each applies on the one before and changes `pubspec.yaml`, `lib/research.dart`, `lib/settings_screen.dart`, `test/kit_lines_test.dart`.

| patch | kit | what | sha256 |
|---|---|---|---|
| `0023-kit-r53.patch` | r53 (R86 part 2) | the gate's status text no longer stops the decode; native libraries as r52 | `f1d16994393ff36db41736ad171e9e4bdcaaf9d128637f115db405cf055077d5` |
| `0024-kit-r54.patch` | r54 (R87) | "Run R87"; native side c3 0038, 0039 | `0345986722480bcebc56074b9b56e7619ca0101668463027abd41b21b9a14d09` |
| `0025-kit-r55.patch` | r55 (R88) | "Run R88"; native side c3 0040 | `c4f42b2f814e1fa396128f3d6fd6460f87b841be8d49a8deea4f1ebddaa64ae7` |
| `0026-kit-r56.patch` | r56 (R89) | "Run R89": part 1 probe, cool-down gate, part 2 decode T / F / J; residency of the CPU's rows at start and end; native side c3 0006, 0037, 0041, 0042 | `41336e68720dc031dd8c0bf87ab057f3693fb95a3f6cba27c1677cffa35f4f6a` |
| `0027-kit-r57.patch` | r57 (R90) | "Run R90": decode T / F / J only, no probe part; does not start below 80 % battery; native side c3 0043 | `03435f655252ab256cf9840c0cb8a26ab93de2ee2759de60cf5ac1c878b17e56` |
| `0028-kit-r58.patch` | r58 (R92) | "Run R92": part 1 kernel probe, cool-down gate, part 2 decode T / F / G; does not start below 90 % battery; native side c3 0044, 0045 | `a36abced68310d3e653221d0fc3b762cf63bae2d50343ad03f6b7e8f9273f6e0` |
| `0029-kit-r59.patch` | r59 (R93) | "Run R93": waits for a cool phone, then decode T / F / G, no probe part; stops the round when the GPU goes off or a gated run is below 1 tok/s; native side c3 0046 | `edd9cf3f6f7b4c3c866eae61e1f91ad4424187ce73de7cfcab12f925bae2f964` |
| `0030-kit-r60.patch` | r60 (R94) | "Run R94": R93's round with arms T / K / H (the KV lock without the band; K with the driver's helper threads moved); thread record in every arm; native side c3 0047 | `c6e9414c18a19982ed0f0cf95c088950a05c5a2e7e0c0ff5668d12a496650b59` |

Build hashes and run steps: section 6 of each round's pre-registration (R86 amendment 2, R87 to R90; R93, R94: section 7).
