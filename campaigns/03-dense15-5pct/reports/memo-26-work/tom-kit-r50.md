# Kit r50 for R84 amendment 2: kit r49 + c3 0031 (block C, the Q6_K output head) + app 0020 (Tom, 2026-12-21/22)

Owner's approval (2026-12-21, through the lead): add a model-free block C, the Q6_K output-head cell, to R84 and build kit r50. The cell's
design is from `memo-26-work/bonnie-b4.md` §5 (memo-19's D2 cell). Labels: *host* = this laptop (Apple M4 Pro, Apple OpenCL 1.2), function
and numerics only, and no host time means anything for the phone. *estimated* = arithmetic. Nothing here is *device*. Nothing was committed,
pushed, tagged or uploaded to `vollie-kits`. No model file was loaded. No perplexity was run (see §6, item 5).

## 1. Files and hashes (sha256)

| artifact | sha256 |
|---|---|
| `lab/dist-c3/r50/vollie-c3-probe-r50.apk` (versionCode 50, versionName 1.50.0, 16,852,290 B, package `com.insaneutils.vollie.c2`, same debug key as r48/r49) | `7a6fa26a9ee274fc2f8a747d14f80013990633a7fe27fbce510cba98b8086087` |
| `lab/dist-c3/r50/BUILD-r50.txt` (the script's record plus the redacted token line, "first 6 characters hf_HUO; value redacted") | `91e5290038c83526e6db87568ea686e2b7fa2168aae422117140077f8a773cf4` |
| `lab/dist-c3/r50/SHA256SUMS` (APK and BUILD) | `a3be9aea04a9839d44ca3aadffcfa2358b96d918fbab7d0440bd895f255ba34f` |
| `patches/llama.cpp-c3/0031-r84-q6k-head.patch` (1,080 lines, new; only `src/llama-vollie-probe.cpp`) | `5108d1eb5b1f91778fc83a4bcc84858977f2422f0a46c68645fb0887b74b7117` |
| `patches/app-c3/0020-kit-r50.patch` (169 lines, new, on top of 0019) | `6741294107b04684383f476e3307086f8d8f17bacce943b45d5dc2711312857a` |
| `tools/c3_probe_parse.py` (r48report unchanged; `r84report` and `selftest r50` added) | `83a8c603b678a536a04c9eb8c846d7b45506b64f319c52837908ad70205d1177` |
| `tools/c2_build_kit.sh` (unchanged) | `82b2b6b71f1acd212fe6e72414d78209be45e37243c1c2d6d30605a011e05a65` |
| `libllama.so` in r50 (5,109,008 B) | `b0d9fc3631f92d2a2a1192786820399e5b50367999d7ccdbf0ed25630ec21fc3` |
| `libapp.so` in r50 (8,127,408 B; carries the new token) | `074ac2678eec7c79025d50270724cd8d5d6106c4158f59ad69caac1ec42a08db` |

Kernel sources. Block C embeds upstream's files at `620d2225c` verbatim. The `r84 c src` line and the `r46 build` line print the sha256 of
the embedded text, and the *host* build printed both values below, which equal `shasum` of the files in `lab/llama.cpp-base`:

| tag | file | sha256 | upstream build options as used (vsgb=0 on the 660, R83 *device*) |
|---|---|---|---|
| `q6k2` | `ggml/src/ggml-opencl/kernels/gemv_noshuffle_q6_k_f32.cl` (31,082 B), kernel `kernel_gemv_noshuffle_q6_K_f32` | `359d4fe434287a7fda550100335a1a178a32a64d5562df5c8f306519f2187b0f` | `-cl-std=CL2.0 -cl-mad-enable ` |
| `q6k4g` | `ggml/src/ggml-opencl/kernels/gemv_noshuffle_q6_k_f32_o4.cl` (27,042 B), kernel `kernel_gemv_noshuffle_q6_K_f32_o4_global` | `b3d9b60f6673072ff5bbe9c5dfa5b1232bb33beb4ae714d5e89d34755cf12c43` | `-cl-std=CL2.0 -cl-mad-enable  -DQ6K_O4_GLOBAL` |

The R84 kernels (strip2, e62, pers2, r83m, r83) and their hashes are unchanged (§4).

Series. Kit r50's series is kit r48's (`lab/c3/r48series`) plus 0031, as symlinks in `lab/c3/r50series` (23 c3 entries). The work tree
`lab/llama.cpp-c3r84` now carries 0031, and `c2_build_kit.sh` step 1 passed (tree = HEAD + series). The r48 probe source is kept in my
scratchpad. r48's libraries stay in `lab/c3/r48libs/c`.

## 2. Native libraries against r49 (APK entries compared byte for byte)

Both APKs have the same entry list. Exactly four entries differ: `lib/arm64-v8a/libllama.so` (0031), `lib/arm64-v8a/libapp.so` (app 0020 and
the new token), `AndroidManifest.xml` (version) and `assets/flutter_assets/assets/kit_build.json`. **The CPU module
`libggml-cpu-android_armv8.2_2.so` is byte-identical to r49's** (= r46/r47/r48's, `d1fe2ed1…0556`, taken from `lab/c3/r46libs/c` as at r48). A
fresh build of it from this tree differs in 30,928 bytes, the same source-path effect as at r48 (`tom-kit-r48.md` §2). The other 13 libraries
are identical: `libggml-base`, `libggml`, the three other CPU variants, `libllama-common`, `libllamadart`, `libmtmd`, `libvollie_clc`,
`libvollie_x4c`, `libflutter`, `libdatastore_shared_counter`. Same hashes as §0 of the prereg.

Build (r48's command, with the r50 series, at most 4 parallel jobs, memory free 69 to 77 % throughout):
```
CMAKE_BUILD_PARALLEL_LEVEL=4 sh android/build_cpu.sh lab/llama.cpp-c3r84 lab/c3/r50libs/fresh     # libllama.so from here
# lab/c3/r50libs/c = r50libs/fresh/libllama.so + r46libs/c/libggml-cpu-android_armv8.2_2.so
HF_RESULTS_TOKEN=<new token, env only> LIBS_FROM=lab/c3/r50libs/c APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" \
  sh tools/c2_build_kit.sh lab/llama.cpp-c3r84 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe lab/c3/r50series
```
Logs: `lab/c3/r50libs-build.log`, `lab/c3/r50-kit-build.log`. Token check: the new token's prefix occurs in r50's `libapp.so` and the revoked
token (`hf_erd…`) does not. Neither occurs in `BUILD-r50.txt`, the build log or `kit_build.json`. The old token was never used: nothing was
built before the lead's correction.

## 3. Block C as the app runs it (block `r84c`, after r46a and r46b, behind the app's r16 gate)

- **Knobs.** The app sets `VOLLIE_C3_R84_Q6K=1` with the other four knobs around each native call and unsets it afterwards and in `finally`.
  The probe runs `r84c` only with `VOLLIE_PROBE` set and `VOLLIE_C3_R84_Q6K` exactly `1`; otherwise it returns -1. r46a and r46b do not read
  this knob. The cap is r84's `VOLLIE_C3_GPU_CAP_MS=16`.
- **Builds.** Both kernels go through r46's `build()` (clc child, -cl-opt-disable retry), now with upstream's option strings. Lines:
  `r84 c src` (file, bytes, sha256), `r46 build kern=q6k2|q6k4g …` (compile status, `build_err`, sha256, opts) and `r46 buildlog/loadlog`
  (the compiler's text, when there is any). `r84 c kinfo kern= built= wg_max= private_b= local_b=`. A kernel that does not build, or has
  `wg_max` < 256, prints `r84 c void kern= reason=compile|wg_max`. All of its cells are void and the other kernel goes on.
- **Weights (synthetic, no model).** These are ggml `block_q6_K` (210 B per 256 weights): random ql/qh bytes, random int8 scales, and fp16
  `d` from N(0, 1e-3), with seeds 8400/8401/8402. They are converted on the CPU exactly as upstream's `set_tensor` does for the Adreno path:
  `kernel_convert_block_q6_K_noshuffle`, then `transpose_2d_as_16b` (ql), `transpose_2d_as_8b` (qh), `transpose_2d_as_16b` (s, d). The ql
  and qh image views (CL_R CL_FLOAT and CL_R CL_HALF_FLOAT, width rows x 4096 / 8) and the activation image (RGBA float, width 1024) match
  upstream's. Activation: N(0,1), `xin(4096, 1)`.
- **Cells, in run order.** Per subject, the full head first, then the share. Per rows value, `q6k2` then `q6k4g`:

  | v | vocab x hidden | rows: full | rows: GPU share 0.58 (memo-26 §4 centre, rounded to 128) | upstream route (full / share) | Q6_K MB read per launch (full / share) |
  |---|---|---|---|---|---|
  | yi | 64,000 x 4,096 | 64,000 | 37,120 | q6k4g / q6k4g | 215.0 / 124.7 |
  | llama2 | 32,000 x 4,096 | 32,000 | 18,560 | q6k2 / q6k2 | 107.5 / 62.4 |
  | deepseek | 102,400 x 4,096 | 102,400 | 59,392 | q6k4g / q6k4g | 344.1 / 199.6 |

  The route is upstream's choice at base for that many rows: `o4_global` when rows ≥ 32,768 and rows % 4 = 0, otherwise the two-row
  kernel. The lines carry it as `route=1|0`. Both kernels run on every row count, so 12 alone cells and 6 beside cells.
- **Per cell.**
  1. `r84 c pf`: r46's `preflight()` over a column prefix (`ne00` 32, then 256 if the stage-1 projection lies between the cap and 16 x the
     cap). Projection = time x 4096 / `ne00`. The prefix reads a smaller slice of the same buffers, all in bounds. `trip=1` means the cell is
     void and is not launched at full size (`r84 c cell … void=1`; at the share also `r84 c side … skipped=void`).
  2. `r84 c num`: one full launch (2 s deadline), read back, compared with **ggml's `dequantize_row_q6_K` + a float64 dot** over the same
     rows. Fields: `ref_rms`, `max_abs` = max |y − ref|, `max_rel_rms` = max_abs / RMS(ref) (the same measure as A's 1e-4 rule),
     `tol_rms` = 2^-11 = 4.883e-4, `nbad` = elements with |y − ref| > 2^-11 x RMS(ref) or not finite, `nnan`, `diff_vs_q6k2` (bitwise
     differing elements of q6k4g against q6k2 on the same rows; -1 for q6k2), `ok` = 1 if there was no launch error and nbad = 0.
     Tolerance reasoning: the kernels compute in fp32 from exactly representable inputs. The expected error is about 1e-6 of RMS, and the
     *host* stand-in kernel gave 1.2e-5 to 1.6e-5. 2^-11 is the fp16 rounding step at RMS, so it catches layout or kernel faults and
     nothing smaller.
  3. `r84 c cell`: r46's `timed2`: 20 warm-up + 200 timed launches in batches of floor(cap / projection) (1 to 20) per host wait. Each wait
     has a 2 s deadline, and every launch's device time is checked against the cap. The lines' `q6_mb` field is in MiB (2^20 B);
     `gbs` uses bytes. Fields: `dev_us_p50`, `dev_us_mean`, `wall_us`
     (batched, host waits included), **`gbs` = Q6_K bytes of the rows read / `dev_us_p50`** (bytes = rows x 4096 x 210 / 256, the GPU's
     copy of the head rows; the activation is not counted), `batch`, `max_us`, `trip`, `hang`, `void`, clocks (`clk46`: policies, GPU clock,
     `thermal_pwrlevel`, headroom).
  4. `r84 c side` (share rows only, if the alone cell is not void): beside four K1 threads on cpus 4 to 7 reading A2's 1 GB arena. The
     feeder runs on cpus 0 to 3, queues `batch` launches per wait, and has a deadline and a per-launch cap check. 1 s warm-up, 10 s
     measured. Fields: `gpu_gbs` = launches x bytes / 10 s wall (A2's method; host waits included), `gpu_dev_us_p50` and `gpu_dev_gbs`
     (bytes / device p50 during the window), `cpu_gbs` (K1 touched bytes, as A2), `sum_gbs`, per-thread fields, `max_us`, `trip`, `hang`,
     `void`, clocks. A trip or a launch error ends that window early (`void=1`).
- **Safety.** No dispatch runs at full size unless its projection is within the cap, and every wait has a 2 s deadline. A missed deadline
  prints `r84 c hang at=pf|num|cell|side …`, stops the block (`r84 c hang block_stopped=1`) and returns. A trip voids only that cell. The
  app's 600 s block limit still applies.
- **Order of memory use** (*estimated*, phone): per subject, the canonical head (up to 344 MB for DeepSeek), a converted copy and the GPU
  buffers. The canonical head is freed before the share's beside cell. Peak about 1.0 to 1.4 GB (*host* RSS of the whole block: 1.23 GB).

## 4. Host checks (*host*)

| check | result |
|---|---|
| knob unset (`VOLLIE_C3_R84_Q6K` absent) | `r84c -> -1`; with `VOLLIE_PROBE` unset, -1 as before |
| A/B untouched | Source diff r48 → r50: two changed lines in `build()` (optional `opt`, default `OPT46`), the `known` list, the knob check and the dispatcher line; everything else is added. r46a with v2 unset, r46a + r46b with v2 set, and the same with the r84 knob set, all run on a r48-source build and on the r50 build of the same build directory: every deterministic line (build lines with the five R84 hashes, `a num` x 36, `a kinfo`, `a v2`, `a setup`, `b v2`, `b setup`, timings stripped) is identical. v2-unset `num` lines are identical to kit r46's host gate file `memo-24-work/tom-r46-host-r46a.txt`. r46b's child (`r46b_c`) was not run here: on the host its `libvollie_x4c.so` is missing (`rc=-1000`, the same on both builds), and its code is unchanged |
| upstream Q6_K kernels on the host | Do not compile: Apple OpenCL 1.2 has no `cl_khr_subgroups` (`get_sub_group_local_id` undeclared, `build_err=-11`). That exercises the compile-failure path: `r84 c void kern=q6k2/q6k4g reason=compile`, and the block goes on. No host OpenCL exists that can run them (no PoCL here), so **kernel numerics are not checked on the host** |
| conversion against the kernel's reading (CPU self-check) | A host-only scalar emulator of the two-row kernel's texel arithmetic (`gid_s`, `k`, `line_stride_a`, `block_stride_a`, the macros' bit fields, scales and `d`) over the converted buffers, against ggml's dequantize in float64: `max_rel` 1.73e-7 to 1.75e-7 on all six row counts (the float32 rounding of the emulator's output). o4_global uses the same layout and texel arithmetic with paired `gid_a`/`gid_b` |
| pipeline (stand-in kernel, host-only, never in a kit) | Same buffers, layout and argument slots: `nbad=0` on all 6 row counts, `max_rel_rms` 1.15e-5 to 1.63e-5. pf, timed, side, clocks and every line type print. Block time 43 s |
| cap paths | cap 60 µs: stage 2 runs on every cell, all trip at pre-flight, `void=1`, no full launch, block returns (3 s). Cap 2 µs: trips at stage 1. The in-run trip comes from `timed2` (shown at r48). The side window's own trip and every `hang` path are **not exercised** on the host |
| parser `--selftest` | `selftest r72 ok` … `selftest r48 ok`, `selftest r50 ok`, `selftest ok`. r50's synthetic report: block r84c changes no other line of the report (meta and gate lines aside), plus the cap-void, wrong-numerics and hang variants |
| parser, absent block | Output byte-identical to the committed parser's on R83's device file and on the r35, r37 and r38 device files |
| `flutter test` | 47 passed (`kit_lines_test`: blocks `['r46a', 'r46b', 'r84c']`, cap 16, report kit r50, kit/app r50 / 1.50.0+50, upload dir r84) |
| `flutter analyze lib` | 7 issues, the same as r48/r49 (none new) |
| `dart run tool/hf_selftest.dart` (new token, env only) | upload `r84/selftest-2026-12-21T1501.json`: ok; delete: HTTP 200 |
| perplexity identity | **not run** (see §6, item 5) |

## 5. App (0020) and parser

- App 1.50.0+50, kit r50, `c3ProbeKit = 'r50'`, upload dir `r84`. The report file is `vollie-c3probe-r50-<time>.json` (kit field r50) in
  Downloads, also uploaded to `HoeioUser/vollie-results` `r84/<name>`. The kit-page entry is **"Run c3 probe r50 (R84: strip v2, attribution,
  F under the cap, Q6_K head)"**; without a session label it reads "Run c3 probe r50: choose the session label first". The other kit-page
  labels changed from r49 to r50. The report's `design` field describes block C.
- Parser: `r84report` prints block C (power state, info, setup, kernel hash / built / private_b, a per-cell table with status `ok`,
  `VOID (block|kernel|cap|hang)` or `WRONG (numerics)`, then per subject the upstream-route cell at the share: alone GB/s, beside GB/s, CPU,
  sum). It scores nothing: the pass and kill lines belong in amendment 2. The parser picks R84 A/B by `a_v2`/`b_v2`, so a kit field of r50
  needs no other change.

## 6. For the lead (amendment 2)

1. **Build under test:** APK `7a6fa26a…8087`, BUILD `91e52900…4cf9`, SHA256SUMS `a3be9aea…a34f`, patches 0031 `5108d1eb…7117` and
   app 0020 `67412941…857a`, parser `83a8c603…1177`. Native: only `libllama.so` changed against r49/r48 (`b0d9fc36…1fc3`). A and B's
   kernel hashes are unchanged. New build-line hashes: q6k2 `359d4fe4…0f`, q6k4g `b3d9b60f…43`.
2. **Run order and time (*estimated*):** block C runs after B, behind its own r16 gate (up to 180 s). Block C itself takes about **2 to 4
   min**: data generation and conversion 10 to 20 s; two clc compiles; alone cells about 19 s at 24.5 GB/s (215 + 125 + 108 + 62 + 344 + 200
   MB per launch x 220 x 2 kernels), about 31 s at 15 GB/s; six beside windows of 11 s plus the 1 GB arena fill each (about 75 to 85 s).
   Total R84 run: §2's 5 to 12 min + up to 3 min gate + 2 to 4 min, so **about 8 to 19 min**. Memory peak about 1.0 to 1.4 GB
   (*estimated*), under §2's 1.5 GB.
3. **The cap decides the full-head cells:** DeepSeek's full head (344 MB) fits 16 ms only at ≥ 21.5 GB/s, and Yi's (215 MB) at ≥ 13.4 GB/s
   (*estimated*). Below that they trip at pre-flight and are void by design. The share cells fit 16 ms down to 12.5 GB/s (DeepSeek) and
   7.8 GB/s (Yi). Memo-26's floor case, 8.6 GB/s, would therefore void the DeepSeek share cell as well. Suggest: void, not kill, as R84 §5.
4. **Lines the amendment needs (yours to set):** the correctness rule (my proposal: a cell is valid only with `ok=1`, i.e. nbad = 0 at
   2^-11 x RMS, and `max_rel_rms` ≤ 1e-4 as in A). Whether a compile failure of upstream's kernel on this driver (E031.38, older than the
   compilers upstream tested) is a result in itself (it would decide P7's form). Which GB/s is scored: alone `gbs` on the upstream route at
   the share, or beside `gpu_gbs` / `gpu_dev_gbs` (memo-26: 5.7 GB/s for DeepSeek's 12, 15 GB/s for "within 0.1 tok/s of the centre"). Note
   that `gpu_gbs` beside includes host waits, as A2's does.
5. **Perplexity identity not run.** No model file was to be loaded, and 0031 changes only `src/llama-vollie-probe.cpp`, which no graph
   calls. The CPU module is r48's byte for byte, and `libllama.so` differs only by that file. The rule asks for per-chunk perplexity at
   `-ub 1`, `-ub 32`, `-b 512`. If you want it formally, it is `memo-25-work/tom_r84_ppl.sh` on a host build of this tree (Llama-2 Q4_0, 10
   chunks, every knob unset) against `lab/c3/logs/r48/`, a run for the owner's laptop or a session that may load a model.
6. Not exercised anywhere yet: the hang paths, the side window's trip, and both kernels on the 660 (compile, private memory, speed). These
   are the device's to answer.
7. Disk: about 96 GB free. `lab/c3/r50libs/fresh` (the fresh build, about 7 MB) is kept for the record.
