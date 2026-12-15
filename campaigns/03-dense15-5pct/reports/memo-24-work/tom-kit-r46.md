# Kit r46 for R83 (Tom, 2026-12-15)

Pre-registration: `prereg/R83-probe-lane.md` (final at 082b309). This file is the record the prereg's §0 calls
`tom-r46-build.md` (the lead's brief named it `tom-kit-r46.md`; same content). Every timing below is *host* (Apple M4 Pro,
Apple OpenCL 1.2) and only shows that the code runs; no host number is a phone number. Not uploaded, not committed.

## Hashes for §0 / §8 (sha256)

| artifact | sha256 |
|---|---|
| `lab/dist-c3/r46/vollie-c3-probe-r46.apk` (versionCode 46, versionName 1.46.0, package `com.insaneutils.vollie.c2`, same debug certificate as r45) | `edd5ca5692e2194781dae222bc33fe0523120a489b447306ae783ac08340d0b8` |
| `patches/llama.cpp-c3/0027-r46-lane-probe.patch` (841 lines) | `abe4bf9d26201a7a67455a6ebf9fe2de3862ade20bfd8daa03e84b828fa79dd2` |
| `patches/app-c3/0016-kit-r46-r83.patch` (146 lines) | `73aa012f555d79ed305df68e2286a1d6893af366f77409ae1bdb3c0996dd18b5` |
| strip kernel `memo-23-work/tom_t32_strip.cl` (3,345 B, unchanged since T32) | `4f83a0a913c7bc2f9e21dc5a5fb223aa4d5c8135b75bdb962bcd631f0d717b9c` |
| E6 kernel `memo-24-work/tom_r46_e6.cl` (3,759 B) | `b356af4c8b43349d211edd95966d9007c540d221646a1e12a70015806afa6663` |
| persistent kernel `memo-24-work/tom_r46_pers.cl` (6,025 B) | `8bd8b1b12138cc9fae0b301836b8d10d6d4f652c871e8f90f1081e76e367f6ba` |
| `tools/c3_probe_parse.py` (with `r46report`) | `edb23bf88a13982524648c778044710ec47488d35edecc3e33773b4b3d3b860d` |
| `lab/dist-c3/r46/BUILD-r46.txt` | `3e63cd942fe87595133f304ec9a44bbbafa2adf2cbf9436c0c3c8db7f3155df1` |
| `lab/dist-c3/r46/SHA256SUMS` | `c034e83eed896fc98ea8ba7a6871b3a8c42d51eb3e84c4466c98a9165e4177f7` |
| `libllama.so` in the APK | `9a4f25667ce38ba7a3b7417733be68d3a587d9e1eb047579e816f3d32f0013d5` |
| `libggml-cpu-android_armv8.2_2.so` in the APK | `d1fe2ed10f81d4b254e8575d96dc5541223c8ca9fdfe5382aa3a759904a30556` |

The kernel sources are embedded verbatim in the probe; every `r46 build` line prints the sha256 of the source it compiled,
so the device report confirms the three kernel hashes above.

## What was built

- **Runtime series** (`lab/c3/r46series`): r45's list (c3 0001 0002 0003 0005 0007 0008 0009 0010 0012-0022) + **0027**, on
  patches/llama.cpp 0001-0003 and c1-olmoe 0001-0012, base 620d2225c. 0027 changes only `src/llama-vollie-probe.cpp`.
  Tree `lab/llama.cpp-c3r46` (fresh clone; `tools/c2_build_kit.sh` checked it file by file against the series).
- **Knob:** the blocks `r46a`, `r46b` (child `r46b_c`) and `r46c0`-`r46c9` run only when `VOLLIE_PROBE=1` **and**
  `VOLLIE_C3_R46_PROBE=1`; otherwise `llama_vollie_probe` returns -1 for them (checked on the host: rc=-1). No graph calls
  the probe.
- **Block A** (`r46a`): row kernel (upstream's, via libvollie_clc.so as in R74-R76), T32 strip kernel at keep 1.0 and 0.6,
  E6 strip-scales kernel at keep 1.0 and 0.6; shapes 11008x4096 and 4096x11008; Q4_0 from a fixed seed; inputs N(0,1)
  seeds 1-3; TEAL's kept set; 20 copies; 20 warm-up + 200 timed launches with profiling events and wall clock; two passes
  (order row s10 s06 e10 e06, then reversed). Numerics lines: `diff_vs_row` (strip 1.0), `diff_vs_strip` (E6 at the same
  keep), `max_err_rms` (as the prereg writes it) and an added `max_err_hw_rms` (see deviation 3). **A2:** strip at keep 0.6
  beside four CPU threads on cpus 4-7, 10 s, 1 GB anonymous arena.
- **Block B** (`r46b`, run in the child process): 32 groups (two shapes alternating, keep 0.6) in one persistent launch of 11
  work-groups that claim 512-row tiles through an atomic counter; at each group boundary the last finisher raises the done
  counter in fine-grain SVM (C11 atomics, `memory_scope_all_svm_devices`, the mode that worked in R75); a joiner on cpu 7 sets
  the go flag. Also 32 ordinary launches with the host waiting on each (launcher on cpu 4, Flush + event spin), and the
  no-wait persistent form. Ten repeats, orders LPN / NPL / PLN. Watchdog: 2 s, sets the abort flag; the kernel also has a
  poll cap. Lines carry `jf_us`, `rf`, `diff_pers`, `diff_nowait`, `wd_*`, `exit_*`.
- **Block C** (`r46c0`-`r46c9`, arms W P P W W P P W W P): 59 GPU copies of the 11008x4096 strip matrix (1,427 MiB = 1.50 GB),
  a 2.2 GB scratch file `r46-scratch.bin` (932 K1 matrices of 1024x4096, made once, `mmap` read-only), a 110 MB anonymous KV
  buffer (220 slices of 512 KB). 188 load passes (strip kernel over a GPU slice + four CPU K1 threads on a file slice; pass p
  writes slice p; P re-reads all earlier slices, W none), pass size calibrated over the first 10 passes to 68.6 ms
  (12.9 s / 188), then 32 decode passes reading the whole KV buffer. 1 Hz sampler from the load start to 16.0 s: policy caps,
  current clocks, GPU frequency and maximum, `thermal_pwrlevel`. Per pass: ms, major and minor faults.
- **App** (0016): kit r46, 1.46.0+46; `c3Blocks` = the twelve blocks; `VOLLIE_C3_R46_PROBE=1` set and unset with
  `VOLLIE_PROBE` around each native call; the scratch file is deleted in the final block; button "Run c3 probe r46 (R83:
  strip kernel, F, start state)" (needs the session label, refuses a plugged charger, as the earlier c3 probe). Kit-page labels
  r45 -> r46. `flutter test`: 45 passed; `flutter analyze lib`: the same 5 warnings + 2 infos as before (none new).
- **Parser:** `r46report` scores A, A-E6, B, C as written; `python3 -I tools/c3_probe_parse.py --selftest` prints
  `selftest r46 ok` and `selftest ok`. A cap that cannot be read (-1) is not counted as a clock reading.
- **APK:** `LIBS_FROM=lab/c3/r46libs/c APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh
  lab/llama.cpp-c3r46 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe lab/c3/r46series`, libraries from
  `sh android/build_cpu.sh lab/llama.cpp-c3r46 lab/c3/r46libs/c` (NDK 28.2.13676358). Against r45's APK: 12 libraries
  byte-identical (incl. libvollie_clc.so, libvollie_x4c.so); changed libllama.so (0027), libapp.so (0016) and
  libggml-cpu-android_armv8.2_2.so. The CPU module's sources are identical to r45's; built with the tree at r45's path it is
  byte-identical to r45's except the 20-byte NT_GNU_BUILD_ID, so the shipped difference is the known source-path string effect.

## Identity (*host*, Llama-2 served Q4_0, 10 chunks, `tom_r46_ppl.sh`)

r45 sources (`build-h45`) against r46 sources with `VOLLIE_C3_R46_PROBE` and `VOLLIE_PROBE` unset (`build-h46`, the final
0027 source), `VOLLIE_Q4_NOSUB=1`, `--no-repack`, `-fa on`, q8_0 KV. **Per-chunk values identical at all three settings**
(`lab/c3/logs/r46/cmp.txt`):

| setting | chunks | per-chunk [1] ... [10] (both builds) | final |
|---|---|---|---|
| `-b 512` | 10 | 5.7842 6.3194 6.9958 7.9796 8.1223 7.9150 8.0242 8.1743 8.6467 8.9717 | 8.9717 +/- 0.50226 |
| `-ub 32` | 10 | 5.7842 6.3194 6.9958 7.9796 8.1223 7.9150 8.0242 8.1743 8.6467 8.9717 | 8.9717 +/- 0.50226 |
| `-ub 1` | 10 | 5.8076 6.3522 7.0161 8.0064 8.1424 7.9327 8.0374 8.1833 8.6556 8.9812 | 8.9812 +/- 0.50273 |

## Host gates (*host*, `tom-r46-host-*.txt`, private paths replaced)

- **A-E6 gate (§5): pass.** E6 against the plain strip kernel, same inputs: **0 differing elements in all 12 cases** (2 shapes
  x 3 seeds x keep 1.0 and 0.6).
- **B gate (§5): pass.** Persistent and no-wait against launched: **0 differing elements in all 10 repeats**, exit 32/32 both
  forms, watchdog not fired.
- A: the row kernel is not built on the host (`no_clc`, expected: it needs the Android child compiler), so strip-vs-row is not
  checked here; T32 checked it (0 differing, *host*).
- C: runs W and P complete (220 passes, samples to 16 s, sum lines); scratch file made once and reused.

## Deviations and flags for the lead

1. **A2 CPU kernel.** §2 A names "`tools/c3_k1v_bench.c` variant `k1p`". The kit runs plain K1 (`k1x<0>`, the runtime's K1
   on its own layout, the kernel B16 assumes) at keep 0.6 on 1024x4096 matrices. `k1p` is the ET22 split-plane variant and
   needs a different layout; I did not change the measurement to it. If k1p is meant literally, A2 needs an amendment.
2. **Scale values.** "fp16 scales from N(0,1)" is drawn from a sorted table of 2,048 distinct N(0,1) halves (seed 46), so the
   same scales feed the plain and the E6 kernels ("at most 2,048 distinct per tensor").
3. **The 1e-3 RMS void rule sits near the half-product rounding.** With full-mantissa scales the strip and E6 kernels' error
   against the float64 reference is 6.8e-4 to 9.3e-4 of the output RMS (*host*, all 24 cases ok=1). The same kernels against a
   reference with half-rounded weights give 2.3e-6 to 4.7e-6, so the kernels are exact up to the inherent rounding. On the phone
   (`-cl-mad-enable`, native half) the written rule may void a correct kernel; `max_err_hw_rms` is reported beside it. The
   rule is not changed here; an amendment is the lead's call.
4. **Host gates ran on Apple OpenCL 1.2** with `-DHOST_SHIM` (fp16 emulated) and `-DHOST_FLAGS` (1.x atomics, GPU self-go, no
   SVM, no CPU joiner). The kit never sets `VOLLIE_R46_HOST_TEST`; the SVM/joiner path is first exercised on the phone.
   PoCL/Docker is not installed.
5. **B shape:** 11 work-groups in the persistent grid; launcher on cpu 4, joiner on cpu 7.
6. **C load phase** ends after 188 passes, not at 12.9 s; if the phone's passes drift from 68.6 ms after calibration, `load_s`
   differs from 12.9 and is reported in the sum line. Clock window for the rule: 12.9-16.0 s after the load start (parser).
   On the host the calibration hit its upper clamp (load 6.8 s), which says nothing about the phone.
7. **A2 runs on shape 11008x4096 only** (after shape 0, seed 1).
8. **Report file name:** the app saves `vollie-c3probe-r46-<time>.json` (Downloads) and `c3probe-r46-<time>.json`; §8 step 5
   says `vollie-probe-r46-<time>.json`.
9. **Peak memory** is the prereg's (~3.9 GB, *estimated*); a free-storage check stops C with `r46 c error=free_storage` below
   2.7 GB free.
