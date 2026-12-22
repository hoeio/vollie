# Kit r51 for R84 amendment 3: kit r50 + c3 0033 (block D, the CPU b1s microbench) + app 0021 (Tom, 2026-12-22)

Owner's approval (2026-12-22, through the lead): pre-register the b1s phone microbench and put it in the next kit. Block D's kernels are
`tools/c3_b1s_bench.c` (`tom-b1s.md`), its cells are the lead's list (memo-27 §6). Labels: *host* = this laptop (Apple M4 Pro), function and
numerics only; no host time is a phone number. *estimated* = arithmetic. Nothing here is *device*. Nothing was committed, pushed, tagged or
uploaded (neither `vollie-kits` nor `vollie-results`). No model file was loaded, no perplexity was run.

## 1. Files and hashes (sha256)

| artifact | sha256 |
|---|---|
| `lab/dist-c3/r51/vollie-c3-probe-r51.apk` (versionCode 51, versionName 1.51.0, 16,869,822 B, package `com.insaneutils.vollie.c2`, same debug key as r48 to r50) | `28db682e63e3fe56e157ea5854ca368fa76a9a633757b3e0c1794f579fe64020` |
| `lab/dist-c3/r51/BUILD-r51.txt` (the script's record plus the token line: **no token**, see §5) | `dc53280a44eab7da5a9ee8a45fe0f3f103c6ed812f8e85765bd86313dc7c5fd7` |
| `lab/dist-c3/r51/SHA256SUMS` (APK and BUILD) | `ad85698168b833576934edbc4ee1e7a8c6c530580a947a463ed9e91a94dd1464` |
| `patches/llama.cpp-c3/0033-r84d-b1s.patch` (431 lines, new; only `src/llama-vollie-probe.cpp`) | `2ea149dfe014b62d769257af429c5773376b1e8ef220a3e8b235256c36dc0625` |
| `patches/app-c3/0021-kit-r51.patch` (177 lines, new, on top of 0020) | `9644ea344fb0227e5fac520fe62123ecf52c84e04d7dc8826be89203bbeab416` |
| `tools/c3_probe_parse.py` (additive: `r84dreport`, `r51lines`, `selftest r51`) | `9839d870cc3e4f4652589ca5492f0c7312f40a59531bb4119d5b659499c40eeb` |
| `tools/c3_b1s_bench.c` (unchanged; the kernels block D copies) | `2fdb48e42d480fc83c7ea5cfc1c0617e9f965cfc15492b6420469002c24c6d41` |
| `tools/c2_build_kit.sh` (unchanged) | `82b2b6b71f1acd212fe6e72414d78209be45e37243c1c2d6d30605a011e05a65` |
| `libllama.so` in r51 (0033) | `52f787276e8d5e05653b9fb04f22db4eee847704289ba0355ff1a5c6872610ef` |
| `libggml-cpu-android_armv8.2_2.so` in r51 (= r46 to r50's, taken from `lab/c3/r46libs/c`) | `d1fe2ed10f81d4b254e8575d96dc5541223c8ca9fdfe5382aa3a759904a30556` |
| `libapp.so` in r51 (app 0021, no token) | `c70949c176f93552f0a705323cc9fa9904b03a10e68b43574f147dcf4f2a98e9` |

Series: kit r50's (`lab/c3/r50series`) plus 0033, as symlinks in `lab/c3/r51series` (24 c3 entries). 0032 (P1) is **not** in kit r51.
The work tree `lab/llama.cpp-c3r84` now carries 0033; `c2_build_kit.sh` step 1 passed (tree = HEAD + series).

## 2. What differs from kit r50

- **APK entries (CRC of every entry, `unzip -lv`):** 413 entries in both; exactly four differ: `lib/arm64-v8a/libllama.so` (0033),
  `lib/arm64-v8a/libapp.so` (app 0021, and no token), `AndroidManifest.xml` (version), `assets/flutter_assets/assets/kit_build.json`. The CPU
  module and the other 13 native libraries are byte-identical to r50's. Same pattern as r49 to r50.
- **Source:** 0033 changes only `src/llama-vollie-probe.cpp`. Every line is added except the dispatcher's `known` list (one line, `"r84d"`
  appended). Added: namespace `r46::d84` and `r46::r84d()` after `r84c()`, one knob check and one dispatch line.
- **App 0021:** version 1.51.0+51, `kit`/`c3ProbeKit` r51, `c3Blocks = ['r46a', 'r46b', 'r84c', 'r84d']`, `VOLLIE_C3_R84_B1S=1` set and unset
  with the other four knobs around each native call and unset in `finally`; `finally` also deletes `<probe dir>/r84d-image.bin` (the block
  unlinks it itself right after mapping; this covers a crash during the write); kit-page entry "Run c3 probe r51 (R84: strip v2, attribution,
  F under the cap, Q6_K head, b1s CPU)"; report `vollie-c3probe-r51-<time>.json` (kit field r51); upload dir `r84` unchanged; the report's
  `design` field describes block D; other kit-page labels r50 -> r51.

## 3. Block D as the app runs it (block `r84d`, after r84c, behind the app's r16 gate)

- **Knob:** `VOLLIE_C3_R84_B1S`, exactly `1`, plus `VOLLIE_PROBE`. Otherwise `llama_vollie_probe("r84d", ...)` returns -1 and runs nothing.
  No other block reads it.
- **Kernels** (copied verbatim from `tools/c3_b1s_bench.c`, C++ spelling `__restrict`, `b1s_body` as a template on BAD):
  `stock` = `ggml_vec_dot_q4_0_q8_0`'s NEON + dotprod branch and scalar tail; `nosub` = 0017's kernel and `ggml_vollie_q4_nosub_prep`;
  `b1s` = memo-27 §3 with the `asm` pin; controls `bad_m`, `bad_o`; `read` = a NEON byte sum of the same row bytes. They are embedded
  copies in `libllama.so` (built with `-march=armv8.2-a+dotprod+fp16`, the probe's flags), not calls into the CPU module.
- **D-ID** (1 line, `r84d id`): pinned to cpu 4. Magic convert over all 8,388,609 integers in [-2^22, 2^22] plus the two outside edges;
  then **100,000 rows**: 26,000 at the fixed widths 32, 64, 96, 128, 160, 192, 224, 4096, 11008, 14336, 14304, 14272, 4128 (2,000 each;
  every nb mod 4), then random widths 32 to 14,336; the 6 x 4 x 6 x 6 scale / nibble / activation mode grid of `tom-b1s.md` §1 (fixed seed).
  Fields: `d_id_rows`, `d_id_mis_nosub`, `d_id_mis_b1s`, `mis_bad_m`, `mis_bad_o` (must be > 0), `rows_4096`, `rows_11008`, `max_lane`,
  `magic_mis`, `magic_edge_fails` (1 = the outside values fail, as they must), `ok`, `d_thr`, `secs`. Up to 3 `r84d id mismatch` lines.
- **D-HOT** (cpu 4, then cpu 7; one thread): 64 x 4096 Q4_0 (147.5 kB + 4.25 kB activation = 148.2 kB, L2-resident on both cores), realistic
  scales (0.001 to 0.011), prep once outside the timing. After `ramp()` (0.5 s + up to 4 s until `scaling_cur_freq` = `scaling_max_freq`),
  200 b1s passes calibrate `passes` = max(200, 0.1 s / one b1s pass), fixed for that cpu. **6 positions per cpu in the order stock, nosub,
  b1s, b1s, nosub, stock; each 2 warm-up + 11 timed reps of `passes` passes** (so >= 1.3 s per position for b1s, longer for the others).
  Per position line `r84d hot cpu= pos= kern=`: `d_hot_ns_blk` (median of the 11 reps, ns per 32-weight block), `ns_min`, `ns_max`,
  `ns_reps` (all 11), `mhz_before`, `mhz_after` (policy `scaling_cur_freq`), `mhz_range=lo..hi,n=` (sampled every 50 ms from a thread on
  cpus 0-3 during the position), `cap_before`, `cap_after` (`scaling_max_freq`), `cell_s`, `passes`, **`d_thr=start>end`**
  (`sched_getcpu()` at the start and end of the position) and `off_reps` (timed reps that ended off the pinned cpu). Per cpu and kernel
  `r84d hot sum`: `d_hot_ns_blk` = median of the 22 timed reps of both positions, `mhz_mean` (the four before/after readings), `cyc_blk` =
  ns x MHz / 1000, `id` (the three kernels' 64 outputs memcmp-equal). 12 positions in all.
- **D-COLD:** image `r84d-image.bin` in the probe dir: 22 copies of 11008 x 4096 Q4_0 (fresh random bytes per copy, realistic scales),
  **557,973,504 B**, written, `fsync`, then `posix_fadvise(POSIX_FADV_DONTNEED)` (drops the file's clean pages without root; recorded as
  `fadvise_dontneed`, 0 = done), `mmap(PROT_READ, MAP_SHARED)`, closed and unlinked. Refuses with `r84d cold error=free_storage` below
  image + 0.5 GB free. Four workers pinned to cpus 4, 5, 6, 7 take 16-row chunks of the 242,176 rows from one shared atomic counter (one
  activation vector, per-thread prep once per pass); the caller, pinned to cpus 0-3, starts each full pass over the image and waits.
  Line `r84d cold first`: the first pass after the drop (read kernel; touches every page): `d_cold_first_gbs`, `secs`, `majflt`, `minflt`,
  `d_thr`. Then **8 cells in the order read, stock, nosub, b1s, b1s, nosub, stock, read, each 1 s of warm-up passes and then whole passes
  until >= 3 s and >= 3 passes**. Fields per cell (`r84d cold pos= kern=`): `d_cold_gbs` (passes x image bytes / wall), `passes`, `secs`,
  `cap4_s`, `cap7_s`, `cur4_s`, `cur7_s` (MHz, sampled at the start, about once a second and at the end), `ddr_cur_freq` (raw value of the
  node named on the image line as `ddr_node`, or `null`), `mhz_range` (policies 0/4/7 after every pass), `majflt`, `minflt`, **`d_thr`**
  (per thread `start>end`, start = the first measured pass, end = the last), `id_vs_stock` (memcmp of all 242,176 outputs against the
  stock cell at pos 1; -1 for read). DDR node: `/sys/devices/system/cpu/bus_dcvs/DDR/cur_freq`, `/sys/class/devfreq/ddr/cur_freq`, else the
  first readable `/sys/class/devfreq/*ddr*/cur_freq` (case-insensitive); on SD888 those devfreq nodes are bandwidth votes, not the DDR
  clock, so a value there is labelled by its node name and must not be read as MHz without checking.
- **Other lines:** `r46 therm blk=r84d when=before|after` (as every r46/r84 block), the `hdr` lines, `r84d end s=`. Live tee file
  `x4-live-r84d.txt`. The block always returns; an error line ends only the cell it is in.
- **Time (*estimated*):** D-ID 3 to 10 s (host 1.1 s); D-HOT about 10 to 15 s per cpu (ramp up to 4.5 s; positions about 1.3 / 1.7 / 2.5 s
  for b1s / nosub / stock at the A78 count ratios 3.375 / 4.5 / 6.5); D-COLD about 40 to 50 s (write 1 to 5 s, first pass 1 to 5 s, 8 x
  at least 4 s). Block D about 1 to 1.5 min, plus up to 180 s of gate. Host run of the whole block: 53.5 s.
- **Memory (*estimated*):** 558 MB of file-backed page cache (reclaimable, not anonymous), a 25 MB write buffer freed before the mapping,
  4 x 0.97 MB outputs. No model loaded.

## 4. Host gates (*host*)

| gate | result |
|---|---|
| knob unset, `0`, `yes` | `r84d -> -1` each; with `1` the block runs |
| D-ID on the M4 (native AArch64, the probe's code) | `d_id_rows=100000 d_id_mis_nosub=0 d_id_mis_b1s=0`, controls 42,902 / 30,488 mismatches (caught), `max_lane=8192`, `magic_mis=0`, `ok=1` |
| D-HOT / D-COLD outputs | `id=1` on both cpus; `id_vs_stock=1` in all six kernel cells |
| D-HOT cell length | b1s position 1.26 s (*host*); the rule is per cpu, so it holds on the phone by construction (`cell_s` is printed) |
| D-COLD passes | 413 to 744 per cell on the host; the `>= 3 passes` floor is in the loop condition |
| kit's b1s assembly (the probe object built with the kit's Android toolchain and flags, `llvm-objdump`) | main loop 0x50 to 0x120, 53 instructions per 4 blocks = 13.25 per block (= `tom-b1s.md` §2): `LDURH` x2 + `LDRH` x2, `ORR x, x, x, lsl #16/#32/#48` x3, `FMOV d, x` x1, `FCVTL` x1, `FMUL` x1, 8 `SDOT`, 4 `FADD` (the FSUB as `FADD -12582912.0`), 4 `FMLA` by element; **no `SCVTF` and no `LD1 {v.h}[k]` lane load anywhere in `dot_b1s`** (the scalar tail is a call). `dot_nosub` keeps 2 SCVTF, `dot_stock` 3 (as expected) |
| that object's code is what ships | the bytes of `dot_b1s` from offset 0 to the tail call (0x208 B) occur exactly once in the kit's stripped `libllama.so` |
| A, B, C unchanged | r46a with `VOLLIE_C3_R46_V2` unset, run on the r51 host build with the r84d knob unset and set: the 24 `r46 a num` lines are identical to kit r46's host gate file `memo-24-work/tom-r46-host-r46a.txt` both times. r84c with the r84d knob unset and set: the 23 deterministic lines (src, build, kinfo, setup, emu, num) are identical apart from the compile time `s=`. r46b's child is not runnable on the host (as at r50). The source diff (§2) adds no line to r46a/r46b/r84c code |
| parser | `--selftest`: all earlier selftests and `selftest r51 ok` (block r84d changes no other line of the report; off-core position -> `VOID (off-core)` and its ratio `-`; a b1s mismatch -> `NOT SHOWN`). Output byte-identical to the r50 parser on all 11 device `c3probe` files in `reports/device/`. On the host run's lines every cell reads `VOID (off-core)` (macOS has no `sched_getcpu`, `d_thr=-1>-1`), as designed |
| `flutter test` / `flutter analyze lib` | 47 passed / 7 issues, the same as r50 |
| perplexity identity | **not run**: 0033 changes only the probe file, which no graph calls; the CPU module is r50's byte for byte |

**Host numbers for the record (*host*, M4, relative only, not a phone number):** D-HOT ns per block stock 0.694, nosub 0.578, b1s 0.534
(b1s / nosub 0.92), the same as `tom-b1s.md` §3.

## 5. Not checked on the host, and open points

1. **No upload token in this build.** `HF_RESULTS_TOKEN` was not set in my session, so r51's `libapp.so` carries none: the app will say it
   has no token and save the report only to Downloads. For automatic upload to `HoeioUser/vollie-results` `r84/`, rebuild with the token in
   the environment only (same tree and libraries, so only `libapp.so`, the APK and the BUILD/SHA256SUMS hashes change; §6 of the prereg must
   take the rebuilt hashes):
   ```
   HF_RESULTS_TOKEN=<results token, env only> LIBS_FROM=lab/c3/r51libs/c \
     APP_SERIES="$(cd patches/app-c2 && ls 00[01][0-9]-kit-r[12][0-9].patch | sed 's#^#patches/app-c2/#' | tr '\n' ' ')patches/app-c3" \
     sh tools/c2_build_kit.sh lab/llama.cpp-c3r84 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe lab/c3/r51series
   ```
   then copy to `lab/dist-c3/r51/` as above, add the redacted token line to BUILD-r51.txt and redo SHA256SUMS. `dart run
   tool/hf_selftest.dart` (token in env) checks the upload.
2. Thread placement, `scaling_cur_freq` / `scaling_max_freq` reads, the DDR node, `posix_fadvise` (Linux only) and the flash write: the
   host has none of them; they print -1 / `none` / `null` here. First exercised on the phone.
3. D-ID on the A78 itself: the host check runs the same instructions natively (M4); the phone's own D-ID cell is that check.
4. **Prereg wording to check (lead):** §1 asks D-HOT cells of at least 1 s: the kit's unit is a position (2 warm-up + 11 timed reps), at
   least about 1.3 s for b1s by calibration; `cell_s` per position is printed so the rule can be checked. §1 asks "every page touched once
   before the first timed cell": the `cold first` pass does that (after the page-cache drop). The D-HOT `d_hot_ns_blk` per position is the
   median of 11 reps; per cpu and kernel the parser and the `hot sum` line give the median of all 22.
5. Disk: about 70 GB free. `lab/c3/r51libs/fresh` (the fresh build) and `lab/c3/r51libs/c` are kept; logs `lab/c3/r51libs-build.log`,
   `lab/c3/r51-kit-build.log`.
