# Kit r43 for R79 (E-T29 in real decode, T1 as a kernel cell), build notes

Tom (`claude-opus-5-5`), 2026-12-03. The owner approved R79 on 2026-12-04 ("좋습니다"). Scope: [memo-15](../memo-15-next-lever.md)
§4 (E-T29, T1), with the lead's brief. Base: kit r42 ([tom-r42-build.md](../memo-14-work/tom-r42-build.md)). Not committed, not
uploaded. Nothing ran on the phone.

**Labels.** Perplexity values and the profile times in §3 are *host* (the owner's Apple M4 Pro, relative only). Times in §5 are
*estimated* (arithmetic on R73b's *device* duration). Every other number is a hash, a byte count or a count of runs.

## 1. What was chosen, and why

- **E-T29 (R1) runs as real decode**, as the brief prefers: choice A, residency held as in R73b, ABBA quads of stock against R1
  with R73b's fixed 60 s rest, touch, chunked hold and touch pass.
- **T1 runs as a kernel cell (fallback), not as an R3 decode arm.** The reason is not phone time. No K1 `down` path exists in the
  runtime: K1 lives only in the probe file. A decode arm would need four new pieces:
  - a load-time K1 copy of `down`, about 0.8 GB per model, against the 2.4 GB `avail` R73b started with, which puts R73b's
    residency at risk;
  - a new buffer type and `mul_mat` route;
  - a batch path for prefill;
  - its own PPL check, because K1 is bit-identical to the repack gemv, not to the plain `vec_dot`.

  That is a separate build. The cell is R77's `udk1`, with the reference arm changed from the probe's repack-type stock to
  **ggml's plain mat-vec** (choice A's `down` path).
- **T1 is not voided on off-core labels.** As the brief asks, each K1 arm prints `rate=`: per thread, work units per wall second.
  The parser prints the min ÷ max of the rates and the number of threads seen off their core, per trip.
- **The phone time fits:** about 60 to 80 min for both actions (§5).

## 2. Runtime: two new patches

### `patches/llama.cpp-c3/0015-r1-gate-skip.patch`

- 305 lines, on 0014. sha256 `eb6fc4e8ca13fdac70401b5315cffcd2af339f18e29917866ed2ddca3e9807ea`.
- Changes `ggml/src/ggml-cpu/ggml-cpu.c` and `src/llama-graph.cpp`.
- **It is a numerics change only inside the existing knob** (`VOLLIE_UD=1 VOLLIE_UD_MODE=up`), and there its values equal 0014's
  (§3).
- **The finding behind it:** 0010/0014's R1 was a reference path. `gate` ran on all rows and the UD op zeroed `h` afterwards, so it
  did not skip a single row read on any path.

What 0015 does:

1. **llama-graph.** When the `up` mode is active, it marks the plain `gate` MUL_MAT: `op_params[2] = 0x56523131` and
   `src[2] = ` the `up` output. 0014's UD op stays in the graph, so the values are 0014's whatever a backend does with the mark.
2. **CPU module.** A marked op with one token, on plain rows (no extra buffer took it), runs the stock `vec_dot` only on the rows
   with |up| ≥ 0014's threshold (the round(0.7 n)-th largest |up|). The other rows are written 0, and their bytes are never read.
   - Each thread finds the threshold itself, by an exact radix select. This needs no barrier and no shared scratch.
   - Batches and unmarked ops take the stock path. llamafile is bypassed for marked ops; the kit has llamafile off anyway.
3. **The UD op's `up` threshold** uses the same radix select (exact). In the first version it used nth_element; see §3.
4. **Arm switching.** `VOLLIE_UD` and `VOLLIE_UD_MODE` are read at every graph build instead of once per process. This lets the
   arm switch between runs of one load: each prompt rebuilds the graph.
5. **Profile.** Under `GGML_CPU_PROF`, every `cpu-prof` line gets `| ffn gate n:c+w up n:c+w down n:c+w ud n:c+w r1sel=us`:
   thread 0's compute and wait per op (µs per token), plus the threshold time inside `gate`.

### `patches/llama.cpp-c3/0016-r43-t1-cell.patch`

- 90 lines, on 0012. sha256 `faeb34d10d9e9b969f996d4396f7831f87f47a757b3c36703c6ec6b4438fdfdf`.
- **Probe block `t1`:** `down` 4096 × 11008, K1 at keep 0.5 on R77's 12 real masks.
- **Chain** `ggml_plain | K1 Yi | ggml_plain | K1 Llama-2 | ggml_plain | K1 DeepSeek | ggml_plain`, run on 4-7 twice, then on cpu 4.
- **Arms** are 0.3 s of warm-up, the clock wait, 1.0 s measured, and a canary, as in R77.
- **Output:**
  - `ud trip blk=t1 ... t_vs_stock` = K1 ms ÷ the mean of its two plain neighbours. This is T1.
  - An identity line: K1 against stock on the masked x, 12/12.
- **Gate:** off unless `VOLLIE_PROBE` is set.

### Tree and build

- **Tree:** `lab/llama.cpp-c3r43`, at 620d2225c with the kit series applied:
  - `patches/llama.cpp` 0001-0003;
  - c1-olmoe 0001-0012;
  - c3 0001, 0002, 0003, 0005, 0007, 0008, 0009, 0010, 0012, 0013, 0014, 0015, 0016.
- **Checks on the tree:**
  - Before 0010, it equals the r39 tree file for file (`diff -r`).
  - `tools/c2_build_kit.sh` re-applied the series to a clean export and compared every file.
- **Worktrees** `-c3r43a` (series without 0010/14/15/16) and `-c3r43b` (with 0010 + 0014) are the host references.

## 3. Checks (*host*; llama-perplexity, Llama-2-7B served file, `-c 512 -t 8`, logs in `lab/c3/logs/r43/`)

- **Host build:** the c3h configuration (armv8.2-a+dotprod+fp16, repack on), with llamafile and OpenMP off as on the phone.
- **Chunks:** 4 at `-b 512` and `-ub 32`, 2 at `-ub 1`.

| check | `--no-repack` (choice A's path) | repack |
|---|---|---|
| knobs unset, 0015+0016 against the kit series | identical at `-b 512`, `-ub 32`, `-ub 1` (5.7960 6.3465 7.0095 7.9912 / 5.7585 … / 5.7924 6.3426) | identical at `-b 512` (5.8104 … 7.9916, = r38's note) |
| `VOLLIE_UD=1 VOLLIE_UD_MODE=up`, 0015 against 0014 | identical at `-b 512` (5.8715 6.5290 7.0991 8.0843), `-ub 32` (5.9101 …), `-ub 1` (5.8430 6.5500) | identical at `-ub 1` (5.9856 6.6116) |

- **Selection self-check:** [tom_kth_check.c](tom_kth_check.c) (`cc -O2 tom_kth_check.c -lm`) compared the radix select with sort in 20,000 random cases (ties, ±0,
  denormals, inf), with 0 mismatches.
- **Functional `-ub 1` profile** (*host*, relative only, µs per token): stock `gate` 5,468; R1 `gate` 4,800 (0.88; the selection
  `r1sel` is 551 of it); R1 UD op 1,654.
  - In 0015's first version (quickselect and nth_element) R1's `gate` was 7,015, with 2,762 of it selection, and the UD op was
    3,898.
  - Kept that way, the arm would have measured my selection code rather than the lever. Both v1 and v2 pass the identity; the v1
    logs are in `logs/r43/v1/`.
- **Probe `t1`** ran in Docker arm64 Linux (`vollie-linux-build`) as a functional test only: identity 12/12, every arm and trip
  line printed, 31.5 s. With `VOLLIE_PROBE` unset it returns no lines.
- **Warnings:**
  - NDK: none new in `ggml-cpu.c` or `llama-graph.cpp`. The probe file has the 2 old ones.
  - Docker gcc: old warnings only.
- **App:**
  - `flutter test`: 43 pass, including the new r43 case (run list, arms, env field by field).
  - `flutter analyze lib`: the same 7 issues as r42, and no new ones.
  - 0013 applied to r42's four files reproduces r43's (`cmp`).
- **Parser:**
  - The self-test prints `r73 ok`, `r42 ok`, `r43 ok` and `t1 ok`.
  - Output on the committed r40 and r42 device reports is byte-identical to r42's parser.

## 4. Hashes

| item | sha256 |
|---|---|
| APK `lab/dist-c3/r43/vollie-c3-decode-r43.apk` (16,752,246 B; versionCode 43, 1.43.0; `com.insaneutils.vollie.c2`; cert `c49dde85…1716`, same as r42) | `44ff821c092ceb2f62c8e05edec4bc1f74f8256b9b06513339c83acdc533e7e7` |
| `lab/dist-c3/r43/BUILD-r43.txt` | `19f788697b28c1a933ffe0e22812e7dda5149cf2e6df2b39da32c8094a1e1dbb` |
| `lab/dist-c3/r43/SHA256SUMS` (`shasum -c` OK) | `4ebadf3a15215f1d05e2060b68405b82808b1c9e2a31da73529990abf29e2a7a` |
| app patch `patches/app-c3/0013-kit-r43-r79.patch` (255 lines, on 0012) | `a81f2c433ce9d72396e0683d0a1576c59ef669635ce8a6d26d2c1ded29999a39` |
| `lab/app-c3/lib/research.dart` after 0013 | `e6952aa6f9f84f1d3e4e2d6fa9d4a029212a97bcb01909cd19958c731b6c4386` |
| `lab/app-c3/lib/settings_screen.dart` after 0013 | `57b927199e14ebce6ce581232f9f5126d9975cef7485aa03a68f7f34a9fd663e` |
| `lab/app-c3/assets/kit_build.json` | `d37b261249ee32072b778c7c5242467aa7e59a8c214032d5f0785f52dea8c9c6` |
| parser `tools/c3_decode_parse.py` (409 lines) | `18aa34d6841959763329151913ea9a27f92329d5cac25335c55790feac06a563` |

**Libraries against r42** (all 15 compared with `cmp`):

| library | sha256 | against r42 |
|---|---|---|
| `libggml-cpu-android_armv8.2_2.so` (the CPU module the SD888 loads) | `cf5fbfd44e2fa553efa85cb95b3e34e595e021ff8a00e83349c21b21a1e0a43d` | **changed** (0015). Identity: §3, knobs unset = the kit series at all three batch settings |
| `libllama.so` | `22402f6db0cd6e1c544ae8fe3f315432b0c91ba99ffae63315bfe1fb53d64bfc` | changed (0010, 0014, 0015, 0016) |
| `libapp.so` | `092e59499f96078b0c2ac152d53da4285a7ec35cc617ff95428a5b852de490a8` | changed (0013) |
| the other 12 (ggml-base, ggml, CPU variants 8.0_1 / 8.6_1 / 9.2_1, llama-common, llamadart, mtmd, flutter, datastore, `libvollie_clc`, `libvollie_x4c`) | as in r42 | byte-identical |

- **Not byte-reproducible.** A fresh NDK build of the series without 0010/14/15/16 is not byte-identical to r42's CPU module
  `46e0735d…`, even with the build-id removed. The difference is plausibly the source paths embedded in assert strings (not
  checked).
- **So the identity claim rests on the host per-chunk checks**, as before.
- **The other CPU variants** do not carry 0015. They load only on chips that the SD888 is not (R73: armv8.2_2 is the one picked).

**Build commands:**

```
sh android/build_cpu.sh lab/llama.cpp-c3r43 lab/c3/r43libs/c
LIBS_FROM=lab/c3/r43libs/c APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh lab/llama.cpp-c3r43 \
  lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005 0007 0008 0009 0010 0012 0013 0014 0015 0016>
```

## 5. Run list and phone time (*estimated*)

**Two new actions** (R73, R78 and R73b are unchanged):

1. **"Run c3 probe R79 T1"** (first, cool):
   - the model is unloaded, then the r16 gate runs (up to 180 s);
   - block `t1`, 21 arms;
   - the model is reloaded at the end (new in r43, so action 2 can follow directly);
   - saved by "Save c3 probe to Downloads" (`vollie-c3probe-r43-*.json`).
2. **"Run c3 decode R79":**
   - **Order:** storage step, idle baseline, then Yi, Llama-2 and DeepSeek, choice A, one load each.
   - **Per model:** R73b's 2 warm-ups (no wait), then 12 gated official32 runs in ABBA quads.
     - Yi and DeepSeek: `SRRS RSSR SRRS`.
     - Llama-2: `RSSR SRRS RSSR`.
     - S = stock, R = R1 (`VOLLIE_UD=1 VOLLIE_UD_MODE=up`).
   - **Every gated run** carries R73b's 60 s rest, touch, chunk hold and tpass, plus R73's per-token profile env (A/A label), on
     both arms.
   - **Saved as** R73's report: kind `c3_decode_r79`, with an `r79` block.
   - **Counts:** 42 runs, 36 of them gated.

| item | estimate |
|---|---|
| T1 action: gate ≤ 3 min, block 1 to 2 min (12 ggml arms wait up to 4 s for clock), unload + reload ≈ 0.5 min | 2 to 6 min |
| R79 decode: R73b took 56.9 min for 6 warm-ups + 33 gated runs (*device*); with 36 gated runs | about 61 min central, 55 to 75 |
| **total** | **about 65 min, 60 to 80** |

## 6. Fields the prereg can score on

**Decode report** (`vollie-research-r43-*.json`, kind `c3_decode_r79`):
- **Report-level:** `r79` (`plan`, `r1`, `profile`, `graph`), the `r73b` block, `specs`, `models.*.sha256_end`, `session_power`,
  `mem_start`.
- **Per run:** `arm` (`stock` | `r1`), `id` `<model>_r79_<arm>`, `decode_tps`, `text`, `prof` (full `cpu-prof` lines with the
  `| ffn …` split), `tok`, and every R73b rest/recover field (tom-r42-build §5).
- **Void-relevant, as R73b:** `plugged_run`, `power.powerSave`, `error`, file sha, the APK sha.
- **Parser** `python3 -I tools/c3_decode_parse.py <file>`, section "R79", per model:
  - valid stock and R1 medians, and R1 ÷ stock;
  - the quad ratios;
  - per-op µs per token of `gate`, `up`, `down`, `ud` and `r1sel` (median of run medians, per arm);
  - **E-T29:** R1 `gate` ÷ stock `gate`, against the kill line 0.85. It also prints (R1 `gate` + UD op) ÷ stock `gate`, and
    `down` R1 ÷ stock;
  - the reply texts: distinct counts per arm, and whether R1's text equals a stock text. This is reported only, since R1 changes
    numerics.

**Probe report** (kind `c3_probe`): the same parser prints "R79 T1".
- **Per trip:** plain1 / K1 / plain2 ms, plain diff, **K1 ÷ plain (T1)**, K1 rate min ÷ max, threads off-core, `ramp_ok`.
- **Per core set:** the median of T1, and T1 ÷ 0.5, which is R3's cost ratio per kept weight (the 1.36 vs 1.7 question).

## 7. Limits

- **Overhead the R1 arm still pays:**
  - Its decode includes 0014's UD op: one more selection per layer on one thread, while 0015's threshold runs on every thread.
  - It also includes the threshold inside `gate`.
  - Both appear in the profile (`ud`, `r1sel`), so they can be subtracted.
- **Profiling:** every R79 gated run is profiled, so its tok/s is not directly comparable with R73b's unprofiled claim medians. The
  ratio within R79 is fair.
- **K1 in T1** uses the probe's own threading (pinned threads, shared counter), against ggml's threads for plain, as in R77.
- **Housekeeping (Annie or the lead):**
  - the series README needs rows for 0015 and 0016;
  - the app README needs its 0013 row.
- **Not run anywhere:** the kit on a phone.
