# Kit r41 for R78: residency probe under choice A (memo-14 B1 to B5 and try items), build notes

Tom (`claude-opus-5-5`), 2026-12-02. The owner approved the kit on 2026-12-02. Scope: memo-14 §4 (test list B1 to B5) and §5 (try
list), with the lead's brief. Base: kit r40 (`memo-13-work/tom-r40-build.md`). Not committed, not uploaded. Nothing ran on the
phone. No speed numbers appear in this note.

**Labels.** Times in §4 are *estimated* (arithmetic on R73's *device* TTFT and decode rates). Every other number here is a hash,
a byte count or a count of runs.

## 1. What r41 is

- **Two actions in one APK.**
  - "Run research kit r41 (R73 …)" is R73's decode action. Its run list, env, gate, hold and fields are r40's, so r41 can also
    run R73 amendment 2.
  - "Run c3 residency R78 (kit r41 …)" is the new action: `researchRun(r78: true)`, run list `Research.runsR78`.
  - R78's report has its own key, file name (`residency-r41-<time>.json` next to the models) and button
    ("Save residency R78 results to Downloads" → `vollie-residency-r41-<time>.json`).
- **Choice A unchanged.** Same model table, the app's load rule (`repack: null`), plain mapped rows, q8_0 KV, n_ctx 512. R73's
  env in every run: `_c1Ship`, `GGML_C2_IO=1`, `VOLLIE_KV_DONTNEED=1`, `VOLLIE_SCHED=1`, `VOLLIE_POOL=1`,
  `VOLLIE_CPUMASK=0x10,0x20,0x40,0x80`, `VOLLIE_EXEC_MAP=1`. Profiled runs add r39's `_profOn`. Official32 prompt, 32 tokens,
  greedy (temp 0), 4 threads on cpus 4-7. Yi loads with `VOLLIE_VOCAB_CONTROL=6`, as in R73.
- **The native libraries are byte-identical to r40.** All new code is Dart, in the app. Advice, touches through the runtime's
  existing `VOLLIE_TOUCH` helper, mincore, mlock, and reads of `/proc` and `/sys`. No libllama or CPU-module change, so no new
  `patches/llama.cpp-c3/0014`, and r39's host PPL identity (tom-r39-build.md §5) carries over.

## 2. What is in it

### App patch `patches/app-c3/0011-kit-r41-residency.patch` (716 lines, on 0010)

It touches `lib/research.dart`, `lib/device.dart`, `lib/settings_screen.dart`, `pubspec.yaml` and `test/kit_lines_test.dart`.
Version 1.41.0+41, package `com.insaneutils.vollie.c2`.

**R78 waits: a fixed rest.** The gate rule is `rest<s>`. There is no early exit and no charger pause; the charger is recorded.
The rest is polled every 5 s from 0 s to its end, both included.

- **B1 instrument, in every rest.** Each poll records the headroom, the policy 4 and 7 caps, battery temperature and plugged,
  and the model mapping's smaps `Rss`. It also records the `mincore` MB of the whole file and of the wanted set, and the ms of
  the smaps read and of the mincore. Full `/proc/meminfo` and zram `mm_stat` are recorded with each poll.
- **B1 instrument, in profiled runs.** The stream gives one chunk per token. At each chunk, one `getrusage(RUSAGE_SELF)`
  records inblock and majflt. At chunks 0, 8, 16 and 24 there is also a mincore of the file and the wanted set, with its ms.
  - One profiled run follows a 60 s rest with today's hold.
  - One profiled run (`profnw`) has no wait.
  - R73's own per-token runtime line (`GGML_CPU_PROF`) is kept.
- **B2, touch on against off.** This uses the existing factor (`VOLLIE_TOUCH=1`, c1-olmoe 0012).
  - The period is 3 s at the rest's start. At 30 s the app sets `VOLLIE_TOUCH_S=12` and calls `llama_vollie_touch_begin`
    again. The helper's final pass then runs (logged with `final=1`) and the helper restarts at 12 s (row `touch_switch`).
  - After the rest, `touch_end` makes one more synchronous pass, as built.
  - Every pass is a `c2-touch` line in the row's `c2` list, with pages, ms, majflt and cpu.
  - The order is two quads per model, ABBA then BAAB, and the hold is off in the on arm.
- **B3, recovery arms.** These ride on the four touch-off waits of each model and rotate over the session, so that each arm
  gets 4 waits and each model gets all three arms:
  - `hold`: r23's hold, one WILLNEED per range;
  - `chunk`: the same, with calls of at most `VOLLIE_HOLD_CHUNK_KB=128`;
  - `tpass`: `VOLLIE_TOUCH=1` with `VOLLIE_TOUCH_S=0`. There is no pass in the rest, and `touch_end` makes one synchronous
    pass over the wanted set.

  Row `recover` gives the arm, MB of the wanted set at the rest's end and after the recovery, ms, MB back per second and the
  start share. R73's in-wait hold pass at 45 s is not used in R78, so all arms start from the same rest.
- **B4, mlock probe**, once per session, on Yi after its warm-up and before its measured runs.
  - One 64 MiB slice at the middle of the file (64 MiB aligned) is mapped `MAP_SHARED` read-only and `mlock`ed in the app's
    process. Locked page-cache pages are unevictable for the model's mapping too.
  - Then 90 s: every 5 s, `VmLck`, mincore MB of the slice and of the 64 MiB before and after it, the whole file, and the
    headroom.
  - It also records `mlock`'s rc and errno, `RLIMIT_MEMLOCK`, and `munlock`/`munmap` at the end.
- **B5, gate rehearsal, recorded and never applied.**
  - `gate_bonnie`: valid if any poll is ≤ 0.90 and no charger was seen (polls, before and after the run).
  - `gate_ebony`: from 30 s, the first poll with all three of: the cap lifted (policy 4 and 7 `scaling_max_freq` =
    `cpuinfo_max_freq`), `Research.plateau`, and model `Rss` ≥ 0.98 of the wanted set. That gives class `ok` and `at_ms`.
    Otherwise the class is the last poll's `capped`, `no_plateau` or `not_resident`, and `short` for a rest under 30 s.
  - **Ebony's window is the 60 s rest, not 180 s.** The class is truncated, and the parser says so.
- **Try items.**
  - `proc_count` at run start: numeric `/proc` entries the app can see. Android may hide other apps' entries.
  - `VOLLIE_WANT_NO_EMBD=1` in every R78 run that has a rest. It takes token_embd's pages out of the wanted set of the hold,
    the touch and the residency share. `want_embd_mb` gives the MB taken out. The ranges are from the GGUF headers (§3).
  - One run after a 15 s rest and one after a 30 s rest per model, touch off and no recovery.
- **Unchanged for R73.**
  - `holdPass` and `willNeedLost` get optional arguments. R73 passes its own `lastVec` and chunk 0, which is one call per range,
    as before.
  - `clearKnobs` also unsets the four new app-side names. R73 never sets them.
  - The R73 run list test still asserts 39 runs.

### Parser `tools/c3_residency_parse.py` (new, 302 lines)

Usage: `python3 -I tools/c3_residency_parse.py <vollie-residency-r41-*.json>`. `--selftest` prints `selftest r78 ok`.

It prints, per model:
- the sha check;
- **B1:** a rest-curve table: wanted MB at 0 / 15 / 30 s and at the end; `Rss` at the start and end; the largest 5 s drop
  share; and the shape. The shape is **step** if one 5 s interval holds more than 0.5 of the loss, **slope** otherwise, and
  **none** at ≤ 50 MB lost. These are knobs `STEP` and `LOSS_MIN`. The table also gives Δ `Cached` / `MemAvailable` /
  `SwapFree`, zram `orig_data` and the largest mincore ms. Then, per profiled run, the per-token MB read and major faults,
  the tokens with more than 10 MB read and their span in s, the mincore at tokens 0/8/16/24 and its ms, and the decode read;
- **B2:** on and off medians of `wait_lost_mb`, MB missing at start, decode read MB (`c2-io-blk`), tok/s, TTFT, touch passes,
  pass ms, MB touched and pass majflt, plus memo-14's three kill lines;
- **B3:** per arm, MB at the rest's end and after, ms, MB back per second, start share, advice calls and KB read per call;
- **B5:** the Bonnie valid count and Ebony's classes over the 60 s rests, and "gate wrong" (> 2 of 10 fail, scaled to n);
- **try:** process counts, token_embd MB, and the 15 s and 30 s runs.

Then B4 (lock, VmLck, slice against its neighbours at the start and at 90 s, and memo-14's L6 kill), and both gates' pass
rates over all models. On a real R73 report it runs without error and prints empty R78 tables.

## 3. Hashes for the pre-registration

| item | file | sha256 |
|---|---|---|
| app patch | `patches/app-c3/0011-kit-r41-residency.patch` (716 lines, on 0010) | `cd59a34629f8691cbcc56c7552b8445924d09a772f8cc1d8e55e46e1e7a870a9` |
| app source | `lab/app-c3/lib/research.dart` after 0011 | `1d26f3f476363eb3059103e7c2d31fcede5e4e21fb0ea6706356d3023b038499` |
| app source | `lab/app-c3/lib/device.dart` after 0011 | `cb1643a04779b2c9e382eab7c003d4e065e23ee3969cd39e2b8e13d617544549` |
| app source | `lab/app-c3/lib/settings_screen.dart` after 0011 | `301e8d07181a4b772063fc576515d62a444754db86c917f878fbf3f63c9122d2` |
| parser | `tools/c3_residency_parse.py` (302 lines) | `f581dea10fd37ba7f914235a3c2e6cbcac42627fe2221b71d83c6b95c83b7d5b` |
| kit_build.json in the APK | `lab/app-c3/assets/kit_build.json` | `77991a54ad6217d5729e8de9f8c4b7701e5a000e0848a5e68410852358c9f990` |
| APK | `lab/dist-c3/r41/vollie-c3-residency-r41.apk`, 16,728,942 B, versionCode 41, versionName 1.41.0, package `com.insaneutils.vollie.c2`, certificate SHA-256 `c49dde856ca5bb044caf878a39a03077a8f958d841c47510672f7d269fbb1716` (`apksigner verify`) | `b71e58a39489b70179e88d047ef253003e555f6e3cab29ac2f165a57ff1cfa5d` |
| build record | `lab/dist-c3/r41/BUILD-r41.txt` | `1bb66256d6f859169d397cdcacb1acaab6b3067fed2439921d01febf29107576` |
| sums | `lab/dist-c3/r41/SHA256SUMS` (APK and BUILD; `shasum -c` OK) | `d91364df5ab5f6ededccaaaaac408e4679a14c892f9369223fa2486451e5c743` |

The served files are unchanged (`702cc2eb…a299`, `8eb4952f…d4bf`, `f403ddc2…5118`).

token_embd byte ranges, `[start, end)` from the GGUF tensor tables (gguf-py on the laptop's frozen copies):

| file | start | end | MB |
|---|---|---|---|
| Yi | 216,551,552 | 364,007,552 | 147.5 |
| Llama-2 | 108,278,912 | 182,006,912 | 73.7 |
| DeepSeek | 348,067,552 | 583,997,152 | 235.9 |

**Libraries in the APK, against r40.** All 15 were unzipped from both APKs and hashed. r41 was built with `LIBS_FROM` = r40's
`lib/arm64-v8a`.

| library | r41 sha256 | against r40 |
|---|---|---|
| `libapp.so` (Dart) | `f119629e537866ce19eb21ed0d021ce19b36bab40bab27aed565b8f71937230e` | changed (expected) |
| `libllama.so` | `db62e5cf233babfc19ae9cd4bd38f0dde21e90d7374d85ae51b92a1e4815cbe4` | identical |
| `libggml-cpu-android_armv8.2_2.so` | `46e0735d2824ba6f3a156e219e058a701f6024fdbecbb2ef937b3127115a9694` | identical |
| `libggml-cpu-android_armv8.0_1.so` | `0ab1eb99289bb6d5608aac897771c8ffd93d6785c492ac08ae3df6195497c972` | identical |
| `libggml-cpu-android_armv8.6_1.so` | `ba2f8945998c94789e0379873bd851978cbb3a023550c626a30ad948d21fb8d7` | identical |
| `libggml-cpu-android_armv9.2_1.so` | `a4ac978dd4cffafae1f01961c4f754ea4b219dff2e9f7d5e9518b1b84b92f6b9` | identical |
| `libggml-base.so` | `1fe237c6b68688c4a528fbc16a0e39067ae253d9fefa019a3df21b8581c10191` | identical |
| `libggml.so` | `2fecc73469675aec0c79611a6546e50e7e9ec0c24a9854914b02af75a59ff122` | identical |
| `libllama-common.so` | `968caa9b67ebd6747a450ef395f9bacbc8b7a769529ece3bd7344894b1db8b01` | identical |
| `libllamadart.so` | `a2b5507464ac0c234b75260657a541fb0663c89c9d84707c61490674c87d4f4d` | identical |
| `libmtmd.so` | `8c5a7199ebdf03aac66eedb68d45fd44033979b3d0bca4d2342a7ad10f6d2d7b` | identical |
| `libflutter.so` | `3dc5e6f8e06de7dee3d85b584ccaa56114e7a831c78730a58d7ea15aed6a9042` | identical |
| `libdatastore_shared_counter.so` | `d3e48717c9aa147e0ab21063ba0e8e0211cabf8bf40b222640829519edbf58e1` | identical |
| `libvollie_clc.so` | `e2c867f769cd854c4f96b475447a2791b55d1d9dbb693ab4e59b50c910e144d6` | identical |
| `libvollie_x4c.so` | `fb61545acea9990c3bff418682f46970eba24fd92b56af2b256368302779315f` | identical |

**Build command** (as r40, with r40's libraries):

```
unzip lab/dist-c3/r40/vollie-c3-decode-r40.apk 'lib/*' -d <r40libs>
LIBS_FROM=<r40libs>/lib/arm64-v8a APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh \
  lab/llama.cpp-c3r39 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005 0007 0008 0009 0012 0013>
```

The build-time copy is `lab/dist-c2/vollie-c2-1.41.0+41-research-r41.apk`.

**Checks (*host*).**
- The tree, library and kit_build.json checks of `tools/c2_build_kit.sh` passed.
- `flutter test`: 41 tests pass, including a new R78 run-list test. It checks the order, the B3 rotation (4 / 4 / 4, all three per
  model), the env per id, mlock once on Yi, and R73's 39 runs.
- `flutter analyze lib`: the same 7 issues as r40, and no new ones.
- The patch applied to r40's five files reproduces r41's (`cmp`).
- `apksigner` and `aapt2` give the same certificate and package as r40, versionCode 41.
- The parser self-test passes.

## 4. Run list and phone time (*estimated*)

R78 runs in this order:
1. The storage step (3 sha256 passes).
2. A 30 s idle baseline.
3. Per model, Yi, then Llama-2, then DeepSeek: 13 runs, plus B4 on Yi. That is 40 entries.

| # | id suffix | wait | recovery | notes |
|---|---|---|---|---|
| 1 | `wu` | load + the app's "Hi", then none | – | one warm-up (R73 had two; cut for time) |
| (Yi) | `mlock` | 90 s with Yi loaded | – | B4 |
| 2-9 | `b2on` `b2off_*` `b2off_*` `b2on` `b2off_*` `b2on` `b2on` `b2off_*` | 60 s rest | on: touch's final pass; off: hold / chunk / tpass in rotation | B2 + B3 + B1 + B5 |
| 10 | `prof` | 60 s rest | hold (R73's state) | B1 per token |
| 11 | `profnw` | none (right after 10) | – | B1 per token, no wait |
| 12 | `r15` | 15 s rest | none | try |
| 13 | `r30` | 30 s rest | none | try |

B3 arms over the session: Yi hold, chunk, tpass, hold; Llama-2 chunk, tpass, hold, chunk; DeepSeek tpass, hold, chunk, tpass.

**Heat order.** The 60 s rests come first. The back-to-back profiled run and the short rests come last in each block. B4's
90 s sits between Yi's warm-up and its first measured run.

| item | estimate |
|---|---|
| storage step + idle baseline | 1 to 2 min |
| rests per model: 9 × 60 + 15 + 30 s | 9.75 min |
| recovery and pre/post reads per model | about 1.5 min |
| run time per model, 13 runs: Yi 30 to 40 s, Llama-2 45 to 75 s, DeepSeek 40 to 65 s per run (R73 TTFT 20 to 43 s + 32 tokens) | Yi 7 to 9 min, Llama-2 10 to 16 min, DeepSeek 9 to 14 min |
| load per model | about 0.5 min |
| B4 | 1.6 min |
| end hashes + reload | 1.5 to 2 min |
| **total** | **about 68 min central, 58 to 80 min range** (the button says ~55-85) |

## 5. JSON fields the prereg can score on

**Report:**
- `kind` (`c3_residency_r78`);
- `r78`: `plan`, `rest`, `rest_fields`, `recover`, `b3_rotation`, `b2_quads`, `tok_io_fields`, `tok_io_rule`, `gate_bonnie`,
  `gate_ebony`, `mlock`, `embd_ranges`, `skipped`;
- `specs`, `memlock_rlimit`, `idle_baseline`, `mem_start`, `models.*.sha256_end`;
- all of r40's other header fields.

**Per run (R78 rows; ids `<model>_r78_<kind>[_arm]`):**
- `rest_s`, `rest_samples` (fields `ms, headroom, max4_mhz, max7_mhz, batt_c, plugged, model_rss_kb, file_res_mb, want_res_mb,
  smaps_ms, mincore_ms`), `rest_meminfo` (kB per field per poll), `rest_zram` (`mm_stat` per poll);
- `touch_begin`, `touch_switch` (`at_ms`, `period_s`, `rc`), `touch_end`, and `c2-touch` lines in `c2`;
- `recover` (`arm`, `want_mb`, `before_mb`, `after_mb`, `after_file_mb`, `ms`, `mincore_ms`, `mb_per_s`, `start_share`),
  `hold_stats` (hold and chunk arms: `advise_calls`, `inblock`, `per_pass`, `stop`, …);
- `wait_lost_mb` (R78: the wanted set lost at the rest's end, before any recovery), `want_mb`, `want_embd_mb`;
- `gate_bonnie` (`rest_s`, `min_headroom`, `any_le_090`, `charger_out`, `valid`), `gate_ebony` (`class`, `at_ms`, `from_ms`,
  `window_ms`, `max_ms`, `res_min`, `want_kb`, `cpuinfo_max_mhz`);
- `tok_io` (profiled runs: `ms, inblock, majflt[, file_res_mb, want_res_mb, mincore_ms]`), `tok` and `prof` (runtime per-token
  lines), `proc_count` (`pids`, `ms`);
- the B4 row, `mlock`: `len`, `off`, `rlimit_memlock`, `vmlck_kb_before`, `lock` (`addr`, `rc`, `errno`, `ms`),
  `vmlck_kb_locked`, `fields`, `samples`, `unlock`, `vmlck_kb_after`;
- unchanged from r40: `decode_tps`, `ttft_ms`, `prompt_tokens`, `majflt`, `inblock_read_bytes`, `ru`, `c2` (including
  `c2-io-blk` for the decode read), `smaps_before`/`_after`, `res_before`/`_after`, `clk_1hz`, `plugged_run`, `text`,
  `text_ids`.

## 6. Skipped, limits

- **Skipped:**
  - prefix reuse (L8): the vendored llamadart re-ingests an identical prompt (tom-r39-build.md §2). Not trivial.
  - 3 threads on cpus 4-6: trivial to add as a spec, but it costs about 5 to 8 phone minutes and the brief caps the time.
  - Ebony's 180 s window: the rests are 60 s, so `gate_ebony` is a truncated class.
  - Second-tier items (settle passes, KV kept, flash-rate probe, ring eviction, pinned buffers).
- **Corners:**
  - Per-token `getrusage` and mincore run on the UI isolate while the decode runs on llamadart's thread. They do not block it,
    but they may share a core. Their ms are recorded, and memo-14 says to drop the per-token mincore if it costs more than
    100 ms.
  - `proc_count` may see only the app's own processes on Android 15.
  - The two-speed switch restarts the helper, so pass numbers in `c2-touch` start again at 1 after `touch_switch`.
- **Not run anywhere:** the kit on a phone; the new Dart paths against a real llamadart stream; mlock on Android 15. The B4
  result is the probe's job.
