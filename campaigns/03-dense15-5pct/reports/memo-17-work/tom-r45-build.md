# Kit r45 for R81 (memo-17: H1, K1, KV1 on top of no-sub in real decode), build notes

Tom (`claude-opus-5-5`), 2026-12-06. The owner approved R81 on 2026-12-06 (lead's brief). Scope: [memo-17](../memo-17-rest.md) §2 H1, K1,
KV1, on the host tests in [tom-host-tests.md](tom-host-tests.md). Base: kit r44 ([tom-r44-build.md](../memo-16-work/tom-r44-build.md)).
Not committed, not uploaded. Nothing ran on the phone.

**Labels.** Perplexity values in §3 are *host* (the owner's Apple M4 Pro, `sysctl`-checked; relative only). Times in §5 are *estimated*
(arithmetic on R80's *device* duration). Every other number is a hash, a byte count or a count.

## 1. Design (R80's decode action, the arms swapped)

- **Action "Run c3 decode R81"** = R80's "Run c3 decode R80" with new arms. The same run list builder (`_runsAB`, now with an optional
  name and env for the S arm; R79's and R80's lists are unchanged, their tests still pass), so everything not named here is R80's by
  construction: storage step, idle baseline, Yi, Llama-2, DeepSeek, one load each, choice A, q8_0 KV, n_ctx 512, 4 threads on cpus 4-7,
  `VOLLIE_POOL=1`, `VOLLIE_EXEC_MAP=1`, official prompt, 32 tokens, greedy, chat template; per model R73b's 2 warm-ups (as R80's: no new
  switch, no no-sub), then 12 gated official32 runs in three ABBA quads, `r79Order` (Yi and DeepSeek `SMMS MSSM SMMS`, Llama-2 the
  mirror), each with R73b's fixed 60 s rest, touch, chunked hold and touch pass; every gated run profiled (`GGML_CPU_PROF=1`, per-token
  A/A lines).
- **Arms:** `base` = `VOLLIE_Q4_NOSUB=1` (no-sub, the adopted default), every other new switch unset (the app unsets every known knob
  before each run, and the three new names are in its knob set); `m17` = base + `VOLLIE_Q6_H1=1` (0019) + `VOLLIE_KV_LOCK=1` (0020) +
  `VOLLIE_KV1=1` (0021). R1 off. Ids `<model>_r81_base` / `<model>_r81_m17`, block `r81`.
- **Counts:** 42 runs, 36 gated (18 base, 18 m17). Report kind `c3_decode_r81`, file `vollie-research-r45-*.json`, block `r81` (plus
  R73b's `r73b` block).
- **Identity:** the m17 replies must equal base's (`text` and `text_ids`, compared by the parser per model).
- **No-sub default:** the runtime still reads `VOLLIE_Q4_NOSUB` (off when unset, rule 4); "on by default" is carried by the app's env in
  both arms, not by a runtime change.

## 2. Runtime

- **Patches 0019, 0020, 0021** unchanged from the host tests (hashes in §4 equal [tom-host-tests.md](tom-host-tests.md)'s).
- **New: `patches/llama.cpp-c3/0022-r45-prof-markers.patch`** (56 lines, on 0021; `ggml-cpu.c`, `ops.cpp`). Appends ` h1=0|1 kv1=<n>
  fa=<c>+<w>` after 0018's ` q4ns=` in the per-token `| ffn …` split:
  - `h1` = 0019's switch in that graph (as 0018's `q4ns`; 0019's dot is the only Q6_K dot of the armv8.2_2 module, no i8mm);
  - `kv1` = the number of `FLASH_ATTN_EXT` ops in that graph that **took** 0021's walk (0021 can decline at run time: batches, other
    types, fewer KV groups than threads). Counter reset at every graph start, incremented by thread 0 only at the walk's `return true`
    (one int store per FA op; no compute path changed);
  - `fa` = thread 0's `FLASH_ATTN_EXT` compute + wait in µs (the profile already timed every op; the line printed only the scored ones).
  Expected per decode token: base `q4ns=1 h1=0 kv1=0`, m17 `q4ns=1 h1=1 kv1=32` (DeepSeek 30).
- **K1 marker (0020, unchanged):** one `c3-kvlock run=<VOLLIE_RUN at lock start> rows bytes calls fails rc errno unlock_rc unlock_errno
  lock_us unlock_us` line per locked run, printed at the next clear (the next run's prompt) or at unload (the destructor; the app frees
  the context at each model change and at the end). The app's log harvester took only `cpu-prof ab=` and `c2-` lines, so app patch 0015
  also takes `c3-kvlock ` lines and files them to their run by `run=` (into the row's `c2` list).
- **Token 1 and major faults:** already in every profiled run: the `tok=1` per-token line is the first decode graph (`us/token`,
  `majflt`); no change needed.
- **Tree:** `lab/llama.cpp-c3r45`, a new worktree at `620d2225c` with `patches/llama.cpp` 0001-0003, c1-olmoe 0001-0012, c3 0001 0002 0003
  0005 0007 0008 0009 0010 0012-0022 (uncommitted; the two new files of the series intent-to-add). `diff -r` of `ggml/src`, `src`,
  `common`: equal to `lab/llama.cpp-c3m17` at `692e5171d` (its new commit "c3 0022" on `04ebfdd84`; the patch is `git diff 04ebfdd84 HEAD`);
  against `lab/llama.cpp-c3r44` it differs in exactly `arch/arm/quants.c`, `quants.h`, `ggml-cpu.c`, `ops.cpp`, `llama-kv-cache.cpp`,
  `llama-kv-cache.h`.
- **libllama.so is new** (0020 is in `src/llama-kv-cache.*`): a fresh NDK build of the r45 tree. Its exported symbols are r44's plus
  `llama_kv_cache::vollie_lock_grow` / `vollie_lock_release`; the rest of the byte difference is the known path-string effect
  (tom-r43-build §4). The CPU module's exports are r44's plus `ggml_cpu_q6_h1`, `ggml_vollie_kv1`, `ggml_vollie_kv1_ops`,
  `ggml_vollie_dot_q8_0_xq`, `ggml_vollie_mad_q8_0_xq`.

## 3. Checks

**Host identity of the kit series** (`lab/llama.cpp-c3m17/build-h`, whose sources equal the r45 tree's file for file, rebuilt with 0022;
`GGML_NATIVE=OFF`, `armv8.2-a+dotprod+fp16`; `llama-perplexity -c 512 -b 512 --no-repack -fa on -ctk q8_0 -ctv q8_0`, wikitext-2 test,
10 chunks at `-b 512` and `-ub 32` with 8 threads, 4 chunks at `-ub 1` with 4 threads, `VOLLIE_Q4_NOSUB=1` in both arms; driver
[tom_r45_ppl.sh](tom_r45_ppl.sh), logs `lab/c3/logs/r45/`, comparison `lab/c3/logs/r45/cmp.txt`): every per-chunk value and the final
estimate of the r45 build, switches off **and** at the m17 arm, compared as strings with memo-17's off logs (`lab/c3/logs/m17/<subj>-off-*`,
the 0021 build without 0022):

| subject | `-b 512` off / m17 (10 chunks) | `-ub 32` off / m17 (10 chunks) | `-ub 1` off / m17 (4 chunks) | final PPL `-b 512` / `-ub 32` / `-ub 1` |
|---|---|---|---|---|
| Yi | = / = | = / = | = / = | 8.9986 / 8.9986 / 8.4177 |
| Llama-2 | = / = | = / = | = / = | 8.9812 / 8.9812 / 8.0064 |
| DeepSeek | = / = | = / = | = / = | 9.6895 / 9.6895 / 7.0408 |

`=`: every per-chunk value and the final estimate equal to memo-17's off log (18 of 18 runs). The m17 runs printed 81 `c3-kvlock`
lines, all `fails=0 rc=0 unlock_rc=0` (host memlock unlimited).

- **Inert when unset:** the off rows above (0022's build, all new switches unset) equal memo-17's off logs, which equal the r44 kit
  series' values (tom-host-tests §identity). 0019 and 0021 read their switch at every graph start (`atoi(..) == 1`), 0020 at every
  ubatch; unset or 0 takes the stock path. Functional marker check (*host*, `llama-bench --repack 0 -fa 1 -ctk q8_0 -ctv q8_0 -t 4 -n 4`,
  R80's profile env, Yi): switches unset → every per-token line ends `q4ns=1 h1=0 kv1=0 fa=…`, no `c3-kvlock` line; switches on →
  `q4ns=1 h1=1 kv1=32 fa=…` and one `c3-kvlock run=hostchk1 … fails=0 rc=0 errno=0 unlock_rc=0` line per cleared context.
- **The CPU module carries 0017-0022** (static, `strings` / `llvm-nm -D` of the NDK build): exported `ggml_vec_dot_q4_0_q8_0_nosub`,
  `ggml_vollie_q4_nosub_prep` (0017), `ggml_cpu_q6_h1` (0019; defined only when its kernel is built), `ggml_vollie_kv1`,
  `ggml_vollie_dot_q8_0_xq`, `ggml_vollie_mad_q8_0_xq` (0021), `ggml_vollie_kv1_ops` (0022); strings `VOLLIE_Q4_NOSUB`, ` q4ns=%d`
  (0018), `VOLLIE_Q6_H1` and its "c3 0019" line, `VOLLIE_KV1` and its "c3 0021" line, ` h1=%d kv1=%d fa=%lld+%lld` (0022).
  `libllama.so` carries `VOLLIE_KV_LOCK` and `c3-kvlock run=%s …` (0020); r44's does not.
- **K1 and the phone's lock limit** (*estimated*, arithmetic; R80's report: `memlock_rlimit` 64 MiB soft and hard, prompt tokens Yi 156,
  Llama-2 186, DeepSeek 156): rows at the 32nd token ≈ prompt + 32. Llama-2 218 rows × 32 layers × 2 × 4,352 B ≈ 60.7 MB + page rounding
  (≈ 0.3 MB) against 67.1 MB: fits, margin ≈ 6 MB; the host limit test stopped at 241 rows (tom-host-tests T3). DeepSeek 188 rows × 30 ×
  2 × 4,352 ≈ 49 MB; Yi (GQA, 512-wide K/V) ≈ 6 MB. If anything else in the process holds locked pages, Llama-2's growth stops early
  (`fails=1`, `errno` 11 `EAGAIN` or 12 `ENOMEM`, rows < 218) and the line shows it; the run is not void by that.
- **Not run:** perplexity or greedy identity on the NDK build itself (as in tom-host-tests; the kit's own token check is part of R81);
  the kit on a phone.
- **App:** `flutter test` 45 pass (new r45 case: R81's list equals R80's with stock → base (no-sub added), no-sub → m17 (the three
  switches added), ids `<model>_r81_<arm>`; `parseLine` takes a prefixed `c3-kvlock` line with its `run=` tag and still drops
  `c3-probe:` lines); `flutter analyze lib` the same 7 issues as r42-r44, none new. App patch 0015 applied to r44's four files
  reproduces r45's (`cmp`).
- **Parser:** self-test prints `r73 ok`, `r42 ok`, `r43 ok`, `t1 ok`, `r80 ok`, `r81 ok`. Output on R80's committed device report is
  byte-identical to the r44 parser's. Smoke test of the R81 section on R80's report relabelled (stock → base, no-sub → m17, markers
  added; a scratch file, not a result): the per-clock rows reproduce tom-yi-gap's table (Yi 1,555 MHz gate 0.834 / up 0.837 / down
  0.873 / token 0.872; Llama-2 0.835 / 0.839 / 0.874 / 0.867) and the share flag fires on Yi (1,555: 0.44 / 0.70).
- **APK:** versionCode 45, 1.45.0, `com.insaneutils.vollie.c2`, signer cert SHA-256 `c49dde85…1716` (same as r43/r44). 15 libraries
  against r44: 12 byte-identical, changed `libggml-cpu-android_armv8.2_2.so` (0019-0022), `libllama.so` (0020) and `libapp.so` (0015). The
  other CPU variants (8.0_1, 8.6_1, 9.2_1) are r44's and lack 0017-0022; the SD888 loads 8.2_2 (R73), and the new kernels are built only
  for dotprod without SVE.
- **Host disk:** the laptop's data volume was nearly full during the build (a macOS update was being prepared; free space fell to 36 MB
  and the first APK build failed with "No space left on device"). To finish, I removed `lab/app-c3/build` (the script's own `flutter
  clean` does the same) and `lab/llama.cpp-c3r44/build-h` (a host build output; regenerable with the same CMake settings as
  `lab/llama.cpp-c3ns/build-h`). Nothing else was deleted. The second build passed every check of `tools/c2_build_kit.sh` (tree = series,
  libraries in the APK = the ones given, `kit_build.json` equal).

## 4. Hashes

| item | sha256 |
|---|---|
| APK `lab/dist-c3/r45/vollie-c3-decode-r45.apk` (16,750,750 B) | `0bc6ef4310e33942443627f261350e258ebba737fdbbf80ff434a853b1b19dd8` |
| `lab/dist-c3/r45/BUILD-r45.txt` | `2748891acce3fd85858362d8a893a944816f829207f8d811f2bd102aaf30dddf` |
| `lab/dist-c3/r45/SHA256SUMS` (`shasum -c` OK) | `172104c95906eb0b0a17910ce6d6318cce9e18bdf76ef94e035b030e50d538a1` |
| `patches/llama.cpp-c3/0017-q4-nosub.patch` (unchanged) | `7bab72dad65e639149ff00850c5c5995cab1a1b1525752db2d5b217df51f46e9` |
| `patches/llama.cpp-c3/0018-r44-prof-q4ns.patch` (unchanged) | `6ab2ea6d3ef08d4c859209abec47e9cecdd62729d9ea8f9fdc9cb99715ac97fd` |
| `patches/llama.cpp-c3/0019-q6k-h1.patch` (unchanged) | `16b50476de643fb4c34f16f709b6af73eaec1026eb6f59bc019ba3767abadf62` |
| `patches/llama.cpp-c3/0020-kv-lock.patch` (unchanged) | `d76e124d474d11f96dc908f7281ccb7670c8a27d27dcc47a51e5155016a98690` |
| `patches/llama.cpp-c3/0021-fa-q8-kv1.patch` (unchanged) | `750a546df83cdf068f927fe2e69ba4c0b2708c86725449f61608432be990303f` |
| `patches/llama.cpp-c3/0022-r45-prof-markers.patch` (new, 56 lines) | `ebd7c5a4b9e55216177991dbb056ce9f58810ea2ba488c5f12bdd1f59fbf302f` |
| `patches/app-c3/0015-kit-r45-r81.patch` (new, 216 lines, on 0014) | `5fb1b9e4c234343b4b3227d3c139d2fee44943be536848ef3197c26c13abdd1e` |
| parser `tools/c3_decode_parse.py` (680 lines) | `b495e39cf51e9fa1a19c851ddb5cdf89d351ece8676eee5c3df0ad46d1d81f70` |
| CPU module `libggml-cpu-android_armv8.2_2.so` (changed: 0019-0022) | `3955a35288abc2bbecbb8b5eecf3a290474a8b3f680fb331967e8b3823aa2b98` |
| `libllama.so` (changed: 0020) | `ba83e3f85d5609d589a28e4b8511a79d8f4bcf04d871475176c73fef7b4009fa` |
| `libapp.so` (changed: 0015) | `6648153ea5ff287d1a5da5f220396cab3126db6c7c4d4f9438d182e0d2aa23cc` |
| `lab/app-c3/lib/research.dart` / `settings_screen.dart` after 0015 | `663ff6ab08299828431dd84ca25706e68620d8f447a00e6126bf5ebeaa996b24` / `ad6d70efb0537ca6a6d6a5645871ee635520bd4125d8441ada2dee7bd114bb06` |
| `lab/app-c3/assets/kit_build.json` | `3a8e55ff763f28235a6a730c50bcb51bec07781e4d5f862a904ffed62e54e33c` |
| [tom_r45_ppl.sh](tom_r45_ppl.sh) | `c53757c3460ebc48940eb9f09a542a8521e4fbbcf5750cdf0baf035c5c709ea7` |

**Build commands:**

```
sh android/build_cpu.sh lab/llama.cpp-c3r45 lab/c3/r45libs/c
# lab/c3/r45series: symlinks to c3 0001 0002 0003 0005 0007 0008 0009 0010 0012-0022
LIBS_FROM=lab/c3/r45libs/c APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh lab/llama.cpp-c3r45 \
  lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe lab/c3/r45series
```

## 5. Phone time (*estimated*)

- R80's decode action, the same 42-run list, took 61.8 min (19:37:45 to 20:39:31, *device*). The m17 arm changes a few ms per token over
  32 tokens (head, flash attention, one or two `mlock` calls per layer and token) and the prompt's lock once per run; under a minute in all.
- **R81: about 62 min (60 to 75)**, plus the 60 min rest before it. No probe action.

## 6. Fields the prereg can score on

- **Per run:** `arm` (`base` | `m17`), `id` `<model>_r81_<arm>`, `decode_tps`, `ttft_ms`, `text`, `text_ids`, `prof` (per-token lines
  ending `… q4ns=1 h1=0|1 kv1=<n> fa=<c>+<w>`; `tok=1` = first decode graph with `us/token` and `majflt`), `c2` (incl. the `c3-kvlock`
  line of an m17 run), `clk_1hz` (index 5 = policy 4 max, the A78 cap), every R73b rest/recover field; void-relevant `plugged_run`,
  `power.powerSave`, `error`; report-level `models.*.sha256_end`, `memlock_rlimit`, `kind` `c3_decode_r81`, `r81`, `r73b`.
- **Parser** `python3 -I tools/c3_decode_parse.py <file>`, section "R81", per model:
  - voids as R80: power saving on, charger, error or no decode (killed) → run void; file sha at end differs → model VOID; a run whose
    per-token markers do not match its arm (any line with `q4ns≠1`; base `h1≠0` or `kv1≠0`; m17 `h1≠1` or `kv1=0`; or no marker lines)
    → run void, listed; fewer than 2 complete quads → NOT MEASURED. A missing `c3-kvlock` line is reported, not a void (decide in the
    prereg);
  - valid counts and medians per arm; **quad ratios m17 ÷ base of decode time per token** (mean of the quad's valid runs per arm) and
    their median against 0.95, and the same for tok/s;
  - **per A78 clock state** (the per-token `mhz=` first value; decode tokens 2-32 of the valid runs): tokens per arm, ratios m17 ÷ base
    of per-token medians of `gate`, `up`, `down`, `head`, `fa`, `other` (= token − `MUL_MAT` − `GLU` − `fa`), `mmrest` (= `MUL_MAT` −
    gate − up − down − head: attention projections, the K/V rotation, the embedding rows) and the whole token, plus a pooled row; each
    arm's share of tokens per clock, **FLAG when the arms differ by more than 0.15** at any clock (the R80 Yi case);
  - per-op µs per token per arm (all clocks);
  - **token 1:** median graph time and major faults per arm, and per run `pos:arm:ms:majflt`;
  - TTFT median per arm and the ratio;
  - **K1:** every `c3-kvlock` line (`pos:arm rows bytes fails errno unlock_rc lock_us`), m17 runs without a line, base runs with one;
  - A78 cap `clk_1hz[5]` per run: min over the run / min over the decode window (`t ≥ ttft_ms`), void runs marked;
  - **identity:** distinct texts per arm and whether m17's texts and `text_ids` equal base's (every completed run, void or not);
  - the `q4ns`, `h1`, `kv1` values seen per arm (expected 1 0 0 and 1 1 32 or 30).

## 7. Limits

- `text_ids` is the reply re-tokenized, not the sampled ids (r39). Equal text over 32 greedy tokens is the identity the app can see.
- The three levers are measured together; the per-op columns separate H1 (`head`) and KV1 (`fa`), and K1 shows in token 1 and in the
  lock line. A lever that hurts while another helps is visible only in its own column.
- 0021 takes its walk only when KV groups ≥ threads (Yi 4 groups, 4 threads: yes); `kv1=` shows it per token.
- K1's lock grows only until the next clear (0020's ponytail note); one stream.
- Housekeeping (Annie or the lead): series README rows for 0019-0022; app README row for 0015.
