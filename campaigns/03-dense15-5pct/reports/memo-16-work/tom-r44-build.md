# Kit r44 for R80 (memo-16 D1: no-sub against stock in real decode), build notes

Tom (`claude-opus-5-5`), 2026-12-05. The owner approved R80 on 2026-12-05 (lead's brief). Scope: [memo-16](../memo-16-compute.md) §3 D1,
on the host tests in [tom-host-tests.md](tom-host-tests.md). Base: kit r43 ([tom-r43-build.md](../memo-15-work/tom-r43-build.md)).
Not committed, not uploaded. Nothing ran on the phone.

**Labels.** Perplexity values in §3 are *host* (the owner's Apple M4 Pro, `sysctl`-checked; relative only). Times in §5 are *estimated*
(arithmetic on R79's *device* duration). Every other number is a hash, a byte count or a count.

## 1. Design (R79's decode action, the arm swapped)

- **Action "Run c3 decode R80"** = R79's "Run c3 decode R79" with R1 replaced by no-sub. Same run list builder (R79's and R80's are now
  one function, `_runsAB`), so everything not named here is R79's by construction:
  - storage step, idle baseline, then Yi, Llama-2, DeepSeek, one load each, choice A (the app's own load rule: plain mapped rows,
    `CPU_Mapped`), q8_0 KV, n_ctx 512, 4 threads on cpus 4-7 (`VOLLIE_POOL=1`, `VOLLIE_CPUMASK`), `VOLLIE_EXEC_MAP=1`, official prompt,
    32 tokens, greedy, chat template;
  - per model R73b's 2 warm-ups, then 12 gated official32 runs in three ABBA quads, `r79Order` (Yi and DeepSeek `SNNS NSSN SNNS`,
    Llama-2 the mirror), each with R73b's fixed 60 s rest, touch, chunked hold and touch pass (residency fix);
  - every gated run profiled (`GGML_CPU_PROF=1`, per-token A/A lines with the `| ffn gate up down ud r1sel` split); TTFT, `clk_1hz`
    caps, `c2-pool` / `c2-sched` placement recorded per run as in R79.
- **Arms:** `stock` (no `VOLLIE_Q4_NOSUB`; the app unsets every known knob before each run) and `nosub` (`VOLLIE_Q4_NOSUB=1`). R1 off
  (`VOLLIE_UD` never set). No probe block: the T1 button is removed (patch 0016 stays in the series, inert without `VOLLIE_PROBE`).
- **Counts:** 42 runs, 36 gated (18 stock, 18 no-sub). Report kind `c3_decode_r80`, file `vollie-research-r44-*.json`, block `r80`
  (plus R73b's `r73b` block).
- **Identity:** the no-sub replies must equal stock's. Each row already holds `text` and `text_ids` (the reply re-tokenized, r39); the
  parser compares both across arms per model.

## 2. Runtime

- **`patches/llama.cpp-c3/0017-q4-nosub.patch`** unchanged from the host tests (sha256 `7bab72da…46e9`).
- **New: `patches/llama.cpp-c3/0018-r44-prof-q4ns.patch`** (12 lines, on 0017, `ggml-cpu.c` only). Appends ` q4ns=0|1` (0017 on in that
  graph) to 0015's `| ffn …` profile split, so every profiled token shows which kernel ran. Print only, under `GGML_CPU_PROF`; no
  compute path touched. Reason: 0017's own "vollie: VOLLIE_Q4_NOSUB=1" line is printed once per process, so it cannot tell a stock run
  after a no-sub run from a no-sub run.
- **Tree:** `lab/llama.cpp-c3r44`, a new worktree at `620d2225c` with `patches/llama.cpp` 0001-0003, c1-olmoe 0001-0012, c3 0001 0002 0003
  0005 0007 0008 0009 0010 0012 0013 0014 0015 0016 0017 0018 (uncommitted; the two new files of the series marked intent-to-add so
  `tools/c2_build_kit.sh`'s file check sees them). It differs from `lab/llama.cpp-c3r43` in exactly `arch/arm/quants.c`, `quants.h`,
  `ggml-cpu.c`, and equals `lab/llama.cpp-c3ns` + 0018 (`diff -r` of `ggml/src` and `src`). `c3ns` is back to `e8d5d547f` + 0017.
- **libllama.so is r43's, byte-identical** (`22402f6d…4bfc`): 0017 and 0018 touch only the CPU module, and with `GGML_BACKEND_DL` the CPU
  code is not in libllama. Taken from `lab/c3/r43libs/c` via `LIBS_FROM`, so only one library of the runtime differs from R79's. A fresh
  NDK libllama (`c4418001…9b11`) is not byte-identical (the known path-string effect, tom-r43-build §4) and is not shipped.

## 3. Checks

**Host identity of the kit tree** (`lab/llama.cpp-c3r44/build-h`, CMake cache equal entry for entry to `c3ns/build-h`;
`llama-perplexity -c 512 -b 512 -t 8 --no-repack`, wikitext-2 test, 4 chunks at `-b 512` and `-ub 32`, 2 at `-ub 1`; driver
[tom_r44_ppl.sh](tom_r44_ppl.sh), logs `lab/c3/logs/r44/`):

| subject | switch on = off (all chunks, all three settings) | off = memo-16 E-T33 off logs (same chunks) | chunk values `-b 512` |
|---|---|---|---|
| Yi | yes | yes | 5.0304 6.9692 7.4056 8.4401 |
| Llama-2 | yes | yes (also = r43's `id-C-nr` kit-series values) | 5.7960 6.3465 7.0095 7.9912 |
| DeepSeek | yes | yes | 5.1276 6.9581 6.5942 7.0457 |

- **Inert when unset:** with the switch off the r44 tree gives the r43 series' per-chunk values at all three settings (Llama-2 vs r43's
  logs; all three vs E-T33's off runs on the 0017 tree). On the phone module itself (static, `llvm-objdump`): the stock
  `ggml_vec_dot_q4_0_q8_0` is instruction-for-instruction identical to r43's module (addresses aside), and the no-sub kernel and its prep
  are identical to the E-T34 build's (`06fee02d…`). With the switch off `mul_mat_one_chunk` takes the stock loop (`nosub` false).
- **The CPU module carries 0017 and 0018:** exported `ggml_vec_dot_q4_0_q8_0_nosub`, `ggml_vollie_q4_nosub_prep` (absent from r43's);
  strings `VOLLIE_Q4_NOSUB`, the 0017 line, ` q4ns=%d`.
- **Marker, functional (*host*):** `llama-bench --repack 0 -n 4` with R79's profile env prints `q4ns=0` on every per-token line with the
  switch off and `q4ns=1` with it on.
- **Not run:** perplexity or greedy identity on the NDK build itself (as in tom-host-tests §6); the kit on a phone.
- **App:** `flutter test` 44 pass (new r44 case: R80's list equals R79's with R1 → no-sub, `VOLLIE_UD` absent, env field by field);
  `flutter analyze lib` the same 7 issues as r42/r43, none new. App patch 0014 applied to r43's four files reproduces r44's (`cmp`).
- **Parser:** self-test prints `r73 ok`, `r42 ok`, `r43 ok`, `t1 ok`, `r80 ok`. Output on R79's two committed device reports is
  byte-identical to the r43 parser's.
- **APK:** versionCode 44, 1.44.0, `com.insaneutils.vollie.c2`, signer cert `c49dde85…1716` (same as r43). 15 libraries against r43: 13
  byte-identical (incl. `libllama.so`), changed `libggml-cpu-android_armv8.2_2.so` (0017, 0018) and `libapp.so` (0014). The other CPU
  variants (8.0_1, 8.6_1, 9.2_1) are r43's and lack 0017; the SD888 loads 8.2_2 (R73), and 0017 is a no-op outside dotprod no-SVE builds.

## 4. Hashes

| item | sha256 |
|---|---|
| APK `lab/dist-c3/r44/vollie-c3-decode-r44.apk` (16,749,310 B) | `dc70d73cb6266778d83a443a2b4cac0509bfb7bf2a7fcd8592277ac8168e2124` |
| `lab/dist-c3/r44/BUILD-r44.txt` | `9add6aeb53efadf74ab69fc9196fe27676db99ee33050273fda43a3476def2b8` |
| `lab/dist-c3/r44/SHA256SUMS` (`shasum -c` OK) | `e24bef7f66806ecd6fa6229acbeef2587944a9c8861cd4f2811272ceb8f326bf` |
| `patches/llama.cpp-c3/0017-q4-nosub.patch` | `7bab72dad65e639149ff00850c5c5995cab1a1b1525752db2d5b217df51f46e9` |
| `patches/llama.cpp-c3/0018-r44-prof-q4ns.patch` | `6ab2ea6d3ef08d4c859209abec47e9cecdd62729d9ea8f9fdc9cb99715ac97fd` |
| `patches/app-c3/0014-kit-r44-r80.patch` (195 lines, on 0013) | `4dda73b99ee602a240be52fc3b15f05fa01415b4505e41538acba9e25ee303ed` |
| parser `tools/c3_decode_parse.py` (498 lines) | `7400237678a84bc731fa51b4609d905d701c157bb2401731d9f34f90c3771ecf` |
| CPU module `libggml-cpu-android_armv8.2_2.so` (changed: 0017, 0018) | `647fa90cc3641a83f30c33403d81df63d387924b21c78380453b68365953ed4b` |
| `libllama.so` (= r43) | `22402f6db0cd6e1c544ae8fe3f315432b0c91ba99ffae63315bfe1fb53d64bfc` |
| `libapp.so` (changed: 0014) | `2025922cbb27e1b0b8f70e115ea5e224eda0551bb9830e52b893170f0495eee2` |
| `lab/app-c3/lib/research.dart` / `settings_screen.dart` after 0014 | `0e017220c9fd043c6dce6c5e1e08e73bf8ea4fd737e8fb0d71155ccf25b7ad58` / `9e81621fcfe7ea3ec70b9d64e680c18fe0fe8b3006c9e843559d6a6c719ce252` |
| `lab/app-c3/assets/kit_build.json` | `16d98627f1e513e5b2a23d43e8f6cf9f06ecd33247899d427feff9e6311a0fa3` |
| [tom_r44_ppl.sh](tom_r44_ppl.sh) | `df0917bdb01c7eb4a85358ed70568fb2c58ce138ad70d9d1e035d29301a77fb2` |

**Build commands:**

```
sh android/build_cpu.sh lab/llama.cpp-c3r44 lab/c3/r44libs/c
# lab/c3/r44libs/kit = r44's CPU module + lab/c3/r43libs/c/libllama.so
LIBS_FROM=lab/c3/r44libs/kit APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh lab/llama.cpp-c3r44 \
  lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005 0007 0008 0009 0010 0012 0013 0014 0015 0016 0017 0018>
```

## 5. Phone time (*estimated*)

- R79's decode action, the same 42-run list, took 65.1 min (15:55:40 to 17:00:48, *device*). No-sub changes a few ms per token over 32
  tokens and part of the prefill, under a minute in all.
- **R80: about 65 min (60 to 75)**, plus the 60 min rest before it. No probe action.

## 6. Fields the prereg can score on

- **Per run:** `arm` (`stock` | `nosub`), `id` `<model>_r80_<arm>`, `decode_tps`, `ttft_ms`, `text`, `text_ids`, `prof` (per-token lines
  ending `… r1sel=0 q4ns=0|1`), `clk_1hz`, `c2` (pool, sched), every R73b rest/recover field; void-relevant `plugged_run`,
  `power.powerSave`, `error`; report-level `models.*.sha256_end`, `kind` `c3_decode_r80`, `r80`, `r73b`.
- **Parser** `python3 -I tools/c3_decode_parse.py <file>`, section "R80", per model:
  - voids as R79: power saving on, charger, error or no decode (killed) → run void; file sha at end differs → model VOID; fewer than 2
    complete quads → NOT MEASURED;
  - valid counts and medians per arm; **quad ratios no-sub ÷ stock of decode time per token** (mean of the quad's valid runs per arm) and
    their median against the 0.95 kill line, and the same for tok/s;
  - per-op µs per token (median of run medians) of `gate`, `up`, `down` per arm and their ratios no-sub ÷ stock;
  - TTFT median per arm and the ratio (no-sub also acts in the prefill);
  - min A78 cap per run (`pos:arm:MHz`, void runs marked);
  - **identity:** distinct texts per arm and whether no-sub's texts and `text_ids` equal stock's (every completed run, void or not);
  - the `q4ns` values seen per arm (expected stock 0, no-sub 1).

## 7. Limits

- `text_ids` is the reply re-tokenized, not the sampled ids (r39). Equal text over 32 greedy tokens is the identity the app can see.
- Every R80 gated run is profiled, as R79's; its tok/s is comparable within R80 and with R79's arms, not with R73b's unprofiled medians.
- No-sub's table is rebuilt per thread per chunk (0017's ponytail note); included in the arm's time.
- Housekeeping (Annie or the lead): series README rows for 0017 and 0018; app README row for 0014.
