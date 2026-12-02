# Kit r42 for R73 under amendment 2 (R78's decisions applied to R73's run list), build notes

Tom (`claude-opus-5-5`), 2026-12-02. The owner approved the kit on 2026-12-02 ("좋습니다, 진행하세요"). Scope: `R78-result.md` §3 and
§5, with the lead's brief. Base: kit r41 (`tom-r41-build.md`). Not committed, not uploaded. Nothing ran on the phone. No speed
numbers appear in this note.

**Labels.** Times in §4 are *estimated*. They are arithmetic on R78's and R73's *device* figures. Every other number here is a
hash, a byte count or a count of runs.

## 1. What r42 is

- **Three actions in one APK.**
  - "Run research kit r42 (R73, r16 gate …)": R73's action, unchanged.
  - "Run c3 residency R78 (kit r42 …)": R78's action, unchanged.
  - **"Run c3 decode R73b (kit r42: R73 amendment 2 …)"**: the new action. It calls `researchRun(r73b: true)` and uses the run
    list `Research.runsR73b`.
- **Report.** R73b saves as R73's report: the same prefs key, the file `research-r42-<time>.json` and the button "Save research
  results to Downloads" (`vollie-research-r42-<time>.json`). It carries `kind: c3_decode_r73b` and a `r73b` block that describes
  the rules.
- **Run list.** `runsR73b` is R73's `runs`, mapped one to one. It keeps the 39 runs, the ids (`<model>_off_wu`, `_off_claim`,
  `_off_prof`), the order (Yi, Llama-2, DeepSeek), the groups, phases and kinds. It also keeps the threads, repack (null, choice A),
  and R73's whole env (the `flutter test` case checks this field by field). Per model: load, 2 warm-ups (no wait, no hold),
  10 official32 claim runs, 1 profiled32 run. The prompt, template, n_ctx 512, kv clear and Yi's `VOLLIE_VOCAB_CONTROL=6` are as
  in R73.
- **Changes in every gated run (proto `r73b`):**
  1. **Fixed 60 s rest instead of the r16 gate.** The gate rule is `rest60`. There is no early exit, no `gate_timeout` and no
     charger pause; the charger is recorded. R78's `restWait` polls every 5 s from 0 s to 60 s, both included.
  2. **Touch in the rest.** This is R78's B2 "on" arm: `VOLLIE_TOUCH=1`, `VOLLIE_TOUCH_S=3`, switching to 12 s at 30 s
     (`VOLLIE_TOUCH_S2=12`, `VOLLIE_TOUCH_SWITCH_S=30`, row `touch_switch`). Every pass is a `c2-touch` line.
     - The wanted set leaves out token_embd (`VOLLIE_WANT_NO_EMBD=1`), as in every R78 rest. This is app-side only, so the
       runtime env is R73's plus the touch knobs.
  3. **The hold, after the rest:**
     - **chunk**: r23's hold rule with WILLNEED calls of at most 128 KB (`VOLLIE_HOLD_CHUNK_KB=128`, `hold_stats`). Then one
       mincore gives `recover.after_chunk_mb` and `recover.chunk_ms`.
     - **tpass**: `llama_vollie_touch_end`, one synchronous pass over the wanted set (`touch_end`, `recover.tpass_ms`,
       `recover.tpass_pages`). This is the same call that made R78's tpass arm; with touch on it is the helper's last pass.
     - Then one mincore gives `recover.after_mb` and `start_share`. The pre-run reads follow, then the timed window.
  4. **B1 instrument as r41:** `rest_samples`, `rest_meminfo` and `rest_zram` every 5 s in each rest. `tok_io` is recorded in
     the profiled run only: per-token getrusage, and mincore at tokens 0/8/16/24.
     - Claim runs have no per-token work, as in R73 (the stream is not split per token).
     - In R78 the profiled run's mincore took 303 to 377 ms each (*device*), on the UI isolate. It stays in the unscored
       profiled run only.
  5. **Process count and memory.** `proc_count` is recorded per run and `mem_start` (`avail=…MB`) once per session, as in r41.
  6. **Bonnie's validity flag** (`gate_bonnie`: any poll ≤ 0.90 and charger out) is recorded and never applied. Ebony's class
     is still computed by `restWait` (`gate_ebony`, truncated to the 60 s rest) and is not used.
- **Native libraries:** all 14 are byte-identical to r41. Only `libapp.so` differs (§3). There is no runtime change, so no
  numerics check is needed. r39's host PPL identity carries over.

## 2. tpass + chunk: inside 8 s

Both are kept. The figures below are from R78's JSON (*device*), read with my own code:

- **With touch holding** (R78 on arm), nothing is lost at the rest's end, so the chunk hold is one mincore pass: 220 to 258 ms
  in R78's hold and chunk rows with nothing lost.
  - tpass (`touch_end`) took 224 to 269 ms on the on rows.
  - r42 adds two mincores for the log, about 0.2 to 0.4 s each.
  - Together about 0.5 s, or about 1.1 s with the logging (*estimated*).
- **Worst case, if touch did not hold** (R78 touch-off rows):
  - The chunk arm took 2.4 to 2.9 s, and the hold rule caps it at 8 s (`holdMax`).
  - tpass took up to 6.4 s (Llama-2, 1.5 GB to bring back).
  - The sum could pass 8 s in that case only. Touch lost 0 MB in all 12 of R78's on rests, so this case is not expected.

## 3. Hashes for the amendment

| item | file | sha256 |
|---|---|---|
| app patch | `patches/app-c3/0012-kit-r42-r73b.patch` (221 lines, on 0011) | `d73327acd07bdedafaf8a35dd935ce3b5d5c013ef5f00752c5eedf09a4b70817` |
| app source | `lab/app-c3/lib/research.dart` after 0012 | `49d7acbc590a23ab8e90989500424344602250119b392b9a41d6f1c7fc552966` |
| app source | `lab/app-c3/lib/settings_screen.dart` after 0012 | `fdefa4f5a8cc9cb8333e41e0c49f459f78705c06f70ce6ffde78fc8c6909b7b5` |
| parser | `tools/c3_decode_parse.py` (279 lines) | `17c1439c4b0f124a9f146302f0ab08b8ab858fcf1b1f7cd062a7314e9645356a` |
| kit_build.json in the APK | `lab/app-c3/assets/kit_build.json` | `5a74706ab9ea5badb6de58ed0b6d5f590901a279dae909f23bfdabfbc44ddce3` |
| APK | `lab/dist-c3/r42/vollie-c3-decode-r42.apk`, 16,731,866 B, versionCode 42, versionName 1.42.0, package `com.insaneutils.vollie.c2`, certificate SHA-256 `c49dde856ca5bb044caf878a39a03077a8f958d841c47510672f7d269fbb1716` (`apksigner verify`) | `fe8957d9a26330fcd2e1f9c1ce0cea3a78804871694481dd2fc78c0f58f89c95` |
| build record | `lab/dist-c3/r42/BUILD-r42.txt` | `e8460f0a5ba425fb6ca3300a8e435ef9bcd1716fffe97742c668fbcd5e4f5463` |
| sums | `lab/dist-c3/r42/SHA256SUMS` (APK and BUILD; `shasum -c` OK) | `45ee026cbe634487b8450685c31694c64d3a2e5611b6d4eb97c469cf0d5285af` |

The served files are unchanged (`702cc2eb…a299`, `8eb4952f…d4bf`, `f403ddc2…5118`).

**Libraries against r41.** All 15 were unzipped from both APKs and compared with `cmp`.

- 14 are identical. Among them are `libllama.so` `db62e5cf…cbe4` and the CPU module `libggml-cpu-android_armv8.2_2.so`
  `46e0735d…9694`. The other 12 are listed with their hashes in `tom-r41-build.md` §3.
- `libapp.so` (Dart) changed, as expected: `8e94465da1d8d941f46fb825633f13c43a9e3c3daa1f1ea62c8f27a8bb5d1666`.

**Build command** (r41's, with r41's libraries and the app-c3 series through 0012):

```
unzip lab/dist-c3/r41/vollie-c3-residency-r41.apk 'lib/*' -d <r41libs>
LIBS_FROM=<r41libs>/lib/arm64-v8a APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh \
  lab/llama.cpp-c3r39 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005 0007 0008 0009 0012 0013>
```

The build-time copy is `lab/dist-c2/vollie-c2-1.42.0+42-research-r42.apk`.

**Checks (*host*).**
- The tree, library and kit_build.json checks of `tools/c2_build_kit.sh` passed.
- `flutter test`: 42 tests pass. The new r42 test checks:
  - `runsR73b` against `runs`, position by position (id, model, group, phase, kind, gate, hold, threads);
  - proto `r73b`;
  - `rest60` on gated runs and `none` on warm-ups;
  - that R73's env is kept, with exactly the six added knobs on gated runs and none on warm-ups.
- `flutter analyze lib`: the same 7 issues as r41, and no new ones.
- 0012 applied to r41's sources reproduces r42's (`cmp`, four files).
- The parser's self-test prints `selftest r73 ok` and `selftest r42 ok`.
- The parser on both R73 r40 reports prints the same output as before, plus the new valid line: 0 valid runs per model, all
  gate timeouts, as `R73-result.md` scored. It also runs without error on R78's report.

## 4. Run list and phone time (*estimated*)

The order is: the storage step (3 sha256 passes), a 30 s idle baseline, then Yi, Llama-2 and DeepSeek. Each model gets a load,
2 warm-ups (no wait), 10 claim runs and 1 profiled run, each after a 60 s rest + chunk + tpass. That is 39 runs and 33 rests.
At the end the three files are hashed again and the app reloads its model.

| item | estimate |
|---|---|
| storage step + idle baseline | 1 to 2 min |
| rests: 33 × 60 s | 33 min |
| after-rest hold, tpass, logging mincores and pre/post reads, about 3 to 4 s per gated run | about 2 min |
| runs, 13 per model: Yi 30 to 40 s, Llama-2 45 to 75 s, DeepSeek 40 to 65 s per run (R73 / R78 TTFT + 32 tokens) | 25 to 39 min |
| loads | about 1.5 min |
| end hashes + reload | 1.5 to 2 min |
| **total** | **about 70 min central, 64 to 80 min range** (the button says ~65-80) |

## 5. Fields the amendment can score on

**Report:**
- `kind` (`c3_decode_r73b`);
- `r73b`: `plan`, `rest`, `rest_fields`, `touch`, `hold`, `want`, `wait_lost_mb`, `gate_bonnie`, `tok_io`, `embd_ranges`;
- `mem_start`, `specs` (the 39 r73b specs), `models.*.sha256_end`, `session_power`, `session_label`;
- all of r41's other header fields (the `r73` block is still written and describes R73's original rule).

**Per run (gated, ids `<model>_off_claim` / `_off_prof`):**
- `gate_rule` `rest60`, `wait_end` `rest`, `rest_s`;
- `rest_samples` (`ms, headroom, max4_mhz, max7_mhz, batt_c, plugged, model_rss_kb, file_res_mb, want_res_mb, smaps_ms,
  mincore_ms`), `rest_meminfo`, `rest_zram`, `heat_series`;
- `gate_bonnie` (`rest_s`, `min_headroom`, `any_le_090`, `charger_out`, `valid`; recorded, not applied) and `gate_ebony`
  (truncated, not used);
- `touch_begin`, `touch_switch`, `touch_end`, and the `c2-touch` lines in `c2`;
- `hold_stats` (chunk: `advise_calls`, `inblock`, `final_ms`, `per_pass`, `stop`, …);
- `recover`: `arm` = `chunk+tpass`, `want_mb`, `before_mb`, `after_chunk_mb`, `chunk_ms`, `tpass_ms`, `tpass_pages`, `after_mb`,
  `ms`, `mb_per_s`, `start_share`;
- `wait_lost_mb` (wanted MB lost at the rest's end, before the hold), `want_mb`, `want_embd_mb`, `proc_count`;
- `tok_io` (profiled run only);
- unchanged from r41: `decode_tps`, `ttft_ms`, `prompt_tokens`, `plugged`, `plugged_after`, `plugged_run`, `power`, `cap_before`,
  `cap_after`, `clk_1hz`, `batt_c_before`/`_after`, `majflt`, `inblock_read_bytes`, `ru`, `c2` (including `c2-io-blk`),
  `res_before`/`_after`, `smaps_before`/`_after`, `text`, `text_ids`.
- Not present in r73b rows: `gate_timeout`, `gate_unknown`, `plug_pauses`, `gate`.

**Void-relevant**, by the prereg §3.1 as amendment 2 will read it:
- `plugged_run`;
- `power.powerSave`;
- `error`;
- `models.*.sha256_end` against `expected_sha256`;
- the APK hash above.

`gate_bonnie.valid`, the caps and the heat are reported per run and do not void a run.

**Parser.** `python3 -I tools/c3_decode_parse.py <vollie-research-r42-*.json>` prints three things for R73b:
- R73's existing sections, plus an `r73b` line with `mem_start` and the process counts.
- Per model, a **valid** line: the median of the valid claim runs, the spread (max ÷ min − 1), the C-only subset (median
  printed only with at least 3 runs), and the count of runs where Bonnie's flag is false. A valid run is phase on, with no error,
  the charger out, power saving not on and no gate timeout.
- A **"Rest, touch and hold"** table per gated run: Bonnie flag, min headroom, charger out, `wait_lost_mb`, MB missing at
  start (`want_mb − after_mb`), decode read MB (`c2-io-blk`), chunk MB/ms, tpass MB/ms, start share, touch passes, min cap7,
  max battery, decode tok/s.

## 6. Skipped, limits

- **Skipped:**
  - per-token `tok_io` in the decode parser's tables. It stays in the JSON, and `tools/c3_residency_parse.py` reads only R78's
    ids;
  - per-token mincore in claim runs (never there);
  - `mlock` (R78: not needed while touch holds).
- **Corners:**
  - The chunk and tpass logging adds two whole-file mincores after each rest, outside the timed window.
  - `recover.ms` includes the first of them.
  - The touch helper is stopped (`touch_end`) before the pre-run reads, so it never runs inside the timed window.
- **Not run anywhere:** the kit on a phone.
