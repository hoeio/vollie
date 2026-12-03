# c3 memo-15 work (Tom): host tests E-T30, T3, E-T31, E-T32

- **Date:** 2026-12-03. **Author:** tom, `claude-opus-5-5`. Not committed. The owner chose these tests on 2026-12-03 ("1부터 하죠").
  The tests are from [memo-15](../memo-15-next-lever.md) §4. The rules are from [ebony-routes2.md](ebony-routes2.md) §3, §4, §7.1 and
  [ebony_heads.py](ebony_heads.py).
- **Labels.** Every perplexity value, ratio and wall time here is *host*: the owner's Apple M4 Pro laptop (checked with
  `sysctl`), 8 threads, one job at a time. Ratios are arithmetic on *host* values. Nothing ran on the phone, and nothing here
  is a speed result.
- **Build.** The repack freeze configuration, with only the subject files the campaign serves. The KleidiAI build was not
  run (see §5).

## Summary

1. **E-T30 (R1 alone) passes.**
   - Full set at `-b 512`: **1.0142 / 1.0167 / 1.0113**.
   - 40 chunks at `-ub 1`: 1.0146 / 1.0149 / 1.0152.
   - The highest cell is 1.0167. The kill line is 1.035.
2. **T3 (R3 alone, `down` keep 0.5) passes.**
   - Full set at `-b 512`: **1.0071 / 1.0158 / 1.0079**.
   - 40 chunks at `-ub 1`: 1.0110 / 1.0156 / 1.0112.
   - The kill line is 1.05.
3. **E-T31 (weighted `down` mask) is killed.** It gains 0.13 / 0.03 / 0.09 points on the full set (T3 minus E-T31), and
   +0.58 / −0.11 / −0.09 points at `-ub 1`, 40 chunks. On every setting, the gain is under 0.2 points on at least two subjects.
   Only Yi gains anything.
4. **E-T32 (two constant heads per layer) is killed.**
   - At 40 chunks, `-b 512`: Yi 1.0253 and DeepSeek 1.0664, both above 1.015.
   - Llama-2 passes: 40 chunks 1.0077, full set 1.0112. That matches Ebony's screen (+0.8 %).
   - The full set was not run for Yi or DeepSeek, as the brief's gate requires.
5. **The halves add sub-additively.**
   - On the full set, R1 + R3 alone come to +2.13 / +3.25 / +1.92 %.
   - E-T25's UD with both rules was +1.79 / +2.35 / +1.50 %.
   - The cause is in 0010's order: R3 ranks h after R1 has zeroed it, so many columns R3 drops are already zero.
6. **Identity holds.** With every knob unset, the 0014 build prints running PPL identical to stock on:
   - Llama-2 at `-b 512` and `-ub 32` (4 chunks) and at `-ub 1` (2 chunks).
   - Yi and DeepSeek at `-b 512` (4 chunks).

   With `VOLLIE_UD=1` and no mode, it is identical to E-T25's 0010 UD log at Llama-2 `-ub 32`.

## 1. Patch 0014

- **File:** `patches/llama.cpp-c3/0014-ud-modes-const-heads.patch`, 139 lines.
  - sha256 `cec528b01132e9cf2ceee80b81292c29e10e13d2888bff176989a357c10ba2e8`.
  - It changes only `src/llama-graph.cpp`. It applies after 0010; this was checked with `git apply --check` on a clean
    `git archive 26f78f925` with 0010 applied.
  - It is a declared numerics change. Everything is off by default.
- **`VOLLIE_UD_MODE`** (read only when `VOLLIE_UD=1`):
  - unset: 0010 exactly.
  - `up`: the |up| top-70 % row rule alone (R1).
  - `down`: the |h| top-50 % column rule alone (R3).
  - `downw`: the column rule ranked by |h| × ‖`down` column‖. It needs `VOLLIE_UD_CN=<table>`.
  - Any other value aborts.
- **`VOLLIE_HEADS=<table>`:** after `kqv_out`, before `wo`, the listed heads' attention output is replaced by their
  calibration constant at every position.
  - This is the KV-cache `build_attn` only, which covers all three subjects.
  - It is a reference path: `q`, `k` and `v` are still computed in full.
  - Both knobs run as the same `map_custom` op at every batch size, so prefill and decode see the same rule.
- **Sidecar tables:** made by [tom_sidecar.py](tom_sidecar.py), which runs pass 1 of `ebony_heads.py` unchanged on 1,536
  wikitext-2 **train** tokens. The tables are in `lab/c3/heads14/<m>.heads.bin` and `.dcn.bin`.
  - The head scores equal Ebony's saved `*.heads.npz` exactly: max difference 0, same heads on all three subjects.
  - The column norms are computed over the dequantised Q4_0 `ffn_down` weights, as in Ebony's script.
- **Binaries:** `lab/llama.cpp-c3h/build/bin/llama-perplexity` `5335e8324d10ab5c`, `libllama.0.7.0.dylib` `85fa51ece1801fa9`.
- **CMake cache:** every `GGML_*`, `LLAMA_*`, `CMAKE_BUILD_TYPE` and `BUILD_SHARED_LIBS` entry equals that of
  `lab/llama.cpp-c3ud/build` (E-T25's repack build).
- **Tree:** `lab/llama.cpp-c3h`, a git worktree of `lab/llama.cpp-c3` at `26f78f925`. It holds 0010 as a local commit plus
  0014 uncommitted.

## 2. Results (*host*, repack, ratio to the same build's stock)

- **Stock references** (none re-run, same configuration):
  - `-b 512` full set and chunk 40: the S3 freeze logs `lab/logs/p/ppl-c3f-<m>-q4_0-b512-wiki.log`.
  - `-ub 1` chunk 40: the freeze `ub1` logs.
  - `-ub 32` chunk 40: E-T25's `lab/c3/logs/et25/<m>-R-stock-ub32-40.log`.
- **40-chunk values** are running PPL at chunk 40.
- Triples are Yi / Llama-2 / DeepSeek.

| test (kill) | `-b 512` full set | `-b 512` 40 ch | `-ub 1` 40 ch | `-ub 32` 40 ch | verdict |
|---|---|---|---|---|---|
| E-T30, R1 alone (> 1.035) | 1.0142 / 1.0167 / 1.0113 | 1.0137 / 1.0121 / 1.0135 | 1.0146 / 1.0149 / 1.0152 | 1.0161 / 1.0137 / 1.0113 | pass |
| T3, R3 alone (> 1.05) | 1.0071 / 1.0158 / 1.0079 | 1.0051 / 1.0154 / 1.0119 | 1.0110 / 1.0156 / 1.0112 | 1.0067 / 1.0170 / 1.0124 | pass |
| E-T31, weighted `down` | 1.0058 / 1.0155 / 1.0070 | 1.0046 / 1.0161 / 1.0110 | 1.0052 / 1.0168 / 1.0121 | 1.0027 / 1.0159 / 1.0124 | killed (gain) |
| E-T32, 2 constant heads per layer (> 1.015) | – / 1.0112 / – | **1.0253** / 1.0077 / **1.0664** | 1.0271 / 1.0079 / 1.0661 | 1.0259 / 1.0075 / 1.0660 | killed |

- **E-T31 gain over T3**, in budget points (100 × the difference of the ratios):

  | setting | Yi | Llama-2 | DeepSeek |
  |---|---|---|---|
  | full `-b 512` | +0.13 | +0.03 | +0.09 |
  | `-ub 1` 40 chunks | +0.58 | −0.11 | −0.09 |
  | `-ub 32` 40 chunks | +0.40 | +0.11 | +0.01 |

  - Ebony's screen ranked the gains the other way round: 0.10 / 0.44 / 0.75 points, with DeepSeek the largest. In
    llama.cpp, DeepSeek and Llama-2 gain nothing.
- **The rule is the same at every batch size.**
  - E-T30: `-ub 1` and `-ub 32` agree within 0.39 points.
  - T3: they differ by up to 0.43 points. On Yi, `-ub 1` gives 1.0110 and `-ub 32` gives 1.0067.
  - Every cell stays far inside its kill line at both batch sizes.
- **Per-subject reading:**
  - Llama-2 is the least tolerant of the `down` rule.
  - The three subjects are alike under R1: 1.011 to 1.017 on the full set.
  - Constant heads fit only Llama-2. Yi is GQA, so heads share `k` and `v`. DeepSeek fails badly, at +6.6 %, although
    Ebony's global screen ranked it below Llama-2.

## 3. Wall time (*host*)

- **Sidecars:** about 12 min for all three subjects, run before the driver.
- **Driver:** 04:06:39 to 14:27:30 KST, **10 h 21 min**.
  - Each full set at `-b 512` took 43 to 47 min.
  - Each `-ub 1` run at 40 chunks took about 10 min.
  - Each `-ub 32` run at 40 chunks took about 3 min.
- `times.txt` shows one extra `start id-llama2-b512` line at 04:06:39. That was a first launch, which I stopped and
  restarted detached. Its log was deleted before the rerun.

## 4. Files

- **Scripts (this folder):**
  - [tom_sidecar.py](tom_sidecar.py): builds the tables.
  - [tom_host_tests.sh](tom_host_tests.sh): the resumable driver. It runs E-T32's full set only where its 40-chunk
    `-b 512` screen passes.
  - [tom_m15_table.py](tom_m15_table.py): the table and the identity check. Its output is in
    [tom-host-tests.table.txt](tom-host-tests.table.txt).
- **Logs:** `lab/c3/logs/m15/<m>-<up|down|downw|heads>-<setting>.log`, `id-*.log`, `reg-*.log` and `times.txt`.

## 5. Not done

- **The KleidiAI build.** E-T25 showed the build moves these ratios by at most 0.4 points. Skipping it kept the run near 10 h.
- **Full-set `-ub 1`.** It would take about 2.5 h per run (*estimated*).
- **E-T32 full sets on Yi and DeepSeek.** The 40-chunk gate stopped them.
- **No R1 + weighted-R3 combination** was run. The weighted rank is dropped.
