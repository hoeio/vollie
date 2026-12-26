# R91: campaign 1's Vollie against stock llama.cpp, same session, interleaved

**Status: design, lines and predictions fixed 2026-12-26, before the app was written. No R91 device data exists.** Section 6 gets the app's hashes; the commit that adds them is the one the owner tags `prereg-R91`.

- **Why (owner, 2026-12-26):** campaign 1's headline sets 20.51 tok/s (R49, 2026-11-08) against 9.4 for stock (R25, 2026-11-04). Different days, so the ratio of 2.18 is not a measurement.
- **Author:** lead, `claude-opus-5-6`. **Agent model:** programmer `claude-opus-5-6`.
- **Scope:** a separate check of a finished campaign. Campaign 1's files are not edited; it does not touch campaign 3's goal, R90 or memo-34.
- **Known before writing the predictions:** R71 (2026-11-21, *device*, one session, campaign 1's runtime first and stock after it, another Granite file): 21.68 against 16.61, ratio 1.31.

## 1. Arms

| arm | runtime | settings |
|---|---|---|
| **S** stock | llama.cpp `620d2225c` without any patch, the libraries of kit r28-stock / R71 | no Vollie environment variable |
| **V** Vollie 1 | campaign 1's shipped libraries (app 2.3.0+45) | campaign 1's shipped configuration (R49: skip 117, two-stage head and the rest) |

**Same in both:** campaign 1's frozen file (`vollie-granite-4.0-h-tiny-d6-e6.gguf`, sha256 `5dc1daa0…cb25`), one internal copy, official prompt, 32 greedy tokens, thread count and pinning, mmap, the app's cool-down gate, `decodeTokensPerSec`.
Vollie 1 is not bit-identical to stock: it spends +1.91 % perplexity (*host*, 9.7886 against 9.6051). The ratio is speed at that price.

## 2. Order

A runtime is chosen per process, so every change of arm is an app restart. Eight blocks: **V S S V S V V S**. Each block: load, two warm-ups (not scored), three scored runs. That gives 12 scored runs per arm and four neighbouring pairs of blocks (1-2, 3-4, 5-6, 7-8), two in each order.
Equal treatment is checked, not assumed: per run, page cache and resident file pages at the start, major faults, CPU clocks, temperature, battery, power saving.

## 3. Lines

- **Ratio R** = median over the four pairs of (median of V's three runs ÷ median of S's three runs).
- **"Vollie 1 is faster than stock, same session":** all four pair ratios > 1.00 and R ≥ 1.10. Otherwise it is not confirmed.
- **"The headline's factor of about 2.2 holds":** R ≥ 2.0. **If R < 2.0, the README's campaign 1 line gets a dated correction with R91's two medians and its ratio**, whatever they are.
- Whether 20 tok/s is reached again is reported and not scored.

**Void:** charger in or power saving on: that run. Library hash or model hash wrong: the round. Fewer than two valid scored runs in a block: that pair. Fewer than three valid pairs: "not measured". The app does not start below 60 % battery.

## 4. Predictions (*estimated*, lead's judgement)

| quantity | centre (80 % band) |
|---|---|
| V, median tok/s | 20.0 (15.0 to 22.5) |
| S, median tok/s | 14.0 (9.0 to 17.5) |
| R | 1.42 (1.20 to 1.90) |

P(faster confirmed) 0.90. P(R ≥ 2.0) 0.07.

## 5. Not covered

One phone, one file, one session. Llama.cpp's default repacking is off in both arms, as in R25 and R71, because the phone kills the app with it on; the app's load settings are the same for both.

*Correction 2026-12-26 (lead, before the app was finished and before any R91 data): the second sentence of this section is wrong.* Weight repacking is **on in both arms.** All 48 runs of R71's two reference segments have `repack_loaded = true`, and the shipped 2.3.0+45 rule (`canCopyWeights`) turns it on for a phone with this much memory. The kill by Android came from an earlier all-Q4_0 file, whose copy was 3.6 GB; this file's copy is about 0.7 GB. Repack on is llama.cpp's own default, so it also gives stock its normal speed. The programmer found the error. No line or prediction moves: the 1.31 they rest on was measured with repacking on.

## 6. Build under test

Built 2026-12-27; [build report](../reports/r91-work/build-report.md). The lead read the measuring code and checked the APK's libraries, signature and strings.

| file | sha256 |
|---|---|
| `vollie-vs-stock-1.0.0+1-r91.apk` ("Vollie vs stock", `com.insaneutils.vollie.cmp`, 19,622,276 B) | `a99a6bfed75fa8287d5176f831cca78d81e99c6a4b1cf6d0e0bd7c759cfad751` |
| app patch `patches/app-cmp/0001-r91-comparison.patch` | `481ab0a3e281da9dc009580e14422d8b8692f617415195dd5eda1c0eab6146e3` |
| V: `libllama_rt_vollie1.so` / `libggml_cpu_rt_vollie1.so` (byte-identical to app 2.3.0+45) | `d2dfa639…2508` / `195bed88…7f54` |
| S: `libllama_rt_stock.so` / `libggml_cpu_rt_stock.so` (byte-identical to kit r28-stock) | `de2ccec7…cb8c` / `604e0f69…cd0d` |

**Settled in the build (no line moves):** every block starts in a new process, also after a block of the same arm. Before each load the whole model file is read once for its hash, so all blocks start with the same page-cache history: this is a warm-start comparison. At temperature 0 V leaves out samplers that cannot change the result (part of its shipped configuration); S runs them. A run is also void if it has an error, a wrong environment, no recorded power state, or no repacked copy. A repeated block counts with its last attempt. Parser: `tools/r91_parse.py`.

**Checked:** 38 unit tests and the parser self-test (laptop); three full rounds, refusals, kill, charger, stop and resume (Android emulator, no speeds used). **Only the phone can show** speed, core pinning, memory with the copy loaded, the cool-down wait, and Samsung's battery management across the restarts.

**Run steps for the owner:**

1. Install the APK. It is a separate app; the others stay as they are. Open it and download the model (3.16 GB, Wi-Fi).
2. Battery at 60 % or more, then unplug. Power saving off, other apps closed, phone cool.
3. Press **Start R91** and leave the phone alone: about 45 minutes (*estimated*). The app restarts itself before every block.
4. The result goes to Downloads as `vollie-r91-<date>.json`. If the round did not finish, press **Save result to Downloads**. Send the file either way.

Not on the same battery charge as R90: each round needs a cool, charged phone.
