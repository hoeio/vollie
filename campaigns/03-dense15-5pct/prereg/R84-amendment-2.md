# R84 amendment 2: kit r50 (block C, the Q6_K output head on the Adreno, model-free) and automatic upload

**Date:** 2026-12-22, before any R84 device data exists (`prereg-R84` at `faec45e`, tagged by the owner 2026-12-21). **Author:** lead.
**Owner:** "아직 R84를 안 돌렸으니 지금 넣어도 되지 않을까요?" then "좋습니다." (2026-12-21), on the lead's proposal to add memo-26's
D2 head cell to R84 as a last block. Amendment 1 (kit r49, upload only) is superseded and is never run; kit r50 carries its upload.

## 1. What changes

- **Kit r50** = kit r48 + `patches/llama.cpp-c3/0031-r84-q6k-head.patch` (probe source only) + `patches/app-c3/0019-kit-r49.patch`
  + `patches/app-c3/0020-kit-r50.patch`, built with the fine-grained results token (write to `HoeioUser/vollie-results` only,
  checked by the lead; in no tracked file). After the last block the report uploads itself to `vollie-results` `r84/<file>`.
- **Block C (`r84c`)** runs after A (`r46a`) and B (`r46b`) behind its own cool-down gate, only with `VOLLIE_C3_R84_Q6K=1` (the app
  sets it). Synthetic Q6_K heads, hidden 4,096 × vocab 64,000 / 32,000 / 102,400 (Yi / Llama-2 / DeepSeek); per subject the full head
  and memo-26's 0.58 GPU share (37,120 / 18,560 / 59,392 rows); both upstream kernels at base `620d2225c`, embedded verbatim, on every
  row count: `q6k2` (`kernel_gemv_noshuffle_q6_K_f32`, sha256 `359d4fe4…187b0f`) and `q6k4g` (`…_o4_global`, sha256 `b3d9b60f…5cf12c43`).
  Upstream's route: `q6k2` for Llama-2 (32,000 ≤ 32,768), `q6k4g` for Yi and DeepSeek. Per cell: pre-flight against the 16 ms cap;
  numerics against ggml's `dequantize_row_q6_K` in float64 (`nbad` = elements off by more than 2^-11 × RMS of the reference);
  20 warm-up + 200 timed launches, `gbs` = Q6_K bytes read / median device time; at the share rows also 10 s beside four CPU threads
  (A2's method). Design and fields: `reports/memo-26-work/tom-kit-r50.md` §3.

## 2. What does not change

A and B: cells, run order, predictions, pass and kill lines, cap, correctness rule, scoring (R84 §4 to §7). Their five kernel hashes
are unchanged; Tom's host check: every deterministic A/B line is identical between an r48-source build and the r50 build, knob set or
unset (`tom-kit-r50.md` §4). The CPU module and 13 of 14 other native libraries are byte-identical to r48's; only `libllama.so`
differs (probe code). A and B are scored exactly as written whatever block C does; a block C fault cannot void A or B (the report is
saved after each block).

## 3. Block C: decision rules (scored as written)

**Correctness.** A kernel's cell counts only with no launch error, `ok` = 1 (`nbad` = 0, no non-finite) and max error / RMS ≤ 1e-4.

**The scored rate g6.** The alone `gbs` of `q6k4g` (the kernel for the two larger heads, and DeepSeek's, the subject that needs B4)
on DeepSeek's share cell. If that cell trips the cap (it fits 16 ms only at about 12.5 GB/s or more, *estimated*), g6 is `q6k4g`'s
alone `gbs` on Yi's share cell (fits at about 7.8 or more), then on Llama-2's share cell (about 3.9 or more). If all three trip,
g6 < 3.9 GB/s. Full-head cells, `q6k2`, and the beside figures (`gpu_gbs`, `gpu_dev_gbs`, `sum_gbs`) are reported, not scored; a
cap trip on any of them is void, not kill.

**Lines** (from memo-26: DeepSeek needs about 5.7 GB/s of head rate to reach 12 at 2,150; at 15 GB/s or more every subject is within
0.1 tok/s of the Z5 centre; all *estimated*):
- **Pass:** `q6k4g` compiles and is correct, and g6 ≥ 15 GB/s. → P7 (B4) is built on upstream's kernels, after P2.
- **Between:** correct and 5.7 ≤ g6 < 15. → P7 stays in the plan, priced at the measured g6 (Bonnie re-runs `bonnie_b4_26.py`).
- **Kill:** `q6k4g` does not compile or is not correct on the 660, or g6 < 5.7 GB/s. → B4 on upstream's kernel is closed; DeepSeek
  stays under 12 in Z5 unless another head route is priced (own kernel, H1). A compile failure counts as a result (kill), not void:
  whether this driver builds upstream's kernel is exactly what the block asks.
- **Void:** block C did not run or did not finish its `q6k4g` cells for reasons other than the kernel (app stopped by the owner,
  gate never passed, report missing the block), or every share cell of `q6k4g` voided by a hang line.

`q6k2` is diagnostic only (Llama-2 needs B4 at 1.0 GB/s at 35 % and not at all at 40 %, memo-26).

## 4. Prediction (judgement and *estimated*; written before the run)

- P(`q6k4g` fails to compile on the 660's driver) about 0.25 (upstream's OPENCL.md: A6x "likely not supported due to the outdated
  driver and compiler"; against that, our Q4_0 upstream kernels have compiled and run on this phone since R74).
- Given it compiles and is correct: g6 centre 24 GB/s, 80 % band 9 to 30 GB/s (memo-26: bandwidth-bound in the lane, ALU-bound
  alone at 26 to 29.5 of arithmetic; R83's row kernel 28.8 GB/s alone, *device*; R75's `_mc3` 8.6, *device*, as the floor case).
- Overall: P(pass) about 0.55, P(between) about 0.12, P(kill) about 0.33 (judgement).

## 5. Build under test

| file | sha256 |
|---|---|
| `vollie-c3-probe-r50.apk` (versionCode 50, 1.50.0+50) | `7a6fa26a9ee274fc2f8a747d14f80013990633a7fe27fbce510cba98b8086087` |
| `BUILD-r50.txt` (token line redacted, "first 6 characters hf_HUO") | `91e5290038c83526e6db87568ea686e2b7fa2168aae422117140077f8a773cf4` |
| `SHA256SUMS` | `a3be9aea04a9839d44ca3aadffcfa2358b96d918fbab7d0440bd895f255ba34f` |
| `patches/llama.cpp-c3/0031-r84-q6k-head.patch` | `5108d1eb5b1f91778fc83a4bcc84858977f2422f0a46c68645fb0887b74b7117` |
| `patches/app-c3/0019-kit-r49.patch` | `8269b42873e70518f50cb46892df35cd1d7657b9d0885da9ea0df4abdaa4467e` |
| `patches/app-c3/0020-kit-r50.patch` | `6741294107b04684383f476e3307086f8d8f17bacce943b45d5dc2711312857a` |
| `tools/c3_probe_parse.py` (r50 block C report, scores nothing) | `83a8c603b678a536a04c9eb8c846d7b45506b64f319c52837908ad70205d1177` |

Not checked anywhere before the run: both Q6_K kernels on the phone (the host's OpenCL 1.2 cannot compile them), a cap trip during
the beside window, and the hang paths of block C. Perplexity identity of 0031 was not run (it changes only the probe source, which
the model graph does not call).

## 6. The run, for the owner (replaces R84 §8 steps 1, 2, 4, 6; steps 3 and 5 unchanged)

1. Create tag `prereg-R84-a2` on the commit that adds this file (the lead gives its hash). The lead uploads kit r50 to
   `HoeioUser/vollie-kits` as `r50/` after the push.
2. Download `r50/vollie-c3-probe-r50.apk`; `shasum -a 256` must print `7a6fa26a…8b8086087` (full value in §5). Install over r48 or
   r47 without uninstalling.
3. Phone state as R84 §8 step 3 (charger out, power saving off, deep-sleeping label, 30 min rest screen off, no probe before, recent
   apps cleared).
4. Research kit page: **Run c3 probe r50 (R84: strip v2, attribution, F under the cap, Q6_K head)**. About 8 to 19 min in all
   (*estimated*; block C 2 to 4 min plus up to 3 min of its gate). Do not use the phone, but watch the screen.
5. UI safety as R84 §8 step 5 (stop on screen corruption or "not responding"; note the time and block).
6. The report uploads itself (the kit note says Uploaded … r84/<name>). On UPLOAD FAILED press "Upload c3 probe to HF" on Wi-Fi; the
   file `vollie-c3probe-r50-<time>.json` stays in Downloads. Send the one-line note: screen faults or dialogs (when, which block),
   whether you stopped the run, the deep-sleeping label used.
