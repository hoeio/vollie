# memo-25 P0 (Tom): the PD knob `VOLLIE_C3_PD`, patch c3 0028

- **Date:** 2026-12-15 to 16. **Author:** tom, `claude-opus-5-5`. Not committed (the lead commits). Hand-off: lead, 2026-12-15
  (memo-25 `bonnie.md` section 5.1, P0; design: `memo-24-work/tom-desk24.md` T41 section 2.3).
- **Labels.** Every number here is *host* (the owner's Apple M4 Pro laptop). Nothing ran on the phone. The timings are
  relative only and say nothing about the Snapdragon 888.

## 1. What was built

- **Patch:** `patches/llama.cpp-c3/0028-pd-knob.patch` (17 lines, changes only `src/llama-context.cpp`), sha256
  `d6e3e004de691c424f90dc8f87e45ff27adb5aae8e36d9d127b5c4a45fa24c6c`. Applies on kit r46's tree (`git apply --check` on
  `lab/llama.cpp-c3r46`: clean), i.e. after c3 0027 in the r46/r47 series.
- **Change:** in `llama_context::decode`, the ubatch size passed to `memory->init_batch` becomes
  `vollie_pd ? 1 : cparams.n_ubatch`. `vollie_pd` is read once (function-local static) from `VOLLIE_C3_PD`: unset, empty
  or `0` = off. `cparams.n_ubatch` and `llama_n_ubatch()` are not changed, so the app's call pattern (one `llama_decode`
  for the prompt) is unchanged. `encode()` and the graph-reserve path (`init_batch(..., cparams.n_ubatch, true)` at the
  other call site) are not touched.
- **Unset = byte-identical behaviour:** the only change on the off path is the extra ternary on a constant `false`.

## 2. Host setup

- **Trees and builds:** `lab/llama.cpp-c3pd`, a copy of `lab/llama.cpp-c3r46` (kit r46's series). Two builds with the same
  options: `build-kai-a` (without 0028) and `build-kai-b` (with 0028). Options as T30's `build-kai`: Release,
  `GGML_NATIVE=OFF`, `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`, `GGML_CPU_KLEIDIAI=ON` (v1.31.0, fetched),
  `GGML_METAL=OFF`, `GGML_BLAS=OFF`, Accelerate on, OpenMP on; run with `GGML_KLEIDIAI_SME=0`, 8 threads.
- **Deviation (build only):** both builds add `-include cstdio` to `CMAKE_CXX_FLAGS`. Kit r46's `ggml-cpu/vollie-release.h`
  calls `fprintf(stderr, ...)` without `<cstdio>`, which only fails when KleidiAI's `kleidiai.cpp` includes it on Apple clang
  (memo-13 `tom-r38-build.md` met the same with gcc). Same flag in both builds, so the comparison is unaffected. Not fixed
  in the series here (a separate one-line patch if the lead wants it).
- **Model and data:** `lab/c3/models/llama2-7b-q4_0.gguf` (served file), `lab/c3/text/wiki.test.raw`, `-c 512`, 10 chunks.
- **Driver:** `tom_p0.sh` (this folder), serial, each run started only at 1-min load ≤ 6 (start loads 4.5 to 5.4). Logs:
  `lab/c3/logs/p0/<a|b0|b1>-<b512|ub32|ub1>.log`; `a` = build without 0028, `b0` = with 0028 and the knob unset,
  `b1` = with 0028 and `VOLLIE_C3_PD=1`.

## 3. Gates (*host*, running perplexity per chunk as printed by `llama-perplexity`)

| run | [1] | [2] | [3] | [4] | [5] | [6] | [7] | [8] | [9] | [10] |
|---|---|---|---|---|---|---|---|---|---|---|
| a, `-b 512` | 5.7843 | 6.3438 | 7.0093 | 8.0004 | 8.1329 | 7.9216 | 8.0316 | 8.1808 | 8.6544 | 8.9807 |
| b0, `-b 512` | 5.7843 | 6.3438 | 7.0093 | 8.0004 | 8.1329 | 7.9216 | 8.0316 | 8.1808 | 8.6544 | 8.9807 |
| a, `-ub 32` | 5.7574 | 6.3192 | 6.9807 | 7.9816 | 8.1259 | 7.9182 | 8.0284 | 8.1744 | 8.6472 | 8.9729 |
| b0, `-ub 32` | 5.7574 | 6.3192 | 6.9807 | 7.9816 | 8.1259 | 7.9182 | 8.0284 | 8.1744 | 8.6472 | 8.9729 |
| a, `-ub 1` | 5.8090 | 6.3474 | 7.0095 | 7.9937 | 8.1292 | 7.9121 | 8.0210 | 8.1678 | 8.6425 | 8.9700 |
| b0, `-ub 1` | 5.8090 | 6.3474 | 7.0095 | 7.9937 | 8.1292 | 7.9121 | 8.0210 | 8.1678 | 8.6425 | 8.9700 |
| b1, `-b 512` | 5.8090 | 6.3474 | 7.0095 | 7.9937 | 8.1292 | 7.9121 | 8.0210 | 8.1678 | 8.6425 | 8.9700 |
| b1, `-ub 32` | 5.8090 | 6.3474 | 7.0095 | 7.9937 | 8.1292 | 7.9121 | 8.0210 | 8.1678 | 8.6425 | 8.9700 |
| b1, `-ub 1` | 5.8090 | 6.3474 | 7.0095 | 7.9937 | 8.1292 | 7.9121 | 8.0210 | 8.1678 | 8.6425 | 8.9700 |

- **Gate 1 (knob unset = build without the patch): pass.** Identical at all 10 chunks at `-b 512`, `-ub 32` and `-ub 1`.
- **Gate 2 (knob set: `-b 512` and `-ub 32` equal `-ub 1`): pass.** All 10 chunks equal the `-ub 1` values of both builds;
  no difference at the printed digits. The `-b 512` row (a) also reproduces T30's stock `-b 512` values for chunks 1 to 4
  (5.7843, 6.3438, 7.0093, 8.0004).
- Equality is at the 4 printed decimals of `llama-perplexity` (the project's usual check).

## 4. Prefill wall time per token (*host*, relative only)

Evaluation time from the log's "calculating perplexity" stamp to "Final estimate", over 10 × 512 = 5,120 positions.
One run per cell, so the spread between a and b0 (same code path) shows the noise.

| setting | knob off (a / b0) | knob on (b1) | on ÷ off |
|---|---|---|---|
| `-b 512` | 47.9 / 43.3 s = 9.35 / 8.45 ms per token | 105.3 s = 20.6 ms per token | 2.20 / 2.43 |
| `-ub 32` | 35.4 / 35.6 s = 6.90 / 6.96 ms per token | 104.6 s = 20.4 ms per token | 2.96 / 2.94 |
| `-ub 1` | 104.1 / 103.1 s = 20.3 / 20.1 ms per token | 103.1 s = 20.1 ms per token | 1.00 |

- With the knob on, every setting runs at the `-ub 1` rate, as designed. On this host a batched prefill is 2.2 to 2.4 times
  faster per token than single-position passes at `-b 512` (2.9 at `-ub 32`). The phone's ratio is not this one; memo-25's
  prefill estimates (9.7 / 13.3 / 10.0 s on the lane) are not checked by these numbers.

## 5. Not done

- No device run; no other model (P0's gate is Llama-2 only, as handed off; the knob has no model-specific code).
- The `-include cstdio` build fix is not in the series.
