# c3 memo-16 work (Tom): host tests E-T33, E-T34, E-T35 (no-sub plain Q4_0 dot)

- **Date:** 2026-12-05. **Author:** tom, `claude-opus-5-5`. Not committed. No kit built, nothing uploaded, nothing ran on the phone.
- **Tests:** [memo-16](../memo-16-compute.md) §2 (E-T33 = Bonnie H1, E-T34 = H2 + H4, E-T35). The change is Ebony's
  ([ebony-compute.md](ebony-compute.md) §2, [ebony_nosub.c](ebony_nosub.c)); the op counts are Bonnie's ([bonnie-compute.md](bonnie-compute.md) §1.2).
- **Labels.** Perplexity, tok/s, ms and ratios of them are *host* (the owner's Apple M4 Pro, checked with `sysctl`; relative only).
  Instruction counts are read from the Android build (*source*, not a measurement); cycle floors from them are *estimated*.
  Triples are Yi / Llama-2 / DeepSeek.

## Summary

| test | kill line (memo-16 §2) | result | verdict |
|---|---|---|---|
| E-T33 identity | any chunk differs | 20 chunks at `-b 512`, `-ub 32`, `-ub 1` identical on all three; greedy 32 tokens, fp16 hidden states, top-64 ids and logit gaps byte-identical on all three | **pass** |
| E-T34 op count | stock ≤ 10 or no-sub ≥ 9 vector-pipe ops per 32 weights | stock **12**, no-sub **8** (in the kit's own `libggml-cpu-android_armv8.2_2.so`) | **pass** |
| E-T34 host decode | one-thread decode time ratio above 0.95 | time on ÷ off **0.843 / 0.837 / 0.847** (one thread), 0.889 / 0.885 / 0.901 (four) | **pass** |
| E-T34 llvm-mca | (K ÷ stock above 0.85, Bonnie H4) | not run: `llvm-mca` is not on this laptop (no Homebrew LLVM, the NDK has none); I did not install it | not run |
| E-T35 row puzzle | scattered ≈ contiguous per row on host → phone-side cause | one thread: scattered 1.02 to 1.03 × the all-rows per-row cost, contiguous 1.00 (≈, kill condition met); **four threads: scattered 1.13 to 1.14, contiguous 1.01** (not ≈) | **mixed**, see §4: at four threads (R79's case) the host reproduces about a third of R79's excess |

## 1. Patch 0017

- **File:** `patches/llama.cpp-c3/0017-q4-nosub.patch`, 158 lines, sha256
  `7bab72dad65e639149ff00850c5c5995cab1a1b1525752db2d5b217df51f46e9`.
- **Base:** the kit r43 series (the `lab/llama.cpp-c3r43` tree: `patches/llama.cpp` 0001-0003, c1-olmoe 0001-0012, c3 0001 0002 0003
  0005 0007 0008 0009 0010 0012 0013 0014 0015 0016). Tree: `lab/llama.cpp-c3ns`, a worktree at `620d2225c`, with that series as one local
  commit (`e8d5d547f`, `diff -r` equal to `c3r43`) and 0017 uncommitted. `git apply --check` passes on a clean export of that commit.
- **Changes:** `ggml/src/ggml-cpu/arch/arm/quants.c`, `quants.h`, `ggml-cpu.c`. No numerics change (identity in §2). Off by default.
- **Switch:** `VOLLIE_Q4_NOSUB=1`, read at every graph start (as `GGML_Q3K_VEC`), so it can change between runs of one load. Any other
  value or unset = stock. When on, the process prints one line `vollie: VOLLIE_Q4_NOSUB=1, plain Q4_0 dot in bias form (c3 0017)`.
- **What it does:** in `ggml_compute_forward_mul_mat_one_chunk`, for a Q4_0 `src0` with one row per `vec_dot` call (always so without
  i8mm), each thread makes the bias table of the current activation column (`c` = −8 × lane sums by two `SDOT`s against −8, `dy` = the
  Q8_0 scales as f32; 2.5 KB at 4,096 inputs, 6.9 KB at 11,008, on the stack) and runs `ggml_vec_dot_q4_0_q8_0_nosub` on each row. The
  float steps, their order and the scalar tail are stock's.
- **Where it can run:** only in builds with NEON + dotprod and without SVE (the phone's `android_armv8.2_2`; the host build). Elsewhere the
  switch is a no-op. All four Android CPU variants (8.0_1, 8.2_2, 8.6_1, 9.2_1) compile with it (NDK r28, checked).
- **Generic:** every Q4_0 MUL_MAT of any model on the plain path (`--no-repack` / choice A), prefill and decode. Repacked weights take
  the repack kernels and never reach it.
- **Not covered:** 0015's R1 row-skip path (`vollie_r1_rows`) still calls the stock dot. If the D1 kit wants R1 and no-sub together, that
  is one more call site.
- **Table cost (ponytail note in the code):** the table is remade per thread per 64-row chunk (decode) and per 16-row tile (batches),
  about 1/64 and 1/16 of a row's work per row; a per-op table would need a barrier.

## 2. E-T33: identity (*host*)

- **Build:** `lab/llama.cpp-c3ns/build-h`, CMake cache equal entry for entry to `c3r43a/build-h` (E-T25 / r43's host configuration):
  `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`, `GGML_NATIVE=OFF`, llamafile, OpenMP, KleidiAI and Metal off.
- **Is this the phone's path?** Yes, as far as source and flags decide it. The compile line is `-march=armv8.2-a+dotprod+fp16`, so
  `__ARM_FEATURE_DOTPROD` is set and `__ARM_FEATURE_MATMUL_INT8` and SVE are not, as in the phone's `android_armv8.2_2` module: `nrows` is 1
  and `vec_dot_q4_0_q8_0` takes the same NEON block. `--no-repack` keeps the weights in `CPU_Mapped` (logs: no `CPU_REPACK` buffer). The
  compiler differs (AppleClang 16 here, NDK r28 clang on the phone); both fuse the `vmlaq_n_f32` into `FMLA` in stock and no-sub alike
  (seen in the NDK disassembly, §3), so the float steps match on the phone build too. The identity on the phone build itself is not run.
- **Perplexity:** `llama-perplexity -c 512 -b 512 -t 8 --no-repack --chunks 20`, wikitext-2 test, at `-b 512`, `-ub 32`, `-ub 1`, switch off
  against on, same binary. Earlier identity checks used 4 / 4 / 2 chunks (tom-r43-build §3); this uses 20 at each setting. Every one of
  the 20 running PPL values and the final line (PPL ± error) is identical:

  | subject | `-b 512` (chunk 20) | `-ub 32` | `-ub 1` |
  |---|---|---|---|
  | Yi | 8.7669 = | 8.7646 = | 8.7630 = |
  | Llama-2 | 8.6220 = | 8.6200 = | 8.6235 = |
  | DeepSeek | 9.0760 = | 9.0756 = | 9.0729 = |

- **Switch off equals the kit series:** Llama-2 with the switch off reproduces r43's `id-C-nr-*` logs (the r43 build) at all three
  settings over their chunks (5.7960 6.3465 7.0095 7.9912 / 5.7585 6.3287 7.0014 7.98… / 5.7924 6.3426).
- **Greedy tokens:** the official prompt (`tools/c2_official_prompt.txt`), the model's chat template, prompt in one batch, 32 greedy
  tokens, 4 threads, `-ub 1`-style decode; Yi with `VOLLIE_VOCAB_CONTROL=6` as the app. Tool: `tools/c3_head_dump.cpp` with one line added
  (`mp.use_extra_bufts = false`, choice A; scratch copy, not in the repository). Prompt tokens 156 / 186 / 153. On against off: token ids,
  fp16 hidden states, top-64 ids and logit gaps all byte-identical (`cmp`) on all three.
- **Logs:** `lab/c3/logs/m16/<subj>-<0|1>-<b512|ub32|ub1>.log`, `g-<subj>-<0|1>.*`, `times.txt`. Driver: [tom_m16_ppl.sh](tom_m16_ppl.sh).
- Wall time: 10:23 to 11:50 KST.

## 3. E-T34: op count and host decode

**Op count** (*source*: `llvm-objdump -d` of the Android modules; inner loop, two blocks = 64 weights per iteration):

| function | module | loop instructions | vector-pipe ops per 32 w | loads per 64 w |
|---|---|---|---|---|
| `ggml_vec_dot_q4_0_q8_0` (stock) | kit r43's shipped `libggml-cpu-android_armv8.2_2.so` (sha256 `cf5fbfd4…`, = tom-r43-build §4) | 38 | **12**: 2 MOVI #0xf8 + 2 MOVI #0 (inside the loop), AND, USRA, ADD, 2 SDOT, SCVTF, 2 FCVT, FMUL, FMLA | 9 |
| `ggml_vec_dot_q4_0_q8_0_nosub` (0017) | `lab/c3/m16libs/ns/libggml-cpu-android_armv8.2_2.so` (`android/build_cpu.sh`, KleidiAI on as the kit; sha256 `06fee02d…`) | 32 | **8**: AND, USHR, 2 SDOT, SCVTF, FCVT, FMUL, FMLA | 9 |
| `ggml_vollie_q4_nosub_prep` | same | 11 per block | 2 SDOT, FCVT, MOVI per 32 activations, once per column per chunk | 3 |

- Bonnie's count is confirmed exactly in the kit's build: 12 → 8 (ratio 0.67).
- With `tools/c3_a78_pipes.py`'s A78 rules (SCVTF V0-only at half rate) and the scalar FCVT / FMUL put on the vector pipes as Bonnie did,
  the issue floor per 64 weights is 13 → 9 cycles (*estimated*, ratio 0.69). Without the scalar FP ops: 10 → 7.
- `llvm-mca -mcpu=cortex-a78`: not run (§Summary).
- Files: `lab/c3/m16libs/stock.s`, `nosub.s`, `prep.s`.

**Host decode** (`llama-bench --repack 0 -p 0 -n 64 -r 3`, invocations in ABBA order off/on/on/off per subject and thread count, quiet
machine; tok/s per invocation, *host*):

| subject | 1 thread off | 1 thread on | time on ÷ off | 4 threads off | 4 threads on | time on ÷ off |
|---|---|---|---|---|---|---|
| Yi | 7.53, 7.55 | 8.95, 8.95 | **0.843** | 26.97, 25.18 | 29.69, 28.99 | 0.889 |
| Llama-2 | 6.65, 6.69 | 7.98, 7.96 | **0.837** | 21.85, 21.60 | 24.57, 24.52 | 0.885 |
| DeepSeek | 6.67, 6.71 | 7.90, 7.90 | **0.847** | 21.92, 21.95 | 24.42, 24.28 | 0.901 |

- The whole decode (head, attention, norms included) gets 15 to 16 % faster on one thread, 10 to 12 % on four. Same direction on all
  three; the four-thread gain is smaller, as expected if the host loop leans on memory more at four threads.
- Log: `lab/c3/logs/m16/speed-et34.jsonl.txt`. Driver: [tom_m16_speed.sh](tom_m16_speed.sh).

## 4. E-T35: why 70 % of `gate` rows cost 94 % (R79)

- **Bench:** [tom_rows.c](tom_rows.c) (`cc -O3 -march=armv8.2-a+dotprod+fp16`). A `gate`-shaped Q4_0 matrix (11,008 × 4,096, 25.4 MB,
  random), a ring of 12 copies (304 MB) so that every mat-vec reads a cold copy; persistent threads, 64-row chunks claimed from a shared
  counter, each chunk's kept rows dotted in order (0015's loop). Sets: all rows; the first 70 % (contiguous); R77's 12 real 70 % masks
  (`lab/c3/bench/udmask-<subj>.bin`, `r38_mkmask.py`'s picks). Both kernels; every kept row is checked bit-equal to the all-rows stock
  result (both kernels, every set). 40 reps, sets and kernels interleaved with the order rotated per rep; medians.
- **Per-row cost** = (ms ÷ kept rows) ÷ (all-rows ms ÷ 11,008), stock kernel (*host*):

  | threads | all rows (ms) | contiguous 70 %: time ÷ all, per row | real masks (12): time ÷ all | per row |
  |---|---|---|---|---|
  | 1 | 1.020 | 0.699, **0.998** | 0.715 to 0.723 | **1.021 to 1.032** |
  | 4 | 0.283 | 0.707, **1.010** | 0.788 to 0.799 | **1.126 to 1.141** |

  - The twelve masks of the three subjects behave alike (spread under 0.015).
- **No-sub on the same sets** (time ÷ stock, same set): all rows 0.823 (1 thread) / 0.910 (4); contiguous 0.832 / 0.900; real masks
  0.872 to 0.885 / 0.951 to 0.969. So the scattered row list also eats part of the no-sub gain at four threads.
- **Reading:**
  - One thread: scattered ≈ contiguous (within 3 %). Here the kill condition holds.
  - Four threads (R79 ran four): scattered rows cost 12 to 14 % more each than contiguous ones, so 70 % of rows take 79 % of the time
    (R79 on the phone: 93.5 to 95.6 %, *device*). The host shows a real scattering penalty, but it explains about 9 of R79's 24
    excess points; the other 15 are not reproduced here and are phone-side (bus, prefetch, or clock), or come from what R79's `gate`
    time also held: 0015's per-thread threshold select (`r1sel`, 551 of 4,800 µs in r43's host profile).
  - The four-thread host loop is not purely arithmetic-bound either: no-sub saves 9 % at four threads against 18 % at one.
- **Verdict on the kill line:** not met as written at four threads (scattered is not ≈ contiguous there); met at one thread. The lead
  decides whether that lowers the no-sub P. My reading: the host does not clear the risk Ebony named, it narrows it.
- Logs: `lab/c3/logs/m16/rows-et35-t1.txt`, `rows-et35-t4.txt`.

## 5. Hashes

| item | sha256 |
|---|---|
| `patches/llama.cpp-c3/0017-q4-nosub.patch` | `7bab72dad65e639149ff00850c5c5995cab1a1b1525752db2d5b217df51f46e9` |
| host `llama-perplexity` / `llama-bench` | `f88f5285…5f58` / `146e0502…9fa0` |
| host `libggml-cpu.0.27.0.dylib` / `libllama.0.7.0.dylib` | `aa2600f9…a6b` / `aaa782f8…3cf9` |
| NDK `libggml-cpu-android_armv8.2_2.so` with 0017 (not a kit) | `06fee02d17ad719615a0c22c402c6fbc9237d89460598b1f968befbd73dbfb6c` |
| NDK `libllama.so` from the same build | `575a978b3ff354bd1005a6f1770ea677058ec8cf1ee860539fd24499807c6a85` |
| [tom_rows.c](tom_rows.c) / [tom_m16_ppl.sh](tom_m16_ppl.sh) / [tom_m16_speed.sh](tom_m16_speed.sh) | `184bb2c4…3f7f` / `a38c512f…da80` / `be512a70…c10c` |

## 6. Not done, limits

- `llvm-mca` (not installed; `brew install llvm` would give it, the owner's call).
- Identity on the phone's own build (NDK clang): the disassembly shows the same `FMLA` fusion in both kernels, but no NDK-build
  perplexity was run (no arm64 Linux PPL run this round).
- Full-set perplexity: not needed for an identity test; 20 chunks × 3 settings × 3 subjects were run.
- Housekeeping for Annie or the lead: the series README needs a row for 0017. `lab/llama.cpp-c3ns` is the tree to build a D1 kit from.
