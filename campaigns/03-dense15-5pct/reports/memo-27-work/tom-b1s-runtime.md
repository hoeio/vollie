# memo-27 work: Tom, b1s in the runtime (patch c3 0035) and its host gates

- **Date:** 2026-12-23 to 2026-12-24. **Author:** tom, `claude-opus-5-5`. Host: the owner's laptop, Apple M4 Pro (`sysctl` checked).
  Hand-off: lead, 2026-12-23, owner-approved (R85 "What follows", `prereg/R85-b1s-microbench.md` §5).
- **Labels.** Everything here is *host*. No timing is reported: the laptop ran other projects' processes throughout, so host times
  are contended and say nothing, not even relatively. Nothing ran on the phone. Not committed, pushed, tagged or uploaded.
- **Laptop rules kept.** One heavy process at a time. Host builds at `-j 4`. The NDK module build ran at `-j 2` under
  `taskpolicy -b nice -n 19`. Every perplexity run went through `memo-26-work/tom_p1_run.sh`: start at ≥ 40 % free memory, kill
  below 20 %. The guard never fired; free memory stayed 44 to 78 %. Only PIDs I started were stopped: one restart of my own driver,
  moved to `nohup` because of the 2 h background limit.

## 1. The patch

`patches/llama.cpp-c3/0035-q4-b1s.patch` (127 lines, 3 files). It changes three files:
- `arch/arm/quants.c`: `ggml_vec_dot_q4_0_q8_0_b1s`, inside 0017's `#if` (NEON, dotprod, no SVE).
- `quants.h`: the declaration and `VOLLIE_B1S_MAGIC 0x4B400000`.
- `ggml-cpu.c`: the call site and the environment read.

The kernel is `tools/c3_b1s_bench.c`'s `b1s`, the same code R85 D-ID checked on the phone:
- the main loop handles four blocks per pass;
- the scale gather keeps its empty `asm` pin;
- a leftover pair uses 0017's pair step with the magic convert;
- an odd last block uses stock's tail.

**Call site.** It reuses 0017's call site, its guard, `ggml_vollie_q4_nosub_prep` and the per-column cache. The bench's b1s table is
0017's table with M added to every lane. So when b1s is on, the call site adds `VOLLIE_B1S_MAGIC` to the `4 × nb` table entries once
per column, right after the prep. No new prep function was needed.

**Environment semantics.** The variables are read at every graph start, next to `VOLLIE_Q4_NOSUB`.

| `VOLLIE_Q4_NOSUB` | `VOLLIE_Q4_B1S` | plain one-row Q4_0 × Q8_0 dot | 0018 marker |
|---|---|---|---|
| unset / not 1 | unset / not 1 | stock (exactly the runtime without 0035) | `q4ns=0` |
| 1 | unset / not 1 | 0017 no-sub (unchanged) | `q4ns=1` |
| unset / not 1 | 1 | b1s (works alone) | `q4ns=2` |
| 1 | 1 | b1s (b1s wins) | `q4ns=2` |

- Only the value `1` turns a knob on. Any other value counts as unset, as in 0017.
- With b1s on, stderr gets `vollie: VOLLIE_Q4_B1S=1, plain Q4_0 dot b1s (c3 0035)` once per process.
- On a build without dotprod (or with SVE), `VOLLIE_NOSUB_BUILT` is 0 and neither knob does anything.

**Applies with other patches** (checked with `git apply` on clean exports, 2026-12-23):
- after 0033, i.e. kit r51's series. The result is byte-equal to the work tree `lab/llama.cpp-c3b1s`.
- after 0034;
- after 0032;
- after 0032 + 0034;
- 0032 also applies on top of 0035.

With 0032 on, its masked input goes through the stock op, so it reaches the same call site. b1s would then serve the masked plain
path too. That combination was not run.

## 2. Gates (*host*)

**Trees and builds.**
- **Work tree:** `lab/llama.cpp-c3b1s`. It is a clone of `lab/llama.cpp-base` at `620d2225c`, plus `patches/llama.cpp/0*`,
  `patches/llama.cpp-c1-olmoe/0*` and `lab/c3/r51series`. Every changed file is byte-equal to `lab/llama.cpp-c3r84` (kit r51's
  tree). The trees `-c3r84`, `-c3p1` and `-c3r86b` were not touched.
- **Host builds** use memo-26's flags: armv8.2-a+dotprod+fp16; KleidiAI, llamafile, Metal, BLAS and OpenMP off.

| build | what | `libggml-cpu.dylib` sha256 |
|---|---|---|
| `build-base` | tree before 0035 | `e3548aad…7565` |
| `build-b1s` | tree with 0035 | `43e2a7c9…07fe7` |
| `build-ctl` | 0035 with a temporary corruption (FSUB constant 12582913.0f), source restored afterwards (`cmp` checked) | `fb2aa7c7…33df` |

- Building with 0035 added no warning; both builds show the same two warnings, which are in `llama-vollie-probe.cpp`.
- The control is not in the patch; `grep "CONTROL ONLY"` on the tree finds nothing.

### Gate 1: kernel identity as compiled in the runtime: PASS

- **Harness:** `tom_b1s_libcheck.c`. It includes the bench's data generator and its modes (widths covering every value of nb mod 4,
  scale, nibble and activation modes) and links `build-b1s`'s `libggml-cpu`.
- **Kernels under test:** the runtime's own exported `ggml_vec_dot_q4_0_q8_0`, `ggml_vollie_q4_nosub_prep`, `…_nosub` and `…_b1s`.
  It compares their float results with `memcmp`.

**1,000,000 rows** (`lab/c3/b1s/gate1-libcheck-1M.log`):

| comparison | mismatches |
|---|---|
| runtime stock vs runtime no-sub | **0** |
| runtime stock vs runtime b1s | **0** |
| runtime stock vs the bench's copy of stock | 0 |

**Broken variants (must be > 0):**

| control | mismatches |
|---|---|
| runtime b1s with the table off by one (M + 1) | 440,688 |
| the bench's `bad_o` (float order) | 333,037 |
| `build-ctl`'s compiled b1s, loaded with `DYLD_LIBRARY_PATH`, 100,000 rows | 42,902 (`gate1-libcheck-ctl.log`) |

In the `build-ctl` run, its M + 1 table cancels the +1 constant and gives 0 mismatches, as it must.

### Gate 2: runtime identity, per-chunk perplexity: PASS

**Settings.**
- Phone path: `--no-repack`, `-c 512 -t 8`, `--chunks 10`, `lab/c3/text/wiki.test.raw`, served files `lab/c3/models/*-q4_0.gguf`.
- Driver: `tom_b1s_gates.sh`. Comparison: `tom_b1s_compare.py` (exit 0, "GATES PASSED").
- Logs: `lab/c3/logs/b1s/`. Run 2026-12-23 16:53 to 2026-12-24 03:44.

**Arms.**
- `base`: `build-base`, knobs unset.
- `unset`: `build-b1s`, knobs unset.
- `b1s`: `build-b1s`, `VOLLIE_Q4_B1S=1`.
- Extra: `nosub` (`VOLLIE_Q4_NOSUB=1`) and, on Llama-2 at `-ub 1` only, `both` (both knobs set).

**Evidence beyond the 4-decimal values.** Every run also wrote llama-perplexity's `--kl-divergence-base` file. Per scored token, that
file holds two raw float32 values computed from all logits (the scale and `min_log_prob`, which carry `max_logit` and `log_sum_exp`)
and the 16-bit quantised log-probabilities. Its sha256 is in `kl-sha256.txt`; the files themselves were deleted after hashing
(0.16 to 0.52 GB each). Equal hashes are much stronger evidence than the printed values. They are still not a full float32 logits
comparison: a change that left `log_sum_exp`, `max_logit` and every 16-bit bin unchanged would pass.

| model | setting | chunk 1 / chunk 10 (running), base | unset | b1s | nosub | both | kl sha256 (all arms) |
|---|---|---|---|---|---|---|---|
| Llama-2 | `-b 512` | 5.7960 / 8.9691 | = | = | = | – | `110d6e66…` |
| Llama-2 | `-ub 32` | 5.7585 / 8.9672 | = | = | = | – | `fe2c5369…` |
| Llama-2 | `-ub 1` | 5.7924 / 8.9736 | = | = | = | = | `27abf9b0…` |
| Yi | `-b 512` | 5.0304 / 9.0089 | = | = | = | – | `261fa72e…` |
| Yi | `-ub 32` | 5.0233 / 9.0121 | = | = | = | – | `78454341…` |
| Yi | `-ub 1` | 5.0319 / 9.0115 | = | = | = | – | `08356a00…` |
| DeepSeek | `-b 512` | 5.1276 / 9.7007 | = | = | = | – | `9ab76eb1…` |
| DeepSeek | `-b 512 -ub 32` | 5.1433 / 9.6881 | = | = | = | – | `b9d8742c…` |
| DeepSeek | `-b 512 -ub 1` | 5.1656 / 9.6927 | = | = | **NOT RUN** | – | `160d2bdc…` |

- "=" means all 10 printed chunk values are identical to base and the kl file hash is identical.
- **DeepSeek `-ub 1` nosub was NOT RUN.** It is an optional arm that the gate does not ask for. I skipped it because of host time:
  under contention that cell ran at about 8 to 37 min per chunk. The log file holds only a "NOT RUN" line, so the runner skipped it.
  The lead accepted this.

### Gate 3: proof the b1s path ran: PASS

- **Log line.** `vollie: VOLLIE_Q4_B1S=1 … (c3 0035)` appears once in each of the 19 `b1s`, `ctl` and `both` logs. No `base` or
  `unset` log has any `vollie: VOLLIE_Q4` line.
- **Control.** The control arm is `build-ctl` with `VOLLIE_Q4_B1S=1`, 2 chunks. In every cell it changes the per-chunk perplexity:

| model | setting | chunk 1, 2 (ctl) | chunk 1, 2 (base) |
|---|---|---|---|
| Llama-2 | `-b 512` | 5.8546, 6.3939 | 5.7960, 6.3465 |
| Llama-2 | `-ub 32` | 5.8455, 6.3885 | 5.7585, 6.3287 |
| Llama-2 | `-ub 1` | 5.8526, 6.3965 | 5.7924, 6.3426 |
| Yi | `-b 512` | 4.9465, 6.9225 | 5.0304, 6.9692 |
| Yi | `-ub 32` | 4.9368, 6.9237 | 5.0233, 6.9392 |
| Yi | `-ub 1` | 4.9688, 6.9362 | 5.0319, 6.9508 |
| DeepSeek | `-b 512` | 5.1113, 6.9714 | 5.1276, 6.9581 |
| DeepSeek | `-ub 32` | 5.1419, 6.9863 | 5.1433, 6.9641 |
| DeepSeek | `-ub 1` | 5.1383, 6.9799 | 5.1656, 6.9834 |

So with the knob on, b1s computes the model's plain Q4_0 rows in batched prefill and in single-token decode alike. I added no
counter; the control is the proof.

### Gate 4: NDK build and the compiled loop: PASS

- **Build:** NDK r28 (clang 19.0.1), configured exactly as `android/build_cpu.sh`: KleidiAI ON, all CPU variants, android-28.
  Target `ggml-cpu-android_armv8.2_2` only (my own module, as the lead asked). rc 0.
- **Warnings:** 13, all in vendored KleidiAI sources (`-Wdouble-promotion`); none in `ggml/`. Compiling `quants.c` alone with the
  module's full warning flags gives 0 warnings. `libggml-cpu-android_armv8.2_2.so` (unstripped, scratch) has sha256
  `a5c74a17…bbc4`; it is not a kit file.
- **Flags.** The module's compile line uses `-march=armv8.2-a+dotprod+fp16` with no `-mcpu`, which is the kit's real flag. The bench
  build of `tom-b1s.md` used `-mcpu=cortex-a78`.

**The loop**, from `llvm-objdump` of `ggml_vec_dot_q4_0_q8_0_b1s` in the built `.so`:
- **Main loop (4 blocks per pass): 53 instructions = 13.25 per block**, the same as `tom-b1s.md` §2.
- Gather: LDRH ×4 (2 `ldurh` + 2 `ldrh`), ORR ×3 (shifted), FMOV d ← x ×1, FCVTL ×1, FMUL ×1.
- SDOT ×8, FADD ×4, FMLA by element ×4.
- **No lane loads** (`ld1 {v.h}[k]`) and **no SCVTF in the loop.** The FSUB compiles to `fadd` with a dup of `0xcb400000`
  (−12,582,912), which is the same IEEE operation.
- The function's only SCVTF is in stock's scalar tail (the odd last block), which is the same as stock and 0017.

## 3. Files (sha256)

| file | sha256 |
|---|---|
| `patches/llama.cpp-c3/0035-q4-b1s.patch` (new) | `9dbce4abe66a77ad3ab35aecca00f487b358d16d69e1c716149ff5ee7677b2cd` |
| `patches/llama.cpp-c3/README.md` (section 0035 appended) | `be379e1deff8e95d1aeb65cc8e067ad6f5ae8e5a6657fb0e26b071aba06d1fde` |
| `reports/memo-27-work/tom_b1s_libcheck.c` (new) | `3eb2dae3c61436902566100c36fae0d68f57583291d5e4fedea9911b04ce2b8c` |
| `reports/memo-27-work/tom_b1s_gates.sh` (new; root derived from the script's path) | `fa5d5b5a1f8e963807ec79075b6669e81a95d5922b40915a3fcf82aa2095b8d7` |
| `reports/memo-27-work/tom_b1s_compare.py` (new) | `e6c5a44c7a2577bbea0242d1992735f5f88e9479b8ecd7d5155976eb77adbbe7` |

## 4. Surprises

- **Host contention dominated the wall time.** DeepSeek `-ub 1` ran at 8 to 37 min per chunk, against about 0.6 min for Yi at
  `-ub 1` in the same session.
  - The likely cause: my processes run at nice 5, and 8 spinning threads competed with other projects' processes for the 8 P-cores,
    which `-ub 1`'s barrier-heavy graphs suffer from most.
  - Numerics are not affected; all arms ran under the same conditions.
  - The thread count and polling were left as the gate specifies.
- **The control's effect on DeepSeek is small** (chunk 1 5.1433 → 5.1419 at `-ub 32`), yet still visible at 4 decimals. A one-ulp
  offset in every lane does little on some models. The kl hashes would have caught much smaller changes.

## 5. Not checked

- No phone run and no timing.
- No full-set perplexity. The gate is 10 chunks per cell, as asked.
- Not checked against the full float32 logits: the evidence is the printed values plus the kl-file hashes (§2).
- 0035 + 0032 together was not built or run (apply check only).
- GCC builds: `tom-b1s.md` notes that GCC treats `vmla*` differently.
- NaN or Inf scales: real files have none.
- `memo-26-work/tom_p1_run.sh`, which I reused unchanged, still has the absolute home path on line 6 (not mine to change here).

## 6. What the next kit needs for a no-sub vs b1s decode arm

1. **Libraries:** kit r51's series + 0035; every other patch as in the kit being built.
2. **Arms:** `VOLLIE_Q4_NOSUB=1` (no-sub) against `VOLLIE_Q4_B1S=1` (b1s, set alone), both on the plain-row path. ABBA quads as in
   R80, under a pre-registration of its own and only with the owner's word.
3. **Parser:** `tools/c3_decode_parse.py` requires `q4ns=1` in every arm. It must accept `q4ns=2` for the b1s arm and check that
   each arm's marker matches it (0 / 1 / 2).
4. **Identity:** the replies' tokens must be identical across arms, as in R80; that is the device-side check of this gate.
5. **App:** one button for the round, labelled with its final R-number (owner, 2026-12-23).

**Proposal for a refused CPU pin** (no code). In R85, `sched_setaffinity` to cpu 4 or to cpu 7 failed in some runs and the cpu
differed from run to run; the cause is unknown. The kit could handle it in four steps:
- **Read back.** After every pin, read the mask back with `sched_getaffinity` and sample `sched_getcpu` a few times. Log the errno
  of a refused call (EINVAL: the cpu is offline or outside the cpuset; EPERM) and the content of
  `/sys/devices/system/cpu/online` and `/proc/self/status` `Cpus_allowed_list` at that moment. That distinguishes a hot-plugged
  core from a cgroup cpuset limit.
- **Retry once.** Wait about 100 ms, then pin again (a core that was offline may come back).
- **Re-place and record.** If the pin still fails, move the cell to another core of the same type (A78: 4, 5, 6) and write
  `pin=refused cpu=<asked> ran=<got> errno=<e>` into the cell's line.
- **Score by placement.** The parser and the pre-registration then treat a re-placed cell as valid only if its core type matches;
  otherwise the cell is void.

This follows R85's "refuse, or re-place and say so" and needs no change on the user's phone.

## Lead review, 2026-12-24 03:55

Gates accepted: **pass**. The lead read the patch, reran `tom_b1s_compare.py` on the logs ("GATES PASSED") and checked the kl hashes and the b1s log lines. The README hash in section 3 is out of date since the lead's edit of that section. Section 6's parser item is already done (r86report).
