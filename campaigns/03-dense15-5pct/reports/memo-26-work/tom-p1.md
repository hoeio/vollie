# memo-25 P1 (Tom): the column rule on the runtime's CPU path, patch c3 0032

- **Date:** 2026-12-22. **Author:** tom, `claude-opus-5-5`. Not committed, pushed, tagged or uploaded (the lead commits).
  Hand-off: lead, 2026-12-21, owner-approved (memo-25 `bonnie.md` §5, row P1).
- **Labels.** Every perplexity here is *host* (the owner's Apple M4 Pro laptop, 24 GB). Host timings are relative only
  and say nothing about the Snapdragon 888. Nothing ran on the phone.
- **Owner's memory rule** (a Lean job on the laptop): one heavy process at a time (every build and run was serial),
  builds at `-j 4`, every run started at ≥ 40 % free memory and was watched every 10 s by `tom_p1_run.sh` (kill below
  20 %; never triggered: free memory stayed 66 to 79 %). Models mmap'd; the strip copies are disk files, mmap'd read-only.
- **Status: stage 1 done** (kernel, sidecar, gate (a) and gate (c) on Llama-2, knob-unset identity, refusals, NDK
  compile); **stage 2 done for Llama-2** (gate (b) passes at `-ub 1` and `-b 512`). Gates on DeepSeek and Yi are not run
  (§6). Nothing is running on the laptop now.

## 1. Files (sha256)

| file | sha256 | what |
|---|---|---|
| `patches/llama.cpp-c3/0032-p1-column-rule.patch` (new, 6 files, +366 lines) | `9586bcee72a42b3bd24f0fa76fe506513bf5480e2bfe9318cbb63f8da78b50cb` | the runtime change |
| `patches/llama.cpp-c3/README.md` | (section 0032 appended) | patch description |
| `tools/c3_col_table.py` (new) | `a2ef440ee183bc49712c22366a8d0c4b2d3c4cc68a51d4bf08d39b3dc7382277` | the committed sidecar generator (`--selftest`) |
| `reports/memo-26-work/tom_p1_run.sh` | `6177da82f3d377fb55db9dbb46d02d52e2aaa830796ec32d4986f4665a4cfe2b` | one memory-guarded run |
| `reports/memo-26-work/tom_p1_stage1.sh` | `3f5789f5483676f5d544b7ee62b2e458ab161e83a5ab12be6e975cc3bca0c74f` | identity, gate (a), gate (c) |
| `reports/memo-26-work/tom_p1_stage2.sh` | `0a863e05f8c38fcfb28ca9843a9729441422609a7ed1fc9a3fe41ba9d07c1011` | gate (b), per subject |
| `reports/memo-26-work/tom_p1_ratio.py` | `7f319a90ad155f22aa2576a57d5a901a2a74a0133a6f412d8e146e176f30fd58` | ratio and paired SE from two logs |

Sidecars (not tracked; `lab/c3/p1/`), each made by `c3_col_table.py` from the served file and the calibration table:

| sidecar | sha256 (file) | served file sha256 | source table (sha256) | share | dense | weights |
|---|---|---|---|---|---|---|
| `llama2-40kv.c3col` | `2684a70c523b6be499b249858cd1bdb002620c2682e257833e68d0c63a91d25c` | `8eb4952f…a4bf` | `thr6-llama2-7b-q4_0.npz` (`e0fe4ca8…e92d`) | 0.40 | attn_k, attn_v | 160 |
| `yi-42.c3col` | `de624ee815d04c42a66d73e367ef2ce378c139fe3917aa7ba6825a9774a1d420` | `702cc2eb…a299` | `thr6-yi15-6b-q4_0.npz` (`1e08e17d…4250`) | 0.42 | – | 224 |
| `deepseek-38kv.c3col` | `a6afea8b15bc0b610f6b4d14b1e2a2a5172ffcdd3742f0e67d6a93025f7f7824` | `f403ddc2…5118` | `thr8-deepseek7b-q4_0.npz` (`95812aac…ec3e`) | 0.38 | attn_k, attn_v | 150 |

The `table_sha256` line inside each file (the hash of every byte before it) is what the runtime checks; for Llama-2 it is
`56300aef93cf43ba2b6f9e2f993e93bdd1e4c56f13b3f4422692ce781469f81d`.

Work tree `lab/llama.cpp-c3p1` = kit r50's tree (`lab/llama.cpp-c3r84`, series to c3 0031) + 0032. 0032 also applies
cleanly after 0028 (checked on `lab/llama.cpp-c3pd`, r46 + 0028). Strip copies: `lab/c3/p1/llama2-40kv.strip`
(3,038,777,344 B), `llama2-40kv-e6.strip` (2,933,919,744 B, −3.45 %). Logs: `lab/c3/logs/p1/` (`driver.txt` has every
start, end and free-memory reading).

## 2. Design

**Knobs** (all off when unset; read at model load):

| knob | meaning |
|---|---|
| `VOLLIE_C3_COL=<sidecar>` | the rule (declared numerics change). At load (`llama_model_load`, not on the no-alloc probe load) libllama reads the table, checks its own sha256, the served file's sha256 (computed, or cached in a valid strip file's header), that every named weight exists and is a single-file Q4_0 matrix; any mismatch fails the model load. After each graph build every `MUL_MAT` whose weight is in the table is tagged (op_params 12 to 15: tag, threshold, strip pointer) |
| `VOLLIE_C3_STRIP=<file>` | with the rule: builds the strip copy of the table's weights once into `<file>` (disk, mmap'd read-only; header: model size, mtime, sha256, table sha256, layout magic; rebuilt on any mismatch), and one-column ops on those weights run the strip kernel |
| `VOLLIE_C3_E6=1` | with the strip copy: scales stored as 11-bit indices into a per-weight table of distinct fp16 scales (E6, patch 0025's table in strip form); own magic, so it is a separate file |

**The rule** is `tools/c3_colskip.py`'s element rule exactly: for a tagged op, every input element with |x| < t becomes 0
(compare in float32, as NumPy 1.24 does against a Python float; the table stores the float32 bits), all positions, all
batch sizes. Weights left out of the table (`--dense attn_k,attn_v`) read the unmasked input, as `C3_DENSE_W` does.
Thresholds are per (layer, input group) at the share's quantile of the calibration table; `gu` serves gate and up.

**Where it runs (ggml-cpu.c, `vollie_c3col_forward`, before the extra-buffer dispatch):**
- *Masked form* (any batch, or no strip copy): the op's threads write the masked input into one scratch buffer (two
  barriers), then the stock op runs on it (extra buffers included: repack, KleidiAI, plain). No graph node is added,
  so the phone pays no extra graph barrier per input.
- *Strip form* (one column, strip copy present, Q4_0, rows a multiple of 128): memo-05's K1 kernel (TR 128, bias-form
  nibbles, int16 lanes, `vfmaq` float step per block), ported verbatim from `tools/c3_k1v_bench.c`. Each thread
  quantises the masked column to Q8_0 itself (no barrier), builds the per-block list of columns whose Q8_0 value is not 0,
  and runs its share of 128-row tiles. A zero column adds 0 to the int sums and an empty block adds exactly 0 (the
  accumulator is never −0), so the kernel equals the **stock repacked 4x4 gemv** (`ggml_gemv_q4_0_4x4_q8_0`) on the
  masked input bit for bit. It skips columns by their Q8_0 value, so it needs no mask of its own.

**Numerics on the phone's path.** On the phone a 7B body runs on plain rows (no weight copy, choice A; the lead should
confirm this is still the kit's state). With 0032 on, the rule's weights at one token use K1, i.e. the 4x4 gemv's
summation order, not the plain `vec_dot`'s; k, v and the head stay plain; a batched prefill runs the plain path on the
masked input. Gate (b) is therefore measured with `--no-repack` (the phone's path), against a same-build `--no-repack`
stock. (An exact plain-order column kernel would need four float steps per block instead of one; not built.)

## 3. Host builds

Both builds: `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
-DGGML_CPU_KLEIDIAI=OFF -DGGML_LLAMAFILE=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF`
(the phone module's flags: dotprod, no i8mm, llamafile off), `-j 4`, target `llama-perplexity`.
- `lab/llama.cpp-c3r84/build-p1base`: kit r50's tree without 0032.
- `lab/llama.cpp-c3p1/build-p1`: with 0032. Rebuilt once after the gate (a)/(c) runs for a load-only fix (skip the hook
  on llama-perplexity's no-alloc probe load, which had hashed the model twice; unmap a previous strip map). A 1-chunk
  rerun of the strip cell after the rebuild gave the same value (6.0581).
- No KleidiAI in these builds (T30/T42/T-B used `build-kai`); see §5.

All runs: `-c 512 -t 8`, `lab/c3/text/wiki.test.raw`, served files in `lab/c3/models/`.

## 4. Gates (*host*)

### 4.1 Knob unset = build without 0032 (Llama-2, running perplexity per chunk)

| setting | without 0032 (`id-base-*`) | with 0032, knobs unset (`id-p1-*`) |
|---|---|---|
| `-b 512`, 4 chunks | 5.8104, 6.3386, 7.0099, 7.9916 | 5.8104, 6.3386, 7.0099, 7.9916 |
| `-ub 32`, 4 chunks | 5.7851, 6.3350, 7.0107, 7.9935 | 5.7851, 6.3350, 7.0107, 7.9935 |
| `-ub 1`, 2 chunks | 5.7791, 6.3466 | 5.7791, 6.3466 |

**Pass:** identical at every chunk and setting.

### 4.2 Gate (a): strip kernel against the stock kernel on masked inputs, `-ub 1` (Llama-2, 40 %, k v dense, 40 chunks)

Both arms with `VOLLIE_C3_COL=llama2-40kv.c3col` and repacked weights (stock kernel = the 4x4 gemv): arm 1 masked form
(stock kernel), arm 2 adds `VOLLIE_C3_STRIP` (K1 on every rule weight).

| chunk | 1 | 2 | 3 | 4 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| mask + stock (`ga-llama2-mask-ub1.log`) | 6.0581 | 6.7642 | 7.4903 | 8.4965 | 9.3484 | 9.0055 | 7.5017 | 7.7000 |
| mask + strip (`ga-llama2-strip-ub1.log`) | 6.0581 | 6.7642 | 7.4903 | 8.4965 | 9.3484 | 9.0055 | 7.5017 | 7.7000 |

**Pass:** all 40 chunks identical (checked by script over every printed value).
- **The strip path really ran:** a control with a byte-flipped copy of the strip file (one byte per MiB) gave 5.9704 at
  chunk 1 instead of 6.0581 (`smoke-ctl-ub1.log`).
- **The masked form equals the tool:** at `-b 512`, 4 chunks, `VOLLIE_C3_COL` gives 6.2101, 6.8106, 7.4128, 8.3098, and
  `tools/c3_colskip.py eval` (unchanged, thr6, 0.4, `C3_DENSE_W=attn_k,attn_v`) on the same build's libraries gives
  the same four values (`tool-p1build-b512-4.log`).
- Only Llama-2 was gated; the kernel has no model-specific code, but gate (a) on Yi and DeepSeek is not run.

### 4.3 Gate (c): E6 on against off (Llama-2, `-ub 1`, 40 chunks)

`gc-llama2-e6-ub1.log` (`VOLLIE_C3_E6=1`, its own strip file) against `ga-llama2-strip-ub1.log`: **all 40 chunks
identical** (same values as the table above). No Llama-2 weight has more than 2,048 distinct scales (the build refuses
one that does).

### 4.4 Refusal checks

- A table with one threshold bit changed: model load fails, "the table's sha256 does not match its content". Pass.
- Llama-2's table on Yi's file: model load fails, "table is for model sha256 8eb4952f…, this file is 702cc2eb…" (`refuse-othermodel.log`). Pass.

### 4.5 Gate (b), Llama-2 at 40 %, k v dense, phone's path (`--no-repack`), same-build stock

Line (memo-25): ≤ stock × 1.045 at both settings, and reproduces T30 / T-B within rounding. Ratio = rule / stock over the
same chunks (final running values); SE of the mean paired per-chunk difference (`tom_p1_ratio.py`).

| setting | stock (`gb-llama2-stock-nr-*`) | rule (`gb-llama2-rule-nr-*`) | ratio (SE) | T30 / T-B (KleidiAI build) | line |
|---|---|---|---|---|---|
| `-ub 1`, 120 chunks | 8.1620 | 8.4256 | **1.0323** (0.0034) | T-B 1.0366 (0.0030) | ≤ 1.045: pass |
| `-b 512`, full set (655) | 7.7451 | 8.0046 | **1.0335** (0.0016) | T30 1.0329 | ≤ 1.045: pass |

Llama-2: **pass at both settings**; reproduces T30 at `-b 512` (1.0335 against 1.0329, 0.4 SE) and T-B at `-ub 1` (1.0323
against 1.0366, inside 1.3 SE). Stock on this build: 7.7451 full set (KleidiAI build 7.7463). Absolute budget check against
`results.csv` left to the lead. Host time: about 2 h 20 min per full-set cell on the plain path.

## 5. Observations

- **The rule's perplexity depends on the kernel path more than stock does.** At `-b 512`, 4 chunks, Llama-2 40 %:
  KleidiAI build (T30) 6.1003, 6.6876, 7.3971, 8.4294 against this build's 6.2101, 6.8106, 7.4128, 8.3098 (tool and
  runtime agree on this build). Stock differs less (KleidiAI 5.7843 … 8.0004 against 5.8104 … 7.9916). So the cells
  that set the shares (T30, T42, T-B) were measured on KleidiAI's numerics, while the phone's 7B path is plain rows;
  gate (b) re-measures on the phone's path. Over 120 chunks at `-ub 1` the two paths agree within 1.3 SE (1.0323 here
  against 1.0366).
- **Host time** (relative only, nothing for the phone): the strip cell took 20.1 min against 13.1 min for the masked
  cell (40 chunks, `-ub 1`); the rule at `-ub 1` with `--no-repack` 31 s per chunk against 16 s for stock. Every thread
  re-quantises the column and the M4 is not the A78; kc is R84/D-cell business, not this report's.
- The strip copy is the rule weights' bytes once more (Llama-2 2.83 GiB here, since q, o, gate, up, down are all in it).
  Load hashes the model once (about 9 to 18 s on the host with the vendored C sha256) unless a valid strip file caches
  the sha256 (ponytail: the cache is keyed by size and mtime).

## 6. What remains

1. Gate (b) on DeepSeek (38 %) and Yi (42 %): `sh tom_p1_stage2.sh deepseek`, then `yi` (each: `-ub 1` 40 chunks stock and
   rule, `-b 512` full set stock and rule; about 6 to 7 h of laptop per subject at the plain path's host rate, *estimated*
   from Llama-2's runs). Tables are made (§1).
2. Gate (a) and (c) on DeepSeek and Yi (40 chunks each; about 1 h per subject).
3. Done (§4.4).
4. Done: NDK build of the P1 tree (`CMAKE_BUILD_PARALLEL_LEVEL=4 sh android/build_cpu.sh lab/llama.cpp-c3p1 <scratch>`), rc 0,
   no warning in 0032's files; both `libllama.so` and `libggml-cpu-android_armv8.2_2.so` carry the code. Not run on a phone.
5. The phone side for a kit: where the strip file lives (app files dir), first-load build time and its 2.8 to 3 GB of
   storage per model, and the 9 to 30 s sha256 on the first load (*estimated*), are for the kit plan.
6. Done: README section for 0032 appended.
7. If the lead wants the rule's batched prefill on the 4x4 order as well (so `-b 512` and `-ub 1` share one kernel order),
   that is a separate change; with P0 (PD) on, the phone never runs the batched path.

## 7. Update 2026-12-23 (lead): gate (b) on DeepSeek and Yi

Runs finished 2026-12-22 17:29 (*host*, `tom_p1_stage2.sh`, same builds and sidecars as above, no memory void). Replaces "not run" in the
status line and §6 item 1.

| subject | setting | stock | rule | ratio (SE) | line 1.045 |
|---|---|---|---|---|---|
| DeepSeek 38 %, k v dense | `-ub 1`, 40 chunks | 8.2211 | 8.4402 | **1.0267** (0.0052) | pass |
| DeepSeek 38 %, k v dense | `-b 512`, full set (596) | 8.7305 | 9.0679 | **1.0386** (0.0070) | pass |
| Yi 42 %, all inputs | `-ub 1`, 40 chunks | 7.6854 | 7.9851 | **1.0390** (0.0072) | pass |
| Yi 42 %, all inputs | `-b 512`, full set (656) | 8.3854 | 8.5426 | **1.0187** (0.0018) | pass |

At `-b 512` both are under the served budgets of `results.csv` rows S3 (DeepSeek 9.1677, Yi 8.8069). The `-ub 1` cells are 40-chunk samples,
so they have no absolute check against the full-set budget. Gates (a) and (c) on both: `tom_p1_stage3.sh` (new; stage 1's cells per
subject), started on DeepSeek 2026-12-23 08:28, Yi next.

## 8. Update 2026-12-23 (lead): gates (a) and (c) on DeepSeek and Yi

*Host*, `tom_p1_stage3.sh`, repacked weights, `-ub 1`, 40 chunks each, no memory void. Closes §6 item 2.

| subject | (a) mask + strip = mask + stock | (c) E6 on = off | running value at chunk 40, all three arms |
|---|---|---|---|
| DeepSeek 38 %, k v dense | pass, 0 of 40 differ | pass, 0 of 40 differ | 8.4641 |
| Yi 42 %, all inputs | pass, 0 of 40 differ | pass, 0 of 40 differ | 7.9851 |

All P1 host gates (a), (b), (c) now pass on the three subjects. Knob-unset identity was run on Llama-2 only (§4.1).
