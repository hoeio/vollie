# T44: GPU column-sparse forms S2 and M, written and checked on the host (Tom, 2026-12-23)

- **Brief:** lead's T44 (memo-28 lane B, `ebony-gpu-strip.md` §2 and §4 T1). Author tom, `claude-opus-5-5`. Not committed (the lead
  commits). No phone, no kit, no model loaded, no perplexity, no llama.cpp build. All processes ran at `nice -n 19`.
- **Labels.** *host* = this laptop (Apple M4 Pro, Apple OpenCL 1.2), for function and numerics only. *count* = LLVM IR from clang,
  not a timing. *device* = the phone's report files (quoted, not new). No number here is a speed, and none says anything about the
  Adreno 660's timing.
- **Lines (lead, written before the run, not moved):** pass = 0 differing elements in 12 of 12 for each form, and S2 at most 1.25
  per-lane loads per 8 kept weights. Kill for S2 = more than 2 loads (then M goes on alone). Any unfixed difference fails that form.

## 1. Verdict against the lines

| form | identity (12 cases) | negative control | loads per lane per 8 kept weights (*count*) | verdict |
|---|---|---|---|---|
| **S2** | **0 differing elements in 12 of 12** (against strip v2) | caught in 12 of 12 (3,791 to 10,257 elements differ) | **1.126 to 1.213** (keep 1.0 / 0.6, both shapes; divergent load at 1 issue per strip) | **pass** (≤ 1.25; kill line 2 not reached) |
| **M** | **0 differing elements in 12 of 12** (against the row kernel on x with dropped columns zeroed) | caught in 6 of 6 cases where it can differ (keep 0.6: every element differs); at keep 1.0 the control is the same kernel by construction | 1.50 (keep 1.0), 2.46 to 2.48 (keep 0.6); the line is for S2 only | **pass** on identity; see §4 for what the count says about its gain |

No difference was found, so nothing was fixed.

## 2. What was built (files in this folder)

| file | what | sha256 |
|---|---|---|
| `tom_t44_s2.cl` | S2 kernel `kernel_gemv_strip_s2_q4_0_f32` | `2588916485852f16440c8c5c49932e2d470750f9a6947df367264e6bc673132f` |
| `tom_t44_m.cl` | row kernel (default) and M (`-DVOLLIE_M`, `kernel_gemv_colmask_q4_0_f32`) from one source | `bac4f6b3b9f93103d26867897d0be279f292922809c8c665c52f82081462cad9` |
| `tom_t44.cpp` | identity harness, derived from memo-23 `tom_t32.cpp` | `d062904478255430939974e636a7e60c545861e823fd61797763fff2ea659c97` |
| `tom_t44_prep.py` | dumps the two tensors by mmap; extracts strip v2 and `r83m` from the r84 probe source and checks their hashes | `207a591308e0a23e9bfc12df71e9fab0951b10a60fcaac5f58feebcee155f29a` |
| `tom_t44_count.py`, `tom_t44_roles.json` | IR counter (T32's method, memory class split) and the block roles | `be9d17c4…f4baa`, `e8508443…0f63` |
| `tom-t44-identity-out.txt`, `tom-t44-count-out.txt` | outputs | `ff3032e9…cd`, `8bcd62ac…d1` |

**S2** = `r83m` (R83's strip source with `mad`, sha256 `061d3661…ea1a`) with three changes:
1. Weights come from an `image1d_buffer_t` (`CL_R`, `CL_UNSIGNED_INT32`). Texel `c·(M/8) + p` is T32's `q[]` word.
2. Per strip, `soff[s]` and `soff[s+1]` come in one `vload2`. Lanes 0 to n−1 of the sub-group each load one `col` and one `xk`
   entry (n ≤ 32). Each column's index and input then reach the wave by `sub_group_broadcast(·, j)` with a uniform `j`.
3. The kernel carries `qcom_reqd_sub_group_size("half")` under `#ifdef cl_qcom_reqd_sub_group_size`, as upstream does.

Everything else is `r83m`'s: layout, kept list, work split, half product, `mad`, column order and reduction. No unrolling was
added, because v2's unroll was slower on the phone.

**M** is upstream's row kernel with one more argument, `kmask` (K/32 words; bit j of word k means column 32k + j is kept).
- A dropped column does neither its broadcast nor its two multiply-adds (one uniform branch per column).
- A texel is not read when all four of its columns are dropped.
- **Without `VOLLIE_M` and `HOST_SHIM`, `tom_t44_m.cl` preprocesses to the same token stream as upstream's kernel.** Check:
  `clang -x cl -cl-std=CL2.0 -target spir64 -E -P -DSIMDGROUP_WIDTH=64 -DGGML_CL_A6X_CONSTFOLD_FIX`, kernel text tokenised, both
  11,436 bytes, `cmp` equal. Upstream's file has sha256 `636126fd…`.
- So "the row kernel" in the M identity is upstream's code, apart from the host shim.

**Data.** The served Llama-2 file `lab/c3/models/llama2-7b-q4_0.gguf`, read by mmap. Two tensors were dumped as raw blocks:
- `blk.0.ffn_up.weight` (M 11008 × K 4096), sha256 `4d4b2585…56d`.
- `blk.0.ffn_down.weight` (M 4096 × K 11008), sha256 `f77b4bb4…95b`.

These are the tensors T32 used. The 3.8 GB file was not re-hashed today; T32 hashed it on 2026-12-14. Input x is N(0,1) from
`mt19937(seed)`, seeds 1 to 3. The keep rule is T32's TEAL rule, at keep 1.0 and 0.6. Strip v2 and `r83m` were extracted
from `lab/llama.cpp-c3r84/src/llama-vollie-probe.cpp`, and their hashes equal the device build hashes (`51abc9a9…` and
`061d3661…`).

## 3. Identity (*host*)

Every kernel was built with the same options: `-cl-std=CL1.2 -DHOST_SHIM -cl-mad-enable -DSIMDGROUP_WIDTH=64`. Every case
returned rc 0.

| shape | keep | S2 vs strip v2 | S2 broken | M vs row(x0) | M broken | strip v2 / row(x0) vs float64 (max err / RMS) |
|---|---|---|---|---|---|---|
| 11008 × 4096 | 1.0 | 0, 0, 0 | 10,214 / 10,257 / 10,249 | 0, 0, 0 | 0 (cannot differ) | ≤ 3.8e-6 / ≤ 4.3e-6 |
| 11008 × 4096 | 0.6 | 0, 0, 0 | 10,070 / 10,050 / 10,062 | 0, 0, 0 | 11,008 each | ≤ 2.4e-6 / ≤ 2.6e-6 |
| 4096 × 11008 | 1.0 | 0, 0, 0 | 3,850 / 3,884 / 3,883 | 0, 0, 0 | 0 (cannot differ) | ≤ 6.5e-6 / ≤ 6.5e-6 |
| 4096 × 11008 | 0.6 | 0, 0, 0 | 3,791 / 3,808 / 3,814 | 0, 0, 0 | 4,096 each | ≤ 3.6e-6 / ≤ 3.6e-6 |

- **Negative controls.**
  - Broken S2 takes each strip's columns in descending order: the same values in another summation order. That is the subtlest
    break that keeps every value right, and it is caught everywhere.
  - Broken M ignores mask bit 31. At keep 1.0 every bit is set, so that control cannot differ there, as expected.
- **M is the stronger test.** M receives the full x, not x0, so any dropped column that leaked in would show.
- **The float64 check validates both layouts.** The strip re-lay and the noshuffle re-lay are both within the 1e-4 rule against a
  float64 dot product taken from the served blocks.
- **Side results (not gates).**
  - `r83m` equals strip v2 in 12 of 12.
  - At keep 1.0, row(x) against strip v2 differs on the host in 3,624 to 9,486 elements. The phone showed 0 (R84, 6 of 6). On
    the host the row kernel's `+=` is contracted (`llvm.fmuladd`), while strip v2 and S2 call `mad()`, and Apple evidently
    evaluates the two differently.
  - Both S2 and strip v2 use `mad()`, so S2's host identity does not depend on this.
- **Emulation (host GPU has no sub-groups, no fp16).**
  - The half product is rounded with `vstore_half_rte`, as in T32 and R84.
  - The S2 broadcast is emulated through local memory. Lanes 0 to 31 of each row store their `col` and `xk`, a barrier
    follows, and every lane reads entry j. A second barrier ends the strip. Both barriers are reached by the whole work-group,
    because every row has K/128 strips.
  - M's broadcast is emulated the same way, with lanes 0 to 3 storing `regB`.
  - This proves the lane-to-entry mapping and the order. It does not prove the Adreno's `sub_group_broadcast`, that
    `get_sub_group_local_id()` equals `get_local_id(0)` under "half", or the device's half rounding (§5).

## 4. Count (*count*, clang IR, T32's method)

**Method.** Apple clang 16.0.0, `-x cl -cl-std=CL2.0 -target spir64 -O2 -cl-mad-enable`, device paths (no shim).
- Row and M are also built with `-DSIMDGROUP_WIDTH=64 -DGGML_CL_A6X_CONSTFOLD_FIX`, and the row kernel is upstream's file.
- The counts are per lane of sub-group 0, with each block weighted by its execution frequency from the shapes and from the
  identity runs' kept statistics. Texels with a kept column: 0.974 (11008 × 4096) and 0.972 (4096 × 11008) at keep 0.6.
- **Memory classes are split:**
  - `img` = `read_image*`
  - `gld` = global or generic loads and `vload*`
  - `lld` = local loads
  - `bc` = `sub_group_broadcast` (one each, reported apart, not as a load)
  - "loads" = img + gld + lld
- **Correction to T32's classifier.** `mad()` calls are now counted as one alu op, like `fma`. T32's script would have put
  them in ctl. T32's own kernels used `fma`, so its numbers are unaffected.
- **Divergent loads.** The divergent load blocks (`slid < 4` in row and M, `lane < n` in S2) are counted at 1 issue. The
  values at their lane share are in the output file.

Shape 11008 × 4096. The 4096 × 11008 values are within 0.01 of these and are in `tom-t44-count-out.txt`.

| kernel | keep | loads / 8 kept weights (img, gld, lld) | broadcasts / 8 kept weights | ops / kept weight (alu, ctl) |
|---|---|---|---|---|
| row | (dense) | 1.387 (1.250, 0.125, 0.012) | 4.0 | 7.766 (6.999, 0.073) |
| strip v2 | 1.0 / 0.6 | 3.097 / 3.161 (all gld) | 0 | 8.027 / 8.117 |
| `r83m` | 1.0 / 0.6 | 3.097 / 3.161 (all gld) | 0 | 8.199 / 8.248 |
| **S2** | 1.0 / 0.6 | **1.128 / 1.213** (img 1.000, gld 0.125 / 0.208) | 2.0 | **7.839 / 7.899** |
| **M** | 1.0 / 0.6 | 1.512 / 2.476 (img 1.250 / 2.040) | 4.0 | **11.128 / 12.858** (ctl 1.95 / 2.91) |

**S2: loads per kept weight fall below the row kernel's.**
- A texel holds 8 rows of one column, and the per-strip overhead is 4 loads.
- It is ×2.6 fewer loads than strip v2 and `r83m`, at +1.7 % of the row kernel's ops per kept weight.

**M saves almost nothing by this count.**
- clang kept M's tests as real branches: 32 column-test blocks, 32 column bodies and 8 texel tests per block.
- Each column test costs 3 ops (and, icmp, br) and is shared by only the two rows a lane holds. The split bodies also lose
  the sharing that the fused row body has.
- At keep 0.6, M's ops per *dense* weight are 12.858 × 0.6 = 7.71 against the row kernel's 7.77: **0.993**. It still reads
  97.4 % of the texels.
- If the Adreno compiler emits the same thing, M is no better than dense rows (kg ≈ 1.6 to 1.67), whether the kernel is
  bound by arithmetic or by loads. That is against Ebony's band of 1.4 (1.2 to 1.8).
- A variant with more rows per lane would amortise the tests, but it is no longer upstream's kernel (the `_mc3` / `q6k4g`
  cliff). I did not write one.

**What the count cannot show about the Adreno compiler.**
- Whether `sub_group_broadcast` with a uniform index is a cheap uniform-register move or a shuffle.
- Whether a uniform branch runs on a scalar path at almost no cost, or whether the compiler predicates the bodies (then M
  saves nothing at all).
- Image-read against buffer-load cost, and texture-cache behaviour.
- The register footprint, `wg_max` and wave count. On the phone, the unroll changed `private_b` from 144 to 272 with the same
  op count.
- Whether the half product and the widen fuse.
- Latency hiding. S2 keeps a per-column chain of broadcast, then address, then image read, without the global index load.

## 5. Against known Adreno 660 facts (*device* report lines)

| fact (source) | S2 | M |
|---|---|---|
| OpenCL C 2.0 (`c_version=OpenCL,C,2.0`, r46/r84 info lines) | uses `cl_khr_subgroups` and `cl_khr_fp16` builtins, `image1d_buffer_t`, `vload2` / `vload8`; nothing past 2.0 | upstream's set plus one `global uint` argument |
| no hardware fp32 fma (`single_fp_config=0x16 fp_fma=0`, r50/r51) | `mad()` only; 0 `fma(` in the source; IR has 9 `mad`, 0 `fma` | `+=` under `-cl-mad-enable` as upstream (IR `llvm.fmuladd`, 0 `fma`) |
| sub-group extensions (`ext=` in r72 `x2info`: `cl_khr_subgroups`, `cl_qcom_reqd_sub_group_size`, `cl_qcom_subgroup_shuffle`; no `cl_khr_subgroup_extended_types`; `vsgb=0`) | scalar `int` and `float` broadcasts only (base `cl_khr_subgroups`); "half" attribute as upstream | as upstream (scalar float broadcasts) |
| image limit `img_max_texels=134217728`, `max_alloc_mb=923` (r84 info) | one image per tensor: Llama-2 ffn 5.6 M texels (4.2 %); largest output heads Yi 32.8 M, DeepSeek 52.4 M (39 %), 200 MB. A whole model in one image would not fit | same texel counts as upstream's row images |
| work-group: local {64, 4} = 256 needs `wg_max` ≥ 256 (device: row 512, `r83m` 896, strip v2 384; `q6k4g` voided at 128) | expected near `r83m` (same registers plus 2 scalars); unknown until `kinfo` | row + mask + 32 branches: could lose registers; if `wg_max` < 256 it cannot launch at upstream's shape (void, as `q6k4g`) |
| local memory | 6,144 B (as strip v2, `local_b=6144`) | 1,536 B (as row) |

## 6. What only the phone can show

1. **Device identity.**
   - S2 against strip v2 must give 0 differing elements on real `sub_group_broadcast`, real half rounding and the Adreno's `mad`.
   - M against the row kernel on x0 must give 0 differing elements.
   - Both run in R84's block A frame; `diff_vs_strip` already exists for strips.
2. **Sub-group size = 64 under "half".** S2 is correct only if each sub-group is one `get_local_id(1)` row. Query
   `CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE` (or `get_max_sub_group_size()`) and void S2 if it is not 64.
3. **`kinfo`** (`private_b`, `wg_max` ≥ 256) for S2 and M.
4. **kg at keep 0.6 on both shapes** (T2's lines), and whether the Adreno compiler turns M's uniform tests into cheap branches.
   Only that decides whether M differs from dense.
5. Whether each change helps on its own: S2 with only the image, and S2 with only the broadcast (Ebony's T2 cells).

## 7. Deviations and notes

- I did not write the runtime or probe patch (brief: "not yet").
- The lab trees, patch 0035, `tools/c3_k1zm_bench.c`, STATUS, results.csv and every existing patch were untouched. Raw IR,
  tensor dumps and binaries are in the session scratchpad, not in the repository.
- The laptop's load average was about 20 from other jobs throughout. That does not affect bit identity or IR counts.
