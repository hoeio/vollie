# memo-24 desk tests (Tom): ET22 (split-plane strip kernel), T41 (PD desk check), T38 (a) (KS as a discrete-event run)

- **Date:** 2026-12-15. **Author:** tom, `claude-opus-5-5`. Not committed (the lead commits). Released by the owner
  2026-12-15 (STATUS row 82). Pass and kill lines are copied from `ebony.md` (ET22) and `bonnie.md` (T41, T38). They were not
  changed.
- **Labels.** Every number is *host* (the owner's Apple M4 Pro laptop: counts on clang IR, a CPU microbench, a Python model)
  or *estimated* (arithmetic or model output). Nothing ran on the phone. No number here is a phone speed.
- **No runtime change.** Nothing in `patches/` and no served file was touched. No perplexity was run. The only tracked file
  changed is the bench `tools/c3_k1v_bench.c` (one new variant `k1p` and two env switches for the bench). Its existing
  variants are unchanged and still pass their identity checks.
- **Laptop state.** The owner's `chatfly` run started at about 09:09 KST and kept the load average at 20 to 65 on 12 cores
  through this work. The counts and the model do not depend on load. The CPU timing does, so section 1.4 uses the minimum
  over 40 short runs.

## 1. ET22: split-plane strip kernel (GR's ov), GPU count and CPU bench

**Lines (ebony.md ET22):** pass ≤ 1.05 on the GPU count and ≤ 1.10 on the CPU bench. Kill > 1.12 on the GPU count (then
GR is closed without ET21's gate cells).

### 1.1 What was built (work files in this folder)

| file | what |
|---|---|
| `tom_et22_plane.cl` | split-plane strip kernel `kernel_gemv_plane_q4_0_f32`. `ROWS` 8 (T32's work item) or 16; `PLANE=0` gives the control (T32's single-plane kernel widened to 16 rows); `AFF` gives an affine 2-bit table (count only); `HOST_SHIM` is the host identity path; `NEGCTL` is the negative control |
| `tom_et22.cpp` | host identity harness (T32's harness, extended to two planes and two levels) |
| `tom_et22_count.py`, `tom_et22_roles.json` | counter. It loads T32's `blocks()`, `classify()` and `count()` from `../memo-23-work/tom_t32_count.py` unchanged |
| `tom-et22-count-out.txt`, `tom-et22-identity-out.txt` | outputs |
| `tools/c3_k1v_bench.c` (`k1p`), `tom_et22_cpu_min.py` | CPU variant and the min-of-runs driver |
| `tom-et22-cpu-min-out.txt` | CPU result used here. `tom-et22-cpu-out.txt` is the first 3 × 9 run under heavy load: too noisy to use (k1 alone ranged 0.88 to 2.93) and superseded |

- **Layout.** The served nibbles and scales are re-laid in two planes per column: the top 2 bits (`qt`) and the low 2 bits
  (`ql`). Each plane is contiguous per column, so a 2-bit column reads `qt` only, which is half the nibble bytes.
  - The bit order inside a plane word is chosen so that a 4-bit column rebuilds T32's nibble word with two masks per half:
    `(qt & 0xC..C) | (ql & 0x3..3)` gives the first half of the rows. `((qt & 0x3..3) << 2) | ((ql & 0xC..C) >> 2)` gives
    the second half.
- **Two levels.** Each strip has two kept lists: 4-bit columns, then 2-bit columns, each in ascending order.
  - A 4-bit weight is T32's `(half)(q − 8) · scale`, then `fma`.
  - A 2-bit weight is `c[t] · scale` (a half product). `c[t]` is the tensor's bucket mean minus 8, a 4-entry fp16 table
    packed in one `ulong`. This is Ebony's spec.
  - With no 2-bit column, every operation on a weight and the summation order are T32's.

### 1.2 Identity (*host*: Apple M4 Pro GPU, Apple OpenCL 1.2, `HOST_SHIM` path, as T32)

- **Data.** Served Llama-2 Q4_0 (sha256 `8eb4952f…a4bf`), `blk.0.ffn_up` (11008 × 4096) and `blk.0.ffn_down` (4096 × 11008).
  The input is N(0,1) with seeds 1 to 3. The TEAL rule picks the touched columns; the largest 65 % of them are read at
  4 bits and the rest at 2 bits.
- **Reference.** A scalar loop from the **served row blocks**, in the kernel's order (T32's reference, plus the table for
  2-bit columns).
- **Result: 0 elements differ in all 36 runs:**
  - 2 shapes × 2 widths (8 and 16 rows) × 3 seeds × three cells: touched 1.0 at 4 bits; touched 0.6 at 4 bits; touched
    0.65 with a 2-bit share of 0.35.
  - **The 4-bit column read from two planes equals the served rows bit for bit** (the cells with a 2-bit share of 0). That
    is the identity the line asks for.
- **Table** (bucket mean − 8, fp16): `ffn_up` −6.4297 / −2.2285 / 1.3291 / 5.0742; `ffn_down` −6.4336 / −2.2246 / 1.3262 /
  5.0703. These bucket means are not affine (steps 4.20, 3.56, 3.75), so `AFF` would change the 2-bit numerics.
- **Negative control:** `fma` replaced by a rounded multiply and add in the kernel only. Then 9,348 of 11,008 elements
  differ (8 rows, 4-bit only), and 9,330 differ (16 rows, mixed). The check is sensitive.
- Bytes touched ÷ dense at touched 0.65 with a 2-bit share of 0.35: 0.588, against 0.645 for the column rule at 0.6.

### 1.3 GPU count per touched weight (*host*, clang IR; T32's method, classes and rules)

The kernels are compiled with `clang -x cl -cl-std=CL2.0 -target spir64 -O2` (fp16 path). The reference is
`tom_t32_strip.cl`, recompiled today; its counts reproduce T32's (8.198 / 8.246 / 8.194 / 8.240). The figure is "all"
operations per touched weight.

The inner blocks per column (one work item):

| kernel | 4-bit column | 2-bit column |
|---|---|---|
| T32 (8 rows) | 65 ops / 8 weights = 8.13 | – |
| split plane, 8 rows | 75 / 8 = 9.38 (second load, plane merge) | 67 / 8 = 8.38 |
| T32's kernel at 16 rows (control `s16`) | 121 / 16 = 7.56 | – |
| split plane, 16 rows | 129 / 16 = 8.06 | 122 / 16 = 7.63 |

Weighted totals at touched 0.6, including the per-strip and epilogue blocks:

| kernel | 2-bit share 0 | **2-bit share 0.35** | 2-bit share 1 | ratio at 0.35 against `tom_t32_strip.cl` | ratio at 0.35 against the same width without planes |
|---|---|---|---|---|---|
| split plane, 8 rows, fp16 table (spec) | 9.550 | 9.206 | 8.550 | **1.116** | 1.116 (T32 is 8 rows) |
| split plane, 16 rows, fp16 table (spec) | 8.164 | 8.014 | 7.726 | **0.972** | **1.049** (against `s16`, 7.638) |
| split plane, 8 rows, affine table | 9.654 | 8.917 | 7.529 | 1.081 | 1.081 |
| split plane, 16 rows, affine table | 8.268 | 7.746 | 6.768 | 0.939 | 1.014 |
| control `s16` (no planes, 16 rows) | 7.638 | – | – | 0.926 | – |

- **Shapes.** Both shapes (11008 × 4096 and 4096 × 11008) agree within 0.001. At touched 1.0 the ratios are 0.002 lower.
- **What the count cannot see:**
  - **The table lookup.** It is one `lshr i64` per 2-bit weight. A 32-bit GPU such as the Adreno 660 likely emulates a
    variable 64-bit shift with about 3 operations. At 3 operations the 16-row kernel's like-for-like ratio becomes about
    1.14 and the 8-row kernel's about 1.20 (*estimated*, arithmetic on the counts above). The affine table has no lookup,
    but it changes the 2-bit numerics (section 1.2).
  - **Occupancy.** The 16-row kernel launches M/16 work items, half of T32's. Its gain over T32 comes from the 16-row
    work item (the control `s16` without planes is 0.926), not from the planes.
  - **The Adreno compiler.** Its instruction selection is not clang's (T32's caveats stand). D6 decides.

### 1.4 CPU bench (*host*, one thread, warm, keep 0.6, minimum over 40 runs; `tom-et22-cpu-min-out.txt`)

- **`k1p`** is K1 (B16's CPU strip kernel) with each column split into two 32-byte planes.
  - A 4-bit column loads both planes and rebuilds K1's bytes with BSL (one plane pair gives two K1 vectors).
  - A 2-bit column loads the top plane and takes its codes by TBL from a 4-entry table.
  - Both levels use K1's int16 accumulators and K1's float step.
  - **Deviation:** the CPU table is the integer-rounded bucket means {2, 6, 9, 13}, not fp16 values. Only an integer table
    shares K1's accumulators; an fp16 table would need a second accumulator set and a longer float step. So this CPU figure
    is a lower bound for the spec'd table.
- **Identity:** every one of the 360 runs passes. At share 0 `k1p` equals stock bit for bit (the 4-bit column from planes).
  At share 0.35 and 1 it equals stock run on a weight copy whose 2-bit columns carry the table code. That copy differs from
  the original output, and a changed table entry is caught.

| shape | 2-bit share 0 | **2-bit share 0.35** | 2-bit share 1 |
|---|---|---|---|
| 11008 × 4096 | 1.233 | **1.211** | 1.139 |
| 4096 × 11008 | 1.230 | **1.197** | 1.119 |
| 4096 × 4096 | 1.223 | **1.198** | 1.125 |

These are minimum-time ratios `k1p ÷ k1` on the same kept columns. Per-run medians agree within 0.02.

- **Static count from the assembly** (clang -O3), instructions per kept column:
  - K1: 34. `k1p` 4-bit: 44 (two BSL merges, 5 instructions each per 32 bytes). `k1p` 2-bit: 39, including 2 table reloads
    that a hand schedule could hoist.
  - With K1's float step (about 370 instructions per tile and block), the share-0.35 ratio is about 1.16 (*estimated*).
- **Why the CPU loses here:** the warm regime is arithmetic-bound. A 2-bit column saves bytes but not multiply-accumulates,
  and its TBL decode costs more than K1's AND/USHR. Even an all-2-bit call is 1.12 to 1.14 per touched weight.

### 1.5 ET22 verdict against the written lines

| line | value | met? |
|---|---|---|
| pass: GPU count ≤ 1.05 | 8 rows (T32's work item, spec table): **1.116**. 16 rows: 1.049 like-for-like, 0.972 against `tom_t32_strip.cl` as named | only with the 16-row work item |
| pass: CPU bench ≤ 1.10 | **1.20 to 1.21** (*host*) | **no** |
| kill: GPU count > 1.12 | highest 1.116 (8 rows) | **not met** (0.004 under; about 1.20 if the 64-bit table shift costs 3, *estimated*) |

**ET22: not pass (the CPU fails at 1.20; the GPU passes only with a 16-row work item), not killed as written.**

- In Ebony's price (break-even ov 1.09 to 1.12 at 2,150), the CPU shard at 1.20 is a loss. GR could still be priced on the
  GPU shard only (her next question 6), with ov about 1.05 by count at 16 rows and the 64-bit lookup and occupancy left to D6.

## 2. T41: PD desk check (prefill as single-position decode passes)

**Lines (bonnie.md T41):** pass if both are yes: (1) a runtime knob splits the prompt into single-position graphs with the
app's `n_batch` untouched; (2) the head is skipped at positions without logits. Kill if the split needs an app change. (Her
section 2.1 also gives a second kill: the head runs at every position.) Base commit `620d2225c`; read with
`git show 620d2225c:<file>`; no build.

### 2.1 The app's batch call (`lab/app-c3`, llamadart)

- `lib/assistant.dart:459`: `ModelParams(...)` sets neither `batchSize` nor `microBatchSize`. llamadart's defaults
  (`model_params.dart:790-791`) are `n_batch = min(n_ctx, 2048)` and `n_ubatch = min(n_batch, 512)`.
- `llama_cpp_service.dart:6570-6620`: the prompt is sent in calls of `callTokens = llama_n_ubatch(ctx)` tokens. With no
  speculative session, `promptMicroBatchLimit` is set only for a Vulkan defect (line 988). `batch.logits[i]` is 1 only for
  the last prompt token (`isLastTokenInPrompt`).
- So a prompt of 188 tokens is one `llama_decode` call with one output.

### 2.2 The decode path at `620d2225c`

1. **Split.** `src/llama-context.cpp:1925`: `llama_context::decode` takes its ubatches from
   `memory->init_batch(*balloc, cparams.n_ubatch, embd_all)`. The split size is a runtime value; the app never sees it.
   `cparams.n_ubatch` is set at line 334 from the context parameters.
2. **Outputs per ubatch.** Lines 1985 to 1997: `n_outputs` is counted from `ubatch.output` before the graph is built. A
   prompt position without logits gives a single-token ubatch with `n_outputs = 0`.
3. **Head.** `src/models/llama.cpp:124, 174-176` (and `deepseek.cpp:94, 126-128`): in the last layer, `cur` and `inpSA` go
   through `ggml_get_rows(..., inp_out_ids)` after attention and before the FFN.
   - `inp_out_ids` has `n_outputs` rows (`llama-graph.cpp:2734-2754`).
   - At `n_outputs = 0`, the last layer's FFN, the output norm and the head (`llama.cpp:240`) are empty tensors. Both
     backends skip empty nodes: `ggml-cpu.c:2252` and `ggml-opencl.cpp:8622` (`ggml_is_empty`).
   - Logits are copied only when `n_outputs > 0` (context line 2049).
   - Every layer's K and V, and the last layer's attention with `wo`, still run.
4. **Graph reuse.** `process_ubatch` reuses the previous graph when `can_reuse` holds, and `n_outputs` is part of that test
   (`llama-graph.h:868`). The 0-output positions share one graph; the graph is rebuilt once, at the last position.
5. **The path already runs.** `llama-perplexity` at `-ub 1` runs exactly this path today. `perplexity.cpp:540, 573-575`
   asks no logits for the first `n_ctx/2` positions, so every T30 and gate cell at `-ub 1` evaluated 256 single-token
   ubatches with `n_outputs = 0` per chunk.

### 2.3 The knob (proposed, not built)

- **Where:** one line in `llama_context::decode`:
  `memory->init_batch(*balloc, pd ? 1 : cparams.n_ubatch, embd_all)`, with `pd` read once from an env variable (for example
  `VOLLIE_C3_PD=1`). It goes in a new patch of the c3 series. When the variable is unset, the code path is unchanged.
- **Why not override `cparams.n_ubatch`:** that would also change `llama_n_ubatch()`. The app would then send one
  `llama_decode` per token: still no app change, but 188 calls.
- **Numerics under the knob:** every ubatch has batch size 1, so `-b 512` and `-ub 32` give `-ub 1`'s per-chunk values.
  - That is the self-check for when it is built: the knob on, every other knob unset, `-b 512` per-chunk equal to `-ub 1`.
  - It agrees with the owner's 2026-12-15 reading: the rule is judged at single-token decode.
  - Ebony's PD variant (dense batched prefill, rule off above batch 1) is a different knob. Under Bonnie's PD there is no
    batch above 1.

**T41: pass.** (1) Yes: a runtime-only knob in `decode()` splits the app's single call into single-position graphs, with
`n_batch` and the app untouched. (2) Yes: at positions without logits the head (and the last layer's FFN) is not computed;
the kill line "the head runs at every position" is not met.

## 3. T38 (a): KS as a discrete-event run (no build)

**Lines (bonnie.md T38 (a)):** pass ≥ 2.5 ms per token on Llama-2 and DeepSeek against C2's schedule, and GPU idle before
`o` ≤ 0.1 ms in 90 % of layers. Kill < 1.5 ms on either.

### 3.1 Method

Script `tom_t38a_des.py`, output `tom-t38a-out.txt`. A demo check asserts that attention short enough to fit under the
GPU's k, v work costs KS nothing and costs C2 all of it.

- **Model.** Bonnie's memo-23 model (`bonnie_price23.py`, loaded unchanged), at width 1 with C2's settings:
  - L1F (B7, B4, F);
  - the column rule at the measured frontier 0.58 / 0.60 / 0.60, with k and v dense on Llama-2 and DeepSeek;
  - E6 strips, kg 1.15, kc 1.6.
  - The rates, MB per group, attention and `other` per layer come from it. R76's distributions come through T16's `r76()`
    and `Join` (memo-20, unchanged).
- **C2 arm.** T16's B7 schedule unchanged: a row split of every group; `o` is launched after attention.
- **KS arm.** The `q‖k‖v` group is split by function.
  - The GPU runs all k, v rows on the row kernel, B7-style (its own inputs first).
  - The CPU runs all q rows on strips, then attends over the earlier positions beside the GPU.
  - After seeing k and v, the CPU adds the own term (5 µs) and launches `o`. `o`, `gate‖up` and `down` are as in C2.
- **Two join regimes.**
  - **F**: Bonnie's F constants (launch 4.7 µs, END seen at once, slack 0, 14 µs per extra enqueue), deterministic. This is
    C2's own join.
  - **R76**: launch and END-to-seen drawn from R76's distributions, P(cold at 0.1 ms) 0.3, 20 seeds. This is "F absent".
- **Shares and price.** Shares are re-chosen per arm by coordinate search (in KS the `qkv` split is fixed by function).
  The price is the mean layer-chain difference at one position per pass. The head, sel and launch terms are equal in both
  arms.

### 3.2 Results (*estimated*; ms per token, Yi / Llama-2 / DeepSeek)

| state, joins | KS gain against C2 | GPU idle before `o`, p90, C2 → KS | KS layers with idle ≤ 0.1 ms |
|---|---|---|---|
| 2,150, F, qgap 0 | −3.20 / **3.15 / 2.71** | 180 / 225 / 203 → 388 / **27 / 24** µs | 0.00 / **1.00 / 1.00** |
| 2,150, F, qgap 0.02 | −2.88 / 3.14 / 2.82 | → 358 / 24 / 23 µs | 0.00 / 1.00 / 1.00 |
| 2,150, R76, qgap 0.02 | −3.49 / 8.25 / 7.06 | 517 / 562 / 541 → 639 / 188 / 188 µs | 0.00 / 0.00 / 0.00 |
| 2,150, R76, qgap 0.148 | 1.72 / 7.20 / 5.97 | → 483 / 188 / 188 µs | 0.00 / 0.00 / 0.00 |
| cool, F, qgap 0 / 0.02 | −2.61 / 2.83 / 2.75; −1.66 / 3.08 / 2.48 | → KS 23 to 24 µs on Llama-2 and DeepSeek | 1.00 on Llama-2 and DeepSeek |
| Bonnie's analytic KS on C2 (`attn_lane`), 2,150, per pass | 2.64 / 3.33 / 2.71 | – | – |

- **With F (C2's joins):** KS keeps the GPU busy through attention on the MHA subjects. Idle before `o` is the own term,
  H and F's flag (about 25 µs). The DES gain is within 0.2 ms of Bonnie's analytic price.
- **Without F:** the gain is larger, because KS also removes C2's cold `o` launch. But `o` still waits for END-to-seen plus
  a launch, so idle is 188 µs in every layer, and the idle part of the line fails.
- **Yi** (four KV heads): KS loses 2.1 to 3.5 ms in the F rows and in the R76 rows below qgap 0.148 (it gains 1.7 ms at 0.148). The
  GPU's k, v work is too short to shadow the CPU's q and attention. Bonnie's memo says Yi does not need KS, and the line
  covers only the MHA subjects.
- **Not modelled (as in T16):** attention's bus contention with the GPU, and the attention kernel's own speed beside a busy
  GPU.

**T38 (a): pass at C2's schedule** (2,150, F: 3.15 / 2.71 ms on Llama-2 / DeepSeek against ≥ 2.5, and idle ≤ 0.1 ms in
100 % of layers). It does not hold without F: the gain is there (6 to 8 ms), but the idle condition fails in every layer.
At the cool state with qgap 0.02, DeepSeek is 2.48 (just under 2.5). Part (b) was not released and was not run.

## 4. Deviations

1. **ET22 GPU:** counted on clang IR, as T32. The identity ran under Apple's OpenCL with the host shim, not native fp16.
   - I built two work-item widths. The line names `tom_t32_strip.cl` (8 rows); I report both the literal ratio and the
     ratio against a 16-row control.
   - The 64-bit table shift is counted as 1 operation, per T32's rules. Its likely Adreno cost is given separately as an
     estimate.
2. **ET22 CPU:**
   - The table is integer-rounded (section 1.4), which makes the result a lower bound for the spec'd table.
   - The bench ran under the owner's chatfly load, so the minimum over 40 short runs is used. The first 3-run file
     (`tom-et22-cpu-out.txt`) is kept but not used.
   - The bench's kept mask is random, not magnitude-based (timing only).
   - The touched share is 0.6, against GR's 0.64 to 0.67. The ratio moves by at most 0.003 between touched 0.6 and 1.0.
3. **T38 (a):**
   - "C2's schedule" is T16's B7 run at width 1 with C2 + E6 strips' settings.
   - R76's distributions are used for the no-F regime; under F the joins are Bonnie's constants (C2's own join).
   - The verdict is scored at 2,150, the state of Bonnie's price column.
4. **T41:** a desk reading at `620d2225c`; nothing built. The knob is a proposal; it needs a patch and its identity check
   when built.
5. **`tools/c3_k1v_bench.c` changed:**
   - new variant `k1p`;
   - `K1V_SHARE2` (the 2-bit share);
   - `K1V_WARM_ONLY` (skips the 1 GB cold arena);
   - `build_lists_p`.
   It is bench code, not runtime.
