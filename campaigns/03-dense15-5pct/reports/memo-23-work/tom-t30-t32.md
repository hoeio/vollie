# memo-23 work (Tom): T32 (GPU strip kernel, count and identity) and T30 (column rule on the frozen served files)

- **Date:** 2026-12-14. **Author:** tom, `claude-opus-5-5`. Not committed (the lead commits). Released by the owner
  2026-12-14 (STATUS row 78). Pass and kill lines are copied from `bonnie.md` section 6. They were not changed.
- **Labels.** Every number here is *host* (the owner's Apple M4 Pro laptop) or a count or arithmetic on host artefacts.
  Nothing ran on the phone. No number here is a speed, and none says anything about the Adreno 660's timing.
- **No runtime change.** Neither test touches `patches/` or a served file. T32 is a standalone probe kernel and harness.
  T30 runs the existing `tools/c3_colskip.py` unchanged against the existing KleidiAI build. So there is no env knob to
  add and no byte-identity check to make. T30's tool identity against `llama-perplexity` is in section 2.1.

## 1. T32: GPU strip kernel, operation count and identity

### 1.1 What was built (work files in this folder)

| file | what |
|---|---|
| `tom_t32_strip.cl` | the strip kernel `kernel_gemv_strip_q4_0_f32` (one activation column; probe only). `HOST_SHIM` selects a no-fp16 path for the host check |
| `tom_t32.cpp` | host harness. It reads served Q4_0 rows, re-lays them, applies the TEAL keep rule, runs the kernel and compares bit for bit with a scalar reference |
| `tom_t32_count.py`, `tom_t32_roles.json` | the operation counter over LLVM IR, and the block roles read off the IR |
| `tom-t32-identity-out.txt`, `tom-t32-count-out.txt` | outputs |

- **Layout (re-laid from the served rows; the same nibbles and scales).**
  - `q[c·M/8 + p]`: one uint per (input column c, 8 output rows). Nibble r is the served unsigned nibble of row 8p + r.
  - `d[s·M + row]`: the served fp16 scale of (row, strip s), where strip s is columns 32s to 32s+31.
  - A kept column reads M/2 contiguous bytes. A strip with at least one kept column also reads its M scales.
  - Bytes touched ÷ dense = (4 + 32·keep) ÷ 36. At keep 0.6001 the harness measures 0.6445.
- **Kernel.**
  - Inputs: the kept list (ascending column indices), the gathered kept inputs, and per-strip offsets into the list.
  - One work item covers 8 output rows. The 4 subgroups take strips g, g+4, … (the row kernel's K split), with columns
    ascending inside a strip.
  - Per weight: `w = (half)(q − 8) · scale` (the half product, as in the row kernel), then `acc = fma((float) w, x, acc)`.
  - Subgroup 0 then adds subgroups 1, 2 and 3 in that order (the row kernel's reduction).
  - At keep 1.0 the summation order is therefore the row kernel's order.
- **Shapes and data.** Real tensors from the served Llama-2 file (`llama2-7b-q4_0.gguf`, sha256 `8eb4952f…a4bf`), both
  Q4_0:
  - `blk.0.ffn_up.weight`: M 11008 × K 4096.
  - `blk.0.ffn_down.weight`: M 4096 × K 11008.
  - Input x is N(0,1) with seeds 1, 2 and 3. The kept set is |x| ≥ the (1 − keep) quantile of |x| (TEAL's rule).
  - Keep 1.0 keeps all 4096 / 11008 columns. Keep 0.6 keeps 2458 / 6605, and every strip still has a kept column
    (128/128, 344/344).

### 1.2 Identity (*host*)

**Deviation: the kernel ran under Apple's OpenCL (M4 Pro GPU, OpenCL 1.2), not under PoCL.** Docker Desktop's engine did
not answer on this laptop: `docker images` and `docker ps` hung for more than 60 s. So the PoCL image `vollie-ocl` used in
memo-12 could not be started. I did not restart the owner's Docker Desktop, and I did not install a host PoCL (Homebrew's
`pocl` pulls a full LLVM). A GPU is a stricter target than a CPU OpenCL for a bit-identity check, because its fma and
rounding are its own.

- **Reference.** A scalar C++ loop (`-ffp-contract=off`) works from the **served row blocks**, not from the re-laid copy,
  so it also checks the re-lay. It forms the half product with `_Float16` (round to nearest even) and calls `std::fma`.
  It keeps four partial sums by strip mod 4 and adds them as ((p0 + p1) + p2) + p3.
- **Result: 0 elements differ in all 12 runs** (2 shapes × keep 1.0 and 0.6 × seeds 1 to 3; 11008 or 4096 outputs each).
  - The reference's largest error against a float64 dot over the same kept columns is 2.0e-6 to 6.5e-6 of the output RMS.
- **The check is sensitive.** As a negative control, the kernel's `fma` was replaced by `mul + add` with the reference
  unchanged. Then 9,348 of 11,008 elements differ.
- **What this does not show.** The phone path uses native `half` arithmetic and builds with `-cl-mad-enable`. The host
  path emulates the half product with `vstore_half_rte`. Identity on the Adreno is a device question (D6).

### 1.3 Operation count per touched weight (count, not timing)

- **Method.**
  1. Both kernels are compiled by the same front end and optimiser (Apple clang 16.0.0, `-x cl -cl-std=CL2.0 -target
     spir64 -O2`) to LLVM IR.
     - Row kernel: upstream's `gemv_noshuffle_q4_0_f32.cl` at `620d2225c` (sha256 `636126fd…`, the file embedded in
       kits). It is built with the phone's options (`-cl-mad-enable -DSIMDGROUP_WIDTH=64 -DGGML_CL_A6X_CONSTFOLD_FIX`)
       and without `VECTOR_SUB_GROUP_BROADCAST` (phone: `vsgb=0`).
     - Strip kernel: the fp16 path, not the host shim.
  2. Every IR instruction of each basic block is counted per work item (one SIMT lane). An op on an n-wide vector
     counts n.
  3. The count is split into classes:
     - **alu**: integer and float arithmetic and conversions. fma counts 1. A 16↔32-bit integer unpack counts 1;
       i32↔i64 index widening is free.
     - **mem**: one per load, store, image read, vload or vstore.
     - **bc**: one per `sub_group_broadcast`.
     - **adr**: one per getelementptr.
     - **ctl**: compares, branches, barrier and work-item queries.
     - Free: register moves (phi, extract, insert, shuffle, bitcast).
  4. Each block is weighted by how often it executes for one work item of subgroup 0, including the prologue, the
     reduction and the stores.
     - Row kernel: K/128 iterations of 64 weights (2 rows × 32).
     - Strip kernel: K/128 strip iterations, the scale load per non-empty strip, and the inner block once per kept
       column (8 weights).
     - The roles are listed in `tom_t32_roles.json`.
  5. The row kernel's `slid < 4` activation load is divergent. Under SIMT the wave issues it whenever any lane takes
     it, so it is counted at 1 and, as a bound, at 4/64. Both are reported.
- **Primary figure:** "all" = alu + mem + bc + adr + ctl, the issued non-move operations.

| shape (M × K) | keep | row, ops per weight | strip, ops per touched weight | **ratio all** | ratio alu only | ratio alu + mem |
|---|---|---|---|---|---|---|
| 11008 × 4096 | 1.0 | 7.760 (7.672) | 8.198 | **1.056** (1.068) | 1.021 (1.028) | 1.050 (1.061) |
| 11008 × 4096 | 0.6 | 7.760 (7.672) | 8.246 | **1.063** (1.075) | 1.023 (1.030) | 1.053 (1.064) |
| 4096 × 11008 | 1.0 | 7.744 (7.656) | 8.194 | **1.058** (1.070) | 1.022 (1.028) | 1.051 (1.062) |
| 4096 × 11008 | 0.6 | 7.744 (7.656) | 8.240 | **1.064** (1.076) | 1.024 (1.030) | 1.054 (1.065) |

Values in parentheses count the row kernel's divergent activation load at 4/64.

- **Where the counts come from, per weight.**
  - **Row kernel:** alu 6.95 to 7.00 (mask, shift, −8, convert, half multiply, widen, fma, plus the ushort unpack),
    broadcast 0.50 (one scalar broadcast per two rows), mem 0.14 to 0.17.
  - **Strip kernel:** alu 7.14 to 7.16 (the same chain, with no unpack but with two index ops per column), mem 0.39,
    adr 0.39 (per column it loads the index, the input and the uint for 8 rows), ctl 0.28 to 0.30 (the inner loop
    test, once per 8 weights).
  - Keep 0.6 costs 0.01 more than keep 1.0, because the per-strip overhead is spread over fewer weights.

### 1.4 T32 verdict against the written lines

- **Pass.** The count is 1.056 to 1.076 operations per touched weight against the row kernel (≤ 1.25 at both shapes and
  both keeps, under either count of the divergent block). No element differs from the scalar reference (the kill line
  "any element differs" is not reached).
- **What a count cannot see** (each one is for D6 on the phone):
  - **Occupancy.** One work item holds 8 rows, so the strip kernel launches M/8 work items against the row kernel's M/2.
    At M 4096 that is 512 × 4 = 2,048 fibres. The Adreno may need more waves to hide latency.
    - A 4-row variant (ushort per column) would double the per-column index work. That moves mem + adr from 0.78 to
      about 1.5 per touched weight. The ratio "all" would then be about 1.15 (*estimated*, arithmetic on the counts
      above, not compiled).
  - **Load types.** The strip kernel uses buffer loads; the row kernel uses `image1d_buffer` reads through the texture
    cache. The column index and the input value are uniform across the wave; they are counted as full per-lane loads.
  - **Instruction set.** The Adreno compiler's instruction selection is not clang's. For example, the half multiply and
    widen may fuse, and the broadcast may be cheaper or dearer than one op.
- So T32 screens kg at about 1.06 by count, inside Bonnie's 1.15 centre. The decisive kg remains D6's device value.

## 2. T30: the column rule on the frozen served files

### 2.1 Setup

- **Files** (sha256 checked today): Yi `702cc2eb…a299`, Llama-2 `8eb4952f…a4bf`, DeepSeek `f403ddc2…5118`. These are
  `lab/c3/models/*-q4_0.gguf`, the served files (DeepSeek unmodified, no BOS, as `CAMPAIGN.md` records).
- **Build:** `lab/llama.cpp-c3/build-kai` (KleidiAI v1.31.0, `GGML_KLEIDIAI_SME=0`). That is the build of the KleidiAI
  stock references below.
- **Tool and tables:**
  - `tools/c3_colskip.py eval`, unchanged, 8 threads, groups `all`, dense_first 0.
  - `C3_DENSE_W=attn_k,attn_v` on Llama-2 and DeepSeek.
  - Tables `lab/c3/thr6-<m>-q4_0.npz`, calibrated on 16 chunks of wikitext-2 train on these same files without BOS
    (memo-07).
  - `tools/c3_h3_grid.sh` was not used as the driver: its resume check does not see the ` densew` tag. A small serial
    driver, `tom_t30.sh`, calls the same tool once per cell. It is resumable: a cell whose log holds a RESULT line is
    skipped.
- **Stock references** (same build, `llama-perplexity`; not re-run):
  - `-b 512`, full set: `lab/c3/logs/et25/<m>-K-stock-b512.log` (E-T25): Yi 8.4467, Llama-2 7.7463, DeepSeek 8.7705.
  - `-ub 1`, running PPL at chunk 40: `lab/logs/p/ppl-c3k40-<m>-q4_0-ub1-wiki.log` (memo-12): Yi 7.7165, Llama-2
    7.4034, DeepSeek 8.2742.
- **Tool identity on this build** (table `-`):
  - Llama-2 at `-b 512`, 4 chunks: running PPL 5.7843, 6.3438, 7.0093, 8.0004. That equals `llama-perplexity` on
    build-kai (`et25/id-K-stock-b512.log`) to the printed digits.
  - The `-ub 1` 2-chunk check (expected 5.8090, 6.3474): see section 2.2.
- **Logs:** `t30-logs/<cell>.log` (RESULT and PERCHUNK lines), `.log.out` (running PPL), `.log.err`, `times.txt`.

### 2.2 Status and results

**T30 has not produced a lever value yet. It is queued behind a load gate.**

- **Run so far** (`t30-logs/times.txt`):
  - The `-b 512` identity cell passed (section 2.1). It took 324 s for 4 chunks, about 18 times the unloaded rate,
    because the laptop was fully loaded by another job (section 3).
  - The `-ub 1` identity cell ran for 53 min without finishing 2 chunks (unloaded: under a minute). It held about 4 cores
    against the other job.
  - At that rate the eight cells would take several days and would slow the owner's job. I stopped my own run at
    01:11 KST and deleted the partial cell.
- **Now:** `tom_t30.sh` is relaunched detached (`nohup nice -n 10`). Before each cell it waits until the 1-minute load
  average is under 6 (12 cores), so it starts by itself once the other job ends and runs one cell at a time.
  - Cell order: `-ub 1` identity; the four `-ub 1` 40-chunk cells (Yi 42 %; Llama-2 40 % and 35 %, k and v dense;
    DeepSeek 40 %, k and v dense); then the four `-b 512` full-set cells (Yi 42 %, Llama-2 40 %, DeepSeek 40 %,
    Llama-2 35 %).
  - Progress: `t30-logs/times.txt`. Values: `t30-logs/<cell>.log` (RESULT and PERCHUNK lines).
- **ETA** (*estimated*, from memo-07's unloaded rates: 40 chunks in about 3 min at `-b 512` and about 15 min at `-ub 1`;
  E-T25's full set in about 38 min): about **4 to 5 h of idle laptop** once the gate opens. The `-ub 1` cells finish in
  the first hour.
- **Scoring when the logs are in** (lines as written in `bonnie.md` T30):
  - **Pass:** cell ≤ same-build stock × 1.045 at both settings. The thresholds are: Yi 8.8268 (`-b 512` full) and
    8.0637 (`-ub 1` 40); Llama-2 8.0949 and 7.7366; DeepSeek 9.1652 and 8.6465.
  - **Kill lines (× 1.05):**
    - Llama-2 at 35 %: above 8.1336 / 7.7736.
    - Yi at 42 %: above 8.8690 / 8.1023.
    - DeepSeek at 40 %: above 9.2090 / 8.6879.

| subject | cell | `-ub 1`, 40 chunks (stock 7.7165 / 7.4034 / 8.2742) | `-b 512`, full set (stock 8.4467 / 7.7463 / 8.7705) | verdict |
|---|---|---|---|---|
| Yi | 42 %, all inputs | queued | queued | open |
| Llama-2 | 40 %, k and v dense | queued | queued | open |
| Llama-2 | 35 %, k and v dense | queued | queued | open |
| DeepSeek | 40 %, k and v dense (no BOS) | queued | queued | open |

## 3. Deviations

1. **T32 ran under Apple's OpenCL, not PoCL** (Docker's engine was unresponsive; section 1.2). The operation count does
   not depend on the runtime: it is taken from clang's IR for both kernels.
2. **T30's stock values were not re-run.** They are the same-build `llama-perplexity` logs listed above. The tool's
   identity with `llama-perplexity` on this build was checked instead.
3. **T30 ran at lowered priority (nice 15), and slowly.** From about 2026-12-13 23:24 the laptop was fully loaded by another
   of the owner's jobs (a `chatfly` multiprocessing run, 14 worker processes, load average 50 to 85). I did not touch
   it. The perplexity values do not depend on speed or priority.
