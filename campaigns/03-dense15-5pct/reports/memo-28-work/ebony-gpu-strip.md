# memo-28 lane B: does any form let the Adreno 660 profit from column sparsity? (Ebony, 2026-12-23)

Desk work. No model loaded, no phone, nothing committed. Labels: *device* = the phone's report files; *host* = this laptop;
*published* = a cited document; *estimated* = arithmetic or judgement. Sources read: `reports/R84-result.md`,
`prereg/R84-probe-lane-v2.md`, `reports/memo-25-work/tom-r83-strip-defect.md`, `tom-kit-r48.md`, the kernel sources in
`lab/llama.cpp-c3r84/src/llama-vollie-probe.cpp` (strip v2, E6 v2, `r83m`, upstream's row kernel embedded verbatim),
`reports/device/vollie-c3probe-r50-2026-12-22T1808.json` and the two complete r51 reports (`…T1934`, `…12-23T1031`),
memo-23/24/25 (`bonnie.md`), `reports/R75-result.md`, memo-04/07 work files on group skipping.

## 0. One correction that changes the question

**kg is a time ratio per kept column, not per byte.** R84 §4: kg = (t_strip ÷ t_row) ÷ keep. Check on the first cool cell
(*device*): 1,488.9 µs ÷ 878.85 µs ÷ 0.6 = 2.824.

- A strip kernel that **equals the row kernel's bytes per second** reads 15.590 MB instead of 24.188 MB, so
  t_strip = 0.6445 × t_row and **kg = 1.074**, not 1.67 (*estimated*, arithmetic on *device* `touched_mb`).
- **kg 1.67 = 1 ÷ 0.6 is the dense row kernel itself**: a strip kernel as slow as not skipping at all.
- So the sentence in `R84-result.md` ("a strip kernel that only matched the row kernel's bytes per second would sit at kg 1.67 …
  the lane needs a strip kernel faster per byte than upstream's row kernel") and STATUS line 1175 are wrong as written. I
  have not edited them; the lead should add a dated note.
- What the 12-lines really ask, in the row kernel's per-weight rate (*estimated*): kg 1.63 (DeepSeek) = **66 %** of the row
  kernel's bytes per second (19.0 GB/s of touched bytes at 840 MHz); kg 1.89 (Llama-2) = 57 % (16.4); pass line 1.30 = 83 %
  (23.8). Measured: strip v2 10.98 GB/s (38 %), `r83m` 12.90 (45 %) (*device*, 11008 × 4096, 840 MHz).

The route therefore does not need a kernel better than upstream's. It needs one that loses at most a third against it.

## 1. Diagnosis

### 1.1 What the data shows (*device*, three reports; arithmetic on them is *estimated*)

| observation | numbers |
|---|---|
| Cost is per kept column; no fixed part | strip v2 t(0.6) ÷ t(1.0) = 1,489 ÷ 2,349 = 0.634; touched bytes 0.645 |
| Per weight at 840 MHz | row 19.5 ps; `r83m` 46.8 ps (× 2.40); strip v2 52 to 55 ps (× 2.67 to 2.82); E6 v2 69.5 ps |
| The strip kernels are nowhere near the bus | 10.98 GB/s against the row kernel's 28.86 on the same phone state |
| Both kernels follow the GPU clock, in step | row 879 / 1,035 / about 1,300 / 1,600 µs at 840 / 676 / 608 / 443 MHz (period × 1.90, time × 1.82); kg on 11008 × 4096 stays 2.77 to 3.04 across all four clocks |
| Unrolling by 4 made it slower, not faster | strip v2 ÷ `r83m` = 1.17 (11008 × 4096), 1.36 (4096 × 11008); `private_b` 144 → 272, `wg_max` 896 → 384 |
| More registers is not the whole story | row: `private_mem` 200, `wg_max` 512, and it is 2.4 × faster per weight than `r83m` (144, 896) |
| Extra loads cost about in proportion | E6 adds 9 loads per strip and item (2 `vload` + 8 table reads replace 1): loads + 9 % at keep 1.0, + 15 % at 0.6; time + 16.5 %, + 26 % |
| Shape matters more for strips than rows | same clock (443 MHz, r51 `…T1031`): strip v2 kg 2.88 on 11008 × 4096, about 3.45 on 4096 × 11008; rows per weight + 11 % at 676 MHz |
| Small changes to the row kernel fall off a cliff | upstream's own `_mc3` at two columns: 3.3 × the one-column time (R75); `q6k4g`: `private_b` 520, `wg_max` 128 (R84 C) |

Shape and heat are confounded in R84's own file (4096 × 11008 never ran at 840 MHz); the 443 MHz pairs of the r51 rerun
separate them.

### 1.2 What the sources differ in (read from the code, not measured)

| | row kernel (upstream) | strip v2 / `r83m` |
|---|---|---|
| weights | `read_imageui` on an `image1d_buffer_t` | `q[…]` on a global buffer |
| x | 4 lanes read it, `sub_group_broadcast` hands it to the wave in registers | every lane loads `xk[i]` from global memory |
| index | none (fixed strides) | every lane loads `col[i]`, and the weight address depends on it |
| per-lane memory loads per 64 weights | 9 (8 texels + 1 `half2` scale) | 24 (8 weights + 8 `col` + 8 `xk`) + scales: **× 2.67** |
| accumulators | `float2` | `float8` |
| wave size | `qcom_reqd_sub_group_size("half")` | not set (the compiler chooses; not printed) |
| arithmetic per weight | extract, − 8, int → half, half ×, half → float, multiply-add | the same |

### 1.3 Inference (mine; not shown by the data)

1. **The gap is a load-path gap, not an arithmetic or a bus gap.** The arithmetic per weight is identical, the bus is two
   thirds idle, and both kernels scale with the GPU clock. The load count per weight differs by × 2.67; the measured gap is
   × 2.40 (`r83m`) to × 2.82 (strip v2). E6's surcharge fits the same reading. The agreement of 2.67 with 2.4 to 2.8 may be
   partly luck; I hold it as the leading cause, not as proven.
2. Buffer loads go from the shader processor to the L2 cache; read-only images go through the texture processor and its own
   L1 cache, which "most GPUs" do not have for buffers (*published*, Qualcomm guide §3.2, §7.1.5.3). Uniform values that
   every lane re-loads are the worst case of that path.
3. Unrolling cost registers (the guide lists loop unrolling among the things that raise the footprint and lower the number
   of waves, §6.1.3) and bought nothing, so the kernel was not short of loads in flight. It is short of cheap loads.
4. 4096 × 11008 has 8 work-groups of 8-row items (2,048 fibres) against the row kernel's 8,192; fewer waves to hide latency
   (guide §3.2: "latency bound if it does not have enough waves"). This explains the shape penalty, by inference.
5. Not explained: why `r83` (software `fma`) has a larger footprint than `r83m`; which wave size the strip kernels got.

## 2. Forms

Bytes and loads are per 64 kept weights; kg at keep 0.6, both shapes; all kg values *estimated* (judgement on the diagnosis),
except the two measured rows. My record on this kernel family is poor (R84 predicted 1.5, measured 3.16), so the bands are wide.

| form | what changes | loads per lane / bytes per 64 kept weights | registers | expected kg (band) | numerics | host check first |
|---|---|---|---|---|---|---|
| strip v2 | – | 24 + scales / 34.4 B | 272, `wg_max` 384 | **3.16** (*device*) | lane | – |
| `r83m` | – | 24 + scales / 34.4 B | 144, 896 | **2.38** (*device*) | lane | – |
| **S1** on `r83m` (scale late) | − 2 of 7 operations per weight; loads unchanged | 24 / 34.4 B | about `r83m` | 2.15 (1.9 to 2.4) | new summation order | operation count (T39 i) |
| **S2**: `r83m` + weights through an image + `col`, `xk` loaded once per strip by lanes 0 to 31 and broadcast + half wave | the load path becomes the row kernel's | 8 + about 1.2 / 34.4 B | about `r83m` | **1.5 (1.1 to 2.2)**; P(≤ 1.63) 0.45 | **bit-identical to strip v2** (same order) | identity under a shim; load count |
| S2 + S1 | both | as S2 | as S2 | 1.35 (1.0 to 2.0) | new summation order | as S2 |
| **M**: upstream's row kernel and layout, per-column test on a uniform mask (kept columns only do arithmetic; a texel is skipped when all 4 of its columns are dropped, 2.5 %) | no second copy of the weights; bytes not saved | 9 / 36 B (all bytes) | row + mask; cliff risk | **1.4 (1.2 to 1.8)**; P(≤ 1.63) 0.5 | **bit-identical to the row kernel with x zeroed on dropped columns** | identity; branch count |
| **Q**: row kernel, 4-column units dropped by unit energy | saves loads and arithmetic for dropped units | 9 per kept unit | row | 1.45 (1.3 to 1.6) as a dense-equivalent | **new skip rule**: 14 to 16 % of units at equal dropped energy for independent inputs (*host* simulation, Gaussian / Laplace / t3), against 40 % of columns | full perplexity gate, both batch settings |
| blocks of 32 | row kernel over a kept-block list | 9 per kept block | row | 1.5 to 1.66 dense-equivalent | new skip rule: 9 to 10 % of blocks on `down` (*host*, memo-02 §8), 4 to 6 % independent | **closed before** (memo-04, memo-07); nothing new |
| **I8**: `qcom_dot8_acc` on nibbles spread to bytes, x as int8, scale late | arithmetic about 1.3 to 2 operations per weight instead of 7 | 9 / 36 B dense | small | 1.0 to 1.7 dense-equivalent, only if the row kernel is arithmetic-bound | **x quantised to 8 bits** | needs α (§4 T3) first |
| half or int accumulators | – | – | the guide's profiler chapter names "full registers and half registers" | × 0.9 to 1.0 on any form | fp16 represents integers exactly only up to 2,048 (guide, chapter 7); int needs I8's x | not worth a cell alone |
| several small kernels over the kept list | – | unchanged per weight | – | no gain; adds dispatches | – | **closed**: no mechanism |

Notes on the rows:
- **M's bound.** If α is the share of the row kernel's time that is arithmetic, M costs
  [(1 − α) × 0.975 + α × 0.6] ÷ 0.6 plus about 5 % for 32 uniform tests per block: 1.66 at α 0.2, 1.38 at 0.5, 1.18 at 0.8.
  It cannot be much worse than dense (1.67) unless the tests push the kernel over the register cliff that `_mc3` fell off
  (P 0.25, judgement). α is unknown; no report separates it.
- **M and the bus.** M still reads every weight byte, so A2's bus sum does not fall. Bonnie's lane prices that; I only flag it.
- **I8.** The driver lists `cl_qcom_dot_product8` (*device*, R72 and all four r50/r51 files); the guide defines
  `int qcom_dot8_acc(uint p0, uint p1, int acc)`, signed × unsigned, saturating (*published*, §9.5.1). Upstream llama.cpp at
  `620d2225c` uses integer dot products only in prefill `gemm` kernels, none in a `gemv` (*host*, file list). That is a hint,
  not evidence, that the decode `gemv` is not arithmetic-bound.
- **Blocks of 32 and Q against the dense fallback.** Dense rows on the GPU are kg 1.67 with no quality spent (Bonnie's AS).
  A coarse rule must beat that by enough to pay for its quality; blocks of 32 do not, Q barely.

## 3. Verdict

**Continue, with S2 first and M as the bounded second; do not close yet.** Reasons:
1. The kill in R84 was of kernels that differ from the row kernel in exactly the load path and the load count. Nothing
   measured tests a strip kernel that loads the way the row kernel does.
2. The bar is 66 % of the row kernel's per-byte rate, not more than 100 % (§0).
3. S2 keeps strip v2's bits (0 differing elements against the row kernel at keep 1.0 on the phone, 6 of 6), so it needs no
   new numerics gate. M needs no re-laid weight copy.

P(best of S2 and M ≤ 1.63) 0.6; P(≤ 1.30) 0.25; P(both > 1.67) 0.25 (*estimated*, judgement).

**The opposite case, stated with the same care.** Close the route if the best form is above 1.67: then the GPU gains nothing
from skipping against plain dense rows, and no form in the table has a mechanism left (S1 and half accumulators act on
arithmetic, which the clock and load evidence does not point at; coarse rules are dominated by dense). The evidence for
closing today is: two misses in a row on this kernel family, the `_mc3` and `q6k4g` cliffs, and that every strip form so far
ran 2.4 × or worse. That is a reason for a wide band and one decisive cell, not for closing unmeasured.

Disagreement to record: R84's lead reading says the lane needs a kernel faster per byte than upstream's. I say it does not (§0).

## 4. Tests (lines written before any run; the lead decides them)

| # | test | cost | pass | kill |
|---|---|---|---|---|
| **T1** | *Host* (Tom): write S2 and M in the T32 harness. S2 against strip v2, M against the reference with x zeroed on dropped columns, 2 shapes × 3 seeds × keeps 1.0 and 0.6, broadcast emulated under `HOST_SHIM`. Count per-lane memory loads per 8 kept weights in the compiled IR | half a day, no model | 0 differing elements in 12 of 12 for each; S2 count ≤ 1.25 (strip v2: 3; row: 1.125) | S2 count > 2 (the form cannot be written without per-lane uniform loads): S2 dropped, M goes on alone |
| **T2** | *Device*, model-free, one block A as R84's (same shapes, seeds, cap, pre-flight): row, `r83m`, S2, S2 with the image only, S2 with the broadcast only, M; `kinfo` with the sub-group size added. Needs the owner's exception to the hold | about 3 min after the rest; one kit | best of S2 and M: **kg ≤ 1.30** at keep 0.6 (R84's line, unchanged) | **best > 1.67** (no better than dense rows): GPU column sparsity is closed in every form and the GPU shard stays dense. Between: re-priced; 12-lines 1.63 / 1.89 |
| **T3** | *Device*, same block, two diagnostic cells: the row kernel with its arithmetic removed (texels XOR-reduced) and with its loads removed (one texel reused). α = arithmetic share | two cells, seconds | α ≥ 0.5: I8 and S1 go to a host numerics gate | α ≤ 0.25: I8, S1 and half accumulators are closed (arithmetic is not the limit) |

My predictions for T2 (before data): S2 1.5 (1.1 to 2.2); M 1.4 (1.2 to 1.8); image-only and broadcast-only each between
`r83m` and S2, broadcast-only the larger step, P 0.6; strip kernels' sub-group size 128, P 0.5. For T3: α 0.4 (0.2 to 0.7).

## 5. Sources

- Qualcomm, *Snapdragon Mobile Platform OpenCL General Programming and Optimization*, 80-NB295-11 Rev. C, 2023-02-13, read
  in full text on 2026-12-23: <https://docs.qualcomm.com/bundle/publicresource/80-NB295-11_REV_C_Qualcomm_Snapdragon_Mobile_Platform_Opencl_General_Programming_and_Optimization.pdf>.
  §3.2 (buffers through L2, images through the texture processor and L1; waves, latency bound), §6.1.3 (register
  footprint: control flow, private arrays, loop unrolling), §6.2 and §7.1.5.3 (images preferred over buffers; L1
  "unavailable on most GPUs" for buffers), §9.2.1 (half and full wave), §9.5.1 (`cl_qcom_dot_product8`).
- Qualcomm OnQ, "Better OpenCL performance on Adreno: memory optimization", 2016-05-31 (summarising fetch): "it works better
  to read from an image object than from a buffer object"; no numbers.
  <https://www.qualcomm.com/news/onq/2016/06/better-opencl-performance-qualcomm-adreno-gpu-memory-optimization>
- Qualcomm OnQ, "Matrix multiply on Adreno GPUs, part 2", 2016-10-16 (summarising fetch): one operand through the texture
  path, the other through global memory; no timings.
  <https://www.qualcomm.com/news/onq/2016/10/matrix-multiply-adreno-gpus-part-2-host-code-and-kernel>
- Upstream llama.cpp at `620d2225c` (2026-10-15), `ggml/src/ggml-opencl/kernels/` in the lab tree: `gemv_noshuffle_q4_0_f32.cl`,
  `gemm_noshuffle_q4_0_q8_1_dp4a.cl`.
- No published Adreno microbenchmark of buffer against image reads with numbers was found; none is claimed.

## 6. Next questions (input to the lead's plan)

1. T1 on the host, then whether T2 gets a device slot.
2. If M passes and S2 does not: Bonnie's price of a lane whose GPU shard skips arithmetic but not bytes.
3. If α ≥ 0.5: an int8-x numerics gate for I8 (with lane D).
