# memo-32 work: Tom, the R87 probe (0039 on 0038), its parser and kit r54's app wiring

2026-12-25. Code and host checks only. No phone run, APK, upload, tag, commit or push. Every number is labelled *host* (Apple M4 Pro, function
only, never phone speed), *device* (quoted from a named R-round) or *estimated*. Agent model: tom `claude-opus-5-5`. Host logs are in the
session scratchpad (not tracked); the lines quoted here are copied from them.

## 1. What was built

| file | what | sha256 |
|---|---|---|
| `patches/llama.cpp-c3/0039-r87-probe.patch` | blocks `r87s`, `r87g`, `r87z`, and a live file for `l31`; only `src/llama-vollie-probe.cpp` (704 lines added, 2 changed: the `known` list and the `l31` call) | `8f6fbd2d38348d59f06ce96ca2d570e52f867341f13a31bd067f0d3bf8c9c7e2` |
| `patches/llama.cpp-c3/0038-l31-lane-cell.patch` (unchanged, below 0039) | block `l31` | `0cce85536bb60da492b499f584fc2000ef8881a5f95c35a7f4caf9dde665fc05` |
| `patches/app-c3/0024-kit-r54.patch` | kit r54 on 0023 (r53): `pubspec.yaml`, `lib/research.dart`, `lib/settings_screen.dart`, `test/kit_lines_test.dart` (358 lines) | `0345986722480bcebc56074b9b56e7619ca0101668463027abd41b21b9a14d09` |
| `tools/c3_probe_parse.py` | `r87report` (blocks r87s / r87g / r87z and l31 per subject), `r87selftest` | `ac26775eff46cc34f6e36fcbbead3c4e75f10c035994a7a30110c00239810a29` |

Lab trees (git-ignored): `lab/llama.cpp-c3r87` = `lab/llama.cpp-c3l31` + 0039 (byte for byte: 0039 applied to l31's probe file with
`git apply` gives r87's file; every other file of the two trees is equal). `lab/app-c3r54` = `lab/app-c3r53` + 0024 (the same check on the
four files). Native series for the kit: kit r52's (`lab/c3/r52series`, which r53 reuses) + 0038 + 0039. 0038 and 0039 change only libllama's
probe file, so `libggml-cpu` is r53's.

Every block is off unless `VOLLIE_PROBE` is set **and** its own knob is exactly `1`: `VOLLIE_C3_R87S`, `VOLLIE_C3_R87G`, `VOLLIE_C3_R87Z`
(0038's `VOLLIE_C3_L31` for l31). No graph calls the probe, so nothing here can change a perplexity value. Every GPU dispatch goes through
0029/0030's pre-flight (projection inside `VOLLIE_C3_GPU_CAP_MS`, 16 ms in the kit), batches inside the cap, 0008's 2 s deadline on every wait,
and a check of every dispatch's device time against the cap after the fact (a trip voids the cell). None of these was weakened.

### 1a. `r87s`: single-submission chain (D2)

- **Form.** One flush carries D joins (`VOLLIE_C3_R87S_D`, default 4, at most 8): `[pad] copy gemv` D times, gemv = upstream's re-laid
  Q4_0 row kernel on 11008 x 4096 (block J's matrix). The next submission is enqueued and flushed while the one before it runs (two in flight),
  so the first join of a submission is a queued kernel behind a new kgsl submission, and the others are queued kernels inside the same one.
- **Host writes while the queue runs.** For join n the host polls the event of the gemv that produced join n-1; when it ends, the host writes
  input n into host-visible memory (fine-grain SVM where offered, else a mapped `ALLOC_HOST_PTR` buffer, block J's `Shm`), sequence number last
  (release). The copy kernel reads the number first, then the input, and stores the number it saw in a slot of its own (one per enqueued copy).
- **Miss.** The host reads that slot after the copy's event ends. Not n = miss. Then the rest of that submission and all of the pre-fed next
  one are discarded (they still run; in queue order their outputs are overwritten later), join n is relaunched in the launched form (write
  buffer + gemv + flush), and the chain restarts at n + 1. The discarded work is inside the miss's gap.
- **A stale input can never pass as good.** After the cell every join's output buffer is compared (memcmp) with the reference output for its
  input. `wrong` counts all bad outputs, `wrong_hit` those of joins counted as hits, `stale` those equal to the other input's output. Any
  `wrong` or `wrong_hit` voids the cell (`void=wrong`).
- **Gap and clock.** Gap of join n = `CL_PROFILING_COMMAND_START` of the gemv that produced join n minus `CL_PROFILING_COMMAND_END` of the gemv
  that produced join n-1, on the profiling queue: the device timer as the driver reports it, in us. So the gap contains the pad and the copy
  kernel. Classes: `in` (both gemvs in one submission, a hit), `b` (first join of a pre-fed submission, a hit), `r` (first join after a
  relaunch, a hit), `m` (misses; relaunch gap). Each printed as mean, p50, p90 and count; miss rates overall (`miss_pct`), inside
  (`miss_in_pct`) and at the boundary (`miss_b_pct`). Also `pad_us_p50`, `copy_us_p50`, `after_pad_us_p50` (copy start - pad end).
- **Cells.** launched, pads 0 / 30 / 60 / 100 us, launched (block J's order, pad calibrated as in J); 600 joins each; lead thread on cpu 4,
  three K1 threads on 5-7 (J's load); pins held, `void=placement` and one retry. The launched cells' gaps are in `gap_all_*` (mean included, D5).
- **Cap.** Besides the per-dispatch cap, a cell whose projected submission time D x (gemv projection + pad + 20 us) exceeds the cap is not run
  (`void=cap_sub`). At D 4 that is about 4.5 ms on the phone (*estimated* from R86 P's 24 GB/s row rate).
- **Printed lines.** `ln_pass` = (gap_in_mean <= 100 and miss_pct <= 5), `ln_kill` = (gap_in_mean >= 180, or margin 100 and miss_pct > 20), per
  sub cell. The parser shows them only for valid cells.

### 1b. `r87g`: K1g cells (D4 / E31-2, and D3)

- **Kernels.** K1 = 0032's strip kernel (`z86::p1_k1`, block Z's copy). K1g = the same kernel tile by tile with only the line address changed
  (E31-1's `k1g_line`): per group of G tiles and block, the Gl x 4 scale lines, then per column its Gl lines one after another. `k1gpf` adds one
  `PRFM` (`__builtin_prefetch`, PLDL1KEEP) of the same column's next-tile line unless the tile is the group's last. In the NDK build `k1g1` has
  one `prfm`, `k1g0` and the broken `k1gb` none.
- **Identity first** (cpu 4): K1g against K1 bit for bit, after converting K1's layout to K1g's, on 11-tile matrices (a partial last group) of
  both widths, G 4 / 8 / 16, PRFM off and on, five inputs (keep modes incl. empty blocks; input scales random, mixed, subnormal, never all zero),
  plus the broken address (E31-1's control). If it fails, every K1g cell is `void=identity`.
- **Image.** Block Z's 558 MB file-backed image (page cache dropped), with realistic fp16 scales also where K1g G 4 and G 8 keep them. The same
  bytes are read as tall (11008-row matrices, K 4096, **G 8**) and as wide (4096-row, K 11008, **G 4** as the brief asks). Note: the image is two
  different matrices under the K1 and K1g layouts (no conversion), which is right for rates; identity is the converted check above.
- **Cells.** read, b1s (dense rows), K1, K1g, K1g+PRFM at keep 0.6 (`x06`), then reversed (ABBA); four threads on cpus 4-7; 1 s warm-up and
  3 s measured; conditions in the order tall alone, tall beside the GPU, wide beside the GPU, wide alone. "Beside" = block P's feeder running
  upstream's row kernel over 20 synthetic 11008 x 4096 copies for the whole cell. Each cell: touched GB/s (dense bytes for read / b1s, kept
  bytes for K1 / K1g), GPU GB/s, caps, clocks, faults, pins.
- **Sum line per shape and condition**: means of the valid ABBA pair; `best_over_k1` (best of K1g, K1g+PRFM over K1, touched rates);
  `frac` (touched / dense bytes, 0.6456 tall, 0.6397 wide at x06) and `ideal` = 1 / frac; returned share two ways: `ret_rate` = K1g touched rate
  / b1s dense rate (ideal 1; it equals speedup x frac) and `ret_skip` = (1 - t_K1g / t_b1s) / (1 - frac), the share of the skipped bytes' time
  that came back (ideal 1); `speedup_vs_b1s` = t_b1s / t_K1g against `ideal`.
- **D3** is read from the b1s cells beside the GPU (cold image), and separately from 0038's `Pb` cells on the served file (section 2).

### 1c. `r87z`: zigzag-form GPU column kernel (E32-3)

Sources read today: arXiv 2511.04477 v1 HTML (sections 4.1.2, 4.2.2, 4.2.3), and Qualcomm 80-NB295-11 Rev. C, "Snapdragon Mobile Platform
OpenCL General Programming and Optimization" (PDF from docs.qualcomm.com, sha256 `59ceee4f...0eeb3a`; sections 6.2-6.5, 7.1.3, 7.1.5.3 with
Table 7-2, 7.2.2). What I took from them:

- Paper: column superblocks of 256 rows stored row-major (4.1.2); per superblock row, n1 work-groups of n2 sub-groups share the columns and
  reduce their partials after the loop, no global atomics (4.2.2); a compact index list of the active columns built before the kernel and
  split evenly over the n1 x n2 sub-groups (4.2.3). Their superblock is a requantised Q4_K with a per-column scale.
- Qualcomm: 128-bit vector loads per work item are better than coalesced 16-bit loads (6.3, 7.2.2); buffers do not go through the L1 on most
  Adreno GPUs (Table 7-2), images do; local memory and barriers have a cost (6.5), so one barrier per work-group; uniformly read small arrays
  could go to constant memory with `max_constant_size` (7.1.3), not used here (the kept list is up to 44 KB).

Kernel (`SRC_ZZ`, sha256 `e74797c3...b6c6c7`): weights in a plain buffer, one `uint4` per (superblock row, column, 32-row set), so a column of a
superblock is 128 contiguous bytes; Q4_0's row scales stay row-grouped ([row R][strip][256 rows] halves) and a lane reloads its 32 scales only
when its column's strip changes. A worker is 8 lanes of one sub-group (one row set each); worker w of NW = N1 x NSG x 8 takes list entries
[n w / NW, n (w+1) / NW); a lane keeps 32 float sums; per work-group the worker sums of each row are added in worker order in local memory
(16 KB at NSG 2); `zz1` is one work-group per 256 rows, `zz4` four plus a second dispatch that adds the four partials in order (device time
START of the first to END of the second). Product as S2's: `(half)(q - 8) * scale`, then `mad(weight, x, sum)`.

**Identity.** Its summation order is not S2's (S2 sums strips g, g+4, ... per sub-group), so it cannot equal S2 bit for bit. It is compared
bit for bit with a CPU emulation of its own order in two roundings (mode 2: product and sum rounded apart; mode 1: fma), and by error with S2
and with float64 (`err_vs_s2`, `err_vs_f64`, max error over rms). `zz1bad` (each worker backwards) must be caught. Identity runs on seed 1 at
keep 1.0 and 0.6 (CPU time on the phone); a failure voids every zz cell.

**Cells.** row (dense), S2, zz1, zz4 at keep 0.6, two shapes, three seeds, pass 1 then reversed; 20 warm-up and 200 timed launches;
kg = (t / t_row) / 0.6 on `dev_us_p50`, as R86 K. Effort: this item took less than a third of the work, so it is in the patch.

### 1d. App, kit r54 (0024)

- One run button, `Run R87 (kit r54: lane cell on Llama-2, DeepSeek, Yi; joins, K1g, zigzag; no model needed; about 20 to 45 min; no charger)`,
  and one save button, `Save R87 results (kit r54) to Downloads`. R86's run and save buttons are gone from the page (the code stays, unused).
- `r87Run`: an R87 report kept from an earlier press goes to Downloads first (a failed save stops the press and keeps it); then `c3Probe` with
  `r87`: the loaded model is unloaded, each block runs after the r16 gate, the report (`kind c3_probe`, kit r54, key `r87_report`) is saved
  before and after every block, and at the end it is saved to Downloads as `vollie-c3probe-r54-<time to the second>.json`; the model is
  reloaded. No upload.
- Knobs per native call, only the block's own (`Research.r87Env`): `VOLLIE_PROBE=1`, `VOLLIE_C3_GPU_CAP_MS=16`, and `VOLLIE_C3_R87S` / `_R87G` /
  `_R87Z`, or for l31 `VOLLIE_C3_L31=1` and `VOLLIE_C3_L31_FILE=<kit folder>/<subject's served file>`; all unset after every call. A subject whose
  file is not ready (size and `.verified` sha256) is recorded `skipped: file missing`.
- **Order** (`Research.r87Plan`): l31 Llama-2, l31 DeepSeek, r87s, r87g, r87z, l31 Yi. Residency first on the two subjects that need it most,
  right after the model is unloaded and while the phone is coolest; the model-free blocks next; Yi last, so that if the budget bites, Yi goes.
- **Time** (*estimated*): l31 about 4 min per subject (id, a 1.9 GB copy, 11 rate cells of 11 s, 31 s res), r87s under 1 min, r87g about
  3.5 min (image write, 40 cells of 4.3 s), r87z 1 to 1.5 min: about 18.5 min of blocks. Gates up to 180 s each, 6 gates: worst case
  36.5 min. A hard budget of 45 min (`Research.r87Budget`): each gate waits at most what is left after its block's estimate, and a block that
  would end after 45 min is skipped and recorded (`skipped: round budget`). A hung block still costs up to the 600 s block limit; that is
  the one way past 45 min (then the next blocks are skipped).
- **r53's gate fix kept:** `c3Probe` clears `optimizing` in its `finally` (tested), and R86's `r86Run` code with its fix is unchanged.
- l31's lines now also go to `<dir>/x4-live-l31.txt` as they are printed (0039), so a hung l31 keeps them, as the other blocks do.

## 2. Parser (`tools/c3_probe_parse.py`)

`r87report` prints, under "R87", each block's power / charger / error / hang state (a block with any of these is `VOID (block)`; a skipped
block says `SKIPPED (<reason>): not run, no data`), then:
- S: the cell table with the gap classes, miss rates, wrong / wrong_hit / stale, `pass_line` / `kill_line` (the brief's lines, valid cells only)
  and status (`VOID (wrong | cap | cap_sub | err | hang | placement)`); the launched reference; which margins meet each line.
- G: identity verdict; the cell table; the sum table recomputed from the valid cells (not the probe's sum line), with the D4 line per shape
  (beside: pass part >= 1.30, KILL < 1.08; alone: >= 1.10) and D3 (b1s beside the GPU >= 20.0 / KILL < 17.0).
- Z: identity table; kg per shape for S2, zz1, zz4 with the GPU clock seen and the E32-3 line (PASS <= 1.15 on both, KILL > 1.40 on either).
- l31, one section per subject: `id` match counts (up / nm / bad caught; VOID unless the broken control is caught everywhere), src / copy (a
  copy that stopped early is `SHORT`: not at the design size), drop, pre-flight, the rate table and means, D3 on the served file (Pb), the mem
  table and a residency line (min `cpu_resident` over the res window against 0.99, majflt in the res cell, kgsl page_alloc held or fell).
  The 0.99 is labelled as the parser's default; the pre-registration's thresholds decide.

## 3. Checks and results (all *host*)

| # | check | result |
|---|---|---|
| 1 | builds, host test flags (`-DVOLLIE_R46_HOST_TEST`) | pass; no warning in new lines (the two `-Wcast-qual` warnings at lines 114-115 are the old `Out` struct) |
| 2 | knob unset: `r87s` / `r87g` / `r87z` return -1 with `VOLLIE_PROBE` set and their knobs unset, and with the knobs set but `VOLLIE_PROBE` unset | pass, 6 of 6 |
| 3 | old blocks unchanged: hdr, r46a (`VOLLIE_C3_R46_V2=1`), r84d, r86k, l31 (no file), r86j (with all three r87 knobs set), new build against `lab/llama.cpp-c3l31/build-h31` | pass: 562 + 28 lines; after removing timing, clock and count fields (identity, mismatch, sha256, ok and void fields kept), no difference |
| 4 | r87s plain on the Apple GPU | runs; every chained copy misses (block J showed the same Apple artefact: mapped host memory) and every output is right (`wrong=0` in 6 of 6 cells); Apple timestamps are not meaningful (negative after_pad) |
| 5 | r87s, `VOLLIE_C3_R86_TEST=jmiss:100` (input written after the copy) | 600 of 600 injected joins miss, `wrong=0`, `void=0` in every sub cell |
| 6 | r87s, `VOLLIE_C3_R87_TEST=fakehit:50` and `:100` (a miss counted as a hit) | caught every time: `wrong_hit=300` / up to 598, `void=wrong` in every sub cell; with 100 the in / b / r classes fill (n_in 450, n_b 149, n_r 1), so the stats path runs |
| 7 | r87g identity (K1g vs K1) | 60 of 60 cells 0 mismatching rows; broken address caught 30 of 30 (a first version missed 6 when all input scales were zero; inputs fixed so that no configuration is degenerate) |
| 8 | r87g, `kbad:k1g` | identity `ok=0` (84,480 rows), every K1g cell `void=identity`, sum lines `n=2/2/2/0/0` |
| 9 | r87g full block | 40 cells and 4 sums, `void=0` (pins `na` on macOS). M4 rates mean nothing for the phone (K1g ran below K1 here: the M4's prefetcher and TLB are not the A78's, memo-05) |
| 10 | r87z on the Apple GPU (HOST_SHIM: fp16 products through `vstore_half_rte`) | zz1 and zz4 = mode-2 emulation bit for bit, 8 of 8 (two shapes, keeps 1.0 / 0.6); zz1bad caught 4 of 4; `err_vs_s2` 2.5e-6 to 3.7e-6, `err_vs_f64` 7.1e-4 to 7.5e-4 (S2's own line in R86 K was <= 1e-3). A first emulation was contracted to fma by the host compiler (mode 1 = mode 2 counts); fixed by two statements, as 0006's emulation does |
| 11 | r87z, `kbad:zz` | zz1 `match=none`, `id_ok=0`, all 24 zz cells `void=identity`, row and S2 cells unaffected |
| 12 | l31 with Llama-2's served file, 0.3 GB span, 2 s cells, 5 s res | runs: 11 chunks, 139.5 MB copy, id up = mode 1 in 12 of 12, nm = mode 2 in 12 of 12, bad caught 12 of 12 (as 0038's host check); the live file holds all 72 of the block's own lines (the hdr lines before it and the end line after it are printed outside the block) |
| 13 | NDK r28.2, arm64, `android/build_cpu.sh`'s configuration, target `llama` | `libllama.so` links, exports `llama_vollie_probe`; no warning in new lines |
| 14 | parser `--selftest` | pass: all earlier self-tests, and `selftest r87 ok` (pass, wronghit, lowmem, k1gbad variants; R87 lines do not change any other line) |
| 15 | parser on real reports | output byte-identical to the committed parser on six device reports (r46, r50, r51 x3, r52) |
| 16 | parser on a report assembled from the host outputs of checks 4, 9, 10, 12 plus a skipped Yi block | every section prints; the skipped block is marked |
| 17 | Dart: `flutter test` in `lab/app-c3r54` | 51 of 51 pass, including the new `kit r54` test (plan, knobs per block, worst-case budget, gate limit, file name, labels, one run button, no older round's run or save button, r53's gate fix) |
| 18 | `flutter analyze lib test` | the same 8 findings as r53 (old unused fields and doc comments), none new |
| 19 | 0024 applied to r53's four files reproduces r54's | pass |

## 4. Not checked

- **Everything about the Adreno:** whether the r87s copy kernel sees host writes in time (hits), whether kgsl gives submission-boundary costs
  different from in-submission costs, every timestamp, the ZZ kernel's build, registers, local memory, rate and rounding (`mad` may fuse there:
  then zz matches mode 1, which is fine for identity but the lane fallback would have to compute mode 1), the K1g rates and the PRFM's effect
  on the A78, the beside-GPU contention, the 16 ms cap in practice for two-in-flight submissions, l31's kgsl lines and MADV_COLD.
- The full APK (no debug build was made; the Dart tests and the NDK link are what was checked).
- Memory headroom of r87z on the phone: 20 copies of three layouts per shape is about 1.5 GB of GPU buffers at once (R86 K held about 1 GB).
- Thermal behaviour over the round. Real pin refusals by core control (only injected ones were tested, in 0036).
- `tools/c3_a78_pipes.py` instruction counts for K1g's inner loop were not run (identity by memcmp only).

## 5. Where a pass or kill line cannot be read cleanly from these cells

1. **D2, which pad.** The gap contains the pad (and the copy kernel), so at the 100 us pad `gap_in_mean` is at least about 100 + copy and the
   pass line can only be met at pads 0 to 60. The kill's "misses > 20 % at a 100 us pad" is read on the margin-100 cell; "mean >= 180" is applied
   to every cell. The pre-registration should say at which pad(s) pass is read, and whether "misses" is `miss_pct` (all chain joins, what the
   parser uses) or `miss_in_pct` (inside only). `gap_in_mean` excludes misses (their gaps are `gap_m_*`); `gap_all_*` includes them.
2. **D4, which shape.** The brief does not say tall or wide. The parser reads the line on each shape separately (tall at G 8, wide at G 4).
   E31-2's "(>= 16.8 GB/s touched)" and "A78 cap >= 2,150" are printed (`gbs`, `cap4_s`) but not applied. Not built from E31-2's list: K1g G 16
   + PRFM, K1 on eight threads, "S2 beside b1s".
3. **Returned share** has two printed forms (`ret_rate`, ideal 1; `ret_skip`, ideal 1) next to `speedup_vs_b1s` against 1 / frac. The
   pre-registration should name one.
4. **D3** can be read in two places: b1s beside the row kernel on the cold image (r87g, synthetic GPU matrix) and `Pb` on the served file
   beside the GPU's real copy (l31, per subject). The lines are applied to both; pick one.
5. **E32-3:** "at 840 MHz" is printed (`gpu_mhz`) but not enforced. There are two kernels (zz1, zz4); the line is applied to each, so the
   pre-registration should say whether the better one counts. "Identity against S2" is error-only by construction (section 1c).
6. **D1 residency:** 0038's thresholds were left to the pre-registration; the parser prints the values and a 0.99 default marked as its own.

## 6. H1 (item 4)

Not started. FF needs a numerics change in 0037's lane (down split by hidden unit, SwiGLU on each engine's units, a partial-sum join), its own
identity checks, then 3 subjects x 2 settings x 40 chunks on each side at about 41 to 45 s per chunk at `-ub 1` (memo-31 Part A), about
6 to 8 laptop hours (*estimated*). **Nothing is running:** the host check script and the NDK build that I started have finished.
