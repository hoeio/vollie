# Moving GPU share (0044) for R92 (Tom, 2026-12-27)

Pre-registration: [prereg/R92-share-and-kv.md](../../prereg/R92-share-and-kv.md), section 2, changes 1, 2 and 4. Section 3 is not touched.
Nothing here is committed; no kit was built. Numbers are *host* (Apple laptop, function only) or *estimated*, unless marked *device* (R90).
The kernel probe and the app are not part of this.

## 1. What is built

| file | what |
|---|---|
| `patches/llama.cpp-c3/0044-lane-moving-share.patch` | `ggml/src/ggml-cpu/vollie-lane.h` only. 452 lines, sha256 `ec943b3731c192ffe2238ee79df5cc8984d03f5dc249900d5f8cb8780c62b280` |
| `lab/llama.cpp-c3r92` | the tree: `lab/llama.cpp-c3r90` + 0044 + 0045 (as the kit) |
| `r92-work/tom_share_sim.py`, `tom_share_sim-out.txt` | simulation of the control rule |
| `lab/c3/r92/` (git-ignored) | check scripts `tiny.sh`, `tiny-all.sh`, `queue.sh`, `armswitch4.cpp`; logs in `t/` |

**Series:** the r57 series, then 0044 and 0045, was applied to a clean export of `620d2225c`; all 27 touched files equal the tree (step 1 of
`tools/c2_build_kit.sh`, done by hand). `ggml-cpu.c` and the OpenCL sources are unchanged from 0043.

## 2. Knobs

| variable | default | read | what |
|---|---|---|---|
| `VOLLIE_C3_LANE_BAND` | 0 | with `_SPLIT`, when the weight table is built | lower limit = upper share minus this. The kit sets 0.10 in F and G |
| `VOLLIE_C3_LANE_ADAPT` | 0 | every graph start | 1 = the shares move (arm G). Needs BAND > 0 to have an effect |
| `VOLLIE_C3_LANE_ADAPT_MAX` | 4 | once | most rows moved per kind and token, in units of 64 rows |
| `VOLLIE_C3_LANE_ADAPT_DEAD` | 75 | once | dead zone, in percent of the lateness that one step moves |

Test hooks in `VOLLIE_C3_LANE_TEST` (host only): `share:<seed>` (with ADAPT=1, a fixed schedule in place of the control: other steps at every
decode graph, limits included, the same in the GPU and the emulation arm); `noprof:1` / `noprof:2` (the event profile is not ready at the
join / never). `canary` now also checks that a shortened product does not write past its rows.

## 3. What changed

- **Fewer rows of the same copy.** `kernel_gemv_noshuffle_q4_0_f32` uses its `M` as the row stride (`LINE_STRIDE_A`, `BLOCK_STRIDE_A`) and as a
  bound (clamp of the row index, `if (row < M)` at the write). The number of rows computed comes from the global size alone. So `M` stays the
  copy's and only the global size shrinks. The flag kernel's `M` is used only by a test hook; it gets the shortened count.
- **All host paths use the shortened rows:** the CPU's row ranges of every member, the copy out of shared memory at the join, the
  emulation, the sampled check, the relaunch after a miss and products queued again after a discard.
- **When.** The steps are set at the end of the lane's graph start, after all copies are built and before anything is queued. Batches and the
  first decode graph after a batch or a new run tag use the whole copy.
- **Band.** The band's rows are CPU ranges in the residency lines, the export file and the drop. Size, from the tensors:
  312.0 / 349.8 / 327.9 MB (Yi / Llama-2 / DeepSeek); the CPU's ranges grow to 2,379.5 / 2,458.8 / 2,818.9 MB.
- **Control,** per kind. Each product that did not miss gives one sample: its lateness (GPU last: +, CPU last: -) divided by what one step
  moves, clamped to the largest move. The mean of the last token is rounded to steps. Below the dead zone nothing moves.
- **Counter for the CPU's lateness.** When the profile is not ready at the join, the two events are kept and read once at the next graph's
  start, without waiting (at most two calls per product). This runs in F and G alike, also with ADAPT=0.
  If a profile is still not ready then: when more than three quarters of a kind's samples are such unread ones, the share goes up one step.

- **The shortened kernel is checked at load (added by the lead after the first version).** After the full identity run of a copy, its rows are
  filled with a canary and the kernel runs once more at the lower limit: the first rows must equal the stored reference bit for bit, and
  nothing may be written after them. A difference is code 5: GPU off for the process, rows emulated. It runs at the first build, at
  every rebuild and for late copies, only when BAND leaves a product at least one step. New line: `vollie lane: shortened runs at the lower
  share limit: <n> rows verified`. Cost: one more copy, product and flag per copy. Only the lower limit is run, not the steps in between.

## 4. Where the code contradicts the design (please check)

1. **The step is 128 rows, not 64.** One work-group of the kernel computes 128 rows. Taking 64 rows from a full group leaves the GPU's time
   unchanged and only adds work for the CPU. The shortened count is therefore always a multiple of 128 (the uncut copy may be an odd multiple
   of 64: Yi's 1,856 goes to 1,792 first, then in steps of 128). "At most 4 steps of 64" is two steps of 128.
2. **A band per weight does not fit a cut from the end.** `gate+up` would lose all its rows from `up`, far below `up`'s own lower limit, onto
   pages that had been dropped. The band has the same size but lies at the end of the product: in the last member first. It is computed
   per product and stored per weight, and the cut can never go past it.
3. **"The time of 64 rows" is not the right divisor.** Moving rows shortens the GPU's part and lengthens the CPU's, so the lateness changes
   by the sum. With the GPU's time alone the control would move about twice too far. The divisor is GPU time per row plus CPU time per
   row, both measured on the same product.
4. **"CPU last on most products" means more than three quarters** when no magnitude can be read. With one half, the simulation swung by
   up to 3 steps, because the readable samples are then only those where the GPU was last.

## 5. New fields

Appended to `vollie lane kinds` after `gpu_mhz_src` (all older fields and their order are kept): `adapt`, then for each of `qkv out gu down`
`k_share_mean`, `k_share_last` (GPU rows run divided by all rows of the kind, over the run's decode graphs; -1 without one) and `k_moves`
(changes between two decode graphs), then `late_read` and `late_unread` (profiles read / not readable at the next graph's start).
The reported share is the real one, after rounding: Yi's 0.46 reads 0.4375 / 0.4531 / 0.4593 / 0.4531.
One new line, only with a band: `vollie lane: band=0.100: 114688 rows (312.0 MB) of the GPU's share keep their served pages for the CPU; adapt_max=4 adapt_dead=75`.

## 6. Simulation (*estimated*)

`tom_share_sim.py` runs the control rule on R90's projections and lateness, with noise and 1 % stalls of 4 ms. "ms per token" is the sum of
the later engine's time over the four products of every layer.

| | 443 MHz, fixed > moving | saved | 840 MHz |
|---|---|---|---|
| Yi | 119.8 > 110.1 ms | 9.7 | no loss |
| Llama-2 | 140.1 > 129.6 ms | 10.6 | no loss |
| DeepSeek | 126.9 > 120.3 ms | 6.7 | no loss |

- **Settling:** `out` and `down` are settled two tokens after the start, `gate+up` within four. A clock flip in the middle of a run
  takes one to four tokens in either direction (five if the profiles cannot be read).
- **Swing after settling:** at most one step, with and without readable profiles (six noise seeds).
- **The lower limit binds:** at 443 MHz `out` ends at the limit on all three, `down` on Yi and Llama-2. A wider band might give more there.

## 7. Host checks

Three subjects (`yi15-6b`, `llama2-7b`, `deepseek7b` Q4_0, shares 0.46 / 0.48 / 0.45), wikitext-2, `-c 512 --no-repack`; plus the tiny model (2 layers).
All results are from the final code (0044 as in section 1, with 0045 in the tree), except the pre-screen, which ran before the load check
was added (that check changes no arithmetic). GPU runs use the Mac's GPU with `KOPT=nm` and `noflight`, as for 0043. "equal" = per-chunk perplexity or the hash of all logits is the same.

| # | check | result |
|---|---|---|
| a | lane off, 2 chunks at `-b 512`, `-ub 32`, `-ub 1`, three subjects, against 0043's values | **pass**, 9 of 9 equal, no lane line in the logs |
| b | BAND=0 ADAPT=0 against a fresh build of 0043 (31-token batch + 24 tokens, logits hash) | **pass**, three subjects; tiny `-ub 1` equal |
| c | BAND=0.10 ADAPT=0 against 0043, same run | **pass**, three subjects; tiny equal |
| d | lane on, BAND=0.10 ADAPT=1, `-b 512`, 2 chunks, against 0043's GPU values | **pass**, three subjects equal (batches keep the upper share) |
| e | fixed schedule (`share:1`), `-ub 1`, 2 chunks, GPU arm against emulation arm | **pass**, three subjects equal; table below |
| f | T F G G F T, then emulation and launched joins with the schedule, in one process | **pass**: T, F and G each repeat bit for bit; G = emulation = launched. T and F equal 0043's hashes |
| g | the same with the first and third product of every layer missed on purpose (`missk:5`, `canary`) | **pass**, three subjects: G = emulation, no skipped or shortened product wrote outside its rows |
| h | the real control, every product checked against the emulation (T F G G F T, launched joins) | **pass**: 0 mismatches in 45,120 products; T and F still repeat. The two G runs differ from each other, as expected |
| i | tiny: schedules 1 and 2, launched joins, `missk:1/6/8`, `miss:30/100`, `lastlook` | **pass**, all equal to the emulation with the same schedule |
| j | tiny: `err`, `dead`, `captrip` (flag; `err`, `dead` launched) during the schedule | **pass**: GPU off, `void=fault`, rest emulated, equal |
| k | tiny: `wrongflag:5` with CHECK=1, `bwrong` | **pass**: 155 and 5 of 5 caught, `void=check` |
| l | tiny: `nodev`, `clcfail`; `-b 128`, `-b 33`, `bfail:7` | **pass**: stock values; batches equal to the emulation |
| m | tiny: `noprof:1`, `noprof:2` with CHECK=1 | **pass**: 366 profiles read late, 514 unread; 0 mismatches |
| n | series check; NDK arm64 build of the merged tree with `android/build_cpu.sh` | **pass**, no warning in the lane code or `r92p` |
| o | shortened run at load, three subjects, first build and rebuild (128 / 128 / 120 copies) | **pass**: 405,504 / 512,000 / 441,600 rows each time, 0 differ |
| p | the same check with errors put in (temporary, removed): one work-group too many; one bit of one row wrong | **caught**, tiny: 128 and 1 differ, code 5, GPU off, output = emulation |
| q | one bit wrong only at a rebuild (Yi, `G T G H`) | **caught**: late copies, code 5, GPU off, G = emulation |
| r | probe block `r92p` compiled from the merged tree, short cells | **pass**: 136 of 136 cells valid; knob unset returns -1 |

Check e in numbers (2 chunks each):

| subject | emulation | GPU | GPU products | misses | checked | differ | moves qkv / out / gu / down |
|---|---|---|---|---|---|---|---|
| Yi | 4.9839 / 6.9152 | 4.9839 / 6.9152 | 130,302 | 110,954 | 8,143 | 0 | 837 / 786 / 983 / 780 |
| Llama-2 | 5.7887 / 6.3449 | 5.7887 / 6.3449 | 130,302 | 109,135 | 8,143 | 0 | 930 / 786 / 966 / 780 |
| DeepSeek | 5.1290 / 6.9665 | 5.1290 / 6.9665 | 122,094 | 85,620 | 7,630 | 0 | 930 / 786 / 966 / 780 |

The misses are this laptop's timing: in this session almost every small product missed, in 0043 as well (tiny model: 3,587 of 3,598 with 0043,
3,589 with 0044). Before the load check was added the same runs had 33,015 / 34,451 / 31,416 misses. Values were equal both times.

**Pre-screen of section 2** (40 chunks, `-b 512`, emulation with the split at the lower limits; stop line 1.01). Stock is the 40-chunk log
of the 0043 checks (same files and command, lane off); check a shows that 0044 does not change it.

| subject | split | stock | emulation | ratio | result |
|---|---|---|---|---|---|
| Yi | 0.36 | 7.6862 | 7.6837 | 0.99967 | below 1.01 |
| Llama-2 | 0.38 | 7.4054 | 7.4046 | 0.99989 | below 1.01 |
| DeepSeek | 0.35 | 8.2228 | 8.2199 | 0.99965 | below 1.01 |

## 8. Not checked

- Speed, the control on the phone's real lateness, the settled shares, heat and residency.
- Whether the Adreno's profile is readable at the next graph's start (`late_read` / `late_unread` will tell). The fallback was run
  only through the hook.
- The Adreno running the kernel with a global size smaller than its `M`. The phone checks it at load (section 3), at the lower limit; the
  steps between are covered by the sampled check only (one product in 4,096).
- The screen's rows are not exactly the lower limit's rows on the phone: the emulation takes the lower share from every member, the lane
  takes the cut from the last member. The number of rows is the same up to rounding.
- The page drop on Linux (`madvise`) and the full wikitext-2 gate.
