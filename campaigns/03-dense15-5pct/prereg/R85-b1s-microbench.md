*Note 2026-12-22 (lead, written before any R84 device data was opened): the owner ran R84 on kit r50 (report
`vollie-c3probe-r50-2026-12-22T1808.json`, received while this file was uncommitted). So this file is not an R84 amendment: it is
**R85's pre-registration**, block D only, run with kit r51. In kit r51 the cells of blocks A, B and C run again before D; in R85 they
are descriptive reruns and score nothing (R84 is scored from the r50 report alone). Read "R84 amendment 3" below as "R85",
`prereg-R84-a3` as `prereg-R85`, and `R84-amendment-4.md` as `R85-amendment-1.md`. Statements below that kit r50 is "never run" or
"superseded" are wrong as of this note. Predictions, lines and cell definitions are unchanged and were written without R84 data.*

*Note 2026-12-22 (lead, from Tom's build record): the D-HOT unit is a position (2 warm-up + 11 timed reps, about 1.3 s or more,
`cell_s` printed); "D-HOT cells at least 1 s" in §1 means at least 1 s per position. The DDR line names the node it read; on the SD888
it may be a bandwidth vote, not the DDR clock.*

# R84 amendment 3: kit r51 (block D, a phone microbench of the b1s plain Q4_0 dot, model-free)

**Date:** 2026-12-22, before any R84 device data exists (`prereg-R84` at `faec45e`; amendment 2 adds block C and kit r50, never
run). **Author:** lead (clyde). **Owner (2026-12-22):** approved a pre-registered phone microbench of the b1s kernel inside the next
kit. Kit r51 = kit r50 + block D. Kit r50 is superseded and is never run; r51 carries everything r50 carries.

The commit that adds this file, with §6's hashes filled in by the lead from Tom's build record, is the one the owner tags
`prereg-R84-a3`. After that commit this file is not edited; changes go into `R84-amendment-4.md`.

- **Agent models** (full IDs):
  - lead (clyde): `claude-opus-5-5`. This file.
  - tom: `claude-opus-5-5`. b1s re-created and checked (`reports/memo-27-work/tom-b1s.md`, bench `tools/c3_b1s_bench.c`); block D
    and kit r51 (build record to come).
  - bonnie: `claude-fable-5-2`; ebony: `claude-fable-5-2`. No input to this amendment.
  - annie: `claude-sonnet-5-5`. Books.
  - The source draft memo-27 was written outside the team (`claude-mythos-5-2`, a cloud session); its code is not in the
    repository and is not used. Block D uses Tom's kernels only.
- **Sources of the bands:** memo-27 (§2, §4, §6), Tom's A78 counts and M4 timings (`tom-b1s.md` §2, §3), R80 (no-sub as a decode
  arm), R69 (cold q4x4 and read at the 1,555 cap), R72 (X1 placement). Labels as marked; nothing here is *device* except the cited
  past rows.

## 1. What changes

- **Block D** runs after blocks A, B and C, behind its own r16 cool-down gate (cap 180 s), only with its own knob set by the app
  (name in Tom's build record). It loads no model file. Kernels: `stock` (`ggml_vec_dot_q4_0_q8_0`, NEON + dotprod branch, the
  phone's path), `nosub` (patch 0017's dot and `ggml_vollie_q4_nosub_prep`) and `b1s` (`tom-b1s.md` §0, with the `asm` pin on the
  scale gather), all compiled into the kit by the kit's NDK clang, `-mcpu` as in Tom's build record. `b2` is not in block D.
- **Cells (fixed; field names as listed):**

| cell | what | fields |
|---|---|---|
| **D-ID** | Random and adversarial rows as `tools/c3_b1s_bench.c check` (widths 32 to 14,336 covering every nb mod 4; scale, nibble and activation modes of `tom-b1s.md` §1), at least 100,000 rows. Per row: `memcmp` of the float result of `nosub` and of `b1s` against `stock`. | `d_id_rows`, `d_id_mis_nosub`, `d_id_mis_b1s` |
| **D-HOT** | One thread pinned to cpu 4 (A78), then to cpu 7 (X1). An L2-resident matrix of 64 × 4096 Q4_0 (147 kB) against one q8_0 vector, repeated. Per cpu, six cells in the order stock, nosub, b1s, b1s, nosub, stock, after a warm-up. Per cell: ns per 32-weight block and the cpu's `scaling_cur_freq` sampled during the cell. | `d_hot_ns_blk`, cur freq per cell; cycles/block = ns/block × GHz |
| **D-COLD** | Four threads on cpus 4 to 7, a shared row counter as in ggml. A synthetic Q4_0 image of at least 512 MB in a file, `mmap`'d, every page touched once before the first timed cell; 11,008 × 4,096 matrices laid end to end through the image, cycled so no cell reads from cache. Eight cells in the order read, stock, nosub, b1s, b1s, nosub, stock, read. `read` = a pure NEON read of the same mapped bytes by the same four threads and counter. Per cell: GB/s of Q4_0 bytes read, per-second A78 and X1 caps (policy max) and cur freqs, DDR frequency if readable (else `null`). | `d_cold_gbs`, per-second caps, DDR freq or `null` |

  Exact repeat counts and cell lengths are Tom's (build record, cited in §6 before the tag), with these minimums: D-HOT cells at
  least 1 s each; D-COLD cells at least 3 full passes over the image each.
- **Placement.** R72 found a thread pinned to cpu 7 running elsewhere for whole cells. If the kit prints per-thread placement (last
  cpu, off-core samples, as R72's `thr`), the placement rules in §3 apply; if it does not, placement is unknown and every block D
  result carries that caveat.

## 2. What does not change; where block D sits

- Blocks A, B and C: cells, order, predictions, lines, caps and scoring as written in R84 and amendment 2. Block D adds no line to
  them and changes none. A block D fault (crash, hang, missing block) cannot void A, B or C: the report is saved after each block.
- **Placement in the run: last.** Block D runs after C, behind its own gate. Reason: A to C are the round's main cells and need the
  cool start R84 §1 asks for; D is CPU-only and short, but its four-thread cold cells heat the A78/X1 cluster and would shift the
  start state of any GPU block after it. Running D last means it cannot change A to C at all. Cost, stated now: D runs from the warm
  state that A to C leave (the A78 likely capped). That is the state memo-27 asks about (the state of decode after prefill), and every
  D ratio is taken inside one ABBA sequence of the same state, so the drift of the state cancels to first order. Caps are recorded,
  not voids.
- Memory (*estimated*): the image adds at least 512 MB of page cache plus one file on storage, deleted at the end of the block; no
  model is loaded, so the peak stays below R84's 1.5 GB.
- Time (*estimated*): D-ID under 30 s, D-HOT about 30 s, D-COLD 1 to 2 min including the image write; plus up to 3 min of gate.
  The R84 run grows by about 2 to 5 min.

## 3. Decision rules (scored as written)

### D-ID (bit identity on the phone)

- **Pass:** `d_id_rows` ≥ 100,000, `d_id_mis_nosub` = 0 and `d_id_mis_b1s` = 0.
- **b1s void as a bit-identical kernel:** `d_id_mis_b1s` > 0 with `d_id_mis_nosub` = 0. Block D's timings are reported, not scored;
  no runtime patch of b1s as a non-numerics change; Tom finds the difference in the kit's assembly. b1s can return only after a fix
  and a new identity check, or as a declared numerics change under the +5 % budget with the per-chunk PPL gates.
- **Harness fault:** `d_id_mis_nosub` > 0 (0017's dot is the shipped no-sub path, identical on the phone in R80's tokens). Block D
  is void.
- **D-ID void:** `d_id_rows` < 100,000 or the line missing. Timings are reported; no decision is taken on them until identity is
  shown on the phone.

### D-HOT (core cycles; scored on cpu 4, the A78)

- Scored quantity **h = b1s ÷ nosub cycles per block on cpu 4**, each arm the mean of its two cells.
- A hot cell is void if its cur-freq samples are not all equal (cycles undefined) or, when placement is printed, if the thread was
  off its pinned cpu in any sample. h is scored if each of the two arms keeps at least one valid cell on cpu 4.
- **Core gain confirmed:** h ≤ 0.85. **Between:** 0.85 < h ≤ 0.95. **Port model refuted at the core:** h > 0.95.
- D-HOT does not decide the patch on its own (D-COLD does); it says why D-COLD reads as it does (core or memory).
- cpu 7 (X1) cells, and stock on both cpus, are reported, not scored.

### D-COLD (four threads, cold, the decision)

- Scored quantity **c = b1s ÷ nosub GB/s on cpus 4 to 7**, each arm the mean of its two cells.
- Placement (only when printed): if a thread is off its pinned cpu in some `nosub` or `b1s` cells but not in the others, c is **void
  for placement**; if the placement is the same in all four, c is scored and the placement is reported.
- **Pass:** D-ID pass and c ≥ 1.08 (memo-27 §6's line: memo-27 claims +11 to +15 % at the cap).
- **Between:** D-ID pass and 1.03 ≤ c < 1.08. memo-27's prediction counts as missed; the lever is not closed, because a
  bit-identical +3 to +8 % costs no budget (R80 adopted no-sub at about +5 %).
- **Kill:** c < 1.03 (within the noise of an ABBA pair; nothing worth a runtime change), whatever D-ID shows.
- Also scored as a band (hit or miss), no decision on it: **u = b1s ÷ read** in the same sequence (read the mean of the two `read`
  cells). memo-27's 0.95 utilisation line is reported as met or not met, not scored as pass or kill: it is a diagnostic, not
  campaign 3's goal.

### Void (block D)

- Block D did not run or did not finish its D-COLD cells for reasons other than the kernels (app stopped by the owner, gate never
  passed, report missing the block): block D void. Earlier blocks stand.
- Power saving on or charger plugged during block D: block D void.
- APK hash differs from §6: the round is void.
- **Not voids:** caps and clocks (recorded), warm start state (stated above), DDR frequency unreadable (`null`).

## 4. Predictions (*estimated* or judgement; written before any data)

The port model (Tom, A78, NDK clang 19, *estimated*): stock 6.5, nosub 4.5, b1s 3.375 cycles per block; b1s ÷ nosub 0.75; front
end about 3.3 cycles per block, co-binding with b1s's floor. It is known to be optimistic: its nosub ÷ stock is 0.69 against 0.84 to
0.87 *device* (R80, decode op time, where memory also binds); its q4x4 3.25 against 3.47 *device* hot (×1.07). The M4 gave b1s ÷ nosub
0.92 to 0.93 (*host*, a wider core, weak proxy). Bands below shade the model toward the device by those amounts.

| # | quantity | centre | 80 % band | lines | P (judgement) |
|---|---|---|---|---|---|
| D1 | D-ID: `d_id_mis_b1s` and `d_id_mis_nosub` | 0 and 0 | — | pass at 0 / 0 | 0.93 |
| D2 | **h**, b1s ÷ nosub cycles, cpu 4 | **0.80** | 0.71 to 0.92 | ≤ 0.85 confirmed; > 0.95 refuted | confirmed 0.65, between 0.27, refuted 0.08 |
| D3 | cycles/block on cpu 4: stock / nosub / b1s (reported, band scored) | 7.0 / 4.9 / 3.9 | 6.3 to 8.2 / 4.4 to 5.9 / 3.4 to 4.8 | — | — |
| D4 | **c**, b1s ÷ nosub GB/s, cpus 4 to 7, cold | **1.09** | 1.02 to 1.18 | ≥ 1.08 pass; < 1.03 kill | pass 0.52, between 0.33, kill 0.15 |
| D5 | **u**, b1s ÷ read, same sequence | **0.90** | 0.80 to 1.02 | 0.95 reported (P(u ≥ 0.95) 0.3) | — |
| D6 | nosub ÷ stock GB/s, cold (reported, band scored) | 1.15 | 1.05 to 1.27 | — | — |
| D7 | `read` GB/s on 4 to 7 at the state of the run (reported, band scored) | 27 | 22 to 31 | — | — |

Reasons, in short:
- D2: the A78 has two vector pipes, so it gains more from fewer pipe-cycles than the M4 (0.93); but the model's +7 % miss on q4x4
  hot and the 3.3-cycle front end pull b1s up more than nosub (nosub has 16 instructions, 4.0 front-end cycles, below its 4.5 floor).
- D4: from R80 (1,555 cap, X1 + 3 A78), nosub delivered about 23 GB/s in decode ops against stock's 19.7, a 1.17 gain for a modelled
  1.44 compute gain. Carrying that transfer to b1s's modelled 1.33 gives about 1.13; b1s sits nearer the read ceiling than nosub did
  (soft knee), so the centre is shaded to 1.09. Upper room: R69's cold q4x4 (model 3.25 cycles) gave 28.56 GB/s on 4 to 7 at the cap,
  so a b1s that behaves like q4x4 could reach about 1.2.
- D5: R69 measured q4x4 ÷ read 1.045 on 3 A78 (*device*), so `read` is not a hard ceiling and the band runs above 1.0; the decode fit
  of memo-27 says 0.87 at the cap. Centre between the two.
- D7: R72 read 29.9 on 4 to 6 at 2,419 MHz; R69 X1 + 3 A78 below 3 A78 on q4x4; block D runs warm, probably capped.

## 5. What a result leads to (stated now)

- **D-COLD pass (with D-ID pass):** Tom writes a runtime patch: b1s on top of 0017, in the same call site and guard, off by default
  behind its own environment variable, the gather pin kept and the assembly re-checked. Gates on the host before any device use:
  `llama-perplexity` per-chunk values identical to stock at `-b 512`, `-ub 32` and `-ub 1` on Yi, Llama-2 and DeepSeek. Then a decode
  arm (nosub vs b1s, ABBA quads as R80) in a later device round, pre-registered on its own and run only with the owner's word (the
  device hold is unchanged). Priced into Z5's CPU term at the measured c (Bonnie).
- **Between:** the same patch, but behind P1 and P2 in Tom's queue; priced at the measured c; no device round for it alone (it rides
  along with the next decode round).
- **Kill:** b1s is closed as a speed lever on this phone's A78s at the state measured. b2 is not pursued (its extra over b1s is
  0.375 cycles in the same model). If D2 confirms the core gain while D4 kills, the cold mat-vec is memory-side at that state, and
  memo-27's utilisation route is re-priced with the measured `read` at the cap (D7) instead of R72's 2,419 MHz figure.
- **b1s void as bit-identical (D-ID):** as §3; no patch until fixed.
- Whatever the outcome, `read` at the run's cap and the stock/nosub/b1s points (D6, D7) are kept as the first measurement of the
  read-rate denominator at a capped state (memo-27 §5).
- No R84 number is a token rate. P(12 on all three in a claim round) is unchanged by block D (judgement): b1s acts on the CPU share
  of Z5's mat-vec only.

## 6. Build under test (filled by the lead from Tom's build record before the commit the owner tags)

| file | sha256 |
|---|---|
| `vollie-c3-probe-r51.apk` (versionCode 51, built without the results upload token: the owner sends the report by hand) | `28db682e63e3fe56e157ea5854ca368fa76a9a633757b3e0c1794f579fe64020` |
| `BUILD-r51.txt` / `SHA256SUMS` | `dc53280a44eab7da5a9ee8a45fe0f3f103c6ed812f8e85765bd86313dc7c5fd7` / `ad85698168b833576934edbc4ee1e7a8c6c530580a947a463ed9e91a94dd1464` |
| block D source patch `patches/llama.cpp-c3/0033-r84d-b1s.patch` | `2ea149dfe014b62d769257af429c5773376b1e8ef220a3e8b235256c36dc0625` |
| app patch `patches/app-c3/0021-kit-r51.patch` | `9644ea344fb0227e5fac520fe62123ecf52c84e04d7dc8826be89203bbeab416` |
| `tools/c3_b1s_bench.c` (the kernels block D copies) | `2fdb48e42d480fc83c7ea5cfc1c0617e9f965cfc15492b6420469002c24c6d41` |
| `tools/c3_probe_parse.py` (r51 block D report; scores nothing) | `9839d870cc3e4f4652589ca5492f0c7312f40a59531bb4119d5b659499c40eeb` |

**Host gates before upload (Tom, *host*; a failed gate stops the upload and goes into an amendment):** A/B/C deterministic lines
identical to the r50 build, knobs set or unset; block D's kernels pass `check` on the host on at least 100,000 rows; the kit's
compiled b1s loop (NDK `-S`) shows no SCVTF and the LDRH ×4 / ORR ×3 / FMOV gather (no lane loads); the minimum cell lengths of §1
are met.

## 7. The run, for the owner (replaces amendment 2 §6 steps 1, 2, 4; the rest unchanged)

1. Create tag `prereg-R84-a3` on the commit that adds this file with §6 filled (the lead gives its hash). The lead uploads kit r51 to
   `HoeioUser/vollie-kits` as `r51/` after the push.
2. Download `r51/vollie-c3-probe-r51.apk`; `shasum -a 256` must print the value in §6. Install over r50, r48 or r47 without
   uninstalling.
3. Phone state as R84 §8 step 3.
4. Research kit page: the r51 entry (R84: strip v2, attribution, F under the cap, Q6_K head, b1s microbench). About 10 to 24 min in
   all (*estimated*). Do not use the phone, but watch the screen.
5. UI safety and upload as amendment 2 §6 steps 5 and 6 (file `vollie-c3probe-r51-<time>.json`).
