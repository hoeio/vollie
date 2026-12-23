# memo-28 work: Tom, R86 part 1 probe (patch 0036, blocks r86k / r86z / r86p / r86j)

2026-12-23. Code and host checks only. No kit, APK, phone run, upload, tag or commit. Every number below is *host* (Apple M4 Pro,
function only, not speed) or *estimated*. None of them is a phone measurement.

## 1. What was built

- **`patches/llama.cpp-c3/0036-r86-lane-parts.patch`** sits on **0033**, which is kit r51's tree. It does not sit on 0034. So pers3 / F
  are absent, and no r86 block runs a persistent kernel.
  - It changes only `src/llama-vollie-probe.cpp`: 1,192 lines are added, and the `known` list line is changed.
  - It applies with `git apply --check` on the r51 tree. The r51 series plus 0036 reproduces the lab tree's file byte for byte.
  - Lab tree: `lab/llama.cpp-c3r86p`, git-ignored. The base built for comparison is `lab/llama.cpp-c3r86q`, which is the same tree with
    r51's unpatched probe.
- **Knob: `VOLLIE_C3_R86=1`**, exactly "1", together with `VOLLIE_PROBE`. When it is unset, every r86 block returns -1.
- **Host-check hook: `VOLLIE_C3_R86_TEST`.** The app never sets it. Its forms, separated by commas:
  - `pinfail:<cpu>:<n>` refuses the first n holds of that cpu, with EINVAL.
  - `jmiss:<pct>` writes the input of pct % of the chained joins only after the copy kernel has run.
  - `kbad:s2|m|k1zm` puts the broken form in place of that kernel.

  The hook's value is printed as `test=` on the setup lines.
- **T45 pin hold (`pin_hold`).**
  1. It tries `sched_setaffinity` on the single cpu, then checks `sched_getcpu`.
  2. If that is refused, it records errno, the read-back mask (`aff_now`) and `core_ctl/global_state`'s isolated cpus. It then works on
     the class mask {4..7} and retries every 1 ms, for up to 300 ms.
  3. The result field is `ok`, `late:<ms>:e<errno>:<mask>:iso=`, `fail:e<errno>:<mask>:iso=`, or `na` where there is no Linux affinity.

  Placement is checked at the start and end of every pass. A refused or lost pin gives `void=placement`, and the cell is retried once.
  The Z cold first pass cannot be repeated, so it gets `void=placement` without a retry.
- **Block K (`r86 k ...`).**
  - S2 and M are T44's kernels verbatim: S2 sha `2588916485852f16…` and M `bac4f6b3b9f93103…`, both printed on `r86 k src`. The probe also
    builds S2's two attribution forms, `s2load` (texel loads only) and `s2arith` (synthetic texel, arithmetic only).
  - Identity: S2 is checked against strip v2, and M against the row kernel on x with the dropped columns zeroed. Each has a broken
    control built with `-DT44_BROKEN`. The check runs at keep 1.0 and 0.6, on both shapes, for seeds 1–3.
  - Timing cells: row (dense), r83m, s2, m, s2load and s2arith. They run at keep 0.6 on 11008×4096 and 4096×11008, seeds 1–3, with pass 2
    in reversed order.
  - `r86 k kinfo` gives each kernel's `wg_max`, `private_b`, `local_b` and the sub-group query. A kernel with `wg_max` below 256 is void.
  - `r86 k sg` gives S2's sub-group size from the query, else from an in-kernel probe with S2's attribute. If it is not 64, S2 and its
    forms print `void=subgroup`.
  - Every dispatch keeps 0029/0030's cap (`VOLLIE_C3_GPU_CAP_MS`, 16 ms) and pre-flight. A tripped cap prints `void=cap`, never a
    number. The other void values are `hang`, `err`, `identity` and `absent`.
- **Block Z (`r86 z ...`).**
  - Z-ID is T43's check loop (192 configurations, the magic convert and both controls) on cpu 4.
  - Then a 558 MB file-backed image is written (fsync, DONTNEED) and read cold first.
  - The ABBA cells are read / k1 / k1zm / b1s / b1s / k1zm / k1 / read, on cpus 4–7, at keep 0.6. Each has a 1 s warm-up, then at least
    3 s and at least 3 passes. `id_vs_k1` memcmps k1zm's outputs against K1's.
  - K1 and k1zm read the strip layout. b1s and read use the row layout of the same bytes, which carries realistic fp16 scales in both
    layouts.
- **Block P (`r86 p cell`).** The cells are row beside k1, row beside k1zm, and s2 beside k1zm.
  - The GPU feeder runs on cpus 0–3, keeps two batches in flight, and checks the cap on every event.
  - Four CPU workers on cpus 4–7 run over a 1 GB anonymous strip arena.
  - Each cell has a 1 s warm-up and 10 s measured.
- **Block J (`r86 j ...`).**
  - Each chained join is enqueued as `[pad] copy gemv`. The small copy kernel reads the sequence number from shared memory, then copies the
    input. The gemv stays upstream's.
  - A wrong sequence number counts as a miss and is relaunched. A miss costs time, never correctness.
  - Cells run in the order launched, 0, 30, 60, 100 µs, launched, with 600 joins each.
  - Every output is memcmp'd against a relaunch reference. The fields are `wrong`, `wrong_hit`, `stale` and `seen_disagree`.
  - Join time is gemv n END to the final gemv n+1 START. `after_pad` is copy START minus pad END.

## 2. Field names (lines the parser reads)

- **K:**
  - `r86 k kinfo kern built wg_max private_b local_b sg_query sg_count`
  - `r86 k sg … s2_sg void`
  - `r86 k id m k seed keep kept s2_vs_strip2 s2bad_vs_strip2 ok_s2 m_vs_row_x0 mbad_vs_row_x0 ok_m`
  - `r86 k cell m k seed pass kern keep kept touched_mb dev_us_p50 dev_us_mean wall_us gbs pf_us proj_us batch max_us trip hang err id_ok void`
    plus clocks
  - `r86 k sum`
- **Z:**
  - `r86 z id … mis_k1zm_k1 mis_k1_stock mis_bad1 mis_bad2 e128_k1 e128_k1zm magic_mis ok void`
  - `r86 z cold image`
  - `r86 z cold first … pins void`
  - `r86 z cold pos kern attempt gbs passes bytes_per_pass cap4_s cap7_s cur4_s cur7_s ddr_cur_freq majflt pins d_thr off_passes id_vs_k1 void`
- **P:** `r86 p cell gpu cpu attempt secs gpu_launches gpu_gbs gpu_dev_gbs gpu_busy cpu_gbs cpu_gbs_thr pins off_calls batch max_us trip hang err void`
- **J:**
  - `r86 j pad cal`
  - `r86 j cell form margin_us pad_iter attempt joins checked misses miss_pct injected wrong wrong_hit stale seen_disagree join_us_p50 join_us_p90 hit_join_us_p50 after_pad_us_p50 after_pad_us_p90 pad_us_p50 max_us wall_s cpu_gbs pins off_calls trip hang err void`
- **Parser.** `tools/c3_probe_parse.py` adds `r86report`. It prints data only and scores nothing.
  - K: kg = (median `dev_us_p50` ÷ the dense row's) ÷ keep, per shape. The kernel's kg is the median of the two shapes. The report also
    shows the better of S2 and M, and the attribution ratios.
  - Z: k1zm ÷ K1 from the valid ABBA cells.
  - P: row beside K1.
  - J: per margin, the misses, after_pad, join ÷ the launched join, and "late write seen".
  - An attempt=1 line replaces the attempt=0 line before it.

## 3. Host checks (lines fixed in the brief; all *host*)

| check | result |
|---|---|
| (a) knob unset: old blocks' deterministic lines = r51 build | **pass**. Blocks hdr, r46a, r46a with `VOLLIE_C3_R46_V2=1`, r84c and r84d were run on the new and the base build. Every field that differs is a timing, a clock sample, a time-bounded count (passes, launches, n=) or the library path. Every identity, mismatch, sha256, kept, ok and err field is equal. The same holds with `VOLLIE_C3_R86=1`. |
| (b) K and Z identity through the new path; broken kernel caught | **pass**. S2 vs strip2: 0 differing elements in 12 of 12 configurations. M vs row_x0: 0 in 12 of 12. The `s2bad` control differs by 3,768 to 10,165 elements; `mbad` differs at keep 0.6 (it cannot differ at 1.0). Z-ID has 0 mismatches over 608,256 rows; the bad1 / bad2 controls give 202,903 / 421,151. `kbad:s2` makes every s2 / s2load / s2arith cell `void=identity` with `id_ok_s2=0`. `kbad:m` makes the m cells `void=identity`. `kbad:k1zm` gives Z-ID ok=0, and both k1zm cells `id_vs_k1=0 void=identity`. |
| (c) T-J1: output identical at 0, 10 and 100 % injected misses | **pass**. `wrong=0 wrong_hit=0 stale=0 seen_disagree=0` in every cell at all three rates. 10 % injected 60 joins, in chain cells only. |
| (d) injected pin refusal gives `void=placement` and one retry | **pass** in Z, P and J. The refused cell prints `pins=…:fail:e22:na:iso=e2 … void=placement`; the retry (attempt 1) gives `void=0`. The Z cold first pass prints `void=placement`, without a retry. |
| (e) Android arm64, kit NDK and flags; k1zm instruction counts = T43 | **pass**. Built with NDK r28.2 and `android/build_cpu.sh`'s configuration (target `llama`); `libllama.so` links. The probe is compiled with `-O3 -march=armv8.2-a+dotprod+fp16`. Under `tools/c3_a78_pipes.py`, z86::k1zm gives col V0=0 V1=4 any=20 ls=7 n=33, and blk V1=8 any=40 ls=12 n=81. These equal `lab/c3/bench/fn-kit-k1zm.s` (T43) exactly; p1_k1 also equals T43's. |
| parser self-test | **pass**. All earlier self-tests pass, and `selftest r86 ok` covers pass, sg32, retry and late variants. A report without r86 blocks prints as before. |

**What the host showed but cannot judge.**
- J on Apple: about 99 % misses and a negative `after_pad`. Apple's mapped host memory and its profiling timestamps make that a host
  artefact. All the same, every hit there was correct.
- Host K kg (S2 8.2, M 2.26), Z k1zm ÷ K1 1.23 and the P GB/s values are Apple numbers and mean nothing for the phone.

## 4. Estimated phone time per block (*estimated*)

| block | time |
|---|---|
| K | about 1 to 1.5 min (kernel builds, 72 cells × 220 dispatches) |
| Z | about 1 to 1.5 min (write 558 MB, Z-ID, 8 cells × 4 s, retries) |
| P | about 0.8 min |
| J | about 0.4 min |

Total: about 4 min plus the gates.

## 5. Open points for the pre-registration

1. **J form.** It is `[pad] copy gemv`: the queued kernel that checks the sequence number is a small copy kernel, not the gemv itself.
   The host's late write is triggered by polling the gemv event's status. The lead thread is on cpu 4, and three K1 workers run on 5–7
   ("four CPU threads working").
2. **K attribution cells are my definition.** `s2load` XOR-folds the texels, and `s2arith` uses a synthetic texel. The draft should name
   them.
3. **K uses device (profiling) time, with row at keep 1.0 dense.** The draft's kg should say "device time".
4. **S2 sub-group rule.** It uses the kernel query, else the in-kernel value.
5. **P "K1 ≥ 16"** is `cpu_gbs`: touched bytes over all four threads, on a 1 GB anonymous arena, not the file image.
6. **Z-ID** uses CALLS=1 and skips T43's 4.03e9-pair scale sweep. K1 and k1zm run in 8-tile chunks.
7. **Kit.** The kit needs a new app patch with only an R86 button (owner rule, 2026-12-23). The b1s part-2 decode is not in this probe.

## 6. Not checked

- Any speed.
- Adreno sub-groups and `private_b`.
- Real pin refusals by core_ctl. Only the injected refusals were tested; on macOS pins are `na`.
- Fine-grain SVM (the host used the hostptr path).
- The full APK.
- Thermal behaviour over 4 minutes.

## Files (sha256)

- `patches/llama.cpp-c3/0036-r86-lane-parts.patch` `7094e0589ef9ab990d1b5034de90b9940d748932af1a16ef14341381aa01dd5d`
- `tools/c3_probe_parse.py` `ded2b328cd134744ff7b9caacbc87763241e5448dc27e5f55209f07a282989dd`
