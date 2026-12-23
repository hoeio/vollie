# R86: the parts a 12 tok/s lane needs, and b1s in real decode

**Status: pre-registered 2026-12-24.** The b1s gates passed (`reports/memo-27-work/tom-b1s-runtime.md`), so kit r52 is final with the hashes in
section 6. Lines and predictions were written on 2026-12-23, before the code existed, and have not moved. No R86 device data exists.
The commit that gives this file its present name is the one the owner tags `prereg-R86`.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-5` (code, kit); bonnie, ebony `claude-fable-5-2` (memo-28); annie `claude-sonnet-5-5`.
- **Sources:** memo-28 and its lanes; T43, T44; R80, R84, R85. Bands are *estimated* or judgement.
- **Owner:** keeps the goal at 12 (2026-12-23).

## 1. One button, two parts

**Part 1, probe, model-free, from the cool start (about 10 min).** Report saved after every block. No persistent kernel (F, patch 0034) in this kit.

| block | cells | why |
|---|---|---|
| **K** GPU column kernels | identity of S2 and M on the phone first; then row, `r83m`, S2, M and two attribution cells on S2 (load only, arithmetic only), keep 0.6, shapes 11008 x 4096 and 4096 x 11008, ABBA against row | decides whether the GPU can skip columns |
| **Z** CPU strips | identity k1zm against K1; then K1, k1zm, dense b1s and pure read, four threads on cpus 4 to 7, cold image as R85's D-COLD, keep 0.6, ABBA | K1's 16.6 GB/s is the CPU's weak link |
| **P** pair | GPU row beside CPU K1; GPU row beside k1zm; GPU S2 beside k1zm; both sides busy for the whole cell | shared bus |
| **J** joins | launched join (reference); padded chain [gemv][pad][gemv] with the input written after the first kernel ends; margins 0, 30, 60, 100 us; at least 500 joins per cell; CPU threads working | cheap joins without F |

Pins are held and verified in every CPU cell (T45): a refused or lost pin makes the cell print `void=placement`, and the cell is retried once.

**Part 2, decode (about 65 min).** After a cool-down gate: R80's list with arms **nosub** (`VOLLIE_Q4_NOSUB=1`) and **b1s** (patch 0035's knob on top), Yi, Llama-2, DeepSeek, 2 warm-ups and three ABBA quads each, per-token profile
with an arm marker and the A78 and X1 clocks. Frozen files, no numerics change.

## 2. Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **K** | kg = (t ÷ t_row) ÷ keep at 0.6, median of the two shapes; the better of S2 and M | ≤ 1.30 | > 1.67: GPU column sparsity is closed |
| **Z** | k1zm ÷ K1, touched GB/s | ≥ 1.25 | < 1.05 |
| **P** | row beside K1 | K1 ≥ 16 and GPU ≥ 24 GB/s | K1 < 11.7 |
| **J** | padded chain | misses ≤ 1 % at a margin ≤ 60 us and start after the pad ≤ 5 us | misses > 5 % at 100 us, or the queued kernel does not see the late write |
| **D** | b1s ÷ nosub decode time, median of quad ratios | ≤ 0.93 on each subject | > 0.97 on two |

Between the lines: reported, the part stays open. b1s goes on choice A's build list if D ≤ 0.97 on at least two subjects **and** tokens are equal on all three; it costs no budget.
Clock-matched op ratios are reported beside D (R80's clock-mix lesson) and do not change its verdict.

**Void.** Any identity mismatch voids that kernel's timings. S2 is void if its sub-group size is not exactly 64. A GPU cell whose cap stopped it early is void. K needs both shapes. Power saving on, charger in, or a wrong APK hash: round void.
A part 1 fault does not void part 2, and the reverse. Fewer than 2 complete quads: that subject is "not measured". Heat and clocks are recorded, not voids.

## 3. Predictions (P = lead's judgement)

| # | quantity | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|---|
| K1 | kg of S2 | 1.5 (1.1 to 2.4) | 0.28 | 0.40 |
| K2 | kg of M | 1.65 (1.4 to 2.1) | 0.05 | 0.45 |
| Z | k1zm ÷ K1 | 1.28 (1.05 to 1.55) | 0.55 | 0.10 |
| P | K1 and GPU row together | 15.5 and 25 GB/s (12.5 to 17.5; 21 to 29) | 0.35 | 0.07 |
| J | misses at 60 us | 2 % (0.2 to 15 %) | 0.40 | 0.25 |
| D | time ratio, median subject | 0.92 (0.87 to 0.97) | 0.40 | 0.08 |
| T | b1s tokens equal nosub's | yes on all three | 0.96 | |

## 4. What each outcome leads to

- **K, Z and J all pass:** build the lane runtime (S2 on the GPU, k1zm on the CPU, padded chain); re-price first with the measured numbers. Even then DeepSeek is the binding subject (memo-28 section 3).
- **K kills:** the GPU stays on dense rows. That lane was priced at most 12.36 / 10.60 / 10.34 (68 us chain, *estimated*), so 12 then needs a new idea, not this lane, and the lead says so.
- **J kills:** F or launched joins only; the lane stays near 10 on Yi and 9 to 10 on the others (*estimated*).
- **Z kills:** K1 stays; prices fall back to 16.6 GB/s.
- No R86 number is a goal claim.

## 5. The run, for the owner

1. Create the tag `prereg-R86` on the commit the lead names (the one that gave this file its present name).
2. Download `r52/vollie-c3-probe-r52.apk` from `HoeioUser/vollie-kits`; `shasum -a 256` must print the value in section 6. Install it over r51 without uninstalling; the models stay.
3. Restart the phone. Charger out, power saving off, other apps closed. Leave it alone for 60 minutes with the screen off.
4. Open the kit page, choose the session label (deep-sleeping list on or off) and check that the three models are listed.
5. Press **Run R86** once and do not touch the phone. Part 1 takes about 5 to 15 min, then a cool-down gate of at most 10 min, then part 2, about 65 min.
6. Both parts are saved to Downloads when they end. If something stopped, press **Save R86 results (kit r52) to Downloads**, then **Run R86** again; a finished part 1 is not repeated.
7. Send every `vollie-c3probe-r52-*.json` and `vollie-research-r52-*.json`, void or cut ones too.

## 6. Build under test

Tom's build record: `reports/memo-28-work/tom-kit-r52.md` section 5 (built 2026-12-24, 01:33 to 02:15). The lead checked the APK, the two libraries, the button labels and the absence of 0037 on the finished file.

| file | sha256 |
|---|---|
| `vollie-c3-probe-r52.apk` (1.52.0+52, 16,930,390 B) | `90ee99664b42d80ec73ffbf894b5f0b9d12351e46e7aa20eafca292a21925803` |
| `BUILD-r52.txt` | `7110f865e3c1b60db2a3870e9b156a8777e3f4fc16163bb7c4397762a08f45fb` |
| `libllama.so` | `448054f1884440e04a6d9a73c896e7516a25516efd6e5e39083d07eb20b6410f` |
| `libggml-cpu-android_armv8.2_2.so` | `e8271f67937c4e81559937027b4a0c3632c0dac788acee6f61d2abe0769c429f` |
| patch 0035 (b1s) | `9dbce4abe66a77ad3ab35aecca00f487b358d16d69e1c716149ff5ee7677b2cd` |
| patch 0036 (r86 probe) | `7094e0589ef9ab990d1b5034de90b9940d748932af1a16ef14341381aa01dd5d` |
| app patch 0022 | `8f5a30ae1abc3e749868de8ed05c697e243d261331c7ad5cd6bd26e9020c27c2` |

`BUILD-r52.txt` still says "provisional until the b1s gates pass"; they passed on 2026-12-24 (`reports/memo-27-work/tom-b1s-runtime.md`), and the APK was not rebuilt.

## 7. Definitions fixed after the probe code was built (2026-12-23, no device data exists)

Source: `reports/memo-28-work/tom-r86-probe.md` (patch 0036 on kit r51's tree, knob `VOLLIE_C3_R86=1`). No line or prediction above changes.

- **K:** kg uses GPU profiling time (`dev_us_p50`), against the row kernel run dense at keep 1.0. The attribution cells are `s2load` (texel loads only) and `s2arith` (arithmetic on a synthetic texel); reported, not scored. Sub-group size comes from the kernel query, else from the in-kernel value.
- **Z:** identity on the phone is T43's loop at one call per configuration, without the 4.03e9-pair scale sweep (done on the host). The cold first pass cannot be repeated, so a lost pin voids it with no retry; it is reported, not scored.
- **P:** `cpu_gbs` is touched bytes over all four threads on a 1 GB anonymous arena; the GPU side is `gpu_gbs`.
- **J:** the chain is `[pad] copy gemv`: a small copy kernel checks the sequence number and copies the input, the gemv is upstream's. The lead thread is on cpu 4 and three K1 workers on cpus 5 to 7. The scored start after the pad is `after_pad_us_p50`.
- **J, extra void:** any `wrong`, `wrong_hit`, `stale` or `seen_disagree` above 0 voids block J and closes the padded chain until the cause is found.
- **Known gap:** on the laptop about 99 % of the chained joins missed (read as an Apple driver effect, not proven), so the hit path was checked on few joins. The phone run is its first real test; the run compares every output with a relaunched reference.
- Part 1 is about 4 min of cells plus gates (*estimated*), not 10.

## 8. Kit r52 and which run counts (2026-12-23, no device data exists)

Source: `reports/memo-28-work/tom-kit-r52.md` (app patch 0022, decode parser `r86report`).

- The gate between the parts waits for the r16 headroom, at most 600 s; a timeout is recorded and is not a void.
- Arm marker: `q4ns=1` is nosub, `q4ns=2` is b1s. A run whose marker does not match its arm is void.
- The kit writes two files, one per part. If the app dies in or after part 1, the next press keeps that part 1 report and goes to part 2 (`part1_skipped`). A user stop in part 1 repeats part 1.
- **Scored, per part:** the earliest report by its `started` field that is not void. Blocks missing from a cut part 1 are "not measured"; a later run may fill only those blocks. Every other later run is descriptive. All files are sent, void ones included.
