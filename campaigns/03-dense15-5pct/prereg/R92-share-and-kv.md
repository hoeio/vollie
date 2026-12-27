# R92: the lane's GPU share follows the GPU's speed, the prompt's KV stays in memory, and the repaired skipping kernel is timed

**Status: lines and predictions fixed 2026-12-27, before the code was written. No R92 device data exists.** Section 6 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R92`.
Choices the built code leaves open are settled here in a dated note before the kit is built. No line of section 3 moves in that note.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-6` (code).
- **Source:** [R90](../reports/R90-result.md) (section 5), [memo-34](../reports/memo-34-road-to-12.md) (tests 2 and 2b).
- **Goal:** 12 tok/s on each subject (unchanged). This round does not reach it: the lane with the share fix is worth about 7.9 / 7.2 / 6.9 in the slow clock state (*estimated*).
- **Arm L** (owner, 2026-12-24): derived in-memory copies allowed and counted, with the residency gate.

Triples are Yi / Llama-2 / DeepSeek.

## 1. What R90's data says (*device*)

- **Share.** At GPU 443 MHz the GPU ends last on nearly every `out` and `down` product and most `gate+up` products, by about 125 to 200, 290 to 390 and 35 to 310 us. The CPU waits 14 to 28 ms per token. At 676 to 840 MHz the wait is 1 to 4 ms.
- **First token.** Eleven of the 24 Llama-2 and DeepSeek runs had more than 5,000 major faults in decode token 1. They spent 31 to 107 ms there in attention, against 4 to 6 ms in the other 13. In ten of the eleven, storage gave at most 12 MB after the first token, so these are mostly swap-ins, and the attention time points to the KV written by the prompt, as in R80. The eleventh (a DeepSeek T run) read 935 MB of the model file back and lost 3 s at token 1: that stall exists without any lock. This happens in T and in F. Yi's KV is small and its runs hardly show it.

## 2. What changes

1. **Share per product kind, set again before each decode token.** Today's shares (0.46 / 0.48 / 0.45) stay as the upper limit and as the copies' size. If the GPU ended last on a kind in the last token, that kind's share goes down in steps of 64 rows; if the CPU ended last, it goes up again. Lower limit: 0.10 below the upper one. No second copy is made: the GPU runs fewer rows of the same copy.
2. **The served pages of that band of rows stay in memory for the CPU.** Cost: about a tenth of the lane weights, 0.3 GB (*estimated*).
3. **`VOLLIE_KV_LOCK=1`** (patch 0020, already in the kit, off by default) keeps the used KV out of swap. About 52 MB on Llama-2 at 188 cells, below the phone's 64 MiB limit. **Known risk:** in R81 five of twelve Llama-2 and DeepSeek runs with this lock stalled for 1 to 3 s at token 1, because weight pages were pushed out instead. Hence line K's kill.
4. **Counter:** by how much the CPU ended last. R90's counter for this was mostly empty.

Batches keep the upper share. All changes are off unless switched on by an environment variable.

**Numerics:** GPU rows use the lane's arithmetic and CPU rows use the stock one, so a share that moves changes which rows use which. Two G runs may therefore write different tokens. A 40-chunk *host* screen at `-b 512` through the emulation, with the lower share fixed, runs before the kit: a ratio to stock above 1.01 on any subject stops the kit. A later full quality gate has to pass at both share limits.

## 3. The round

One button. **First the kernel probe** (about 9 minutes, no model loaded, phone cool), then decode: Yi, Llama-2, DeepSeek; two warm-ups and three blocks **T F G G F T** each, 32 tokens, R90's prompts and rests. 60 runs, about 2 hours in all (*estimated* from R90's 39 runs in 71 minutes). The app does not start below 90 % battery.

- **T** = today (b1s). **F** = R90's lane, with the band's pages kept. **G** = F + changes 1 and 3.
- F and G differ in two switches, but the effects fall on different tokens: S is read on tokens 2 to 32, K on token 1.

**Clock classes (fixed now, because R90's quads mixed them).** A run is *CPU-slow* if the median A78 clock over its decode is below 1,900 MHz, else *CPU-fast*; *GPU-slow* if its mean GPU clock is at most 500 MHz, *GPU-fast* if at least 650, else *mixed* and not used in S. S compares F and G inside one CPU + GPU class; L compares G and T inside one CPU class. A class counts if both arms have two usable runs in it. If several count, the one whose smaller arm has more runs is scored; at a tie, the slower one. The others are reported. If none counts, that subject is "not measured".

### Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **S** share | F ÷ G, median ms per token over tokens 2 to 32, same class | ≥ 1.04 on all three, scored in a GPU-slow class | < 1.01 on two or more: the moving share is dropped |
| **K** first token | G: major faults in decode token 1, without the sampled check's | ≤ 200 in at least 5 of 6 runs on each subject | two or more G runs of the round with token 1 above 600 ms, and more such runs than in F: the lock is dropped |
| **L** lane decode | G ÷ T in tok/s over the whole decode, first token included, medians, same CPU class | ≥ 1.10 on all three | < 1.00 on two or more |
| **U** skipping kernel | K1s ÷ K1 in rate, better of G 16 and G 64 (the same one in both shapes), beside the GPU, median of the ABBA pairs | ≥ 1.20 in both shapes | anything less in either: CPU column skipping is closed for good |
| **U2** two positions | union kernel ÷ dense two-column b1s-style kernel, same conditions | ≥ 1.20 in both shapes | anything less: this kernel and skipping at two positions are closed |

- **Usable run:** complete as in R90 (section 5a there). The kills use usable runs; L's pass uses only G runs that also pass the residency gate (CPU ranges, band included, ≥ 0.99 resident at start and end; ≤ 200 major faults over the decode). K counts usable runs; if fewer than six are usable, at most one may break the limit and at least four are needed.
- **If S is scored in a GPU-fast class** (no slow class counts), it cannot pass or kill; it is reported.
- **Output:** all F runs of a subject give the same tokens. In F and G every sampled GPU product (1 in 4,096 decode products, one batch product per prompt) matches the emulation bit for bit. A mismatch voids that arm on that subject.
- **Quality:** no F or G speed is a campaign result before the full wikitext-2 gate (≤ +5 % at `-b 512` and `-ub 1`), run only if L passes and the owner agrees to the laptop hours.
- **Void:** charger in, power saving on, wrong APK hash: round void. A lost pin voids the run. The probe is scored even if the decode part stops, and the reverse. Scored: the earliest valid report by `started`, per subject and for the probe.

**Probe cells** (memo-34 tests 2 and 2b): while cool, b1s and GPU rows side by side at one and two columns; then read, b1s, K1, K1 + prefetch, K1s with G 16 and G 64, and kept lines read only; then the union kernel against the dense two-column one; tall and wide shapes, beside the GPU. One-thread cells on cpu 4 and 7 are descriptive. Both clocks are recorded in every cell. Every kernel's result is compared with the reference on the phone; a wrong result voids its cell.

## 4. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| S, F ÷ G | 1.06 / 1.07 / 1.06 (each -0.05 / +0.05) | 0.45 | 0.12 |
| K, faults in token 1 | 30 (5 to 1,500) | 0.55 | 0.25 |
| L, G ÷ T | 1.16 / 1.20 / 1.22 (each -0.14 / +0.12) | 0.45 | 0.05 |
| U, K1s ÷ K1 | 1.10 (0.85 to 1.35) | 0.20 | 0.80 |
| U2 | 1.00 (0.75 to 1.25) | 0.10 | 0.90 |

Basis: moving rows until both engines end together saves about 0.6 of the wait, 8 to 17 ms of 130 to 144 (*estimated* from R90). R90's equal-clock T ÷ F was 1.09 / 1.13 / 1.16. K is held back by R81's stalls and by the band's extra 0.3 GB. U and U2 are Tom's P values from memo-34.

## 5. What each outcome leads to

- **L passes:** the owner is asked for the full quality gate at both share limits.
- **S passes, L does not:** the moving share stays; the counters say what is left.
- **S kills:** fixed shares stay, and share tuning is closed.
- **K's kill:** the lock stays off; the next candidate must not hold pages by force.
- **U passes:** skipping on the CPU's rows is priced on the lane, and memo-34's test 3b (skipping rule and 3-bit copy together) is opened. **U kills:** closed for good.
- **In every case** the distance to 12 is restated from the new numbers.

## 5a. Settled before the kit (lead, 2026-12-27)

Code: patches 0044 ([tom-moving-share.md](../reports/r92-work/tom-moving-share.md)) and 0045 with app patch 0028 ([tom-probe-app.md](../reports/r92-work/tom-probe-app.md)). No R92 device data exists. No line of section 3 moves; where section 3 could be read in two ways, the reading is fixed here.

**The moving share (section 2)**

- **Steps are 128 rows, not 64**: one work group of the GPU kernel computes 128 rows. At most two steps per kind and token.
- **The band lies at the end of each product**, so `gate+up` gives up rows of `up` first. Its size is as registered: 312 / 350 / 328 MB.
- The first decode token after a prompt uses the upper share.
- **Load check on the phone:** every copy is also run once at the lower limit and compared bit for bit, besides the full-size check.

**Lines**

- **S, class:** a GPU-slow class that counts is scored before a GPU-fast one, because S can pass or kill only there. Among several, the rule of section 3.
- **S, value:** each run's median token (2 to 32), then the arm's median.
- **K:** the lane counts the sampled check's faults per run, so the run's total is taken off token 1. The raw count is printed, and a note if it would change the verdict.
- **L, pass:** at least two gated G runs in the scored class.
- **U and U2:** three pairs per kernel and shape, each the mean of the forward and the reverse cell; median of the pairs; at least two valid pairs. Rate means whole matrices per second. K1s has memo-34's prefetch of the next block. The masks are Llama-2's measured values (kept 0.601 / 0.594, union 0.826 / 0.811, tall / wide), placed at random.
- **A pass of U by G 64 alone** is a pass, but that form cannot be used in decode as it is: one group is larger than the CPU's part of a tensor.
- **Void:** as written. A charger or power saving seen once voids that report. Probe and decode are separate reports.
- **F runs with different tokens** void F on that subject, as in R90.

**Pre-screen (section 2), *host*, 40 chunks at `-b 512`, shares at the lower limit, emulation / stock:** 0.99967 / 0.99989 / 0.99965. Below the 1.01 stop line, so the kit may be built.

**Simulation, *estimated*:** the moving share saves 9.7 / 10.6 / 6.7 ms per token at GPU 443 MHz and settles within four tokens. The predictions of section 4 stay as written.

## 6. Build under test

Built by the lead on 2026-12-27 with `tools/c2_build_kit.sh`; the script checked the tree against the patch series file by file. Sections 1 to 5a were pushed before the build (commit `a878670`).

| file | sha256 |
|---|---|
| `vollie-c3-probe-r58.apk` (1.58.0+58, 17,158,870 B) | `3558dd132aba59f1d451b709d68c405d404aef23123f9c5dc777a3d22e178b88` |
| `BUILD-r58.txt` | `a0c8c78ef45be52e2bba2d1984864e47cca646c79e01fb9a35d3df517ab3e752` |
| `libggml-cpu-android_armv8.2_2.so` (r57's series + 0044) | `e61ddab08f578650f741d87d318b1e6c21788ff0ec14e7f5c009f6faa9127d2b` |
| `libllama.so` (r57's series + 0045) | `743c6565530977fe462dac0a7816c4c6c7dcc10ca05989d019855990ff3bcaf5` |
| patch 0044 | `ec943b3731c192ffe2238ee79df5cc8984d03f5dc249900d5f8cb8780c62b280` |
| patch 0045 | `91b05b9672ef158d80dc3b2a04dad5c95a14e734257bbaa9ee860d2a03bfb99d` |
| app patch 0028 | `a36abced68310d3e653221d0fc3b762cf63bae2d50343ad03f6b7e8f9273f6e0` |

**Checked (*host*), on the final patches:**

- Lane off: per-chunk perplexity of all three subjects at `-b 512`, `-ub 32` and `-ub 1` is unchanged (9 of 9, 2 chunks each).
- Band 0 and share fixed, and band 0.10 and share fixed: same logits as r57's lane.
- Moving share by a fixed schedule: GPU = emulation per chunk at `-ub 1` on all three. By the real control: 45,120 products checked against the emulation, 0 mismatches.
- T F G G F T in one process: T and F repeat bit for bit.
- The load check of the shortened kernel: 0 of about 1.36 million rows differ; three errors put in on purpose were all caught.
- Probe: 136 of 136 cells valid with short cells; a broken kernel voids only its own cells.
- Finished APK: only the manifest, `kit_build.json`, `libapp.so` and the two libraries above differ from r57. Same signing certificate, so it installs over r57. One run button and one save button, both R92. No token inside.

**Not checked, only the phone can show it:** the shortened kernel on the Adreno, the control on real lateness, whether the CPU's lateness can be read, the KV lock's effect, residency with 0.3 GB more, heat, clocks and speed. The kit has never run on a phone.

**Run steps for the owner:**

1. Install the APK over r57 (do not uninstall; the models stay). Charge to 90 % or more, **then unplug the charger and keep it out until the round has ended**: plugging it in once, even between two runs, voids the report. Power saving off, phone cool, other apps closed.
2. Research page, choose the session label, press **Run R92**. Keep the screen on and do not touch the phone: about 2 to 2.5 hours (*estimated*). The kernel probe runs first, then a cooling wait of up to 10 minutes, then the decode.
3. Press **Save R92 results** and send **both** JSON files (`vollie-c3probe-r58-…` and `vollie-research-r58-…`), also from a stopped round.
