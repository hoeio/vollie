# R92: kernel probe, app r58 and parser (Tom, 2026-12-27)

Built against [prereg/R92-share-and-kv.md](../../prereg/R92-share-and-kv.md) section 3. Every check here is *host* (Apple M4 Pro). Nothing ran on the phone, and no kit APK was built.
Model: `claude-opus-5-6`.

## 1. What was made

| item | file | content |
|---|---|---|
| probe | `patches/llama.cpp-c3/0045-skip-kernel-probe.patch` | new file `src/llama-vollie-r92p.h`, five lines in `llama-vollie-probe.cpp`. Block `r92p`, runs only with `VOLLIE_PROBE` and `VOLLIE_C3_R92P=1` |
| app | `patches/app-c3/0028-kit-r58.patch` | version 1.58.0+58, one run button and one save button for R92, probe then decode |
| parser | `tools/c3_r92_parse.py` | lines S, K, L, U, U2; `--selftest`; `--libs <sha>,<sha>` checks the native libraries' hashes |

**Probe.**
- One 558 MB file-backed image, read by every kernel in its own layout.
- Cells, in this order: (a) 8, side by side at one and two columns; (b) 84, seven kernels forward and reverse, three rounds, two shapes, beside the GPU's row kernel; (c) 24, union kernel against the b1s-style two-column kernel, beside the GPU's two-column kernel; (d) 20 one-thread cells.
- Cells of (a) to (c) are 0.5 s of warm-up and 2.5 s timed. Pins, GPU cap (16 ms), deadlines and faults are R88 / R89's code.
- Threads take pieces of the matrix until the time is up, and each thread's own rate is added. With a barrier per pass, the 11 or 29 large G 64 groups would have cost K1s waiting time on four threads.
- **Every output** of every timed pass is compared bit for bit with a reference made on the phone by other code (ggml's row dot; ggml's four-row kernel on rows rebuilt from the layout). One difference voids the cell. The GPU's two-column kernel is checked once per shape, before its cells, as in R88.
- **Masks:** the values measured in memo-34 (`memo-34-work/overlap34-out.txt`, *host*, the phone's text, 31 pairs), Llama-2. Tall (ffn gate and up): kept 0.6012, union 0.8261. Wide (ffn down): 0.5937, 0.8109. The counts are exact; the zeros are placed at random, which real activations may not be.

**App.**
- Part 1 (probe) is saved before part 2 starts. Part 2 is saved after every run. After a crash, a press skips part 1 if its report exists and goes to the decode; lines the probe had written before the crash are put into the report.
- The r16 gate runs before the probe, and a gate of at most 600 s between the parts, as in kit r56.
- F = R90's F + `VOLLIE_C3_LANE_BAND=0.10`. G = F + `VOLLIE_C3_LANE_ADAPT=1` + `VOLLIE_KV_LOCK=1`. The three are unset before every run, so T and F do not have what they do not name.
- **KV lock: no app change was needed.** Every change of arm is followed by a primer that starts at once. Its clear releases G's lock before the F run's rest. A unit test fails if a gated run ever follows another arm directly. The lock's line carries `run=` and is filed by it. Only G's own second run rests with a lock held (the first G run's), as intended.

## 2. Checks (*host*)

| # | check | result |
|---|---|---|
| 1 | knob unset, `0`, `2`, only `VOLLIE_PROBE`, another block's knob | -1 and no line, 6 of 6 |
| 2 | nine kernels against their references: K 4096 and 11008, five configurations each (random, largest, zero and subnormal scales; nibbles 0x00 / 0xFF; keep 1.0 to 0 and empty blocks) | 0 mismatches in 90 cells; four-row two-column kernel 0; same matrix in three layouts gives the same output |
| 3 | broken form of every arithmetic kernel | caught 16 of 16 |
| 4 | whole block, short cells | 136 of 136 cells valid; GPU two-column kernel matches on both shapes |
| 5 | broken kernel put into the timed cells (K1s G 16, union kernel), into the identity step (union kernel), into the GPU's two-column kernel | only that kernel's cells void (`identity`, `gpu_identity`), 4 of 4 |
| 6 | printf formats of the new lines | no warning |
| 7 | Android arm64 build of the tree with 0045 (`android/build_cpu.sh`, NDK r28.2) | links, exports `llama_vollie_probe`, no warning in the new file |
| 8 | 0045 on `c3r90` and on the tree that holds 0044's work of today | applies on both, same sources |
| 9 | `flutter analyze lib test`; `flutter test` | 8 findings, none in new code; all 54 tests pass |
| 10 | 0028 on r57's files | gives r58's files exactly |
| 11 | parser self-test: pass, kill, neither, not measured, class ties, GPU-fast, mixed clock, voids, stopped round; after section 3 was settled also GPU-slow first, charger and power saving in every recorded place, the K, G 64 and hang notes | pass |
| 12 | parser on R90's JSON with half of F relabelled as G | every field is there: 32 tokens a run, A78 clock 1,555 to 2,419, GPU mean 429 to 840 MHz, faults, residency, times |
| 13 | parser on the probe's host output | ratios equal the probe's own summary |

The host's speeds say nothing about the phone (other jobs were running).

**Not checked:** anything on the phone (Adreno, pins, clocks, real rates, time); the app on a device; 0044 and 0045 built together; the lines 0044 prints for the shares in a real run (the parser reads `<kind>_share_last` as its source prints it today). R81's phone JSON is not in the repository, so the KV lock's line was checked by unit test and by reading the code, not on phone data.

## 3. Open readings, and how the lead settled them (2026-12-27)

Settled before any R92 device data. One reading changed (1), the others stay as first coded. The parser and its self-test follow this list.

**These can change a verdict:**

1. **S, choice of class. Changed.** The text scored the class with more runs, and also said a GPU-fast class is scored only if no slow class counts; the two disagree when both count. *Settled:* a GPU-slow class that counts always comes before a GPU-fast one. Among several GPU-slow classes, the one whose smaller arm has more runs; at a tie the slower CPU class. A GPU-fast class is scored only if no GPU-slow class counts. L's rule (CPU class only) stays. First coded: more runs wins.
2. **S, "the slower one" at a tie** between (A78 slow, GPU fast) and (A78 fast, GPU slow). *Kept: the GPU clock decides* (now part of 1).
3. **K, the check's faults.** The lane counts them per run, not per token. *Kept: the run's total comes off token 1, not below 0.* It can hide at most that many faults (1 to 14 in R90). The raw count is printed, and a note when it gives another verdict for K.
4. **L, gated runs.** *Kept: the class is chosen on usable runs; a pass needs at least two gated G runs in it.*
5. **U, median of the pairs.** *Kept: three pairs per kernel; a pair is the mean of the forward and the reverse cell; at least two valid pairs are needed.*
6. **U, K1s with prefetch of the next block's kept lines?** memo-34's repaired form had it. *Kept: with.*
7. **U2, "rate" and "same conditions".** The union kernel touches about 0.84 of the bytes. *Kept: rate = whole matrices per second, not bytes touched; the GPU runs its two-column kernel beside both.* In touched bytes the bar would be about 1.42.
8. **Charger or power saving seen once.** *Kept, as the Void line is written:* seen once anywhere in a report, the whole report is void, decode and probe each on its own. R90 dropped only the run.
   - "Anywhere" is every place the app records it: report start and end, before and after each run, the rest's samples, the idle baseline, before the probe block. A pause of the kit for a connected charger (`plug_pauses`) counts too.
   - The probe report now also has `plugged_end` (added to 0028 on the lead's word). After a crash or before the end it is empty, and the parser prints "not recorded".
9. **F runs that differ in tokens.** The consequence is not written. *Kept: F is void on that subject, as in R90.*

**Smaller, all kept as coded:**

10. S takes each run's median token, then the arm's median. The alternative is to pool all tokens.
11. If S is measured in a GPU-fast class on one subject only, S cannot pass. It can still kill on the other two.
12. "Earliest valid report per subject" after a stopped round: the earliest with all 18 runs, else the earliest with any.
13. Mask values are Llama-2's for both shapes. Yi and DeepSeek are 0.57 / 0.79 and 0.62 / 0.83.
14. The kept-lines-read cell uses the G 16 layout.
15. The APK hash cannot be read from the JSON. The parser compares the two native libraries' hashes, given with `--libs`; without it, it prints them.
16. GPU mean clock: one sample every fourth lane graph, 8 or 9 in a decode of 32 tokens.

## 4. Expected phone time and risks

- **Time (*estimated*):** probe 7 to 8 minutes plus its gate (at most 3 minutes); gate between the parts at most 10 minutes; decode as in the pre-registration. In all about 2 to 2.5 hours. The app gives the probe 15 minutes before it calls it hung.
- **A pass at G 64 would not be usable in decode as it is.** A decode tensor's CPU rows are about 43 tiles (tall) and 17 tiles (wide) for four threads, fewer than one group of 64. The parser says so when a pass of U comes only from G 64.
- **S and L can end as "not measured".** In R90 the clock changed between runs and between arms: Llama-2's and DeepSeek's T runs were all A78-slow, and no T run there can be compared with a fast G run. Six runs per arm make two in a common class likely, not certain.
- If the probe hangs, its threads may still run during the decode. The probe report then says `hang`; the parser then prints a note above the decode: check the speeds before using them.
- The probe takes about 0.9 GB (image in the page cache, GPU copies). It ends before any model of the decode is loaded.
