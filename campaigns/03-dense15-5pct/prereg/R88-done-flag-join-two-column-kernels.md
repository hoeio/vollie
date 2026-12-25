# R88: does a join get cheap when the GPU signals its own end, and what does a second column cost

**Status: lines and predictions fixed 2026-12-25, before the code was written. No R88 device data exists.** Section 6 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R88`.
If the built cells leave a choice open, it is settled here in a dated note before the kit is built.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-5` (code); bonnie, ebony `claude-fable-5-2` (memo-33).
- **Sources:** [memo-33](../reports/memo-33-fewer-bytes-per-token.md) section 3 (T33-A, T33-B); [R87 result](../reports/R87-result.md) section 2 (why the last join cell did not answer).
- **Goal:** 12 tok/s on each subject (unchanged). R88 is a probe: no model decodes, no number is a decode speed, perplexity cannot change.

## 1. One button, two blocks

Order: `r88j`, then `r88w`. Each after the r16 gate (at most 180 s). Synthetic weights; no model file is read. Report saved around every block.

**`r88j`, joins.** Four joins per submission, 600 joins per cell, tall shape (11008 x 4096), three CPU threads reading beside it, as R87's `r87s`. What is new: after each matrix product a small GPU kernel writes a done flag into
shared memory, and the host polls that flag instead of an OpenCL event. Two ways for the GPU to wait for the host's input: a fixed **pad** (0, 30, 60, 100 us), and a **bounded spin** on the host's sequence number (gives up after a fixed limit, which counts as a miss).
Launched joins run first and last as reference. Each cell also prints when the host saw the flag and when it saw the event, which tests R87's inference directly.

**`r88w`, width.** Both shapes (11008 x 4096 and 4096 x 11008), dense, one and two input columns:
GPU row kernel with one weight load serving both columns; CPU dense rows with the two-position kernel; each alone, then both engines side by side. ABBA order, widths 1 and 2; width 3 is descriptive if it is cheap to add.

## 2. Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **A** done-flag join | for each flag cell (pads and spin): mean over **all** joins, misses included, of START(next product) minus END(previous product) on the GPU's clock; the best valid cell counts | mean ≤ 60 us **and** misses ≤ 5 % **and** no wrong output | best mean ≥ 150 us, **or** misses > 20 % in every flag cell |
| **B-GPU** second column | cg = GPU time of 2 columns ÷ 1 column, alone, same clock, per shape | ≤ 1.35 on both shapes | > 1.70 on either shape |
| **B-CPU** second column | time of 2 positions ÷ 1, four big cores, alone, per shape; the worse shape counts | ≤ 1.75 | none (its value prices width 2 on the CPU path) |

Between the lines: reported, stays open.

- **A:** the gap contains the flag kernel, the wait and the copy of the input. The output the host reads when it sees the flag must equal the reference; a flag seen before correct data is `wrong`.
- **B passes** only if B-GPU and B-CPU both pass. Side-by-side cells are descriptive and are used for pricing.
- **Identity:** each column of a two-column product must equal the one-column product bit for bit, on GPU and CPU. A broken control must be caught.

**Void.** Identity failure or an uncaught control voids that kernel's timings. Any `wrong` voids the cell. A lost pin, GPU error, cap trip or deadline voids the cell. Width 1 and 2 GPU cells compared must have clocks within 5 %; each ratio needs a valid cell in both halves of the ABBA order.
Charger in, power saving on, or a wrong APK hash: round void. A skipped, hung or cut block is "not measured"; a later run may fill only that block. Scored run per block: the earliest valid one by `started`. All files are sent.

**Settled 2026-12-25, after the code and before the kit** (Tom's open choices, `reports/memo-33-work/tom-r88-probe.md` section 2; no device data):

- **A, "best valid cell"** is the valid flag cell with the lowest mean over all joins, over both output forms (`copy`: the flag kernel copies the product to shared memory; `direct`: the product is written there). The pass line must hold on that cell. Other cells that meet the line are listed.
- The spin gives up after 1,000 us; a spin that gave up is a miss even if the next copy read the right number.
- The host compares the whole output and writes the next input before the GPU goes on, so the gap includes that work.
- **B-GPU** uses the profiling time of one launch; the ratio is taken inside each ABBA half at clocks within 5 %, then averaged over the two halves.
- **A, inference row:** scored on hit joins that open a submission; true if the median of (event seen minus flag seen) is over 500 us.

## 3. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| A | best mean 120 us (50 to 300) | 0.15 | 0.45 |
| A, inference | in flag cells the host sees the flag of the first join of a submission more than 500 us before that product's event | 0.60 (P true) | |
| B-GPU | cg on the worse shape 1.60 (1.25 to 2.20) | 0.20 | 0.40 |
| B-CPU | worse shape 1.60 (1.40 to 1.90) | 0.70 | |

## 4. What each outcome leads to

- **A and B-GPU both killed:** the draft road is closed on Llama-2 and DeepSeek. Only width 2 on the CPU path stays, as a gain below the goal.
- **One killed:** the road stays open only if the other is well inside its pass line; memo-33's need is computed again with the measured values before anything is built.
- **Both pass:** the lead asks the owner for ET24 (about 8 laptop hours of training), then T33-D.
- **B-CPU ≤ 1.75:** width 2 on today's CPU path with the existing heads is proposed as a build, whatever A and B-GPU say.

## 5. The run, for the owner

1. Create the tag `prereg-R88` on the commit the lead names.
2. Download `r55/vollie-c3-probe-r55.apk` from `HoeioUser/vollie-kits`; `shasum -a 256` must print the value in section 6. Install it over r54 without uninstalling.
3. Restart the phone. Charger out, battery at least 50 %, power saving off, other apps closed. Leave it alone for 30 minutes with the screen off.
4. Open the kit page, choose the session label, press **Run R88** once and do not touch the phone until it ends.
5. Send every `vollie-c3probe-r55-*.json`. If the screen shows corruption or the app closes, say at which block, and do not run it again.

## 6. Build under test

Built by the lead on 2026-12-25 (17:09 to 17:10) with `tools/c2_build_kit.sh`; the script checked the tree against the series file by file. Sections 1 to 5 were pushed before the build (commit `ded3ea8`) and have not changed.

| file | sha256 |
|---|---|
| `vollie-c3-probe-r55.apk` (1.55.0+55, 16,950,430 B) | `29140b551925eb78264691c4607454cd036e06e1c6238d1e9f60dabaac21e998` |
| `BUILD-r55.txt` | `19157ee347898e836201ae5a84a75522b5dd9dec3a344a9dc78802bd4e9c05a4` |
| `libllama.so` (kit r54's series + 0040) | `df669e7e01e3b25f0f605c6b856f4fa5ea87a66b47bdd290b0c15e179738d8fe` |
| `libggml-cpu-android_armv8.2_2.so` (byte-identical to r54's) | `e8271f67937c4e81559937027b4a0c3632c0dac788acee6f61d2abe0769c429f` |
| patch 0040 | `211d172df32fc8f643d3a50d4fc263c1521b4aa3b04b13ff2f324e1b812b7c73` |
| app patch 0025 | `c4f42b2f814e1fa396128f3d6fd6460f87b841be8d49a8deea4f1ebddaa64ae7` |

Checked on the finished APK (*host*): only the manifest, `kit_build.json`, `libapp.so` and `libllama.so` differ from r54; same signing certificate, so it installs over r54;
one run button and one save button, both R88; no R87 button; both probe knobs are in the library; no token inside. The button shows only while the kit models are on the phone, as before. Never run on a phone.
