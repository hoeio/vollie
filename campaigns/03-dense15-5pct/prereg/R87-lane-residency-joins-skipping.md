# R87: do the copies stay in memory, do joins get cheap, are skipped columns really not read

**Status: lines and predictions fixed 2026-12-25, before the kit was built. No R87 device data exists.** Section 6 gets the kit's hashes when it is
built; the commit that adds them is the one the owner tags `prereg-R87`.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-5` (code); bonnie, ebony `claude-fable-5-2` (memo-32).
- **Sources:** memo-31, memo-32 and their work files; code and cells: `reports/memo-32-work/tom-r87-probe.md` (patches 0038, 0039; app patch 0024).
- **Goal:** 12 tok/s on each subject (owner, 2026-12-25). R87 is a probe: no R87 number is a decode speed or a goal claim. No model decodes; perplexity cannot change.

## 1. One button, six blocks

Order: `l31` Llama-2, `l31` DeepSeek, `r87s`, `r87g`, `r87z`, `l31` Yi. Each after the r16 gate (at most 180 s); 45 min budget; report saved around every block.

| block | question |
|---|---|
| `l31` (per subject, served file) | does a GPU copy of half of each chunk's rows (about 1.9 GB) plus the CPU's served pages stay resident for 30 s of load; does the Adreno's row kernel equal an emulation; how fast are dense CPU rows beside it |
| `r87s` | gap between queued GPU matrix products inside one submission, four joins per flush |
| `r87g` | does K1g (hole-proof strips) read fewer bytes than K1 |
| `r87z` | does a zigzag-form GPU column kernel return what it skips |

## 2. Lines

The lines are memo-31's and memo-32's. Where the built cells left a choice (Tom's report, section 5), the choice is made here, before any data.

| # | quantity | pass | kill |
|---|---|---|---|
| **D1** residency, per subject | over the 30 s `res` cell: lowest `mincore` fraction of the CPU's ranges; major faults in the cell; kgsl memory if readable | copy complete **and** fraction ≥ 0.99 **and** major faults ≤ 200 **and** kgsl does not fall by more than 1 % | copy stops for low memory, **or** fraction < 0.95 |
| **D2** single submission | mean gap inside a submission (hits); misses = all chain joins of the cell | some pad of 0, 30 or 60 us has mean ≤ 100 us **and** misses ≤ 5 % | the smallest mean over the valid pads is ≥ 180 us, **or** misses > 20 % at the 100 us pad |
| **D3** dense CPU rows beside the GPU | b1s touched GB/s, `Pb` cells on the served file (`l31`), mean of the pair, per subject | ≥ 20.0 | < 17.0 |
| **D4** K1g, per shape | better of K1g and K1g+PRFM ÷ K1, touched rates, ABBA means | ≥ 1.30 beside the GPU **and** ≥ 1.10 alone | < 1.08 beside the GPU |
| **Z** (E32-3), per shape | kg = (t ÷ t_row) ÷ keep at 0.6, GPU profiling time, better of zz1 and zz4 | ≤ 1.15 on both shapes | > 1.40 on either shape |

Between the lines: reported, stays open.

- **D1 verdict for the lane:** pass needs Llama-2 and DeepSeek; a kill on either is a kill at this copy size. Yi is reported. A pass is necessary, not sufficient: no KV cache, app model or 40 min of decode is in the cell.
- **D2:** the gap contains the pad and the copy kernel. Boundary gaps, miss gaps and `gap_all` are reported beside it; the price of a join uses the mean over all joins, not only the passing class.
- **D4:** a road that uses K1g on every tensor needs both shapes. The returned share is quoted as `ret_skip` (1 = every skipped byte's time came back). K1's own rate and the A78 cap are printed beside it.
- **`r87g`'s b1s cells** beside the synthetic GPU matrix are descriptive for D3.
- **`id` on the Adreno** has no pass line: it says which arithmetic mode (fma or separate rounding) stage 2's fallback must compute. `match=none` for both builds means the fallback cannot equal the GPU, and the lead decides before stage 2.

**Void.** A broken control not caught voids the block's identity. Identity failure voids that kernel's timings. Any `wrong` or `wrong_hit` voids the `r87s` cell. A lost pin, GPU error, cap trip or deadline voids the cell.
In D4 and Z a shape needs at least one valid cell in each half of the ABBA order. In Z the row and zigzag cells must have GPU clocks within 5 %. Charger in, power saving on, or a wrong APK hash: round void.
A skipped, hung or cut block is "not measured"; a later run may fill only that block. Scored run per block: the earliest valid one by `started`. All files are sent.

## 3. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| D1 | Llama-2 and DeepSeek both resident | 0.50 | 0.25 |
| D2 | smallest mean gap inside a submission 110 us (45 to 230) | 0.25 | 0.40 |
| D3 | 18.4 GB/s (16.5 to 20.7) | 0.20 | 0.20 |
| D4 | ratio beside the GPU 1.22 (0.95 to 1.55), both shapes passing | 0.25 | 0.35 |
| Z | kg 1.45 (1.10 to 2.10) on the worse shape | 0.10 | 0.55 |
| id | upstream's build equals the fma mode on the Adreno | 0.60 | |

## 4. What each outcome leads to

- **D1 kill:** no copy of this size. The 3-bit copy (C8) becomes the next host screen, because it is the only lever that lowers memory.
- **D1 pass:** build stage 2 (GPU rows from a re-laid copy, dense CPU rows, four joins).
- **D2 pass:** a layer's GPU work goes out in one submission; worth about 1.2 to 1.4 tok/s on the slowest subject (*estimated*).
- **D4 pass:** strips on the CPU come back; the column rule then runs on both engines.
- **Z pass:** the GPU half of every 12 tok/s stack is alive. **Z kill:** GPU column skipping is closed on this phone, S2's form included.
- **D2 and D4 both killed:** the best priced stack without draft-type methods or a GPU attention kernel is about 8.9 / 7.5 / 7.9 (*estimated*), and the lead says so.

## 5. The run, for the owner

1. Create the tag `prereg-R87` on the commit the lead names.
2. Download `r54/vollie-c3-probe-r54.apk` from `HoeioUser/vollie-kits`; `shasum -a 256` must print the value in section 6. Install it over r53 without uninstalling; the models stay.
3. Restart the phone. Charger out, battery at least 50 %, power saving off, other apps closed. Leave it alone for 30 minutes with the screen off.
4. Open the kit page and choose the session label (deep-sleeping list on or off).
5. Press **Run R87** once and do not touch the phone for 20 to 45 minutes.
6. The report goes to Downloads at the end. If something stopped, press **Save R87 results (kit r54) to Downloads**.
7. Send every `vollie-c3probe-r54-*.json`. If the screen shows corruption or the app closes, say at which block, and do not run it again.

## 6. Build under test

Built by the lead on 2026-12-25 (12:15 to 12:23) with `tools/c2_build_kit.sh`; the script checked the tree against the series file by file. Sections 1 to 5 were pushed before
the build (commit `38263c7`) and have not changed.

| file | sha256 |
|---|---|
| `vollie-c3-probe-r54.apk` (1.54.0+54, 16,900,714 B) | `8ae3ab6fd27b017ff68b93b209120af306bd2b31283ccce225d983b7e1cc7963` |
| `BUILD-r54.txt` | `c95e55610cc6691637dac2dc257c075fd16ddd3187aacb5de5fe95c40c5353fa` |
| `libllama.so` (kit r52's series + 0038 + 0039) | `a949c59dbbf6911b4b5b1aafa04c1e2542857343a72f8bace2160077d6b4cc3b` |
| `libggml-cpu-android_armv8.2_2.so` (byte-identical to r53's) | `e8271f67937c4e81559937027b4a0c3632c0dac788acee6f61d2abe0769c429f` |
| patch 0038 | `0cce85536bb60da492b499f584fc2000ef8881a5f95c35a7f4caf9dde665fc05` |
| patch 0039 | `8f6fbd2d38348d59f06ce96ca2d570e52f867341f13a31bd067f0d3bf8c9c7e2` |
| app patch 0024 | `0345986722480bcebc56074b9b56e7619ca0101668463027abd41b21b9a14d09` |

Checked on the finished APK (*host*): only the manifest, `kit_build.json`, `libapp.so` and `libllama.so` differ from r53; same signing certificate, so it installs over r53;
one run button and one save button, both R87; the four probe knobs are in the library; no lane runtime (0037) and no token inside. `libapp.so` is 0.26 MB smaller because R86's decode run is no longer reachable
and the compiler drops it. Power saving, charger and battery level are recorded at the start, at the end and before every block. Never run on a phone.
