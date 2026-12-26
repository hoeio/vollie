# R90: the CPU + GPU lane repaired: cheap misses, and the prompt's GPU rows on the GPU

**Status: lines and predictions fixed 2026-12-26, before the code was written. No R90 device data exists.** Section 6 gets the kit's hashes; the commit that adds them is the one the owner tags `prereg-R90`.
Choices the built code leaves open are settled here in a dated note before the kit is built.

- **Author:** lead, `claude-opus-5-6`. **Agent models:** tom `claude-opus-5-5` (code).
- **Source:** [R89](../reports/R89-result.md): spin joins work in the probe (30 us), the lane decode was slower than today.
- **Goal:** 12 tok/s on each subject (unchanged). This round repairs the base; its price is at most 8.59 / 8.21 / 7.53 cool (*estimated*), below the goal.
- **Arm L** (owner, 2026-12-24): derived in-memory copies allowed and counted, with the residency gate.

## 1. What changes against R89's F

1. **A miss stops costing GPU work.** A product whose spin gave up, and every product queued behind it, returns at once instead of computing on old input.
2. **Longer spin.** 500 us becomes 2,500 us, at most two products per submission, still under the 16 ms cap by the same projection.
3. **The prompt's GPU rows run on the GPU.** In a batch, rows [0, g) come from the same copies, two columns per launch (R88 / R89 kernel, 1.27 times one column), one column for an odd rest. The CPU does rows [g, n). The served pages of the GPU's rows are then never read while the lane is on, so they are dropped once, after the copies are built.
4. **Counters:** per product kind (q+k+v, output, gate+up, down): misses, which engine ended last, and by how much; the GPU clock where the phone lets us read it.

**Unchanged:** shares 0.46 / 0.48 / 0.45, four joins per layer, one-column arithmetic, head and attention on the CPU, copies freed while the lane is off, primers, kernels compiled in the child. No column rule, no draft.

**Numerics:** batches now use the lane's arithmetic too, so `-b 512` changes. A 40-chunk *host* screen at `-b 512` through the emulation runs before the kit: a ratio to stock above 1.01 on any subject stops the kit.

## 2. The round

One button, decode only. Yi, Llama-2, DeepSeek; two warm-ups and three ABBA quads each, 32 tokens, R89's prompts. **T** = today (b1s). **F** = the repaired lane. One descriptive run of **J** (launched joins) after the quads.
The app does not start a round below 80 % battery.

## 3. Lines

| # | quantity | pass | kill |
|---|---|---|---|
| **L** lane decode | F / T in tok/s over the whole timed decode, first token included; median of quad ratios, per subject | ≥ 1.10 on all three | < 1.00 on two or more |
| **M** misses | F: misses per token, median over runs, per subject | ≤ 0.5 on all three | none |
| **P** prompt | time to first token F / T, median of quad ratios, per subject | ≤ 0.90 on all three | none |

- **The kill of L uses every complete run, resident or not.** R89 showed that a gate can hide a loss. **The pass uses gated runs only.**
- **Residency gate (pass only):** CPU ranges ≥ 0.99 resident at start and end, and ≤ 200 major faults **from the first decode graph after the prompt**, without those of the sampled check. This settles R89's two readings.
- **Output:** all F runs of a subject give the same tokens. Sampled GPU products (1 in 4,096 decode products, and at least one batch product per prompt) must match the emulation bit for bit. A mismatch voids F on that subject.
- **Quality:** no F speed is a campaign result before the full wikitext-2 gate (≤ +5 % at `-b 512` and `-ub 1`, about 31 to 34 laptop hours), run only if L passes.
- **Void:** charger in, power saving on, wrong APK hash: round void. A lost pin voids the run. Fewer than 2 complete quads: that subject is "not measured". Scored: the earliest valid report by `started`, per subject.

## 4. Predictions (P = lead's judgement)

| # | centre (80 % band) | P(pass) | P(kill) |
|---|---|---|---|
| L, F / T | 1.15 / 1.04 / 1.03 (each -0.20 / +0.12) | 0.08 | 0.30 |
| M, misses per token | 0.2 (0 to 5) | 0.55 | |
| P, TTFT F / T | 0.70 (0.50 to 1.05) | 0.65 | |
| gate holds for at least 2 quads on all three | | 0.45 | |

Basis: R89's fit at no misses against T at the same CPU clock gives 1.21 / 1.04 / 1.01 at steady state (*estimated*). In a prompt the GPU's rows cost about 37 ms per token beside the CPU, against 87 ms per token for the whole CPU path today on Yi (*estimated* from *device* rates).

## 5. What each outcome leads to

- **L passes:** the full quality gate; then the shortlist head, one join per FFN and the column rule on GPU rows are priced on this base.
- **L between:** the per-kind counters decide between one share change and stopping; new lines either way.
- **L kills:** the width-1 lane is closed as the base for 12, and the lead says so to the owner.
- **P passes but L does not:** the lane may stay as a faster prompt, as a proposal of its own.

## 5a. Settled before the kit (lead, 2026-12-26)

Code: patch 0043, Tom's report [tom-lane-repair.md](../reports/memo-33-work/tom-lane-repair.md). No line of section 3 moves. No R90 device data exists.

- **Miss:** a product whose spin gave up. It is skipped even if its input arrives before the copy kernel runs.
- **Misses per token:** the lane's `misses` of a run divided by its decode graphs (32); median over complete F runs.
- **Complete run:** no error, charger, power saving, lost pin, lane fault or emulated product, and the prompt's GPU rows on the GPU. A run in which the GPU is switched off is therefore not complete and gives no speed. The report shows it.
- **L:** the kill, M and P use complete runs and need two complete quads on a subject. The pass needs two gated quads on all three.
- **TTFT:** the app's `ttft_ms`. It includes building the copies only if that happens in the scored run; the primer before each F block builds them.
- **Residency:** the app measures the CPU ranges at start and end. Faults are the profile lines' `majflt` from decode token 1, minus the lane's `check_majflt`.
- **Batches:** the CPU waits for the read-back event, not for a spin flag. A batch submission is packed to 8 ms, half of the 16 ms cap (lead's change to 0043): one longer submission would switch the GPU off for the whole process, and R89's probe saw the GPU clock fall from 840 to 491 MHz. A batch above 1,024 columns is emulated; the kit's prompts are shorter.
- **Batch check:** five columns of one product per graph, a different product each time.
- **Copies** are built in the first lane graph, batch or not. The served pages of the GPU's rows are dropped once after that.
- **Pre-screen (section 1), *host*, 40 chunks at `-b 512`, emulation / stock:** 0.99995 / 1.00026 / 1.00028. Below the 1.01 stop line, so the kit may be built.
- **Parser:** `tools/c3_r90_parse.py` (self-test passes).

## 6. Build under test

Built by the lead on 2026-12-26 with `tools/c2_build_kit.sh`; the script checked the tree against the patch series file by file. Sections 1 to 5a were pushed before the build (commit `466e281`).

| file | sha256 |
|---|---|
| `vollie-c3-probe-r57.apk` (1.57.0+57, 17,099,506 B) | `fdc76bf3b9d0876ee387caa7ef2031b8a071b89e423f23567e93c3ee7034ef3e` |
| `BUILD-r57.txt` | `14b383add9c17d18b476d620d651d299114d299857e6f7a16da81b20f74d9b21` |
| `libggml-cpu-android_armv8.2_2.so` (r56's series + 0043) | `01ca4b5e5dfae1149cd3ea0e8059c589f2afbaf20538520b0e8a2e44bdd2d93f` |
| `libllama.so` (r56's series; instructions equal to r56, only the build folder's name in messages differs) | `cea35f0e13b9a15bcae34a3099e48427f606e35acb528309d33062538138c20c` |
| patch 0043 | `5a970b2a29666fc061fedbc5bc06d4b873054e11e57a1a61bcae9f5e73a7b6fd` |
| app patch 0027 | `03435f655252ab256cf9840c0cb8a26ab93de2ee2759de60cf5ac1c878b17e56` |

**Checked (*host*), on the final 0043:**

- Lane off: per-chunk perplexity of all three subjects at `-b 512`, `-ub 32` and `-ub 1` is unchanged (9 of 9, 2 chunks each).
- Prompt batches: GPU = emulation per chunk on all three subjects at `-b 512` and `-ub 33`, 0 faults, 0 mismatches in the sampled check.
- Three subjects in one process, arms T F T F J E, 24 tokens: T and F each repeat bit for bit, F = J = E (emulation), and each equals its value in a fresh process. 21 lane runs, 0 mismatches.
- Kernel compile check: 29 sources, 0 failed (host compiler, not the phone's).
- Finished APK: only the manifest, `kit_build.json`, `libapp.so` and the two libraries above differ from r56. Same signing certificate, so it installs over r56. One run button and one save button, both R90. No token inside.

**Checked only on Tom's version of 0043, before the lead's change to the batch submission size:** forced misses, fault hooks, the 40-chunk screen, and decode GPU = emulation over 2 chunks at `-ub 1` (Yi only).

**Not checked, only the phone can show it:** the phone's compiler on the changed kernels, that the GPU sees the skip word in time, misses, the 16 ms cap in practice, the GPU clock counter, residency, heat and speed. The kit has never run on a phone.

**Run steps for the owner:**

1. Install the APK over r56 (do not uninstall; the models stay). Battery at 80 % or more, then unplug the charger. Power saving off, phone cool, other apps closed.
2. Research page, choose the session label, press **Run R90**. Keep the screen on and do not touch the phone: about 1.5 hours (*estimated*).
3. Press **Save R90 results** and send the JSON file, also from a stopped run.
