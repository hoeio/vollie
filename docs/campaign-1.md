# Campaign 1: 20.51 tok/s on a 2021 phone

This page keeps campaign 1's full write-up, moved here from the repository's front page on 2026-12-13. The text is
unchanged apart from link paths. Campaign 1 is done and frozen at commit `686f17d`; for campaigns 2 and 3 see
[campaigns/](../campaigns/README.md).

> **Correction 2026-12-27:** the comparison with stock on this page (9.4 against 20.51 tok/s) uses numbers from
> different days. In one session, interleaved, Vollie 1 measured 22.89 and stock 17.21 tok/s, a factor of **1.33**
> (*device*, [R91](../campaigns/03-dense15-5pct/reports/R91-result.md)). The text and chart below are left as written.

- **Device:** Samsung Galaxy Z Flip 3 (Snapdragon 888: 1x Cortex-X1 + 3x A78 + 4x A55, 8 GB).
- **Model:** Granite-4.0-H-Tiny abliterated (7B mixture-of-experts, 64 experts, Mamba-2 hybrid), one frozen
  GGUF ([recipe and sha256](../models/granite-4.0-h-tiny-d6-e6.md); weights on Hugging Face in
  [HoeioUser/vollie-qwen3.5-4b](https://huggingface.co/HoeioUser/vollie-qwen3.5-4b), a repository name
  from before the switch to Granite).

## The result

Vollie's own benchmark (official prompt, 32 tokens, greedy, llamadart's `decodeTokensPerSec`) printed a
**median of 20.51 tok/s** over 10 runs (*device*, R49, round 16, research build 2.2.21+44, kit r16).

![Printed decode speed: stock 9.4, bit-identical 12.0, served 20.51 tok/s](img/speed.svg)

- 8 of 10 runs printed 20.2-20.95. Best 20.95. The 10 runs: 14.09, 18.47, 20.63, 20.62, 20.23, 20.83,
  20.95, 20.40, 20.84, 20.25.
- Every one of them ended with the fast cores at 2,112 / 2,035 MHz. Each run waited first at the kit's
  cool-down gate, as the app's speed test does.
- The claim rule was written before the run: "20 reached iff the median of the 10 plain runs is
  ≥ 20.0", never from a best run. The prediction was median 18.0-20.0, central 19.0. It missed high.
- Greedy text was identical across all 19 official runs of the session.
- **Cold start is slower: 12.3-18.5 tok/s** (*device*, R49). The cause is page residency, not arithmetic:
  the model's pages had been evicted and faulted back in during the prefill and the first decode tokens.
  Once they are resident, the steady official token is ≈ 45.5 ms in the graph + ≈ 1.05 ms outside it.

The three bars are three different days, each measured against Vollie in the same session (*device*, same
phone, same model file). Where each number is logged: R25 (9.4 and 12.0, 2026-11-04), R31 (8.50 for stock
settings, 2026-11-06), R49 (20.51, 2026-11-08). The "stock" bar is llama.cpp with every Vollie knob off; the
exact definition is in the footnote of [the round-5 comparison](round5-comparison.md).

## The rules it was done under

The full text is [RULES.md](../RULES.md). In short:

- **Quality gate:** wikitext-2 perplexity (`llama-perplexity`, test set, context 512, all chunks,
  `tools/ppl.sh`). Hard limit +20 % over the model's F16 weights (9.0438, so ≤ 10.853). The served file's
  stock PPL is 9.6051.
- **One approved numerics budget for speed:** router-weight expert skip, +2 % over the served file
  (≤ 9.797), final for the campaign. The served config spends +1.91 % (9.7886, *host*; perplexity is
  machine-independent). That covers skip 117 and the two-stage head together.
- **Everything else is bit-identical:** `llama-perplexity` per-chunk values equal at `-ub 1`, `-ub 32`
  and `-b 512`, and every new knob is off-switchable.
- **The served file is frozen.** Speed comes from the runtime only. Nothing is asked of the user's phone.
- **Measured on the phone, predicted in advance.** Every speed number here is measured on the device by
  its owner through the app. The prediction and the pass rule of each round are written into
  [reports/03_final.md](../reports/03_final.md) before the run, and scored as written, misses included.
- Labels: *device* = measured on the phone; *host* = measured on a laptop (Apple M4), relative or
  machine-independent only; *estimated* = arithmetic, not a measurement.

## What got there

![Milliseconds per token saved by each lever](img/levers.svg)

In the served config: a bit-identical runtime stack (sync-skipping around small ops, expert prefetch, a
4-row Q3_K kernel, SSM state in place), router-weight expert skip at threshold 117, a two-stage output head,
a sampler fast path, an in-register Q3_K expert kernel and a fused expert op. The full table, with outputs,
device effects and where each is logged, is in [docs/levers.md](levers.md).

## What did not work

Speculative decoding of every kind, early exit, 4 threads, anonymous-memory expert caches, OpenCL on the
Adreno 660 (0.7-2.9 tok/s, always below the CPU), and several others. Each was measured and closed; the
list with numbers is in [docs/negative-results.md](negative-results.md).

## Reproduce

**Host checks, no phone needed.** `tools/reproduce.sh` builds llama.cpp at the pinned base with the
patches, downloads the model (sha256-checked) and wikitext-2, and checks two claims: bit-identity of the
runtime knobs (per-chunk PPL to the last digit) and the perplexity gate for stock vs
`GGML_EXPERT_SKIP=118`. `--quick` screens it. Verified 2026-11-05 from a clean clone on an Apple M4:
stock 9.6051, skip 118 9.7952 (`reports/results.csv`, R27 reproduce row). It checks skip 118, not the
served 117 + two-stage head pair.

**Android CPU module.** Apply the patches to the commit in `patches/llama.cpp/BASE`, then build with the
NDK:

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout $(cat ../vollie/patches/llama.cpp/BASE)
for p in 0001-cpu-runtime 0002-granite-rollback 0003-sampler-bypass; do git apply ../vollie/patches/llama.cpp/$p.patch; done
../vollie/android/build_cpu.sh . out/        # libggml-cpu-android_armv8.2_2.so
```

Knobs are environment variables ([docs/runtime-knobs.md](runtime-knobs.md)); the app sets them
on the phone, and `GGML_EXPERT_SKIP` stays off unless set. Example:

```sh
GGML_TINY_OP=262144 GGML_EXPERT_IO=5 llama-cli -m model.gguf -t 3 ...
```

## Honest limits

- **Cold start, and run-to-run variability.** The first run after memory pressure printed 12.3-18.5, not 20
  (R49). The loss is page residency at the start of a run. Fixing it in the runtime is open. That range
  understates the variability. On 2026-11-14 (R57, same-day control) campaign 1's own app and kit printed
  **11.46 tok/s** on Granite (OLMoE: 11.25), against 20.51 on 2026-11-08. The phone's page cache was
  1.8-2.3 GB that day against 2.2-3.0 GB on the 20.51 day (*device*). The 20.51 is therefore a result under
  a warm, roomy page cache and was not reproduced on the later day; read it as "what the runtime reaches
  when the experts stay resident", not as a number that holds in every phone state.
- **One device, one model.** Everything here is one Snapdragon 888 phone and one Granite file. The goal
  includes that the method generalizes to other models and devices; that is not shown yet. Campaign 2
  ([campaigns/02-25toks-5pct/](../campaigns/02-25toks-5pct/CAMPAIGN.md)) is the next step toward it. It is in
  progress with pre-registered device rounds (second model OLMoE-1B-7B, stock non-abliterated Granite); best
  medians so far are 19.70 tok/s on OLMoE (21.03 when the file was resident before the run) and 17.19 on
  Granite (*device*, R58). Its goal of 25 tok/s is not reached.
  *Correction 2026-11-22: campaign 2 closed on 2026-11-21 with the goal met on OLMoE-1B-7B (27.21 tok/s, *device*, R70) and not on Granite (23.21 tok/s, *device*); the sentence above and the "in progress" wording describe the state at campaign 1's close. Campaign 3 is the further step toward other models.*
- **The metric.** The printed number is llamadart's `decodeTokensPerSec`. Its time includes one final
  decode whose logits are never used, ≈ 3 % of the official number (*estimated*, R48). It was left in, so
  the benchmark's definition did not change.
- **Not scored.** Round 16's second line, which was to split the gap between ramp and faults, was
  unscorable (R49): its reference story ran throttled.
- **Build versions.** The 20.51 was measured on research build 2.2.21+44. The Google Play build carries the
  same configuration: the production build 2.3.0+45 has the same native code (see the paragraph after R49 in
  [reports/03_final.md](../reports/03_final.md)).
  *Correction 2026-11-21: the Google Play build is now 3.0.0+46 (owner). The app offers two runtimes, shown as C1 (campaign 1) and C2 (campaign 2). The sentence above describes the state at campaign 1's close.*
