# Vollie: how fast can an LLM run on a 2021 phone CPU?

Vollie asks one question: **how fast can a 7B-class LLM run on an old phone CPU if only the runtime changes?** The
model file is not changed, quality stays inside a perplexity budget set before the work, and every speed number
is measured on the phone (a Samsung Galaxy Z Flip 3, Snapdragon 888, 8 GB).

This repository holds the experiment: patches for llama.cpp, the tools that check them, and the log of every
measurement, failures included. [Vollie on Google Play](https://play.google.com/store/apps/details?id=com.insaneutils.vollie)
is the Android app that runs the work, so you can try it on your own phone. The app's source code is not in this
repository.

## Results at a glance

The work runs in **campaigns**: one goal each, with its own rules, budget and log. A finished campaign is frozen
and never rewritten.

| # | goal | result |
|---|---|---|
| 1 | 20 tok/s on one 7B mixture-of-experts file (Granite-4.0-H-Tiny), perplexity budget +2 % | **Met.** Median **20.51 tok/s** (*device*, R49). *Correction 2026-12-27:* the 9.4 for stock llama.cpp once shown beside it came from another day (R25), so the factor of about 2.2 does not hold. Measured in one session, interleaved: Vollie **22.89** against stock **17.21** tok/s, **1.33 times** (*device*, [R91](campaigns/03-dense15-5pct/reports/R91-result.md)). Speed depends on the phone's state (11.46 on 2026-11-14, R57), see [Honest limits](#honest-limits). [Full write-up](docs/campaign-1.md) |
| 2 | 25 tok/s on a 7B-class model, budget +5 % | **Met on OLMoE-1B-7B, not on Granite.** OLMoE median **27.21 tok/s** (*device*, R70) against 23.68 for stock under the same conditions (R71); Granite 23.21. Closed 2026-11-21. [CAMPAIGN.md](campaigns/02-25toks-5pct/CAMPAIGN.md) |
| 3 | 12 tok/s on **each** of three dense 7B-class models (Yi-1.5-6B-Chat, Llama-2-7b-chat, DeepSeek-LLM-7B-chat), budget +5 % | **Open, research; the goal is not met.** Best measured decode 7.55 / 6.44 / 6.53 tok/s (*device*, R86). Splitting the work between CPU and GPU is 1.098 / 1.053 / 1.064 times the same decode run beside it in the latest round (*device*, R93), but under that round's line of 1.10, and its quality gate has not run. No known combination of methods reaches 12 on all three (*estimated*). [Where it stands](#campaign-3-in-brief) |

Numbers carry a label: *device* = measured on the phone through the app; *host* = measured on a laptop (Apple M4),
relative or machine-independent only; *estimated* = arithmetic, not a measurement.

### Start here

| you want to | go to |
|---|---|
| try it on your phone, or send a report from another phone | [Run it on your phone](#run-it-on-your-phone) |
| see how 20.51 tok/s was reached | [docs/campaign-1.md](docs/campaign-1.md), then [docs/overview.md](docs/overview.md) |
| follow campaign 3 as it happens | [Campaign 3 in brief](#campaign-3-in-brief), then its [STATUS.md](campaigns/03-dense15-5pct/STATUS.md) |
| check the claims on a laptop | [Reproduce](#reproduce) |
| continue the research (a person or an AI session) | [CLAUDE.md](CLAUDE.md), then the campaign's STATUS.md |

## Campaign 3 in brief

Source for every number: [STATUS.md](campaigns/03-dense15-5pct/STATUS.md) and the
[memo index](campaigns/03-dense15-5pct/reports/README.md). State as of 2027-01-02.

- **Goal** (owner, 2026-11-21): 12 tok/s, median of 10 plain runs, on each of the three models; all three must pass.
  Perplexity at most +5 % over each file's stock. It was lowered from 15 tok/s; that was the owner's decision, not a result.
- **Measured on the phone:**
  - R73b (2026-12-03), stock llama.cpp: **6.24 / 4.67 / 4.75 tok/s** (Yi / Llama-2 / DeepSeek, *device*).
  - R80 (2026-12-05), a bit-identical Q4_0 dot product without a subtraction step ("no-sub"), against stock in the
    same session: 5.57 → **6.13**, 4.47 → **5.19**, 4.70 → **5.35 tok/s** (*device*). Adopted; on by default from the next build.
  - R81 (2026-12-08): three more switches on top (a leaner head, a KV lock, a q8_0 attention loop) were slower on
    two models and closed by rule.
- **The bottleneck** ([bottlenecks-2026-12-08](campaigns/03-dense15-5pct/reports/bottlenecks-2026-12-08.md),
  *estimated*): one token at a time is limited by reading the weights. Even at the phone's full read rate, stock
  files top out near 8.5 / 7.4 / 7.4 tok/s. 12 tok/s would need each token to read only 59 to 69 % of today's bytes.
- **Since then** (host work, 2026-12-08 to 2026-12-13): the owner reopened the CPU + GPU lane, and the work tried
  methods that produce more tokens per pass ([memo-21](campaigns/03-dense15-5pct/reports/memo-21-tokens-per-pass.md)).
  A draft layer trained on openly licensed text reached 0.5343 first-token agreement on Llama-2 against a 0.55 line
  (*host*, T24), so it failed as written. A longer run (T25) was stopped and discarded by the owner (2026-12-13), and
  the draft family was set aside (memo-22). It came back into scope for research on 2026-12-25 (owner).
- **Reading fewer bytes per token did not work on this phone** (2026-12-16 to 2026-12-25). Skipping the weight columns whose
  inputs are near zero stays inside the quality budget (*host*), but the processors give back too much of the saving:
  the CPU and GPU kernels that skip columns missed their pass lines in [R84](campaigns/03-dense15-5pct/reports/R84-result.md), [R86](campaigns/03-dense15-5pct/reports/R86-result.md) and
  [R87](campaigns/03-dense15-5pct/reports/R87-result.md) (*device*). A 3-bit copy of the weights raised perplexity 1.43× on Yi (*host*) and was dropped. A later 3-bit form that protects 64 columns came to 1.059 / 1.039 / 1.042 (*host*, 40 chunks, memo-34): still over the budget on Yi.
- **R86 (2026-12-24), the best decode so far:** **7.55 / 6.44 / 6.53 tok/s** (*device*, medians of 6) with a faster bit-identical dot
  product, b1s. Its gain over no-sub was too small to pass the round's line. Not comparable run for run with R80, which was another day.
- **R87 and R88 (2026-12-25), parts for sharing the work between CPU and GPU:** the GPU's copy of the weights stays in memory on all
  three models, and a done flag written by the GPU brings the cost of joining the two results to 56.6 µs, from 254 to 356 µs
  (*device*, [R88](campaigns/03-dense15-5pct/reports/R88-result.md)). That flag cell passed by a small margin, in one run.
- **Producing two tokens per pass** was priced again after R88: on the CPU alone it would be slower than today, and beside the GPU it
  would need better guesses on all three models than we have measured (*estimated*). On the GPU itself the second token costs only 1.27 times the first (*device*, R89), which does not change that conclusion.
- **R89 (2026-12-26), the first real decode with the matrix rows split between CPU and GPU:** slower than today on all three models (Yi 4.58 against
  7.45 tok/s, *device*; the other two did not pass the memory gate). The join itself is fast (30 µs). Late CPU work and pages lost during the
  prompt took the gain ([R89](campaigns/03-dense15-5pct/reports/R89-result.md)).
- **R90 (2026-12-27), the same split after a repair:** now faster than today's decode on all three, 7.34 / 6.66 / 6.55 against 7.45 / 5.97 / 5.73 tok/s (*device*, medians; median ratio of paired runs
  1.103 / 1.083 / 1.231, because the phone's clock changed between runs). It did not pass its line, and its quality gate has not run, so it is not a campaign result ([R90](campaigns/03-dense15-5pct/reports/R90-result.md)).
- **What limited that split in R90:** the phone switches between a slow and a fast clock state. With the GPU at 443 MHz its share of the rows is too large and the CPU
  waits 14 to 28 ms per token; at 676 MHz and above it waits 1 to 4 ms (*device*, R90). At equal CPU clock (1,555 MHz) the split is 1.09 / 1.13 / 1.16 times today's decode.
- **R92 (2026-12-27):** skipping columns on the CPU is closed for good; the repaired kernel is slower than the plain one (*device*). The decode part (a GPU share that follows the GPU's
  speed, KV cache kept out of swap) was not measured: a fault in our code broke the round after the first model ([result](campaigns/03-dense15-5pct/reports/R92-result.md)).
- **R93 (2027-01-01), that decode part again with a repaired kit:** the split is faster than today's decode on all three, 1.098 / 1.053 / 1.064 times at equal CPU clock (*device*), but under the
  line of 1.10, and its quality gate has not run. Nothing passed and nothing was dropped. On Llama-2 and DeepSeek the main thread waits about 13 ms per token for its own core, twice as long as in
  R90; who takes the core is not known yet ([result](campaigns/03-dense15-5pct/reports/R93-result.md)).
- **Next, R94:** tests one suspect, helper threads of the phone's graphics driver. The round is pre-registered and its kit is ready; the phone run has not been reported yet. It is not expected to reach 12
  ([pre-registration](campaigns/03-dense15-5pct/prereg/R94-helper-threads.md)).
- **Odds:** the latest joint round found no combination that reaches 12 on all three; the best one has P = 0.005 (judgement, [memo-34](campaigns/03-dense15-5pct/reports/memo-34-road-to-12.md)).
  The owner keeps the goal at 12.

## Run it on your phone

1. Install [Vollie from Google Play](https://play.google.com/store/apps/details?id=com.insaneutils.vollie). The app
   offers two runtimes, C1 (campaign 1) and C2 (campaign 2).
2. In Settings, run **Optimize for this phone** for a quick speed test, or **Run research kit** for the full
   measurement (about 9 to 35 minutes, no settings to change).
3. The kit ends with **Copy research results**, one JSON report on the clipboard. Read it with
   `python3 -I tools/research_parse.py <report.json> --official` and compare it with the Z Flip 3's raw reports in
   [reports/device/](reports/device/).

Steps and how to read the numbers: [docs/run-on-your-phone.md](docs/run-on-your-phone.md).

**If you run the research kit on a different phone, please send the report.** Every result here comes from one
phone; reports from other devices are the evidence we cannot produce ourselves. Attach the JSON file, with your
phone's model name and Android version, to a new issue at **<https://github.com/hoeio/vollie/issues>**. What to
include: [docs/run-on-your-phone.md](docs/run-on-your-phone.md#share-your-result).

## How the work is done

- **Rules first.** Each campaign's goal, quality budget and claim rule are written before the work:
  [COMMON_RULES.md](campaigns/COMMON_RULES.md) for every campaign, [RULES.md](RULES.md) for campaign 1.
- **Pre-registered rounds.** A round's prediction, pass rule and kill rule are committed and tagged before the phone
  run, then scored as written, misses included ([how](campaigns/README.md#pre-registration-is-proven-by-git)).
- **Quality gate.** wikitext-2 perplexity with `llama-perplexity` ([tools/ppl.sh](tools/ppl.sh)). Changes that do not spend the
  budget must be bit-identical: per-chunk perplexity equal to the last digit.
- **What did not work stays on the record:** speculative decoding on campaign 1's model, early exit, OpenCL on the
  Adreno 660 (always below the CPU), and more, each with numbers in [docs/negative-results.md](docs/negative-results.md).

## Reproduce

`tools/reproduce.sh` builds llama.cpp at the pinned base with the patches, downloads the model (sha256-checked) and
wikitext-2, and checks campaign 1's runtime knobs for bit-identity and the perplexity gate on a laptop, no phone
needed. The Android build steps and what the script does and does not check are in
[docs/campaign-1.md](docs/campaign-1.md#reproduce).

## Honest limits

- **One phone.** Every *device* number comes from one Snapdragon 888 phone. Whether the methods carry to other
  phones is not shown yet.
- **Phone state moves the number.** Campaign 1's 20.51 tok/s was measured with a warm, roomy page cache. On
  2026-11-14 the same app and kit printed 11.46 tok/s on that model, with 1.8 to 2.3 GB of page cache against
  2.2 to 3.0 GB on the 20.51 day (*device*, R57). Cold starts printed 12.3 to 18.5 (R49).
- **The metric.** The printed number is llamadart's `decodeTokensPerSec`, which includes one final decode whose
  output is never used, about 3 % of the official number (*estimated*, R48). It was left in so the benchmark did not change.
- **Campaign 3's goal is likely out of reach,** by the project's own estimates above. The campaign stays open and
  records that rather than moving the goal.

Campaign 1's full list: [docs/campaign-1.md](docs/campaign-1.md#honest-limits).

## Where things are

| path | what |
|---|---|
| [campaigns/](campaigns/README.md) | the campaign index, shared rules, and the goal, status, pre-registrations and logs of campaigns 2 and 3 |
| [docs/](docs/README.md) | campaign 1's write-up, overview, findings, levers, negative results, knobs, glossary, and how to run it on your phone |
| [reports/](reports/README.md) | campaign 1's research log, with a one-line verdict per R-number; raw device JSON in [reports/device/](reports/device/) |
| [patches/](patches/README.md) | llama.cpp and llamadart patches with their pinned `BASE` files |
| [tools/](tools/README.md) | `reproduce.sh`, `ppl.sh` (quality gate), `research_parse.py` (device JSON parser), benchmarks and checks |
| [android/](android/), [runtime/dart/](runtime/dart/) | build the module for Android; app-side helpers |
| [models/](models/) | how each served GGUF was made |
| [CLAUDE.md](CLAUDE.md), [RULES.md](RULES.md) | hand-off for a new session; campaign 1's rules |

The app's APKs and the host logs that the R-log cites as `lab/...` are not in this repository.

## How AI is used in this project

The owner sets the goals, decides, and runs everything that needs hardware: the phone benchmarks and the
full-set perplexity runs on a laptop. AI sessions (Claude Code, with five role-based subagents named clyde,
bonnie, ebony, tom and annie in [CLAUDE.md](CLAUDE.md)) write patch and kernel code, scripts, analysis, the R-log and the
commits. 603 of the 614 commits on `main` (as of 2027-01-02) name Claude as author or co-author; most of them carry the owner's git identity as author. AI cannot
measure speed, so no *device* number comes from an AI session, and predictions are written before runs and
scored as written. Questions go to woobin3069@gmail.com.

## License

MIT (see [LICENSE](LICENSE)), like llama.cpp and llamadart, which the patches apply to.
