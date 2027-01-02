# Campaigns

Vollie is run as a series of **campaigns**. A campaign is one goal, with its own rules, budget, claim rule and
research log. Campaigns never rewrite each other: a finished campaign is frozen (tagged) and the next one is
added beside it.

| # | goal | status | where |
|---|---|---|---|
| 1 | 20 tok/s on a Snapdragon 888 phone, one frozen 7B MoE file (Granite-4.0-H-Tiny), runtime only, quality budget +2 % | **done**: median 20.51 tok/s (*device*, R49). Frozen at commit `686f17d` | the repository root as it is: [README](../README.md), [RULES.md](../RULES.md), [reports/](../reports/README.md), [patches/](../patches/README.md), [models/](../models/) |
| 2 | 25 tok/s on the same phone, a 7B-class model, runtime only, quality budget +5 % | **closed (owner, 2026-11-21)**: goal met on OLMoE-1B-7B, not on Granite-4.0-H-Tiny. OLMoE b5 num + touch median **27.21 tok/s**, 1 of 10 runs below 25.0 (*device*, R70; power saving off, deep-sleeping list on, warm start); Granite num 23.21 tok/s, 10 of 10 below 25.0 (*device*). Result: [CAMPAIGN.md](02-25toks-5pct/CAMPAIGN.md), state: [STATUS.md](02-25toks-5pct/STATUS.md) *Correction 2026-11-22: this row said "in progress" (device rounds R52 to R68, 25 tok/s not claimed) until the owner closed campaign 2 on 2026-11-21.* | [02-25toks-5pct/](02-25toks-5pct/CAMPAIGN.md) |
| 3 | 12 tok/s on **each** of three dense 7B-class models of different families (Yi-1.5-6B-Chat, Llama-2-7b-chat, DeepSeek-LLM-7B-chat), file not changed (used freely), quality budget +5 % | **open, research (Amendment 1, owner, 2026-11-21)**: R92 (2026-12-27) closed CPU column skipping for good; its decode part (moving GPU share, KV kept out of swap) was not measured because of a fault in our code. Latest scored round R93 (2027-01-01, that decode part with a repaired kit: lane with fixed share ÷ today 1.098 / 1.053 / 1.064 at equal CPU clock, no line passed or killed, quality gate not run). Next: R94 (is the main thread's wait caused by the GPU driver's helper threads?), pre-registered, kit r60 uploaded, phone run not reported yet. R90 (2026-12-27: repaired CPU + GPU lane faster than today on all three, F / T 1.103 / 1.083 / 1.231, line neither passed nor killed, quality gate not run). R89 (2026-12-26: spin joins 30 us pass; CPU + GPU lane decode slower than today, Yi 0.551). R88 (2026-12-25, model-free probe: flag joins 56.6 us pass; CPU second column 1.72 passes its line but prices width 2 below today; GPU second column not measured). Best measured decode 7.55 / 6.44 / 6.53 tok/s (R86, b1s, medians of 6), stock 6.24 / 4.67 / 4.75 (R73b), Yi / Llama-2 / DeepSeek (*device*, different days). Column skipping is closed on CPU and GPU (R84, R86, R87). No known combination reaches 12 on all three, best P 0.005 (judgement, memo-34); the owner keeps the goal. Served files public on HF `HoeioUser/vollie3`. State: [STATUS.md](03-dense15-5pct/STATUS.md), goal: [CAMPAIGN.md](03-dense15-5pct/CAMPAIGN.md), summary: [root README](../README.md#campaign-3-in-brief) *Updated 2027-01-02: this row said "a round on the main thread's wait is proposed"; true until R94 was pre-registered (2027-01-01). Updated 2026-12-27: this row said "P 0.0005 to 0.001 (judgement, memo-33)" and "Next: R89"; true until R89, R90 and memo-34. Updated 2026-12-25: this row said "latest device round R83 ... main line B16 ... stack Z5"; true until R84 to R88. Updated 2026-12-17: this row said "latest device round R81 ... research base ... width-2 lookahead; best stack X1s 11.68 / 10.80 / 10.87 ... (memo-20) ... memo-21"; true until memo-22 to memo-25 and R83. Updated 2026-12-13: this row said "latest scored round R73b ... Next R79 ... P(all three at 12) under 0.001 ... GPU-lane work ended by the owner on 2026-11-26"; true until R79 to R81 and the owner's reopening of the GPU lane as the base (2026-12-08). Updated 2026-12-04: this row said "probes only (R69, R72, R74 to R77; no decode round); latest scored R77 (4-7 cells void, no rule fires, D1 hit, *device*); next R73 ... on kit r40" and estimates "choice A 6.73 / 6.13 / 5.88, arm A' with UD 8.08 / 6.94 / 7.51 tok/s (*estimated*); P about 0.002"; true until R73b and memo-15. Updated 2026-11-30: this row said "R73 held" and listed R69 to R76. Updated 2026-11-27: this row said "15 tok/s (first goal)" and "R72 ... scoring pending". Correction 2026-11-22 (kept): it said "R69 device probe pre-registered 2026-11-19, not run" and a goal of 15 tok/s only; true until R69 ran on 2026-11-22 and Amendment 1 (2026-11-21) set 12 tok/s on three models.* | [03-dense15-5pct/](03-dense15-5pct/CAMPAIGN.md) |

## Principles shared by every campaign

[COMMON_RULES.md](COMMON_RULES.md). Campaign 1's full rules stay in [../RULES.md](../RULES.md), unchanged.

## How a campaign is laid out

```
campaigns/<nn>-<name>/
  CAMPAIGN.md      goal, budget accounting, claim rule, status, open decisions
  candidates.md    which models are in or out, and why (with sources)
  feasibility.md   the arithmetic behind the goal (labelled estimates)
  prereg/          one file per pre-registered round (TEMPLATE.md)
  reports/         the campaign's R-log (one "### R<n>" heading per entry, numeric order)
  results.csv      one row per result (schema in the campaign folder)
```

## Pre-registration is proven by git

A round's prediction, pass rule and kill rule are written into `prereg/` and **committed before the device run**,
then tagged `prereg-R<n>`. The commit time is the evidence that it was written first. A result is scored against
that commit as written, misses included. If a rule has to change, a new file and a new tag are made; the old
ones stay.

## What does not move

Files of finished campaigns are not moved or renamed: the R-log and the docs link to them by path. New work goes
into new files.
