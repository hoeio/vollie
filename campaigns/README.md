# Campaigns

Vollie is run as a series of **campaigns**. A campaign is one goal, with its own rules, budget, claim rule and
research log. Campaigns never rewrite each other: a finished campaign is frozen (tagged) and the next one is
added beside it.

| # | goal | status | where |
|---|---|---|---|
| 1 | 20 tok/s on a Snapdragon 888 phone, one frozen 7B MoE file (Granite-4.0-H-Tiny), runtime only, quality budget +2 % | **done**: median 20.51 tok/s (*device*, R49). Frozen at commit `686f17d` | the repository root as it is: [README](../README.md), [RULES.md](../RULES.md), [reports/](../reports/README.md), [patches/](../patches/README.md), [models/](../models/) |
| 2 | 25 tok/s on the same phone, a 7B-class model, runtime only, quality budget +5 % | **closed (owner, 2026-11-21)**: goal met on OLMoE-1B-7B, not on Granite-4.0-H-Tiny. OLMoE b5 num + touch median **27.21 tok/s**, 1 of 10 runs below 25.0 (*device*, R70; power saving off, deep-sleeping list on, warm start); Granite num 23.21 tok/s, 10 of 10 below 25.0 (*device*). Result: [CAMPAIGN.md](02-25toks-5pct/CAMPAIGN.md), state: [STATUS.md](02-25toks-5pct/STATUS.md) *Correction 2026-11-22: this row said "in progress" (device rounds R52 to R68, 25 tok/s not claimed) until the owner closed campaign 2 on 2026-11-21.* | [02-25toks-5pct/](02-25toks-5pct/CAMPAIGN.md) |
| 3 | 12 tok/s on **each** of three dense 7B-class models of different families (Yi-1.5-6B-Chat, Llama-2-7b-chat, DeepSeek-LLM-7B-chat), file not changed (used freely), quality budget +5 % | **open, research (Amendment 1, owner, 2026-11-21)**: latest scored round R73b (kit r42, 2026-12-03), the first valid choice-A stock decode: 6.24 / 4.67 / 4.75 tok/s for Yi / Llama-2 / DeepSeek, medians of 10 (*device*), against 12. Residency (R78, *device*): with touch on, 0 MB lost per wait, so a fixed 60 s rest is used. Next R79 (kit r43: R1 on the plain path in real decode, T1 K1 `down` cell), pre-registered, waiting for the owner's run; no R79 result exists. Best reachable 6.6 / 4.9 / 5.0 tok/s capped, 7.3 / 5.9 / 6.3 uncapped (*estimated*, memo-15); goal line 83.3 ms per token; P(all three at 12) under 0.001 (judgement). Served files public on HF `HoeioUser/vollie3`; GPU-lane work ended by the owner on 2026-11-26. State: [STATUS.md](03-dense15-5pct/STATUS.md), goal: [CAMPAIGN.md](03-dense15-5pct/CAMPAIGN.md), summary: [root README](../README.md#campaign-3-in-brief) *Updated 2026-12-04: this row said "probes only (R69, R72, R74 to R77; no decode round); latest scored R77 (4-7 cells void, no rule fires, D1 hit, *device*); next R73 ... on kit r40" and estimates "choice A 6.73 / 6.13 / 5.88, arm A' with UD 8.08 / 6.94 / 7.51 tok/s (*estimated*); P about 0.002"; true until R73b and memo-15. Updated 2026-11-30: this row said "R73 held" and listed R69 to R76. Updated 2026-11-27: this row said "15 tok/s (first goal)" and "R72 ... scoring pending". Correction 2026-11-22 (kept): it said "R69 device probe pre-registered 2026-11-19, not run" and a goal of 15 tok/s only; true until R69 ran on 2026-11-22 and Amendment 1 (2026-11-21) set 12 tok/s on three models.* | | [03-dense15-5pct/](03-dense15-5pct/CAMPAIGN.md) |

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
