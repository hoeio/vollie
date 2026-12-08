# R81 result: the memo-17 switches (H1, K1, KV1) on top of no-sub (kit r45)

Scored by clyde (lead, `claude-opus-5-5`) on 2026-12-08 against `prereg/R81-m17-switches-device.md` (tag `prereg-R81`). Numbers
*device* unless labelled; ratios are arithmetic on *device* values.

- **JSON:** `reports/device/vollie-research-r45-2026-12-08T1445.json`, sha256
  `9d52f16a2c64598fcf8fff5d200e98bebef2feb1d1ca0f071a817f310b8f217d`; kit r45, app 1.45.0+45, 14:45:35 to 15:47:31, not stopped early.
- **Parser:** `tools/c3_decode_parse.py` (`b495e39c…1f70`, equal to prereg §0), R81 section, unchanged, run on the laptop.

## 1. Device state, protocol and voids

- **Build:** the JSON carries kit r45, app 1.45.0+45, CPU module `3955a352…2b98`, `libllama.so` `ba83e3f8…09fa` and app patch 0015
  `5fb1b9e4…dd1e`, all equal to §0. The APK hash itself is not in the JSON; the owner downloaded the uploaded r45 (HF rev `e6eb81ee`,
  sha checked by the lead at upload). No APK void.
- **Conditions:** power saving off at start and end; charger out in every run (void echoes: none); deep-sleeping list on; storage
  internal; load path choice A (`CPU_Mapped`, no copy) on all three; end sha256 equal on all three files. Battery 49 % → 11 % over the
  session (not a void). `unmatched_lines` 0.
- **Order:** 2 warm-ups per model, then 12 gated runs in three ABBA quads (Yi B M M B / M B B M / B M M B; Llama-2 M B B M / B M M B /
  M B B M; DeepSeek as Yi), fixed 60 s rest, touch and hold in every gated run. As written.
- **Markers:** base `q4ns 1, h1 0, kv1 0`; m17 `q4ns 1, h1 1, kv1 32` (DeepSeek 30) in every valid run. No marker void.
- **K1 lock lines:** one per m17 run, none in base runs; all `fails=0 rc=0 errno=0 unlock_rc=0`. Locked KV: Yi 6.55 MB (188 rows),
  Llama-2 60.8 MB (218 rows), DeepSeek 49.2 MB (188 rows); lock 3.5 to 3.9 / 30.6 to 35.4 / 24.3 to 29.5 ms. `RLIMIT_MEMLOCK` 64 MiB.
- **Clock:** A78 cap (`clk_1hz[5]`) 1,555 MHz minimum in every gated run. Decode tokens 2 to 32 at 1,555: Yi base 0.83 / m17 1.00 (parser
  **flag**: shares differ by more than 0.15; the base arm had the faster clock, so it favours base), Llama-2 0.92 / 1.00, DeepSeek
  0.97 / 0.98.
- **Voids:** none. 6 base and 6 m17 valid runs per model, three complete quads each. Page losses during the wait (Yi pos 9 881 MB, 13
  924 MB; Llama-2 pos 22 931 MB, 28 556 MB; DeepSeek several 86 to 653 MB) are not voids (§3.1).

## 2. Scores

| # | prediction | P | result | inside |
|---|---|---|---|---|
| M1 | m17 ÷ base decode time, median of quad ratios, 0.95 (0.88 to 1.00) on each | 0.5 | Yi **0.946** (0.946 / 0.896 / 0.954), Llama-2 **1.130** (1.178 / 0.975 / 1.130), DeepSeek **1.155** (1.173 / 1.155 / 0.909) | miss (Llama-2, DeepSeek) |
| M2 | `head` ratio at 1,555, median over models, 0.80 (0.70 to 0.92) | 0.6 | 0.726 / 0.731 / 0.734 → **0.731** | hit |
| M3 | `fa` ratio at 1,555: Yi 0.45 (0.30 to 0.65); Llama-2, DeepSeek 0.80 (0.65 to 0.95) | 0.55 | Yi **0.422**, Llama-2 **0.922**, DeepSeek **0.930** | hit |
| M4 | token-1 excess ratio m17 ÷ base ≤ 0.5, Llama-2 and DeepSeek | 0.4 | Llama-2 (730.2 − 173.2) ÷ (420.9 − 177.9) = **2.29**; DeepSeek (195.4 − 173.0) ÷ (303.0 − 179.3) = **0.18** | miss (Llama-2) |
| M5 | m17 tokens equal base's | 0.95 | text and token ids equal on all three | hit |
| M6 | every m17 lock line fails=0 | 0.6 | 18 of 18 lines fails=0 | hit |

Four hits, two misses. Brier (0.25 + 0.16 + 0.2025 + 0.16 + 0.0025 + 0.16) ÷ 6 = **0.16** (*estimated*, arithmetic).

M4's "median graph" is the parser's median per-token graph time over all clocks; with the 1,555 rows instead (178.2 / 173.2, 179.5 /
173.0) the ratios are 2.30 and 0.18. Same score.

## 3. Decision rules as written

- **Set:** M1 ≤ 0.98 on Yi only (one model), so not onto the list. M1 ≥ 1.00 on two models (Llama-2 1.130, DeepSeek 1.155) → **the set is
  closed.** H1, K1 and KV1 are not adopted.
- **Per switch:** not applied (the set did not go onto the list). For the record only: H1 `head` 0.726 / 0.731 / 0.734, KV1 `fa` 0.422 /
  0.922 / 0.930, K1 token-1 excess ratio 0.40 / 2.29 / 0.18 (Yi: (156.2 − 147.9) ÷ (178.7 − 157.7)); none ≥ 0.97 on two models.
- **Bug:** M5 holds on all three; no bug.
- **Flag:** Yi flagged (clock shares 0.83 / 1.00). M1 Yi scored as written (0.946); at 1,555 alone the whole-token ratio is 0.931.

## 4. Descriptive readings (not scores)

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| median decode tok/s base → m17 (all valid runs) | 5.923 → 6.374 | 5.133 → 4.881 | 5.114 → 5.441 |
| per-token graph at 1,555, base → m17 (ms) | 158.8 → 147.9 (0.931) | 178.2 → 173.2 (0.971) | 179.5 → 173.0 (0.964) |
| `head` / `fa` per token, base → m17 (µs, all clocks) | 11,869 → 8,642 / 6,284 → 2,692 | 5,944 → 4,347 / 8,108 → 7,508 | 19,040 → 13,977 / 6,579 → 6,122 |
| gate / up / down ratio at 1,555 | 0.976 / 0.975 / 0.976 | 0.977 / 0.984 / 0.982 | 0.992 / 0.992 / 0.994 |
| TTFT m17 ÷ base | 1.000 | 1.023 | 1.015 |
| m17 runs with token 1 > 1 s | 0 of 6 | 3 of 6 (2,142 / 1,167 / 2,287 ms) | 2 of 6 (2,182 / 2,943 ms) |

- **Why M1 missed.** On Llama-2 and DeepSeek the m17 loss is entirely in token 1. Five of the twelve m17 runs on these two models stalled
  1.2 to 2.9 s on the first decode graph with 5,000 to 10,000 major faults; tokens 2 to 32 of the same runs ran at 171 to 182 ms, as in
  every other run. Base runs had more token-1 major faults (Llama-2 17,000 to 20,000) at 290 to 510 ms, so the count alone is not the
  cost; the stalled runs' faults went to storage (next sentence). No base run (18 of 18) and no Yi m17 run had a token 1 over 0.8 s. The stalled runs read 150 to 2,270 MB from storage
  over the run (`inblock`), against at most 451 MB in any base run. In the m17 runs without a stall, token 1 was faster than base (Llama-2
  250 to 293 ms against 286 to 513; DeepSeek 181 to 204 against 240 to 785), which is K1 doing what it was built for.
- **Cause: not known from this run.** K1 is the only switch that touches memory, and the stall appears only where its lock is large
  (49 to 61 MB, close to the 64 MiB limit, about 2,000 `mlock` calls per run) and not on Yi (6.5 MB). That is a hypothesis, not a
  measurement. H1 and KV1 are compute-only and their per-op readings are steady across runs.
- **What generalised and what did not.** H1 cut the head dot to 0.73 of base on all three models (Q6_K head on each), above memo-17's
  centre (0.80). KV1 cut flash attention to 0.42 on Yi (GQA, 4 KV heads) and to 0.92 to 0.93 on the two MHA models (Bonnie's model-shape
  split held, both inside their bands). The FFN ops moved 1 to 2 % at matched clock in m17 (not a target; likely the smaller cache
  footprint after the head and attention changes, not tested). K1 did not generalise: it helped token 1 on Yi and DeepSeek when no stall
  happened, and it coincided with 1 to 3 s stalls on both MHA models.
- **Against memo-17.** Expected per-token cuts −6 / −3 / −5 ms (*estimated*); seen −10.9 / −5.0 / −6.5 ms at 1,555 (*device*). Expected
  6.4 / 5.4 / 5.6 tok/s; seen 6.37 / 4.88 / 5.44 (median of runs, token-1 stalls included).
- **Against the goal.** 6.4 / 5.1 / 5.4 tok/s at best against 12. No goal claim; P(12 on all three) under 0.001 (judgement, unchanged).

## 5. Options for the owner

1. **Record the closure as written** (no switch adopted; choice A's build list stays at no-sub). Required in any case.
2. **Diagnose the token-1 stall from this JSON, host only (Tom, no phone):** per-run fault and read timing around the K1 lock, zram and
   page-cache counters. Cheap; it says whether K1 is the cause.
3. **A new round R82 with H1 + KV1 only (no K1)**, under a new pre-registration. This re-tests two switches of a closed set, and its reason
   (the stall sits where only K1 acts) is a reading made after the data; the new round would carry its own bands and kill line. Expected
   at its centre about +7 / +3 / +4 % per token (*estimated*, from the 1,555 rows above), about 62 min on the phone.
4. **Stop the non-FFN line** and keep the campaign's verdict (12 tok/s out of reach) as it stands.

Lead's recommendation: 1 and 2 now; 3 only if the owner wants the few per cent, after 2.
