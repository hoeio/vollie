# R80 result: the no-sub plain Q4_0 dot as a real decode arm (kit r44)

Scored by clyde (lead, `claude-opus-5-5`) on 2026-12-05 against `prereg/R80-q4-nosub-device.md` (`19dd8ab`). Numbers *device* unless
labelled; ratios are arithmetic on *device* values.

- **JSON:** `reports/device/vollie-research-r44-2026-12-05T1937.json`, sha256
  `4b390705cadb872d9ac2049355e47b0f29ef0e815e2134924f67cfae7eafd827`; kit r44, app 1.44.0+44, 19:37:45 to 20:39:31, not stopped early.
- **Parser:** `tools/c3_decode_parse.py` (`7400237678a8…1ecf`, prereg §0), R80 section, unchanged.

## 1. Conditions and voids

Power saving off and charger out in every run; end sha equal on all three files; load path choice A (`CPU_Mapped`, no copy). `q4ns`
marker 0 in every stock run and 1 in every no-sub run. No void: 6 stock and 6 no-sub valid runs per model, three complete quads each.
`avail` 2,636 MB at start. Min A78 cap 1,555 MHz in 31 of 36 claim runs (1,785 in the rest). Battery 28.8 to 30.1 °C. Placement labels
U / UP (reported, not voids). Two Llama-2 runs lost pages during the wait (pos 19 stock 689 MB, pos 27 stock 644 MB) and one read
1,575 MB during decode (pos 17 no-sub, 3.06 tok/s); all valid as written.

## 2. Scores

| # | prediction | P | result | inside |
|---|---|---|---|---|
| N1 | no-sub ÷ stock decode time, median of quad ratios, 0.88 (0.78 to 0.95) on each | 0.45 | Yi **0.956** (0.956 / 0.994 / 0.863), Llama-2 **0.852** (1.182 / 0.827 / 0.852), DeepSeek **0.944** (0.826 / 0.944 / 0.962) | miss (Yi) |
| N2 | `gate` op ratio, median over models, 0.80 (0.68 to 0.92) | 0.55 | 0.948 / 0.837 / 0.850 → **0.850** | hit |
| N3 | TTFT ratio, median over models, 0.80 (0.60 to 1.00) | 0.6 | 0.961 / 0.849 / 0.935 → **0.935** | hit |
| N4 | no-sub tokens equal stock's | 0.95 | text and token ids equal on all three | hit |
| N5 | stock within ±10 % of R79 (5.27 / 4.43 / 4.61) | 0.6 | 5.565 (+5.6 %) / 4.467 (+0.8 %) / 4.702 (+2.0 %) | hit |

Four hits, one miss; Brier 0.15 (*estimated*, arithmetic).

## 3. Decision rule as written

N1 ≤ 0.95 on two models (Llama-2 0.852, DeepSeek 0.944; Yi 0.956 just above) and N4 holds on all three → **the no-sub dot goes onto
choice A's build list**. Switching it on by default in a later build waits for the owner's word.

## 4. Descriptive readings

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| median decode tok/s, stock → no-sub | 5.565 → 6.129 (+10 %) | 4.467 → 5.185 (+16 %) | 4.702 → 5.348 (+14 %) |
| op ratio `gate` / `up` / `down` | 0.948 / 0.952 / 1.005 | 0.837 / 0.839 / 0.877 | 0.850 / 0.852 / 0.878 |
| TTFT stock → no-sub (ms) | 20,455 → 19,652 | 33,156 → 28,163 | 23,089 → 21,582 |

- On Llama-2 and DeepSeek the FFN ops ran at 0.84 to 0.88 of stock, inside Bonnie's band (0.68 to 0.92) and close to Tom's four-thread
  host ratio (0.89 to 0.90). On Yi they ran at 0.95 to 1.00; the reason is not known from this run (same shapes, same cap). It is the
  first question for the next round.
- Quad ratios are noisy (Llama-2 quad 1 is 1.182 because of the pos-17 page loss); the op ratios, from the per-token profile, are the
  steadier reading.
- Against the goal: 6.13 / 5.19 / 5.35 tok/s against 12. No goal claim; P(12 on all three) under 0.001 (judgement, unchanged).

*Correction 2026-12-05 (lead), from `memo-16-work/tom-yi-gap.md` (Tom; reproduced by the lead with `tom_yi_clock.py`): "same cap" in §4
is wrong. Within Yi's decodes the A78 ran at 1,555 or 1,881 MHz, and the fast state fell on 56 % of stock tokens against 30 % of no-sub
tokens. At matched clock Yi's no-sub ÷ stock is gate 0.834 / up 0.837 / down 0.873 / whole token 0.872 at 1,555 (Llama-2 at 1,555:
0.835 / 0.839 / 0.874 / 0.867), and 0.859 / 0.860 / 0.921 / 0.891 at 1,881 (*device*, per-token medians). DeepSeek had the same mix,
weaker (stock 0.38 vs no-sub 0.17 at 1,881). Yi's TTFT at 1,555 alone is about 0.83. Yi's FFN weights are all Q4_0 with Llama-2's shapes
and `q4ns=1` is on every Yi no-sub token: the kernel ran. The scores and the rule outcome stand as written (N1 Yi 0.956 is still a miss);
the gap is a clock-mix artefact of the run order, not a property of Yi. Also: the parser's "min A78 cap" column reads `clk_1hz[6]`
(the X1); the A78 is `[5]`. They moved together this session, so no number changes; the label is to be fixed in a new parser section
with per-clock op ratios, decided in the next pre-registration.*
