# Decode bottlenecks on the no-sub base, 2026-12-08

- **Author / date:** clyde (lead, `claude-opus-5-5`), 2026-12-08. Owner's request of the same day: "현재 병목 5가지를 뽑아주고 미치는
  영향을 계산해주세요". No new research round, no build, nothing run on the phone.
- **Source:** R81's base arm (no-sub on, the adopted default; 6 valid runs per model), `reports/device/vollie-research-r45-2026-12-08T1445.json`
  (`9d52f16a…217d`). Per-op times are medians over decode tokens 2 to 32 at A78 1,555 MHz (155 / 172 / 181 tokens), read with the
  parser's own token reader (`tools/c3_decode_parse.py`, `toks81`). Context: R80-result, R81-result, memo-11 (read rate), memo-16, memo-17.
- **Labels:** per-op ms, token times and the read rate R = 29.9 GB/s are *device*. Byte counts are *estimated* from tensor shapes (their
  sum matches memo-11's body bytes 3.11 / 3.64 / 3.42 GB). Every gain, floor and tok/s below is *estimated* (arithmetic shown).
  Order everywhere: Yi / Llama-2 / DeepSeek.

## 1. Where a token goes (base arm, *device*)

| ms per token at 1,555 MHz | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| FFN gate + up + down (Q4_0, no-sub) | 106.2 (66.9 %) | 106.1 (59.5 %) | 99.1 (55.2 %) |
| attention projections q/k/v/o (`mmrest`, Q4_0) | 30.5 (19.2 %) | 53.3 (29.9 %) | 49.8 (27.7 %) |
| head (Q6_K) | 11.9 (7.5 %) | 5.9 (3.3 %) | 19.0 (10.6 %) |
| flash attention (q8_0 KV) | 6.4 (4.0 %) | 8.1 (4.5 %) | 6.6 (3.7 %) |
| other ops + GLU | 2.8 (1.8 %) | 3.8 (2.1 %) | 3.6 (2.0 %) |
| **graph per token (median)** | **158.8** | **178.2** | **179.5** |
| metric ms per token (1000 ÷ median decode tok/s 5.923 / 5.133 / 5.114) | 168.8 | 194.8 | 195.5 |
| metric − graph: token-1 excess ÷ 32 / the rest | 3.6 / 6.4 | 6.7 / 9.9 | 7.0 / 9.0 |

Shares are of the graph median; per-op medians do not add exactly to it. "The rest" of the metric gap is mostly the unused 32nd decode
graph (memo-17: 5.0 to 5.7 ms per metric token, kept by owner decision in campaign 2) plus token-time spread above the median.

**Memory floor.** Weight bytes per token (*estimated*): FFN 2.435 / 2.435 / 2.283 GB, projections 0.679 / 1.208 / 1.132 GB, head
0.215 / 0.108 / 0.344 GB; total 3.33 / 3.75 / 3.76 GB. At R = 29.9 GB/s the graph cannot go under 111.3 / 125.4 / 125.7 ms (8.98 / 7.97 /
7.95 tok/s graph only). The Q4_0 ops run at 22.3 to 23.0 GB/s and the head at 18.1 GB/s effective, about 75 % and 60 % of R, so all
three models sit about 47 / 53 / 54 ms above the floor at 1,555 MHz.

## 2. The five bottlenecks, ranked by ms per token at stake

Gain arithmetic: new tok/s = 1000 ÷ (metric ms − saving). "Halved" takes half of the component's time. "To floor" takes the component
down to its bytes ÷ R.

| # | bottleneck | ms at stake | share of graph | if halved: ms → tok/s | to floor: ms → tok/s | runtime-only? |
|---|---|---|---|---|---|---|
| 1 | FFN mat-vecs | 106.2 / 106.1 / 99.1 | 67 / 60 / 55 % | −53.1 → 8.64; −53.0 → 7.05; −49.6 → 6.85 | −24.8 → 6.94; −24.7 → 5.88; −22.8 → 5.79 | to floor only: halving needs fewer bytes than the frozen file has (floor 81.4 / 81.4 / 76.3 ms) |
| 2 | attention projections | 30.5 / 53.3 / 49.8 | 19 / 30 / 28 % | −15.2 → 6.51; −26.6 → 5.95; −24.9 → 5.86 | −7.8 → 6.21; −12.9 → 5.50; −11.9 → 5.45 | as #1 (floor 22.7 / 40.4 / 37.9 ms) |
| 3 | A78 clock state (capped at 1,555; 2,419 is the hardware maximum) | 13.7 / 22.1 / 31.3 (1,555 → 2,227 rows) | cross-cutting | all tokens at 2,227: → 6.45; 5.79; 6.09 | n/a | no: the governor's cap; "fix it in the runtime, never in the phone" |
| 4 | outside the graph: token 1 + 32nd graph + spread | 10.0 / 16.6 / 16.0 | n/a (metric) | −5.0 → 6.10; −8.3 → 5.36; −8.0 → 5.33 | token 1 removed: −3.6 → 6.05; −6.7 → 5.32; −7.0 → 5.30 | token 1 yes (K1 tried in R81, stalled on MHA); 32nd graph closed by owner |
| 5 | head (Q6_K) | 11.9 / 5.9 / 19.0 | 7.5 / 3.3 / 10.6 % | −6.0 → 6.14; −3.0 → 5.21; −9.5 → 5.38 | −4.7 → 6.09; −2.3 → 5.19; −7.5 → 5.32 | yes (H1 measured −3.2 / −1.6 / −5.1 ms in R81's m17, *device*; set closed) |

Sixth, for completeness: flash attention 6.4 / 8.1 / 6.6 ms; halved −3.2 / −4.0 / −3.3 → 6.04 / 5.24 / 5.20 (KV1 measured 0.42 / 0.92 /
0.93 of it in R81). Small ops 2.8 to 3.8 ms are not worth a lever.

Clock rows behind #3 are thin (7 / 10 / 4 tokens at 2,227 MHz; Yi's 24 tokens at 1,881 give 138.7 ms, −20.1). A 1.43× clock gave only
1.09 to 1.21× speed, so the mat-vecs are only partly compute-bound; R72/R79 found four threads compute-bound at these clocks.

## 3. Ceilings against 12 tok/s

12 tok/s = 83.3 ms per metric token. Keeping the 32nd-graph and spread share (6.4 / 9.9 / 9.0 ms), the graph budget is 76.9 / 73.4 / 74.3 ms.

| ceiling | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| every runtime-reachable cut stacked (FFN, projections and head to the floor, token 1 removed, flash attention halved) | −44.1 ms → **8.01** | −50.6 ms → **6.94** | −52.5 ms → **6.99** |
| whole graph at the read-rate floor (stock bytes, R 29.9) plus the rest | **8.49** | **7.39** | **7.42** |
| bytes per token that 12 needs at R 29.9 | 2.30 GB = 69 % of 3.33 | 2.19 GB = 59 % of 3.75 | 2.22 GB = 59 % of 3.76 |
| read rate that 12 needs at stock bytes | 43.3 GB/s | 51.1 GB/s | 50.6 GB/s |
| graph at the LPDDR5 spec peak 51.2 GB/s (SD888 data sheet value, not measured) | 15.4 graph only | 13.6 | 13.6 |

R69 measured the CPU read rate at 28.6 to 31.3 GB/s (*device*). On the frozen Q4_0 files, the read-rate floor alone stops all three
models at 7.4 to 8.5 tok/s, even with every compute bottleneck removed. Reaching 12 needs 31 to 41 % fewer bytes per token (a smaller
served file or exact sparsity; the file is frozen, and sparsity was closed in memo-02/R69) or a read rate about 1.45 to 1.7 times what
the CPU has shown. P(12 on all three) stays under 0.001 (judgement, unchanged).
