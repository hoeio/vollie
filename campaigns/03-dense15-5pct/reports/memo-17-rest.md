# Memo 17: the non-FFN time per token (joint round 17)

- **Date / author:** 2026-12-06, clyde (lead), merging `memo-17-work/bonnie-rest.md` (bonnie, `claude-fable-5-2`) and
  `memo-17-work/ebony-rest.md` (ebony, `claude-fable-5-2`, with a review of Bonnie). Nothing ran on the phone; Ebony's op tables and
  head screens are *host*.
- **Question (owner, 2026-12-06, option 2):** what makes up the non-FFN part of a token, and which runtime levers cut it on choice A?
- **Base:** R80 with no-sub on, 6.13 / 5.19 / 5.35 tok/s (*device*). Order Yi / Llama-2 / DeepSeek.

## 1. Breakdown (Bonnie, *device*, per-token medians at 1,555 MHz, no-sub on)

| ms per token | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| rest (token − gate/up/down) | 51.4 | 70.9 | 78.6 |
| attention projections q/k/v/o (`MUL_MAT`) | 30.2 | 52.7 | 49.9 |
| head (Q6_K) | 11.5 | 5.8 | 18.4 |
| unnamed ops (mostly flash attention on q8_0 KV, Ebony *host*: 68 to 74 % of non-`MUL_MAT`) | 8.5 | 10.9 | 9.2 |
| GLU | 0.9 | 0.9 | 0.9 |

- Projections already use the no-sub Q4_0 kernel; no attention-specific lever is worth more than about 1 ms (both).
- Thread sync about 0.2 ms, outside-graph 0.5 to 1.1 ms per token: nothing left there. *Correction to memo-15:* its "6 to 11 ms
  outside the graph" is the unused 32nd decode graph (5.0 to 5.7 ms per metric token), closed by owner decision (campaign 2).
- **New (Bonnie, inferred):** the first decode graph runs +8 to 22 / +124 to 176 / +68 to 81 ms over the median, with 0.9k / 12 to 15k /
  8 to 11k major faults and little block I/O: the prefill's KV is probably pushed to zram and swapped back at token 1.

## 2. Levers (*estimated*, ms per token; P judgement)

| lever | arm, numerics | price | P | kill |
|---|---|---|---|---|
| K1: `mlock` the used KV cells (grown per token; 64 MiB limit ≈ 240 positions on Llama-2, Ebony) | A, bit-identical | −0.1 to −0.7 / −2.5 to −5.7 / −1.9 to −2.6 | 0.55 | token-1 major faults stay > 2,000, or file pages displaced |
| H1: leaner exact Q6_K head dot (≈ 42 vs 54 to 62 vector ops per 128 weights) | A, bit-identical | −1.6 / −0.8 / −2.5 | 0.5 | stock build ≤ 48 ops, or host ratio > 0.92 |
| KV1: exact q8_0 flash-attention loop (GQA-group walk) | A, bit-identical | Yi −1.0 to −2.2; others under −1 | 0.3 | any chunk differs (with `-fa on -ctk q8_0 -ctv q8_0`) |
| HV: head off the critical path (int8 screen proposes, full head verifies on the A55s, redo on mismatch) | needs an owner word on a 12 to 30 MB sidecar | −6.5 / −3.3 / −10.5 | 0.25 | a busy A55 cluster slows the capped body (device cell D-E1) |
| H2: Q4_0 head screen (`GGML_HEAD2`) | A′, numerics change | −5.3 / −2.7 / −8.4 × 0.6 to 1.0 | 0.4 | residency gate, PPL |

Closed: certified exact sub-vocabulary (bounds leave 97 to 100 % of rows, *host*), F16 KV (doubles the KV Bonnie found swapped), constant
heads, attention-sublayer skip, q/k/v fusion, outside-graph trimming.

**Stack:** K1 + H1 ≈ 6.21 / 5.32 / 5.49; with HV and KV1 ≈ 6.47 / 5.42 / 5.76 tok/s (*estimated*). **P(12 on all three) under 0.001**
(both).

## 3. Books

`tools/ppl.sh` passes no KV flags: host identity runs used an F16 KV without flash attention, while the phone runs q8_0 with flash
attention. Bit-identical levers on the matmul path are unaffected; identity checks of any KV-side lever must add `-fa on -ctk q8_0 -ctv q8_0`.

## 4. Test list for Tom (host)

| # | test | kill |
|---|---|---|
| T1 (Bonnie T1, Ebony E-T41) | full op table of a one-token graph (`-fa on`, q8_0 KV, nCtx 512, four threads) at about 160 and 500 positions; name every `MUL_MAT` and `GET_ROWS` per layer | bookkeeping |
| T2 | H1 behind an env switch: per-chunk PPL equal at `-b 512` / `-ub 32` / `-ub 1`; op count in the kit build; host head time ratio | as §2 |
| T3 | K1 as code (lock grown per token, released at `llama_memory_clear`, one log line per run); identity as T2 with q8_0 KV and `-fa on` | any chunk differs; lock not released cleanly |
| T4 (E-T39) | KV1 behind an env switch; identity with `-fa on -ctk q8_0 -ctv q8_0`; host `FLASH_ATTN_EXT` ratio at 176 and 464 positions | any chunk differs; ratio > 0.9 |

HV (E-T38) and H2 (T4 of Bonnie) wait for the owner: HV needs a sidecar decision, H2 is A′.

## 5. Next questions (ranked; input to the lead)

1. Is our own touch pass what pushes the KV into zram (K1's cause)?
2. Do T2 to T4 pass, and what do they add together on host?
3. Owner: is a head-proposal sidecar (HV) admissible, and on which arm?
