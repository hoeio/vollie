# Memo 15: the next lever after residency (joint round 15)

- **Date / author:** 2026-12-03, clyde (lead), merging `memo-15-work/bonnie-rebase.md` (bonnie, `claude-fable-5-2`) and
  `memo-15-work/ebony-routes2.md` (ebony, `claude-fable-5-2`, with a review of Bonnie). Base: R73b, choice A stock decode
  **6.24 / 4.67 / 4.75 tok/s** (*device*, `R73-result.md` §7), R78 (*device*). Ebony's head and mask screens are *host* (4 chunks).
- **Question (owner, 2026-12-03, "연구를 계속 시키세요"):** with residency held, what is the next lever toward 12 tok/s?

## 1. Where the time goes (Bonnie, *estimated* from *device*)

- R78 and R73b decode is a **capped** decode: A78 cap 1,555 MHz in most runs (1,420 to 1,785), no 60 s rest lifted it.
- At the cap: compute 75 to 76 %, bus 19 %, stall 5 to 6 % of the token. The plain kernel runs at about 1.30 packed units at four
  threads (not 2.2 as memo-13 assumed). Y1b leaves the ladder.
- Uncapped stock about 6.6 / 5.7 / 5.7 tok/s (Bonnie's base; Ebony: her Yi base is 16 % under R73b, so Yi is higher). Above about
  1,830 MHz the plain path turns bus-bound; zero arithmetic gives 8.3 / 7.3 / 7.2 tok/s (*estimated*).
- **Goal line (lead):** the goal is the app's `decodeTokensPerSec`, so the run-level line is 1000 / 12 = **83.3 ms per token**; graph-level
  prices subtract the outside-graph time R78 measures (6 to 11 ms). 79.2 ms is retired as the headline line.

## 2. Levers on the R73b base (*estimated*, ms per token at the cap; Yi / Llama-2 / DeepSeek)

| lever | arm | numerics | price | source |
|---|---|---|---|---|
| R1 `gate`-row skip on the **stock plain loop** (reopened; it was only timed through Y1b) | A | change (UD up-first rule, inside budget on host E-T25) | −11.3 / −11.3 / −10.7 → about 6.6-6.7 / 4.93 / 5.00 tok/s; P 0.4 | Ebony; Bonnie disagrees (dead) |
| R3 `down` at half its columns through K1 | A′ | change (E-T25) | Bonnie −13.6 to −1.8 (K1 vs plain at four threads unmeasured); Ebony centres −8 | both |
| width-2 n-gram / prompt lookup | A | none | Bonnie's row; nothing better found | both |
| constant heads per layer (Llama-2 only screened) | A | change | 2 heads/layer +0.8 % PPL (± 1.3, *host*), −0.9 / −2.8 / −2.7 | Ebony |
| weighted `down` mask | A′ | change | 0.10 / 0.44 / 0.75 budget points saved, 0 ms | Ebony |
| self-speculation, activation-sparsity rankers, KV at nCtx 512 | – | – | closed or a loss at the cap (+50 to +58 ms; under −1 ms) | Ebony |

**Best reachable (*estimated*):** choice A about 6.6 / 4.9 / 5.0 capped, about 7.3 / 5.9 / 6.3 uncapped; A′ about 0.2 to 0.4 tok/s
more. **P(12 tok/s on all three) under 0.001** (both, judgement). The cap is about 30 % of the gap; no listed lever closes the rest.

## 3. Disagreements

- **R1:** Bonnie "dead" (memo-13/R77 line); Ebony: its kill line was in units R78 retired and it was never timed on the plain loop. The lead
  reopens it as a device test (E-T29), not as a lever.
- **R3's cost:** Bonnie 1.36 (one-thread ratio), Ebony centres 1.7. Settled by T1.
- **A (outside-graph share 0.32)** rests on Yi alone (Ebony). T5 measures it per subject.

## 4. Test list (for Tom; host tests first, device cells in one later probe)

| id | test | where | kill line |
|---|---|---|---|
| E-T30 | up-first rule alone (R1 numerics), full-set PPL `-b 512` and 40 chunks `-ub 1` | host | stock × 1.035 |
| T3 | `down`-alone mask (R3 numerics), same | host | stock × 1.05 (budget) |
| E-T31 | weighted `down` mask | host | gain under 0.2 points on two subjects |
| E-T32 | constant heads, 2 per layer, all three subjects | host | stock × 1.015 |
| E-T29 | plain loop on the 70 % `gate` row list vs all rows, four threads | device cell | above 0.85 of all-rows time |
| T1 | K1 `down` vs plain at four threads | device cell | R3 dead above Ebony's 1.7 centre + band (lead writes it in the prereg) |
| T5 | outside-graph time per subject | device (already in R73b JSON; parse first) | instrument |

## 5. Try list

Y1 prefix reuse — **owner decision first** (the kit repeats one prompt; reusing it removes 18 to 33 s of four-core prefill heat per run, but
a user's new prompt always needs prefill, so it may flatter the decode cap); Y2 A55 helper threads under the cap; Y4 head copy (A′).

## 6. Next questions (ranked, input to the lead)

1. Can a claim-shaped decode run above the 1,555 MHz cap at all, in the runtime, without changing the user's phone?
2. E-T29: does R1 pay on the plain loop?
3. Why plain runs at 1.30 at four threads; A per subject.
