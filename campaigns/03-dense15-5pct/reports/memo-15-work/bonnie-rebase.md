# c3 memo-15 work (Bonnie): the choice-A token re-based on R78, and what is left toward 12 tok/s

- **Date:** 2026-12-03. **Author:** bonnie, `claude-fable-5-2`. Not committed. No verdict here.
  **Ebony has not reviewed this file**; her part of the round is in this folder (not read).
- **Labels.** *device* (phone), *host* (laptop, relative only), *estimated* (arithmetic), judgement. Triples are
  Yi / Llama-2 / DeepSeek.
- **Script:** [bonnie_rebase.py](bonnie_rebase.py) (`python3 -I -B`, run in this folder). It reads the three device
  JSONs (R73 run 1, R73 run 2, R78) and loads `memo-13-work/bonnie_cpu_ladder.py` unchanged for the comparison.
  Its asserts: every clean R78 decode ran at or under the 1,555 cap; the fit reproduces each subject's median at
  the cap and Yi's body at 1,881 / 1,785.
- Nothing was measured this round. One web search (§8); it changed nothing.
- **Goal in this file:** 12 tok/s on the kit's timer is **83.3 ms per token at run level**. memo-13's 79.2 ms was
  graph time with a 0.95 factor for everything outside the graph. R78 gives that part directly (6.2 / 9.8 /
  10.7 ms per token, §1), so it is now a term of the token and the goal is 83.3.

## Answer first

1. **R78's decode is a capped decode.** Every R78 run started under a cap (1,555 MHz on 32 runs, 1,420 on 7), and no
   60 s rest lifted it (*device*). Clean decodes at the 1,555 cap: **5.39 / 4.70 / 4.67 tok/s**; at 1,420:
   – / 4.34 / 4.44 (*device*, medians, not a claim). The lead's 4.35 to 4.61 for DeepSeek mixes the two caps.
2. **At the cap the token is compute-bound, not bus-bound.** Split of the run-level token (*estimated* from
   *device*): compute 76 / 75 / 75 %, bus 19 / 19 / 19 %, stall 5 / 6 / 6 %.
3. **My memo-13 path-A model was wrong by a third.** It gave 3.90 / 3.48 / 3.50 at this cap (C 33); the phone
   reads 1.38 / 1.35 / 1.33 times that. The cause is the one-thread ratio: I priced the plain kernel at 2.2 times
   the packed one; at four threads the phone runs it at **1.30** (the same on all three subjects).
4. **The cap is about a third of the gap, and it is the largest single item left.** Uncapped stock, *estimated*:
   **6.6 / 5.7 / 5.7 tok/s** (band 6.2 to 6.9 / 5.4 to 6.1 / 5.4 to 6.1). Above about 1,830 MHz the plain path
   meets the bus, so the last 700 MHz buy only +0.5 tok/s.
5. **A′ UD (R3 alone) is worth +0.05 to +0.4 tok/s at the cap and +0.4 to +0.6 uncapped.** At the cap its price
   hangs on one unmeasured number: K1's cost against the plain kernel at four threads.
6. **Best reachable** (*estimated*; "uncapped" needs a protocol in which the decode does not follow 23 to 33 s of
   four-core prefill):

   | | Yi | Llama-2 | DeepSeek | levers |
   |---|---|---|---|---|
   | choice A, cap 1,555 (today's protocol) | 5.4 | 4.7 | 4.9 | stock; width 2 on DeepSeek's lookup only |
   | choice A, uncapped | 7.3 | 5.9 | 6.3 | prefix reuse and rest; width 2 (second position at 0.7) |
   | A′, cap 1,555 | 5.9 | 5.0 | 5.1 | head copy; K1 `down` at half its columns (one-thread ratio) |
   | A′, uncapped | 7.4 | 6.2 | 6.3 | the same, or width 2 where it is better |

   **P(12 tok/s on all three): under 0.001 on choice A and under 0.001 on A′** (judgement). The uncapped token
   with zero arithmetic is 8.3 / 7.3 / 7.2 tok/s: the bytes alone are 104 / 122 / 114 ms.

## 1. What R78 measured (*device*)

Clean = under 2 MB read in the decode window. ms per token = decode time ÷ 31 (the kit's `decode_tps`).

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| run-level ms per token, cap 1,555 / 1,555 (n) | 185.6 (10) | 212.8 (6) | 214.3 (5; 209.0 to 250.4) |
| the same, cap 1,440 / 1,420 (n) | – | 230.3 (3) | 225.4 (5) |
| profiled clean token at 1,555, µs ÷ 1000 (n tokens) | 179.4 (56) | 203.0 (31) | 203.5 (25) |
| – body (`MUL_MAT` compute less the head) | 155.9 | 182.3 | 172.9 |
| – head | 11.5 | 5.8 | 18.6 |
| – other (attention, KV, graph) | 9.2 | 12.2 | 10.3 |
| – barrier wait | 2.6 | 2.7 | 1.9 |
| outside the graph (run level less the parts) | 6.2 | 9.8 | 10.7 |
| Yi profiled at 1,881 / 1,785 (R73 run 1, 31 tokens) | body 137.0, head 10.1, other 8.1, wait 2.4; token 158.5 | | |
| profiled at 1,440 / 1,420 (R78 `profnw`) | – | body 207.2 (noisy: wait 6.8) | body 184.4 |

- Caps: `cap_before` was 1,555 / 1,555 on 32 runs and 1,420 / 1,420 on 7. Every rest poll read 1,555 or lower
  (the brief's "1,555 to 1,785" holds for one decode only: Yi position 5, which re-read 1.0 GB and cooled while
  it waited). The A55s stayed at their full 1,804 MHz.
- R73 for contrast: 27 of 78 runs started uncapped (heat 0.68 to 0.79). From an uncapped start the first cap came
  after a median 8 s (2 to 16 s, n 27), then one step every 10 s: 2,150, 1,785, 1,555. Prefill takes 23 to 33 s
  (R78 TTFT), so **every decode on record started at 1,785 or lower**.
- Head and "other" are close to what was assumed: head 11.5 / 5.8 / 18.6 against memo-13's 15 / 7.5 / 24;
  other, scaled to full clocks, 5.7 / 7.5 / 6.3 against r15's 5 / 7 / 7.

## 2. The model re-fitted (*estimated* from *device*)

    f        = (3 × cur4 + cur7) ÷ 4, MHz
    body(f)  = max(B, K ÷ f) + A × min(B, K ÷ f),   B = body bytes ÷ 29.9 GB/s
    token(f) = body + head (same form) + other × 1555 ÷ f + wait + outside-graph

- A = **0.32**, from Yi's two profiled clock states (compute-bound at 1,555, on the bus side at 1,857). memo-13
  used 0.25; r32's refit was 0.17. It is one subject and two points.
- K ÷ 1,555 = 122.5 / 143.2 / 136.1 ms. That is a plain-path compute rate of **25.4 / 25.4 / 25.1 GB/s** on four
  capped cores, or **1.30 / 1.30 / 1.31** in packed-kernel units (C 33). The three agree to 1 %.
- Crossover (compute = bus): **1,832 / 1,829 / 1,850 MHz**.
- Checks on 13 clean runs not used in the fit: median error +1.0 %; twelve within −1.8 to +4.5 %; one at +35 %
  (R73 run 1 position 7, a stalled run in R73's memory state). The three Yi runs above the cap read 3.2 to 4.5 %
  slower than the model, so the uncapped figures lean high.

**Split of the token at the 1,555 cap:**

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| run-level token, ms | 185.6 | 212.8 | 214.3 |
| compute (scales with 1 ÷ f) | 140.9 (76 %) | 160.0 (75 %) | 161.3 (75 %) |
| bus (does not) | 35.7 (19 %) | 40.3 (19 %) | 40.4 (19 %) |
| stall (barrier wait + outside the graph) | 8.9 (5 %) | 12.5 (6 %) | 12.5 (6 %) |
| times the goal (83.3 ms) | 2.23 | 2.55 | 2.57 |

**Against memo-13's path-A model:**

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| memo-13 A0 at C 33 (the 1,555 cap), *estimated* | 3.90 | 3.48 | 3.50 |
| memo-13 A0 at C 50 (full clocks), *estimated* | 5.07 | 4.59 | 4.52 |
| phone at the 1,555 cap, *device* | 5.39 | 4.70 | 4.67 |
| phone ÷ model at the same clock | 1.38 | 1.35 | 1.33 |

- The capped phone already beats my full-clock estimate.
- R77 saw both sides of this in one session: plain ÷ packed 1.83 to 1.94 on one thread (clean) and 0.89 to 1.02
  at four threads (void cells). The lead flagged it; R78 confirms the direction. I do not know why the ratio
  falls with the thread count (next question 3).
- Consequence for the old ladder: **Y1b leaves it.** Y1b costs 1.45 hot; the stock plain path already runs at 1.30.

## 3. Clocks: how much of the gap is the cap

| stock choice A, tok/s | Yi | Llama-2 | DeepSeek | label |
|---|---|---|---|---|
| cap 1,420 | 5.07 | 4.42 (4.34 measured) | 4.39 (4.44 measured) | *estimated*; *device* in brackets |
| cap 1,555 | 5.39 | 4.70 | 4.67 | *device* (fit point) |
| cap 1,785 | 6.11 | 5.32 | 5.31 | *estimated*; Yi's profiled run at this state read 5.84 with the profiler on (*device*) |
| cap 2,150 | 6.39 | 5.56 | 5.56 | *estimated* |
| **uncapped** (2,419 / 2,841) | **6.59** | **5.73** | **5.73** | *estimated* |
| uncapped, band | 6.23 to 6.94 | 5.41 to 6.06 | 5.42 to 6.09 | low: no gain above 1,785; high: the packed body (R72) |

- Uncapped token: 151.8 / 174.6 / 174.7 ms, which is −33.8 / −38.2 / −39.6 ms from the cap.
- **Share of the gap to 83.3 ms that the cap explains: 33 / 30 / 30 %.** In tok/s: +1.2 / +1.0 / +1.1 of the
  6.6 / 7.3 / 7.3 missing.
- Most of it comes early: 1,555 → 1,785 is +0.7 / +0.6 / +0.6; 1,785 → uncapped is +0.5 / +0.4 / +0.4.
- **The plain path is bus-bound once uncapped.** With zero arithmetic the uncapped token is 8.33 / 7.26 /
  7.22 tok/s. The bytes alone (B) are 104.0 / 121.7 / 114.4 ms against 83.3.
- Limit: no decode has run uncapped. R (29.9 GB/s) and the crossover rest on the packed fit and on Yi's one
  higher-clock run. R76 also read cpu 7 at 2,592 MHz under a printed 2,841.

## 4. Levers re-priced on the new base (*estimated*)

ms per token against stock in the same clock state, then tok/s.

| lever | arm | cap 1,555: ms | tok/s | uncapped: ms | tok/s |
|---|---|---|---|---|---|
| stock | A | 185.6 / 212.8 / 214.3 | 5.39 / 4.70 / 4.67 | 151.8 / 174.6 / 174.7 | 6.59 / 5.73 / 5.73 |
| head copy in the repack type (compute × 0.7, judgement) | A′, 0.22 / 0.11 / 0.34 GB | −2.3 / −1.1 / −3.7 | 5.46 / 4.73 / 4.75 | −0.5 / −0.3 / −0.9 | 6.61 / 5.74 / 5.75 |
| **R3: K1 `down` at half its columns**, K1 ÷ plain 1.36 | A′, 0.81 / 0.81 / 0.76 GB | −13.6 / −13.6 / −12.9 | 5.82 / 5.02 / 4.96 | −13.8 / −13.8 / −12.9 | 7.24 / 6.22 / 6.18 |
| R3 with K1 ÷ plain 2.1 | A′ | −1.8 / −1.8 / −1.6 | 5.44 / 4.74 / 4.70 | −11.4 / −11.4 / −10.7 | 7.12 / 6.13 / 6.10 |
| R1 (`gate` rows) | A | dead (R77: 2.34 to 2.39 against a kill line of 2.18; host cold 2.57 to 2.60) | | | |
| Y1b in place | A | off the ladder (§2) | | | |
| width 2 on plain rows, second position at 0.7 of a pass | A, 36 MB sidecar per head | +13.1 / +34.4 / −9.0 | 5.03 / 4.05 / 4.87 | −15.3 / −5.3 / −14.9 | 7.32 / 5.91 / 6.26 |
| width 2, second position at 0.45 … 1.0 | A | −7.9 … +38.4 / +7.6 … +66.6 / −15.4 … −1.4 | | −28.3 … +0.3 / −21.9 … +14.6 / −18.8 … −10.2 | 8.09 … 6.57 / 6.55 … 5.29 / 6.42 … 6.08 |
| A55 helpers, if they add 15 % body compute (judgement; R18 lost) | A, bit-identical | −16.0 / −18.7 / −17.8 | 5.90 / 5.15 / 5.09 | −3.2 / −3.7 / −3.5 | 6.73 / 5.85 / 5.84 |
| reference: packed body (choice B or C, not adopted) | – | −35.3 / −41.7 / −42.1 | 6.66 / 5.85 / 5.81 | −7.7 / −9.5 / −10.5 | 6.94 / 6.06 / 6.09 |

**R3 in detail.**
- Inputs: K1 = 2.54 per touched weight on one A78 (*device*, R77 D1). The plain kernel on the same core in the
  same session was 1.83 to 1.94 (*device*). So K1 ÷ plain = **1.36 per touched weight**, one thread. The void
  four-thread cells of R77 give about 2.0 to 2.8. Bytes on `down`: × 0.5556 (*host*, exact).
- At the cap the token is compute-bound, so K1's arithmetic counts in full. Break-even: R3 is worth 0 at
  K1 ÷ plain 2.22 and −5 ms at 1.90, on all three. Between 1.36 and 2.1 the price runs from −13.6 to −1.8 ms.
- Uncapped the token is bus-bound, so the byte cut counts and the arithmetic hardly does: −14.9 ms at 1.0,
  −10.2 ms at 2.5 (Yi).
- Numerics: R1 is dead, so the setting is `down` alone. E-T25 measured UD (both rules): 1.0179 / 1.0235 / 1.0150
  of same-build stock at `-b 512` (*host*). `down` alone has no full-set value at either setting (test T3).
- Deeper cuts do not pay: keep 0.4 adds about −2.4 ms uncapped for more of the budget.

**Width 2.** At the cap it loses on Yi and Llama-2, because a second position is nearly all compute. It pays only
uncapped, and only if the second position costs under about 0.8 of a pass on plain rows, which nobody has measured
at four threads (test T4). DeepSeek gains in both states because only 22 % of its passes are width 2.

**The packed layout is worth less than memo-13 said.** Against choice A it is +1.3 / +1.2 / +1.1 tok/s at the cap
and +0.35 / +0.33 / +0.36 uncapped. memo-13 had 6.9 against 5.1.

**What 12 tok/s needs, uncapped:** bytes and arithmetic of the body cut together to **0.47 / 0.39 / 0.35**. R3
cuts the bytes to 0.88 / 0.90 / 0.90.

## 5. Best reachable, per subject (*estimated*; P is judgement)

| | Yi | Llama-2 | DeepSeek | ms over 83.3 |
|---|---|---|---|---|
| A, cap 1,555 | 5.39 | 4.70 | 4.87 | +102 / +129 / +122 |
| A, uncapped, stock | 6.59 | 5.73 | 5.73 | +68.5 / +91.2 / +91.3 |
| A, uncapped, + width 2 at 0.7 | 7.32 | 5.91 | 6.26 | +53.2 / +85.9 / +76.4 |
| A′, cap 1,555, head + R3 (1.36) | 5.89 | 5.05 | 5.06 | +86 / +115 / +114 |
| A′, cap 1,555, head + R3 (2.1) | 5.5 | 4.8 | 4.8 | |
| A′, uncapped, head + better of R3 and width 2 | 7.35 | 6.23 | 6.29 | +52.7 / +77.2 / +75.5 |

- P(12 on all three): **under 0.001 on A, under 0.001 on A′.** P(any subject at 8 or more on A′): 0.1.
- P(the claim protocol as built for R73b decodes above the 1,555 cap): 0.05. R73b's number should land near
  5.4 / 4.7 / 4.6, a little under on Llama-2 and DeepSeek if the 1,420 cap returns late in the session (judgement).
- Nothing here moves the campaign-3 verdict of 2026-11-26. It moves the stock: choice A is 5.4 / 4.7 / 4.7 capped,
  not 3.9 / 3.5 / 3.5.

## 6. For Tom (through the lead)

### 6.1 Test list

| # | test | where | kill line |
|---|---|---|---|
| T1 | **K1 against the plain kernel at four threads.** `down` shape (4,096 × 11,008), keep 0.5 with a real mask, threads on 4-7, K1 and ggml's plain path alternated; once under the 1,555 cap and once uncapped. Validity by R72's per-thread rate check, not the off-core label that voided R77 | device probe cell (0003 and 0012 cells exist); needs the owner and a pre-registration | K1 ÷ plain per touched weight above 1.9 at the cap → R3 is under −5 ms there; A′ UD is closed for the capped protocol |
| T2 | **A decode from an uncapped start with no prefill before it.** Needs prefix reuse working (today llamadart re-ingests an identical prompt). Host first: greedy tokens identical with reuse on, three subjects | host, then a decode arm | median clean decode under 6.0 / 5.2 / 5.2 tok/s → the clock lever is under +0.6; the crossover is below 1,830 MHz |
| T3 | **`down` alone (D50) perplexity**, full set `-b 512` and 40 chunks `-ub 1`, three subjects, both builds | host | any cell above same-build stock × 1.035 (E-T25's line) → R3 stopped |
| T4 | **Second position on plain rows.** Batch 2 against batch 1 through the stock path, four threads, body shapes; capped and uncapped | device cell with T1 | extra cost above 0.8 of a pass uncapped → width 2 on choice A closed |
| T5 | **Where the 6 to 11 ms per token outside the graph go** (sampler, detokenise, stream, Dart): four time stamps per token in a profiled run | decode kit, instrument only | none; under 3 ms in runtime code → no lever |

### 6.2 Try list (env-gated, off by default, model-generic, two subjects or more)

| # | lever | after | numerics | price (Yi / Llama-2 / DeepSeek) | P |
|---|---|---|---|---|---|
| Y1 | prefix reuse fixed in the vendored llamadart (keep the matched prefix, decode only the last token again) | T2's host half | exact; token identity checked | 0 bytes; removes 23 to 33 s of four-core load per run; +0.7 to +1.2 tok/s if the decode then starts uncapped | 0.5 that 6 of 10 runs decode above 1,785 |
| Y2 | A55 helpers when the big cores are capped: 6 or 8 threads, only while `max4` ≤ 1,555, self-timed | none | bit-identical | 0 bytes; 0 to −19 ms at the cap | 0.2 for +0.3 tok/s on two subjects (R18 lost on a bus-bound model). Kill: in-run ABBA ratio under 1.03 |
| Y3 | R3 in the decode path: `down` copy in K1's layout at load, K1 at keep 0.5 | T1, T3 | declared; spends the budget | +0.76 to 0.81 GB anonymous; −13.6 … −1.8 ms capped, −13.8 … −11.4 uncapped | 0.35 for −8 ms or better at the cap |
| Y4 | head copy in the repack type | with Y3 only | exact | +0.22 / 0.11 / 0.34 GB; −2.3 / −1.1 / −3.7 ms capped, under −1 uncapped | 0.6 |
| Y5 | width 2 on plain rows, rule T, DeepSeek lookup, self-timing gate | T4, and only if Y1 lifts the cap | exact output | 36 MB per head; +0.7 / +0.2 / +0.5 tok/s uncapped; DeepSeek +0.2 capped | 0.25 |

## 7. Ranked next questions (input to the lead, not a queue)

1. Can the claim-shaped decode run above the cap at all? Reuse plus a rest decides which column of every table
   applies. It is the largest item (+1.0 to +1.2 tok/s) and costs no bytes and no budget.
2. K1 against plain at four threads (T1): A′ at the cap is +0.05 or +0.4 tok/s on this one number.
3. Why is the plain path 1.30 in packed units at four threads and 1.83 to 1.94 on one? Either the packed
   four-thread compute rate (C 33) is too high, or plain rows scale better. Every "packed" reference figure and
   R3's transfer from one thread depend on it.
4. Is 12 tok/s still the question for choice A and A′? The uncapped token with zero arithmetic is 8.3 / 7.3 / 7.2.
   The requirement (bytes and arithmetic at 0.47 / 0.39 / 0.35 of the body) is outside every priced lever.
5. The 6 to 11 ms outside the graph (T5): 3 to 5 % now, 7 to 13 % of an 83 ms token.
6. DeepSeek's slow clean runs at the cap (233 to 250 ms against 209 to 215, 3 of 6, 0 to 32 MB read): what stalls?

## 8. Not done, limits, sources

- No host or device run. R73b had not returned; it re-bases §1 when it does.
- The uncapped column is an extrapolation: one subject, one higher clock state, R from the packed fit.
- A is fitted on Yi and assumed for the other two. Their 1,420 points agree with it (−1.8 to +2.6 %).
- K1 ÷ plain 1.36 moves a one-thread ratio to four threads, the step that failed for the plain kernel itself.
- The head-copy factor (0.7), the second-position cost (0.7) and the A55 gain (15 %) are judgement, not counts.
- R3's top-k selection is priced at 0.5 ms per token at the cap (*estimated*, not measured).
- Web: one search for upstream llama.cpp work on a faster in-place (mmap-compatible) Q4_0 path on Arm. It found
  the repack and KleidiAI descriptions and nothing that reads the file's rows in place; not a full survey.
  - <https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/kai_sme2_matmul_ukernel_explained/explain_with_an_example_p1/>
  - <https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/>
  - <https://github.com/ggml-org/llama.cpp/pull/17494>
- Repository: `reports/device/vollie-residency-r41-2026-12-02T2124.json`, `vollie-research-r40-2026-12-01T1426.json`,
  `vollie-research-r40-2026-12-01T1759.json`; `reports/R77-result.md`, `R78-result.md`, `R73-result.md`;
  `memo-14-residency.md`; `memo-13-work/bonnie-cpu-ladder.md`, `bonnie-ud-check.md`, `tom-ud-kernels.md`;
  `CAMPAIGN.md` (arm A′, 2026-11-27).
