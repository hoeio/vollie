# Memo 20: inventions that change the computation, re-priced at Tom's measured values (joint round 20)

- **Date / authors:** 2026-12-09. Written by bonnie (`claude-fable-5-2`) from `memo-20-work/bonnie-inventions.md` (B7 to B10, stack R1),
  `memo-20-work/ebony-inventions.md` (ebony, `claude-fable-5-2`: E1 to E6, stacks X1 to X4e, her §7 review of the draft) and Tom's
  `memo-19-work/tom-host-tests.md` (tom, `claude-opus-5-5`: T1, T3, T7). Ebony reviewed Bonnie's draft; Bonnie answers her here (§4)
  and reviews her levers (§4.2). **Ebony has not read this memo.** Not committed. No verdict here; the lead decides.
  *Note 2026-12-09 (lead): committed in 83e398e. Ebony has still not reviewed this joint memo; her positions are those in memo-20-work/ebony-inventions.md.*
- **Owner, 2026-12-08:** invent further techniques jointly; changing the computation itself, or computing the model differently, is
  welcome. Base = memo-19's whole-SoC lane (CPU + Adreno 660) with width-2 lookahead. Goal 12 tok/s on each of Yi / Llama-2 /
  DeepSeek (83.33 ms per metric token).
- **Labels:** *device* (phone, quoted from R72 to R81), *host* (the owner's Apple M4 Pro; relative only), *source* (code in the
  repository's trees), *published*, *estimated* (arithmetic). **Every tok/s, every ms and every band in this memo is *estimated*;
  every probability is judgement. Every perplexity ratio is a *host* float32 screen on at most 1,530 tokens, not
  `llama-perplexity` and not the gate. Nothing ran on the phone; nothing was built.** Triples are Yi / Llama-2 / DeepSeek.
- **Scripts** (`memo-20-work/`, `python3 -I -B`): `bonnie_inv20.py` and `ebony_inv20.py` are **unchanged**. New: `joint20.py`
  (output `joint20-out.txt`), which loads both and adds three things only: per-model tokens per pass from T3; a stricter idle room
  for N7 under B7 (`shadow_no_other`: the GPU is busy during the small operations there); a gate for N5 from T3's probability bins.
  It asserts three of Ebony's printed rows first (her R1 on the official prompt, her X1, her "R1 with the `o` launch cold").

## 1. Answer

1. **No route to 12 on all three is left in the state the data point to.** Re-priced with T1's e 0.65, T3's tokens per pass
   on the prompt set (1.306 / 1.402 / 1.426, *host*) and the `o` launch cold under B7 (Ebony's challenge, accepted for all three
   subjects, §4.1), the best stacks are:

   | stack (32 tokens, tok/s, *estimated*) | decode starts cool | 2,150 at the first token (T7's state) | at the 1,555 cap |
   |---|---|---|---|
   | centre base | 9.59 / 9.16 / 9.04 | 9.30 / 8.93 / 8.74 | 8.02 / 7.80 / 7.53 |
   | R1c = B7 + B4 + N4, `o` cold (the draft's R1 was 11.83 / 10.91 / 10.74) | 11.12 / 10.18 / 10.59 | 10.96 / 10.03 / 10.46 | 9.72 / 8.94 / 9.38 |
   | **X1s = B7 + N7 (rank-512 sketch) + N4 + E6: output identical, lane numerics only** | **11.68 / 10.80 / 10.87** | **11.54 / 10.61 / 10.77** | 10.20 / 9.21 / 9.61 |
   | the same without a sidecar (X1n, B9 planes) | 11.42 / 10.75 / 10.45 | 11.21 / 10.55 / 10.25 | 9.83 / 9.14 / 9.00 |
   | **X3es = B7 + N7 + N4 + G2 + E3 (spends budget)** | **12.13 / 11.29 / 11.34** | **12.06 / 11.12 / 11.25** | 11.38 / 10.34 / 10.70 |
   | X4e = B7 + B4 + N4 + G2 + E3 + F | 13.14 / 11.87 / 12.33 | 13.03 / 11.75 / 12.21 | **12.10 / 10.97 / 11.45** |
   | X4 = B7 + B4 + N4 + E6 + N3 + E3 + F | **13.44 / 12.15 / 12.63** | 12.96 / 11.75 / 12.25 | 10.98 / 10.00 / 10.47 |

   Llama-2 is now the last subject in every row (it was DeepSeek: DeepSeek's first head measured 0.457 top-1 against 0.438
   assumed, Llama-2's 0.449 against 0.497). Only X4 from a cool start prices at 12 on all three (Llama-2 by 1.0 ms); at 2,150,
   where 14 of 18 released-start runs stood at second 12 (*device* data, T7), **nothing does: Llama-2 stops at 11.75**.
2. **On the prompt the claim scores, the picture is worse and it is not a sampling question.** T3's tokens per pass on the
   official prompt are 1.391 / **1.185** / 1.333 (host greedy text) and 1.455 / **1.143** / 1.391 (the phone's own R81 text),
   31 pairs each (*host*). A claim run decodes that one prompt, so 31 pairs are the whole population, not a sample of it; what can
   still move the value is the text (the lane's numerics may change it, as the phone's differs from the host's). At the host
   value: R1c 11.77 / **8.79** / 9.98 cool, X4 14.21 / **10.52** / 11.93, X4e at 2,150 13.81 / **10.13** / 11.51. −0.26 of
   acceptance on Llama-2 costs +15 to +18 ms per token; every lever of memo-19 and memo-20 that is not F gains less than that together.
3. **What survives of this round** (prices on the centre, §3): B7 at −6 ms (not −10), E6 (exact, −1.7 ms), G2 (−4 ms, and −10
   at the cap: the only numerics lever that pays there), E3 (−2 ms, marginal), B9 (a sidecar-free proposer for N7, level with
   the rank-512 sketch within 4 ms). B8 is closed inside a decode; B10 is 0.5 % of the prefill and is dropped as a lever.
4. **One thing flipped.** With `o` cold, N7's exact-head chunks are the cheapest known way to keep that launch warm, so on the
   B7 stack N7 now beats B4 (rank-512 sketch: +0.32 / +0.43 / +0.08 tok/s cool over R1c; planes: +0.08 / +0.37 / −0.35). Both
   drafts had B7 + B4. With F the launch state does not matter and B4 stays the better head route.
5. **Judgement.** P(12 on all three in a claim round): Bonnie **0.005** (0.002 to 0.01), down from memo-19's 0.01; Ebony keeps
   0.01 to 0.02 and wrote that T3's Llama-2 value, if it holds, lowers it. P(at least 10 on all three): Bonnie about 0.06
   (memo-19: 0.10); Ebony gave no new figure. By the rule "say so with numbers": on the official prompt as measured, 12 on
   Llama-2 needs 1.37 to 1.44 tokens per pass even with F, G2 and E3 (X4e, §5), against 1.14 to 1.19.
6. **Nothing here meets the owner's condition for a device round.** The test list (§7) has eight host items; two cost minutes
   and decide the most (T10: the proposer for N7; T11: how far one prompt's tokens per pass lies from a head's average).

## 2. Measured inputs that changed the base (Tom, memo-19 tests)

| input | memo-19 and the drafts | measured | effect on the centre (cool; *estimated*) |
|---|---|---|---|
| CPU second position e (T1, k = 2) | 0.625 | 0.65 (*host*); 0.625 by count (*source*); 0.67 to 0.71 by A78 issue count (*estimated*) | +0.1 ms |
| batched prefill, time per position at k = 16 (T1; kill line met) | 0.66 of k = 1 | 0.705 to 0.75 (*host*), 0.73 to 0.79 (A78 count) | N2's prefill 7.5 to 8.5 / 10.5 to 11.8 / 8.1 to 9.0 s instead of 7.1 / 9.9 / 7.6 s |
| clock at second 12 after a released start (T7; not killed) | "cool" hoped for | 2,419 in 4 of 18, 2,150 in 14, 1,555 in 0 (*device* data); at second 15: 2 / 13 / 3 at 2,419 / 2,150 / 1,785 | plan column is 2,150; Llama-2 may cross to 1,785 inside its decode |
| head top-1, prompt set (T3) | 0.379 / 0.497 / 0.438 (DeepSeek assumed) | **0.349 / 0.449 / 0.457** (*host*; heads trained on 1,500 prompts, Metal dumps) | – |
| tokens per pass, prompt set | 1.326 / 1.448 / 1.385 | **1.306 / 1.402 / 1.426** | +1.5 / +3.1 / −2.9 ms (with e) |
| tokens per pass, official prompt (31 pairs) | not known | host text 1.391 / 1.185 / 1.333; phone text 1.455 / 1.143 / 1.391 | −5.8 / +17.5 / +6.9 ms against the set |
| rank-256 int8 sketch, exact token in the 256 rescored (N7; kill line 0.98 met on Yi, DeepSeek) | 0.994 / 0.999 / 0.990 (same-dump basis) | **0.957 / 0.993 / 0.933**; rank 512: 0.989 / 0.999 / 0.982 | 4.3 / 0.7 / 6.7 % of passes redone, not 1 % |
| N8 hindsight draft: share of misses where it agrees with the head | – | 0.115 / 0.117 / 0.109 (kill met on all three) | N8 closed |
| N5: the head's own probability | agreement gate 0.795 / 0.839 on 0.26 / 0.38 of rows | mean probability 0.592 / 0.606 / 0.668 against top-1 0.349 / 0.449 / 0.457: over-confident; at p ≥ 0.30, 80 to 89 % of rows stay | gate worth +0.11 / +0.04 / +0.06 tok/s cool before the cost of a width-1 pass on the width-2 shard (+5.4 / +6.5 / +6.1 ms per such pass), +0.24 / +0.18 / +0.13 at the cap |

- The centre with these inputs: 9.59 / 9.16 / 9.04 cool, 9.30 / 8.93 / 8.74 at 2,150, 8.02 / 7.80 / 7.53 at the cap (memo-19:
  9.73 / 9.43 / 8.81, 9.45 / 9.20 / 8.51, 8.16 / 8.07 / 7.35).
- The head's kill line ("top-1 under 0.40 on two subjects") is not met on the prompt set (Yi alone) and met on the official
  prompt (Llama-2 0.258, DeepSeek 0.323). The line names no column; Tom reads the set as primary. The lead decides.
- Which column is the centre: both researchers price on the set (it has the sample size and three subjects in one session)
  and print the official prompt as a row of its own. For a claim round the official row is the forecast (§1 item 2).

## 3. Levers of this round, priced per model

Δ = ms per metric token when the item alone is added to the centre of §2 (set tokens per pass, e 0.65), in the three start
states; `joint20-out.txt` block 3. Bytes are per pass over the weights unless said. P = judgement that it holds near this price
on all three. All *estimated*.

| # | lever (author) | bytes | Δ cool | Δ 2,150 | Δ cap | exact or numerics | P | state |
|---|---|---|---|---|---|---|---|---|
| B7 | own inputs first: the GPU starts the next group on the inputs it produced itself, a kernel queued ahead (Bonnie); **`o` cold** | 0 | −6.3 / −5.6 / −5.2 | −6.7 / −6.1 / −5.6 | −7.7 / −7.2 / −6.6 | CPU rows bit-identical; GPU rows lane numerics, a different summation order, a late norm scale | 0.35 | open; premise needs a device cell (ED1) |
| | the draft's centre, `o` warm (only with N7's chunks or another keep-warm) | 0 | −10.5 / −9.7 / −9.0 | −11.0 / −10.2 / −9.4 | −12.1 / −11.3 / −10.4 | | 0.1 by itself | – |
| B8 | movable boundary (Bonnie) | +0.27 / 0.29 / 0.25 GB of GPU buffer | 0.7 to 0.9 over a shard fixed for 2,150 | 0 | 1.4 to 2.3 at 1,785; 7.6 to 8.5 at the cap (draft's inputs) | output depends on the phone's state unless the GPU is integer-exact | – | **closed inside a decode**; plan: one shard fixed for 2,150 |
| B9 | head proposer for N7 from the top 2 bits of the served Q6_K head (Bonnie); with N7 | read 84 / 42 / 134 MB per two-position screen (× 1.28 of the draft: Ebony); no sidecar | −9.0 / −6.0 / −8.8 | −9.7 / −6.5 / −10.5 | −11.4 / −7.2 / −14.0 | exact output (N7's check) | 0.35 | open; hit rate on decode states unmeasured (T10) |
| | N7 with the rank-512 sketch at T3's misses (1.1 / 0.1 / 1.8 %) | sidecar 41 / 25 / 61 MB, calibration text | −11.0 / −6.5 / −12.4 | −12.1 / −7.0 / −15.1 | −15.1 / −8.0 / −20.9 | exact output | 0.25 | open (DeepSeek passes 0.98 by 0.002) |
| | N7 with the rank-256 sketch at T3's misses (4.3 / 0.7 / 6.7 %) | 20.6 / 12.4 / 30.4 MB | −9.2 / −6.9 / −9.3 | −10.4 / −7.5 / −11.8 | −13.4 / −8.8 / −17.5 | exact output | – | kill line met (Yi, DeepSeek) |
| | B4 for scale | 0 | −6.1 / −2.8 / −8.9 | −7.2 / −3.3 / −10.5 | −10.7 / −4.9 / −15.7 | lane numerics | 0.45 | open (upstream's Q6_K kernel unrun on the 660) |
| B10 | dead tail of the prefill (Bonnie) | 18.9 MB of 3.1 to 3.6 GB per prompt position | 0 (prefill −0.5 %, 0.04 to 0.06 s) | 0 | 0 | exact | – | **dropped** (0.5 %, not 2.8 %: Ebony, *source*) |
| E6 | lossless 11-bit index of the Q4_0 block scale (Ebony) | body × 0.9653: −0.108 / −0.126 / −0.119 GB; 4 KB table per tensor | −1.7 / −1.7 / −1.6 | −1.4 / −1.5 / −1.5 | −0.4 / −0.3 / −0.1 | **bit-identical** | 0.5 (Ebony 0.6) | open; CPU kernel cost decides (T12) |
| G2 | one block scale per 64 weights, integer sum across the pair (Ebony's E2) | body × 0.946: −0.167 / −0.195 / −0.183 GB | −4.2 / −4.5 / −4.1 | −4.3 / −4.5 / −4.1 | −9.9 / −10.4 / −9.3 | numerics; screen +3.4 % / +0.6 % / +0.4 % (± 1.4 / 0.7 / 0.5, *host*) | 0.3 | open; Yi uses two thirds of the budget |
| E3 | skip the attention sublayer of two non-adjacent layers, set chosen per model (Ebony) | −42 / −76 / −76 MB, two joins fewer per skipped layer | −1.9 / −2.5 / −2.4 (on R1c −1.7 / −2.3 / −2.2) | −2.0 / −2.6 / −2.5 | −2.3 / −3.0 / −2.8 | numerics; held-out screen +0.9 % / −2.8 % / +2.2 % (± 2, *host*) | 0.4 for the perplexity alone | open, marginal; removes a function of the model |
| N3 | 3.5-bit GPU shard (memo-19), for scale | GPU shard × 0.778 | −3.9 / −4.3 / −3.8 | −2.9 / −3.5 / −3.5 | −0.7 / −0.9 / −0.8 | numerics, not screened (guess +1.5 to +3.5 %) | 0.3 | open (memo-19 T5) |
| F | persistent kernel (memo-19), for scale | 0 | −16.7 / −15.3 / −14.1 (on R1c −9.0 / −8.4 / −7.7) | −17.3 / −16.0 / −14.7 | −18.3 / −17.2 / −15.7 | lane numerics | 0.25 | the fast kernel does not exist |
| – | acceptance +0.10, for scale | – | −6.8 / −6.4 / −6.4 | −7.2 / −6.7 / −6.8 | −8.4 / −7.8 / −8.0 | exact | – | no mechanism |

**What generalised and what did not (three subjects, same session, *host*).** Generalised: the five closed byte families
(§6) fail on all three with the same margins; at most 2,017 distinct fp16 scales per tensor on all three, so E6 is exact
everywhere; layer 0's attention is fatal to skip and adjacent skipped pairs fail; the 2-bit head planes missed nothing in 2,400
positions. Did not: the cost of any re-encode (Yi +3 to +8 % where the others pay +0.2 to +3 %); the layers E3 picks; the
sketch across text domains (Llama-2 keeps 0.993 at rank 256, Yi and DeepSeek fall to 0.957 and 0.933); the head on the official
prompt (Yi above its set value, Llama-2 0.19 below).

## 4. Disagreements: resolved or stated

### 4.1 Ebony's challenges to the draft (her §7), answered

| item | her challenge | answer |
|---|---|---|
| **B7, the `o` launch** | step 5 cannot keep `o` warm on Yi; with `o` cold the price is −6.2 / −5.5 / −5.4 cool | **Accepted, and for all three subjects, not only Yi.** My step 5 let the GPU take a larger `q‖k‖v` share while the CPU runs attention on its own heads. But the heads whose rows the GPU produced can only be attended after the host sees the GPU's end. Idle before `o` = end-to-seen 111 µs + hand-off 13 + attention on the GPU's 0.47 to 0.55 of the heads + launch 34 + enqueue 14 = **0.27 / 0.30 / 0.28 ms cool, 0.29 / 0.32 / 0.30 at 2,150, 0.36 / 0.41 / 0.37 at the cap** (*estimated*, attention per layer 0.21 to 0.43 ms under N4). R76 has launches warm at host gaps of 0 and 0.1 ms and cold from 0.2 ms (*device*). So `o` is cold everywhere. B7's centre is now −6.3 / −5.6 / −5.2 (her numbers within 0.2 ms at the new inputs); the draft's −10.3 / −9.2 / −9.3 is its upper case. Her P (0.5 for "at least half of the draft") and mine (0.35 at the new centre) say the same thing |
| B7's premise (two kernels queued back to back start without R76's 148 µs gap) | not contradicted and not supported by any measurement; needs a device cell | Agreed. 148 = 111 to 121 (end-to-seen) + 34 (launch) is her decomposition and it is right. No host test decides it (ED1) |
| B7 and N7 | N7's chunks are the cheapest way to warm `o`; the interaction is in neither script | **Agreed and now priced** (`joint20.py`): B7 + N7 + N4 with the head chunks keeping `o` warm, the idle room reduced to attention and guess time. Rank-512 sketch 11.44 / 10.61 / 10.67 cool against R1c's 11.12 / 10.18 / 10.59; planes 11.20 / 10.55 / 10.24. Her draft row "N7 with planes does not beat B4 inside R1" was true with `o` warm; with her own correction it reverses for the sketch on all three and for the planes on Yi and Llama-2 |
| B7 numerics | the own-input column set must be a block-aligned contiguous range: fixes "first rows", excludes N3's ranked rows | Accepted. T5's "ranked rows" arm does not combine with B7 |
| **B8** | output must not depend on the phone's temperature; not acceptable inside a decode without an integer-exact GPU; B8′: choose one of two or three designs once per decode, log it | **Accepted as to B8.** A boundary that follows the clock makes the greedy text a function of heat; the kit's identity checks compare texts between runs. B8 is closed inside a decode unless N1b exists. **B8′ is not accepted as it stands (stated, not resolved):** a design chosen at the first token from the clock state still gives two runs of one prompt two texts when they start in different states; "reproducible given the logged design" is a weaker property than the checks use, and whether it is enough is the lead's reading (§7 item 5). My plan value instead: one shard fixed for 2,150, which loses 0.7 / 0.8 / 0.9 ms cool, 0 at 2,150, 2.3 / 1.9 / 1.4 at 1,785 and 8.5 / 8.5 / 7.6 at the cap (draft's inputs); T7 found no released-start run at 1,555 before second 22 |
| **B9 bytes** | the plane reads `qh` plus `scales` and `d`: 82 of 210 bytes per 256 weights, × 1.28: 84 / 42 / 134 MB | **Accepted** (*source*, `block_q6_K`: 128 + 64 + 16 + 2 bytes; checked today). Priced at her × 1.25 on the screen's time: −9.0 / −6.0 / −8.8 cool. One reservation on her "no copy at all, a strided read": the 82 bytes are the tail of each 210-byte block, so a stream prefetcher may pull the 128 bytes of `ql` between them; from a cool start that would put up to the full head on the bus (12.9 / 6.4 / 20.7 ms per pass is what the full head costs). Unmeasured; a copy is the safe form and ED4 should time both |
| B9 status | after T3 it is no longer only a fallback | Accepted. Rank 256 met its kill line on Yi and DeepSeek. Planes and the rank-512 sketch are within 4 ms on the row split; on the B7 stack the sketch is ahead by 0.2 / 0.1 / 0.4 tok/s. The planes' 0 misses in 2,400 are teacher-forced prose in float; at 1 % redone they lose 0.07 to 0.09 tok/s. T10 decides |
| **B10** | upstream already cuts the last layer to the output rows before its FFN; what is left is 0.5 %, not 2.8 % | **Accepted** (*source*, `lab/llama.cpp-base/src/models/llama.cpp`: `ggml_get_rows(cur, inp_out_ids)` after `build_attn` when `il == n_layer - 1`; read today; a search of current mirrors shows the same guard). The draft counted the FFN that upstream no longer computes. 18.9 MB of 3.1 to 3.6 GB per prompt position, 0.04 to 0.06 s of N2's prefill. Dropped as a lever |
| R1 "needs neither GPU attention nor F" | true, but it needs as many unbuilt things as S1 and its low end is as likely as its centre | Accepted. R1c needs: the lane in the decode graph, N1, the W-position CPU kernel, B7's accumulate and column-range GPU kernel with queue-ahead, a head route (B4's Q6_K kernel on the 660, or N7), N4. B7's low end (no gain) leaves 10.30 / 9.54 / 9.95 cool |
| R1's tokens per pass | re-price when Tom reports | Done (§1, §5) |

### 4.2 Bonnie's review of Ebony's levers

| item | her position | review |
|---|---|---|
| E6 is exact and "has no sequential decoder" | body × 0.965, P 0.6 | **Agreed; it is the cleanest item of the round.** Upstream's Adreno path already keeps the nibbles and the scales in separate buffers (*source*, `ggml_tensor_extra_cl_q4_0`: `q`, `d`), so on the GPU shard E6 replaces one buffer and adds a 4 KB table. On the CPU the field extract and table load are scalar and off the vector pipes that bind the A78 (T1 §1.2), so the count favours it. My P 0.5: it needs a re-laid CPU shard in memory (the mapped file is then not read), which is arm A′'s kind of copy on a phone where residency was the hard part |
| E6 "CPU side switched per clock state" if its kernel is dearer | – | Not available: switching needs both layouts resident. It is on or off per load. At a kernel 5 % dearer the stack still gains cool and at 2,150 (+0.15 to +0.2 tok/s) and loses 0.08 to 0.10 at the cap; at 10 % it is zero at 2,150 (her row). **Resolved:** her kill line (1.10) stays; the CPU side is adopted only under 1.05, otherwise the GPU shard alone (−0.7 ms) |
| G2's kernel "6 of 8 by count" | CPU arithmetic × 1.33 | **Holds under T1's A78 rules as far as a count can:** per 64 weights 8 integer operations, one SCVTF (V0, two cycles), one FMLA: 5.5 cycles against 0017's 7 without the scalar steps, 6.5 against 9 with them: 0.72 to 0.79 (*estimated*; 6 of 8 is 0.75). At 6.5 of 8 the stack loses nothing cool and 0.2 tok/s at the cap. The 1 % of escaped blocks need a fix-up path that the count does not hold |
| G2 screen on Yi +3.4 % ± 1.4 | P 0.3 on all three | Agreed. With the lane and anything else in the same +5 %, Yi has no room for a second numerics lever; a 1,530-token float screen cannot place Yi between +2 and +5. The gate's tool decides (T13) |
| E3 "+0.9 / −2.8 / +2.2 %, marginal" | kept as a test | Agreed on rank (last). Two additions: the layers were chosen on test chunks 1 and 2 of the same file the held-out chunks come from, so T15 must choose on train text; and the budget counts perplexity only, while E3 deletes a function of two layers. That is the owner's call, not a pricing matter (§7 item 4) |
| X1n: "N7 with planes does not beat B4 inside R1" | −0.3 / −0.1 / −0.6 tok/s | Reversed by her own B7 correction (§4.1 row 3) |
| P(12 on all three) | 0.01 to 0.02, unchanged | **Stated, not resolved.** Mine is 0.005: Llama-2 is short at 2,150 in every stack, and on the scored prompt by 1.5 tok/s or more |

## 5. Stacks

`joint20-out.txt` block 2; tok/s, 32 tokens, *estimated*; (gap to 12 in ms per metric token). R1c = B7 with `o` cold + B4 + N4.
"n" and "s" stacks use N7 (planes, or the rank-512 sketch) instead of B4, with `o` warm behind the head chunks.

**At the prompt set's tokens per pass (1.306 / 1.402 / 1.426):**

| stack | cool | 2,150 at the first token | 1,555 cap | budget it spends (*host* screens) |
|---|---|---|---|---|
| centre base | 9.59 / 9.16 / 9.04 | 9.30 / 8.93 / 8.74 | 8.02 / 7.80 / 7.53 | – |
| R1, `o` warm (the draft's centre at the new inputs) | 11.66 / 10.63 / 11.00 | 11.51 / 10.46 / 10.89 | 10.15 / 9.28 / 9.72 | lane only |
| **R1c** | 11.12 / 10.18 / 10.59 (+6.6 / +14.9 / +11.1) | 10.96 / 10.03 / 10.46 (+7.9 / +16.4 / +12.3) | 9.72 / 8.94 / 9.38 | lane only |
| R1 with B7 at its low end | 10.30 / 9.54 / 9.95 | 10.12 / 9.36 / 9.79 | 9.04 / 8.39 / 8.83 | |
| R1n (planes, 0.2 % redone; at 1 %: −0.07 to −0.09) | 11.20 / 10.55 / 10.24 | 11.02 / 10.36 / 10.08 | 9.77 / 9.13 / 8.98 | lane only; output identical |
| R1n with the rank-512 sketch | 11.44 / 10.61 / 10.67 | 11.34 / 10.42 / 10.57 | 10.15 / 9.19 / 9.59 | |
| X1c = R1c + E6 | 11.35 / 10.39 / 10.83 | 11.16 / 10.21 / 10.66 | 9.77 / 8.95 / 9.40 | lane only |
| **X1s = R1n (sketch) + E6** | **11.68 / 10.80 / 10.87** (+2.3 / +9.2 / +8.6) | **11.54 / 10.61 / 10.77** (+3.3 / +10.9 / +9.6) | 10.20 / 9.21 / 9.61 | lane only; output identical |
| X2c = X1c + N3 | 11.84 / 10.82 / 11.30 | 11.41 / 10.47 / 10.96 | 9.82 / 9.03 / 9.48 | N3 (not screened) |
| X2e = R1c + G2 | 11.59 / 10.62 / 11.05 | 11.47 / 10.47 / 10.93 | 10.72 / 9.83 / 10.29 | +3.4 / +0.6 / +0.4 % |
| X2es = R1n (sketch) + G2 | 11.93 / 11.04 / 11.11 | 11.85 / 10.88 / 11.02 | 11.18 / 10.11 / 10.47 | as X2e |
| **X3es = X2es + E3** | **12.13 / 11.29 / 11.34** (−0.9 / +5.3 / +4.9) | **12.06 / 11.12 / 11.25** (−0.4 / +6.6 / +5.6) | 11.38 / 10.34 / 10.70 | +4.3 / −2.2 / +2.6 % if they add |
| X4 = X1c + N3 + E3 + F | **13.44 / 12.15 / 12.63** (−8.9 / −1.0 / −4.2) | 12.96 / 11.75 / 12.25 (−6.2 / +1.8 / −1.7) | 10.98 / 10.00 / 10.47 | N3 + E3 |
| X4e = X2e + E3 + F | 13.14 / 11.87 / 12.33 (−7.2 / +0.9 / −2.3) | 13.03 / 11.75 / 12.21 (−6.6 / +1.8 / −1.5) | **12.10 / 10.97 / 11.45** | G2 + E3 |
| memo-19 S1 = B1 + B4 + N4 (needs GPU attention) | 11.79 / 10.76 / 11.15 | 11.66 / 10.64 / 11.02 | 10.39 / 9.55 / 9.92 | lane + B1 |
| memo-19 S3 = S1 + N3 + F | 13.45 / 12.06 / 12.48 | 13.15 / 11.84 / 12.33 | 11.28 / 10.27 / 10.65 | N3 |

**Sensitivity: the official prompt's tokens per pass (host text 1.391 / 1.185 / 1.333; 31 pairs, one prompt):**

| stack | cool | 2,150 at the first token | 1,555 cap |
|---|---|---|---|
| centre base | 10.16 / 7.90 / 8.51 | 9.86 / 7.67 / 8.22 | 8.51 / 6.69 / 7.08 |
| R1c | 11.77 / 8.79 / 9.98 | 11.62 / 8.63 / 9.85 | 10.31 / 7.68 / 8.82 |
| X1s | 12.36 / 9.34 / 10.26 | 12.23 / 9.13 / 10.14 | 10.82 / 7.91 / 9.05 |
| X3es | 12.84 / 9.77 / 10.70 | 12.78 / 9.58 / 10.60 | 12.06 / 8.89 / 10.08 |
| X4 | 14.21 / 10.52 / 11.93 | 13.73 / 10.12 / 11.54 | 11.65 / 8.59 / 9.86 |
| X4e | 13.89 / 10.28 / 11.64 | 13.81 / 10.13 / 11.51 | 12.82 / 9.45 / 10.78 |
| the same at the phone text's 1.455 / 1.143 / 1.391: R1c; X4e | 12.26 / 8.51 / 10.36; 14.46 / 9.97 / 12.08 | 12.11 / 8.35 / 10.23; 14.39 / 9.81 / 11.95 | 10.75 / 7.43 / 9.17; 13.37 / 9.15 / 11.20 |

- **Tokens per pass that 12 needs** (steady; cool | 2,150 | cap): R1c 1.38 / 1.65 / 1.60 | 1.44 / 1.72 / 1.67 | 1.64 / 1.96 / 1.88;
  X2e 1.32 / 1.57 / 1.52 | 1.37 / 1.64 / 1.59 | 1.47 / 1.76 / 1.70; X4e 1.14 / 1.37 / 1.33 | 1.20 / 1.44 / 1.40 | 1.29 / 1.55 /
  1.50. Measured: set 1.31 / 1.40 / 1.43, official 1.39 / 1.19 / 1.33 (*host*). Yi has the tokens for X2e from a cool start only
  at its official-prompt value; Llama-2 and DeepSeek have them only with F, and Llama-2 only on the set.
- **Composition.** B7 and B1: one or the other (draft). B7 and F: F contains B7. B4 or N7: N7 on B7 without F, B4 with F or with
  B1. N7's sketch or B9's planes: T10. E6 with everything; with G2 it would index the grouped scales (not measured, not
  priced). G2, N3, E3: on Yi the budget holds one. B8: not inside a decode. N5: only at the cap, about +0.2 tok/s.
- **What X1s needs, all unbuilt:** the lane inside the decode graph; N1; the W-position CPU kernel; B7's GPU kernel variant and
  queue-ahead at the gap it assumes; the exact Q6_K head on the GPU in chunks that do not delay the lane's own launches; a
  proposer that misses under 2 %; N4; E6 on both engines. X4e adds G2's two kernels inside the budget, E3, and a fast F.

## 6. Closures of this round (one line each, so that they are not proposed again)

| idea | closed by | number |
|---|---|---|
| Low rank + on-demand residual; `gate‖up` on an activation subspace | Bonnie, *host* | best net 0.02 bit per weight of 4.5; 22 to 41 % of the input energy outside the top 1,024 directions |
| Delta or output reuse across consecutive tokens, exact and inexact | Bonnie, *host* | 1 to 4 % of Q8 codes repeat, no block repeats; delta loses to magnitude thresholding at `a`, `f`, `h` in every layer but 2 of DeepSeek's 30 at `f` |
| Progressive-precision dots with exact bounds; certified head argmax | Bonnie, *host* | 0.00 to 0.02 % of signs certified, bound 45 to 65 × the error; winning cosine 0.11 to 0.17, no head row pruned |
| Layer-similarity shared reads | Bonnie, Ebony, *host* | cosine ≤ 0.006, nibbles at chance |
| E1 factored scales (SF4, SF6); E4 one integer scale per activation vector; E5 11 or 8 levels; SF0; G4; G8 | Ebony, *host* screens | Yi +3.8 % (SF6); +4.6 to +6.4 % (E4, Llama-2); +3 to +8 % (E5); +7.9 % (SF0, Yi); +4.6 to +5.3 % and +5.8 % (G4, G8, Yi) |
| Static RoPE-pair pruning, value-dimension pruning, uniform high-layer attention, the parallel block, four or more attention sublayers skipped | Ebony, *host* screens | 25 % of pairs +10.4 / +3.8 / +14.8 %; parallel block in the last quarter +24 % / +2.3 % / +34 %; four layers +2 to +5 % (Yi), +8.5 % (DeepSeek) |
| N8 hindsight draft | Tom, *host* (T3) | agreement share 0.11 to 0.12, accuracy inside 0.40 / 0.46 / 0.67 |
| N7's rank-256 sketch as memo-19 priced it | Tom, *host* (T3) | 0.957 / 0.993 / 0.933 against the 0.98 line; memo-17's values came from a same-dump basis |
| N2's prefill at 5 of 8 operations per extra position at k = 16 | Tom, *host* (T1) | 0.705 to 0.75 per position; × 1.06 to 1.19 on the prefill's mat-vec time (N2 itself stands: T7) |
| B7's warm `o` launch through "own heads first" | Ebony's review; this memo | idle 0.27 to 0.41 ms against a warm limit under 0.2 ms |
| B8 inside a decode with a half-precision GPU | Ebony's review | text would depend on the phone's heat |
| B10 as a lever | Ebony's review, *source* | 0.5 % of the prefill |
| A response cache for the official prompt; a head fitted to the official prompt | Ebony; this memo | they would measure a cache hit or a memorised text, not the runtime: not proposed |

Ebony's `ebony_att20.py` failure on Llama-2 (dense perplexity 32,009) was Metal running out of memory under other agents' jobs
and returning zeros, not a logic error: rerun alone it gives 5.7928 and the self-check passes; both of her scripts now stop at
the first dead layer. The first-session numbers of that script are not used anywhere above.

## 7. Owner decisions needed

1. **Llama-2 on the scored prompt.** As measured, the head gives 1.14 to 1.19 tokens per pass there and every priced stack
   stays at about 10.5 tok/s or under on Llama-2 (*estimated*). Options: (a) continue toward a below-goal result and report it per
   model (memo-19 item 7, still open); (b) spend the next round on acceptance only (a better head or a draft layer, trained on
   general text, never on the scored prompt); (c) record "no, with numbers" for 12 on all three. The lead also has to read the
   head's kill line (set: not met; official prompt: met).
2. **A probe round** (memo-19 item 1, still open). The cells that decide B7, E6, G2 and B9 (§8, ED1 to ED4) fit the same
   model-free kit as memo-19's D2 to D5. Nothing on the host makes any of them certain.
3. **Copies.** E6 and G2 need the CPU's shard re-laid in memory (the mapped file is then not read in the decode) beside the
   GPU's shard: arm A′'s kind of copy, extending memo-19 item 2.
4. **E3 and the budget.** E3 passes or fails on perplexity alone but removes the attention of two layers; is the perplexity
   budget a sufficient test for that, or does the owner want it excluded? And on Yi the +5 % holds one of G2, N3, E3.
5. **Identity under a state-dependent design (B8′).** Is "the text is reproducible given the logged shard design" enough for the
   kit's identity checks, or must the text be a function of the prompt alone? Bonnie reads the second; Ebony proposes the first.
6. **Sidecars.** N7 with a rank-512 sketch needs 41 / 25 / 61 MB derived from the served head and a calibration text (twice
   memo-19's item 3); B9 needs none but may need a copy of 84 / 42 / 134 MB; E3 needs two integers per model chosen on a text.
7. **Streaming** (memo-19 item 6, still open). N7 hands tokens over one pass late. It now matters more: N7 is the preferred
   head route on the B7 stack.

## 8. Test list (host, for Tom) and try list

Numbers continue memo-19's T1 to T9; Ebony's IDs in brackets (`ebony-inventions.md` §8). Every build is env-gated, off by
default and model-generic.

| # | test | decides | kill |
|---|---|---|---|
| T10 (ET5) | in `tom_t3_analyse.py`, on the existing set, official and phone dumps: the `qh` plane of the served head with and without its sub-block scales, exact token inside the plane's top 16 / 64 / 256; the sketch's top 1,024 and 4,096 at both ranks | the proposer for N7 | planes miss more than 0.5 % at 64 on any subject: B9 closed; rank 512 under 0.98 on any subject: the sketch closed |
| T11 (new) | no new dump: tokens per pass and head top-1 per prompt over the 32 prompts of the set, in 31-pair windows; where the official prompt's 1.391 / 1.185 / 1.333 lies in that spread; then one retrain of Llama-2's head at memo-09's 3,000 prompts, scored on the same three columns | whether Llama-2's official value is ordinary prompt-to-prompt spread or a property of that prompt; how much of −0.048 top-1 is the smaller training set | official value below the set's 10th percentile on Llama-2 after the retrain: plan every Llama-2 row at the official value |
| T12 (ET1) | E6 behind a knob in the CPU backend (new series): per-chunk `llama-perplexity` equal to stock at `-ub 1`, `-ub 32`, `-b 512` on two subjects; operations per 32 weights in the kit's Android build; paired host time against 0017 (T1's method) | E6 | any chunk differs; kernel above 1.10 × 0017 closes the CPU side (GPU shard only, −0.7 ms); adopted on the CPU only under 1.05 |
| T13 (ET2, with memo-19 T5) | patch 0006's re-encode knob extended to G2 (one scale per 64 weights, both escape rules, activation scale per 64) and to N3 on the first rows; 40 chunks at `-b 512` and `-ub 1`, three subjects | G2, N3, and which of them Yi's budget takes | above same-build stock × 1.035 on any subject |
| T14 (ET3) | G2's grouped kernel at k = 1 and k = 2 in T1's bench: identity against a scalar reference, operations per 32 weights in the Android build, A78 issue count, paired host time, the escape fix-up included | G2's price | more than 6.5 of 8 at k = 1, or host time above 0.82 of 0017 |
| T15 (ET4) | E3 behind a knob; two non-adjacent layers per subject chosen on wikitext-2 **train** by sets, not singles; 40 chunks, both settings; a page of greedy outputs on the prompt set beside stock's | E3 | above stock × 1.02 on any subject |
| T16 (ET6) | no build: B7's schedule as a discrete-event run on R76's per-join distributions (`e2s_us`, launch, idle-to-cold) instead of constants; `o` cold as the default; variants: N7's head chunks before `o` (chunk length against the delay they add), and attention with the current token's own term last | B7's price per subject; whether anything short of F warms `o` | B7 under 3 ms per token on any subject at 2,150 |
| T17 (new) | B7's numerics in the CPU emulation (patch 0006's knob): the "GPU" rows as two partial sums over a contiguous column range, norm scale applied last, half precision; per-chunk perplexity at `-b 512` and `-ub 1`, two subjects; greedy tokens on the prompt set against the lane's | B7's label | above same-build stock × 1.01 |

- T10 and T11 cost minutes to an hour and are worth doing whatever is decided; T12 is the only exact item.
- From memo-19, still open: T2 (N1 under PoCL), T6 (N4), T8 (F under PoCL), T9 (B2 + B3). T4 (B1) only if B1 is preferred to B7.

**Try list (device candidates; none is proposed for a kit now; each needs the owner's exception and a pre-registration).**
All fit memo-19's model-free probe kit (D2 to D5 there stand).

| # | cell | what a pre-registration would test | kill |
|---|---|---|---|
| ED1 | two kernels queued behind one flush on the Adreno 660, the second on a different column range accumulating into the same outputs; plus the idle-to-cold curve at host gaps of 0.1 to 0.5 ms and one arm with a short filler kernel in the gap | B7's premise (start gap), the accumulate kernel's rate, where "warm" ends, whether a filler keeps `o` warm | gap above 60 µs, or rate under 0.9 of the general kernel |
| ED2 | E6's indexed buffer through the GPU kernel and the CPU kernel beside it, at 2,419 and at a held 1,555 | bus draw × 0.965 at an unchanged weight rate | GPU weight rate under 0.95 of Q4_0's |
| ED3 | G2's CPU kernel at one and two positions beside the GPU, the same two clock states | the arithmetic gain the count predicts (× 1.33 at the cap) | under × 1.15 at 1,555 |
| ED4 | the `qh` plane screen of the three head shapes on four threads, as a strided read of the served blocks and as a copy, cool and at 1,555 | ms per two-position screen against 9.8 / 4.9 / 15.6 (at 1,555); whether the strided read drags `ql` onto the bus | above 1.5 × that |

## 9. Next questions (ranked; input to the lead, not a queue)

1. Is Llama-2's 1.14 to 1.19 tokens per pass on the scored prompt a property of that prompt or of this head (T11)? It is worth
   more than every lever of two rounds.
2. Is there a way to raise acceptance by 0.2 on general text that a laptop can train (memo-19's B6, unpriced this round)? At
   +0.10, R1c gains 5.4 to 5.8 ms; nothing else left without F is that large.
3. What warms the `o` launch short of F: N7's chunks, a filler kernel, attention with the own term last (T16, ED1)? It is 4 ms.
4. Planes or sketch for N7 (T10), and does the owner accept either copy or sidecar?
5. Is G2 inside the budget on Yi with the gate's tool (T13), and does its kernel hold 6 of 8 with the escapes (T14)?
6. Is E6's CPU kernel within 5 % (T12)?
7. Why is Yi three to ten times more sensitive to any re-encode than the other two (Ebony's question 6)? It bounds N3 on Yi.
8. Still open from memo-19: the second column on the Adreno 660 (D2) and the clock after a batched prefill with the lane on (D3).

## 10. Sources (2026-12-09)

- llama.cpp `docs/backend/OPENCL.md` at HEAD (search summary only, not read): lists Q4_0 and Q6_K among supported types and
  says Adreno 6xx phone GPUs are likely not supported because of the driver and compiler; no source names the Adreno 660. The
  project's own R74 to R76 ran OpenCL kernels on the 660 (*device*); upstream's Q6_K head kernel (B4) is unrun there.
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md>,
  <https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/docs/backend/OPENCL.md>,
  <https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu>
- The last layer's row cut (`inp_out_ids`) in current llama.cpp mirrors (search summary only; the same guard as in the pinned
  tree): <https://huggingface.co/CrashOverrideX/Quillan-Ronin/blob/main/llama.cpp/src/models/granite.cpp>,
  <https://arai.searchfox.org/firefox-main/source/third_party/llama.cpp/src/llama-model.cpp>
- Q4_0 block layout in third-party reimplementations; one search found no dictionary or index coding of the block scales
  (not a proof of novelty for E6): <https://docs.rs/crate/oxillama-quant/0.1.0/source/src/reference/q4_0.rs>,
  <https://docs.rs/ruvllm/2.2.0/src/ruvllm/gguf/quantization.rs.html>
- Bonnie's and Ebony's own sources: `memo-20-work/bonnie-inventions.md` §6 and `memo-20-work/ebony-inventions.md` §11 (every
  one of them a search summary).
- Repository: memo-19 and `memo-19-work/` (`bonnie_base19.py`, `bonnie-base.md` for the warm and cold launch rows of R76,
  `tom-host-tests.md`); `memo-20-work/` (both notes, `inv20-out.txt`, `ebony-inv20-out.txt`, `joint20.py`, `joint20-out.txt`);
  `lab/llama.cpp-base` at `620d2225c` (`src/models/llama.cpp`, `ggml/src/ggml-common.h` `block_q6_K`,
  `ggml/src/ggml-opencl/ggml-opencl.cpp` `ggml_tensor_extra_cl_q4_0`), read today.

**Not done:** no device run, no build, no kernel written, no `llama-perplexity` run. Ebony has not read this memo, so §4.1's
B8′ and B9 reservations and §4.2 are unanswered by her. The official-prompt rows rest on one prompt and one head per subject
trained on 1,500 prompts. The planes' miss rate (0.2 %) and the rank-512 miss rates are from different texts and neither is
from a lane decode. "N7's chunks keep `o` warm" is memo-19's assumption carried over; the delay a chunk adds to the lane's own
launch is not modelled. The 1,785 column was not re-run (memo-19: the centre keeps 46 % of the cool gain there). B8's losses
are at the drafts' tokens per pass. G2 with E6's index, B6 and the 128-token decodes were not re-priced. The idle time before
`o` uses the model's attention time per layer, which is a fit to R81, not a lane measurement.

*Note 2026-12-10 (annie): the owner answered section 7; the answers and what follows from them are recorded in [STATUS.md](../STATUS.md), block "Update 2026-12-10 (owner decisions on memo-20 section 7)". The text above is unchanged.*
