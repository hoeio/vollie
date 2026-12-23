# memo-29 lane A (Bonnie): working backwards from 12 tok/s

- **Date / author:** 2026-12-23, bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-23. Ebony (lane B) has not read this. Not
  committed. No verdict here; the lead decides.
- **Labels:** *device* (quoted from R69 to R85), *host* (quoted), *estimated* (arithmetic). **Every tok/s and ms priced here is
  *estimated*.** Nothing ran on the phone, no model was loaded, nothing was built, no perplexity was run. Triples are
  Yi / Llama-2 / DeepSeek. Nothing is said about upstream llama.cpp or about models beyond what the repository's rounds measured,
  so no web search was made.
- **Work files:** `bonnie_need12.py`, output `bonnie-need12-out.txt` (30 s, one core at `nice -n 19`). It loads memo-28's
  `bonnie_price28.py` unchanged, re-runs its asserts, and asserts that its own term split sums to memo-28's layer and reproduces
  10.23 / 9.03 / 8.90.
- **States:** "2,150" and "1,555" are memo-28's (A78 2,208 and 1,555 MHz in the model). PD start (token-1 excess 0), head on the
  CPU with H1, KS on, as memo-28's AS + KS.

## 1. Answer

1. **Requirement.** One pass may cost 79.4 / 76.6 / 77.5 ms (83.3 less the spread, times 32 / 33 for the app's unused graph).
   At the measured bus sum of 45.2 GB/s (*device*, R76) and joins of 34 µs, the body may read at most **2.94 / 2.93 / 2.65 GB
   per token at 2,150 and 2.81 / 2.84 / 2.44 GB at 1,555**, of a 3.11 / 3.64 / 3.42 GB body. With today's measured joins it is
   2.41 / 2.38 / 2.16 GB. The best stack from measured parts reads 2.47 / 2.99 / 2.83 GB at 37.2 to 37.7 GB/s with 27.0 / 23.8 /
   29.8 ms of overhead: it would need 47 / 57 / 59 GB/s, and the last two are above the bus sum, so no rate fixes Llama-2 or
   DeepSeek alone.
2. **Largest single gap.** Yi: the joins (17.2 ms; removing them alone passes at 2,150). Llama-2: dense k and v, 0.60 GB and
   about 12 ms of mat-vec that Yi does not pay. DeepSeek: the same k and v (0.57 GB, about 11 ms) and the head (10.9 ms at 2,150,
   13.9 at 1,555, against 3.4 / 4.3 on Llama-2).
3. **If R86 kills GPU column sparsity, nothing priced reaches 12 on Llama-2 or DeepSeek.** Best design left, FF (section 3):
   **12.57 / 10.75 / 10.47 at 2,150 and 11.93 / 10.35 / 9.90 at 1,555** with k1zm at 20.8 GB/s and 68 µs chain joins;
   10.73 / 9.32 / 9.22 from measured parts. With every hypothetical in this memo on top (GPU rows unmasked, F) it is
   14.31 / 11.91 / 11.59. The lead's R86 draft says the same of this branch; this memo adds 0.1 to 0.5 tok/s to it, not a route.
4. **Budget.** On a lane whose GPU reads dense rows, one point of skipped share on the CPU strips is worth about 0.5 ms, and 1 %
   of perplexity buys 2.4 to 4.9 points at the margin, so **1.2 to 2.5 ms per 1 %** (0.7 on Yi above 42 %). Nothing measured in
   the repository buys clearly more per 1 %, with one exception (two attention sublayers on Llama-2, 0.9992, about 2.2 ms).
   The better move is not a different spend but a cheaper rule: with dense GPU rows, masking the GPU's rows saves no bytes and
   still costs perplexity. Left unmasked, the same budget should carry 7 to 10 more points on the CPU (hypothesis, section 4).

## 2. Question 1: the token and the frontier

### 2.1 Where the 83.3 ms would have to come from (ms per metric token; `bonnie-need12-out.txt` 1a)

mv = mat-vec time of a stage until both engines have read their bytes; joins = launch, hand-off and slack; wait = end-to-seen.

| stack, state | subject | FFN mv | attention mv | KV attention | head | joins | wait | other | pass | budget | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AS + KS, measured parts, 2,150 | Yi | 50.9 | 15.5 | 0.0 | 6.8 | 12.5 | 4.7 | 3.0 | 93.4 | 79.4 | 10.23 |
| | Llama-2 | 51.7 | 27.7 | 0.2 | 3.4 | 12.5 | 4.0 | 3.7 | 103.2 | 76.6 | 9.03 |
| | DeepSeek | 49.8 | 26.2 | 0.0 | 10.9 | 11.7 | 3.3 | 3.8 | 105.7 | 77.5 | 8.90 |
| AS + KS, measured parts, 1,555 | Yi | 50.9 | 16.5 | 0.0 | 8.7 | 12.5 | 4.7 | 4.1 | 97.3 | 79.4 | 9.83 |
| | Llama-2 | 51.7 | 29.2 | 0.0 | 4.3 | 12.5 | 4.0 | 5.1 | 106.8 | 76.6 | 8.74 |
| | DeepSeek | 49.8 | 26.9 | 0.3 | 13.9 | 11.7 | 3.3 | 5.3 | 111.1 | 77.5 | 8.48 |
| memo-28's passing row (S2 kg 1.1, k1zm 20.8, chain 34 µs), 2,150 | Yi | 34.9 | 11.7 | 0.1 | 6.8 | 4.4 | 0.0 | 3.0 | 60.8 | 79.4 | 15.60 |
| | Llama-2 | 35.9 | 25.2 | 0.3 | 3.4 | 4.4 | 0.0 | 3.7 | 72.8 | 76.6 | 12.60 |
| | DeepSeek | 34.6 | 23.7 | 0.0 | 10.9 | 4.1 | 0.0 | 3.8 | 77.1 | 77.5 | 12.06 |
| the same, 1,555 | Yi | 34.9 | 12.6 | 0.0 | 8.7 | 4.4 | 0.0 | 4.1 | 64.7 | 79.4 | 14.68 |
| | Llama-2 | 35.9 | 26.6 | 0.0 | 4.3 | 4.4 | 0.0 | 5.1 | 76.3 | 76.6 | 12.05 |
| | DeepSeek | 34.6 | 24.4 | 0.3 | 13.9 | 4.1 | 0.0 | 5.3 | 82.5 | 77.5 | 11.31 |
| CPU only, S1, 1,555 (token-1 excess as R81) | Yi | 95.0 | 26.5 | 2.7 | 8.7 | 0 | 0 | 3.8 | 136.7 | – | 6.85 |
| | Llama-2 | 94.7 | 47.0 | 8.1 | 4.3 | 0 | 0 | 4.8 | 158.9 | – | 5.72 |
| | DeepSeek | 88.5 | 43.9 | 6.6 | 13.9 | 0 | 0 | 5.0 | 157.8 | – | 5.77 |

- KV attention is near 0 on the lane rows because KS hides it in the CPU's wait; it is 2.7 / 8.1 / 6.6 ms CPU only.
- Even memo-28's passing row leaves DeepSeek 0.4 ms at 2,150 and misses by 5 ms at 1,555; the head's 3 ms rise with the clock is
  more than half of that miss.
- CPU only: 12 needs the body read in 60.7 / 52.9 / 45.2 ms, 51 / 69 / 76 GB/s, against 29.9 (*device*, R69, R72).

### 2.2 The frontier: body GB per token ≤ joint rate × (pass budget − overhead)

Overhead = head + KV attention + joins + wait + other, taken from AS + KS at each join cost. GB that the body may read:

| state | overhead case (ms) | at 41.3 GB/s (R74 CPU + GPU) | at 45.2 (R76 bus sum) | at 51.0 (LPDDR5 nominal, recalled) |
|---|---|---|---|---|
| 2,150 | measured joins (26.0 / 23.9 / 29.8) | 2.20 / 2.18 / 1.97 | 2.41 / 2.38 / 2.16 | 2.72 / 2.69 / 2.44 |
| | chain 68 µs (18.6 / 16.1 / 22.9) | 2.51 / 2.50 / 2.26 | 2.75 / 2.74 / 2.47 | 3.10 / 3.09 / 2.78 |
| | chain 34 µs (14.3 / 11.7 / 18.8) | 2.69 / 2.68 / 2.42 | 2.94 / 2.93 / 2.65 | 3.32 / 3.31 / 2.99 |
| | F (12.5 / 10.0 / 17.2) | 2.76 / 2.75 / 2.49 | 3.02 / 3.01 / 2.73 | 3.41 / 3.40 / 3.08 |
| | floor: head and other only (9.8 / 7.1 / 14.8) | 2.87 / 2.87 / 2.59 | 3.15 / 3.14 / 2.84 | 3.55 / 3.54 / 3.20 |
| 1,555 | measured joins (29.1 / 26.0 / 34.4) | 2.08 / 2.09 / 1.78 | 2.27 / 2.29 / 1.95 | 2.57 / 2.58 / 2.20 |
| | chain 34 µs (17.2 / 13.8 / 23.5) | 2.57 / 2.60 / 2.23 | 2.81 / 2.84 / 2.44 | 3.18 / 3.21 / 2.75 |
| | F (15.4 / 12.0 / 21.9) | 2.64 / 2.67 / 2.30 | 2.89 / 2.92 / 2.51 | 3.26 / 3.29 / 2.84 |
| | floor (12.8 / 9.4 / 19.2) | 2.75 / 2.78 / 2.41 | 3.01 / 3.04 / 2.64 | 3.40 / 3.43 / 2.97 |

Full body 3.11 / 3.64 / 3.42 GB; P1's strips on every engine would read 1.95 / 2.35 / 2.26 GB if k and v were strips too
(they are dense on Llama-2 and DeepSeek, +0.21 / +0.20 GB).

**What bounds each axis (*device*):**

| axis | bound | source | where the best measured stack sits |
|---|---|---|---|
| joint rate | 45.2 GB/s bus sum; 41.3 CPU + GPU rows; GPU rows 28.86 alone, 24.5 beside the CPU; CPU 29.9 alone; K1 16.6 of touched bytes | R76 x4s; R74; R84; R69, R72; R84 A2 | 37.2 / 37.7 / 37.3: K1 at 16.6 leaves 4 GB/s of the CPU's bus share (20.7) unused |
| bytes | full body; kept share 0.58 / 0.60 / 0.62 on the strips (*host*, P1), k and v dense on the MHA subjects | `tom-p1.md` sections 4.5, 7 | 2.47 / 2.99 / 2.83 GB: only the CPU's rows are strips |
| overhead | joins 34 µs warm launch, 206 cold, 111 end-to-seen, 50 slack (slack is judgement); head × 0.731; spread | R76 G2; R81 M2; R81 | 27.0 / 23.8 / 29.8 ms, of which joins and wait 17.2 / 16.5 / 15.0 |

**Distance.** At its own overhead the measured-parts stack needs 47.1 / 56.7 / 59.4 GB/s at 2,150 (50.1 / 59.0 / 65.9 at 1,555)
and has 37.2 to 37.7. At the bus sum with 34 µs joins it would have to read 2.94 / 2.93 / 2.65 GB and reads 2.47 / 2.99 / 2.83:
Yi is inside, Llama-2 0.06 GB out, DeepSeek 0.18 GB out. So the three axes rank, per subject: Yi overhead; Llama-2 overhead,
then rate, then bytes; DeepSeek all three, and its head is 7.5 ms that neither of the others pays.

## 3. Question 2: GPU dense rows only

### 3.1 What the dependencies allow

| idea from the brief | dependency | result |
|---|---|---|
| GPU owns whole layers | layer l + 1 reads layer l's output; the other engine has nothing of this token left to run | **not valid** as a way to run both engines at once |
| GPU owns whole tensors | only tensors with the same input are independent: q, k, v and gate, up | valid; it is memo-28's KD, **closed by price** (8.27 / 7.10 / 7.09), and each stage still joins |
| GPU owns whole **neurons** of the FFN (FF below) | y = Σₙ down[:, n] · act(gate[n] · x) · (up[n] · x): a neuron's term needs x only | **valid**; one join per FFN instead of two |
| GPU owns whole attention heads | a head's q, k, v rows, its attention and its `o` columns need x and that head's stored keys only | valid, but needs attention and a key store on the GPU (memo-19 B1, never run on the 660); KS replaced it (memo-24 section 2.2) |
| attention and FFN overlapped | FFN(l) reads `o`(l); attention(l + 1) reads FFN(l) | **not valid**. The only free overlap is scoring earlier positions (needs q) beside k and v: that is KS, already in the base |
| one engine on the tail, the other on the next head | layer 0 of token t + 1 needs the head's argmax of token t | **not valid** without a guess (N7, memo-19; the family is set aside). The app's unused 33rd graph is the only exact slack and DD was refused (owner, 2026-12-14) |
| per tensor, which engine owns the skipped columns | none | with a dense GPU every skipped column is the CPU's; the row share per stage is already searched |
| the rule only where it saves the binding engine | none | **new piece:** do not mask the GPU's rows (section 4) |

### 3.2 FF: the FFN as one stage

Each engine owns a fixed, block-aligned range of FFN neurons. The GPU runs three kernels behind one flush: its gate and up rows,
the product, and its `down` columns as a dense sub-matrix of its own shard; 14 µs per further enqueue (*device*, R76). The CPU
runs K1 strips on its neurons. One share balances the whole FFN. Numerics: each `down` row is two partial sums (declared, small).

Nearest closed or parked entry: **memo-19 B1 and row 3a** ("B1 for the FFN only", −2.4 ms, test T4 and device cell D5 never run),
and C2b, where B1 sat on GPU strips and needed a kept list inside the kernel (memo-24, "in-kernel test"). What differs: with dense
GPU rows there is no kept list to hand over, and this is its first price on the strip model.

| GPU dense rows, CPU strips, KS | 4 stages (memo-28) | FF | joins per token |
|---|---|---|---|
| K1 16.6, measured joins | 10.23 / 9.03 / 8.90 \| 9.83 / 8.74 / 8.48 | **10.73 / 9.32 / 9.22 \| 10.28 / 9.01 / 8.77** | 128 / 128 / 120 → 96 / 96 / 90 |
| K1 16.6, chain 68 µs | 11.61 / 10.00 / 9.83 \| 11.09 / 9.65 / 9.32 | 11.79 / 10.13 / 9.95 \| 11.26 / 9.77 / 9.42 | |
| k1zm 20.8, measured joins | 10.94 / 9.55 / 9.40 \| 10.47 / 9.23 / 8.93 | 11.46 / 9.91 / 9.70 \| 10.94 / 9.56 / 9.20 | |
| **k1zm 20.8, chain 68 µs** | 12.36 / 10.60 / 10.34 \| 11.75 / 10.21 / 9.78 | **12.57 / 10.75 / 10.47 \| 11.93 / 10.35 / 9.90** | |
| k1zm 20.8, chain 34 µs | 13.09 / 11.13 / 10.81 \| 12.40 / 10.70 / 10.20 | 13.12 / 11.15 / 10.83 \| 12.43 / 10.72 / 10.22 | |
| k1zm 20.8, F | 13.40 / 11.36 / 11.01 \| 12.68 / 10.91 / 10.37 | 13.34 / 11.31 / 10.97 \| 12.63 / 10.87 / 10.34 | |
| FF + GPU rows unmasked, CPU kept 0.47 / 0.50 / 0.52 (**quality unmeasured**), k1zm 20.8, chain 68 µs | | 13.42 / 11.28 / 11.04 \| 12.70 / 10.89 / 10.38 | |
| the same, F | | 14.31 / 11.91 / 11.59 \| 13.49 / 11.47 / 10.86 | |

- FF is worth +0.3 to +0.5 tok/s when joins are dear, +0.1 to +0.2 at 68 µs, nothing at 34 µs, and loses with F. It is
  **insurance against block J dying**, since it needs no new GPU mechanism, only kernels queued together.
- If J also dies: 11.46 / 9.91 / 9.70. If Z dies too: 10.73 / 9.32 / 9.22.
- **Nothing in this table reaches 12 on Llama-2 or DeepSeek.** At FF with k1zm and 68 µs the pass is 75.8 / 86.0 / 89.3 ms
  against 79.4 / 76.6 / 77.5: Llama-2 is 9.4 ms out, DeepSeek 11.8.
- Drafts (set aside, not planned): a guess that held would multiply any row above by its tokens per pass; memo-21's *host* 1.31
  to 1.47 for the head alone were priced only with a two-column GPU kernel that does not exist.

## 4. Question 3: the budget

P1 uses 1.0390 (Yi, `-ub 1`), 1.0335 (Llama-2, `-b 512`), 1.0386 (DeepSeek, `-b 512`) of 1.05 (*host*, `tom-p1.md`).

**Price per 1 % of perplexity (*estimated* ms from *host* ratios; ms per point from `bonnie-need12-out.txt` section 3):**

| spend | perplexity data (*host*) | what it removes | ms per 1 % |
|---|---|---|---|
| more columns, all tensors, Llama-2 | 30 % +1.30 % (40 chunks, `tom-split.md`) → 40 % +3.35 % (full, P1): 4.9 points per 1 % | 0.51 ms per point | 2.5 |
| more columns, DeepSeek | 35 % 1.0259 → 38 % 1.0385 → 40 % 1.0470 (full, T42, T30): 2.4 points per 1 % | 0.50 | 1.2 |
| more columns, Yi | 35 % +0.73 % → 42 % +2.63 % → 45 % +5.11 % (40 chunks, `tom-split.md`): 3.7, then 1.2 points per 1 % | 0.56 | 2.1, then 0.7 |
| columns moved between tensors | closed: per-group mixes on the uniform line (memo-02 section 3.4; memo-08 T3, best +0.017 of skipped share); `gate` against `up` symmetric (T-C); weighted `down` killed (E-T31) | – | no gain |
| attention sublayers (E3; LS with a sidecar) | E3 two: 1.0153 / 0.9992 / 1.0347 (T15; closed on DeepSeek). LS: Llama-2 four 0.995 ± 0.025, DeepSeek two 1.001 ± 0.016 (screens, memo-23) | a sublayer and its two joins: 0.78 / 1.17 / 1.16 ms each at measured joins, 0.64 / 1.02 / 1.01 at 68 µs | Yi 1.0; **Llama-2 about 2.2 ms for no measured cost**; DeepSeek 0.7 (E3), LS inside its noise |
| rows (R1, 30 % of `gate` rows) | 1.0142 / 1.0167 / 1.0113 (memo-15) | `gate` × 0.935 to 0.956 (*device*, R79): killed | under 1.6 |
| attention heads (two constant per layer) | 1.0253 / 1.0112 / 1.0664 (E-T32): killed on Yi and DeepSeek | about 1.8 ms on Llama-2 if their rows were skipped | 1.6, Llama-2 only |
| G2 scale pairs | 1.0124 / 1.0123 / 1.0120 at `-b 512` (T13) | −4.2 / −4.5 / −4.1 ms on dense CPU rows (memo-20); on strips E6 already gives most of it exactly | not priced on strips |
| KV store | no lossy KV cell in the repository | – | no data |

Reading:

1. **Among measured spends the column rule is already the best buy on Yi and DeepSeek, and one shared budget is not better
   spent on rows, heads or other tensors.** The exception is Llama-2, where two skipped attention sublayers cost nothing
   measurable and each takes two joins with it. Its sum with the rule in one budget is not measured.
2. **DeepSeek's last 3 points (35 → 38 %) cost 1.26 % for about 1.5 ms.** That is the worst buy in the table; it matters only
   if something better needs the room.
3. **Where the budget is wasted if K dies: the GPU's rows.** AS masks the input for every row so that the gate cells apply, but
   a dense kernel reads every byte anyway. Rule on the CPU's rows only, GPU rows on the unmasked input: about 0.46 of the FFN rows
   and 0.34 to 0.54 of the attention rows carry no error. If the excess scales with the masked rows and grows as the 3rd to 4th
   power of the share (fits of the cells above), the CPU's share can rise by × 1.17 to × 1.26 at equal perplexity: 7 to 10 points,
   **3.5 to 5 ms, +0.5 to +0.85 tok/s** (the table in 3.2 uses × 1.26, the upper case). Hypothesis, P 0.4 that at least 7 points
   hold on all three. The split must be fixed in the sidecar (memo-20's B8 ruling: output may not follow the clock).
   Nearest entries: memo-28 AS (masks both), memo-19 N3 (a per-engine precision split), PowerInfer-2 as cited in memo-23.
   None splits a skip rule by engine. If K lives, the GPU skips too and this does not apply.
4. **k and v are the largest bytes outside the rule** on Llama-2 and DeepSeek (0.60 / 0.57 GB per token, dense). They were only
   ever tested together (`tom-split.md` section 3: "the cells do not separate k from v"). If one of the two tolerates the rule,
   that is about 0.11 GB and 2.5 ms per token on each (*estimated*). GR-kv (memo-24 section 3.2) is the nearest entry; it
   keeps both and reads a coarser plane.

## 5. Test list for Tom (host first; lines written now)

| # | what | where | pass | kill |
|---|---|---|---|---|
| T48 | k alone and v alone under the rule (the other dense), 40 %, Llama-2 and DeepSeek, `tools/c3_colskip.py` as it is, 40 chunks, `-b 512` and `-ub 1` | host, tool only | one of the two adds ≤ 0.5 point over the k, v dense cell at both settings on both subjects | both add > 1.5 points on either subject, or the tool's read-order check refuses both arms |
| T49 | rule on a fixed block-aligned 0.54 of each tensor's rows, the other rows on the unmasked input (a variant of 0032's masked form); cells at P1's shares and at +8 points, three subjects, 40 chunks, both settings; full set only on a pass | host, small patch | excess at P1's shares ≤ 0.6 × P1's on two subjects, **and** the +8 cell ≤ × 1.045 at both settings on all three | excess at P1's shares > 0.8 × P1's on two subjects |
| T50 | FF numerics: FFN by two neuron ranges, two partial `down` sums, the GPU part in patch 0006's half precision; Llama-2 and DeepSeek, per-chunk perplexity at `-b 512` and `-ub 1`; knob unset identical | host | ≤ same-build lane stock × 1.002 at both settings on both | > × 1.01 (memo-19 T4's line) |
| T51 | FF's GPU chain in T44's harness: gate and up rows, product, `down` sub-matrix behind one flush against the three run apart | host (PoCL) | 0 differing elements in 12 of 12 | any difference unfixed |
| T52 | Llama-2: E3 two sublayers together with P1's rule in one run, 40 chunks, both settings | host, only if the lane is built | ≤ × 1.045 | > × 1.05 |
| D-FF | fused FFN block against the row split with two joins (memo-19 D5), with launched joins and with the chain | device, a later kit, **only if R86's K kills**; own pre-registration | fused ≤ split − 0.15 ms per layer at launched joins | fused slower than the split |

T48 is the cheapest and does not depend on R86. T49 to T51 matter only if K kills; T49 first.

## 6. Least certain inputs

1. **K1 or k1zm beside a GPU row kernel drawing 24.5 GB/s**, and the GPU's share there (R86 block P). Every lane row stands on it.
2. **The chain's flat 34 to 68 µs** (unbuilt; its miss rate is not in the model) and the 0.15 ms cold threshold (one sweep, R76).
3. **Section 4 item 3's scaling law.** Two assumptions (excess proportional to masked rows; the power) with no cell behind them.

## 7. Next questions (ranked; input to the lead, not a queue)

1. Does one of k, v tolerate the rule on the MHA subjects (T48)? It is the only byte cut left that R86 cannot kill.
2. Does the excess scale with the share of masked rows (T49)? It decides whether a dense GPU is a quality asset.
3. DeepSeek's head: 10.9 to 13.9 ms with no open exact lever (B4 closed in R84 C; two `q6k2` dispatches unpriced). What reads
   0.34 GB of Q6_K faster than the CPU alone without tripping the cap?
4. Attention sublayers on a lane take their joins with them: is LS at four on Llama-2 real on the full set?
5. If K kills and T48, T49 pass, the stack is near 12 on Llama-2 only with F. Is F's hang (R83 to R85) a defect or a property?
