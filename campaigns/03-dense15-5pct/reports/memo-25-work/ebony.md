# memo-25 work file, Ebony: can a better column rule skip more at the same perplexity?

- **Date / author:** 2026-12-15, ebony (`claude-fable-5-2`). Not committed. No verdict here; the lead decides.
- **Question (lead):** Llama-2 passes at 35 % and fails at 40 % (`-ub 1` 1.0459); DeepSeek passes at 38 % and fails at 40 %
  (`-b 512` 1.0470). Can another runtime rule on the frozen file skip more at the same perplexity?
- **Labels:** *host* (the owner's Apple M4 Pro; logs, weights and stored states already on disk), *published* (another
  group's number; I say when I read it only through a summarising fetch), *estimated* (arithmetic in Bonnie's memo-24 model,
  loaded unchanged). **No perplexity was run, no model was run, nothing was built, nothing ran on the phone.** Triples are
  Yi / Llama-2 / DeepSeek. Shares are the nominal level of the rule (k and v dense on the two MHA subjects).
- **Scripts and outputs (this folder):**
  - `ebony_logs25.py` → `ebony-logs25-out.txt`: T30 and T42's per-chunk logs against the stock logs (seconds).
  - `ebony_rule25.py` → `ebony-rule25-out.txt`: five rules at equal exact output error at one site (under a minute).
  - `ebony_cnorm25.py` → `ebony-cnorm25-out.txt`: column norms of the served weights (about two minutes).
  - `ebony_price25.py` → `ebony-price25-out.txt`: Z5 against the skipped share (asserts memo-24's 12.26 row first).
  - Laptop note: the owner's other jobs were running. My first run of the site screen used about five cores for four
    minutes before I stopped it and thinned it to three threads; nothing of the owner's was touched.

## 1. Answer

1. **No published rule skips more at equal perplexity on these files.** The weight-informed score cannot reorder anything:
   the column norms of the served weights are flat (gate|up: coefficient of variation 0.010 to 0.020, *host*). Block-level
   allocation gains nothing at 50 % and below on Llama-2-7B (*published*). Per-token top-k is slightly worse at one site
   (*host*). Section 4 has each candidate.
2. **But the two binding cells are not what they look like, and both can be re-measured cheaply.**
   - **DeepSeek's `-b 512` failure is two chunks of 596.** Chunks 156 and 267 lose 3.76 and 2.04 nat per token at 40 %;
     every other chunk loses at most 0.16. They are the only two chunks that start with five or six whitespace tokens, and
     the served file has no BOS. Without them the 40 % cell is 1.0370, the 38 % cell 1.0290 (*host*, arithmetic on the logs).
   - **The `-b 512` cell does not bind because of batching.** On the same 40 chunks the two settings agree: 1.0277 against
     1.0326 at 40 %, 1.0228 against 1.0237 at 38 %. The full set is over the line because it contains chunks 156 and 267;
     the 40-chunk `-ub 1` cell does not contain them.
   - **Llama-2's `-ub 1` failure at 40 % is inside the cell's resolution.** The same rule on the same 40 chunks gives 1.0335
     at `-b 512` and 1.0329 on the full set (SE 0.0015). The paired excess of `-ub 1` over `-b 512` is +0.0119 (SE 0.0046).
     memo-07 measured the same thresholds on the other build at 1.0397 / 1.0395 (`-b 512` / `-ub 1`).
3. **One new rule variant is worth a host check: separate levels for `gate` and `up`.** They read the same input, and T3 tied
   them. TEAL's own allocation is per matrix. Expected +1 to +3 nominal points (judgement, P 0.35).
4. **Price (Z5 at 2,150 MHz, *estimated*):** one nominal point of skipped share is worth 0.109 tok/s on Llama-2 and 0.101 on
   DeepSeek (about 0.7 ms per token).

   | shares (Yi / Llama-2 / DeepSeek) | Z5, tok/s | margin to 12 on Llama-2 / DeepSeek, ms |
   |---|---|---|
   | 42 / 35 / 38 (measured today) | 16.22 / 12.26 / 12.50 | 1.7 / 3.3 |
   | 42 / 35 / 40 (DeepSeek's two chunks repaired) | 16.22 / 12.26 / 12.70 | 1.7 / 4.6 |
   | 42 / 40 / 40 (Llama-2's cell also passes a longer run) | 16.22 / 12.78 / 12.70 | 5.1 / 4.6 |
   | 42 / 42 / 42 (for scale; not supported by any cell) | 16.22 / 13.00 / 12.90 | 6.4 / 5.8 |

   At kg 1.40 the first row is 15.85 / 12.00 / 12.25 and the third 15.85 / 12.50 / 12.45.

## 2. The two binding cells, read from the logs (*host*)

`ebony-logs25-out.txt`. dlog is the per-chunk mean NLL under the rule minus the stock value of the same build and setting.

| cell | `-b 512` full | `-b 512`, chunks 1 to 40 | `-ub 1`, chunks 1 to 40 | paired `-ub 1` − `-b 512` (SE) | full set without its two worst chunks |
|---|---|---|---|---|---|
| Yi 42 % | 1.0212 | 1.0297 | 1.0379 | +0.0080 (0.0055) | 1.0205 |
| Llama-2 40 % | 1.0329 | 1.0335 | **1.0459** | +0.0119 (0.0046) | 1.0323 |
| Llama-2 35 % | 1.0179 | 1.0250 | 1.0237 | −0.0012 (0.0044) | 1.0175 |
| DeepSeek 40 % | **1.0470** | 1.0277 | 1.0326 | +0.0047 (0.0036) | 1.0370 |
| DeepSeek 38 % | 1.0385 | 1.0228 | 1.0237 | +0.0008 (0.0036) | 1.0290 |
| DeepSeek 35 % | 1.0259 | 1.0184 | 1.0170 | −0.0014 (0.0033) | 1.0229 |

### 2.1 DeepSeek: a collapse at the start of two chunks

- **Fact.** At 40 % chunk 156 has dlog +3.764 and chunk 267 +2.035. At 38 %: +3.755 and +1.767. At 35 %: +1.637 and
  +0.044. The third worst chunk at 40 % has +0.158. The two chunks carry 0.0097 of the cell's mean dlog of 0.0460.
- **What the two chunks share.** Tokenised with the served vocabulary, chunk 156 starts with six whitespace tokens
  (` \n \n \n`, then `= = = Minor Leagues`) and chunk 267 with five. No other chunk starts with more than four. The 34
  chunks that start with one to four have dlog at most +0.094.
- **With BOS the same chunks are ordinary.** On the BOS copy (memo-08, history; not the served file) the 40 % cell is
  1.0355 (SE 0.0013) on the full set, and chunks 156 and 267 have +0.031 and +0.052.
- **Reading.** Without BOS the first tokens of the chunk have to act as the attention sink, and a run of whitespace is a weak
  one; the rule breaks it. TEAL says the same of its own rule: the initial tokens must stay dense because of attention
  sinks (*published*, arXiv 2408.14690, read through a summarising fetch on 2026-12-15).
- **Earlier closure, and why this is different.** memo-02 found that keeping the first 1 or 8 positions dense did not help
  on Mistral and Qwen2.5 (16 chunks, worse in 12 of 16 cells). Both have BOS. DeepSeek is the one subject whose chunks
  start with ordinary text, and only the full set contains the two chunks.
- **Candidate A, position guard.** The rule is off at positions below N of the context (N of 1 to 8). It is a property
  of the rule, not a BOS setting; the owner refused a BOS field and a runtime that inserts BOS (CAMPAIGN.md, 2026-11-22),
  so whether a guard is acceptable is the lead's and the owner's to say. It costs nothing in decode: positions below N
  are in the prompt. The tool has it (`dense_first N`).
  - Expected: DeepSeek 40 % on the full set about 1.036 to 1.037 (*estimated*: the cell without the two chunks, and the
    BOS copy's value). 42 % by extrapolation about 1.045 to 1.047, so not a pass.
  - P that N ≤ 8 repairs both chunks: 0.6 (judgement). If the later tokens also need a real sink, the guard does not help.
- **On the phone** the chat template probably puts the BOS text in front of the prompt, so this collapse may not exist
  there. I did not check the app; the budget is defined on the perplexity protocol in any case.

### 2.2 Llama-2: the 40 % cell at `-ub 1`

- Three measurements of this rule at 40 % are inside the line and one is outside:

  | measurement | ratio |
  |---|---|
  | T30, `-b 512`, full set (655 chunks), KleidiAI build | 1.0329 (SE 0.0015) |
  | T30, `-b 512`, chunks 1 to 40, same run | 1.0335 |
  | memo-07, other build, 40 chunks, `-b 512` / `-ub 1` | 1.0397 / 1.0395 |
  | T30, `-ub 1`, 40 chunks, KleidiAI build | **1.0459** |

- The rule is element-wise with fixed thresholds, so it computes the same thing at both settings; only the kernels' float
  paths differ. The six paired differences range from −0.0014 to +0.0119 with a mean of +0.0038. One of six is at 2.6 SE.
- A 40-chunk ratio has an SE of about 0.006 (Llama-2 40 %: 0.0058). The distance between the pass line and the budget is
  0.005. **The `-ub 1` cell cannot separate 1.040 from 1.046.**
- If the excess is real, the full-set `-ub 1` value is about 1.045 (1.036 to 1.055). If it is noise, about 1.033.
- T30's verdict stands as written. A longer `-ub 1` cell would be a new test with its own lines (section 5, T-B).

### 2.3 The gate measure, and the owner's reading of prefill and decode

- **The owner's reading** (2026-12-15): a rule that is off above batch 1 need only hold at single-token decode.
- **It does not remove DeepSeek's failure.** With PD the prefill runs as decode passes with the rule on, so every position
  goes through the rule at batch 1. That is what the `-ub 1` cell computes, and the `-b 512` cell computes the same thing
  with other kernels. A full-set `-ub 1` run would contain chunks 156 and 267. Dropping the `-b 512` cell would remove the
  sample that holds the failure, not the failure.
- **What the gate measure becomes.** Single-token decode perplexity is the quantity. Its best available estimate is the
  full set at `-b 512` (596 to 656 chunks, SE 0.001 to 0.002 without a collapse); the 40-chunk `-ub 1` cell is a check that
  the batch-1 kernels agree with it (paired difference on the same chunks), not a second budget line of its own.
- **If the rule is really off in the prefill** (the prompt computed with all columns, the rule only on generated tokens),
  the matching measure is `dense_first 256`: the context half is stock, the scored half is under the rule. TEAL reports its
  perplexities this way and says the second half alone is "nearly identical" to 99 % of the positions once the initial
  tokens are dense (*published*, its Figure 9, no numbers in the text). So this buys the position guard and nothing more.

## 3. Screens on existing data (*host*)

### 3.1 Column norms of the served weights (`ebony-cnorm25-out.txt`)

Coefficient of variation of c_j = ‖W[:, j]‖ over the columns of one input, median over layers 0, 5, 10, … (range).

| input | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| gate\|up | 0.011 (0.009 to 0.020) | 0.010 (0.009 to 0.036) | 0.020 (0.013 to 0.083) |
| down | 0.045 (0.027 to 0.074) | 0.042 (0.031 to 0.090) | 0.056 (0.024 to 0.071) |
| o | 0.100 (0.065 to 0.208) | 0.087 (0.062 to 0.538) | 0.093 (0.057 to 0.463) |
| q (with k, v on Yi) | 0.020 (0.017 to 0.742) | 0.053 (0.034 to 0.753) | 0.052 (0.043 to 0.373) |

The largest values are layer 0. gate|up is 45 to 52 % of the body and the intolerant group, and its columns all have the
same norm to 1 or 2 %. A score |x_j|·c_j ranks its columns as |x_j| does.

### 3.2 Five rules at equal exact output error, one site (`ebony-rule25-out.txt`)

Site: the last layer's q input (q|k|v on Yi), 367 to 447 held-out positions of the prompt set, parameters fitted on other
prompts. Skip share at the error TEAL's rule has at the measured share. Equal output error at one site is not equal
perplexity.

| rule | Yi (at 42 %) | Llama-2 (at 35 %) | DeepSeek (at 38 %) |
|---|---|---|---|
| threshold on \|x\| (today) | 0.422 | 0.352 | 0.377 |
| threshold on \|x\|·c (WINA's score) | 0.423 | 0.355 | 0.379 |
| per-column threshold at one common quantile | 0.227 | 0.323 | 0.333 |
| per-token top-k on \|x\| | 0.409 | 0.346 | 0.370 |
| per-token top-k on \|x\|·c (WINA as published) | 0.409 | 0.348 | 0.373 |

The weighted score gains 0.1 to 0.3 point. Top-k loses 0.4 to 1.3 points. Equal share per column loses 3 to 20 points,
because a few columns are always large.

## 4. The candidates

Gain = extra nominal points of skipped share at equal perplexity on Llama-2 / DeepSeek. Z5 = points × 0.109 / 0.101 tok/s.

| # | candidate | gain, points | Z5 gain, tok/s | evidence | state |
|---|---|---|---|---|---|
| A | position guard (first N positions dense) | 0 / +2 (38 → 40) | 0 / +0.20 | *host* logs, section 2.1; TEAL *published* | **test T-A** |
| B | Llama-2's 40 % cell on more chunks (no new rule) | +5 / 0 if it passes | +0.52 / 0 | *host* logs, section 2.2 | **test T-B** |
| C | separate levels for `gate` and `up` (per-matrix allocation inside the block) | +1 to +3 / +1 to +3 | +0.1 to +0.3 | judgement; TEAL greedy against uniform, *published*, other model | **test T-C** |
| D | weight-informed score (WINA) | 0 to +0.3 | 0 to +0.03 | *host* 3.1, 3.2; E-T31 (`down`, 0.03 to 0.13 budget point, killed) | closed, no run |
| E | channel-wise thresholds (CHESS) | 0 | 0 | *published* method; *host* 3.2 | closed, no run |
| F | per-layer (block) share allocation | about 0 | 0 | *published* (TopK-Guided) | closed, no run |
| G | per-token top-k, bounded | −1 to 0 | ≤ 0 | *host* 3.2; *published* | closed, no run |
| H | rule off in the prefill | 0 beyond A | 0 | *published* (TEAL), section 2.3 | folded into A |
| I | k and v at a low level instead of dense | unknown | up to +0.2 | none | not proposed (below) |
| J | rotation (LaRoSA), low-rank correction (R-Sparse), 2-bit middle tier (SpAx), channel mask by proxy (Prox) | – | – | *published* | outside the terms or already closed |

- **C, `gate` against `up`.** What T3 closed (memo-08, `tom-k1.md` section 5): three levels, q/o tied, gate/up tied, `down`,
  uniform over depth, searched by hand one factor at a time on 40-chunk cells, against a line of +0.03 body share on both
  models. Yi gained +0.032, Llama-2 +0.017; closed as written. T3's own cells show why the tied search found little: at the
  uniform 40 % cell the marginal cost is about equal across the three groups on Llama-2 (gate/up 0.30 → 0.40: 2.45 budget
  points for 4.5 body points; `down` 0.40 → 0.60: 2.5 points for 4.5 body points). What it did not test: `gate` and `up`
  at different levels on their shared input. Their errors enter differently: an error in `up` is multiplied by SiLU(g),
  which is near zero for most neurons; an error in `gate` passes through SiLU's slope times u. TEAL allocates per matrix
  and reports greedy above uniform by 0.86 point of average accuracy at 40 % on Llama-3-8B (*published*, its Table 4,
  through a summarising fetch; that is about 3 to 6 points of sparsity on its own curve, on another model and metric).
  The kernel is unchanged: two kept-column lists for one input instead of one.
- **D, WINA** (arXiv 2505.19427, ICLR 2026; abstract and a summarising fetch). The score is |x_j|·‖W[:, j]‖ with top-k.
  The theory needs column-orthogonal weights, made by an offline transform of the weights, which the frozen file does not
  allow. On Llama-2-7B a later paper's tables give WINA 6.78 against TEAL 6.83 at 30 % and 7.24 against 7.45 at 50 %
  (*published*, TopK-Guided, WikiText-2, through a summarising fetch). On our files the score has nothing to work with
  (3.1), and E-T31 measured it on `down`. The published gain does not transfer; I cannot say whether it comes from the
  transform.
- **E, CHESS** (arXiv 2409.01366, EMNLP 2024). Its channel threshold is cutoff ÷ E|up_i| applied to the gate activation:
  an estimate of |act(g_i)·u_i| that avoids computing `up`. Our `down` rule thresholds the exact product, so CHESS's score
  is an approximation of what we already use. Its saving (skipping `up` rows) needs row access, which the column-major
  strips do not give. Its "selective sparsification" is q and o sparse, k and v dense: our k-and-v-dense choice, found
  independently (*published*).
- **F, block allocation** (TopK-Guided, arXiv 2610.01763, 2026-10-01; tables through a summarising fetch). Sensitivity-aware
  block budgets alone on Llama-2-7B at 50 %: WikiText-2 7.24 → 7.24, C4 7.34 → 7.35. The gain appears at 70 % (10.72 →
  10.25). At 35 to 40 % nothing is expected.
- **G, top-k.** TopK-Guided's bounded per-token masking alone: 7.24 → 7.21 at 50 % (*published*). At our site top-k is
  worse than a threshold (3.2). The per-chunk logs also say the budget is not lost in a tail on Llama-2: mean dlog 0.0324,
  median 0.0296, and removing the two worst chunks moves the ratio by 0.0006.
- **I, k and v at a low level.** k and v are 16.6 % of the MHA body; 15 % on them would be 2.5 body points. But at 30 % each
  of them alone costs 1.7 to 2.4 budget points (memo-07 5.2), so I expect no net gain. Not proposed.
- **J.** LaRoSA rotates the weights (a new file). R-Sparse adds a low-rank term per matrix (a sidecar of factors and extra
  mat-vecs; the cheap form, mean compensation, is memo-24's CT, closed by measurement). SpAx (arXiv 2610.02598) is the
  full / 2-bit / skip read of memo-24's GR with a separately stored 2-bit copy: read budget 27 % against TEAL's 57 % at
  +10 % on Llama-3.1-8B BF16, about 15 points less at Q4_K_M (*published*, summarising fetch). It supports GR's perplexity
  assumption; it does not change ET22's kernel count, and its 2-bit copy is about 1.7 GB more resident (*estimated*).
  Prox (arXiv 2607.27591, abstract only) selects FFN channels with a proxy and skips rows; rows cannot be skipped in the
  column-major strips.

## 5. Test list (host; nothing here is run until the lead decides)

| # | test | cost | pass | kill |
|---|---|---|---|---|
| T-A1 | DeepSeek 40 %, k and v dense, `-b 512`, chunks 156 and 267 with controls 1, 32, 89, at `dense_first` 0, 1 and 8. Needs a chunk selector in `tools/c3_colskip.py` (one line, for example `C3_CHUNKS=155,266,0,31,88`; unset is unchanged) | about 3 minutes | both chunks at dlog ≤ 0.10 for some N ≤ 8, controls within ±0.03 of their N = 0 value, and N = 0 reproduces +3.76 / +2.04 | either chunk above 0.5 at N = 8 → the guard is closed; DeepSeek stays at 38 % |
| T-A2 | only if T-A1 passes: DeepSeek 40 % and 42 % with that N, `-b 512` full set, then `-ub 1` 40 chunks | 46 + 15 minutes per level | ≤ × 1.045 at both (T42's lines) → DeepSeek's share is the largest passing level | 40 % above × 1.045 → 38 % stays |
| T-B | Llama-2 40 %, k and v dense, `-ub 1`, chunks 41 to 120, rule and stock (table `-`) with the same selector | about 60 minutes | 120-chunk `-ub 1` ratio ≤ 1.045 and the paired `-ub 1` − `-b 512` difference within 2 SE of zero → the lead may score 40 % | 120-chunk ratio > 1.045 → Llama-2 stays at 35 % |
| T-C | `up` alone against gate\|up: Llama-2 and DeepSeek, `-b 512`, 40 chunks, groups `gu=0.5` only: (i) both sparse, (ii) `C3_DENSE_W=ffn_gate` (only `up` reads the edited input). No tool change; `gate` alone is refused by the tool's read-order check (`up` is read first), so it is inferred | 4 cells, about 4 minutes each | dlog(ii) ≤ 0.25 or ≥ 0.75 of dlog(i) on both models → the two matrices differ by 3 to 1; per-matrix levels go to the try list | 0.35 to 0.65 on both → symmetric, closed |

## 6. Try list

| # | lever | label | price (*estimated*, Z5 at 2,150) | generic |
|---|---|---|---|---|
| Y-A | position guard: the column rule is off at context positions below N | numerics change, same budget | DeepSeek 12.50 → 12.70; Yi and Llama-2 unchanged; no decode cost | yes; neutral where BOS exists (memo-02) |
| Y-C | separate kept lists for `gate` and `up` | numerics change, same budget | +0.1 to +0.3 tok/s on Llama-2 and DeepSeek if T-C passes | yes (SwiGLU blocks) |

## 7. Open points for the lead

1. Whether a position guard is acceptable beside the owner's refusal of BOS handling.
2. Whether the gate is restated as "full set at `-b 512` plus a paired 40-chunk `-ub 1` check" (section 2.3). As scored
   today, T30 and T42 stand.
3. What the app sends as DeepSeek's first prompt token (BOS text in the template or not).

## 8. Sources (all read 2026-12-15)

- TEAL, arXiv 2408.14690: https://arxiv.org/abs/2408.14690 (summarising fetch of the HTML).
- WINA, arXiv 2505.19427, ICLR 2026: https://arxiv.org/abs/2505.19427 (search summary and summarising fetch of v2).
- CHESS, arXiv 2409.01366, EMNLP 2024: https://arxiv.org/abs/2409.01366 (summarising fetch of v2).
- TopK-Guided, arXiv 2610.01763, 2026-10-01: https://arxiv.org/abs/2610.01763 (summarising fetch of abstract and HTML).
- SpAx, arXiv 2610.02598: https://arxiv.org/html/2610.02598 (summarising fetch).
- Prox, arXiv 2607.27591, 2026-07-30: https://arxiv.org/abs/2607.27591 (abstract only).
