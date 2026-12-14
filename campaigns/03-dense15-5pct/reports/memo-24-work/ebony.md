# memo-24 work file, Ebony: new methods from outside the closures (other fields, and the problem restated)

- **Date / author:** 2026-12-14, ebony (`claude-fable-5-2`). Not committed. No verdict here; the lead decides.
- **Brief (owner, 2026-12-14):** "ebony와 bonnie에게 새로운 방법을 고안하게 하십시오." My lens: 2025 to 2026 work from other fields
  and restatements of the problem (the metric's needs, the prefill side, the clock in time, the column rule against
  quantisation error). Bonnie has bytes and layout around B16; I have not seen her memo-24 file.
- **Labels:** *device* (phone, quoted), *host* (the owner's Apple M4 Pro; counts and statistics on files already on disk),
  *published* (another group's number), *estimated* (arithmetic). **Every tok/s and ms below is *estimated* in Bonnie's memo-23
  model, loaded unchanged. No perplexity was run, no model was run, nothing was built, nothing ran on the phone** (the laptop
  is held for another job). Triples are Yi / Llama-2 / DeepSeek.
- **Scripts and outputs (this folder, each runs in under two minutes):**
  - `ebony_gr24.py` → `ebony-gr24-out.txt`: truncation error of the served Q4_0 codes; GR at equal error energy from the
    calibration quantile tables `lab/c3/thr6-*.npz`.
  - `ebony_price24.py` → `ebony-price24-out.txt`: GR in `bonnie_price23.py` (asserts her C2b row 15.82 / 12.29 / 12.19 first).
  - `ebony_ctr24.py` → `ebony-ctr24-out.txt`: centred and running-reference rules on the stored states
    `lab/c3/head/m21/<m>/set-nosys.l16` (one site: the last layer's q‖k‖v input).

## 1. Answer

1. **Nothing I found reaches 12 tok/s on all three by itself, and nothing changes P(12 on all three) from about 0.01
   (judgement).** The round produced one lever of real size with a condition attached, two small ones, one planning
   simplification, and nine closures.
2. **The lever of size is GR, graded-precision column reads.** The column rule reads a column at 4 bits or not at all. GR
   adds a middle level: a column whose input is small but not negligible is read at the top 2 bits of the served nibble
   (error energy 0.11 of skipping it, *host* count). At the column rule's own error energy the weight bits fall to × 0.85 to
   × 0.90 and the body bytes from 0.592 / 0.674 / 0.674 to 0.534 / 0.625 / 0.624, but 4 to 11 points more columns are touched.
   - Price on C2b at 2,150: **−3.1 / −3.2 / −3.1 ms per token (12.29 → 12.79 on Llama-2, 12.19 → 12.67 on DeepSeek) if the
     split-plane kernel costs the same per touched weight as B16's strip kernel (ov 1.00); +2.4 / +1.7 / +1.6 ms worse at ov 1.15;
     a loss at the 1,555 cap at any ov above 0.99.** Break-even ov 1.09 / 1.12 / 1.12 at 2,150.
   - It is **not my invention**: GRINQH (arXiv 2606.23419, NeurIPS 2026) publishes the same rule and layout on desktop GPUs.
     New here: taking the planes from the frozen Q4_0 nibbles (no re-quantisation), and the price on this lane.
   - It rests on one untested assumption: equal output-error energy costs equal perplexity.
3. **A fact for the lead from Tom's T30 logs (unscored; the verdict is the lead's).** `-ub 1`, 40 chunks: Yi 42 % 8.0093 (× 1.0379
   of 7.7165), Llama-2 40 % 7.7433 (× 1.0459 of 7.4034; the pass line was × 1.045), Llama-2 35 % 7.5791 (× 1.0237) (*host*).
   If Llama-2 steps back to 35 %, C2b prices at **15.82 / 11.81 / 12.19** at 2,150 (my run of her model). GR at the 35 % cell's
   error energy with ov 1.00 prices Llama-2 at 12.27; with ov 1.15 at 11.31. So GR is the only item on my list that could
   pay for that step back, and only with a kernel at ov near 1.0.
4. **A review point on the main line (section 5).** Her model makes C2b arithmetic-sensitive, not purely bus-bound: 7 % fewer
   bytes with 21 % more arithmetic (6 % more touched weights, each at ov 1.15) is a loss. Levers that cut bytes only are worth much less on C2b than the
   read-rate floor suggests; levers that cut touched weights are worth more.
5. **Static centring is closed by measurement** (+0.5 to +0.9 point of columns, one site): the common component of the
   residual input sits in 2 to 213 columns. A prompt-mean reference from the prefill gains +0.1 to +0.8. A running reference
   (LD) gains +2.5 to +3.7 points at that site as an upper bound.

## 2. Ranked table

Δ = ms per metric token on C2b + E6 strips at 2,150 MHz (Bonnie's reference row 15.82 / 12.29 / 12.19). P = judgement that the
item holds near its price on all three.

| # | item | what it is | Δ ms (Yi / Llama-2 / DeepSeek) | exact or numerics | the single deciding unknown | P |
|---|---|---|---|---|---|---|
| 1 | **GR** graded-precision column reads | three levels per column by input magnitude: skip, top 2 bits, 4 bits; planes re-laid from the served nibbles | −3.1 / −3.2 / −3.1 at ov 1.00; +2.4 / +1.7 / +1.6 at ov 1.15; cap: +1.2 / +0.2 / +0.8 at ov 1.00, +8.5 / +9.2 / +9.9 at ov 1.15 | numerics, inside the column rule's budget (replaces part of its spend) | ov: operations per touched weight of a split-plane kernel against T32's strip kernel, on both engines | 0.15 |
| 2 | **GR-kv** k and v at 2 bits for small inputs (MHA subjects) instead of fully dense | never skipped; inputs under the 0.40 quantile read the top plane only | body bytes 0.613 → 0.578 on Llama-2 and DeepSeek; about −2 ms at ov 1.00 (proportional, not from the model); +0.1 tok/s at ov 1.15 | numerics, extra spend (error energy 0.11 of skipping the same k, v columns) | what k and v cost at the gate when degraded a little (they failed when skipped: +5.69 % at 30 %, *host*, memo-07) | 0.15 |
| 3 | **LD** leaky-delta reference | skip x_j when it is close to a running reference r_j; W r is kept as a running sum of products already computed | −0.5 (the `o` input only, on memo-20's *host* numbers) to −1.7 (if the one-site gain holds at `gate‖up`) | numerics, same budget | the gain at the `gate‖up` input (45 % of the body), where the plain delta loses by 2.7 points | 0.2 |
| 4 | **PD** the rule at batch 1 only, dense prefill | the both-settings rule already allows a batch-dependent rule; `-b 512` is then stock | 0 ms; removes "a batched strip kernel for the prefill" from C2b's unbuilt list | numerics at `-ub 1` only | the lead's reading of the both-settings rule; memory for a row copy beside the strip shards | 0.6 |
| 5 | GC per-sublayer output gain | one fitted scalar per sublayer after the sparse product | unknown; my arithmetic says the best linear gain is 1.0 (section 4, C8) | numerics | – | 0.05; not proposed |
| – | nine closures | section 4 | – | – | – | closed |

## 3. The items

### 3.1 GR, graded-precision column reads

- **Mechanism.** In B16's column-major strips, store each column's nibbles as two planes (top 2 bits, low 2 bits), each
  contiguous. Per token and per input: |x_j| under t0 → skip; between t0 and t2 → read the top plane only and reconstruct
  each code as its bucket's mean (a 4-entry table per tensor); above t2 → read both planes, which give the served nibble.
  A 4-bit column is the served value, so with t0 = t2 the rule is B16's rule. Thresholds are the same sidecar class
  (2026-11-19). The planes hold the served file's own bits in another order, as B16's shards do.
- **Why it is not a closure.**
  - memo-11-bytes question 5 asked exactly this and I did not price it then ("73 % of the bytes with a column kernel"): the
    column kernel was dead on the CPU (R69). The lane at width 1 reopened that kernel (memo-23).
  - B14 (memo-21) chose planes per output row from an estimate and needed a second dot; GR chooses per input column from a
    value known before the read, one pass. C9 and C10 (memo-23) chose precision per pass or per phase. N3 was per engine.
  - Lossless and re-encode closures do not apply: nothing is re-coded.
- **Evidence, *host* counts (`ebony-gr24-out.txt`).**
  - Truncating a served code to its top b bits leaves an error energy of ρ1 0.365 to 0.379, **ρ2 0.109 to 0.113**, ρ3 0.022 to
    0.023 of the tensor's energy (12 tensors per model, every 8th block; ranges 0.107 to 0.159 for ρ2). For scale, the served
    file's own rounding noise is 0.0076 to 0.0081.
  - With the calibration quantiles of |x| (wikitext-2 train, memo-07's tables) the rule's error energy at skip share s is
    I(s) = ∫ q(u)² du. Equal energy: I(s0) + ρ2 (I(s2) − I(s0)) = I(s).

    | subject (rule) | input | skip s0 | 2-bit share | 4-bit share | weight bits against the rule | columns touched |
    |---|---|---|---|---|---|---|
    | Llama-2 (0.40), 2-bit band free | qkv / o / gu / down | 0.29 / 0.31 / 0.29 / 0.32 | 0.40 / 0.33 / 0.40 / 0.28 | 0.31 / 0.36 / 0.31 / 0.40 | × 0.85 / 0.88 / 0.85 / 0.90 | 0.60 → 0.71 / 0.69 / 0.71 / 0.68 |
    | Llama-2 (0.40), band capped at the 0.60 quantile | same | 0.36 / 0.35 / 0.36 / 0.33 | 0.22 / 0.25 / 0.22 / 0.26 | 0.42 / 0.41 / 0.42 / 0.41 | × 0.89 / 0.89 / 0.89 / 0.90 | 0.60 → 0.64 / 0.66 / 0.64 / 0.67 |

    DeepSeek is within 0.01 of these rows; Yi (rule at 0.42) has weight bits × 0.84 to × 0.89 band-free and × 0.88 to × 0.90
    capped (output file). The capped band is the better trade: nearly the same bytes
    for half of the extra touched columns.
- **Evidence, *published*.** GRINQH: levels {0, 2, 4, …} per input channel by |x|, percentile thresholds from calibration,
  MSB-first 2-bit planes in an input-major layout, truncation with a midpoint term (without it perplexity above 10⁸).
  Llama-3.1-8B wikitext-2: RTN 4-bit 9.67; GRINQH on a 4-bit RTN base at 3.02 transferred bits 9.80 (+1.3 %); BF16 8.64.
  Decode on an RTX 4090 against a 4-bit MARLIN kernel: × 1.14 at 3 effective bits, × 1.28 at 2. Their 0-bit share is capped at
  30 % and the level mix was "sampled randomly rather than optimised". No CPU or phone result, no comparison with TEAL at
  equal bits. Read through a summarising fetch of the HTML (first 100,000 characters); the speed table was garbled in it.
- **Price (`ebony-price24-out.txt`).** Her model takes arithmetic as bytes × k, so GR enters as her byte factors plus
  k × (touched ÷ bytes) × ov.

  | row, C2b + E6 strips | cool | 2,150 | cap |
  |---|---|---|---|
  | column rule 0.42 / 0.40 / 0.40 (her row) | 15.80 / 12.34 / 12.22 | 15.82 / 12.29 / 12.19 | 15.07 / 11.75 / 11.71 |
  | the same, Llama-2 at 0.35 | 15.80 / 11.87 / 12.22 | 15.82 / 11.81 / 12.19 | 15.07 / 11.30 / 11.71 |
  | GR, band to 0.60, ov 1.00 | 16.61 / 12.86 / 12.75 | 16.62 / 12.79 / 12.67 | 14.80 / 11.71 / 11.59 |
  | GR, band to 0.60, ov 1.15 | 16.03 / 12.49 / 12.38 | 15.25 / 12.04 / 11.96 | 13.37 / 10.60 / 10.49 |
  | GR, band to 0.60, ov 1.30 | 14.70 / 11.66 / 11.54 | 13.90 / 11.05 / 10.92 | 12.14 / 9.68 / 9.55 |
  | GR with Llama-2 at 0.35's energy, band free, ov 1.00 / 1.15 | – / 12.30 / – ; – / 11.90 / – | – / 12.27 / – ; – / 11.31 / – | – / 10.97 / – ; – / 9.89 / – |
  | break-even ov, band to 0.60 | 1.18 / 1.20 / 1.20 | 1.09 / 1.12 / 1.12 | 0.98 / 0.99 / 0.99 |

- **What generalised and what did not.** ρ2 and the equal-energy allocation are the same on all three within 0.01 (*host*
  counts and tables). Nothing else is known per model: no perplexity exists for GR on any subject.
- **Perplexity risk.** Unknown. For: a truncation error is not correlated with the signal, a skip removes signal. Against:
  Yi paid +3 to +8 % for every re-encode tried in memo-20 (those degraded all columns, including the large inputs; GR leaves
  those at the served value). GRINQH's one comparable point (+1.3 % at 3.02 bits) is about what the column rule costs at
  the same bits here, so the published evidence shows no gain at 3 bits and says nothing at 2.1.
- **The single unknown: ov.** A 4-bit column reads two streams and merges them; a 2-bit column unpacks four weights per
  byte. GRINQH reports run time proportional to transferred bits on desktop GPUs that are bandwidth-bound; this lane is not
  (section 5). Then the energy assumption.

### 3.2 GR-kv (Bonnie's question 7 of memo-23)

- **Why k and v need protection (hypothesis, not tested).** A K or V row is written once and read by every later position;
  at the gate one position's error is re-read up to 511 times. q, o and the FFN are consumed once.
- **Item.** Keep k and v unskipped; read the top plane only for inputs under their 0.40 quantile: 0.11 of the error energy of
  skipping those columns, half of their bytes. Body bytes 0.613 → 0.578 on Llama-2 and DeepSeek. Yi does not need it (4 KV heads).
- It spends budget beside the column rule, so it only exists if ET24 shows room.

### 3.3 LD, leaky-delta reference

- **Mechanism.** Per matrix keep a reference r and its product W r. Skip column j when |x_j − r_j| < t; the output is
  W r + W (kept part of x − r), which is the exact product of x̃ = r + kept part. Then r ← (1 − b) r + b x̃ and
  W r ← (1 − b) W r + b ŷ: two vector updates, no weight read. b = 1 is the plain delta rule.
  The text stays a function of the prompt. In a batch the recursion runs over positions on vectors only.
- **Why it is not memo-20's closure.** That closure is b = 1: the difference of two tokens has 2 (1 − c) of the energy
  (1.06 to 1.42 at a, f, h). A smoothed reference leaves about (1 − c) (1 + b ÷ (2 − b)).
  And the closure's own table shows the plain delta **winning at the `o` input** on all three: columns kept at 5 % error
  0.257 / 0.210 / 0.236 against 0.318 / 0.299 / 0.284 for the magnitude rule (*host*, `memo-20-work/fwd20-*.json`).
- **Measured today (*host*, one site, `ebony-ctr24-out.txt`).** Last layer's q‖k‖v input, prompt-set states, scored on
  held-out prompts, at 3.5 % skipped energy: columns skipped 0.512 / 0.414 / 0.417 plain, **0.543 / 0.439 / 0.449 with b 0.1**
  (+2.5 to +3.2 points; +2.8 to +3.7 at 5 %). This is an upper bound: the reference was fed the exact previous input, not the
  masked one.
- **Price.** `o` alone at +6 to +9 points: about 0.6 point of the body, −0.5 ms. With +3 points at q and `gate‖up`: about 2.2
  points of the body, −1.7 ms (0.8 ms per body point from her 0.60 → 0.54 scenario row). Not from a model run of mine.
- **The single unknown:** the gain at the `gate‖up` input.

### 3.4 PD, the rule at batch 1 only

- CLAUDE.md's rule: a numerics rule that differs between batched prefill and single-token decode must stay inside the budget
  at both settings. A column rule that is off above batch 1 meets `-b 512` as stock and is judged at `-ub 1` alone, which is
  the setting T30 is measuring now.
- Effect: the prefill keeps today's dense batched path, so "a batched strip kernel for the prefill (cost unknown)" leaves
  C2b's list (memo-23 section 3.4). The prompt's K and V rows are then exact in real use.
- Cost: the prefill needs the row layout. On the CPU that is the served file as mapped today; whether it stays resident
  beside the strip shards is Bonnie's residency question (D8). I did not price memory.
- It is a reading of the rule, so it is the lead's and the owner's, not mine.

## 4. Checked and closed this round

| # | idea | from | closed by | number |
|---|---|---|---|---|
| C1 | **Static centring**: threshold on x − μ, add W μ once (SCAP's mode centring applied to the residual inputs) | approximate computing; arXiv 2412.07174 | *host*, one site, held-out prompts | the mean holds 0.41 / 0.09 / 0.11 of the input energy but sits in 2 / 213 / 13 columns (participation); columns skipped at 3.5 % energy 0.512 → 0.518, 0.414 → 0.422, 0.417 → 0.424. Agrees with memo-11-exotic 3.8 ("gains 0.01") |
| C2 | **Prompt-mean reference** from the prefill (W r computed once before the timed window) | the prefill side | *host*, same site, reply positions | +0.1 / +0.4 / +0.7 point |
| C3 | **Texture-sampler decompression** (weights as ASTC blocks, decoded inside the GPU's read path, so nothing returns through DRAM) | graphics hardware | arithmetic on the format, recalled, not checked today | a single-channel 6×5 block is 4.27 bits per weight at about 3 index bits; 6×6 is 3.56 at about 2.5. Q4_0 is 4.5 at 4. It is a worse quantiser, not a decompressor. Passes Bonnie's "consumer" principle and still loses |
| C4 | **Block skipping by scale × strip norm** (database zone maps: the Q4_0 block scale is a free magnitude bound) | databases | arithmetic | block scores average 32 weights and 32 inputs, so their spread is small against the per-element spread the column rule uses; not combinable with column-major reads. Not measured |
| C5 | **Weight-aware scores** (\|x\| × column norm; WINA) | – | already killed: E-T31, *host*, memo-15 | gain 0.13 / 0.03 / 0.09 point on `down` |
| C6 | **Rotation methods** (LaRoSA, WINA's transform, RoShift 2026-11) | arXiv 2611.20549 | *published*, read today | rotations are absorbed into the stored weights (a re-quantised copy); RoShift's "lazy shift" needs a d × d correction product per FFN (8 % of a layer's weights read again) and transition matrices; Llama-2 at 40 % it is below WINA (46.03 against 46.39 mean accuracy). No perplexity |
| C7 | **Random sketch of the skipped part** (compressed sensing) | signal processing | arithmetic | a rank-r random projection of the skipped inputs is unbiased with variance K ÷ r times the skipped energy: worse than skipping for any r below K |
| C8 | **Linear gain or bias repair after the sparse product** | quantisation bias correction | arithmetic | the skipped part is uncorrelated with the kept part when inputs are symmetric, so the least-squares gain is 1 and the bias is W E[x; skipped] ≈ 0. C1's measurement is the same statement |
| C9 | **Temperature on the logits** fitted for the sparse model (lowers measured perplexity, never changes greedy text) | calibration | **not proposed** | it would buy the gate back without changing anything a greedy user sees; that is bending the budget |

Also checked against the record and left closed: R-Sparse's low-rank part (memo-12 r16; its factors cost a second product),
per-token adaptive thresholds (a fixed threshold is already the equal-slope allocation for a two-level rule), row prefixes
sorted by row norm (dominated by the 2-bit plane: half the bytes for 0.11 of the energy).

## 5. Review of Bonnie's memo-23 pricing (her memo-24 file not seen)

1. **C2b is arithmetic-sensitive in her own model.** GR at ov 1.15 moves bytes × 0.93 and arithmetic × 1.21 (touched weights × 1.06) and loses
   0.25 tok/s on Llama-2 at 2,150 and 1.15 at the cap. So "decode is bound by bytes read per token" is true of the dense lane
   and only half true of C2b at kg 1.15, kc 1.6. I agree with the model's direction; I would not quote the read-rate floor
   beside C2b rows.
2. **kg.** T32's count is 1.06; the model's centre is 1.15. Neither is a timing. My memo-23 doubt stands (steps, not slopes,
   on the Adreno 660). D6 decides.
3. **Llama-2's cell.** Section 1 point 3. Her own table had the 35 % row (C2 11.41 → 10.99); with E6 strips and B1 it is
   11.81. The margin of C2b on Llama-2 was 2.0 ms; the step back costs 3.3 ms.
4. **Her list of unbuilt pieces for C2b has one that the rules do not require** (PD, section 3.4).

5. **Same dump, two scripts (her `bonnie-shift24-out.txt`, seen as an output file only, after my sections were written).**
   We agree on the static shift: hers +0.4 to +1.1 point of columns, mine +0.6 to +0.9 (C1). Her "hold" rule (the reference
   is the last value read, per column) keeps **more** columns than the plain rule (0.619 against 0.602 on Llama-2); my
   smoothed reference (b 0.1, fed exact inputs) keeps fewer (0.561 against 0.586 at 3.5 % energy). The two are not in
   conflict: hold is the b = 1 end, which memo-20 closed. Whether smoothing survives the masked feedback is ET23.

No reply from her is recorded here; these are my positions only.

## 6. Test list (host, for Tom through the lead; lines written now; none run)

| # | test | decides | cost | pass | kill |
|---|---|---|---|---|---|
| ET21 | **GR's error-energy assumption.** In the float forward that already holds nibbles and scales (`memo-20-work/bonnie_fwd20.py`'s `q4()`, or `ebony_lin23.py`'s dense path with its self-check): the column rule at 0.42 / 0.40 / 0.40 against GR at the allocations of `ebony-gr24-out.txt` (band to 0.60), same 6 chunks of wikitext-2 train slice B, paired, k and v dense on the MHA subjects | whether equal energy is equal perplexity | three screens of the LS kind (minutes each on an idle laptop) | GR's ratio ≤ the rule's + 0.005 on at least two subjects and ≤ + 0.015 on the third | GR worse by more than 0.015 on two subjects → GR closed |
| ET22 | **ov by count** (T32's method and files): a split-plane strip kernel (2-bit column; 2 + 2 column) against `tom_t32_strip.cl`, operations per touched weight on clang IR, weighted 0.35 / 0.65 (2-bit / 4-bit columns); identity of the 4-bit column against the served rows. CPU: the same in `tools/c3_k1v_bench.c`, one thread | whether GR can gain at 2,150 | half a day | ≤ 1.05 on the GPU count and ≤ 1.10 on the CPU bench | > 1.12 on the GPU count (break-even at 2,150) → GR closed without ET21's gate cells |
| ET23 | **LD screen.** `bonnie_fwd20.py`'s keep statistics with a running reference fed the masked input, b 0.1, 0.3, 1.0, at a, f, z, h, all layers, three subjects | LD's size | a few lines, three forward passes | at f, at least +4 points of columns skipped at 5 % energy against the magnitude rule on two subjects | under +2 at f on two subjects → LD closed (the `o` input alone is −0.5 ms) |
| ET24 | **Which of k, v needs protection.** Existing tool, no code: `C3_DENSE_W=attn_v` and `C3_DENSE_W=attn_k` at the frontier cell, Llama-2 and DeepSeek, `-ub 1`, 40 chunks | GR-kv; Bonnie's question 7 | four cells of T30's size | one of the two alone within 0.3 point of both dense → the other joins the rule (2-bit or skipped) | both needed (each alone more than 1 point worse) → GR-kv closed |
| ET26 | **Gate cells for GR** (only after ET21 and ET22 pass): a graph switch computing W x_big + W₂ x_mid with W₂ the top-plane tensor; 40 chunks `-ub 1`, full set `-b 512` | GR's budget | about a day and eight cells | at or under same-build stock × 1.045 at the allocation whose bytes match the 40 % cell (Llama-2: at 35 %'s energy) | above × 1.05 |

ET21 to ET24 wait for the laptop. ET22 needs no model.

## 7. Try list (device candidates; none is proposed for a kit)

| # | lever | after | label | price at 2,150 on C2b | generic? |
|---|---|---|---|---|---|
| ED8 | **GR**, env-gated, thresholds t0, t2 per input in the sidecar table, planes re-laid at load | ET21, ET22, ET26; D6 with a split-plane cell | **numerics change**, one +5 % budget, judged at `-ub 1` (and `-b 512` unless PD is adopted) | −3.1 / −3.2 / −3.1 ms at ov 1.00; a loss above ov 1.09 to 1.12 and at the cap | yes: Q4_0 planes, per-model tables |
| ED9 | **LD** on the `o` input (and on `gate‖up` if ET23 passes) | ET23, then gate cells | **numerics change**, same budget | −0.5 to −1.7 ms | yes |
| ED10 | **PD** (rule off above batch 1) | the lead's reading | no new numerics; narrows where the rule applies | 0 ms; one unbuilt piece fewer | yes |

## 8. Next questions (ranked; input to the lead, not a queue)

1. Does Llama-2's 40 % cell stand when T30's `-b 512` cells are in, and if not, what pays for the 3.3 ms?
2. What does a split-plane kernel cost per touched weight (ET22)? Under 1.05 GR is the largest numerics item left; above
   1.12 it is closed.
3. Is equal error energy equal perplexity for truncated columns (ET21)?
4. Does the lead read the both-settings rule as allowing a batch-1-only rule (PD)?
5. Which of k and v carries the damage (ET24), and is my "written once, read 511 times" account right? If it is, any lever
   that degrades K and V rows should be priced at the gate's context length, not per token.
6. For Bonnie: with touched weights as costly as bytes on C2b, which stage is arithmetic-limited, the GPU's or the CPU's?
   GR could then be applied on the bus-limited engine's shard only.

## 9. Sources (opened or searched 2026-12-14)

- GRINQH, "Graded Input-based Quantization Hierarchy for Efficient LLM Generation", arXiv 2606.23419 (2026-06-23; NeurIPS 2026
  poster 2026-12-09). HTML through a summarising fetch, first 100,000 of 148,878 characters; poster page read:
  <https://arxiv.org/html/2606.23419>, <https://neurips.cc/virtual/2026/poster/154466>
- RoShift, "Lazy Shift and Weight-aware Rotation for Activation Sparsity in LLM Inference", arXiv 2611.20549 (2026-11-16).
  Abstract page and HTML v1 through a summarising fetch, first 100,000 of 185,503 characters:
  <https://arxiv.org/abs/2611.20549>, <https://arxiv.org/html/2611.20549v1>
- SCAP, "Post-Training Statistical Calibration for Higher Activation Sparsity", arXiv 2412.07174 (search summary only):
  <https://arxiv.org/abs/2412.07174v1>
- DeltaLLM, arXiv 2507.19608; LoRA-Drop, arXiv 2601.02569 (search summaries only; consecutive-token deltas, not a smoothed
  reference): <https://arxiv.org/abs/2507.19608v1>, <https://arxiv.org/pdf/2601.02569>
- Any-Rate (arXiv 2611.34402), NestMSQ (arXiv 2611.39201), BitNest (arXiv 2610.02800): search result titles only, not read.
- Repository: memo-11-bytes (question 5), memo-11-exotic 3.8, memo-12-work `ebony-joins-r16.md` 3.2, memo-15-work
  `ebony-routes2.md` section 4, memo-18 to memo-21, memo-20-work `fwd20-*.json`, memo-23-work (all three files, `t30-logs/`),
  `tools/c3_colskip.py`, `tools/c3_head_dump.cpp`, `lab/c3/thr6-*.npz`.

## 10. Not done

- No perplexity, no forward pass, no build, no device run. GR has no perplexity number on any subject.
- ρ is from 12 tensors per model at every 8th block. The equal-energy arithmetic uses pooled quantiles per input (16 levels,
  linear between them, the 2-bit band limited to the table's 0.80 end) and ignores column norms.
- GR's price puts one global k on each model (touched ÷ bytes, body mean), which also slows the dense k, v rows and the head,
  as her script does. Yi's cool and 2,150 rows cross in the band-free variant; I did not trace why.
- GR-kv's and LD's ms are proportional estimates, not model rows.
- The centring and LD measurements are one site (the last layer's attention input), prompt-set text, 16 held-out prompts,
  error in input energy; LD's reference used exact inputs. `gate‖up` was not measured.
- C3's ASTC figures are recalled. C4 and C7 are arithmetic without a measurement.
- GRINQH's and RoShift's pages were read through a summarising fetch and truncated; SCAP and the delta papers are search
  summaries. T30's values are raw log lines; I did not score them.
- Bonnie has not reviewed this file and I have not read hers.
