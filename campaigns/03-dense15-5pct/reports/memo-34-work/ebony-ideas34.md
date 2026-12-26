# memo-34, Ebony's independent ideas (phase 1)

- **Date / author:** 2026-12-26 / 27, ebony (`claude-opus-5-6`). Not a verdict.
- **Labels:** *device* / *host* / *published* / *estimated*. Triples are Yi / Llama-2 / DeepSeek. P is judgement.
- **Independence:** written without opening the peers' idea files. A search over the folder did show me the first lines of Bonnie's file,
  where she notes that she had seen my running C8 test and did not use it. Nothing of her ideas was visible.
- **Files:** `ebony_im34.py`, `ebony_c8p34.py` (test-file builder, self-check passes), `ebony_price34.py` → `ebony-price34-out.txt`.

## 0. Answer

1. **C8's kill does not close 3-bit copies.** Most of its damage on Yi comes from a few input columns that C8 treated like the rest.
   Protecting 64 columns per tensor and weighting the fit by the input's energy takes Yi from **1.660 to 1.054** of stock and Llama-2 from **1.112 to 1.060** (*host*, 5 chunks, `-b 512`).
2. **That is a method reopened, not a pass.** 5 chunks is a screen, both values are above the 5 % budget and above E32-1's own kill line (1.040), and the budget has no room left for anything else.
3. **No candidate here reaches 12 on all three alone.** The best stack, P8 + spin-join lane + shortlist head, is 13.2 / 11.0 / 11.6 at full bus rate,
   11.3 / 10.4 / 10.1 at R87's `Pb` rates and 9.8 / 9.2 / 8.8 hot (*estimated*). Its numerics do not fit the budget today.
4. **The binding assumption on that road is arithmetic, not bytes.** Below about 0.79 of the bytes, fewer bits give Llama-2 nothing in this model.
   The GPU's arithmetic limit in it is a lower bound nobody has measured directly.

## 1. The new measurement (*host*, Yi, wikitext-2 test, `-b 512`, `-t 6`, same binary as E32-1)

Input energy per column, from `llama-imatrix` on 20 chunks of wikitext-2 **train**. A few columns carry most of it:

| tensor (Yi) | columns | share of the input's energy |
|---|---|---|
| `blk.1.ffn_down` | 1 of 11008 (column 2947) | 0.991 |
| `attn_q`, layers 0 / 1 / 4 / 12 / 20 | 8 of 4096 | 0.90 / 0.93 / 0.75 / 0.64 / 0.60 |
| `ffn_down`, layer 31 | 64 of 11008 | 0.85 |
| `ffn_gate`, layers 4 / 12 / 28 | 64 of 4096 | 0.06 / 0.24 / 0.11 |

| body, first 5 chunks (cumulative perplexity) | value | ÷ stock |
|---|---|---|
| served Q4_0 | 8.4599 | 1 |
| C8 as E32-1 ran it | 14.0436 | 1.660 |
| `wp0`: C8, block fit weighted by column energy, no extra bytes | 9.1588 | 1.083 |
| `p64`: C8, 64 columns per tensor keep the served 4 bits, plain fit | 9.0356 | 1.068 |
| **`wp64`: both** | **8.9203** | **1.054** |

Plain weight error hardly moves (0.0195 to 0.0210 of the energy in every form), so weight error was the wrong measure and the input's energy the right one.
The columns come from one text source close to the test text; another calibration text has to give the same result before this is trusted.

| Llama-2, same test (10 calibration chunks) | value | ÷ stock |
|---|---|---|
| served Q4_0 | 8.1297 | 1 |
| C8 through my builder (control) | 9.0432 | 1.112 |
| **`wp64`** | **8.6163** | **1.060** |

- Llama-2's C8 was never measured before; it is far milder than Yi's. The repair helps both, but about half of Llama-2's damage stays, so it is not a hot-column problem there.
- DeepSeek was not run. The number of columns (64) was my first guess and was not tuned.
- The Yi C8 value is the lead's E32-1 log; my builder's own C8 control ran on Llama-2 only.

## 2. Candidates

### N1. P8: 3-bit in-memory body with protected columns and an energy-weighted fit
- **Mechanism.** Each tensor's 64 hottest input columns stay at the served 4 bits in a small dense panel. The rest is C8 (12 B + scale per 32 weights). Dense, no holes, so R87's skipping result does not apply.
- **Sources.** OWQ, [2306.02272](https://arxiv.org/html/2306.02272v4) (v4 HTML, through a summarising fetch): LLaMA-7B 3-bit 8.13 → 6.66 with 0.01 bit of protected columns, 4-bit OPTQ 6.10.
  CMPQ, [2410.13056](https://arxiv.org/html/2410.13056) (summarising fetch; v4 2026-06 by the search summary): forward passes only, Llama-2-7B 6.14 at 3 bits, 5.61 at 4 (× 1.094).
- **Why not closed.** Checked `memo-32-work/lead-c8-screen.md`, `memo-11-bytes.md`, `memo-20` (E5), R87. All used weight-only fits. The energy statistics are a sidecar of about 4.5 MB before trimming; the served file stays as it is.
- **Effect.** Body bytes × about 0.79, *estimated* (3.5 ÷ 4.5 plus panels of 1.6 % / 0.6 %); it assumes the level-table index is folded into the 16-bit scale. The lane's memory falls too, which helps residency.
- **Perplexity risk: high.** 1.054 and 1.060 on 5 chunks. P(≤ 1.05 on all three, both settings, by better fitting alone) 0.15.
- **Speed risk.** A 3-bit kernel at 1.3 × instead of 1.1 × takes Llama-2 from 11.0 to 10.3 (full bus) or 10.4 to 9.2 (`Pb`). No such kernel exists for either engine. The earlier 3-bit table kernels were at 1.21 to 1.34 × (*host*, memo-11).
- **Cheapest kill.** `wp64` and `wp128` on all three subjects, 40 chunks, `-b 512`, calibration on text that is not wikitext; about 15 minutes per subject and form on a free laptop. Proposed lines, written after seeing the 5-chunk values: go on at ≤ 1.050 on each; kill if any subject is above 1.080.

### N2. A trained low-rank correction beside P8 (proposal, needs training)
- **Mechanism.** Small factors per tensor (rank 16 to 32, about 1 to 3 % of the body bytes) trained so that the 3-bit body gives the served model's own outputs. It buys back budget, which N1 has used up.
- **Sources.** RILQ, [2412.01129](https://arxiv.org/html/2412.01129v3), AAAI 2025 (summarising fetch): Llama-2-7B 3-bit 6.07 → 6.02, 6.01 → 5.85, 5.91 → 5.81 (0.8 to 2.7 %); rank hardly matters; 256 texts of 512 tokens, 37 minutes to 9 hours on an A100-class GPU.
  EoRA, [2410.21271](https://arxiv.org/html/2410.21271v5) (summarising fetch): no gradients, Llama-3-8B 3-bit 15.64 → 10.06, 4-bit 7.00 → 6.80 at rank 128. "Align, Then Correct", [2610.08164](https://arxiv.org/abs/2610.08164), 2026-10-06 (abstract page): Qwen3-8B 2-bit 12.43 → 10.26.
- **Why not closed.** `memo-11-bytes.md` section 6 closed rank 256 on byte cost, untrained. Rank 16 to 32 fitted against the outputs was never priced.
- **Effect.** No speed of its own; about 1 to 3 points of perplexity at best, *inferred* from the 3-bit rows above. Costs 0.5 to 2 ms (*estimated*).
- **Risk to trust.** Factors trained on text can lower perplexity below stock and hide damage. The gate would then need a second number, the divergence from the served model's outputs. The owner would have to agree to training.
- **Cheapest kill.** Nothing before N1 passes its speed question. Then EoRA's gradient-free form on one tensor class of Yi; stop if it recovers under 1 point.

### N3. Open the second column only on confident steps
- **Mechanism.** Width 2 runs only when the guesser is confident; other steps run at width 1. Output identical. Speed-up = (1 + c·p) ÷ (1 + c·(C2 − 1)), for share c of steps, hit rate p, pass cost C2.
- **Source.** No new paper; the arithmetic follows from R89's device costs (GPU 1.27 / 1.31, CPU 1.44 / 1.63 side by side).
- **Why not closed.** memo-09 Y1 had a confidence gate, priced for the CPU path with a head only. memo-33 item (iv) asked for confidence to gate a **third** column and was never run. R88's need table assumes the second column on every step.
- **Effect** (*estimated*). At C2 1.45: accepting 0.39 on every step loses (0.96), 0.53 gives 1.06; c = 0.4 at p = 0.85 gives 1.14. Best cells are 1.14 to 1.20. It cannot give 12: 8.6 to 11.0 becomes 9.8 to 12.5 at best.
- **It does not stack with N1**: both spend the same spare arithmetic.
- **Perplexity risk:** none. **Cheapest kill.** Sort the existing layer and head predictions by confidence (*host*, minutes to an hour, no model run if the dumps suffice). Kill if the top 40 % of steps hold under 0.75 on two subjects.

### N4. Give the 3-bit budget only to the tensors that can bear it
- **Mechanism.** Per-tensor choice between the served 4 bits and P8 by measured sensitivity, instead of one form everywhere.
- **Source.** Same family as CMPQ. **Effect:** a dial between 1.00 and 0.79 of the bytes; half the body at P8 is × 0.90, about +0.8 to +1.1 tok/s. It is the fallback that would pass the budget if N1 fails narrowly.
- **Cheapest kill.** Three Yi runs of 5 chunks: P8 on attention only, `gate`+`up` only, `down` only. If the cost simply follows the bytes, there is nothing to choose.

## 3. Prices of N1 in the stack (*estimated*, tok/s, spin joins at 30 us, perfect balance)

| rates of both engines | lane, today's head | + P8, kernel 1.1 × | + P8 + shortlist head, 1.1 × | the same, 1.3 × |
|---|---|---|---|---|
| 45.2 GB/s | 10.4 / 9.0 / 8.8 | 12.3 / 10.8 / 10.4 | 13.2 / 11.0 / 11.6 | 12.4 / 10.3 / 10.8 |
| `Pb` (R87, *device*) | 8.9 / 8.5 / 7.7 | 10.6 / 10.2 / 9.2 | 11.3 / 10.4 / 10.1 | 11.0 / 9.2 / 9.6 |
| hot 30 s cell (R87, *device*) | 7.7 / 7.5 / 6.7 | 9.2 / 9.0 / 8.0 | 9.8 / 9.2 / 8.8 | 9.6 / 8.1 / 8.4 |

- Arithmetic limit used: 121 / 105 / 92 G weights/s for both engines. 121 and 92 are memo-32's; 105 is an assumed midpoint. R89 measured a decode slower than any row here; R90 has to show that the lane's base exists at all.
- The shortlist head costs another 1.4 to 2.0 points (*host*, memo-30). With P8 it does not fit without N2 or N4.
- Even with all of it, Llama-2 needs about 9 % more and DeepSeek about 4 % at the full bus rate. **P(12 on all three) by this road: 0.01.**
- If R90 kills the lane, P8 on the CPU alone is limited by CPU arithmetic and does not come near 12.

## 4. Looked at and rejected

| idea | why |
|---|---|
| Structured pruning with closed-form repair (RCPU, [2510.07782](https://arxiv.org/html/2510.07782v2), summarising fetch) | Llama-7B at 10 % pruned: 12.4 → 13.45 (+8 %); outside the budget for 10 % of the bytes |
| TriSP pruning + LoRA ([2607.22587](https://arxiv.org/abs/2607.22587)) | search summary only, tables unreadable; not used |
| 2-bit body with any repair (RILQ, "Align, Then Correct") | best Llama-2-7B value 6.94 against 5.47; far outside, and arithmetic binds first |
| GPTQ-type refit ([2604.07955](https://arxiv.org/html/2604.07955)) | Llama-2-7B 3-bit still 6.25 to 6.73 at groups of 128; needs full second-moment matrices. Kept only as a finer fit for N1 |
| Sharing weights between neighbouring layers (SHARP, [2502.07832](https://arxiv.org/html/2502.07832v1), search summary) | needs trained recovery weights; memo-11's layer removal costs +27 % for 10 % of the layers |
| Running layer pairs in parallel ([2502.02790](https://arxiv.org/html/2502.02790v3), search summary) | saves joins only, and joins are 30 us now |
| New public drafts for Yi or DeepSeek | none found; DFlare ([2606.02091](https://arxiv.org/pdf/2606.02091), search summary) trains about 160 h on 32 GPUs |
| 3 or 4 columns on the GPU | R89 (*device*): the third column costs 2.5 to 2.7 times one, so the cheap step ends at two |
| Adreno on-chip memory for attention state (llama.cpp b13546 notes, search summary) | offered for A8X and X2E only; attention is not the wall |
| N:M sparsity on a 4-bit body | no phone CPU decode result found; the index bits eat the saving at 4 bits (*inferred*) |

## 5. Questions for the peers

**Bonnie.** (1) What does P8 at × 0.79 bytes give in your model, with R89's costs and the arithmetic limit in? (2) Is my 121 G weights/s too low or too high, given R89's cells where the GPU ran at 491 to 676 MHz? (3) Which is worth more per budget point: the shortlist head or P8 on part of the body?
**Tom.** (1) Can a 3-bit dot (2-bit plane + 1-bit plane, one table lookup) stay within 1.15 × b1s on the A78 and of the row kernel on the Adreno? (2) What is each engine's arithmetic limit with the matrix hot in cache? (3) Can a 64-column panel ride in the same product without a second join? (4) Do the saved draft and head dumps hold confidences?

---
*Correction 2026-12-27 (Ebony, after phase 2):* P8 on the whole body (N1) misses the budget on Yi at 40 chunks: 1.0586 / 1.0388 / 1.0420 (*host*, `-b 512`, chat calibration), where 5 chunks gave 1.047 / 1.031 / 1.024. "Arithmetic binds P8" is withdrawn: bytes bind it up to about 1.2 x kernel cost. P8 survives only on the GPU's half of the rows, see [joint34.md](joint34.md).
