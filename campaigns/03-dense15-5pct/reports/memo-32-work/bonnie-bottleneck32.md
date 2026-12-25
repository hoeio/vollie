# memo-32, Bonnie's lane: what 12 tok/s needs by term, and the nearest stack

- **Date / author:** 2026-12-25, bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-25 and its addition (whole-body 3-bit copy, an
  arithmetic bound, every headline stack also without single-submission joins). Not committed. No verdict here.
- **Labels:** *device* = quoted from a named round; *host* = quoted; *published* = a web page, with how it was read; *estimated* =
  arithmetic of this memo. **Every tok/s, ms and GB priced here is *estimated*; every probability is a judgement.** No model was loaded,
  nothing was built, nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **Files (this folder):** `bonnie_bottleneck32.py` → `bonnie-bottleneck32-out.txt`. It loads memo-31's `bonnie_lane31.py` unchanged and
  replaces two functions of its own instance. Self-test: memo-31's centre rows (b) 8.24 / 7.41 / 7.47, (c), (d) 9.30 / 8.15 / 8.05 at
  2,150, (d) at 1,555, (b) with one launch per tensor. Run: `taskpolicy -b nice -n 19 python3 -I -B bonnie_bottleneck32.py` (about 20 minutes).
- **Web (2026-12-25):** the SD888's memory interface is 4 × 16-bit LPDDR5 at 3,200 MHz, nominal peak 51.2 GB/s
  ([AnandTech](https://www.anandtech.com/show/16271/qualcomm-snapdragon-888-deep-dive/2), search summary; Qualcomm's
  [product brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/prod_brief_qcom_sd888_5g_0.pdf) gives the clock,
  not the figure). llama.cpp release b10791 lists OpenCL "medium-batch GEMM for speculative decoding" and decode GEMV work for Q4_K, Q6_K and
  Q8_0, with the tiled default limited to X2E and A8X devices; Q4_0 is not named and no kernel for 2 to 8 activation columns is described
  ([release page](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b10791), through a summarising fetch; no date on the page).
  So the cost of a second column on an Adreno 660 is still unpublished; R75's 3.3 × for upstream's `_mc3` stays the only number (*device*).

## 1. Answer

1. **No combination reaches 12 on all three at P ≥ 0.1. The honest figure is under 0.001.** Inside the budget, the best share of draws
   with all three at 12 or more is 0.001, given that every lever of the stack is built and resident; times the chance that the levers exist
   and stay in memory it is about 0.00002 to 0.00003.
2. **The lead's byte bound is right, and it is not the only wall.** File ÷ bus sum is 13.58 / 12.05 / 12.02 tok/s (body + head at 45.2 GB/s).
   But the first lane build spends, per token on Llama-2 at 2,150: 90.9 ms on bytes, 25.6 on joins, 10.1 on attention, head and other
   ops, 8.3 outside the graph. 12 allows 83.3 in total. **No single term can close the gap alone**: bytes would need × 0.45 (or 89 GB/s), and
   removing all joins or all serial work is not enough either (section 3).
3. **Nearest stacks, 2,150 state, median (80 % band), all arm L:**

   | | stack | Yi | Llama-2 | DeepSeek | perplexity product | P(12 on all three, given built) |
   |---|---|---|---|---|---|---|
   | first build | (b) dense rows, 4 joins | 7.73 (7.16–8.36) | 6.80 (6.16–7.44) | 6.88 (6.27–7.49) | 1.000 / 1.001 / 1.000 | 0 |
   | **no draft, no SF, buildable** | NS2 = GD + K1g + FF | 9.46 (8.28–10.60) | 8.01 (6.79–9.06) | 7.89 (6.77–8.86) | 1.039 / 1.035 / 1.039 | 0 |
   | no draft, no SF, with a GPU attention kernel | NS2 + B1 (2 joins per layer) | 9.76 (8.18–11.08) | 8.31 (6.78–9.40) | 8.21 (6.78–9.22) | the same | 0 |
   | no draft, with SF | ND2 = GD + K1g + FF + SF | 11.30 (9.93–12.89) | 9.55 (8.46–10.78) | 9.24 (8.27–10.38) | the same | 0.001 |
   | draft-type, no SF (**owner's word**) | b + W2 + FF + B1 + HS | 10.13 (8.78–11.73) | 7.76 (6.70–8.93) | 8.51 (7.33–9.85) | 1.020 / 1.017 / 1.014 | 0 |
   | draft-type, with SF (**owner's word**) | b + W2 + FF + SF + HS | 11.33 (9.91–13.05) | 8.65 (7.67–9.89) | 9.41 (8.29–10.80) | the same | 0.001 |

   At 1,555 every row is 0.6 to 1.7 lower. Without K1g (strips), NS = GD + FF + HS is 8.89 / 7.54 / 7.86.
4. **Width 2 does not rescue Llama-2.** The claim is scored on the scored prompt, where tokens per pass are 1.524 / 1.333 / 1.391 (*host*,
   memo-21, 31 pairs). On the best width-2 stack 12 needs 1.39 / 1.66 / 1.56 with SF and 1.58 / 1.87 / 1.75 without. The selector's ceiling
   on the set is 1.42 / 1.53 / 1.55 (*host*, memo-21). Width 2 also does not stack with the column rule (section 5.3).
5. **Deciding unknowns:** the join inside one submission (± 9 to 13 ms per pass), whether skipped columns are real bytes on the CPU
   (K1g, 6 to 7 ms), the bus sum, and for width 2 the second column's cost on the Adreno and whether the CPU gets the bus the GPU frees.
   **Even with the first two at their good ends the answer stays no**: every input of ND2 at its 90 % value at once gives
   14.99 / 12.30 / 11.77.
6. **Memory:** every stack without a lower-bit copy needs 3.6 / 4.05–4.14 / 4.04–4.16 GB, the same edge as memo-31. A whole-body 3-bit
   copy is the only lever that lowers it (2.8 / 3.2 / 3.2 GB) and its perplexity is not measured.

## 2. The bottleneck, checked

| bound (arithmetic on *device* numbers; nothing but the read is counted) | body only | body + head |
|---|---|---|
| bus sum 45.2 GB/s (R76) | 14.52 / 12.41 / 13.24 | 13.58 / 12.05 / 12.02 |
| 41.3 (R74) | 13.26 / 11.34 / 12.09 | 12.41 / 11.01 / 10.99 |
| 46.5 (memo-19's top value) | 14.93 / 12.76 / 13.62 | 13.97 / 12.40 / 12.37 |
| 51.2, the interface's nominal peak (*published*) | 16.44 / 14.05 / 14.99 | 15.38 / 13.65 / 13.62 |

- **Agreed:** one dense pass per token cannot pass about 12 on Llama-2 and DeepSeek at the measured bus sum, with free joins and no other work.
- **Added:** the lane does not reach the bus sum. Stack (b) moves the body at 40.0 to 40.4 GB/s of 45.2 at 2,150 (38.9 to 39.3 at 1,555),
  because the CPU's share is divided by the state's factor and coupled to its arithmetic.
- **Arithmetic bound (lead's addition).** Body bytes set to nearly zero on both engines, the weights unchanged, (b)'s joins and serial terms:

  | bound | 2,150, 4 launched joins | 1,555 | + FF + B1, 2,150 | free joins, 2,150 |
  |---|---|---|---|---|
  | GPU row kernel as measured alone (28.3 / 26.3 GB/s, R86 K); CPU no-sub fit (R81) | 11.29 / 10.07 / 10.02 | 9.42 / 8.68 / 8.55 | 12.95 / 11.67 / 11.53 | 16.68 / 14.66 / 14.16 |
  | the same, CPU with b1s (× 1 / 0.819, R85 hot) | 13.03 / 11.44 / 11.38 | 10.01 / 9.23 / 9.05 | 14.00 / 12.65 / 12.40 | 18.23 / 16.16 / 15.47 |
  | GPU bound × 2, CPU no-sub | 12.49 / 11.64 / 11.42 | 11.15 / 10.46 / 10.13 | 15.23 / 13.88 / 13.44 | 21.54 / 19.20 / 17.89 |
  | GPU bound × 2, CPU with b1s | 13.43 / 12.19 / 11.88 | 11.56 / 10.84 / 10.45 | 16.00 / 14.62 / 14.10 | 22.95 / 20.29 / 18.74 |

  Ebony's 10.5 / 9.6 / 9.5 is the first row in her ceiling model; mine is 0.5 to 0.8 higher because my CPU arithmetic is the no-sub fit
  (43.5 GB/s at 2,150) and hers a b1s cycle count on 4.2 cores (39.3). **"Byte-only methods cannot reach 12 on all three" survives both
  GPU bounds:** with literally zero bytes, launched joins and the GPU bound doubled, DeepSeek is 11.42 to 11.88 at 2,150 and nothing
  passes 10.9 at 1,555. What holds it is not the GPU's arithmetic but the joins: with two joins per layer or free joins the same rows pass 12.
  So the GPU half of her wall is, as the lead says, not established, and it does not need to be: bytes and joins have to fall together.

## 3. Requirements by term (ms per metric token = pass × 33/32 + spread)

"CPU today" is memo-18's terms (R81 base arm, *device* at 1,555) scaled by the clock, with H1, a PD start and b1s as × 1.03; at 2,150 it is
1.06 to 1.08 × the measured R86 decode (132.5 / 155.3 / 153.1 ms, *device*), the model's known pessimism. Lane (b) is the first build.

| 2,150 | Yi: CPU today / lane (b) | Llama-2 | DeepSeek |
|---|---|---|---|
| bytes ÷ rate (mat-vec time) | 123.4 / 77.9 | 144.0 / 90.9 | 134.6 / 84.5 |
| joins (128 / 128 / 120 at about 197 us of pass time) | 0 / 25.2 | 0 / 25.6 | 0 / 23.5 |
| attention (visible) | 4.5 / 3.4 | 5.7 / 3.0 | 4.6 / 3.7 |
| head | 6.8 / 6.8 | 3.4 / 3.4 | 10.9 / 10.9 |
| other ops + compare | 2.7 / 3.0 | 3.4 / 3.7 | 3.5 / 3.8 |
| outside (33rd graph + spread) | 5.7 / 5.1 | 9.2 / 8.3 | 8.2 / 7.3 |
| **total (tok/s)** | 143.1 (6.99) / 121.3 (8.24) | 165.7 (6.03) / 134.9 (7.41) | 161.9 (6.18) / 133.8 (7.47) |
| **for 12** | 83.3 | 83.3 | 83.3 |
| the pass 12 allows; (b)'s pass; gap | 79.4; 116.3; 36.9 | 76.6; 126.6; 50.0 | 77.5; 126.5; 49.0 |

| 1,555 | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| bytes ÷ rate | 132.7 / 80.1 | 154.8 / 92.9 | 144.6 / 87.0 |
| joins | 0 / 25.2 | 0 / 25.0 | 0 / 23.9 |
| attention, head, other | 18.9 / 16.1 | 17.2 / 13.6 | 25.5 / 22.1 |
| outside | 6.2 / 5.2 | 9.7 / 8.4 | 8.7 / 7.5 |
| **total (tok/s)** | 157.8 (6.34) / 126.6 (7.90) | 181.7 (5.50) / 140.0 (7.15) | 178.8 (5.59) / 140.5 (7.12) |
| gap of the pass to 12 | 42.0 | 54.9 | 55.5 |

**How far each term must move alone, from lane (b):**

| single term | 2,150 | 1,555 | suffices alone? |
|---|---|---|---|
| read time × (fewer bytes or a faster bus) | × 0.53 / 0.45 / 0.42 = 75.9 / 89.1 / 96.1 GB/s | × 0.48 / 0.41 / 0.36 | no: above the interface's 51.2 GB/s; as bytes it is under the arithmetic bound (about × 0.66 at 2,150, Ebony's review) unless weights are skipped |
| joins | to −11.7 / −24.4 / −25.4 ms | negative | **no**, impossible |
| attention + head + other | to −23.7 / −39.9 / −30.5 ms | negative | **no**, impossible |
| tokens per pass, extra columns free | 1.49 / 1.69 / 1.66 | 1.55 / 1.76 / 1.75 | no: above the measured 1.52 / 1.33 / 1.39 on two subjects, and columns are not free |
| joins 0 **and** every byte at 45.2 GB/s | 11.62 / 10.22 / 9.97 tok/s | 11.22 / 9.85 / 9.61 | no |

**Pairs that give 12** (largest share x of (b)'s read time that still gives 12, 2,150; a second column priced at read × 1.15, attention
and other ops × 2, head × tau; no arithmetic bound in this table, so x under about 0.66 needs skipped weights):

| joins | tau 1.0 | 1.33 | 1.45 | 1.6 | 2.0 |
|---|---|---|---|---|---|
| launched, 4 per layer | 0.51 / 0.43 / 0.40 | 0.62 / 0.52 / 0.47 | 0.71 / 0.60 / 0.56 | 0.83 / 0.71 / 0.66 | 1.15 / 0.98 / 0.92 |
| launched, 3 per layer | 0.59 / 0.50 / 0.47 | 0.69 / 0.58 / 0.54 | 0.78 / 0.66 / 0.62 | 0.90 / 0.77 / 0.72 | 1.22 / 1.04 / 0.98 |
| single submission, 3 per layer (90 us) | 0.76 / 0.65 / 0.62 | 0.83 / 0.71 / 0.66 | 0.93 / 0.79 / 0.74 | 1.05 / 0.89 / 0.84 | 1.37 / 1.17 / 1.11 |
| free | 0.84 / 0.71 / 0.68 | 0.90 / 0.77 / 0.72 | 0.99 / 0.85 / 0.80 | 1.11 / 0.95 / 0.90 | 1.43 / 1.23 / 1.17 |

Reading: at tau 1 and launched joins the body must be read in 0.43 (Llama-2) and 0.40 (DeepSeek) of (b)'s time. The full column rule,
perfectly returned, is 0.644. So **12 needs at least three things at once on the two large subjects**: real skipping, joins near a third of
today's, and either tau near 1.45 or a second byte lever.

## 4. The model

New against memo-31 (which had one keep for both engines):

- **Keep per engine:** `dg` for the GPU's rows (S2), `d` for the CPU's rows (K1 or K1g strips, or dense). GD is then expressible:
  centre 9.00 / 7.94 / 7.93, against Ebony's 9.03 / 7.96 / 7.93 by differences.
- **Width w and tokens per pass:** cost of each extra column `a` on the CPU's arithmetic (centre 1.65, *host*, memo-20 T1) and `cg` on the
  GPU's (centre 1.70, never measured); the CPU gets a share `free_x` (0.5) of the bus a slower GPU frees; attention and other ops × w; the
  head once per committed token; 2.6 ms per guess; the pass is divided by tau; one unused width-1 graph per 32 tokens stays outside.
- **Union of masks:** w positions in one pass keep the union of their kept columns (0.84 at keep 0.6 if independent; `rho` for overlap).
- **Bytes per Q4_0 byte per engine** (`gbytes`, `cbytes`) with an arithmetic factor per engine: N3 (GPU copy only) and C8 (both engines).
- **Joins:** FF (one join per FFN), B1 (one per attention block; attention charged in full to the CPU, the GPU attention kernel is not
  priced), SF (all-in 90 us per join; 10 % and 90 % values 200 and 50).
- **Band:** memo-31's method on the ms of one pass, with its two judgement factors unchanged (model error ± 5 %, share of the modelled gain
  realised 0.60 / 0.85 / 1.00), one launch per tensor with probability 0.3, the GPU clock mix; tau drawn with sd 0.085.
  Medians are therefore 0.6 to 1.8 tok/s under the centres. (b) and (d) reproduce memo-31's medians within 0.01.

Limits: no lane decode exists; the arithmetic of K1 strips at width 2 uses Ebony's lower bound (19.4 GB/s touched); the perplexity
products assume independent costs.

## 5. Prices of the combinations

### 5.1 Without draft-type methods (2,150 | 1,555; median, 80 % band; centre in brackets)

| stack | 2,150 | 1,555 | perplexity product | total memory, GB |
|---|---|---|---|---|
| (b) dense rows, 4 joins | 7.73 / 6.80 / 6.88 [8.24 / 7.41 / 7.47] | 7.15 / 6.37 / 6.39 | 1.000 / 1.001 / 1.000 | 3.60 / 4.08 / 4.07 |
| GD = b + rule on the GPU's rows | 8.12 (7.40–9.01) / 7.06 (6.31–7.86) / 7.09 (6.40–7.85) [9.00 / 7.94 / 7.93] | 7.47 / 6.64 / 6.56 | 1.012 / 1.026 / 1.015 | 3.62 / 4.09 / 4.07 |
| GD + K1g (full rule) | 8.85 (8.08–9.83) / 7.61 (6.77–8.54) / 7.53 (6.75–8.40) [9.81 / 8.55 / 8.46] | 8.16 / 7.06 / 6.96 | 1.039 / 1.035 / 1.039 | 3.57 / 4.04 / 4.04 |
| GD + FF | 8.55 (7.49–9.61) / 7.43 (6.34–8.34) / 7.42 (6.43–8.29) [9.76 / 8.52 / 8.46] | 7.86 / 6.96 / 6.87 | 1.017 / 1.029 / 1.016 | 3.63 / 4.10 / 4.08 |
| GD + HS | 8.43 / 7.16 / 7.48 [9.44 / 8.08 / 8.53] | 7.80 / 6.75 / 7.01 | 1.032 / 1.042 / 1.029 | 3.66 / 4.10 / 4.13 |
| b + N3 (GPU copy at 3 bits) | 7.79 / 6.87 / 6.96 [8.47 / 7.65 / 7.69] | 7.16 / 6.39 / 6.39 | 1.032 / 1.021 / 1.016, guessed | 3.18 / 3.57 / 3.60 |
| **NS = GD + FF + HS** | 8.89 (7.73–10.08) / 7.54 (6.41–8.49) / 7.86 (6.73–8.89) [10.28 / 8.69 / 9.14] | 8.25 / 7.08 / 7.37 | 1.037 / 1.046 / 1.030 | 3.66 / 4.11 / 4.13 |
| **NS2 = GD + K1g + FF** | 9.46 (8.28–10.60) / 8.01 (6.79–9.06) / 7.89 (6.77–8.86) [10.67 / 9.20 / 9.08] | 8.63 / 7.40 / 7.26 | 1.039 / 1.035 / 1.039 | 3.58 / 4.05 / 4.04 |
| NS + B1 | 9.32 (7.75–10.61) / 7.83 (6.42–8.82) / 8.19 (6.75–9.30) [10.94 / 9.11 / 9.62] | 8.58 / 7.28 / 7.63 | as NS | 3.66 / 4.11 / 4.13 |
| NS2 + B1 | 9.76 (8.18–11.08) / 8.31 (6.78–9.40) / 8.21 (6.78–9.22) [11.39 / 9.67 / 9.52] | 8.87 / 7.63 / 7.46 | as NS2 | 3.58 / 4.05 / 4.04 |
| GD + SF | 9.61 (8.55–10.93) / 8.30 (7.45–9.32) / 8.25 (7.45–9.23) [11.10 / 9.52 / 9.35] | 8.93 / 7.78 / 7.60 | 1.017 / 1.029 / 1.016 | 3.65 / 4.12 / 4.11 |
| ND− = GD + FF + SF + HS | 10.61 (9.40–12.08) / 8.81 (7.91–9.87) / 9.16 (8.18–10.33) [12.31 / 10.08 / 10.57] | 9.81 / 8.24 / 8.56 | 1.037 / 1.046 / 1.030 | 3.69 / 4.14 / 4.16 |
| ND2 = GD + K1g + FF + SF | 11.30 (9.93–12.89) / 9.55 (8.46–10.78) / 9.24 (8.27–10.38) [13.09 / 10.95 / 10.61] | 10.27 / 8.77 / 8.42 | 1.039 / 1.035 / 1.039 | 3.63 / 4.09 / 4.08 |
| ND = ND2 + HS | 11.97 (10.40–13.81) / 9.75 (8.60–11.05) / 10.01 (8.81–11.40) [14.05 / 11.23 / 11.71] | 11.00 / 8.98 / 9.25 | **1.060 / 1.051 / 1.053: over the budget on all three** | 3.66 / 4.11 / 4.13 |

- **The lever order by size:** SF (+1.2 on the slowest subject's median, if it exists), K1g (+0.5), FF (+0.35), B1 (+0.3), GD (+0.26), HS
  (+0.1 on Llama-2, +0.4 on DeepSeek). FF and B1 are worth less once SF is in, and the reverse.
- **HS and the full rule do not fit together** (ND). Per subject the choice is HS or strips; DeepSeek is the one that prefers HS.
- **Bounds on GD's row, centre:** free joins 12.78 / 10.74 / 10.43; a GPU column kernel at kg 1.15 on every shape 9.81 / 8.44 / 8.38;
  the rule real on both engines (kg 1.0, strips at K1's arithmetic) 10.69 / 9.21 / 9.05, with FF 11.80 / 10.01 / 9.76, with FF and SF
  14.58 / 11.94 / 11.46. So even perfectly returned skipping with three launched joins stays near 10 on the two large subjects.

### 5.2 A whole-body 3-bit copy (C8, Ebony's item; both engines read 14 of 18 bytes)

| | 2,150 | 1,555 |
|---|---|---|
| centre by kernel cost on both engines, bytes × 0.778: 1.0 / 1.1 / 1.2 / 1.3 × | 9.23 / 8.36 / 8.37; 9.07 / 8.21 / 8.22; 8.89 / 8.03 / 8.07; 8.70 / 7.86 / 7.94 | 8.75 / 8.00 / 7.89; 8.52 / 7.76 / 7.68; 8.16 / 7.44 / 7.43; 7.80 / 7.13 / 7.13 |
| the same at bytes × 0.806 (a level table per block) | 9.12 / 8.25 / 8.29; 8.93 / 8.07 / 8.10; 8.78 / 7.93 / 7.97; 8.63 / 7.80 / 7.83 | 8.65 / 7.88 / 7.79; 8.43 / 7.69 / 7.63; 8.15 / 7.42 / 7.41; 7.78 / 7.10 / 7.11 |
| **C8, median (80 %)**, kernel 1.1 (1.0 to 1.3) | 8.39 (7.80–9.14) / 7.32 (6.67–8.11) / 7.41 (6.79–8.17) | 7.32 (6.60–8.20) / 6.58 (5.78–7.48) / 6.63 (5.89–7.46) |
| **C8 + FF, median (80 %)** | 8.85 (7.96–9.76) / 7.67 (6.75–8.60) / 7.73 (6.87–8.63) | 7.64 (6.68–8.70) / 6.87 (5.79–7.89) / 6.89 (5.90–7.83) |
| C8 + FF, centre by kernel cost 1.0 / 1.1 / 1.2 / 1.3 | 9.98 / 8.97 / 8.94; 9.77 / 8.76 / 8.74; 9.60 / 8.58 / 8.59; 9.37 / 8.40 / 8.45 | 9.43 / 8.57 / 8.41; 9.20 / 8.32 / 8.18; 8.80 / 7.95 / 7.89; 8.38 / 7.60 / 7.53 |
| C8 + FF + HS, median | 9.22 / 7.79 / 8.23 | 8.00 / 6.99 / 7.40 |
| C8 + FF + B1 + HS (her N0c), median | 9.46 (8.14–10.69) / 8.09 (6.87–9.13) / 8.54 (7.24–9.69) | 8.30 / 7.18 / 7.61 |

- **My centre at 1.1 × is 9.07 / 8.21 / 8.22 against her ceiling of 9.61 / 8.72 / 8.70.** The body then moves at 46.4 to 46.7 GB/s of Q4_0
  bytes, which is 36 GB/s of real traffic: the engines are held by arithmetic and coupling, not by the bus. That is why kernel cost matters
  (0.2 tok/s per 0.1 ×) and bytes hardly do (0.778 against 0.806: 0.1 tok/s).
- **Against the rule at equal build cost:** C8 + FF (8.85 / 7.67 / 7.73) lies between GD + FF (8.55 / 7.43 / 7.42) and NS2 (9.46 / 8.01 / 7.89).
- Its perplexity (taken as 1.030 / 1.0225 / 1.0225 from her +1.5 to +3 %) is **not measured**; with HS it is over the budget on Yi (1.0504).
- **Its real value is memory:** 2.82 / 3.16 / 3.21 GB in total, 0.5 to 0.6 GB under today's resident file.

### 5.3 Draft-type methods (set aside 2026-12-13; **every row needs the owner's word**)

| stack | 2,150 | 1,555 | product | memory |
|---|---|---|---|---|
| b + W2 | 9.30 (8.37–10.49) / 7.39 (6.61–8.37) / 7.66 (6.88–8.63) [10.28 / 8.17 / 8.52] | 7.89 / 6.31 / 6.53 | 1.000 / 1.001 / 1.000 | 3.60 / 4.05 / 4.05 |
| b + W2 + FF + HS | 9.93 (8.73–11.44) / 7.66 (6.68–8.79) / 8.32 (7.26–9.60) [11.58 / 8.80 / 9.72] | 8.51 / 6.62 / 7.21 | 1.020 / 1.017 / 1.014 | 3.63 / 4.08 / 4.11 |
| b + W2 + FF + B1 + HS | 10.13 (8.78–11.73) / 7.76 (6.70–8.93) / 8.51 (7.33–9.85) [11.95 / 8.99 / 9.95] | 8.62 / 6.68 / 7.28 | the same | 3.63 / 4.07 / 4.10 |
| b + W2 + SF | 10.47 (9.24–11.97) / 8.33 (7.40–9.49) / 8.59 (7.65–9.76) [11.88 / 9.30 / 9.59] | 8.86 / 7.09 / 7.30 | 1.000 / 1.001 / 1.000 | 3.62 / 4.08 / 4.08 |
| b + W2 + FF + SF + HS | 11.33 (9.91–13.05) / 8.65 (7.67–9.89) / 9.41 (8.29–10.80) [13.13 / 9.80 / 10.81] | 9.65 / 7.44 / 8.18 | 1.020 / 1.017 / 1.014 | 3.65 / 4.10 / 4.13 |
| b + W3 + FF + SF + HS (tau assumed) | 10.03 / 7.37 / 8.21 [11.33 / 8.07 / 9.04] | 8.11 / 6.03 / 6.68 | the same | 3.63 / 4.08 / 4.11 |

- **A width-2 pass costs 1.20 to 1.21 of a width-1 pass at the centre** (1.12 at the good end, 1.34 at the bad end). On the set's tokens
  per pass (1.359 / 1.450 / 1.472) b + W2 is 9.29 / 8.82 / 8.94; on the scored prompt, which is what the claim uses, 10.28 / 8.17 / 8.52.
- **Width 2 and the column rule do not stack.** Two positions keep the union of their columns (0.84 if the masks are independent), and S2
  at 0.84 is no faster than dense rows: GD + W2 = b + W2 (10.29 / 8.19 / 8.53). With identical masks it would be 10.81 / 8.56 / 8.77.
  The overlap of adjacent tokens' masks was never measured. This is where my price leaves Ebony's W3 to W5 (section 9).
- **Width 3 loses to width 2** at these column costs (pass × 1.4 for an assumed tau of 1.62 / 1.40 / 1.48); memo-21's closure stands.
- **At 1,555 width 2 is at or under the dense lane on Llama-2** (6.31 against 6.37): the arithmetic is no longer idle there.

### 5.4 What was never measured together

Every product above multiplies ratios measured alone, mostly on 40 chunks: the lane's half precision (emulated, `-ub 1`), the rule on the
GPU's rows (E31-3; at share 0.65 for stacks whose GPU share passes 0.57), the full rule (P1 gates), HS (E30-3). Never measured in any
combination: lane + rule on the real Adreno arithmetic; GD + HS; full rule + HS; FF or B1 with anything (FF itself is unmeasured, taken as
1.000); C8 and N3 (no measurement at all); the rule under width 2 (a position computed with another position's columns added).
**Three products sit within 0.5 point of the limit** (NS on Llama-2 1.046, ND− the same, GD + HS 1.042), which is inside one screen's
standard error (0.3 to 0.5 point).

## 6. Sensitivity: which unknown moves the result most

ms of one pass at each input's 10 % | 90 % value (Llama-2; the pass 12 allows is 76.6 ms; 1 ms is about 0.07 tok/s near 9 tok/s):

| unknown (10 % / centre / 90 %) | on NS2 + B1 | on ND2 | on b + W2 + FF + B1 + HS |
|---|---|---|---|
| join inside one submission, all-in (200 / 90 / 50 us) | – | **+8.8 \| −3.8** | – |
| launched join's tail (160 / 85 / 30 us) | +4.8 \| −3.5 | – | +4.8 \| −3.5 |
| K1g beside the GPU (12.7 / 16.2 / 20.1 GB/s touched) | **+6.0 \| −3.1** | +7.3 \| −4.2 | – |
| bus sum (41.3 / 45.2 / 46.5) | +2.9 \| −0.3 | +1.6 \| −0.2 | **+8.2 \| −2.3** |
| share of the freed bus the CPU gets (0 / 0.5 / 1) | – | – | +6.9 \| −5.7 |
| second column on the GPU, cg (2.1 / 1.7 / 1.4) | – | – | +6.7 \| −5.2 |
| second column on the CPU, a (1.85 / 1.65 / 1.5) | – | – | +1.5 \| −0.8 |
| S2 by shape | +1.0 \| −0.9 | +2.0 \| −1.5 | – |
| GPU rows beside the CPU (22.5 / 24.23 / 25.5) | +1.1 \| −0.8 | +0.6 \| −0.6 | −1.4 \| +1.4 |
| tokens per pass ± 1 sd (0.085) | – | – | −0.5 \| +0.5 tok/s on Llama-2 |
| 3-bit kernel cost on both engines (1.3 / 1.1 / 1.0), on C8 + FF | +4.7 \| −2.6 | | |

Outside the table and larger than any row: whether SF exists at all (my P 0.25, Ebony's 0.05), whether the copies stay resident
(about 0.5), and the share of the modelled gain a first lane decode realises (0.60 / 0.85 / 1.00, worth 0.6 to 1.8 tok/s on these stacks).

## 7. Memory

Held on this phone (*device*): 3.4 GB anonymous (R72); 1.50 GB of GPU buffers as 1.75 GB of kgsl pages + 2.6 GB anonymous, VmRSS 4.11 GB
(R75 x4r); the served file, 3.33 / 3.75 / 3.77 GB, in 36 of 36 decodes (R86). Not held: 4.2 GB anonymous (R72).

| stack | GPU copy, kgsl | CPU strips or copy, anonymous | served pages read | tables | **total** | pinned or anonymous | counts? |
|---|---|---|---|---|---|---|---|
| (b) | 1.90 / 2.27 / 2.11 | 0 | 1.70 / 1.81 / 1.96 | 0 | 3.60 / 4.08 / 4.07 | 1.90 / 2.27 / 2.11 | edge on two |
| GD, GD + FF, NS, NS + B1 | 2.04–2.10 / 2.33–2.41 / 2.16–2.21 | 0 | 1.53–1.58 / 1.69–1.75 / 1.87–1.91 | 0 to 0.05 | 3.62–3.66 / 4.09–4.11 / 4.07–4.13 | 2.04–2.13 / 2.33–2.42 / 2.16–2.27 | edge; DeepSeek with HS is above x4r's 4.11 |
| GD + K1g, NS2, NS2 + B1, ND2 | 1.70–2.07 / 2.03–2.39 / 1.91–2.21 | 1.34–1.65 / 1.60–1.90 / 1.52–1.78 | 0.22 / 0.11 / 0.35 | 0 | 3.57–3.63 / 4.04–4.09 / 4.04–4.08 | 3.36–3.41 / 3.93–3.98 / 3.69–3.73 | edge; 3.9 GB pinned or anonymous on Llama-2 was never held |
| GD + SF, ND− | 2.24–2.28 / 2.56–2.58 / 2.38 | 0 | 1.38–1.41 / 1.54–1.55 / 1.72 | 0 to 0.05 | 3.65–3.69 / 4.12–4.14 / 4.11–4.16 | 2.24–2.31 / 2.56–2.60 / 2.38–2.44 | **above 4.11 on two**; a smaller GPU share must be chosen |
| width-2 stacks | 1.55–1.75 / 1.83–2.04 / 1.70–1.91 | 0 | 1.83–2.00 / 2.00–2.18 / 2.12–2.30 | 0.04 to 0.09 | 3.60–3.65 / 4.05–4.10 / 4.05–4.13 | 1.62–1.82 / 1.88–2.10 / 1.74–2.01 | edge |
| b + N3 | 1.46 / 1.75 / 1.63 | 0 | 1.72 / 1.82 / 1.97 | 0 | 3.18 / 3.57 / 3.60 | 1.46 / 1.75 / 1.63 | **inside** what was held |
| C8, C8 + FF | 1.09–1.29 / 1.55–1.59 / 1.45–1.49 | 1.32–1.49 / 1.47–1.51 / 1.38–1.41 | 0.22 / 0.11 / 0.35 | 0 | 2.79–2.82 / 3.16–3.17 / 3.21–3.22 | 2.58–2.61 / 3.05–3.06 / 2.86–2.87 | **inside** |

- All totals assume, as memo-31 did, that the served pages of rows held in a copy are left cold. If they had to stay, every stack is dead.
- **No stack is killed by memory on paper and only the 3-bit ones are safe.** Faster joins raise the GPU's best share and so the copy:
  SF stacks are the largest. The share can be capped at a small speed cost; that trade is not priced.
- P(resident on all three), judgement: 0.5 for the rows marked edge, 0.4 for those above 4.11, 0.8 for the 3-bit rows.

## 8. Does any combination reach 12 on all three?

**No.** Share of 20,000 draws with all three at or above 12, 2,150 state, given the stack is built and resident:

| stack | P(slowest ≥ 9 / 10 / 11 / 12) | P(levers exist) | × P(resident) | joint P(12) |
|---|---|---|---|---|
| NS2 (no SF) | 0.070 / 0.002 / 0 / 0 | 0.16 | 0.5 | 0 |
| NS2 + B1 (no SF) | 0.166 / 0.008 / 0 / 0 | 0.05 | 0.5 | 0 |
| ND2 | 0.613 / 0.195 / 0.025 / 0.001 | 0.04 | 0.5 | 0.00002 |
| ND (over the budget, shown for scale) | 0.787 / 0.400 / 0.109 / 0.015 | 0.03 | 0.5 | 0.0002 |
| b + W2 + FF + B1 + HS (owner; no SF) | 0.088 / 0.007 / 0 / 0 | 0.07 | 0.5 | 0 |
| b + W2 + FF + SF + HS (owner) | 0.350 / 0.083 / 0.010 / 0.001 | 0.06 | 0.5 | 0.00003 |

A zero means none of 20,000 draws; read it as under 0.0001. At 1,555 no in-budget stack has a single draw at 12 on all three.

- **Nearest without SF:** NS2 + B1, slowest subject 8.21 at the median and 9.22 at its 90 % value. Buildable today: NS2, 7.89 and 8.86.
- **Nearest with SF:** ND2, slowest subject 9.24 and 10.38.
- **The top of the paper** (every input of the row at its 90 % value at once, GPU 840; not a forecast): NS2 + B1 12.52 / 10.52 / 10.30;
  ND2 14.99 / 12.30 / 11.77; b + W2 + FF + SF + HS 15.67 / 11.71 / 12.83; ND 16.27 / 12.65 / 13.13 (over the budget).
  Only the over-budget stack clears 12 on all three there.
- **The two measurements that would change the answer most:**
  1. the join gap inside one submission on the Adreno 660 (test D2). If it is near 90 us, ND2's median stands; if it is as R86 J's chain,
     every SF row falls to its no-SF neighbour.
  2. whether skipped columns are real bytes: K1g beside the GPU (E31-2) and a GPU column kernel near kg 1.15 (Ebony's E32-3).
  Both good would move P(12, given built) on ND2 from 0.001 to perhaps 0.03 to 0.05. **They do not make it 0.1**: DeepSeek's corner value
  is 11.77, and it needs HS, which the full rule's budget excludes.
- A third, for the owner's lane only: tokens per pass on Llama-2's scored prompt. 12 needs 1.66 on the best stack; 1.333 was measured.

## 9. Review of Ebony's memo-32 (`ebony-bottleneck32.md`)

1. **Her "three walls" reading is right and I adopt it.** Section 2's table confirms that bytes alone cannot reach 12 at either GPU bound.
   One correction of emphasis: the binding second wall is the joins, not the GPU's arithmetic. With two joins per layer her zero-byte row passes 12.
2. **C8 is a real finding; her price is a ceiling.** With the engines' balance it is 9.07 / 8.21 / 8.22 at 1.1 ×, not 9.61 / 8.72 / 8.70,
   and its median is 8.39 / 7.32 / 7.41. "It beats the column rule as the phone measured it" holds against GD alone (8.12 / 7.06 / 7.09)
   and not against NS2 (9.46 / 8.01 / 7.89). Its strongest argument is the 0.8 GB it frees, which she states.
3. **Her W3 to W5 (width 2 on top of the rule) are too high for a reason outside her model:** two positions keep the union of their
   columns. At independent masks the rule returns nothing at width 2. W4's 14.35 / 13.75 / 13.30 needs identical masks on adjacent
   tokens, which nobody measured. Her W rows also use the set's tokens per pass; the claim's prompt has 1.333 on Llama-2, not 1.450.
4. **Her N2 to N4 assume the rule fully real on both engines and B1 at the launched join's price.** My row for the rule real on both
   engines with FF is 11.80 / 10.01 / 9.76 (centre); hers with B1 12.34 / 11.14 / 10.89. The difference is her perfect balance and B1.
   N4's graded tier has no measurement on these files; I did not price it.
5. **On SF she is right that R86 J measured the opposite and that my first output leaned on it.** Every headline stack is now shown
   without it, and FF and B1 are the default. I keep SF on the test list at P 0.25, not 0.05: R76 put a further kernel inside one
   submission at about 14 us (*device*), and R86 J's chain flushed once per join, so it never tested one submission.
6. **Her P(12) of 0.002 without drafts and 0.01 with width 2 are higher than mine** (under 0.001 for both). The gap is the union of
   masks and the scored prompt's tokens per pass.
7. Not checked: her entropy counts, her error energies, the papers.

## 10. Test list (pass and kill lines written here, before any run)

**Host**

| # | test | pass | kill | decides |
|---|---|---|---|---|
| H1 | FF on the emulated lane: `down` split by hidden unit, three subjects, 40 chunks, `-b 512` and `-ub 1`, same `-t` on both sides (= Ebony's E32-4) | ratio to the emulated lane ≤ 1.002 on each, both settings; 3 joins per layer counted | > 1.005 on any | FF |
| H2 | products never measured: (a) rule on the GPU's rows at share 0.6 + HS; (b) full rule + FF. Same build, 40 chunks, both settings | (a) ≤ 1.042 and (b) ≤ 1.042 on each subject (0.8 point left for the Adreno's arithmetic and the screen's error) | > 1.050 on any subject at either setting | NS, NS2 |
| H3 | C8 screen (= Ebony's E32-1), with a GPU-rows-only arm at share 0.5 for N3 | whole body ≤ 1.025 on each, both settings; rows-only ≤ 1.015 | > 1.040; > 1.030 | C8, N3 |
| H4 | 3-bit kernel count (= Ebony's E32-2) | ≤ 1.15 × b1s | > 1.30 × | whether C8 is worth 8.2 or 7.9 on the slowest subject |
| H5 | **owner's word:** overlap of the rule's masks on adjacent positions, from the existing dumps (no model run if the masks are dumped; else one 4-chunk run per subject) | union keep at width 2 ≤ 0.70 | ≥ 0.80 | whether the rule and width 2 can stack at all |
| H6 | **owner's word:** tokens per pass of rule T on at least 300 pairs of the scored prompt's kind, three subjects | Llama-2 ≥ 1.45 and DeepSeek ≥ 1.45 | Llama-2 < 1.38 | the band of every width-2 row; it cannot reach the 1.66 that 12 needs (ceiling 1.53) |
| E31-4 | **owner's word**, unchanged | a ≤ 1.6 | a > 1.85 | width 2, CPU side |

**Device** (riders on the first lane cell T1, or the next probe)

| # | test | pass | kill | prediction |
|---|---|---|---|---|
| D1 | T1's residency on Llama-2 and DeepSeek at the design size (GPU copy 2.3 and 2.1 GB of kgsl, 1.8 and 2.0 GB of served pages), 30 s | Tom's lines in T1 | Tom's lines | P(pass on all three) 0.5 |
| D2 | single-submission chain (memo-31 T4): one flush carries 4 joins; print the gap inside a submission and at its boundary as mean, p50, p90, and misses | mean gap inside a submission ≤ 100 us with misses ≤ 5 % | mean ≥ 180 us, or misses > 20 % at a 100 us pad | 90 us (50 to 200); P(pass) 0.25, P(kill) 0.45 |
| D3 | dense b1s rows on cpus 4 to 7 beside the GPU row kernel, and beside S2 | ≥ 20.0 GB/s beside rows | < 17.0 | 18.4 (17 to 20.7); beside S2 × 1.11 (1.0 to 1.25) |
| D4 | E31-2, K1g, unchanged, with the returned share printed | ≥ 1.30 × K1 beside the GPU | < 1.08 × | as Ebony's |
| D5 | mean of the launched join, not only p50 and p90 | – | – | 293 us of GPU gap (240 to 370); observation |
| D6 | **owner's word:** E31-5, a two-column row kernel sharing the weight load, plus the CPU's dense rate beside it | cg ≤ 1.5 and the CPU gains ≥ half of the bus the GPU frees | cg > 1.8 | cg 1.7 (1.4 to 2.1); P(pass) 0.25 |

## 11. Try list for Tom (ranked; *estimated* medians at 2,150, slowest subject in bold)

| # | lever | label | price | build when |
|---|---|---|---|---|
| 1 | lane (b), 4 grouped joins, KS | lane numerics | 7.73 / **6.80** / 6.88 | in hand; D1 must show it resident |
| 2 | FF, one join per FFN | numerics change (float order) | GD 8.12 / 7.06 / 7.09 → 8.55 / 7.43 / **7.42** | after H1 |
| 3 | GD, S2 under the rule on the GPU's rows | numerics change, E31-3 passed at share 0.5 | (b) → 8.12 / **7.06** / 7.09 | with 2; share for Llama-2 from the measured split |
| 4 | K1g strips on the CPU | bit-identical to K1; the full rule's budget | GD + FF → NS2 9.46 / 8.01 / **7.89** | after D4 passes; not together with HS |
| 5 | HS, shortlist head, where the budget allows (DeepSeek first) | numerics change | GD + FF → NS 8.89 / **7.54** / 7.86 | after H2 (a) |
| 6 | queue one layer's GPU work in one submission (SF) | no numerics | NS2 → ND2 11.30 / 9.55 / **9.24** | only after D2 passes |
| 7 | B1, attention block on both engines by heads | numerics change; needs a GPU attention kernel and KV on the GPU | NS2 → 9.76 / 8.31 / **8.21** | after FF runs on the phone |
| 8 | C8 whole-body 3-bit copy | numerics change, unmeasured | C8 + FF 8.85 / **7.67** / 7.73; total memory −0.8 GB | if D1 fails on memory, after H3 and H4 |
| 9 | width 2 on the lane | output identical | b + W2 + FF + B1 + HS 10.13 / **7.76** / 8.51 | **owner's word**, then E31-4, D6, H6 |

## 12. What I could not check

- Any lane decode: none exists. Every lane number rests on the model, which is 6 to 8 % pessimistic on the CPU path at 2,150 and whose
  lane parts have all measured below prediction so far.
- The cost of a second column on the Adreno (cg), the bus the CPU gains beside a slower GPU (free_x), the overlap of masks (rho): assumed.
- FF's and B1's perplexity, C8's and N3's perplexity, every product of ratios.
- B1's GPU attention kernel: not priced; attention stays on the CPU in my row, so B1 is somewhat pessimistic on time and silent on feasibility.
- SF as "90 us all-in" is a formula from R86 J's pad and miss rates, not a measurement.
- Width 3's tokens per pass (assumed 1 + p + 0.6 p²).
- The memory of kgsl pages for a 3-bit image, and whether a capped GPU share keeps SF stacks under 4.11 GB.
- Ebony's counts on the served files and her literature rows.

## 13. Next questions (ranked; input to the lead, not a queue)

1. Do the copies stay resident on Llama-2 and DeepSeek (D1)? Nothing above counts otherwise.
2. What is the join gap inside one submission (D2)? It is the largest single unknown: 1.2 to 1.4 tok/s on the slowest subject.
3. Does K1g, or a GPU column kernel, return the bytes it skips (D4, E32-3)?
4. Is a goal that the nearest stacks can meet wanted beside 12? The medians say 7.9 to 8.2 without SF and 9.2 with it, on the slowest subject.
5. Does the owner want H5 and H6 run? They cost no build and decide whether width 2 is worth reopening; on today's numbers it is not, for Llama-2.
