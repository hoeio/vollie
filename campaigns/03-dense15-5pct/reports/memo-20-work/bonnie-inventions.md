# c3 memo-20 work (Bonnie), step 1: where a different computation could pay, measured, and my inventions

- **Date / author:** 2026-12-08 to 09 (night), bonnie (`claude-fable-5-2`). Not committed. No verdict here. Nothing ran on the
  phone; nothing was built (no kit, no patch, no llama.cpp build; the only repository binary used is `llama-tokenize`).
- **Owner, 2026-12-08:** invent further techniques jointly; changing the computation itself, or computing the model
  differently, is welcome. Base = memo-19's whole-SoC lane with width-2 lookahead ([bonnie-base.md](../memo-19-work/bonnie-base.md)).
- **Labels:** *device* (phone, quoted from R74 to R81), *host* (this laptop, Apple M4 Pro, measured tonight; relative only),
  *published*, *estimated* (arithmetic). **Every ms, tok/s and band is *estimated*. Every measured value in §2 is *host*, from
  a float32 forward pass of the served files, which is a screen and not `llama-perplexity`.** Triples are Yi / Llama-2 / DeepSeek.
- **Scripts (this folder):**
  - [bonnie_fwd20.py](bonnie_fwd20.py): numpy forward pass of a served Q4_0 GGUF on `lab/text/en.txt`; consecutive-token
    statistics at the input of each matrix group, PCA of the `gate‖up` input, top bit planes with exact bounds, head screens.
    Asserts next-token top-1 and perplexity on the text (0.527 / 0.579 / 0.555 and 8.38 / 6.58 / 6.96, *host*).
  - [bonnie_spec20.py](bonnie_spec20.py): singular spectra of three sampled layers per model, adjacent-layer similarity.
    Asserts that the squared singular values sum to the squared weights.
  - [bonnie_tab20.py](bonnie_tab20.py): the tables of §2 from the result files (`fwd20-*.json`, `spec20-*.json`).
  - [bonnie_inv20.py](bonnie_inv20.py): prices, as changes to `memo-19-work/bonnie_base19.py` (loaded unchanged; its three
    assertions run first). Output kept in [inv20-out.txt](inv20-out.txt).
- **Host state:** the laptop ran other agents' work all night (load average 20 to 87). That changes run times only.
- Labels B7 to B10 continue memo-19's B1 to B6. (Ebony's `ebony_sf20.py` has a control variant also called "B8": not the same thing.)

## 0. Answer first

1. **No reformulation of the body's arithmetic lowers the bytes a token must read.** Five families were measured on the served
   files tonight and each is closed with a *host* number (§2): low rank (best case +0.02 bit per weight of 4.5), reuse across
   consecutive tokens (the delta rule touches more coordinates than plain magnitude thresholding in every layer at three of the
   four inputs, but for 2 of DeepSeek's 30 layers at one; equal Q8 codes 1 to 4 %, equal blocks 0), the activation subspace (22 to 41 % of the energy lies outside the
   top 1,024 of 4,096 directions on held-out tokens), progressive precision with exact bounds (signs certified by the top 2 or
   3 bits: 0.00 to 0.02 % of dot products; the exact bound is 45 to 65 times the real error), and sharing between layers
   (cosine at most 0.006, equal nibbles at chance). The bus term stays what it is: 68.9 / 80.6 / 75.6 ms per pass.
2. **So the floor table (§1) points away from the weights.** With only the bus left the centre would run at 17.1 / 14.9 /
   15.3 tok/s (*estimated*); the 55 / 53 / 64 ms per pass that are not bus are joins, head, attention, small operations and the
   second position's arithmetic. A different computation pays where the two engines wait for each other, not where they multiply.
3. **My inventions (§3), all on that side:**
   - **B7 own inputs first.** The GPU starts the next matrix group on the part of the input vector it produced itself, with a
     kernel queued ahead and no host step, and finishes the group when the CPU's part arrives. The GPU's end-to-seen time
     (111 µs, *device*) and the cold launches hide under GPU work; the CPU's rows stay bit-identical. **−10.3 / −9.2 / −9.3 ms
     per metric token cool (band +1 to −16)**: about two thirds of what the persistent kernel F would give, without F and
     without a GPU attention kernel. P 0.3.
   - **B8 movable boundary.** The base fixes each engine's rows at load, but the best GPU share moves from 0.45 to 0.53 between
     a cool and a capped decode, and the state is not known at load. A shard fixed for the wrong state costs 7 to 11.5 ms per
     token; the best compromise still costs 2 to 6. An overlap band of 0.25 to 0.29 GB that either engine may run removes it. P 0.5.
   - **B9 head screen from the file's own top bits.** The top 2 bits of the served Q6_K head put the exact winner inside their
     top 64 rows in 2,400 of 2,400 positions (*host*, three subjects). As the proposer in Ebony's N7 it needs no calibration
     sidecar and missed nothing, but reads three times the sketch's bytes: worth 0 to 4 ms per token less than her sketch. A fallback.
   - **B10 dead tail of the prefill** (exact, free): the last layer's `q`, `o` and FFN are never used for any prompt position
     but the last. About 2.8 % of the prefill's arithmetic. A rider for N2, not a lever.
4. **Stack.** R1 = centre + B7 + B4 + N4 prices at **11.83 / 10.91 / 10.74 cool and 11.69 / 10.77 / 10.61 at 2,150** against
   memo-19's S1 at 11.97 / 11.07 / 10.88 and 11.83 / 10.95 / 10.76. R1 needs neither B1's GPU attention kernel (unrun on the
   660; without it B1 is worth 2 ms) nor F. With N3: 12.48 / 11.48 / 11.36 cool. It does not reach 12 on Llama-2 or DeepSeek.
5. **Tom's T1 and T7 (memo-19-work/tom-host-tests.md, read tonight) move the planning column to "2,150 at the first token"**:
   at second 12 after a released start the A78 cap was 2,419 in 4 of 18 runs and 2,150 in 14 (*device* data); the k = 2 kernel
   holds e 0.65 (*host*), k = 16 is 6 to 19 % dearer than N2 assumed.

## 1. The base pass term by term: floor if the mathematics were reformulated

Centre, cool start, width 2, steady state; ms per two-position pass and ms per metric token (÷ 1.326 / 1.448 / 1.385 tokens per
pass); all *estimated* (`bonnie_inv20.py`, last block). "Floor" = what the term could fall to under the named reformulation.

| term | per pass | per token | reformulation looked at | floor, exact | floor inside the +5 % budget | state after tonight |
|---|---|---|---|---|---|---|
| bus: every body byte once at 45.2 GB/s | 68.9 / 80.6 / 75.6 | 52.0 / 55.7 / 54.6 | codebook / LUT; low rank + residual; delta reuse; progressive precision; layer sharing; activation subspace | × 0.91 (entropy of the nibbles, *host*, memo-18; no decoder fast enough) | × 0.78 to 0.89 (N3's 3.5 bits; Ebony's scale-free blocks) and nothing below on these files | **closed for my five families** (§2); whole body at × 0.778 would be 11.2 / 10.9 / 10.1 tok/s, at × 0.5 13.4 / 13.2 / 11.9 |
| joins, launches, slack | 23.7 / 23.6 / 22.2 | 17.8 / 16.3 / 16.0 | make the engines work-conserving (B7); one join per block (B1); persistent kernel (F) | 2.4 to 2.6 (F) | – | **B7: 10.7 / 10.7 / 10.0 left** (3.3 to 3.6 at its high end) |
| head, two positions | 12.9 / 6.4 / 20.7 | 9.8 / 4.4 / 14.9 | certified argmax by bit planes or norm bounds; screens | full head (no certificate exists: §2.5) | – | exact pruning closed; screens only with an exact check behind them (N7); **B9** is such a screen |
| attention, two positions | 7.9 / 10.0 / 8.1 | 5.9 / 6.9 / 5.9 | (Ebony's lane this round: static attention rules) | – | – | not mine |
| other operations, two positions | 4.7 / 5.9 / 6.2 | 3.5 / 4.1 / 4.4 | B7 moves the GPU's share of the residual add, norm weights and GLU into its kernels | about × 0.6 | – | small; counted as 0 in B7's price |
| CPU arithmetic and coupling (second position) | 5.0 / 5.8 / 5.3 | 3.8 / 4.0 / 3.9 | Tom's T1: e 0.65 at k = 2 (*host*), 0.67 to 0.71 by A78 count | – | – | base holds (+0.3 ms) |
| guess head | 1.6 | 1.2 | – | – | – | – |
| GPU idle (inside the terms above) | 27.1 / 23.9 / 36.6 | – | B7 fills the idle between kernels; B4 / N7 fill the head's | – | – | – |
| clock state at decode start | +16.8 / +15.1 / +18.7 per token at 2,150 … +21.9 / +19.9 / +24.6 at 1,555 | | N2; B8 keeps the split right in whichever state the decode meets | – | – | T7: plan at 2,150 |

- **Only the bus left** (every other term of the pass zero): 17.06 / 14.91 / 15.33 tok/s. Tokens per pass that 12 needs then:
  0.90 / 1.12 / 1.04, against 1.33 / 1.45 / 1.39 measured (*host*). So the bus alone does not forbid 12; the other terms do.
- **One term removed at a time** (tok/s): joins 12.07 / 11.42 / 10.47; head 11.00 / 10.06 / 10.35; attention 10.55 / 10.31 /
  9.47; other 10.29 / 10.02 / 9.34; CPU arithmetic 10.32 / 10.01 / 9.29 (base 9.93 / 9.63 / 8.97 steady).

## 2. Host measurements (all *host*; a float32 forward pass on English prose, not the gate)

Setup: `lab/text/en.txt`, windows of 256 tokens (BOS + 255), statistics from position 16 on. Yi: 12 windows, 956 scored
pairs (a leftover run with the larger setting finished last and its file is the one kept); Llama-2 and DeepSeek: 8 windows,
717 pairs each. The spectra cover all three.
Inputs: `a` = `q‖k‖v` input, `z` = `o` input (attention output), `f` = `gate‖up` input, `h` = `down` input.

### 2.1 Reuse between consecutive tokens (delta, output-space reuse): closed

Median over layers (min to max). "Keep" = share of input coordinates that must be touched so that the dropped part is 1 % of the
input's energy: magnitude rule (drop the smallest values) against delta rule (reuse the previous token's product, update the
coordinates that moved most). The delta rule is scored after one step, its best case.

| | `a` | `z` | `f` | `h` |
|---|---|---|---|---|
| Yi: cosine with the previous token | 0.70 (0.54 to 0.90) | 0.64 (0.37 to 0.84) | 0.46 (0.17 to 0.56) | 0.28 (0.06 to 0.51) |
| Yi: change ÷ energy; best of the last 8 tokens | 0.61; 0.53 | 0.76; 0.65 | 1.07; 0.93 | 1.39; 1.23 |
| Yi: keep at 1 %, magnitude / delta | 0.61 / 0.65 | 0.54 / **0.48** | 0.72 / 0.73 | 0.51 / 0.64 |
| Yi: keep at 5 %, magnitude / delta | 0.36 / 0.41 | 0.32 / **0.27** | 0.53 / 0.55 | 0.30 / 0.43 |
| Llama-2: cosine | 0.48 (0.32 to 0.63) | 0.67 (0.48 to 0.87) | 0.40 (0.21 to 0.50) | 0.29 (0.10 to 0.47) |
| Llama-2: change ÷ energy; best of 8 | 1.04; 0.97 | 0.72; 0.62 | 1.19; 1.09 | 1.40; 1.27 |
| Llama-2: keep at 1 %, magnitude / delta | 0.71 / 0.72 | 0.54 / **0.43** | 0.73 / 0.75 | 0.54 / 0.65 |
| Llama-2: keep at 5 %, magnitude / delta | 0.51 / 0.53 | 0.31 / **0.23** | 0.55 / 0.57 | 0.33 / 0.45 |
| DeepSeek: cosine | 0.46 (0.24 to 0.52) | 0.62 (0.44 to 0.85) | 0.44 (0.19 to 0.63) | 0.29 (0.06 to 0.59) |
| DeepSeek: change ÷ energy; best of 8 | 1.09; 0.97 | 0.79; 0.61 | 1.11; 0.98 | 1.37; 1.22 |
| DeepSeek: keep at 1 %, magnitude / delta | 0.70 / 0.72 | 0.53 / **0.46** | 0.73 / 0.74 | 0.53 / 0.63 |
| DeepSeek: keep at 5 %, magnitude / delta | 0.50 / 0.53 | 0.30 / **0.25** | 0.55 / 0.56 | 0.32 / 0.42 |
| layers where delta beats magnitude at 1 % (Yi; Llama-2; DeepSeek) | 0 of 32; 0 of 32; 0 of 30 | 31 of 32; 32 of 32; 30 of 30 | 0; 0; 2 of 30 | 0; 0; 0 |
| Q8_0 codes equal to the previous token's (Yi; Llama-2; DeepSeek) | 0.016; 0.015; 0.014 | 0.033; 0.037; 0.032 | 0.013; 0.011; 0.011 | 0.019; 0.019; 0.021 |
| whole 32-blocks equal, codes and scale | 0.000 | 0.000 | 0.000 | 0.000 |
| Q8_0 codes equal to 0; of magnitude at most 1 (Yi; Llama-2; DeepSeek) | 0.013, 0.038; 0.010, 0.029; 0.010, 0.030 | 0.010, 0.030; 0.009, 0.028; 0.010, 0.029 | 0.009, 0.026; 0.008, 0.023; 0.008, 0.024 | **0.045**, 0.109; **0.041**, 0.100; **0.043**, 0.102 |

- **Exact reuse is nil:** 1 to 4 % of the int8 codes repeat and no block repeats, so nothing of a product can be carried over
  bit-identically. Exact skipping of zero codes is 4 to 5 % of `down`'s columns (memo-19 had closed it on the kernel; this is its size).
- **Inexact reuse loses to plain thresholding** at `a`, `f` and `h` in every layer of all three subjects but two (`f`, DeepSeek,
  2 of 30 layers). This extends memo-11
  exotic §3.8 (one layer, final state) to every layer and every matrix input.
- **The one exception is `z`** (the attention output changes slowly: delta keeps 0.43 to 0.48 against 0.53 to 0.54). `o` is 8 to 10 % of
  the body; a column kernel costs 1.698 per touched byte (*device*, R79). 0.09 × (1 − 0.45 × 1.7) is under 2 % of the bytes.
  Closed by arithmetic.
- DeltaLLM (*published*, arXiv 2507.19608, search summary only) reports 57 to 60 % temporal sparsity "in attention" with a
  threshold; that is the `z`-side effect at a looser error, not a body-wide one.

### 2.2 Low rank, and low rank plus a residual: closed

Three layers per model (L/8, L/2, 7L/8). "Net bits" = best over r of [bits saved on a residual stored at equal distortion,
min(4.5, ½ log2 1/(1 − energy_r))] − [8-bit rank-r factors, 8 r (m + n) / (m n)].

| matrix | energy in the top 256 directions | in the top 1,024 | rank share for 90 % / 99 % | best net bits per weight (of 4.5) |
|---|---|---|---|---|
| `q` | 0.43 / 0.44 / 0.42 | 0.78 / 0.81 / 0.80 | 0.38 / 0.37 / 0.37; 0.69 / 0.67 / 0.67 | +0.020 / +0.012 / +0.015 |
| `k` (Yi: 512 rows) | 0.84 / 0.45 / 0.40 | 1.00 / 0.80 / 0.79 | 0.59 / 0.37 / 0.37 | −0.005 / +0.013 / +0.021 |
| `v` (Yi: 512 rows) | 0.74 / 0.26 / 0.28 | 1.00 / 0.68 / 0.69 | 0.73 / 0.47 / 0.47 | ≤ 0 |
| `o` | 0.32 / 0.26 / 0.28 | 0.71 / 0.68 / 0.68 | 0.45 / 0.46 / 0.47 | +0.008 / +0.004 / +0.006 |
| `gate` | 0.24 / 0.23 / 0.24 | 0.55 / 0.55 / 0.56 | 0.67 / 0.67 / 0.66; 0.94 / 0.93 / 0.93 | +0.001 / +0.005 / +0.003 |
| `up` | 0.17 / 0.17 / 0.18 | 0.51 / 0.50 / 0.52 | 0.69 / 0.69 / 0.68 | ≤ +0.001 |
| `down` | 0.20 / 0.18 / 0.20 | 0.51 / 0.51 / 0.53 | 0.69 / 0.68 / 0.67 | ≤ +0.001 |

- The FFN matrices (78 % of the body) need 67 to 69 % of full rank for 90 % of their energy. **The best low-rank-plus-residual
  split saves 0.02 bit per weight of 4.5 (0.4 %)**, and only on `q` and `k`. memo-11 closed plain low rank on *published* numbers;
  this closes the exact "factors + on-demand residual" form on the subjects' own files.
- `q` and `k` are the least full (90 % at 37 % of the rank). That is Ebony's ground this round (static rules on the attention
  block), not a byte lever by itself: `q` + `k` are 11 to 17 % of a layer.
- **Activation subspace (PCA of `f`, four layers, held-out tokens):** energy outside the top 1,024 of 4,096 directions 0.22 to
  0.30 on Yi (fit on 2,560 tokens), 0.31 to 0.41 on Llama-2 and 0.28 to 0.38 on DeepSeek (fit on 1,536); outside the top 2,048:
  0.13 to 0.18, 0.20 to 0.26 and 0.18 to 0.25. The fit is short of the dimension, so these are upper bounds, but they are an order above the 1 % an input error would
  have to stay under. A `gate‖up` stored only on an input subspace is closed. *Published* support: activation-aware SVD at 20 %
  compression gives 5.11 → 7.70 on Llama-2-7B (PGSVD's table for SVD-LLM, arXiv 2510.05544, search summary).

### 2.3 Layer-similarity shared reads: closed

Cosine between the same matrix in layers l and l + 1: at most 0.006 in magnitude over 63 pairs. Equal nibbles: 0.0813 to 0.0834
against a chance level of 0.0812 to 0.0824. There is nothing to share.

### 2.4 Progressive precision with exact bounds in the body: closed

`gate` rows, three layers, 48 tokens, activations quantised as the kernel does (Q8_0). The top 2 or 3 bits of every nibble give an
estimate; the dropped bits are bounded exactly by ½ range × block scale × Σ|x| (asserted to hold for every dot product).

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| sign certified by the top 2 bits / top 3 bits | 0.0000 / 0.0000 to 0.0002 | 0.0000 / 0.0001 to 0.0002 | 0.0000 / 0.0001 to 0.0002 |
| sign of the estimate agrees (no certificate), 2 / 3 bits | 0.90 to 0.92 / 0.96 | 0.91 to 0.92 / 0.96 | 0.91 to 0.92 / 0.96 |
| rms error ÷ rms value, 2 / 3 bits | 0.25 to 0.29 / 0.11 to 0.13 | 0.21 to 0.24 / 0.09 to 0.11 | 0.23 to 0.26 / 0.10 to 0.12 |
| rms error ÷ the exact bound | 0.015 to 0.023 | 0.016 to 0.021 | 0.015 to 0.021 |

The exact bound is 45 to 65 times the real error, because the bound adds 4,096 terms linearly and the error adds them in
quadrature (√4096 = 64). No dot product in the body is decided by its top bits in the exact sense, and SiLU has no decision to
make anyway. A statistical cut is a 2-bit or 3-bit re-encode, which memo-11 and N3 already price.

### 2.5 The head: no exact certificate; a strong screen in the file's own top bits

| | Yi (64,000 rows, 960 positions) | Llama-2 (32,000 rows, 720 positions) | DeepSeek (102,400 rows, 720 positions) |
|---|---|---|---|
| cosine of the winning row with the state (median) | 0.112 | 0.171 | 0.155 |
| rows an exact bit-plane bound cannot prune (median), top 3 bits / top 2 bits | 64,000 / 64,000 | 32,000 / 32,000 | 102,400 / 102,400 |
| top 3 bits of 6: same argmax | 0.822 | 0.949 | 0.872 |
| top 3 bits: exact winner inside the plane's top 2 / 4 / 16 / 64 | 0.935 / 0.986 / 0.999 / 1.000 | 0.993 / 1.000 / 1.000 / 1.000 | 0.964 / 0.993 / 1.000 / 1.000 |
| top 2 bits of 6: same argmax | 0.672 | 0.889 | 0.749 |
| top 2 bits: exact winner inside the plane's top 16 / 64 / 256; worst rank | 0.979 / 1.000 / 1.000; 59 | 0.9986 / 1.000 / 1.000; 23 | 0.997 / 1.000 / 1.000; 25 |

- **Certified argmax is closed.** The winning logit is 0.11 to 0.17 of ‖row‖ × ‖state‖ on all three, so any norm bound (Cauchy-Schwarz on a
  residual, ball trees, a sketch with a residual norm) must leave a residual under a few per cent of the norms: that is the full
  head. The bit-plane bound prunes no row. A package that claims certified head pruning exists (`certhead`, PyPI, search
  summary; its own page says the bit width at which the bound separates is model-specific); on these heads it does not separate.
- **As an uncertified screen the planes are strong** (0 misses in 2,400 positions with 64 rows rescored on the 2-bit plane; 95 %
  upper limit on the miss rate about 0.13 %). memo-17's rank-256 int8 sketch had the winner in its top 256 in 0.994 / 0.999 / 0.990.
  This is B9 (§3).

## 3. Inventions

Prices: `bonnie_inv20.py` on the memo-19 centre; Δ = ms per metric token against the centre, in the three start states
(cool; 2,150 at the first token; 1,555 cap); 32 tokens; *estimated*. P = my judgement that it holds near its centre on all three.

| # | invention | Δ cool | Δ 2,150 | Δ cap | tok/s with it, cool | exact or numerics | needs beyond the base | P |
|---|---|---|---|---|---|---|---|---|
| B7 | own inputs first (work-conserving joins) | −10.3 / −9.2 / −9.3 | −10.8 / −9.9 / −9.6 | −11.9 / −10.9 / −10.5 | 10.82 / 10.33 / 9.59 | CPU rows bit-identical; GPU rows the lane's numerics plus a different summation order and a late norm scale | a GPU kernel variant (column range, accumulate), kernels queued ahead; no F, no GPU attention | 0.3 |
| | band: high (launch on the lead thread only) / low (`o` stays cold, 30 µs of start gap per extra kernel) | −16.0 / −14.4 / −14.1; +1.0 / +0.9 / +0.9 | | −17.6 / −16.1 / −15.5; +0.1 | 11.52 / 10.91 / 10.06; 9.64 / 9.35 / 8.74 | | | |
| B8 | movable boundary (overlap band) | 0 if the shard matches; −2.2 to −2.8 against the best fixed compromise; −7.2 to −7.9 against a cap shard | −1.7 to −2.5; −6.7 to −7.5 | −5.5 to −6.2; −10.5 to −11.5 against a cool shard | as the matched base | exact if the GPU is integer-exact (N1b); else the lane's numerics on a state-dependent row set | 0.25 to 0.29 GB more GPU buffer; row count as a kernel argument (upstream has it) | 0.5 |
| B9 | head screen from the top 2 bits of the served head, inside N7 | −9.8 / −6.2 / −10.3 (N7 with her sketch: −11.9 / −6.4 / −14.5) | −10.6 / −6.8 / −12.5 | −12.8 / −7.7 / −16.8 | 10.75 / 10.02 / 9.69 | exact output (N7's check stays) | a 2-bit copy of the head (65 / 33 / 105 MB) and its kernel; no calibration, no sidecar | 0.35 as a fallback |
| B10 | dead tail of the prefill | 0 (prefill −2.8 % of arithmetic) | 0 | 0 | – | exact | a graph cut in prefill | 0.9, worth nothing alone |

### B7 Own inputs first

- **What the base does.** Four groups per layer, each a join: launch (34 µs warm, 206 cold), both engines run their rows, the
  host sees the GPU's end 111 to 121 µs after it (*device*, R76: `e2s_us` p50 121), then the next launch. R76 measured the GPU
  idle 148 µs between kernels even when the host relaunches at once (`dgap_us`, gap 0). 128 joins: 22 to 24 ms per pass.
- **The change.** After each group every engine holds the full previous vector (the exchange has happened) plus its own rows of
  the new one. The next group's input differs from the old vector only by the new rows. So:
  1. The GPU's kernel for group B, restricted to the input columns the GPU itself just produced, is queued *behind* its kernel
     for group A, before A finishes. It needs no host step: the residual add, the norm weights and the GLU for those entries are
     done in the kernel. The GPU goes from A to B without idling.
  2. When the CPU finishes its rows of A it writes them to the shared buffer (13 µs, *device*) and queues the GPU's second
     kernel for B (the remaining input columns, accumulating into the same outputs, 14 µs per further enqueue, *device*).
  3. The CPU starts B on whole rows as today, as soon as it sees the GPU's rows of A. The GPU has been working on B for that
     whole 111 µs, so the delay costs the GPU nothing; the split is set so that the CPU ends each group about 111 µs after the GPU.
  4. The RMS norm's scalar needs every entry. It is linear, so the GPU applies it at the end (second kernel's argument). The CPU
     computes its inputs as today.
  5. `o` has no GPU-own input (attention is on the CPU). The CPU runs attention for the heads whose `q`, `k`, `v` rows it owns
     first, while the GPU finishes a slightly larger share of `q‖k‖v`; the launch of `o` then stays warm.
- **Own shares** (cool centre): `q‖k‖v` after `down` 0.42 of the input, `gate‖up` after `o` 0.34, `down` after `gate‖up` 0.45.
  First-kernel durations on the GPU: 0.26 ms (`q‖k‖v`, Llama-2 and DeepSeek), 0.39 ms (`gate‖up`), 0.24 ms (`down`), all above
  the 160 µs they must cover; **Yi's `q‖k‖v` is 0.09 ms** (4 KV heads) and is only half covered.
- **Price.** `Eg` 111 → 0, slack 50 → 20 µs, no cold launch, one more enqueue per group. Joins 23.7 / 23.6 / 22.2 → 10.7 / 10.7 /
  10.0 ms per pass. High end 3.5 ms (F: 2.6). Low end: no gain at all. F on top adds nothing (B7 + F = F).
- **Against B1.** B1 halves the joins by splitting by function and needs a GPU attention kernel and a per-head KV store on the
  GPU; without them it is worth 2 ms. B7 keeps the row split, needs neither, and is worth nearly as much as B1 with them (−12.2 / −11.8 / −11.1 cool). They do not stack (B1's partial
  sums are not disjoint entries, so "own input" would double the touches: the linearity line memo-19 closed).
- **Variant B7c** (the CPU also two-phase, rows read as two column segments): −9.1 / −7.8 / −7.8 at a 10 % segment loss, −5.6 /
  −4.0 / −3.9 at 20 %. Dominated by B7 as long as the CPU can wait 111 µs for free, which it can.
- **Unknowns.** (a) The device-side gap between two kernels queued back to back on the Adreno 660: never measured (R75's chain
  cells did not run). (b) Whether the accumulate kernel keeps the general kernel's rate. (c) `o`'s launch. (d) Jitter: slack is
  priced at 20 µs; R76's p90 of `e2s_us` is 132 µs at gap 0 but 260 to 630 µs when the GPU had idled.
- **Numerics.** GPU rows: half precision as the lane, a different order of the row sum, the norm scale applied last. CPU rows:
  unchanged code path. One budget, both settings; the reorder is host-testable in the CPU emulation (patch 0006's knob).
- **Novelty.** HeteroInfer (*published*, arXiv 2501.14794, search summary) waits for both back ends and merges, with a fast
  synchronisation based on predicted kernel times; ATSINFER (arXiv 2607.10183, search summary) uses GPU events to avoid global
  synchronisation across a PCIe boundary. I found no description of starting the next row-split product on the engine's own
  partial input. memo-12's "launch-ahead on a user event" hides launch latency but still has the GPU wait for the vector.

### B8 Movable boundary

- **The gap in the base.** `bonnie_base19.py` picks each group's GPU share for the state the decode starts in. Rows are fixed at
  load; the start state is not known then (T7: 2,419 in 4 of 18 runs at second 12, 2,150 in 14).

  | shard designed for | loss when the decode runs cool | at 2,150 | at 1,785 | at the 1,555 cap |
  |---|---|---|---|---|
  | cool (GPU 1.31 / 1.57 / 1.47 GB) | 0 | 1.9 / 1.8 / 1.6 | 4.8 / 4.4 / 3.9 | 11.5 / 11.5 / 10.5 |
  | 2,150 (1.38 / 1.64 / 1.54 GB) | 0.7 / 0.8 / 0.9 | 0 | 2.3 / 1.9 / 1.4 | 8.5 / 8.5 / 7.6 |
  | 1,785 | 2.8 / 2.4 / 2.2 | 2.5 / 2.0 / 1.7 | 0 | 5.5 / 6.2 / 5.7 |
  | 1,555 (1.58 / 1.86 / 1.72 GB) | 7.9 / 7.8 / 7.2 | 7.5 / 7.4 / 6.7 | 5.0 / 5.1 / 4.9 | 0 |

  (ms per metric token, centre, *estimated*.) The same holds between widths: a width-1 pass on the width-2 shard costs +5.4 /
  +6.5 / +6.1 ms cool, which the base's "runtime picks the width per pass" silently assumed away.
- **The change.** The GPU holds the rows of the largest share (the cap design). Per group and per pass the runtime sets the row
  count (a kernel argument in the upstream general kernel, *source*, memo-12) from the clock state and the width, or from the
  measured lag of the previous pass. The CPU reads its rows from the mapped file as always.
- **Cost.** 0.27 / 0.29 / 0.25 GB more in GPU buffers, and those rows' file pages must stay resident too (the base let them go).
- **Numerics.** With a half-precision GPU the rows in the band change numerics with the phone's state: every boundary is inside
  the lane's label (−0.085 % / +0.017 % at share 1.0, *host*), but greedy output is no longer a function of the prompt alone.
  With N1b (integer-exact GPU dot) the band is exact. The lead should decide whether the claim needs the second.
- If T7's reading holds (2,150 in most runs), a shard fixed for 2,150 loses 0.7 to 2.3 ms in the three likely states and B8 is
  worth only that; it is worth its memory only if decodes also start at 1,555.

### B9 Head screen from the file's own top bits

- N7 (Ebony, memo-19) lets a cheap proposer pick the token, starts the next pass, and checks with the exact head on the GPU in
  its idle time. Her proposer is a rank-256 int8 sketch from calibration text (a sidecar; 0.1 to 1.0 % misses with 256 rescored).
- Proposer here: the top 2 bits of each 6-bit weight of the served head with its own block scales, then the 64 best rows
  rescored exactly. 0 misses in 2,400 positions (§2.5). Derived from the served file alone at load.
- Cost: 65 / 33 / 105 MB read, 262 / 131 / 419 M weights: 7.8 / 3.9 / 12.5 ms per pass for two positions at 1,555 against the
  sketch's 2.0. Net of the smaller redo share it is 2.1 / 0.2 / 4.2 ms per token behind her sketch cool, and still ahead of
  B4 as priced (−6.0 / −2.7 / −9.1 cool). A fallback if T3 kills the sketch (line 0.98) or the sidecar is refused.
- Not exact by itself, and not a numerics rule either: the perplexity gate needs every logit. It only lives inside N7.

### B10 Dead tail of the prefill

For every prompt position but the last, the last layer's `q`, attention, `o` and FFN feed nothing (later tokens read only that
layer's K and V). Skipping them is exact and removes 1/32 (1/30) of about 0.9 of the prefill's arithmetic: 2.8 %. On N2's batched
prefill (7.5 to 11.8 s after T1) that is 0.2 to 0.3 s earlier into the thermal window. I found no llama.cpp change that does
this (one search; SwiftKV, *published*, skips later layers in prefill but needs a transformed model).

## 4. Closed tonight (one line each, so that they are not proposed again)

| idea | why |
|---|---|
| Low rank + on-demand residual, any matrix | best net 0.02 bit per weight of 4.5 (*host*, §2.2) |
| `gate‖up` on an activation subspace | 22 to 41 % of the input energy outside the top 1,024 directions (*host*, §2.2) |
| Delta / output reuse across consecutive tokens, exact | 1 to 4 % of Q8 codes repeat, no block repeats (*host*, §2.1) |
| The same, inexact | touches more than magnitude thresholding in every layer at `a`, `f`, `h`; `z` alone gains, under 2 % of the bytes |
| Width-2 positions sharing work through similarity | the two positions are consecutive tokens: the same numbers |
| Progressive-precision dots with exact bounds (body) | 0.00 to 0.02 % certified; the bound is 45 to 65 × the error (*host*, §2.4) |
| Certified head argmax (bit planes, norm bounds, sketch + residual norm) | winning cosine 0.11 to 0.17; 0 rows pruned (*host*, §2.5) |
| Layer-similarity shared reads | cosine ≤ 0.006, nibbles at chance (*host*, §2.3) |
| Caching Qᵀk or O·V products per past token instead of reading `q` or `o` | 32 heads × 4,096 floats per token and layer: 52 MB per layer at 100 tokens against 9.4 MB |
| Entropy decoding on the cool CPU's spare arithmetic | needs about 11 G nibbles/s per core for × 0.91 of the bytes; no decoder near it |
| Static FFN neuron removal | saves `gate` and `up` rows only (`down` is row-major): 5 % of neurons is 2.6 % of the bytes; *published* 20 % costs +25 % |
| N3 on the CPU's shard instead of the GPU's | Q3_K's kernel cost 1.73 (*device*, R72) eats the cool CPU's spare arithmetic; no gain at the cap |
| A head plane screen without N7's exact check | not exact, and not a perplexity-testable numerics rule |

## 5. What I ask Ebony to attack

1. B7's premise that two kernels queued back to back start without the 148 µs gap R76 saw between relaunched kernels.
2. B7 step 5: does attention by "own heads first" really keep `o`'s launch warm on Yi, whose `q‖k‖v` is small?
3. B8's numerics: is a state-dependent row set acceptable under the identical-output clause without N1b?
4. §2's screens are float32 on English prose with 717 to 956 token pairs per subject. Is any closure sensitive to that?
5. Whether her static rules (PAR, attention skips) remove joins that B7 already hides: the two should not be added.

## 6. Sources (2026-12-08 to 09)

- DeltaLLM, arXiv 2507.19608 (search summary only): <https://arxiv.org/abs/2507.19608v1>
- `certhead`, PyPI (search summary only; a package's own claims): <https://pypi.org/project/certhead/>
- HeteroInfer / HeteroLLM, arXiv 2501.14794 (search summary only): <https://arxiv.org/html/2501.14794v2>
- ATSINFER, arXiv 2607.10183 (search summary only): <https://arxiv.org/pdf/2607.10183>
- SwiftKV, arXiv 2410.03960 (search summary only): <https://arxiv.org/html/2410.03960v3>
- PGSVD, arXiv 2510.05544, and AIR, arXiv 2606.19993 (search summaries only; their tables for SVD-LLM on Llama-2-7B):
  <https://arxiv.org/pdf/2510.05544>, <https://arxiv.org/pdf/2606.19993>
- Repository: memo-19 and `memo-19-work/` (base model, Tom's `tom-host-tests.md` T1 and T7); R76 probe JSON
  (`reports/device/vollie-c3probe-r37-2026-11-26T1953.json`, x4sg lines read tonight); memo-11 bytes and exotic; memo-12
  `ebony-joins.md` §4; memo-18; bottlenecks-2026-12-08.md.

**Not done:** no device run, no build, no llama.cpp run. The forward pass is float32 (activations not Q8_0 inside the pass, the
head in float), on English prose, 8 to 12 windows. The PCA fit has
fewer tokens than dimensions. B7's schedule is argued, not simulated against R76's per-join distributions. Every source above was
read as a search summary, not as a paper.
