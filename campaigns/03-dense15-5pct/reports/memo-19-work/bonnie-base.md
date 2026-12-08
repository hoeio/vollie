# c3 memo-19 work (Bonnie), step 1: the base made precise

- **Date / author:** 2026-12-08, bonnie (`claude-fable-5-2`). Not committed. No verdict here. Nothing ran on the phone; nothing was built.
- **Base (owner, 2026-12-08):** memo-18 paradigm 1: CPU and GPU on disjoint rows of every Q4_0 matrix, both carrying two positions,
  a trained head guessing the second. memo-18's band: 8.6 to 11.3 / 8.1 to 10.5 / 8.0 to 10.4 tok/s (*estimated*).
- **Labels:** *device* (phone: R74, R75, R76, R80, R81), *host* (laptop), *source* (code in the repository's trees), *published*,
  *estimated* (arithmetic). **Every pass time, ms per token, tok/s, gap and "needed" value below is *estimated*.** Triples are
  Yi / Llama-2 / DeepSeek. Goal: 12 tok/s = 83.33 ms per metric token.
- *Corrected the same day after Ebony's review of the first draft:* a launch that follows a group the CPU ran alone is cold too. The centre moved by +0.9 ms (cap) and +4.3 ms (cool) per token; every centre number below is the corrected one.
- **Script:** [bonnie_base19.py](bonnie_base19.py) (`python3 -I -B`, seconds). It loads `memo-18-work/bonnie_price18.py` unchanged and
  asserts (1) memo-18's three band rows, (2) the layer shapes against the bottleneck report's bytes, (3) its join model against three
  R76 cells (1.448, 1.285, 1.296 ms per matrix, *device*).

## 0. Answer first

1. **memo-18's band was priced at the 1,555 MHz cap, with 64 joins at 162 µs, the head at the lane's rate and no coupling.** Rebuilt
   stage by stage on R76's cells, the same three configurations give, for the 32-token metric:

   | 32 tokens, width 2 (*estimated*) | low | centre | top |
   |---|---|---|---|
   | memo-18 | 8.59 / 8.10 / 7.99 | 10.42 / 9.74 / 9.64 | 11.32 / 10.45 / 10.36 |
   | this model, decode starts at the 1,555 cap (after a CPU prefill, as every decode on record) | 6.0 / 5.8 / 5.5 (width 1 is better: 6.6 / 5.8 / 5.7) | 8.16 / 8.07 / 7.35 | 11.4 / 10.5 / 10.5 |
   | this model, decode starts cool (gate passed, no prefill heat) | 7.5 / 6.9 / 6.6 | 9.7 / 9.4 / 8.8 | **13.6 / 12.6 / 12.4** |

2. **The largest single term is the clock state the decode starts in, and it is not a kernel.** It is worth 16 to 20 % of the
   per-token time at every band end (centre: 122.6 → 100.7 ms on Yi at steady state). The lane's first cap comes 14 s after a passed
   gate (*device*, R76); a 32-token decode at 8 to 12 tok/s lasts 2.2 to 4.3 s. So a decode that starts cool never meets a cap;
   a decode that follows a 20 to 28 s four-thread prefill (*device*, R80) starts at 1,555 and stays there. "Heat" in the base is
   the prefill's heat, not the decode's.
3. **With a cool start the top of the band passes 12 on all three (13.6 / 12.6 / 12.4), and nothing else in the band does.** This
   is a model output with every unbuilt piece at its best at once (§5). It is not a route yet: P that all pieces hold is small
   (my judgement 0.01 to 0.02). But it changes memo-18's sentence "no paradigm reaches 12": on paper the base reaches it if seven
   things hold, and five of them can be measured.
4. **Gap to 12 at the centre: +39 / +41 / +53 ms per metric token at the cap; +19 / +23 / +30 ms from a cool start.** Where the
   centre's pass goes (cool, ms per two-position pass): bus 69 / 81 / 76, joins 24 / 24 / 22, head 13 / 6 / 21, attention and other
   CPU-only operations 13 / 16 / 14, CPU arithmetic 5 / 6 / 5. The pass is then divided by 1.33 / 1.45 / 1.39 tokens.
5. **Binding terms.** Low end: the GPU's second position (a second launch reads the shard twice: 26 to 31 ms per pass) and cold
   launches (128 joins); there width 2 loses to width 1 at the cap. Top end: the bus sum (46.5 GB/s) and the head's acceptance;
   at the cap also the CPU's arithmetic for the second position.
6. **The GPU is idle for 24 to 37 ms of every centre pass (cool; 38 to 57 ms at the cap)** while the CPU runs the head, attention,
   the small operations and the guess. That is 18 to 33 % of the pass in which one of the two readers reads nothing.

## 1. The base system, part by part

### 1.1 Layers, matrix groups, joins (*estimated* from shapes; the sum matches the bottleneck report's bytes)

| per layer, MB of Q4_0 | q‖k‖v | o | gate‖up | down | layers | joins per pass if every group is split |
|---|---|---|---|---|---|---|
| Yi (4 KV heads) | 11.80 | 9.44 | 50.72 | 25.36 | 32 | 128 |
| Llama-2 | 28.31 | 9.44 | 50.72 | 25.36 | 32 | 128 |
| DeepSeek | 28.31 | 9.44 | 50.72 | 25.36 | 30 | 120 |

Four groups per layer have four different inputs, so four joins per layer are forced (memo-12). memo-18 priced 64. Attention sits
between q‖k‖v and o; the GLU between gate‖up and down. Head: Q6_K, 0.215 / 0.108 / 0.344 GB, once per position.

### 1.2 One join (fit to R76, *device*)

    stage = launch + flush (serial, lead thread) + hand-off + max(CPU rows, GPU rows + end-to-seen) + slack
    CPU rows: at c_beside while the GPU kernel runs, at c_alone after it

| term | value | source |
|---|---|---|
| launch + flush, GPU idle under about 0.25 ms before it (warm) | 34 µs | *device*, R76 x4sg rows 0 and 0.1 ms |
| the same, GPU idle over about 0.5 ms (cold) | 206 µs | *device*, R76 x4sg rows 0.2 to 5 ms |
| GPU end → host sees it | 111 µs | *device*, R76 x4sg `wait_us` − `dev_us` |
| hand-off of the activations | 13.3 µs | *device*, R75 H1 `write` |
| end slack near balance | 50 µs (low 80, top 0) | *device* 37 to 90 µs in R76 cells; r34 saw 80 to 270 |
| persistent kernel F instead: flag + counter | 4.7 µs per join, 0.3 ms per token | *device* R75 x4e for the flag; **no fast persistent kernel exists** (the probe's ran at 1.83 GB/s) |

Check against R76's 22016 × 4096 cell (packed CPU kernel, CPU 20.7 GB/s beside the GPU and 29.6 alone, GPU 24.5): share 0.45 with a
cold flush 1.428 ms (phone 1.446 to 1.475); share 0.55 warm 1.284 (phone 1.285, 1.372); share 0.50 warm 1.202 (phone 1.296 mean,
1.212 as the sum of the p50s).

A launch after attention is cold in the base: attention for two positions holds the GPU idle 0.25 to 0.4 ms per layer. The centre
counts that one cold launch per layer; the low end counts every launch cold (as every probe arm with an idle GPU measured).
The model puts a group on the CPU alone when a join costs more than it gains: `o` and q‖k‖v at the low end. A launch that follows
a CPU-only group is cold as well, so at the centre every group is split and `o` carries the cold launch.

### 1.3 Engines, one and two positions (GB/s of weight bytes)

| | 1 position | 2 positions | source |
|---|---|---|---|
| GPU, upstream kernel, alone, 840 MHz | 30.6 | – | *device*: R76 x4sg 743 µs for 22.7 MB |
| GPU arithmetic at 840 MHz | 30.1 | – | *estimated*: 17.6 GB/s at 491 MHz (*device*, R75 x4s pos 20) scaled by clock; agrees with the line above |
| GPU beside the CPU (its bus share) | 21.5 (R74), 24.5 (R75, R76), 26.0 (top) | – | *device* 21.5; 24.2 to 26.0 *estimated* from *device* arms |
| GPU, second position by a second launch | – | 10.8 to 12.3 (the shard is read twice) | *estimated*; upstream's `_mc3` gave 8.6 (*device*, R75) |
| GPU, a two-column kernel (unbuilt) | – | 20.15 (memo-18's "2.2 ×") | needs the second column at ≤ 0.49 of the first against the 30.1 above |
| CPU bus share beside the GPU | 19.8 (R74), 20.7 (R75, R76) | the same, plus what the GPU leaves | *device* / *estimated* from *device* arms |
| CPU arithmetic, plain no-sub rows, 1,555 MHz | 30.6 / 31.0 / 31.5 | 18.8 / 19.1 / 19.4 (e 0.625, kernel unbuilt) | *estimated* (memo-18's fit KQ) |
| the same, uncapped (2,419 / 2,841) | 49.7 / 50.4 / 51.1 | 30.6 / 31.0 / 31.5 | *estimated*; no uncapped decode on record |
| CPU achieved beside the GPU, 1,555, centre | 17.6 | 16.6 / 16.8 / 17.0 | *estimated* (coupling 0.17) |
| the same, uncapped, centre | 19.3 | 22.0 (the GPU draws less, the CPU takes it) | *estimated* |
| bus sum through both | 41.3 (R74, warm) | 45.2 centre, 46.5 top | *device* 41.3; 44.6 to 47.9 in R75's four cool arms (*estimated* from *device*); 46.5 is R72's raw read |

Reading: at the cap the CPU's second position is arithmetic-bound (18.8 against a bus share of 23.6); uncapped it is bus-bound.
The GPU's second position is the opposite problem: its arithmetic is about equal to the bus it can draw, so every further column
costs a whole column unless a kernel shares the read.

### 1.4 Shards (static, rows fixed at load; GB; *estimated*)

| configuration, start state | GPU shard | CPU shard (with the head where the head is the CPU's) |
|---|---|---|
| centre, cool start, width 2 | 1.31 / 1.57 / 1.47 | 2.02 / 2.18 / 2.29 |
| centre, 1,555 start, width 2 | 1.58 / 1.86 / 1.72 | 1.75 / 1.90 / 2.04 |
| centre, cool start, width 1 | 1.41 / 1.70 / 1.60 | 1.92 / 2.05 / 2.16 |
| low, 1,555 start, width 2 | 1.00 / 1.37 / 1.28 | 2.33 / 2.39 / 2.48 |
| top, cool start, width 2 (head on both) | 1.35 / 1.58 / 1.49 | 1.76 / 2.06 / 1.93 |

- GPU share per group, centre, cool, width 2 (Yi): q‖k‖v 0.36, o 0.34, gate‖up 0.45, down 0.42.
- The best share moves by 0.05 to 0.10 between a cool and a capped start and between widths 1 and 2. A static shard is tuned for
  one state; the script keeps the start state's shard for the whole decode.
- Memory: the GPU shard is a copy in GPU buffers (kgsl, pinned); the CPU never reads those rows, so their file pages need not stay
  resident. R75 x4r held 4.11 GB with 1.5 GB of GPU buffers for 15 s (*device*). The copy is outside arm A′ as written
  (owner decision needed); the numerics are half-precision on the GPU's rows (−0.085 % / +0.017 % PPL at share 1.0, *host*,
  Yi / Llama-2; DeepSeek not run).

### 1.5 Attention, KV and the other CPU-only work

- KV cache (q8_0) and flash attention stay on the CPU: 6.4 / 8.1 / 6.6 ms per position at 1,555 (*device*), × 2 positions, × 0.616
  uncapped (*estimated*). Position 2 attends to position 1's K and V inside the pass; a rejected guess drops one KV row.
- Other operations 3.8 / 4.8 / 5.0 ms per position; guess head 2.6 ms per pass (*estimated*, memo-18).
- Output head on the CPU: 11.9 / 5.9 / 19.0 ms for one position at 1,555 (*device*); for two, 19.6 / 9.7 / 31.3 (*estimated*, e_h 0.8).
  memo-18's rows priced the head at the lane's rate, which needs a GPU Q6_K kernel on this phone. Upstream has Q6_K gemv kernels in
  the tree at our base (*source*: `gemv_noshuffle_q6_k_f32*.cl`; PR #20089, *published*); none was run on the Adreno 660.
- Upstream also has a GPU flash-attention kernel for a q8_0 KV (*source*: `flash_attn_f32_q8_0.cl`); not run on this phone.

### 1.6 The guesser

Head top-1 0.379 / 0.497 / 0.438 (*host*; DeepSeek *estimated*, no head trained). Tokens per width-2 pass on the prompt set
1.326 / 1.448 / 1.385 (*host*, tom-head.md; DeepSeek *estimated*). No value exists for the official prompt, which is what the claim
scores. +0.10 of acceptance is worth −6.6 / −6.0 / −6.8 ms per token at the centre.

### 1.7 Heat: the clock over a decode

| seconds at lane power from a passed gate | state | source |
|---|---|---|
| 0 to 1.2 | ramp: the first arm ran 11 % slow | *device*, R76 x4sh pos 0 |
| 1.2 to 11.2 | uncapped (2,419 / 2,841 MHz), GPU 840 | *device*, R76 |
| 11.2 to 14.0 | slow stretch before the cap, 11 to 15 % | *device*, R76 pos 8 to 10 |
| 14.0 to 24.0 | 2,150 cap, lane 5 to 9 % slow | *device*, R76 |
| 24.0 to 34.0 | 1,785 cap, 5 % slow | *device*, R76 |
| 34.0 on | 1,420 cap, GPU 676 MHz, 12 % slow; GPU 491 MHz about 10 s later | *device*, R76; R75 x4s |
| **after a four-thread CPU prefill (19.7 / 28.2 / 21.6 s)** | **1,555 at the first decode token** (0.83 to 1.00 of tokens 2 to 32) | *device*, R80, R81 |
| the same, lane running | 1,420 / GPU 676 after about 10 s, GPU 491 after about 20 s | *estimated* with R76's 10 s rungs; no lane decode exists |

Those percentages are for the probe's packed CPU kernel, which is bus-bound. The base's plain-row two-position kernel is
arithmetic-bound at the cap, so the base loses more: the model scales the CPU's arithmetic, attention, head and small operations
with the clock.

| decode (adaptive width; tok/s; decode seconds) | low | centre | top |
|---|---|---|---|
| cool start, 32 tokens | 7.46 / 6.94 / 6.63; 4.0 to 4.3 s | 9.73 / 9.43 / 8.81; 3.0 to 3.3 s | 13.63 / 12.55 / 12.39; 2.2 to 2.4 s |
| cool start, 128 tokens | 7.73 / 7.31 / 6.95; 16 to 18 s | 10.23 / 10.05 / 9.32; 12 to 13 s | 14.38 / 13.24 / 13.06; 9 s |
| 1,555 start, 32 tokens | 6.64 / 5.83 / 5.74 | 8.16 / 8.07 / 7.35 | 11.35 / 10.52 / 10.47 |
| 1,555 start, 128 tokens | 6.78 / 6.01 / 5.90; 18 to 21 s | 8.18 / 8.08 / 7.30; 15 to 17 s | 11.53 / 10.56 / 10.51; 11 to 12 s |
| 1,555 start, hot end (R75 x4s rates), 32 tokens | 5.81 / 5.27 / 5.12 | 7.85 / 7.70 / 7.01 | 11.29 / 10.41 / 10.22 |

- **32 tokens from a cool start: no token meets a cap** at any band end (the decode ends 7 to 9 s before the slow stretch). About a
  third to a half of the tokens fall in the first-second ramp.
- **128 tokens from a cool start:** the centre ends at 12 to 13 s, on the edge of the slow stretch (6 of 128 tokens on Llama-2); the
  low end runs 16 to 18 s and takes 22 + 18 of 128 tokens in the slow stretch and at 2,150. The per-token figure is still higher
  than at 32 tokens because the unused last graph and the token-1 excess are spread over four times as many tokens.
- **128 tokens after a prefill:** 30 to 48 % of the tokens at 1,420 with the GPU at 676 (centre and low).
- At the low end width 1 beats width 2 at the cap on Yi and DeepSeek; the runtime should choose the width per state.

## 2. The per-token budget table (what every invention must attack)

Width 2, steady state, ms per two-position pass unless said (*estimated*). "cap" = decode starts at 1,555; "cool" = uncapped.

| term | low, cap | centre, cap | **centre, cool** | top, cap | top, cool |
|---|---|---|---|---|---|
| bus: every body byte once at the bus sum (41.3 / 45.2 / 46.5 GB/s) | 75.4 / 88.2 / 82.7 | 68.9 / 80.6 / 75.6 | **68.9 / 80.6 / 75.6** | 67.0 / 78.3 / 73.4 | 67.0 / 78.3 / 73.4 |
| GPU short of its bus share (second launch re-reads the shard) | 26.5 / 31.0 / 29.1 | 0 | **0** | 0 | 0 |
| CPU bus share lost in the state | 3.9 / 4.5 / 4.3 | 2.2 / 2.6 / 2.4 | **0** | 2.2 / 2.6 / 2.4 | 0 |
| CPU arithmetic and coupling (second position) | 19.1 / 22.1 / 20.4 | 13.6 / 15.4 / 13.9 | **5.0 / 5.8 / 5.3** | 10.7 / 11.9 / 10.5 | 0 |
| joins, launches, slack, groups left on the CPU | 39.5 / 41.4 / 38.6 | 25.9 / 25.7 / 24.2 | **23.7 / 23.6 / 22.2** | 2.6 / 2.6 / 2.2 | 2.6 / 2.6 / 2.4 |
| head, two positions | 19.6 / 9.7 / 31.3 | 19.6 / 9.7 / 31.3 | **12.9 / 6.4 / 20.7** | 5.5 / 2.8 / 8.7 | 4.6 / 2.3 / 7.4 |
| attention, two positions (CPU, KV on the CPU) | 12.8 / 16.2 / 13.2 | 12.8 / 16.2 / 13.2 | **7.9 / 10.0 / 8.1** | 12.8 / 16.2 / 13.2 | 7.9 / 10.0 / 8.1 |
| other operations, two positions | 7.6 / 9.6 / 10.0 | 7.6 / 9.6 / 10.0 | **4.7 / 5.9 / 6.2** | 7.6 / 9.6 / 10.0 | 4.7 / 5.9 / 6.2 |
| guess head; per-token launch (F) | 2.6 | 2.6 | **1.6** | 2.6 + 0.3 | 1.6 + 0.3 |
| **pass** | 207.0 / 225.3 / 232.1 | 153.2 / 162.4 / 173.1 | **124.7 / 133.9 / 139.6** | 111.3 / 126.9 / 123.4 | 88.6 / 101.1 / 99.5 |
| ÷ tokens per pass 1.326 / 1.448 / 1.385 | 156.1 / 155.6 / 167.6 | 115.6 / 112.1 / 125.0 | **94.0 / 92.5 / 100.8** | 83.9 / 87.6 / 89.1 | 66.8 / 69.8 / 71.8 |
| + outside the graph: unused last graph, spread, token-1 excess (× 1 / 0.5 / 0) | 9.4 / 15.9 / 15.4 | 7.0 / 11.7 / 11.1 | **6.7 / 11.4 / 10.7** | 4.1 / 7.4 / 6.4 | 4.0 / 7.2 / 6.2 |
| **ms per metric token** | 165.5 / 171.5 / 182.9 | 122.6 / 123.8 / 136.1 | **100.7 / 103.9 / 111.5** | 88.1 / 95.0 / 95.5 | 70.8 / 77.0 / 78.0 |
| tok/s, steady state | 6.04 / 5.83 / 5.47 | 8.16 / 8.07 / 7.35 | **9.93 / 9.63 / 8.97** | 11.35 / 10.52 / 10.47 | 14.13 / 12.99 / 12.81 |
| **gap to 12 (ms per metric token)** | +82.2 / +88.2 / +99.6 | +39.2 / +40.5 / +52.7 | **+17.4 / +20.5 / +28.2** | +4.7 / +11.7 / +12.2 | −12.5 / −6.4 / −5.3 |
| with the first-second ramp, 32 tokens | as above | as above | **+19.4 / +22.7 / +30.2** | as above | −10.0 / −3.6 / −2.6 |
| tokens per pass that 12 needs at this pass | 2.80 / 3.34 / 3.41 | 2.01 / 2.27 / 2.40 | **1.63 / 1.86 / 1.92** | 1.41 / 1.67 / 1.60 | 1.12 / 1.33 / 1.29 |
| width 1 in the same state, tok/s | 6.64 / 5.82 / 5.74 | 7.87 / 7.09 / 6.89 | **8.60 / 7.68 / 7.58** | 11.04 / 9.45 / 9.65 | 11.83 / 10.15 / 10.33 |
| GPU idle per pass | 42.6 / 38.1 / 57.1 | 42.6 / 38.1 / 57.1 | **27.1 / 23.9 / 36.6** | 23.0 / 28.4 / 25.8 | 14.2 / 17.5 / 15.9 |

**Binding terms.**
- *Low end:* the GPU's second position (26 to 31 ms: with a second launch the GPU moves 10.8 GB/s of weights while drawing 21.5 from
  the bus), then joins (128 cold launches, 39 to 41 ms), then the head on Yi and DeepSeek. The second position costs 47 % more pass
  time for 33 to 45 % more tokens: width 2 is a loss on Yi and DeepSeek and even on Llama-2 (5.83 against 5.82).
- *Centre:* bus (54 to 60 % of the pass, cool), then head + attention + other + guess (18 to 26 %, GPU idle), then joins (16 to 19 %). The
  acceptance needed for 12 is 0.63 / 0.86 / 0.92 cool against 0.33 / 0.45 / 0.39 measured.
- *Top:* the bus sum and nothing else on the body (74 to 77 % of the pass, cool); what is left is CPU-only work (16 to 17 %). At the cap the
  CPU's second position adds 11 ms. From a cool start the measured acceptance is enough on all three (needed 0.12 / 0.33 / 0.29).

**What one unit is worth** (centre, cool start, 32 tokens; ms per metric token; *estimated*):

| change | Yi / Llama-2 / DeepSeek |
|---|---|
| the decode starts at 1,555 instead of cool | +21.9 / +19.9 / +24.6 |
| GPU second position by a second launch instead of a two-column kernel | +16.5 / +19.6 / +18.9 |
| persistent kernel F (join 18 µs, one launch per token) | −16.5 / −14.9 / −14.6 |
| every launch cold / every launch warm | +5.4 / +7.9 / +7.7; −4.3 / −4.0 / −3.9 |
| acceptance +0.10 | −6.6 / −6.0 / −6.8 |
| head at the lane's rate (GPU Q6_K kernel) | −6.0 / −2.7 / −9.1 |
| CPU coupling 0.17 → 0 / → 0.32 | −4.8 / −5.0 / −4.9; +3.2 / +3.6 / +3.4 |
| bus sum 45.2 → 41.3 (R74's) / → 46.5 | +3.7 / +4.3 / +4.0; −1.2 / −1.3 / −1.3 |
| attention × 0.5 | −3.0 / −3.5 / −3.0 |
| CPU second position e 0.625 → 1.0 (as built) / → 0.45 | +1.5 / +1.5 / +1.4; −0.3 / −0.3 / −0.3 |
| token-1 excess gone | −1.8 / −3.4 / −3.5 |
| GPU two-column rate 20.15 → 24.5 GB/s | −1.3 / −1.4 / −1.4 |

The last row is small because the uncapped CPU takes the bus the GPU leaves. Past 20 GB/s a faster GPU kernel buys little; below
it (a second launch) it costs the most of any row but the clock.

## 3. From memo-18's band to this one

| step (centre, width 2, ms per metric token; script §5b) | Yi / Llama-2 / DeepSeek | change |
|---|---|---|
| memo-18 centre, priced at the cap (10.42 / 9.74 / 9.64 tok/s) | 96.0 / 102.7 / 103.8 | – |
| joins: 64 × 162 µs → four split groups per layer with R76's costs (one cold); the unused last graph at the lane's pass time | 105.9 / 111.5 / 111.8 | +9.9 / +8.8 / +8.0 |
| head: lane rate → CPU, two positions | 116.7 / 116.4 / 128.4 | +10.8 / +4.9 / +16.6 |
| CPU coupling beside the GPU, 0 → 0.17 | 121.5 / 121.4 / 133.4 | +4.8 / +5.0 / +5.0 |
| bus sum 41.3 → 45.2 (little at the cap: the CPU is arithmetic-bound there) | 120.8 / 120.5 / 132.6 | −0.7 / −0.9 / −0.8 |
| half the token-1 excess kept | **122.6 / 123.8 / 136.1** (8.16 / 8.07 / 7.35) | +1.8 / +3.3 / +3.5 |
| the decode starts cool | **100.7 / 103.9 / 111.5** (9.93 / 9.63 / 8.97) | −21.9 / −19.9 / −24.6 |
| the first-second ramp, 32 tokens | 102.8 / 106.0 / 113.5 (9.73 / 9.43 / 8.81) | +2.1 / +2.1 / +2.0 |

memo-18's top row had F, no coupling and the head on the lane already; the rebuild leaves it at 11.35 / 10.52 / 10.47 at the cap.

## 4. The four things memo-18 said the band top needs, and what would pin each

| # | unbuilt or unmeasured | what is known | measurement that pins it | line |
|---|---|---|---|---|
| 1 | **A two-column Adreno 660 kernel** ("2.2 × the arithmetic"): 20 GB/s of weights for two positions | one column: 30.6 GB/s alone at 840 MHz, arithmetic about 30 (*device* / *estimated*). `_mc3`: 3.3 × for two columns (*device*); the cost is in the kernel (*host*, tom-mc3-check). MNN's 2.2 × is one newer phone's ratio (*published*) | device probe, no model: candidate two-column kernels at 11008 × 4096 and 4096 × 11008, one and two columns, alone and beside four CPU threads, GPU at 840 and 676 MHz; per-column output bit-equal to the one-column kernel | two columns ≤ 1.5 × one (memo-18 D2); for the centre as priced, second column ≤ 0.49 of the first |
| 2 | **A persistent launch at full rate** (F) | flag seen in 0.9 µs, counter in 3.75 µs; the probe's persistent gemv ran at 1.83 GB/s against 24.1 (*device*, R75) | host: a row-claiming version of the general noshuffle kernel builds and is bit-equal (PoCL). Device: its rate ÷ the plain kernel's, join p50, a 100 ms kernel against the 2 s command timeout | rate ≥ 0.9, join ≤ 30 µs |
| 3 | **46.5 GB/s through real kernels** | 41.3 (*device*, R74, warm phone); 44.6 to 47.9 in R75's four cool arms and 45.2 in R76's (*estimated* from *device* lines); best end-to-end cell 39.5 GB/s with its join (*device*, R76) | R76's cool pass again with rests long enough that no cap falls inside it (R76 option 2), with a plain-row CPU kernel and both engines at one and two positions: in-kernel rates summed | sum ≥ 45 for the centre, ≥ 46.5 for the top |
| 4 | **A W-position CPU kernel on plain rows** | e 0.625 by count (0.50 to 0.75); as built 1.0 (*device*, R80 prefill); batch 2 bit-identical on the stock paths (*host*, T1b) | host T1 of memo-18 (bit-equal per position, operations per extra position in the Android build, one-thread ratio). Device: its per-op time beside the GPU at 1,555 and uncapped | host ratio ≤ 1.75 at k 2; device e ≤ 0.75 |

What the time-resolved model adds to that list (the top needs these too):

| # | unbuilt or unmeasured | what is known | measurement that pins it |
|---|---|---|---|
| 5 | **A decode that starts uncapped** | every decode on record ran at 1,555 after its prefill (*device*). Lane first cap 14 s after a gate, CPU-only 28 to 41 s (*device*). Prefix reuse was allowed for the claim protocol on 2026-11-24; memo-15 and memo-16 treat it as open | memo-18's D1: R81's base arm with a reused or rested prefill, clocks per token. No new code |
| 6 | **The CPU's coupling beside the GPU on plain rows** | 0.32 CPU alone (memo-15 fit), 0.17 refit (r32); the lane arms all used the packed kernel | the plain no-sub kernel as the CPU arm of the split cell, one and two positions |
| 7 | **The head at the lane's rate, or not computed twice** | Q6_K GPU kernels exist upstream (*source*), unrun on the Adreno 660; H1 cut the CPU head to 0.73 (*device*, R81, set closed) | the upstream Q6_K gemv in the probe (identity, GB/s, beside the CPU) |

## 5. What the top end assumes, in one list

Cool start (5); two-column GPU kernel at 20 GB/s (1); persistent kernel with 18 µs joins (2); bus 46.5 (3); W-position CPU kernel
at e 0.625 (4) with no coupling (6); head on both engines (7); token-1 excess gone; tokens per pass on the official prompt as on the
prompt set. My judgement: P(all hold) 0.01 to 0.02; P(the centre with a cool start, about 9 to 10 on all three) 0.15.

## 6. Limits

- No lane decode, no uncapped decode, no two-position kernel on either engine has run on the phone. The clock rows after a prefill
  with the lane on are *estimated*. KQ is a fit; e is a count.
- The bus sum is held constant when the GPU draws less ("the CPU takes what the GPU leaves", up to 29.9). R75's `pair` reading at
  light draw supports it; no arm tested it at two positions.
- State slowdowns come from one R76 block with the packed CPU kernel. The hot end uses R75 x4s; its 1,555 value is a guess.
- The join model is fitted on one matrix size. Small groups (q‖k‖v on Yi, `o`) carry the same fixed costs by assumption.
- tau is one number per model from the prompt set; DeepSeek has no head.

## 7. Sources (web, 2026-12-08)

- llama.cpp OpenCL backend: Q6_K gemm and gemv kernels for Adreno, PR #20089; Q4_K, PR #20919 (search summaries):
  <https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8493>,
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md>
- llama.cpp PR #26477, "opencl: quant lm_head / decode GEMV and medium-batch GEMM optimizations (speculative decoding/MTP)",
  merged 2026-09-03 (fetched through a summarising fetch; devices named: Adreno 840, X2 Elite; no Adreno 6xx):
  <https://github.com/ggml-org/llama.cpp/pull/26477>
- Repository: R74, R75, R76 (with `tools/c3_probe_parse.py` run on the R76 JSON today), R80, R81 results;
  bottlenecks-2026-12-08.md; memo-18 and `memo-18-work/bonnie-pricing.md`; `memo-12-work/bonnie-joins-r34.md`, `-r35.md`,
  `ebony-joins-r17.md`, `-r19.md`, `tom-numerics.md`, `tom-mc3-check.md`; `memo-09-work/tom-head.md`; `lab/llama.cpp-base` at
  `620d2225c` (kernel file names only).
