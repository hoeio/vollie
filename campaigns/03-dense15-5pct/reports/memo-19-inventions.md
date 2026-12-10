# Memo 19: inventions on top of the whole-SoC lane with width-2 lookahead (joint round 19)

- **Date / authors:** 2026-12-08. Written by bonnie (`claude-fable-5-2`) from `memo-19-work/bonnie-base.md` (the base model) and
  `memo-19-work/ebony-inventions.md` (ebony, `claude-fable-5-2`, the inventor). Ebony reviewed the base model's first draft and re-ran her prices on the
  corrected base (her § review; one correction taken, §2). Bonnie priced and reviewed her inventions here (§4). **Ebony has not read this memo.**
  Not committed. No verdict here; the lead decides.
- **Owner, 2026-12-08:** the whole SoC (CPU and GPU) and two-token verification are the base (memo-18 paradigm 1); entirely new
  methods are to be invented on top of it. Goal 12 tok/s on each of Yi / Llama-2 / DeepSeek (83.33 ms per metric token).
- **Labels:** *device*, *host*, *source* (code in the repository's trees), *published*, *estimated*. **Every tok/s, every ms, every
  band and every probability in this memo is *estimated* or judgement. Nothing ran on the phone; nothing was built.** Triples are
  Yi / Llama-2 / DeepSeek.
- **Scripts** (`memo-19-work/`, `python3 -I -B`): `bonnie_base19.py` (base; asserts memo-18's band and three R76 cells),
  `bonnie_inv19.py` (every invention as a change to the base; the tables below), `ebony_inv19.py` (her own prices).

## 1. Answer

1. **The base, made precise, is lower than memo-18's band at the cap and higher from a cool start.** memo-18 priced it at the
   1,555 MHz cap with 64 joins of 162 µs, the head at the lane's rate and no coupling. Rebuilt on R76's cells (*device*) the
   centre is **8.16 / 8.07 / 7.35 tok/s when the decode starts at the cap and 9.73 / 9.43 / 8.81 when it starts cool**; the band
   is 6.0 to 11.4 / 5.8 to 10.5 / 5.5 to 10.5 at the cap and 7.5 to 13.6 / 6.9 to 12.6 / 6.6 to 12.4 cool (§2).
2. **The largest term of the base is the clock state the decode starts in (−22 / −20 / −25 ms per token), and both researchers
   found it separately.** A 32-token decode lasts 2 to 4 s; the lane's first cap came 14 s after a gate (*device*, R76). The
   heat in the base is the prefill's.
3. **Seven inventions and re-prices survive (§3).** In order of value × probability: one thermal window (N2), a shared-unpack
   two-column Adreno kernel (N1), a split by function instead of by rows (B1), the head off the critical path (N7, B4, B2 + B3),
   a draft layer before the pass (B6), a 3.5-bit GPU shard (N3), the serial phase once per pass (N4). Gated width (N5 + N8) is
   insurance for a capped decode only.
4. **Stacked on the centre, on paper:**

   | stack (32 tokens, *estimated*) | decode starts cool | 2,150 at the first token | at the 1,555 cap |
   |---|---|---|---|
   | centre base | 9.73 / 9.43 / 8.81 | 9.45 / 9.20 / 8.51 | 8.16 / 8.07 / 7.35 |
   | S1 = + B1 + B4 + N4: output identical, the lane's numerics only | **11.97 / 11.07 / 10.88** | 11.83 / 10.95 / 10.76 | 10.61 / 9.86 / 9.71 |
   | S2 = S1 + N3 (spends budget) | 12.58 / 11.63 / 11.46 | 12.34 / 11.43 / 11.31 | 10.69 / 9.94 / 9.80 |
   | S3 = S2 + persistent kernel F | **13.60 / 12.40 / 12.19** | 13.37 / 12.26 / 12.07 | 11.52 / 10.61 / 10.40 |
   | S1 without a two-column GPU kernel | 9.98 / 8.88 / 8.77 | 9.91 / 8.68 / 8.70 | 9.63 / 8.32 / 8.45 |

5. **So a paper route to 12 on all three now exists (S3, cool or at 2,150), and it needs nine unbuilt things at once.** This
   replaces memo-18's "no paradigm reaches 12". It is a ceiling, not a forecast. Judgement: P(12 on all three in a claim round)
   **0.01 (0.005 to 0.02)**, Ebony 0.01 to 0.02; P(at least 10 on all three) about 0.10 (Ebony 0.12). memo-18 had under 0.002.
6. **Nothing here is certain on host evidence, which is the owner's condition for a device round.** The test list (§7) has nine
   host items; the try list (§8) has five device cells, four of them in one probe kit without a model. Two cells decide the most:
   the cost of a second column on the Adreno 660, and the clock state 10 to 13 s after a load starts.

## 2. The base budget table

Full text and sources: [bonnie-base.md](memo-19-work/bonnie-base.md). Width 2, steady state, ms per two-position pass
(*estimated*; inputs *device* R74 to R81 and *host* for the head).

| term | low, cap | centre, cap | **centre, cool** | top, cap | top, cool |
|---|---|---|---|---|---|
| bus: every body byte once at the bus sum (41.3 / 45.2 / 46.5 GB/s) | 75.4 / 88.2 / 82.7 | 68.9 / 80.6 / 75.6 | **68.9 / 80.6 / 75.6** | 67.0 / 78.3 / 73.4 | 67.0 / 78.3 / 73.4 |
| GPU short of its bus share (a second launch re-reads its shard) | 26.5 / 31.0 / 29.1 | 0 | **0** | 0 | 0 |
| CPU bus share lost in the state | 3.9 / 4.5 / 4.3 | 2.2 / 2.6 / 2.4 | **0** | 2.2 / 2.6 / 2.4 | 0 |
| CPU arithmetic and coupling (second position) | 19.1 / 22.1 / 20.4 | 13.6 / 15.4 / 13.9 | **5.0 / 5.8 / 5.3** | 10.7 / 11.9 / 10.5 | 0 |
| joins, launches, slack | 39.5 / 41.4 / 38.6 | 25.9 / 25.7 / 24.2 | **23.7 / 23.6 / 22.2** | 2.6 / 2.6 / 2.2 | 2.6 / 2.6 / 2.4 |
| head, two positions | 19.6 / 9.7 / 31.3 | 19.6 / 9.7 / 31.3 | **12.9 / 6.4 / 20.7** | 5.5 / 2.8 / 8.7 | 4.6 / 2.3 / 7.4 |
| attention, two positions (CPU; KV on the CPU) | 12.8 / 16.2 / 13.2 | 12.8 / 16.2 / 13.2 | **7.9 / 10.0 / 8.1** | 12.8 / 16.2 / 13.2 | 7.9 / 10.0 / 8.1 |
| other operations, two positions | 7.6 / 9.6 / 10.0 | 7.6 / 9.6 / 10.0 | **4.7 / 5.9 / 6.2** | 7.6 / 9.6 / 10.0 | 4.7 / 5.9 / 6.2 |
| guess head; per-token launch (F) | 2.6 | 2.6 | **1.6** | 2.9 | 1.9 |
| **pass** | 207.0 / 225.3 / 232.1 | 153.2 / 162.4 / 173.1 | **124.7 / 133.9 / 139.6** | 111.3 / 126.9 / 123.4 | 88.6 / 101.1 / 99.5 |
| ÷ tokens per pass 1.326 / 1.448 / 1.385 (*host*; DeepSeek *estimated*) | 156.1 / 155.6 / 167.6 | 115.6 / 112.1 / 125.0 | **94.0 / 92.5 / 100.8** | 83.9 / 87.6 / 89.1 | 66.8 / 69.8 / 71.8 |
| + outside the graph (unused last graph, spread, token-1 excess × 1 / 0.5 / 0) | 9.4 / 15.9 / 15.4 | 7.0 / 11.7 / 11.1 | **6.7 / 11.4 / 10.7** | 4.1 / 7.4 / 6.4 | 4.0 / 7.2 / 6.2 |
| **ms per metric token** | 165.5 / 171.5 / 182.9 | 122.6 / 123.8 / 136.1 | **100.7 / 103.9 / 111.5** | 88.1 / 95.0 / 95.5 | 70.8 / 77.0 / 78.0 |
| tok/s, steady | 6.04 / 5.83 / 5.47 | 8.16 / 8.07 / 7.35 | **9.93 / 9.63 / 8.97** | 11.35 / 10.52 / 10.47 | 14.13 / 12.99 / 12.81 |
| **gap to 12, ms per metric token** | +82.2 / +88.2 / +99.6 | +39.2 / +40.5 / +52.7 | **+17.4 / +20.5 / +28.2** | +4.7 / +11.7 / +12.2 | −12.5 / −6.4 / −5.3 |
| 32 tokens with the first-second ramp | – | – | **+19.4 / +22.7 / +30.2** (9.73 / 9.43 / 8.81) | – | −10.0 / −3.6 / −2.6 (13.63 / 12.55 / 12.39) |
| tokens per pass that 12 needs | 2.80 / 3.34 / 3.41 | 2.01 / 2.27 / 2.40 | **1.63 / 1.86 / 1.92** | 1.41 / 1.67 / 1.60 | 1.12 / 1.33 / 1.29 |
| GPU idle per pass | 42.6 / 38.1 / 57.1 | 42.6 / 38.1 / 57.1 | **27.1 / 23.9 / 36.6** | 23.0 / 28.4 / 25.8 | 14.2 / 17.5 / 15.9 |

- **Configurations.** Low: upstream GPU kernel launched twice, every launch cold, bus 41.3, coupling 0.32. Centre: a two-column GPU
  kernel at 20.15 GB/s, R76's join costs with one cold launch per layer, bus 45.2, coupling 0.17, head on the CPU. Top: also the
  persistent kernel F, bus 46.5, no coupling, head at the lane's rate, token-1 excess gone. All assume a W-position CPU kernel on
  plain rows (e 0.625), which is not built.
- **Binding terms.** Low: the GPU's second position, then joins; width 2 loses to width 1 there at the cap. Centre: bus (54 to
  60 % of the pass), CPU-only work with the GPU idle (18 to 26 %), joins (16 to 19 %). Top: the bus sum and the acceptance.
- **By the clock the decode runs in** (centre, steady): uncapped 9.93 / 9.63 / 8.97; 2,150: 9.45 / 9.20 / 8.51; 1,785: 8.89 /
  8.74 / 8.03; 1,555: 8.16 / 8.07 / 7.35; 1,420 with the GPU at 676 MHz: 7.37 / 7.28 / 6.65 (width 1 is better there).
- **128 tokens:** centre 10.23 / 10.05 / 9.32 from a cool start (12 to 13 s; the edge of R76's slow stretch); 8.18 / 8.08 / 7.30
  after a prefill (30 % of the tokens at 1,420).
- **Correction taken from Ebony's review:** a launch that follows a group the CPU ran alone is cold too. It moved the centre by
  +0.9 (cap) and +4.3 (cool) ms per token; the numbers above are the corrected ones.
- **What the band top needs** (memo-18's four, with the measurement that pins each; bonnie-base.md §4): (1) a two-column Adreno
  660 kernel at 20 GB/s: device probe, one and two columns; (2) a persistent launch at full rate: PoCL identity, then its rate
  and join time on the phone; (3) 46.5 GB/s through kernels: R76's cool pass again without a cap inside it; (4) a W-position CPU
  kernel on plain rows: memo-18 T1 on the host. The model adds: (5) a decode that starts above the 1,555 step; (6) the CPU's
  coupling beside the GPU on plain rows; (7) the head at the lane's rate or off the critical path.

## 3. Inventions, ranked

Δ = ms per metric token when the item alone is added to the **centre** base (cap; cool). tok/s = the centre with that item, cool
start. P = judgement that it holds at about this price on all three. "Exact" = greedy output identical and no budget beyond the
lane's own half-precision label (−0.085 % / +0.017 % PPL at share 1.0, *host*, Yi / Llama-2; DeepSeek not run).

| # | invention (author) | Δ at the cap | Δ cool | tok/s with it, cool | exact or numerics | P | new or known |
|---|---|---|---|---|---|---|---|
| 1 | **N2 one thermal window** (Ebony; the same term as Bonnie's start state): a batched prefill with the base's own k-position kernels (7.1 / 9.9 / 7.6 s on the CPU instead of 19.7 / 28.2 / 21.6 s, *device*), so the decode ends 10 to 13 s after the load starts | – | −21.9 / −19.9 / −24.6 if no step; −16.8 / −15.1 / −18.7 at 2,150; −10.1 / −9.4 / −11.6 at 1,785 | 9.73 / 9.43 / 8.81; 9.45 / 9.20 / 8.51; 8.89 / 8.74 / 8.03 | exact | 0.5 for "no 1,555 step", 0.3 for "2,150 or better" | the idea is computational sprinting (*published*) and memo-15 / 16's released start; sizing the prefill to the measured window with the same kernel is new here |
| 2 | **N1 shared-unpack two-column Adreno kernel** (Ebony): N1a float, dequantise once; N1b integer on `cl_qcom_dot_product8` | against a second launch: −20.7 / −24.2 / −24.1 (on the low base) | −16.5 / −19.6 / −18.9 | it is the centre's assumption; without it S1 is 9.98 / 8.88 / 8.77 | N1a lane numerics; N1b integer-exact dot | 0.3 | BitLLM (*published*) is integer-native on Adreno 7xx at batch 1; two columns and the 660 are new; Ebony's r16 had the idea at +0.1 to +0.2 tok/s, R75 made it the deciding term |
| 3 | **B1 split by function, not by rows** (Bonnie): each engine owns attention heads and FFN neurons and runs its part of a block end to end; one join per block, two per layer; attention runs on both engines | −15.7 / −15.3 / −14.3 | −12.2 / −11.8 / −11.1 | 11.04 / 10.62 / 9.77 | numerics (float order of each `down` and `o` row sum; small) | 0.3 | Megatron-LM tensor parallelism (*published*, 2019); HeteGen; Ghidorah tested it as a baseline and preferred the row form on a Jetson (§4). New on this phone, where a join costs 150 to 300 µs |
| 3a | B1 for the FFN only (no GPU attention kernel) | −2.6 / −2.1 / −2.2 | −2.4 / −2.2 / −2.2 | 9.97 / 9.64 / 8.98 | as B1 | 0.5 | – |
| 4 | **N7 head in the GPU's shadow** (Ebony): a rank-256 int8 sketch picks the token, the next pass starts, the exact head runs on the GPU in its idle slots, a mismatch redoes the pass | −16.6 / −8.2 / −23.9 | −11.9 / −6.4 / −14.5 | 11.01 / 10.03 / 10.10 | exact output | 0.3 | it is memo-17's HV with the verifier moved from the A55s to the GPU (§4) |
| 4a | **B4 head at the lane's rate** (Bonnie): both engines read the Q6_K head (upstream has the Adreno kernels, *source*, unrun on the 660) | −10.6 / −4.8 / −16.2 | −6.0 / −2.7 / −9.1 | 10.33 / 9.68 / 9.58 | lane numerics | 0.45 | memo-18's rows assumed it silently |
| 4b | **B2 + B3** (Bonnie): the second position's head only when the guess was right; H1's leaner dot (× 0.73, *device*, R81) | −6.2 / −2.4 / −8.9 | −3.2 / −1.1 / −4.4 | 10.04 / 9.53 / 9.17 | exact, CPU only | 0.8 | H1 is measured; the lazy head is new and small |
| 5 | **B6 a draft layer run before the pass** (Bonnie; Ebony's "re-priced" item; memo-10 E5): an EAGLE-size layer (113 MB) read in 2.5 ms, its token read out by N7's sketch; +0.20 of acceptance for 4.5 to 8 ms | −9.7 / −8.5 / −10.5 at 8 ms | −7.0 / −6.1 / −7.6 at 8 ms; −12.3 / −11.2 / −12.7 for +0.20 free | 10.45 / 10.01 / 9.45 | exact | 0.15 (training one per subject on a laptop) | EAGLE (*published*); lost on the CPU in campaign 1 because verification was dear; cheap here because the cool lane has spare arithmetic |
| 6 | **Persistent kernel F** (known design, memo-12; no new mechanism) | −18.0 / −16.5 / −16.0 | −16.5 / −14.8 / −14.6 | 11.59 / 10.97 / 10.11 | lane numerics | 0.25 | R75: the flag works (0.9 µs), the fast kernel does not exist |
| 7 | **N3 two-precision lane** (Ebony): the GPU's shard stored at 3.5 bits; the cool CPU takes the bus the GPU no longer draws | −0.8 / −0.8 / −0.7 | −3.8 / −4.0 / −4.0 | 10.11 / 9.80 / 9.13 | **numerics, spends budget** (her guess +1.5 to +3.5 % PPL, not measured) | 0.3 | no source found for a per-engine precision split of one matrix |
| 8 | **N4 serial phase once per pass** (Ebony): position 2's attention and small operations beside position 1's | −3.5 / −4.0 / −4.0 | −2.1 / −2.5 / −2.4 (attention × 0.7, other × 0.3); −3.3 / −3.8 / −3.6 at 0.3 for both | 9.94 / 9.66 / 9.00 | exact on CPU cores | 0.4 | – |
| 9 | **N5 + N8 gated width with a hindsight draft** (Ebony) | −8.8 / −4.4 / −8.9 | +0.1 / +2.3 / −0.2 | 9.72 / 9.23 / 8.82 | exact | 0.4 | SpecDec++ and Leviathan's confidence stop (*published*); Jacobi and lookahead decoding for the hindsight guess |
| – | N6 Hexagon as a third reader (Ebony) | −0.7 | −3.9 / −4.2 / −4.2 before its joins | closed by her own arithmetic: 128 more joins eat it; llama.cpp's Hexagon backend does not name the 780's generation (*published*, memo-18) | – | – | closed |

Notes:
- **Width 3, trees, cancelling a wrong position, a tournament, split by bits, relay and phase-shifted sweeps** are closed with one
  line each in Ebony's §5 (twenty items). I agree with every line.
- **The acceptance is the lever nobody has a mechanism for.** +0.10 is worth −8.1 / −7.2 / −8.4 (cap) and −6.6 / −6.0 / −6.8 (cool).
  Ghidorah reports 1.72 to 1.78 tokens per step at width 2 with trained Medusa heads on Vicuna-7B (*published*; whether exact
  greedy or typical acceptance was not checked). At 1.72 on all three the centre alone would be 12.31 / 10.94 / 10.65 cool. Our
  heads stand at 1.33 / 1.45 / 1.39 (*host*), and Tom's learning curves gained 0.02 to 0.04 per doubling of data.

## 4. Review of the inventor's numbers and novelty claims (Bonnie)

Agreed without change: her §2 reading of the base; the second-launch re-read; N6 closed; the discard list; N3 worth nothing at
the cap (mine −0.8 ms); always-width-2 beats the gate when cool; the stack is a ceiling, not a forecast.

| claim | review |
|---|---|
| Part A prices in memo-18's form: 64 joins at 35 µs (2.2 ms per pass) | **Too low by about 20 ms per pass.** Four groups per layer have four inputs (96 to 128 joins); each warm join costs the launch (34 µs) plus the GPU's end-to-seen (111 µs on the GPU-critical side) plus slack; one launch per layer is cold. The centre has 23.7 / 23.6 / 22.2 ms of joins (cool). Her part C uses my table and does not have this |
| Stack without F 12.09 / 11.16 / 11.01, with F 14.11 / 12.68 / 12.44 (part C, cool, steady state, on the corrected base) | In my model, 32 tokens with the first-second ramp and 1 % of passes redone, her route (N7 + N4, row split) is 11.14 / 10.29 / 10.20; with N3 11.62 / 10.74 / 10.61; with F 13.59 / 12.24 / 12.07. With B1 and B4 instead of N7: 11.97 / 11.07 / 10.88; 12.58 / 11.63 / 11.46; 13.60 / 12.40 / 12.19. Same verdict; hers is 0.4 to 0.5 tok/s higher because of the ramp, the redo share and N3 (−4.6 to −5.0 against my −3.8 to −4.0) |
| § review 1: "the decode does not need uncapped; it needs not yet at 1,555" | **Half right.** Her count is for the mat-vec arithmetic alone. The head, attention and the small operations scale with the clock, and the coupling term grows. The centre keeps 77 % of the cool gain at 2,150 and 46 % at 1,785 (9.45 / 9.20 / 8.51 and 8.89 / 8.74 / 8.03 against 9.93 / 9.63 / 8.97). N2 should be planned and pre-registered at 2,150, not at "cool" |
| N2: prefill 6.1 / 8.5 / 6.7 s on the CPU, 3.4 / 4.8 / 3.8 s on both | Mine with attention and other operations kept: 7.1 / 9.9 / 7.6 s on the CPU. The two-engine figure needs N1 at batch 16 and a batched join; I would not plan with it. By my r35 dose rule P(a cap before the decode ends) is 0.06 / 0.15 / 0.08 at the centre and 0.25 / 0.39 / 0.29 at the hot end; her own source (memo-16) has the first step at a median of 8.5 s in real sessions, which is the 2,150 column, not the cool one |
| N2 "is not a protocol change" | Agreed, and it is its main merit: it needs no answer to memo-18's owner question 3. It rests on base item 4 (the k-position CPU kernel) at k = 16 |
| N1b second column 0.50 "by count", priced at 0.45 | A count is not a rate on an Adreno: `_mc3`'s fixed step was a resource effect (tom-mc3-check), and BitLLM's own table has int8 slower than fp16 before its fixes (her source). The centre needs ≤ 0.49. P 0.3 is fair. Past 20 GB/s it buys little (−1.3 ms for 24.5): the kill line matters, the optimum does not. Her source note stands: the extension's text was not found by either of us today |
| N7: "no prior art found"; "top 16 rescored"; 0.5 % of passes redone | **Not new and not as written.** It is memo-17's HV (her own): an int8 screen proposes, the full head verifies elsewhere, a mismatch redoes. Her *host* table for that screen (rank 256, int8): the exact argmax is in the top 16 in 0.889 / 0.948 / 0.848 of rows, in the top 256 in 0.994 / 0.999 / 0.990. With 16 rescored, 5 to 15 % of passes are redone and N7 falls to 10.1 / 9.2 / 9.3 (below B4). **It must rescore 256 rows (0.9 MB of Q6_K, free), which gives 0.1 to 1.0 % redone**; priced so above (1 % redone). Caveat from memo-17: basis and test rows came from the same dumps |
| N7 price −8.1 / −3.0 / −11.1 cool, −12.3 / −6.8 / −14.8 if its chunks keep the launch after attention warm | Agreed within 0.5 ms (mine −11.9 / −6.4 / −14.5 with the warm launch and 1 % redone). The chunking is the risk: 32 or more extra launches per pass inside 0.25 to 0.4 ms slots, each able to delay the lane's own launch. The Q6_K GPU kernel's rate on the 660 decides (she takes 27 GB/s; at 15 GB/s and 2 % redone: −2.4 / −1.5 / −2.7; we agree on that row) |
| N7 "supersedes B2, B3 and B4" | On the row split, yes. With B1 the GPU has no idle attention slots, the shadow is too small, and B4 is better: 11.97 / 11.07 / 10.88 against 11.71 / 11.00 / 10.61. **N7 and B1 compete for the same idle time; a stack takes one.** B4 needs no sketch, no redo and no change to streaming |
| N7 and the app: tokens handed over after the exact head, "the stream lags by one pass" | The metric counts committed tokens in the timed window. Her script charges the last token's exact head inside the window; I kept that. The lead should read the metric clause before any test |
| N3 −4.5 / −4.8 / −4.7 cool | Mine −3.8 / −4.0 / −4.0. Both rest on "the CPU takes the bus the GPU leaves" up to 29.5 GB/s beside a running GPU; no arm tested that. Her +1.5 to +3.5 % PPL is a guess; with the lane and B1 in the same budget the margin is thin. "No kernel penalty on the GPU" is unmeasured: 3-bit fields in blocks of 40 are a new kernel |
| N4 "−1.1 to −2.7" | Agreed in size. With B1 the attention is already on both engines, so only the small-operations half remains (S1 counts it so). The A55 variant met memo-17's worry (a busy A55 cluster slows a capped body); cool it is untested |
| N5 gate 0.795 / 0.839 on 0.26 / 0.38 of rows | Correct (*host*, memo-11). The general rule is a threshold: use width 2 when the guess's confidence exceeds (pass₂ − pass₁) ÷ ms per token = 0.16 cool, 0.30 at the cap (centre). On the B1 stack with the head on the CPU the gate gives +0.36 / +0.11 / +0.26 tok/s at the cap and −0.26 / −0.39 / −0.21 cool. DeepSeek's values are assumed |
| Draft layer: "read 2.5 ms, arithmetic free, worth 12 to 19 ms" | The layer's output is a hidden state; turning it into a token needs a head (2 to 7 ms at the lane's rate) unless N7's sketch does it (1 to 2 ms). It also runs after the pass's token is known, so it is serial: 4.5 to 8 ms per pass. Net −7.0 / −6.1 / −7.6 at +0.20 and 8 ms; −12 to −13 at +0.30 |
| her review 6: B6's 8 ms "need not be serial"; the guesser can run beside the pass | It cannot, by her own discard line ("the guess is always two ahead"): a guess for the next pass needs the token this pass ends with. Beside the pass it could only prepare the branch in which the current guess holds. What can fall is the cost: 2.5 ms for the layer and 1 to 2 ms for a sketch read-out, 4.5 ms in all (priced in §3 as the low end) |
| her review 2: the centre is not robust to N1's count (0.35 to 0.60 moves it by −1.0 to +4.6 ms) | Agreed (mine −1.0 to +4.6 at the cap, −0.2 to +1.2 cool). It is why D2 is the first device cell |
| her review 5, B1 on Yi | Right: Yi's attention block moves in quarters (4 KV heads). The best GPU share there is near 0.45, so 0.5 is close; priced without a penalty, flagged. And B1 is not bit-identical: declared numerics |
| her review 6, tokens per pass on the official prompt | Agreed and unresolved: no head value exists for the prompt the claim scores |

Review of my own B1 that Ebony did not make:
- **Ghidorah (*published*, Vicuna-7B, Jetson NX) compared the two forms and found its row form 1.20 × faster than the
  Megatron-style one.** Its joins cost under 0.1 ms and its gain includes a dense / sparse attention split, so the result does
  not transfer directly; but it is evidence against B1's direction, and the base itself (Medusa heads + CPU and GPU on shared
  memory) is that paper's design. Neither the base nor B1 is new outside this phone.
- B1's GPU side needs upstream's flash-attention kernel and a per-head KV store on the GPU; both are unrun on the 660. Without
  them B1 is 3a (−2.2 ms).
- The CPU reads a column range of each `down` row from the mapped file. Nearly every page of `down` stays resident beside the
  GPU's copy of its columns: about +0.35 GB over the row split. The column-major copy of arm A′ would avoid it.
- A fused block is 3 to 5 GPU kernels behind one flush; I charge 14 µs per further enqueue (*device*, R76), 42 µs per join.

## 5. Composition

| pieces | stack together? |
|---|---|
| N2 with everything | yes; it multiplies every other gain (the CPU-only terms shrink by 0.62) |
| N1 with everything | yes; without it no stack passes 10 on Llama-2 or DeepSeek (S1 with a second launch: 9.98 / 8.88 / 8.77) |
| B1 and N7 | **one or the other** (both use the GPU's idle time); B1 + B4 is the better pair on paper, N7 the better single item |
| B1 and N4 | N4's attention half is inside B1; its small-operations half adds |
| B4, B2 + B3, N7 | alternatives for the same head time |
| N3 with N1b | no (integer byte lanes need 4-bit fields); with N1a yes. N3 only with a cool CPU |
| F with B1 | yes, but B1 removes half of what F saves (F on top of B1: −5.9 / −5.2 / −5.3) |
| N5 + N8 | only when the decode is capped; the runtime's width choice per pass covers it |
| B6 with all | yes; it is the only item that raises tokens per pass |

Stacked bands (32 tokens, tok/s, *estimated*; gap = ms per metric token to 12):

| stack | cool | 2,150 at the first token | 1,785 at the first token | 1,555 cap |
|---|---|---|---|---|
| centre base | 9.73 / 9.43 / 8.81 | 9.45 / 9.20 / 8.51 | 8.89 / 8.74 / 8.03 | 8.16 / 8.07 / 7.35 |
| E1 = centre + N7 + N4 (Ebony's route, row split) | 11.14 / 10.29 / 10.20 | 11.04 / 10.11 / 10.10 | 10.54 / 9.66 / 9.82 | 9.76 / 8.96 / 9.24 |
| S1x = centre + B1 + B2 + B3 + N4 (head stays on the CPU) | 11.61 / 10.91 / 10.38 | 11.44 / 10.76 / 10.22 | 10.94 / 10.35 / 9.80 | 10.13 / 9.63 / 9.06 |
| **S1 = centre + B1 + B4 + N4** | **11.97 / 11.07 / 10.88** (gap +0.2 / +7.0 / +8.6) | 11.83 / 10.95 / 10.76 | 11.38 / 10.56 / 10.41 | 10.61 / 9.86 / 9.71 |
| S2 = S1 + N3 | 12.58 / 11.63 / 11.46 (−3.9 / +2.7 / +4.0) | 12.34 / 11.43 / 11.31 | 11.49 / 10.67 / 10.52 | 10.69 / 9.94 / 9.80 |
| **S3 = S2 + F** | **13.60 / 12.40 / 12.19** (−9.8 / −2.7 / −1.3) | 13.37 / 12.26 / 12.07 | 12.43 / 11.41 / 11.20 | 11.52 / 10.61 / 10.40 |
| S4 = S3 + B6 (6 ms, +0.20) | 14.47 / 13.16 / 12.99 | 14.32 / 13.03 / 12.90 | 13.37 / 12.18 / 12.02 | 12.45 / 11.38 / 11.21 |
| S1 with a second launch instead of N1 | 9.98 / 8.88 / 8.77 | 9.91 / 8.68 / 8.70 | 9.83 / 8.47 / 8.60 | 9.63 / 8.32 / 8.45 |

- 128 tokens, adaptive width: S1 12.78 / 11.98 / 11.76 cool and 10.82 / 10.13 / 9.93 after a prefill; S3 14.60 / 13.50 / 13.26 and
  12.24 / 11.00 / 10.72.
- Acceptance per pass that 12 needs, cool: S1 0.33 / 0.59 / 0.55; S3 0.15 / 0.39 / 0.36; measured 0.33 / 0.45 / 0.39.
- **What S3 needs, all unbuilt:** the lane inside the decode graph; N1; the W-position CPU kernel (width 2 and the batched
  prefill); B1 with GPU attention; the Q6_K head on the GPU; N3's re-encode and kernel inside the budget; a fast F; a DeepSeek
  head at the estimated 0.44; a claim session whose runs reach the decode at 2,150 or better. P of the product is about 0.002;
  with the alternatives (B6, N7, a better head) I put P(12 on all three) at 0.01.
- DeepSeek is the last subject in every row (30 layers but the largest head and the weakest assumed acceptance).

## 6. Owner decisions needed

1. **A probe round.** Device rounds are held; a test is allowed only when host evidence makes progress certain. Nothing here
   meets that. The two unknowns that decide the base (a second column on the Adreno 660; the clock 10 to 13 s after a load
   starts) can only be measured on the phone. Does the owner allow one probe kit without a model (§8 D2 to D5) and one run of the
   existing kit (D1), as with R74 to R76?
2. **Copies.** The GPU shard (1.3 to 1.9 GB in GPU buffers) is a derived copy outside arm A′'s two; N3 makes it a re-encoded
   one. Is a lane arm (A″: choice A plus the GPU's shard) admissible, with the same fair-comparison rules as A′?
3. **Sidecars.** N7's sketch table (20.6 / 12.4 / 30.4 MB, derived from the served file and a calibration text) and B6's draft
   layer (trained, about 113 MB) are new sidecars; the 2026-11-19 and 2026-11-22 decisions cover the form but name neither.
4. **One budget.** The lane's half precision, B1's float order and N3's re-encode all spend the same +5 %, at `-b 512` and
   `-ub 1`. N3 is the only one that is not negligible; it should be decided after its host PPL.
5. **The prefill.** N2 changes no protocol. If the owner prefers, prefix reuse (allowed for the claim protocol on 2026-11-24;
   treated as open in memo-15 and memo-16) gives the cool column directly; the lead should settle which reading holds.
6. **Streaming.** N7 hands tokens to the app one pass late. Is that inside the metric clause?
7. **Below-goal results.** S1 (about 11 on Llama-2 and DeepSeek) is the likely outcome if most pieces hold. Does the owner want
   that built, or only a route that prices at 12?

## 7. Test list (host, for Tom)

| # | test | decides | kill |
|---|---|---|---|
| T1 (E-T46) | k-position no-sub kernel on plain Q4_0 rows, k = 2 and k = 16 (memo-18 T1 with Ebony's k = 16): each position bit-equal to the one-position kernel; vector operations per extra position in the kit's Android build; one-thread hot time | the base's item 4; N2's prefill | more than 5.5 of 8 operations per extra position, or host ratio above 1.75 at k 2, or time per position above 0.70 of k = 1 at k 16 |
| T2 (E-T47) | N1a and N1b two-column Adreno kernels under PoCL (Tom's `tom_mc3t.cpp` harness; `dot8` emulated by four byte products): per-column output bit-equal to the one-column kernel (N1a) and to the CPU's block sums with 0017's float step (N1b); operations per extra column | N1's identity; whether N1b is exact | any column differs |
| T3 (memo-18 T4, E-T48, E-T49) | re-dump (the 2026-11-22 dumps were deleted), train a DeepSeek head; then on the prompt set **and the official prompt**, three subjects: head top-1 and tokens per pass; the head's own probability against being right (N5's threshold); the hindsight draft's top-1 and agreement (N8); the rank-256 and rank-512 int8 sketch with 16 / 64 / 256 rows rescored, basis from wikitext-2 train (N7; memo-17 E-T38) | tau on the scored prompt; N5, N7, N8 | head top-1 under 0.40 on two subjects; sketch exact under 0.98 at rank 256 with 256 rescored on any subject |
| T4 | B1 in the CPU backend behind a knob: heads and FFN neurons in two partial sums, the "GPU" part in patch 0006's half precision; per-chunk PPL at `-b 512` and `-ub 1` on two subjects; greedy tokens equal between width 1 and width 2; Yi at a 0.5 attention share | B1's numerics and identity | above same-build stock × 1.01 |
| T5 (E-T50) | N3: patch 0006 extended to re-encode the chosen rows at 3.5 bits (ranked rows against the first rows); 40 chunks, both settings, three subjects | N3 | above same-build stock × 1.035 on any subject (Ebony's line) |
| T6 | per-op host times of a batch-2 decode against batch 1 (attention, small operations, head) | N4; the base's × 2 for the serial phase | second position above 0.9 of the first for both |
| T7 (E-T45) | no build: `bonnie_caps16.py` on the committed R73b and R79 JSONs: clock state 10, 12 and 15 s after the load starts, in every run that started released | N2 (CPU-only half) | 1,555 before second 12 in more than 2 of 10 |
| T8 | a persistent, row-claiming version of the general noshuffle kernel under PoCL: identity (R75 next step 3, never done) | F | any row differs |
| T9 | lazy second head and H1 inside a width-2 decode: greedy tokens equal on the prompt set | B2 + B3 | any token differs |

T1, T3 and T7 are worth doing whatever the owner decides: they price the base itself. IDs in brackets are Ebony's
(`ebony-inventions.md` §6). Her build order, if the tests pass: N1, the batched prefill, N7, N4, N3; mine puts B1 before N7
(§5). Every build is env-gated, off by default and model-generic.

## 8. Try list (device candidates; none is proposed for a kit now)

Each needs the owner's exception and its own pre-registration. D2 to D5 fit one probe kit without a model (Ebony's E-D3 is
D2 + D3; her extra kill: Q6_K under 15 GB/s).

| # | cell | what a pre-registration would test | kill |
|---|---|---|---|
| D1 | the existing kit's base arm (R81) from a released start with a rested or reused prefill; clocks per token (memo-18 D1; no new code) | the share of decode tokens at 2,150 or above on each subject; prediction 6.7 / 5.8 / 5.9 tok/s for the CPU-only base there | Llama-2 at 1,555 before token 8 |
| D2 | GPU kernels, no model: upstream, N1a and N1b at 11008 × 4096 and 4096 × 11008, one and two columns, alone and beside four CPU threads, GPU at 840 and 676 MHz, local and private memory sizes printed; upstream's Q6_K gemv on the three head shapes; upstream's flash-attention kernel | second column ≤ 0.5 of the first; Q6_K rate ≥ 20 GB/s; per-column identity | two columns above 1.5 × one: N1 closed and every stack falls to its "second launch" row |
| D3 | thermal window: 8 s of four-thread arithmetic-bound load from a gate, then the split cell for 4 s; ten times with 60 s rests | clock state at seconds 8 to 12; share of runs at 2,150 or above | 1,555 before second 12 in more than 2 of 10 |
| D4 | the split cell with the plain no-sub CPU kernel at one and two positions, cool pass with long rests (R76 option 2); one arm with the GPU reading a 0.78-size buffer | the CPU's coupling beside the GPU (0.17 assumed); the bus sum at two positions (45.2); whether the CPU takes the bus the GPU leaves (N3's premise, the centre's too) | sum under 41 at two positions |
| D5 | B1's block: one fused FFN block per engine (gate‖up, GLU, `down` columns) against the row split with two joins; the attention block with the GPU kernel | ms per block against the model's 2 joins per layer | fused block slower than the row split |

## 9. Next questions (ranked; input to the lead, not a queue)

1. What does a second column cost on the Adreno 660 when the unpack is shared (D2)? It decides whether any stack passes 10 on
   Llama-2 and DeepSeek.
2. Which clock does a decode meet 10 to 13 s after a batched prefill starts, in a ten-run session (T7 on old data, then D3)?
3. How many tokens per pass do the heads give on the official prompt, and does DeepSeek's head reach 0.44 (T3)?
4. Does the k-position CPU kernel hold e ≤ 0.70 at k = 2 and k = 16 (T1)? The base and N2 both stand on it.
5. B1 or N7: which use of the GPU's idle time survives a build (T3's sketch column, T4, D2's Q6_K and attention rates, D5)?
6. Is there a way to raise acceptance by 0.2 that a laptop can train (B6)? It is worth more than any kernel left.
7. Joins: after B1 they are 64 per pass; only F removes the rest, and F's fast kernel does not exist.
8. Why does one processor stop near 0.6 of the nominal bus? Still unexplained; nothing found today by either of us.

## 10. Sources (2026-12-08)

- Ghidorah, "Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism", arXiv 2505.23219v2 (HTML read
  through a summarising fetch; Vicuna-7B, Jetson NX, Medusa heads, acceptance lengths, the Megatron-style baseline):
  <https://arxiv.org/html/2505.23219v2>
- HeteGen, arXiv 2403.01164 (search summary only): <https://arxiv.org/pdf/2403.01164>
- llama.cpp PR #26477, "opencl: quant lm_head / decode GEMV and medium-batch GEMM optimizations", merged 2026-09-03
  (summarising fetch; Adreno 840 and X2 Elite named, no Adreno 6xx): <https://github.com/ggml-org/llama.cpp/pull/26477>
- llama.cpp OpenCL backend, Q6_K and Q4_K Adreno kernels, PR #20089 and #20919 (search summaries):
  <https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8493>,
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/OPENCL.md>
- SpecDec++, arXiv 2405.19715 (search summary): <https://arxiv.org/abs/2405.19715>
- ULPPACK, MLSys 2022, and HiKonv, arXiv 2112.13972 (search summaries): <https://mlsys.org/virtual/2022/oral/2150>,
  <https://arxiv.org/pdf/2112.13972>
- Phone LLM thermal behaviour, arXiv 2603.23640 and 2410.03613 (search summaries): <https://arxiv.org/abs/2603.23640>,
  <https://arxiv.org/html/2410.03613v5>
- `cl_qcom_dot_product8`: Adreno SDK notes (search summary; the extension text was not found):
  <https://developer.qualcomm.com/software/adreno-gpu-sdk/faq>
- Ebony's sources: `memo-19-work/ebony-inventions.md` §8 (BitLLM arXiv 2611.00547, computational sprinting, lookahead decoding and
  others).
- Repository: memo-18; R74, R75, R76 (parser run on the R76 JSON today), R80, R81 results; bottlenecks-2026-12-08.md;
  memo-17 and `memo-17-work/ebony-rest.md` (the head screen's *host* table); memo-11 exotic (the agreement gate);
  `memo-12-work/bonnie-joins-r34.md`, `-r35.md`, `ebony-joins-r16.md`, `-r17.md`, `-r19.md`, `tom-numerics.md`, `tom-mc3-check.md`;
  `memo-09-work/tom-head.md`; `lab/llama.cpp-base` at `620d2225c` (kernel file names only).

**Not done:** no device run, no host run, no build, no kernel written. No lane decode, no uncapped decode and no two-position
kernel on either engine has ever run on the phone. The clock rows after a prefill with the lane on are estimates. The bus sum is
held constant when the GPU draws less; the CPU's coupling beside the GPU (0.17) is a refit, not a lane measurement; the join
model is fitted on one matrix size; state slowdowns come from one R76 block with a packed CPU kernel. B1's GPU attention is
assumed as fast per head as the GPU's share of the rows. DeepSeek has no head. Ebony has not reviewed this memo. The Ghidorah and
PR pages were read through a summarising fetch; every source marked "search summary" was not read.

*Note 2026-12-10 (annie): items 6 (streaming) and 7 (below-goal results) of this section were settled by the owner's answers to memo-20 section 7; see [STATUS.md](../STATUS.md), block "Update 2026-12-10 (owner decisions on memo-20 section 7)". The text above is unchanged.*
