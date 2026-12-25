# memo-33, Ebony's lane: methods that lower bytes per committed token

- **Date / author:** 2026-12-25, ebony (`claude-fable-5-2`). Lead's brief for joint round memo-33. Not committed. Not a verdict; the lead decides.
- **Labels:** *device* = quoted from a named round; *host* = quoted; *published* = a paper or page, with how it was read; *estimated* =
  arithmetic of this memo. **Every tok/s, every needed acceptance and every P here is *estimated* or judgement.** No model was run, nothing
  was trained, built or downloaded, nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek.
- **Script (this folder):** `ebony_methods33.py` → `ebony-methods33-out.txt` (seconds; `taskpolicy -b nice -n 19 python3 -I -B ebony_methods33.py`).
  It is memo-32's ceiling model extended to width W with a chain proposer. It asserts memo-32's lane (b) centre (8.24 / 7.41 / 7.48) and
  today's CPU decode (7.55 / 6.44 / 6.53, *device*, R86) at width 1. It assumes perfect balance and the same acceptance at every depth: a ceiling.
- **Read:** R87-result, lead-c8-screen, memo-32 and my memo-32 file, memo-21 with T19/T20, T23, T24, T25, my memo-22 file, memo-18 and
  memo-10 (closures), `docs/negative-results.md`, CAMPAIGN (end), and Bonnie's `bonnie-perpass33.md` (reviewed in section 7).

## 0. Answer

1. **No method found reaches 12 on all three. My P(12 on all three) for the best stack is about 0.001** (0.0003 to 0.003, judgement).
   The best stack is the lane + fewer joins + multi-column kernels on both engines + a trained draft layer per subject, at full clocks.
2. **Draft-type methods divide the bytes by tokens per pass, but they do not divide the arithmetic.** Every committed token still needs
   its own column through the whole body. From width 2 or 3 both engines are arithmetic-bound, so acceptance buys much less than on a server.
3. **On the CPU alone no draft method reaches 12 at any acceptance:** the need is 0.90 / 0.98 / 1.00 per draft position (section 2).
   A drafter on the GPU or elsewhere does not change this; the limit is the verifier.
4. **On the lane at full clocks 12 needs 0.64 / 0.76 / 0.80 per position** with a draft layer, two joins per layer and a second GPU column
   at 1.5 × (all three unbuilt or unmeasured). Measured: 0.342 / 0.534 / 0.387 for our layers, 0.680 for the public Llama-2 layer (*host*).
   At 1,555 MHz the need is 0.83 / 0.92 / 0.95 before the layer's cost. No published draft reaches that on chat text.
5. **No public draft weights exist for Yi-1.5-6B-Chat or DeepSeek-LLM-7B-chat** in any family searched today (EAGLE, EAGLE-3, DFlash, HASS,
   SpecBundle). Llama-2 has the one known layer (`yuhuili/EAGLE-llama2-chat-7B`, Apache-2.0, trained on ShareGPT).
6. **Nothing that is not draft-type and leaves weight values alone was found** that lowers bytes per token. Two papers restate
   file ÷ bandwidth as the ceiling for single-stream decode.
7. **The cheapest real step is below the goal:** width 2 on today's CPU path with the heads we already have and rule T, bit-identical,
   no GPU: 8.1 / 7.3 / 7.5 on the set in Bonnie's model (mine 8.8 / 8.1 / 8.2), from 7.55 / 6.44 / 6.53.
8. **Five ideas not in our memos** (section 5). One is a small exact lever (early reject), one is a device question (a trailing
   column on the small cores), one is a training recipe, and two fail my own check.

## 1. What C8's miss does to my other prices

I priced C8 at +1.5 to +3 % from added weight-error energy (0.0198) times a slope taken from E5 and from the column rule. The host
measured × 1.432 on Yi. The slope was wrong by more than ten times, and the two sources were not comparable to a change of every weight.

- **Void, same scaling:** every C8 row of memo-32 (N0, N0c, N5, W6, W7); "half of C8" on the CPU's rows in N5; the remark that U11
  (4.0 bits, error 0.0147) would be mild; any reading of SINQ-type load-time re-encodes at 3 bits as near the budget.
- **Weakened, not void:** G, the 2-bit tier. Its price came from a *published* run on another parent, not from my slope, but my P 0.1
  assumed mild weight sensitivity. I now put it at 0.03 and it has no kernel anyway (R87 Z, D4).
- **Rule from now on:** I give no perplexity price from an error-energy count. A perplexity number comes from a run or is called unknown.
- **Used once below, as inference only:** C8's size says a draft made from fewer bits of the same weights would agree poorly (idea E4).

## 2. What a draft must deliver here (*estimated*, `ebony-methods33-out.txt`)

Needed acceptance per draft position for 12 tok/s, best width 2 to 8, free proposer unless said:

| base | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| CPU alone, extra position 0.65 (*host*, T1) | 0.90 (W 3) | 0.98 (W 7) | 1.00 (W 6) |
| lane, 2,150 MHz, 4 joins per layer, extra GPU position 0.5 | 0.65 | 0.76 | 0.79 |
| lane, 2,150, 2 joins per layer (FF + B1), extra GPU position 0.5 | 0.55 | 0.68 | 0.72 |
| the same with a draft layer at 6.5 ms per draft step | 0.64 | 0.76 | 0.80 |
| the same, extra GPU position 0.25 / 1.0 (free proposer) | 0.47 / 0.59 | 0.58 / 0.80 | 0.61 / 0.85 |
| the same, GPU at R87's in-block rate (× 0.55) | 0.73 | 0.87 | 0.89 |
| lane, 1,555 MHz, 2 joins per layer, extra GPU position 0.5 | 0.83 | 0.92 | 0.95 |

tok/s at what exists (best width; lane at 2,150 with 2 joins per layer and GPU 0.5; CPU alone):

| proposer | lane | CPU alone |
|---|---|---|
| head + rule T, free (0.359 / 0.450 / 0.472, *host*) | 10.73 / 10.16 / 10.13 | 8.76 / 8.13 / 8.18 |
| public layer on Llama-2, our layers on the others | 10.10 / 11.20 / 9.23 | 8.31 / 8.96 / 7.50 |
| scenario 0.68 on all three, layer | 12.38 / 11.20 / 10.90 | 10.15 / 8.96 / 8.83 |
| scenario 0.80 on all three, layer | 13.82 / 12.53 / 12.08 (1,555: 11.01 / 9.93 / 9.66) | 10.79 / 9.53 / 9.35 |

- These are ceilings on a lane that does not exist as a decode. Bonnie's medians sit 6 to 9 % lower and R87's rates lower still.
- **Why this phone differs from every paper below:** the papers verify on a GPU with arithmetic to spare, where 16 to 80 extra positions
  ride one pass. Here the spare arithmetic is 1.2 to 1.6 × one column (memo-32), so the second position is cheap and the third is not.

## 3. Search (2026-12-25; "fetch" = HTML or page through a summarising fetch, "summary" = search summary only)

| family | source, date, how read | what it reports (*published*) | here |
|---|---|---|---|
| draft layer on the target's states | EAGLE README ([fetch](https://raw.githubusercontent.com/SafeAILab/EAGLE/HEAD/README.md)); EAGLE Table 8 via Bonnie | weights for 13 bases (EAGLE) and 18 (EAGLE-3); LLaMA2-Chat 7B in EAGLE-1 only; **no Yi, no deepseek-llm-7b**; first-position acceptance 0.73 to 0.81 on LLaMA2-Chat 7B, each depth 0.90 to 0.94 of the last; "trainable in 1 to 2 days on 8 RTX 3090" | candidate C2. Ours on the same layer: 0.680 (*host*, T20, Q4_0) |
| the same, better training | HASS, [arXiv 2408.15766](https://arxiv.org/abs/2408.15766), ICLR 2025 (summary) | acceptance length +8 to +16 % over EAGLE-2 on LLaMA2-Chat 7B / 13B | no checkpoint listing found for Llama-2-chat 7B; licence not seen; not usable without a download and a check |
| block drafter (diffusion) | DFlash, [arXiv 2602.06036](https://arxiv.org/html/2602.06036v1), 2026-02 (fetch); [collection](https://huggingface.co/collections/z-lab/dflash) (fetch) | 5 draft layers fed by 5 of the target's layers; a block of 16 in one pass; tau 6.5 on Qwen3-8B, 4.24 on MT-Bench; EAGLE-3 3.0 to 3.5 with 16 to 60 nodes; trained on about 800,000 samples **answered by the target itself**; 22 released drafters, **none for our three**, licence not shown | C3. tau ÷ block = 0.27 to 0.41: most positions are waste, which a GPU does not feel and this phone does |
| other diffusion drafts | SpecDiff-2 [2511.00606](https://arxiv.org/html/2511.00606v2), D2SD [2606.04446](https://arxiv.org/html/2606.04446), DiffuSpec (ACL 2026 Findings), DART [2601.19278](https://arxiv.org/pdf/2601.19278) (summaries) | discrete-diffusion drafters; DART argues diffusion models do not fit as drop-in drafters | each needs a drafter trained for its target; none for ours |
| self-speculation, early exit | SpecBound, [arXiv 2604.12247](https://arxiv.org/html/2604.12247), 2026-04 (fetch) | draft tokens run the first 10 layers and exit when a trained per-layer head is sure (≥ 0.55); the rest runs once for the batch; exact; 3.05 tokens per round on Vicuna-7B conversation, 2.15 × on an H800; heads trained in 2 hours on 4 H800 with 68,000 ShareGPT talks; 24 % of prompts gain under 1.7 × | C4. The published form of our prefix-exit ring (memo-11). The low layers are read once per draft token, not shared |
| self-speculation, layer skip | Bi-SSD [2612.05672](https://arxiv.org/html/2612.05672), 2026-12 (fetch); ConfLayers [2604.14612](https://arxiv.org/pdf/2604.14612), CLaSp [2505.24196](https://arxiv.org/pdf/2505.24196), SEED [2609.36590](https://arxiv.org/pdf/2609.36590) (summaries; SEED's PDF unreadable) | Bi-SSD: skipped layers and narrowed FFNs, no training, acceptance 0.88 to 0.95, 1.41 to 1.59 × on 13B-class models, A6000; ConfLayers up to 1.4 × | C5. Each draft token re-reads the kept half of the body; memo-22's closure by price stands; no 7B number |
| the target's own bits as drafter | Cassandra, [arXiv 2605.26558](https://arxiv.org/html/2605.26558), 2026-05 (fetch, first 100,000 characters) | draft = pruned, truncated subset of the target's weights; 1.78 to 2.41 × **in a simulator**, needs a hardware decoder | idea E4 below; fails |
| no training, mask tokens | ESP, [arXiv 2603.17942](https://arxiv.org/abs/2603.17942), ICML 2026 (fetch in memo-32; summary today) | 1.6 to 1.7 tokens per call at 30 to 60 positions per call | closed: positions |
| retrieval, n-gram, lookahead | memo-22's table (RACER, LogitSpec, SAM, Token Recycling, PLD, REST); llama.cpp `ngram-*` modes ([summary](https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/docs/speculative.md)) | 1.7 to 3.0 tokens per step from 60 to 80 node trees | one guess gives 0.25 to 0.33 here (*host*, memo-09 T1); only rule T's copy survives |
| small drafter, other tokenizer | OmniDraft, [arXiv 2507.02659](https://arxiv.org/html/2507.02659v2) (fetch); UAG, TokenTiming (summaries) | Llama-68M for Llama3-8B and Qwen2-7B: acceptance 0.09 to 0.14 raw, 0.20 to 0.42 after distilling; the mapping is approximate; A100 | C6. Below our heads; no on-device number |
| drafter on one engine, verifier on another | Lever, [arXiv 2605.16786](https://arxiv.org/html/2605.16786v1), 2026-05 (fetch); sd.npu [2510.15312](https://arxiv.org/html/2510.15312v4), Mali-GPU sampling [2602.08060](https://arxiv.org/pdf/2602.08060) (summaries) | Lever: EAGLE-3 drafts, NPU verifies a tree, Snapdragon 8 Gen 3 and Elite, target streamed from flash; verify 828 ms at 16 nodes, 1,255 at 32; "mobile verification can easily become compute-bound"; sd.npu: 22 % of NPU cycles wasted | C7. From Lever's two tables an extra node costs about 0.29 of one token's compute (my arithmetic, **inference**). That is an NPU two generations newer; our Hexagon 780 is closed (memo-18 S5) |
| measured cost of extra positions in llama.cpp | "Lossless but Not Free", [arXiv 2607.17283](https://www.alphaxiv.org/abs/2607.17283.md), 2026-07 (fetch of the alphaxiv page) | llama.cpp Metal, 7B Q4_K_M, M3-class: 43 ms for one token, 51.0 for 2, 74.7 for 3, 164.9 for 5; a 0.5B drafter gives 0.52 ×; acceptance by depth 0.75 / 0.58 / 0.45 / 0.36 | the same shape as ours: the second position nearly free, then linear. An independent drafter decays by about 0.77 per depth, not 0.92 |
| frozen multi-token layer in the model file | llama.cpp `draft-mtp` (memo-22; not found again today), Gemini Nano (memo-22) | needs a model that ships the layer | none of our three |
| not draft-type, weights untouched | search for bandwidth-bound exact methods (summary): FairyFuse [2604.20913](https://arxiv.org/html/2604.20913) (ternary weights), Cassandra-1 (lossless exponent coding for BF16, needs hardware) | nothing exact for a 4-bit file on a CPU | none. Lossless coding stays closed at × 0.895 (*host*, memo-32) |

Not found (a miss is not proof): a draft layer or head of any family for Yi-1.5 or DeepSeek-LLM-7B; a multi-column gemv cost on an
Adreno 6xx; an on-device result where a 7B verifier on a phone CPU or GPU gains from drafts. MNN and mllm: nothing on speculative
decode beyond sd.npu. ExecuTorch ships DFlash for one vendor model (M5 Pro, 21.6 → 33.0 tok/s, blog, summary).

## 4. Candidates

| # | method | tokens per pass on greedy chat | width | draft bytes, where | own cost | output | training | all three? |
|---|---|---|---|---|---|---|---|---|
| C1 | **head + rule T** (memo-21 V1) | 1.359 / 1.450 / 1.472 on the set; 1.524 / 1.333 / 1.391 scored prompt (*host*) | 2 | about 40 MB, CPU memory | 1.9 ms per pass | identical | done (T3 heads, hours) | yes |
| C2 | **draft layer, chain** (EAGLE-1 form) | first position 0.680 Llama-2 public; ours 0.342 / 0.534 / 0.387 (*host*); deeper positions never measured here | 2 to 3 | 133 MB at Q4_0 + about 20 MB of its own KV, CPU memory | 6.5 ms per draft step (Tom's count 5.5 to 10) | identical | Yi and DeepSeek: about 57 laptop-hours each for 0.60, about 200 for 0.68 on T24's slope (Bonnie, *estimated*) | Llama-2 today; the public layer needs two owner rulings (memo-22) |
| C3 | block drafter (DFlash form) | 4.24 on MT-Bench at a block of 16 (*published*, Qwen3-8B); at a block of 3 not reported | 3 to 4 | 5 layers of the base's shape, about 0.5 GB at Q4_0 (**inference** from 5 of 32 layers) | one read per pass, about 17 ms, whatever the width | identical | 800,000 target-answered samples, 6 epochs; beyond a laptop (**inference**) | no weights for any |
| C4 | early-exit self-draft (SpecBound; our prefix-exit ring) | 3.05 per round on Vicuna-7B chat (*published*) | about 3 to 4 | exit heads, tens of MB | the low 10 layers once per draft token: bytes per token about 0.6 of the body at 3 per round | identical | exit heads: hours on our scale if the recipe carries | method yes; nothing trained |
| C5 | layer-skip self-draft | acceptance 0.88 to 0.95 on 13B (*published*) | 2 to 4 | none | half the body per draft token | identical | none | closed by price (memo-22 A5) |
| C6 | small drafter, any tokenizer | 0.20 to 0.42 (*published*, other targets) | 2 | 68 M to 1 B weights | 3 to 28 ms | identical if the target's argmax decides | distilling | closed: below C1 |
| C7 | drafter on the GPU, CPU verifies | as its drafter | – | – | the CPU verifier's bound | identical | – | closed: section 2, row 1 |

- **C1 is the only one ready.** Width 2 on the CPU path alone: 8.09 / 7.33 / 7.49 on the set, 8.97 / 6.79 / 7.13 on the scored prompt
  (Bonnie's model); mine 8.76 / 8.13 / 8.18 on the set. On the lane with FF and HS she gets 11.1 / 8.4 / 9.1 at the median (scored prompt).
- **C2 is the only road with a number near the need,** on one subject, and it needs the lane, cheap joins and a cheap GPU column first.
- **C4 priced here** (Llama-2, lane 2,150, 3.5 drafted, 3.05 kept, **inference** from a Vicuna number): about 10.2 tok/s with 4 joins
  per layer, 11.0 with 2. Its low layers pay joins and bytes per draft token. It does not beat C2 at 0.68 and it also needs training.
- **C3's shape is right for us in one respect** (its cost does not grow with width), and wrong in two: it wastes positions, and nobody
  can train it here.

## 5. Ideas not in our memos, each taken to a kill test

**E1. Early reject of the guess column (exact).** While column 1 is at mid-depth, a small probe on its state says whether the guess
for the next token is already lost. If so, the pass drops column 2 for the remaining layers. Output cannot change; only waste is cut.
- Own check: it saves arithmetic, not bytes. So it pays only where arithmetic binds. With head + rule T, a probe at half depth that
  catches 0.7 of wrong guesses: lane at 2,150 width 2 **+0.0** (bytes bind in my model); lane at 1,555 +0.6 / +0.5 / +0.4;
  CPU alone +0.7 / +0.6 / +0.5 (*estimated*). In Bonnie's model both engines are compute-bound from width 2, so it would pay more there.
- It does not reach 12. It is the one new exact lever I would keep. Test ET23 below.

**E2. A trailing column on the small cores (exact).** In the width-2 pass the four big cores do both columns. Instead, three A55 cores
compute column 2 from the weight tiles the big cores have just pulled into the shared cache, a fixed distance behind. They add
arithmetic without asking the bus for the bytes again. The A55 closures (memo-11, C13) were about bus and bytes; this is about arithmetic.
- Own check: the A55s add about one big core of dot products (judged, +25 %). The cache is 4 MB, so the window is about 130 us at
  30 GB/s; a small core that falls out of it reads from the bus and the idea turns into a loss. Heat is shared with the big cores.
- Gain if it works: the width-2 pass on the CPU returns to the bus-bound time, about +10 % (*estimated*). P(pass) 0.15. Test ET25.

**E3. Columns the stock kernel already multiplies by zero (exact). Fails.** llama.cpp quantises the input vector to 8 bits per block
of 32 before the Q4_0 product. An entry that rounds to zero contributes nothing, so its column could be skipped with identical output.
- Own check: for a bell-shaped block the zero bin is about 0.7 % of entries, perhaps 3 % with heavy tails (**inference**, not counted).
  And R87 showed that skipped columns give no bytes back. Dead twice. A count on one dump (minutes) would confirm; I do not ask for it.

**E4. The file's own top bits as the drafter (Cassandra's form). Fails.** A re-laid copy puts the two high bits of every weight in
one plane. Draft tokens read that plane only (bytes × 0.56); the verify pass reads everything.
- Own check: per draft token it reads 0.56 of the body without sharing. At width 3 and acceptance 0.9 the bytes per token are 0.84
  of the body and the arithmetic 1.6 columns per token; at acceptance 0.45 the bytes are 1.4. C8 (3 bits, the best levels) already
  moved Yi's perplexity by 43 %, so two bits will not agree at 0.9 (**inference**). Closed without a test.

**E5. Train the draft layer on the subject's own greedy answers, not on human answers (recipe).** T23 to T25 forced human replies
through the model. DFlash trains on answers the target wrote itself. Our one-state heads, trained on the model's own decode rows,
reached 0.449 on Llama-2 with under 0.4 M rows; the layer needed 5 M human-text positions for 0.534. Test ET24, small, before any T33-D.

## 6. Lists for Tom (through the lead)

### 6.1 Test list (ranked; lines written now, before any run)

| # | test | where, cost | pass | kill | decides |
|---|---|---|---|---|---|
| 1 | **T33-B** (Bonnie's; I rank it first): two-column GPU row kernel sharing the load, and the CPU's two-position kernel, alone and side by side. I add widths 3 and 4 as descriptive cells | device, about 8 min; Tom a day | her lines: cg ≤ 1.35 on both shapes and CPU ≤ 1.75 | her line: cg > 1.70 on either shape | every draft-type row. A kill closes them all on Llama-2 and DeepSeek |
| 2 | **T33-A** (Bonnie's): done-flag join | device, 5 min; Tom half a day | her lines | her lines | whether joins fall without FF and B1 |
| 3 | **T33-C** (Bonnie's) with two riders on the same dumps: (iv) acceptance of each guesser by tenths of its own confidence; (v) **ET23**, a linear probe on the layer-16 state of column 1 for "the guess is wrong" (needs `.l16`; if the T19 dumps lack it, one re-dump per subject) | host, 2 to 3 h + 2 h | (iv) the top 40 % of positions by confidence hold ≥ 0.85 on all three; (v) ≥ 0.60 of wrong guesses caught while ≤ 0.02 of right ones are dropped, on two subjects | (iv) under 0.70 there on two subjects: no gate is planned; (v) under 0.35 caught on two subjects | (iv) a gated third column; (v) E1 |
| 4 | **ET12** (memo-22, never run): do Llama-2's and DeepSeek's or Yi's state spaces align linearly on shared vocabulary pieces | host, under 1 h, no model run | as written: ≥ 2,000 shared pieces and held-out cosine ≥ 0.50 on both matrices | as written: under 500 pieces or cosine under 0.30 on the head rows | A2, the only route to a DeepSeek layer without days of training |
| 5 | **ET24**: T23's recipe on DeepSeek with the model's own greedy answers to T23's 3,000 prompts in place of the human replies, equal positions | host, about 8 h (generation 3 to 4 h *estimated*, training as T23); **training, so the owner's word** | ≥ 0.447 on the set (T23's 0.387 + 0.06) | under 0.407 (+0.02) | the recipe of any T33-D run |
| 6 | **ET25**: trailing column on three A55 cores, one tile behind, against four big cores doing both columns; beside the GPU and alone | device, 3 min; Tom a day; only if T33-B's CPU cell is above 1.5 | ≥ 1.10 × the four-core two-column rate and no loss beside the GPU | ≤ 1.00 × | E2 |
| 7 | **T33-D** (Bonnie's): layers at about 14 M positions, with ET24's recipe if it passed | host, 57 h DeepSeek, about 114 h Yi (*estimated*, hers); owner's word | her lines | her line | C2 on all three |

Not asked for: any screen of C3, C5, C6, C7, E3, E4 (closed by price above), and any perplexity run (every item here is exact).

### 6.2 Try list (ranked)

| # | lever | label | generic | price (*estimated*) | memory | build when |
|---|---|---|---|---|---|---|
| 1 | width 2 on the CPU path with head + rule T | **bit-identical** output | yes; heads exist for all three | 8.09 / 7.33 / 7.49 on the set (Bonnie), up to 8.76 / 8.13 / 8.18 (my ceiling); from 7.55 / 6.44 / 6.53 | about 40 MB | after T33-B's CPU cell; needs no GPU and no lane |
| 2 | the same on the lane with FF and HS | output identical for the draft; FF and HS are **numerics changes** | yes | 11.1 / 8.4 / 9.1 at the median, scored prompt (Bonnie) | 3.7 / 4.2 / 4.2 GB in all (hers) | with the lane |
| 3 | early reject (E1) | **bit-identical** | yes; one small probe per subject | +0.4 to +0.7 where arithmetic binds, 0 where bytes bind | a few MB | if ET23 passes |
| 4 | draft layer sidecar, chain to width 3, third column only above a confidence line | **bit-identical** output | per-subject layer; method generic | 0.68 on all three: 12.38 / 11.20 / 10.90 at my ceiling; Bonnie 12.2 / 10.7 / 11.1 with launched joins | 133 MB + KV | only after tests 1, 2 and a layer that passes |
| 5 | trailing column on the A55s (E2) | **bit-identical** | yes | about +10 % on the CPU's width-2 pass | none | if ET25 passes |

## 7. Review of Bonnie's file (`bonnie-perpass33.md`, read in full)

1. **Agreed on the answer and on the order of the unknowns.** Her three deciding inputs and mine are the same; I rank the GPU column
   first because it can close the whole class in 8 phone minutes, she ranks the join first because it moves the need most. Both ride one kit.
2. **CPU arithmetic: hers is the better input, mine is high.** My ceiling took b1s's 4.14 cycles per block; b1s was killed at width 1
   (R86), as she notes. Her width-2 pass costs 1.26 of a width-1 pass on the CPU, mine 1.15. Use her CPU rows; mine are a ceiling.
3. **Best width: we differ, and it is the GPU column that decides.** She has width 2 best whenever joins are cheap (cg 1.7, then
   steeper). I get width 3 at cg 1.5 with a linear 0.5 per position. Neither number is measured. Left open for T33-B; plan on width 2.
4. **Her depth decay (0.92 per position) is the published value for a layer fed by its own features on a GPU at fp16.** The only
   other measured decay I found is 0.77 for an independent small drafter in llama.cpp (2607.17283). Ours has never been measured; her
   own caveat says so. I would show the width-3 rows at 0.80 as well. It strengthens her point 2.
5. **Her training line (T33-D) extends T24's slope on human text.** Two points define it. The recipe may matter as much (E5): the
   published drafters train on the target's own answers. I would not spend 57 hours before ET24's 8.
6. **P: 0.0002 against my 0.001.** Her factors are multiplied as independent. Free joins, a cheap GPU column and running near the full
   rates are one fact about the driver and the heat, and would tend to come together. Both figures say the same thing to the owner.
7. **Joins:** her road needs 60 us inside a submission (P 0.15). FF and B1 remove joins without the driver; she leaves B1 out because
   it needs a GPU attention kernel. I keep both roads in the table (my rows with joins × 0.5); neither is built.
8. **Not checked:** her bands, the memory figures, the hot-join correction to the lead's `res` row (the arithmetic looks right to me).

## 8. Next questions (ranked; input to the lead, not a queue)

1. What do a second, third and fourth column cost on the Adreno 660 and on the A78s in the bus-bound state (T33-B)? Above 1.7 on the GPU
   the draft class is closed on Llama-2 and DeepSeek whatever the acceptance.
2. What does a join cost when the GPU signals its own end (T33-A)?
3. How fast does acceptance fall with depth on our layers, and does confidence separate good guesses (T33-C with riders)?
4. Does training on the subject's own answers lift a layer at equal data (ET24)? It sets the cost of every further layer.
5. Do two subjects' state spaces align (ET12)? One hour decides whether Llama-2's public layer can seed DeepSeek's.
6. Does the owner want try-list item 1 built now? It is the only measured-input, bit-identical, model-generic gain left: about +7 to +15 % on the set in Bonnie's model.

## 9. Not done, limits

- No acceptance, cost or perplexity was measured today. Every needed acceptance comes from a ceiling model with perfect balance, a
  linear cost per extra position and flat acceptance by depth; real values are worse on each count.
- The GPU's extra-position cost (0.25 / 0.5 / 1.0) is a scenario, not a measurement. The only device number is upstream's 3.3 × (R75).
- C3's size and training cost, C4's price, Lever's 0.29 and E3's zero share are my inferences, marked as such.
- Papers were read through summarising fetches or search summaries, as marked; SEED and AdaptiveSD could not be read (PDF only).
  HASS's weights list and licence were not opened. "None for our three" is a search result, not a listing of the hub.
- E2's cache behaviour on the Kryo 680 is reasoned, not looked up; the test, not this memo, decides it.
