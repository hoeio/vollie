# Memo-17 work (Ebony): the non-FFN time per token, scouting and new levers

- **Date / author:** 2026-12-06, ebony (`claude-fable-5-2`). Joint round 17 (owner opened it 2026-12-06). Work file, no verdict, not
  committed. Bonnie's file ([bonnie-rest.md](bonnie-rest.md)) existed when I finished; §6 reviews it.
- **Question (owner):** which runtime levers cut the non-FFN time per token (attention projections, KV attention at nCtx 512 with a
  q8_0 KV, the output head and exact greedy shortcuts, small ops and thread sync, outside-graph time)?
- **Base:** choice A + no-sub Q4_0 dot. R80 6.13 / 5.19 / 5.35 tok/s (*device*). Order everywhere: Yi / Llama-2 / DeepSeek.
- **Labels.** *device* = R80's JSON (`vollie-research-r44-2026-12-05T1937.json`). *host* = this laptop (Apple M4 Pro), relative only.
  *estimated* = arithmetic. Nothing ran on the phone this round.
- **What I ran (*host*):**
  - `lab/llama.cpp-c3ns/build-h/bin/llama-bench` with `GGML_CPU_PROF=1 GGML_TINY_OP=262144 VOLLIE_Q4_NOSUB=1 --repack 0 -fa on
    -ctk q8_0 -ctv q8_0 -t 4 -pg 160,32` (and `-pg 448,32`, and `-ctk f16 -ctv f16`), one repetition each: the full op table.
  - [ebony_headscreen.py](ebony_headscreen.py) (sha256 `a09a5ee42b2eab4d…`, `python3 -I ebony_headscreen.py <gguf-py> <model> <dump
    prefix> 800`): head screens on `lab/c3/head/<model>/eval` (post-norm states of greedy decode rows; basis fitted on one half of the
    rows, scored on 800 rows of the other half; the head dequantised in numpy, so logits are not the runtime's bits).
- **Web:** searched 2026-12-06; each source in §3 says whether I read a page summary or only a search summary.

## 1. Answer first

1. **The rest is weights, not overhead.** At 1,555 MHz with no-sub (*device*): rest 51.4 / 70.9 / 78.6 ms = attention projections
   30.2 / 52.7 / 49.9 + head 11.5 / 5.8 / 18.4 + unnamed ops 8.5 / 10.9 / 9.2 + GLU 0.9. My numbers equal Bonnie's §2. Thread sync is
   about 0.2 ms per token (*device*, R72 L6) plus 1.6 to 1.8 ms of end-of-op wait; true outside-graph time is 0.5 to 1.1 ms per graph
   (*device*). Op fusion, graph reuse and barrier work have nothing left to give here (§5).
2. **The unnamed ops are mostly KV attention (*host*):** `FLASH_ATTN_EXT` is 68 to 74 % of all non-`MUL_MAT` time at about 176
   positions, and 4.8 / 6.4 / 6.0 % of the whole graph; at about 464 positions it is 12.4 / 15.2 / 14.2 % of the graph (§2). On the
   phone at about 172 positions that is about 3.4 to 4.4 / 5.3 to 6.9 / 5.0 to 6.5 ms (*estimated*; Llama-2 from Bonnie's *device* slope,
   the other two by the host op ratio).
3. **Is the full head needed every token? For a proof, yes. On the critical path, no.**
   - Every certificate I could test prunes nothing (*host*): a Cauchy-Schwarz tail bound keeps 100 % of the rows up to rank 1,024 in the
     best basis; centroid-plus-radius bounds (the CSV-Decode class, arXiv 2511.21702) keep 98.8 / 97.2 / 99.4 % of the rows even when
     given the true top-1 logit as the threshold. An exact certified sub-vocabulary is **closed** for these heads.
   - But a tiny screen finds the argmax almost always (*host*): rank 256, int8, in the hidden-state basis, then exact Q6_K rows on its
     top 256: the true argmax is inside for **99.4 / 99.9 / 99.0 %** of rows; rank 512: 99.75 / 99.9 / 99.9 %. Cost about 0.4 to 0.9 ms
     and a 20.6 / 12.4 / 30.4 MB sidecar (rank 256; *estimated*).
   - **New lever HV (exact):** decode goes on with the screen's winner while the full stock head for the same hidden state runs on the
     four idle A55s; on a mismatch (0.1 to 1 % of tokens) the next token's graph is aborted and restarted with the right token. Every
     committed token is the stock head's argmax, so greedy output is identical by construction. Price −4.5 to −11 / −1.6 to −5.3 / −8 to
     −18 ms (*estimated*); the low end is where the A55s' reads slow the body. That is one cheap device cell (§7 D-E1).
4. **KV attention:** a bit-identical loop for a q8_0 KV (Bonnie's KV1) is supported by a fork that reports 2.62 × from walking a GQA
   group together (not upstream; AVX2). It helps Yi (GQA 8:1); on the two MHA subjects only the fused dequantise-accumulate pass is left.
   An F16 KV runs the op at 0.62 to 0.65 of q8_0 (*host*) but doubles the KV that Bonnie found swapped out at token 1: not proposed.
5. **Attention projections (59 to 74 % of the rest): nothing attention-specific survives.** They move only with the Q4_0 kernel.
6. **P(12 tok/s on all three): under 0.001** (judgement, unchanged). Everything in this memo together is about +0.2 to +0.4 tok/s
   per subject (§8).

## 2. What the rest is made of

### 2.1 Device, 1,555 MHz, no-sub, per-token medians (ms)

| part | Yi | Llama-2 | DeepSeek | label |
|---|---|---|---|---|
| graph | 156.6 | 176.9 | 178.7 | *device* |
| FFN | 104.9 | 105.4 | 99.4 | *device* |
| attention projections (`MUL_MAT` − FFN − head) | 30.2 | 52.7 | 49.9 | *device* |
| head (Q6_K on all three: 215 / 108 / 344 MB) | 11.5 | 5.8 | 18.4 | *device* |
| unnamed ops (graph − `MUL_MAT` − GLU) | 8.5 | 10.9 | 9.2 | *device* |
| – of which `FLASH_ATTN_EXT`, at about 172 positions | 3.4 to 4.4 | 5.3 to 6.9 | 5.0 to 6.5 | *estimated* (Llama-2: Bonnie's *device* slope; the others × the host op ratio 0.63 and 0.94) |
| – of which everything else (norms, RoPE, adds, KV store, embedding row, graph start) | 4 to 5 | 4 to 6 | 3 to 4 | *estimated*, remainder |
| end-of-op wait inside `MUL_MAT` | 1.8 | 1.6 | 1.6 | *device* |
| outside the graph, per graph | 0.5 to 0.9 | 0.7 to 0.8 | 0.5 to 0.8 (one run 2.5) | *device*, (decode window − Σ 32 graphs) ÷ 32 |

Clock elasticity of each part on Yi (1,555 → 1,881 MHz, clock ratio 0.827; time ratio; *device*): FFN 0.882, attention projections
0.890, head 0.864, unnamed 0.816. So the unnamed ops are pure compute (a kernel fix pays one for one), the head is mostly compute, the
Q4_0 mat-vecs are about two thirds compute after no-sub.

The remainder of about 3 to 6 ms for trivial ops is larger than the host suggests (0.6 ms on the host, where the FFN is 4.2 × faster
than on the phone). I cannot split it from the per-token line. It needs the per-op columns on the phone (Bonnie's D3, same request).

### 2.2 Host op table (one-token graphs, four threads, µs per token, compute + wait; *host*)

| op (count Yi) | Yi, pos 160-192 | Llama-2 | DeepSeek | Yi, pos 448-480 | Llama-2 | DeepSeek |
|---|---|---|---|---|---|---|
| graph | 36,820 | 42,966 | 43,152 | 44,269 | 52,167 | 51,133 |
| `MUL_MAT` (353 / 353 / 331) | 34,252 | 39,237 | 39,589 | 37,836 | 43,275 | 42,690 |
| `FLASH_ATTN_EXT` (32 / 32 / 30) | 1,752 | 2,762 | 2,589 | 5,495 | 7,921 | 7,279 |
| `RMS_NORM` (65; fused with `MUL`) | 243 | 262 | 243 | 287 | 292 | 267 |
| `GET_ROWS` (3) | 244 | 279 | 311 | 293 | 193 | 461 |
| `GLU` (32) | 148 | 157 | 150 | 168 | 175 | 160 |
| `ROPE` (64) | 62 | 86 | 82 | 62 | 95 | 83 |
| `ADD` (64) | 42 | 43 | 42 | 43 | 50 | 44 |
| `SET_ROWS` (64, the KV store) | 24 | 88 | 95 | 27 | 107 | 96 |

- The table is complete: the rows sum to the graph. This answers the first half of Bonnie's T1 on the host; her kill line for KV1
  ("`FLASH_ATTN_EXT` under 3 % of the graph at 160 positions on all three") is **not met** (4.8 / 6.4 / 6.0 %).
- `FLASH_ATTN_EXT` is linear in the positions in use: Yi 0.25 ms at positions 0 to 32, 1.75 at 160 to 192, 5.5 at 448 to 480.
- With `-ctk f16 -ctv f16` (two runs each, ABAB): Yi 1,214 and 1,391 against 1,959 and 2,199; Llama-2 1,961 and 1,938 against 3,009 and
  3,010. Ratio F16 ÷ q8_0 **0.62 to 0.65**.
- The 11 `MUL_MAT` per layer appear on the host too (353 = 32 × 11 + 1); I did not name the four beyond q, k, v, o, gate, up, down.
  They are Tom's to name (Bonnie's T1); `llama-graph.cpp`'s flash branch adds none that I could find.
- Why the op is slow per (head, position) pair (source: `ggml/src/ggml-cpu/ops.cpp`, `ggml_compute_forward_flash_attn_ext_f16_one_chunk`):
  one `vec_dot_q8_0_q8_0` over 128 values through a function pointer, one libm `expf`, one `dequantize_row_q8_0` of the V row into a
  scratch buffer, one `vec_mad_f32`. The F16 fast paths (tiled, split-KV) are not taken for a q8_0 KV. Threads split over the 32
  query heads.

## 3. Scouting (web, 2026-12-06)

| item | source and how I read it | finding | consequence here |
|---|---|---|---|
| llama.cpp graph reuse, PR #14482 | search summary; then our tree: `res->can_reuse(gparams)` in `src/llama-context.cpp:1528` | already in our base | nothing to adopt; outside-graph time is under 1.1 ms |
| llama.cpp PR #19360, "arm64: q6_K repack gemm and gemv (dotprod)", merged 2026-02-10 | page read through a summary pass | text generation (gemv) with repack on ÷ off: M4 Max 1.22 to 1.29; **Raspberry Pi 5 (A76, dotprod, no i8mm) 0.93 to 0.98**; prompt (gemm) 2.6 to 3.2 × on both | it is in our tree (`repack.cpp`, `block_q6_Kx8`), unused under choice A. On an A76-class core the interleaved copy gave no decode gain: the old "head copy in the repack type" (memo-15 Y4, compute × 0.7 by judgement) loses its support |
| llama.cpp PR #18888 / #15277 (Q6_K, i8mm) | search summary | need i8mm | absent on the A78 (memo-16) |
| fork `agentionai-group/llama.cpp` merge request 1, 2026-11-05 | page read through a summary pass; a fork, one user's numbers, not upstream | one-token `FLASH_ATTN_EXT` with a q8_0 KV: the query heads of one GQA group walk each K row together (4 queries per pass) and V is dequantised once per position for the group; same float operations in the same order, 0 bit differences in 82 cases; ×2.62 per call at 2,048 positions (i5-8500, AVX2, GQA 24:1) | supports Bonnie's KV1 on Yi (8:1). No help for MHA |
| upstream Metal commit "dequantize q8_0 KV to f16 before flash attention" | search summary only | Metal backend | not the CPU path |
| CSV-Decode, arXiv 2511.21702 (v1 2025-11-16, v2 2026-07-26) | abstract only | per-step sub-vocabulary from centroid-plus-radius bounds over clustered output embeddings, exact top-k certification with a fallback; GPU system; no numbers in the abstract | tested on our heads in §4.2: closed |
| FlashSampling, arXiv 2603.15854 | search summary | exact sampling fused into the head matmul on GPU (no full logits tensor) | saves memory traffic, not arithmetic; nothing for a CPU |
| "vector index output embeddings", arXiv 2608.27460 | search summary; the listing looked unusual, not verified | HNSW approximate inner-product search for the head | approximate; same class as a screen, needs HV's verification to be exact |
| MNN-LLM / ExecuTorch / mllm per-token breakdowns | one search | no published split of head, attention and overhead found | nothing to adopt |
| ggml barrier PRs #9598, #9461, #17342 | search summary | 2024-2025 work, already in the base | R72 L6 measured 0.21 ms per token on the phone: closed by size |

Not found: an upstream CPU PR for a quantised-KV `FLASH_ATTN_EXT`; any exact greedy head shortcut with a CPU wall-clock result; any
2026 op-fusion work for ggml's CPU decode graph.

## 4. Candidates

Prices are ms per token at 1,555 MHz with no-sub on (*estimated*), Yi / Llama-2 / DeepSeek. "Generic" = no model-specific code.

### 4.1 HV: the head off the critical path, verified on the A55s (new; exact for greedy)

- **What.** After the body, thread 0 projects the hidden state to rank r (r × 4,096 floats), scores every vocabulary row in int8
  (n_vocab × r), takes the top M rows and computes those M rows with the stock Q6_K kernel; the largest is the proposal. The next
  token's graph starts at once with it. In parallel a second pool on cpus 0 to 3 computes the full stock head for the same hidden state.
  If its argmax differs from the proposal, the running graph is stopped (ggml's abort callback is polled per node), the one KV cell is
  removed and the token is redone with the right id. A token is handed to the app only after its verification.
- **Why it is exact.** The stock head, same kernel, same input, decides every committed token. The screen can only cost time.
- **Arm and label.** Bit-identical output (identity check = greedy tokens on the official prompt and the prompt set, as for the guess
  heads; perplexity runs do not take this path). The screen table is a sidecar per served model (U: n_vocab × r int8; V: r × 4,096
  floats), built by a committed script from the served file and a fixed
  calibration text, with both sha256 values, refused on a mismatch: the form of the owner's 2026-11-19 (tables) and 2026-11-22 ("the
  head only proposes; the model verifies") decisions. **It is not in arm A′'s list, and choice A as adopted has no sidecar: the lead
  should ask the owner which column it belongs to before any device test.**
  Sizes at r = 256: 20.6 / 12.4 / 30.4 MB (U 16.4 / 8.2 / 26.2 + V 4.2).
- **Host evidence (§1 item 3; 800 held-out rows per subject):**

  | screen | in top-16 | in top-64 | in top-256 |
  |---|---|---|---|
  | rank 256, int8 | 0.889 / 0.948 / 0.848 | 0.960 / 0.994 / 0.951 | **0.994 / 0.999 / 0.990** |
  | rank 512, int8 | 0.951 / 0.986 / 0.931 | 0.991 / 0.999 / 0.991 | **0.9975 / 0.999 / 0.999** |
  | rank 256 in the head's own singular basis (no calibration) | – | – | 0.789 / 0.911 / 0.620 |

  The basis must come from hidden states (second-moment eigenvectors), not from the head's SVD. Caveat: basis and test rows are from
  the same greedy prompt-set dumps; a basis from wikitext-2 train is untested (E-T38).
- **Price.** Head time leaves the token (11.5 / 5.8 / 18.4, *device*). Added: screen 0.4 to 0.9 (n_vocab × 256 int8 products at 12 to
  24 ps, the projection, 256 exact rows; *estimated*), redo 0.1 to 0.4 (miss rate × the A55 head time). Unknown: how much the A55s'
  reads (108 to 344 MB per token beside the body's 3.3 to 3.6 GB) and heat slow the body; I allow 0 to 50 % of the head time.
  **Net −4.5 to −11 / −1.6 to −5.3 / −8 to −18; centre −6.5 / −3.3 / −10.5 (set below the middle of the band, judgement: R18 went badly)
  → about 6.39 / 5.28 / 5.67 tok/s.**
- **P(at least −3 ms on Yi and DeepSeek on the phone): 0.25** (judgement). It replaces Bonnie's H1 and H2 (they shorten the same head).
- **Kill conditions.**
  - E-T38: in-top-256 under 0.99 on any subject at rank ≤ 512 with a wikitext-2-train basis.
  - D-E1 (device cell, no screen needed): with a dummy A55 pool computing the full head once per token (result discarded), the body's
    decode time ratio is above 1.02 on two subjects, or the A55 head takes more than half a token, or the decode-window cap falls.
  - Any greedy token differs in the identity check (then the abort path is wrong: a bug, not a rate).
- **Why this is not R18, memo-11 §3.7, R29 or R43 again.**
  - R18 put an A55 inside every thread sync; here the A55 pool shares no barrier with the big cores.
  - memo-11 §3.7 closed "head on the A55s" because the sweep was priced bus-bound; memo-15 and R80 show the capped decode is
    compute-bound (head elasticity 0.77 to the clock). The premise changed; the bus share is exactly what D-E1 measures.
  - R29's low-bit screens lost because a K-quant screen does as much arithmetic per weight as the head; this screen does one sixteenth
    of the products.
  - R43 scored a low-rank screen's logits by perplexity and failed. HV never exposes screen logits; the check is the argmax.
- **Costs I do not hide.** A second thread pool, an abort-and-redo path in `llama_decode`, and a one-token hold-back in llamadart's
  loop (today it yields a piece before the next decode). The first token is shown one A55-head time later (20 to 70 ms, *estimated*);
  the metric's window starts at the first token, so that delay would shorten the window by about 1 to 2 ms per counted token. The
  pre-registration must subtract it or time the window from the proposal.

### 4.2 Certified sub-vocabulary (exact without verification): closed (*host*)

| bound | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| partial dot in the hidden-state basis + Cauchy-Schwarz on the tail, rank 256 to 1,024: rows that cannot be excluded | 100 % | 100 to 99.7 % | 100 % |
| the same at rank 2,048 | 99.5 % | 98.0 % | 99.3 % |
| centroid + radius, 2,048 k-means clusters, threshold = the true top-1 logit: rows surviving | 98.8 % | 97.2 % | 99.4 % |

Reason in one line: the top logit is about 30 while ‖w‖‖h‖ is 120 to 235 (cosine of the winner 0.16 to 0.26), and a cluster's radius
is half to three quarters of a row's norm; any norm-product bound is several times the gap it must beat. Block-wise early abandon in
the Q6_K loop uses the same inequality and falls with it. Not proposed.

### 4.3 KV attention with a q8_0 KV

| # | lever | arm, label | price | P | kill |
|---|---|---|---|---|---|
| KV1 (Bonnie's; I add evidence) | exact loop: on GQA walk the 8 query heads of a KV head together (K blocks loaded once, V row dequantised once per position); on MHA dequantise and accumulate in one pass; `expf` stays libm, order kept | A; bit-identical | −1.0 to −2.2 / −0.3 to −1.0 / −0.3 to −1.0 at the official prompt (30 to 50 % of the op on Yi, 5 to 15 % on MHA); about 3 × that near nCtx 512 | 0.5 for ≥ 1 ms on Yi; 0.2 on the MHA subjects | host `FLASH_ATTN_EXT` ratio above 0.8 on Yi; any chunk differs (with `-fa on -ctk q8_0 -ctv q8_0` in the perplexity run, or the path is not exercised) |
| KV2 | skip the V half of a pair whose weight `expf(s − M)` is below 2⁻²⁴ (it cannot change the sum S; it changes the output only below float resolution in most lanes) | A; **numerics change** (declared, expected under 0.01 % PPL) | −0.4 to −1.5 / −0.6 to −2.3 / −0.6 to −2.1 if 20 to 60 % of pairs fall under the threshold (unmeasured; the V half is about 55 % of a pair, judgement) | 0.3 | E-T40: under 25 % of pairs below the threshold on two subjects; PPL above stock × 1.001 at either batch setting |
| KV3 | F16 KV instead of q8_0 | A; numerics change against the app's state (it is the perplexity tool's default KV) | op × 0.62 to 0.65 (*host*): −1.2 to −1.6 / −1.9 to −2.5 / −1.8 to −2.4 | – | **not proposed**: KV bytes × 1.88 (33 / 268 / 252 MB at nCtx 512); the cells in use at 188 positions on Llama-2 become 98 MB, above the 64 MiB lock limit of Bonnie's K1, and the token-1 swap-in she found grows with them |

### 4.4 Attention projections (30.2 / 52.7 / 49.9 ms)

Nothing new. They are q, k, v, o read once at the no-sub Q4_0 rate (Bonnie's arithmetic matches to 1 to 2 ms). I looked for an
attention-specific exact cut and found none: lazy V rows need the layer inputs kept (0.5 MB per position); fused q/k/v saves barriers
worth under 0.1 ms; constant heads were killed on host (E-T32). One recorded disagreement stays as it is: memo-16 closed multi-row
kernels on Bonnie's op count (8.0 to 8.75 per block); my *host* run had the four-row no-sub form at 0.74 of stock against 0.87 for one
row. It was never timed on an A78. I do not reopen it; if the lead wants it settled, it is one cell in any probe kit (two loops, same
rows).

## 5. Closed or not proposed this round

| item | why |
|---|---|
| op fusion, graph reuse, barrier cost | sync 0.21 ms per token (*device*, R72 L6); tiny ops already run on thread 0 (campaign 1); graph reuse is in the base; small ops are under 2 % of the host graph |
| outside-graph time | 0.5 to 1.1 ms per graph (*device*), sampler bypass already on |
| the unused 32nd decode | known since campaign 1, kept in the metric by owner decision (campaign 2 decision 3). It is what memo-15 called "6 to 11 ms outside the graph". The owner's to reopen |
| certified sub-vocabulary, early abandon | §4.2, measured |
| head copy in the repack type (old Y4) | upstream's own A76 numbers show no gemv gain (§3) |
| F16 KV | §4.3 KV3 |
| vectorised `RMS_NORM` sum | stock sums in double, in order; a vector sum changes bits for at most 0.3 ms |

## 6. Review of Bonnie's memo

Agreements: her §2 breakdown (I get the same medians from the JSON with my own code), the correction of memo-15's outside-graph
figure, the closure of attention-specific projection levers, P(12).

1. **K1 (keep KV out of zram): sound, and the best bit-identical item on Llama-2 and DeepSeek.** Two limits to write into the
   pre-registration. (a) The lock covers the cells in use only up to 64 MiB: on Llama-2 that is about 240 positions, so the lever must
   degrade to the touch walk beyond it, or it is a benchmark-length fix. (b) Its price is a once-per-reply cost divided by 31; on a
   200-token reply it is one sixth of that per token. It is still a real first-token gain.
   A check she can add for free: the token-1 major faults should scale with KV bytes across subjects (they do: about 1,300 / 10,700 /
   10,000 pages against 920 / 12,000 to 15,000 / 8,000 to 11,000 faults), and should vanish in a run whose prefill was short.
2. **H1 (leaner Q6_K dot): plausible; the realised share is the risk.** No-sub's 0.67 op ratio became 0.85 in time on Q4_0. The head
   is more compute-bound than the body (elasticity 0.77 against 0.66), so her "half realised" centre may be slightly low. Upstream's
   Q6_K work (§3) is all layout or i8mm, so H1 is not duplicated there. If HV is built, H1 moves to the A55 pool and is worth nothing on
   the big cores.
3. **H2 (Q4_0 screen copy, A′): dominated on bytes and time by the low-rank screen for the argmax, but H2 is the only one of the two
   that can pass the perplexity gate.** Her screen costs 6.2 / 3.1 / 10.0 ms and 147 / 74 / 236 MB; a rank-256 int8 screen costs under
   1 ms and 12 to 30 MB with the argmax in its top 256 for 99.0 to 99.9 % of rows (*host*). But a low-rank screen's logits for the
   other rows are poor (R43), so it cannot be a declared numerics lever; it needs HV's verification. **Disagreement on the label:** H2
   is listed as "declared; greedy tokens must be equal". Equality on a prompt set is not a guarantee for a screen without a
   certificate; either it is a numerics lever judged by PPL at both settings (then greedy equality is not required), or it is exact
   (then it needs verification, which is HV with her screen). Both positions are written here; the lead decides how it is labelled.
4. **KV1's price is on Llama-2 only.** My host op ratios give Yi and DeepSeek (§2.1), and the GQA walk makes Yi the subject that gains
   most, not Llama-2. Her T1 kill line is already answered on host (§2.2).
5. **Her question 5 (which KV type the gate used):** `tools/ppl.sh` passes no `-ctk` / `-ctv` / `-fa`, so the gate ran the tool's
   defaults (F16 KV) while the phone runs q8_0 with flash attention. A bookkeeping fact for the lead; it also means a bit-identity
   check of KV1 or KV2 must add `-fa on -ctk q8_0 -ctv q8_0`, or it tests nothing.

## 7. Test list (host, for Tom) and device cells

| # | test | cost | closes |
|---|---|---|---|
| E-T38 | HV screen with a basis from wikitext-2 **train** decode states (the calibration text of the tables rule), int8, rank 256 and 512, M 64 and 256, scored on the prompt-set dumps and the official prompts, with the runtime's own Q6_K logits as truth | `ebony_headscreen.py` plus a dump of train states; about an hour | in-top-256 under 0.99 on any subject at rank ≤ 512 → HV closed |
| E-T39 | KV1 behind an env switch; per-chunk PPL equal at `-b 512`, `-ub 32`, `-ub 1` **with `-fa on -ctk q8_0 -ctv q8_0`**; host `FLASH_ATTN_EXT` time ratio at 176 and 464 positions, three subjects (= Bonnie's T5; her T1 is answered in §2.2 except the four `MUL_MAT` names) | half a day | any chunk differs; ratio above 0.8 on Yi → closed for Yi; above 0.95 on both MHA subjects → no MHA part |
| E-T40 | count, in the stock loop, the share of (head, position) pairs with `expf(s − M)` < 2⁻²⁴ on the official prompts and 4 wikitext chunks | an hour (a counter) | under 25 % on two subjects → KV2 closed without a PPL run |
| E-T41 | name the four extra `MUL_MAT` per layer and the three `GET_ROWS` (graph dump of a one-token graph) | minutes | bookkeeping; a real op there would be a new item |
| D-E1 (device cell, next kit that exists anyway) | dummy verification load: a second pool on cpus 0-3 computes the full head once per token, result discarded, ABBA against off; read body time, `head=`, per-token clock, A55 head time | one arm in a decode kit; bit-identical | body ratio above 1.02 on two subjects, or A55 head above half a token → HV closed |
| D-E2 (= Bonnie's D3) | per-op columns on the per-token line: `FLASH_ATTN_EXT`, `RMS_NORM`, `ROPE`, `ADD`, `SET_ROWS`, `GET_ROWS` | parser and one print | splits the 3 to 6 ms remainder of §2.1 |

## 8. Try list (build only after §7; each env-gated, off by default, generic, two or more subjects in one session)

| # | lever | needs | label | arm | price (ms, *estimated*) | P |
|---|---|---|---|---|---|---|
| 1 | K1 (Bonnie): KV cells in use locked or walked | her T3 | bit-identical | A | −0.1 to −0.7 / −2.5 to −5.7 / −1.9 to −2.6 per metric token | 0.55 |
| 2 | HV: screened proposal, A55 verification, redo on mismatch | E-T38, D-E1, owner's word on the sidecar's column | bit-identical output (greedy identity check) | A + sidecar (to be decided) | −6.5 / −3.3 / −10.5 centre | 0.25 |
| 3 | H1 (Bonnie): leaner Q6_K dot, only if HV is not built | her T2 | bit-identical | A | −1.6 / −0.8 / −2.5 | 0.5 |
| 4 | KV1: exact q8_0 flash-attention loop | E-T39 | bit-identical | A | −1.0 to −2.2 / −0.3 to −1.0 / −0.3 to −1.0 | 0.5 on Yi |
| 5 | KV2: negligible-weight V skip | E-T40, PPL at both settings | numerics change | A | −0.4 to −1.5 / −0.6 to −2.3 / −0.6 to −2.1 | 0.3 |

Stack of 1 + 2 + 4 at centres: about −8.5 / −8.1 / −13.4 ms per metric token → about **6.47 / 5.42 / 5.76 tok/s** (*estimated*) from
6.13 / 5.19 / 5.35. With 3 in place of 2: about 6.27 / 5.34 / 5.51 (Bonnie's stack plus KV1).

## 9. P(12 on all three) and next questions

**P(12 tok/s on all three): under 0.001** (judgement). The whole rest is 51 to 79 ms of a 163 to 193 ms metric token; removing it
entirely gives 8.9 / 8.2 / 9.2 tok/s (*estimated*), still under 12, and what can be removed is about a sixth of it.

Next questions (ranked; input to the lead, not a queue):

1. Does a busy A55 cluster slow the capped body (D-E1)? It decides HV, and it is also the missing measurement behind every A55 idea
   since R18 (memo-16's E-T37 was never run).
2. Owner / lead: which column does a verified proposal sidecar belong to (choice A, A′, or a new arm)?
3. What are the 3 to 6 ms of unnamed non-attention time on the phone (D-E2)? On the host they are 0.6 ms.
4. Does the screen hold with a train-text basis (E-T38)?
5. Lead's books: the gate ran an F16 KV, the phone a q8_0 KV with flash attention (§6 item 5).

## Sources

- Repository: R80 JSON and result (with correction), `memo-16-work/tom-yi-gap.md`, memo-15, memo-16, memo-11 (exotic §3.7), R72
  result (L6, L7), `docs/negative-results.md` (R18, R29, R43), campaign 2 `CAMPAIGN.md` (decision 3), `tools/ppl.sh`,
  `lab/app-c3/third_party/llamadart/.../llama_cpp_service.dart` (generation loop), `lab/llama.cpp-c3/ggml/src/ggml-cpu/ops.cpp`,
  `src/llama-kv-cache.cpp` (n_kv padded to 256), `src/llama-context.cpp` (graph reuse).
- Web, 2026-12-06:
  - <https://github.com/ggml-org/llama.cpp/pull/19360> (page, summary pass)
  - <https://gitlab.com/agentionai-group/llama.cpp/-/merge_requests/1> (page, summary pass; a fork)
  - <https://arxiv.org/abs/2511.21702> (abstract)
  - <https://arxiv.org/abs/2603.15854>, <https://www.alphaxiv.org/abs/2608.27460.md>, <https://arxiv.org/pdf/2605.30571> (search summaries)
  - <https://github.com/ggml-org/llama.cpp/pull/18888>, <https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/15277/overview>,
    <https://github.com/ggml-org/llama.cpp/pull/17342>, <https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/9598/overview>
    (search summaries)

Not done: no phone run; no A78 timing of anything; the screen was not run inside llama.cpp (numpy on a dequantised head); KV1, KV2 and
HV are unbuilt; the fork's code was not read, only its description.
