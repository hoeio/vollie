# Memo-17 work (Bonnie): what the time outside the FFN is made of, and what cuts it

- **Date / author:** 2026-12-06, bonnie (`claude-fable-5-2`). Joint round 17 (owner opened it 2026-12-06). Work file, no verdict; not
  committed. Nothing ran on the phone or as a host benchmark this round.
- **Question (owner):** what makes up the non-FFN time per token on choice A (attention projections, KV attention at nCtx 512, the
  output head, norms / RoPE / elementwise, sampling and outside-graph time), and which bit-identical or in-budget runtime levers cut it?
- **Base:** choice A + the no-sub Q4_0 dot (adopted, R80). R80 medians 6.13 / 5.19 / 5.35 tok/s (*device*), i.e. 163.1 / 192.7 / 186.9 ms
  per metric token (*estimated*, 1000 ÷ tok/s). Order everywhere: Yi / Llama-2 / DeepSeek.
- **Labels.** Times read from `reports/device/vollie-research-r44-2026-12-05T1937.json` (sha256 `4b390705…d827`) are *device*; splits,
  prices and bands are *estimated* (arithmetic on *device* values) unless marked. Kernel op counts are read from the source of the r44
  tree (`lab/llama.cpp-c3r44`), not from the phone's binary.
- **Script:** [bonnie_rest.py](bonnie_rest.py) (`python3 -I bonnie_rest.py <json>`, sha256 `660b3799ad92…`). It reads the per-token
  `cpu-prof` lines of every valid gated run, tokens 2 to 32, keyed on the per-token A78 clock.

## 1. What the profile names, and what it does not

The per-token line (c1 token mode, R46 amendment 1) prints only: `us/token` (the whole graph on thread 0), `head` (the head's `MUL_MAT`),
`MUL_MAT` (all of them, compute + wait), `GLU`, and c3 0015's `ffn gate / up / down`. So four buckets can be read exactly:

- `ffn` = gate + up + down;
- `attn MM` = `MUL_MAT` − `ffn` − `head` (every other `MUL_MAT`: the q, k, v, o projections and anything else of that op type);
- `head`;
- `unnamed` = `us/token` − `MUL_MAT` − `GLU`: every op the line does not print.

What is in `unnamed` is known from the app, not from the line: the kit runs **flash attention with a q8_0 K and V cache**
(`patches/app-c3/0009-kit-r39-decode.patch`, the app's own setting). `FLASH_ATTN_EXT` is not a `MUL_MAT`, so **the KV attention itself
is in `unnamed`**, with the norms, RoPE, adds and the KV store. The line cannot split them (test T1).

One count does not add up: `MUL_MAT` is 11 per layer (353 = 32 × 11 + 1; DeepSeek 331 = 30 × 11 + 1). With flash attention on I can name
seven (q, k, v, o, gate, up, down). The other four cost at most 0.9 to 1.7 ms per token together (the remainder in §2), so they do not
move a price; Tom names them in T1.

## 2. Breakdown of the graph at 1,555 MHz (per-token medians, ms; *device* unless marked)

| part | Yi stock | Yi no-sub | Llama-2 stock | Llama-2 no-sub | DeepSeek stock | DeepSeek no-sub |
|---|---|---|---|---|---|---|
| tokens in the median | 82 | 131 | 186 | 186 | 115 | 155 |
| graph (`us/token`) | 179.6 | 156.6 | 204.1 | 176.9 | 204.3 | 178.7 |
| FFN | 122.8 | 104.9 | 123.7 | 105.4 | 115.9 | 99.4 |
| **rest = graph − FFN** | 56.8 | **51.4** | 80.2 | **70.9** | 87.4 | **78.6** |
| attn MM (q, k, v, o and other `MUL_MAT`) | 36.0 | 30.2 | 62.6 | 52.7 | 58.6 | 49.9 |
| head (Q6_K, 64,000 / 32,000 / 102,400 rows) | 11.5 | 11.5 | 5.8 | 5.8 | 18.5 | 18.4 |
| unnamed ops (KV attention, norms, RoPE, adds, KV store) | 8.4 | 8.5 | 10.9 | 10.9 | 9.3 | 9.2 |
| GLU | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 |

(Medians of parts do not sum exactly to the median of the whole.) Share of the no-sub rest: attn MM 59 / 74 / 63 %, head 22 / 8 / 23 %,
unnamed 17 / 15 / 12 %, GLU 1 to 2 %.

Readings:

- **Attention projections are the rest's largest part and they are the FFN's kernel.** Pricing q, k, v, o by their weights at `gate`'s
  no-sub rate (23.8 / 23.8 / 24.4 µs per million weights; `gate` no-sub = 34.3 / 34.6 / 32.9 ms over 1,443 / 1,443 / 1,353 M weights)
  gives 28.7 / 51.0 / 49.0 ms (*estimated*) against 30.2 / 52.7 / 49.9 measured; the remainder is 1.5 / 1.7 / 0.9 ms. Yi is 22 ms cheaper
  than Llama-2 only because its k and v are 4,096 × 512 (grouped-query attention). No-sub already cut this bucket to 0.84 to 0.85.
- **The head runs at one rate on all three: 43.9 to 44.0 µs per million weights** (11.51 ms ÷ 262.1 M, 5.77 ÷ 131.1 M, 18.44 ÷ 419.4 M),
  1.85 times the no-sub Q4_0 rate per weight at 1.46 times the bytes. No-sub does not touch it (Q6_K has its own kernel). It follows the
  clock almost fully (Yi 11.5 → 9.9 ms at 1,881 MHz, ratio 0.86 against 0.83), so it is mostly arithmetic, not bus.
- **Unnamed ops follow the clock** (Yi 8.4 → 7.0 ms at 1,881, ratio 0.83; DeepSeek 9.3 → 7.4) and are unchanged by no-sub: thread-0
  compute, not sync and not instrument cost (R73b: a profiled Llama-2 run 217 ms per token against 210 to 220 plain, same cap).
- **KV attention inside `unnamed`: about 5 to 7 ms on Llama-2 (*estimated*).** On Llama-2 (every token at 1,555, six runs per arm per
  position) `unnamed` grows by 31 (stock) and 40 (no-sub) µs per generated position; `attn MM` does not grow (slopes −3 and −66). At
  about 172 positions that slope is 5.3 to 6.9 ms of the 10.9; the constant 4 to 5.6 ms is norms, RoPE, adds, store and graph start.
  Yi's and DeepSeek's slopes are noise (2 to 5 runs per position per arm; −17 to +22 µs). At a full nCtx 512 the KV part would be about
  three times as large (*estimated*); the official prompt ends at 188 positions.

## 3. Run level: the metric's window (per metric token, ms)

`decodeTokensPerSec` = 31 ÷ (duration − ttft). In all 36 runs that window holds **32** one-token graphs (`c2-io decode_graphs=32`;
Σ of the 32 `us/token` values is within 22 to 40 ms of the window, one run 102 ms).

| item | Yi | Llama-2 | DeepSeek | label |
|---|---|---|---|---|
| outside the graph (sampler, detokenise, stream, Dart), per graph | 0.9 to 1.0 | 1.0 | 1.0 to 1.1 | *device* (window − Σ 32 graphs) ÷ 32 |
| of that, llamadart's `sample_ms` | 0.19 | 0.14 | 0.28 | *device* (run total ÷ 32) |
| one graph more than tokens counted (median graph ÷ 31), no-sub | 5.0 | 5.7 | 5.7 | *estimated* |
| first graph's excess over the median graph ÷ 31, stock / no-sub | 0.7 / 0.2 | 4.0 / 5.7 | 2.6 / 2.2 | *estimated* from *device* medians 22.5 / 7.7, 123.5 / 176.0, 81.0 / 68.2 ms per run |

- **Correction to my memo-15 figure.** `memo-15-work/bonnie-rebase.md` §2 gave "outside the graph 6.2 / 9.8 / 10.7 ms" and asked T5 where
  it goes. It is not sampler or Dart time: it is the 32nd graph spread over 31 tokens plus the slow first graph. True outside-graph time
  is about 1 ms per token. T5 is answered from this JSON; no instrument is needed.
- **The extra graph is the known unused final decode** (campaign 1 R48, about 3 %; owner decision 3 of campaign 2, 2026-11-12: the
  metric is kept "unused final decode included"). It is closed by that decision and listed in §5 only with its price.
- **The first graph is slow because the KV cache has been swapped out.** Its excess sits in the unnamed ops (medians, stock / no-sub:
  Yi 10.1 / 3.5, Llama-2 92.7 / 77.6, DeepSeek 72.1 / 60.0 ms), with 920 / 5, 15,290 / 12,334 and 10,925 / 8,044 major faults in that
  one graph and under 1.6 MB of block reads in the whole decode. Major faults without storage reads are zram swap-ins (kernel reading,
  not re-checked this round). The process's anonymous resident memory at the first chunk is 37 to 96 MB with 121 to 197 MB in swap
  (`mem_first`, five runs read), and rises by 64 to 105 MB on Llama-2 during decode. The KV cells in use at the first decode graph are
  about 5.5 / 43.7 / 41.0 MB (157 positions; q8_0 K and V buffer 17.8 / 142.6 / 133.7 MB at nCtx 512, `c2-kvclear`), i.e. about 1,300 /
  10,700 / 10,000 pages, the order of the fault counts. So the prefill writes the KV, the kernel compresses it during the 18 to 37 s
  prefill while our touch pass keeps the file pages young, and `FLASH_ATTN_EXT` pays the swap-in at token 1: about 6 to 7 µs per fault.
  This is the "transient in runs that started fully resident" that memo-14 §1.1 left open (KV named there as a guess).

## 4. Levers, priced at 1,555 MHz with no-sub on (ms per metric token; *estimated* unless marked)

| # | lever | arm | numerics | price Yi / Llama-2 / DeepSeek | P | what kills it |
|---|---|---|---|---|---|---|
| K1 | **Keep the KV cells in use out of zram:** `mlock` the used prefix of each layer's K and V (grown per token; 6.5 / 52.4 / 49.2 MB at 188 positions, under the 64 MiB limit the JSON reports, `memlock_rlimit` 67,108,864; R78 P5: a 64 MiB lock held). Fallback: the touch thread also walks the KV ranges during the prefill | A (the runtime's own buffer, no copy) | bit-identical | −0.1 to −0.7 / **−2.5 to −5.7** / **−1.9 to −2.6** (low end: only the unnamed-op excess goes; high end: the whole first-graph excess) → 6.13-6.16 / 5.26-5.35 / 5.41-5.43 tok/s | 0.55 that Llama-2 and DeepSeek both gain ≥ 1.9 ms | token-1 major faults stay above 2,000 on Llama-2 or DeepSeek; `mlock` fails; `wait_lost_mb` or decode reads rise (50 MB of pinned memory pushes file pages out: Llama-2 and DeepSeek sit at the cache ceiling, memo-14) |
| H1 | **Leaner exact Q6_K dot for the head.** The NEON kernel spends, per 128 weights, about 38 vector ops unpacking (10 + 8 + 12 + 8), 8 dots, and 8 `vaddvq_s32` each followed by a scalar multiply by the sub-block scale. Building the 6-bit value with shift-left-insert (no low-nibble mask, no `orr`, no `shl`) and multiplying four dot sums by a scale vector once (3 pairwise adds + 1 multiply-accumulate) gives about 42 vector ops against 54 to 62: ratio 0.68 to 0.78. Integer sums are exact, so the result is the same bits | A | bit-identical | −1.6 / −0.8 / −2.5 centre (bands −0.8 to −2.9 / −0.4 to −1.5 / −1.3 to −4.6). Centre uses no-sub's realised share on the phone (a 0.67 op ratio gave 0.84 time: half) | 0.5 for ≥ 1 ms on Yi and DeepSeek | the kit's own build already has ≤ 48 vector ops per 128 weights (objdump); host one-thread head time ratio above 0.92; any per-chunk PPL difference |
| H2 | **Head screen through a Q4_0 copy** (campaign 2's `GGML_HEAD2`, already in the runtime; = memo-15's Y4, never run): screen all rows at the no-sub Q4_0 rate (6.2 / 3.1 / 10.0 ms), exact Q6_K on the top M | **A′** (copy 1 of the 2026-11-27 decision; 147 / 74 / 236 MB at 4.5 bits) | declared (campaign 2 *host*: +0.01 %); greedy tokens must be equal | −5.3 / −2.7 / −8.4 if the screen runs at the plain no-sub rate; band × 0.6 to 1.0 | 0.4 for ≥ 3 ms on Yi and DeepSeek with the copy resident | A′'s residency gate (the copy displaces file pages: net loss); argmax outside the picked set on any prompt of the set; PPL above budget at either batch setting |
| KV1 | Exact rewrite of the flash-attention inner loop for a q8_0 V (dequantise and accumulate in one pass; on Yi reuse the dequantised V row across the 8 query heads of a KV head), same float operations in the same order | A | bit-identical if the order is kept | −0.5 to −2 on Llama-2 at the official prompt's length; about three times that at a full nCtx 512; Yi and DeepSeek unknown until T1 | 0.3 | T1 shows `FLASH_ATTN_EXT` under 3 ms per token; any chunk differs |
| – | Unused final decode (the 32nd graph) | – | none | −5.0 / −5.7 / −5.7 (tok/s × 32 ÷ 31: 6.33 / 5.36 / 5.52) | – | **closed by owner decision** (campaign 2 decision 3); reopening it is the owner's |
| – | Outside-graph time (sampler, detokenise, stream) | – | – | at most −1.0 each; `VOLLIE_SAMPLER_BYPASS` is already on | – | closed by size |
| – | q, k, v, o projections, attention-specific | – | – | fusing the three mat-vecs that share an input saves 64 of about 600 barriers: under −0.1 (R72 L6: 0.21 ms for 617 nodes). Layer-0 q/k/v by token id: −0.5 / −1.2 / −1.2, needs a table of 1.3 GB or more (memo-11 §3.9), not in A′ | – | closed by size; this bucket moves only with the next general Q4_0 kernel lever (memo-16's ceiling) |
| – | Attention numerics (heads, sublayers) | – | change | constant heads killed (E-T32, Yi 1.0253, DeepSeek 1.0664); one attention sublayer is 1.2 / 2.0 / 2.0 ms and H7 found pairs at +11.7 % (Mistral; not screened on the three subjects) | – | closed on host numbers; the +5 % budget is unspent but nothing here buys ms with it |

Stack of the bit-identical choice-A levers (K1 + H1, centres; KV1 not counted): −2.0 / −4.9 / −4.8 ms per metric token → about
**6.21 / 5.32 / 5.49 tok/s** (*estimated*) from 6.13 / 5.19 / 5.35. With H2 in place of H1 on A′: about 6.35 / 5.38 / 5.67.
**Nothing in the rest changes the campaign's standing:** the rest is 51 to 79 ms of a 163 to 193 ms token, and 59 to 74 % of it is the
same Q4_0 mat-vec as the FFN. P(12 tok/s on all three) stays under 0.001 (judgement).

Upstream check (web, 2026-12-06): a search lists llama.cpp PR #19360, "arm64: q6_K repack gemm and gemv (dotprod)", as merged, and the
i8mm Q6_K kernels of PR #13519 / #15277. I did not verify their contents or numbers. i8mm is absent on the A78 (memo-16), and a repack
path is a copy (A′), so neither replaces H1 on choice A; if Tom adopts anything from #19360 it goes to H2's column.

## 5. Test list (host, for Tom)

| # | test | kill / what it settles |
|---|---|---|
| T1 | Full op table of a one-token decode graph (`GGML_CPU_PROF=1` without `GGML_CPU_AB_TOKEN`, flash attention on, KV q8_0, nCtx 512, four threads) at about 160 and about 500 positions, three subjects; name the 11 `MUL_MAT` per layer | splits `unnamed`; KV1 is closed if `FLASH_ATTN_EXT` is under 3 % of the graph at 160 positions on all three |
| T2 | H1 kernel behind an env switch (off by default): per-chunk PPL equal to the freeze build at `-b 512`, `-ub 32`, `-ub 1`; `llvm-objdump` vector-op count per 128 weights of the kit build's `ggml_vec_dot_q6_K_q8_K`, stock and new; host head-op time ratio, one and four threads | any chunk differs; stock ≤ 48 ops or new ≥ 46; one-thread ratio above 0.92 |
| T3 | K1 as code: `mlock` of the used K and V prefix per layer, grown per token, unlocked at `llama_memory_clear`; one `c2-kvlock` line per run (bytes, rc, errno); identity as T2 | any chunk differs; the lock cannot be released cleanly with `VOLLIE_KV_DONTNEED=1` |
| T4 | H2 on the three subjects with the existing `GGML_HEAD2` knobs: PPL at `-b 512` and `-ub 1` (40 chunks, then the full set), greedy tokens on the official prompts, the screen's `in_set` rate | above same-build stock × 1.005 on any subject, or any greedy token differs |
| T5 | KV1 only if T1 keeps it: fused dequantise-and-accumulate, identity as T2 | any chunk differs |

## 6. Try list (device; one kit, one pre-registration, only after §5)

- **D1 (K1):** KV lock off / on as ABBA decode arms (R80's design, no-sub on in both). Read: token-1 major faults, the first graph's
  unnamed-op time, `mem_first` anonymous memory, `wait_lost_mb`, decode reads, decode time ratio. Kill as in §4.
- **D2 (H1):** head kernel off / on in the same kit; the per-token `head=` field is the reading (it moves little from token to token in R80, so a
  few quads per subject should resolve 1 ms; the pre-registration sets the number). Kill: `head` ratio above 0.95 on Yi and DeepSeek.
- **D3 (instrument, same kit):** print `FLASH_ATTN_EXT`, `RMS_NORM`, `ROPE`, `ADD` on the per-token line (0015 / 0018's line), and the
  per-clock ratios Tom's Yi-gap note asks for.
- **D4 (H2, A′):** only if T4 passes and the lead wants an A′ column; stock with the copy resident and the lever off is its base.

## 7. Next questions (ranked; input to the lead, not a queue)

1. Does K1 remove the token-1 swap-in without costing file pages on Llama-2 and DeepSeek (T3, D1)? It is also the first lever that
   helps the first token of every real reply, not only the benchmark.
2. Why does the kernel compress KV pages written seconds earlier: is it our own touch pass (file pages kept young, so reclaim takes
   anonymous memory)? If so the touch period during the prefill is a free parameter.
3. What is in `unnamed` besides KV attention (T1), and what the four unnamed `MUL_MAT` per layer are.
4. Owner: is the unused final decode still to be left in under campaign 3 (−5.0 to −5.7 ms per metric token, +3.2 % tok/s)?
5. The phone runs a q8_0 KV with flash attention; the gate's `llama-perplexity` runs use its defaults. Was the budget checked on the
   phone's KV type (a question for the lead's books, not a lever)?

## Sources

- R80 JSON, R80-result.md (with its correction), `memo-16-work/tom-yi-gap.md`, `tom_yi_clock.py`, R78-result.md, R72-result.md (L5 to
  L7), memo-14-residency.md, memo-15-next-lever.md, `memo-15-work/bonnie-rebase.md`, campaign 2 CAMPAIGN.md (decision 3).
- Source read: `lab/llama.cpp-c3r44/ggml/src/ggml-cpu/arch/arm/quants.c` (`ggml_vec_dot_q6_K_q8_K`, NEON branch),
  `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_flash_attn_ext_f16`), `patches/llama.cpp/0001-cpu-runtime.patch` (profiler).
- Web (2026-12-06, search results only, contents not verified): <https://github.com/ggml-org/llama.cpp/pull/19360>,
  <https://github.com/ggml-org/llama.cpp/pull/15277>,
  <https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction>,
  <https://developer.android.com/topic/performance/memory/guide/system-wide-memory> (major faults and zram on Android).
