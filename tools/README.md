# Tools

Scripts that produced every number in `reports/`. They expect the lab workspace in
`docs/workspace.md` (models, text sets and llama.cpp builds under `lab/`, which git ignores). Where a script's
usage line says `lab/tools/...`, that is its path in the private workspace; here it is `tools/...`. Scripts
keep their names and places because the logs in `reports/` cite them by path.

## Reproduce and measure on the host

| script | does |
|---|---|
| `ppl.sh <tag> <model.gguf>` | **the quality gate**: wikitext-2-raw test + `lab/text/en.txt`, ctx 512, `llama-perplexity`; resumable |
| `reproduce.sh [--quick] [workdir]` | host reproduction of the no-phone claims: patched build, model sha256, knob bit-identity, wikitext-2 gate stock vs skip 118; resumable. Defaults are campaign 1's Granite file; `REPRO_URL`, `REPRO_SHA`, `REPRO_STOCK_REF`, `REPRO_SKIP_REF`, `REPRO_BUDGET`, `REPRO_HARD` select another model's file and values |
| `ppl_table.py` | perplexity → bits per byte, to compare models with different tokenizers |
| `quant_variant.sh <tag> <type> [args]` | requantize from the F16 reference with the same imatrix (`EXPERTS=` sets experts per token) |
| `host_bench.sh <tag> <model.gguf>` | host CPU-only `llama-bench` with the app's settings (FA, q8_0 KV), appends to `bench.csv`; relative numbers only |
| `cost.py <model.gguf>` | bytes read per token, active parameters, state size, from the GGUF |
| `sd888_estimate.py` | the bandwidth model used for estimates (superseded by device measurements, kept for the record) |
| `layer_k_sweep.sh` | per-layer expert-count sensitivity on the wikitext-2 *validation* split (needs `patches/llama.cpp/experiments`) |

## Measure on the phone

| script | does |
|---|---|
| `research_kit.md` | the card of the research kit (the "Run research kit" button in the app): what it runs and the result file |
| `research_parse.py <report.json>` | turns a research-kit JSON report (`reports/device/`) into tables, `results.csv` rows and R-log text; `--official` scores round 16, `--gate` the block-gated A/B |
| `build_android_bench.sh`, `bench_device.sh`, `BENCH_DEVICE.md` | cross-built `llama-bench`/`llama-perplexity` and a kit to run them on a phone via adb or Termux, with a CSV result format |

On a phone, Vollie's in-app speed test (`docs/tuning.md`) replaced the adb kit, since no device
was attached to the lab machine.

## Checks (`checks/`)

Host checks (bit-identity and kit-bug regressions). They expect the lab layout (`lab/checks/`).

| script | does |
|---|---|
| `kit_runs.sh`, `kit_runs.cpp` | cpu-prof/A-B window carry-over between kit runs |
| `ab_skip_id.sh` | a no-op skip A/B equals off |
| `q3k_x4_check.sh`, `q3k_x4_check.c` | the Q3_K x4 repack is bit-identical |
| `gate_r12.sh` | `research_parse.py --gate` on the r12 device JSON reproduces the worked example of `reports/memos/round13_plan.md` §B |
| `official_check.py` | runnable check of `research_parse.py --official` on a synthetic kit-r16 report with known answers |

## One-off analysis scripts (host)

Each answered one question in the research log and is kept so the number can be reproduced. They are not part
of the serving code. The last column lists the files in this repository that cite the script by name (found by
searching for its file name; the citation may use a shortened form).

| script | question it answered | cited in |
|---|---|---|
| `head2stage_fetch.py` | pull per-token output-head inputs from a running `llama-server` | `reports/memos/head2stage_fix.md` |
| `head2stage.py` | replay the two-stage output head on true head inputs: low-rank and low-bit screens | `reports/results.csv`, `reports/memos/head2stage_fix.md` |
| `head2stage_check.py` | reconcile the two head-evaluation routes against `llama-perplexity` | not cited by name |
| `head2stage_q8check.py` | does the Q8_K activation quantisation explain the gap between the two routes? | not cited by name |
| `head2stage_requant.py` | copy the served file with the tied head requantised Q6_K to Q4_0 (lab only) | not cited by name |
| `exps_requant.py` | PPL of a runtime Q4_0 copy of the routed experts (a host artefact, never served) | `reports/results.csv`, `reports/memos/last_3ms.md`, patch `0001` |
| `dense_acts.py` | per-token input statistics of every dense matrix product (column-skip candidates) | used by `dense_colskip.py` |
| `dense_colskip.py` | perplexity cost of skipping near-zero input columns of dense products | `reports/results.csv`, `reports/05_compute_less.md`, `reports/memos/dense_bytes_device.md`, `reports/memos/round14_plan.md` |
| `dense_headthr_check.py` | independent numpy check of the output-head case of `dense_colskip.py` | `reports/memos/round14_plan.md` |
| `draft_gate.py` | confidence-gated emission from saved logits of a target and a draft model | `reports/results.csv`, `reports/05_compute_less.md` |
| `expert_overlap.py` | expert overlap across consecutive decoded tokens, from `GGML_EXPERT_LOG` lines | `reports/04_campaign.md`, `reports/results.csv` |
| `ngram_sim.py` | acceptance of prompt-lookup (n-gram) speculation, simulated on a greedy sequence | `reports/04_campaign.md`, `reports/results.csv`, `reports/03_final.md` |

## `q3k_kernel/`

The round-10 audit of the Q3_K expert kernel on the A78: prototypes, a host bench and the NDK disassembly
mix. Its own [README](q3k_kernel/README.md) explains it; `bench.out` is the output of one run.

## Campaign 2 tools

*Added 2026-12-13 (Annie): the campaign 2 tools (prefix `c2_`), which had no entry. Purposes are taken from each file's header; the link is one file that uses the tool (others may too). Campaign 1's text above is unchanged.*

| script | does | used in |
|---|---|---|
| `c2_build_android.sh <llama.cpp> <outdir> [patch]` | cross-builds `llama-bench`, `llama-perplexity` and `llama-completion` for arm64 Android (SD888 flags, static, no OpenMP) with a sha256 list; campaign 1's `build_android_bench.sh` plus `llama-completion` | [memo-06](../campaigns/02-25toks-5pct/reports/memo-06-device-cli-kit.md) |
| `c2_build_kit.sh <tree> <app copy> [series dirs]` | builds the research APK (release, package `com.insaneutils.vollie.c2`) with the patched CPU module and `libllama.so` swapped into the app copy | [memo-30](../campaigns/02-25toks-5pct/reports/memo-30-kit-r27.md) |
| `c2_research_parse.py <report.json>` | parses research-kit reports of kits r17 to r30 (stdlib only; `--min-mhz`) | [memo-30](../campaigns/02-25toks-5pct/reports/memo-30-kit-r27.md), [R52](../campaigns/02-25toks-5pct/prereg/R52-olmoe-stock-baseline-device.md) |
| `c2_official_prompt.txt` | the fixed prompt text of the official benchmark run by the kits | [memo-10](../campaigns/02-25toks-5pct/reports/memo-10-kit-r17.md) |
| `c2_skip_sweep.sh <llama dir> <model> <wiki.test.raw> <out> [setting...]` | full wikitext-2 perplexity per expert-skip setting (`VOLLIE_SKIP_*`), resumable | [R51](../campaigns/02-25toks-5pct/prereg/R51-olmoe-expert-skip-frontier-host.md) |
| `c2_head2_sweep.sh <llama dir> <model> <wiki.test.raw> <out> [setting...]` | the same sweep for the untied two-stage head (`0009-head2-untied`), alone and with skip, resumable | [R53](../campaigns/02-25toks-5pct/prereg/R53-olmoe-head2-host.md) |
| `c2_kvclear_tag_test.cpp` | host check of the tagged-pointer (TBI) logic of the KV-clear patch: mmap, fill, tag, madvise on the untagged address, check zeros and RSS drop | [R65](../campaigns/02-25toks-5pct/prereg/R65-kv-clear-untagged-two-models-device.md) |
| `c2_ws_trace.cpp` | page-touch tracer: which pages of the mmapped model file the runtime reads per phase (host page size) | [memo-18](../campaigns/02-25toks-5pct/reports/memo-18-residency-options.md) |
| `c2_ws_trace_ids.cpp` | logs selected expert ids and mixture weights per layer and token (prefill and greedy decode); the `--ids` input of `c2_ws_trace.py` | [memo-18](../campaigns/02-25toks-5pct/reports/memo-18-residency-options.md) |
| `c2_ws_trace.py` | turns a page-touch trace into an access spec (JSON, units on the phone's 4 KB pages) | [memo-18](../campaigns/02-25toks-5pct/reports/memo-18-residency-options.md) |
| `c2_pagecache_sim.py` | page-cache simulator (approximate LRU) for the official benchmark, fed by `c2_ws_trace.py`; *estimated* numbers only | [memo-18](../campaigns/02-25toks-5pct/reports/memo-18-residency-options.md) |
| `c2_prior_trace.py` | routing-prior dumps (`VOLLIE_PRIOR_DUMP`) to residency numbers; *estimated* only | [memo-25](../campaigns/02-25toks-5pct/reports/memo-25-routing-prior-host.md) |

## Campaign 3 tools

*Added 2026-12-13 (Annie): the campaign 3 tools (prefix `c3_`), which had no entry. Same source and rules as above. `checks/` has no campaign 2 or 3 files.*

| script | does | used in |
|---|---|---|
| `c3_freeze.sh yi15-6b\|llama2-7b\|deepseek7b` | freezes one subject: publisher weights to F16, Q4_0 re-made and compared byte for byte, full wikitext-2 PPL (owner's laptop), resumable | [memo-10 freeze](../campaigns/03-dense15-5pct/reports/memo-10-work/clyde-freeze.md) |
| `c3_gguf_inventory.py <gguf-py dir> <path-or-url>` | byte inventory of a GGUF from its header only (range requests for a URL): bytes per tensor group and per token, head type, what the phone build repacks | [memo-06 screens](../campaigns/03-dense15-5pct/reports/memo-06-work/tom-screens.md) |
| `c3_colskip.py` | host PPL of input-side (column) sparsity on the dense mat-muls of a llama/qwen2 block, scored like `llama-perplexity`; generalises `dense_colskip.py` | [memo-02](../campaigns/03-dense15-5pct/reports/memo-02-host-screens.md) |
| `c3_h3_grid.sh` | the H3 grid of cells (sparsity:groups:dense-first-N) for one model with `c3_colskip.py`; one RESULT and one PERCHUNK line per cell | [memo-02](../campaigns/03-dense15-5pct/reports/memo-02-host-screens.md) |
| `c3_grp4_table.py` | per-layer neuron grouping (file order or clustered, groups of four) and train quantiles of each group's largest \|a\| from the dumped ffn_down inputs | [memo-06 screens](../campaigns/03-dense15-5pct/reports/memo-06-work/tom-screens.md) |
| `c3_colkern_bench.c` | host microbench: exact int4 column kernel against ggml's Q4_0 4x4 repacked gemv | [memo-02](../campaigns/03-dense15-5pct/reports/memo-02-host-screens.md) |
| `c3_k1v_bench.c` | host microbench of variants of the K1 column kernel (`0002-d-rows`) against the NEON Q4_0 4x4 gemv at the subjects' shapes, each checked bit for bit | [memo-08 K1](../campaigns/03-dense15-5pct/reports/memo-08-work/tom-k1.md) |
| `c3_a78_pipes.py <function.s>...` | counts vector-pipe use of a kernel's aarch64 assembly under Cortex-A78 issue rules; an issue-limit estimate, not a simulation | [memo-08 K1](../campaigns/03-dense15-5pct/reports/memo-08-work/tom-k1.md) |
| `c3_head_dump.cpp`, `c3_head_build.sh` | greedy chat decode with libllama dumping the last hidden state at every position (model-generic); the script builds the tool against a tree's libllama | [memo-09 head](../campaigns/03-dense15-5pct/reports/memo-09-work/tom-head.md) |
| `c3_head_prompts.py` | prompt files (dolly-15k, fixed split) for guess-head training and evaluation | [memo-09 head](../campaigns/03-dense15-5pct/reports/memo-09-work/tom-head.md) |
| `c3_head_show.py` | prints the greedy text of a `c3_head_dump` dump, per prompt | [memo-09 head](../campaigns/03-dense15-5pct/reports/memo-09-work/tom-head.md) |
| `c3_head_t1.py` | memo-09 T1: single-guess accuracy of model-free guess sources for exact batch-2 lookahead (counting only) | [memo-09 head](../campaigns/03-dense15-5pct/reports/memo-09-work/tom-head.md) |
| `c3_head_b2check.cpp` | is a batch-2 decode step bit-identical to two batch-1 steps? compares logits row by row | [memo-09 head](../campaigns/03-dense15-5pct/reports/memo-09-work/tom-head.md) |
| `c3_head_train.py` | trains and scores a Medusa-1 style next-next guess head on `c3_head_dump` dumps, with a ridge probe as lower bound | [memo-11](../campaigns/03-dense15-5pct/reports/memo-11-exotic.md) |
| `c3_eagle_train.py` | trains an EAGLE-1 draft layer on every-position dumps (model-generic) | [T23](../campaigns/03-dense15-5pct/reports/memo-21-work/tom-t23.md) |
| `c3_spec_ids.cpp`, `c3_spec_ids.sh` | upstream's `speculative-simple` at the base commit, changed to take token ids and print one `c3spec` line per run (host); the script builds it | [memo-12 ST1](../campaigns/03-dense15-5pct/reports/memo-12-work/tom-st1.md) |
| `c3_x3emu_check.c` | host self-check of `0006-x3-emu.patch`: NEON tile path equals the scalar reference bit for bit, and replay of R74's x3 identity lines | [memo-12 numerics](../campaigns/03-dense15-5pct/reports/memo-12-work/tom-numerics.md) |
| `c3_x4child.c` | child process of the x4d and x4e probe blocks of kit r35, so a GPU driver crash ends only the child | [R75](../campaigns/03-dense15-5pct/prereg/R75-x4-gpu-join-probe-device.md) |
| `c3_probe_parse.py <report.json>` | tabulates a c3 probe report (kits r29 onward: D2/D3, R72 rows, R74 x3, R75 x4 blocks) | [R76 result](../campaigns/03-dense15-5pct/reports/R76-result.md) |
| `c3_decode_parse.py <report.json>` | tabulates a kit r39/r42 decode report (R73 onward): conditions, load path, runs, residency, clocks, per-token split | [R73](../campaigns/03-dense15-5pct/prereg/R73-choice-a-stock-decode-device.md) |
| `c3_residency_parse.py <report.json>` | tabulates a kit r41 residency report (R78: rest curves, touch on/off, recovery arms, mlock probe); `--selftest` | [R78 result](../campaigns/03-dense15-5pct/reports/R78-result.md) |
| `c3_r89_parse.py`, `c3_r90_parse.py`, `c3_r92_parse.py`, `c3_r93_parse.py`, `c3_r94_parse.py` `<report.json>` | score rounds R89, R90, R92, R93 and R94 against their pre-registered lines (CPU + GPU lane against today's decode); `--selftest` | [prereg/](../campaigns/03-dense15-5pct/prereg/) |

## App build

*Added 2026-12-13 (Annie).*

| script | does | used in |
|---|---|---|
| `prod_build_aab.sh` | builds the signed Play Store App Bundle (Vollie 3.0.0+47) from an app copy with `patches/app-prod/0001-vollie-3.0.0.patch` applied; native libraries placed byte-identical, never rebuilt | [campaign 2 STATUS](../campaigns/02-25toks-5pct/STATUS.md), [patches/app-prod/README.md](../patches/app-prod/README.md) |
