# memo-20 host tests T10 to T17 (Tom, 2026-12-10)

Owner released memo-20 section 8 on 2026-12-10 (a below-goal result is wanted; copies allowed for E6 and G2; E3 judged by the
budget alone; identity under a state-dependent design = reproducible given the logged shard design; sidecars allowed). Order
run: T10, T11, then T16, T17, then T12, T13, T14, T15. Every number here is *host* (Apple M4 Pro, relative only) or *estimated*;
inputs taken from device rounds are labelled *device*. Nothing here was measured on the phone.

**Host state.** The laptop ran at load average 38 to 53 for the whole session (other agents' work; swap near full). Timings
are contaminated (T12, T14) and perplexity runs ran 5 to 10 times slower than usual; see the deviations in T13, T17.

**Patches** (new, in `patches/llama.cpp-c3/`; they apply in order on c3 0001-0014 over base `620d2225c`; c3 0015 does not apply
after 0006 in this tree, so the new series was built on 0001-0014 only; README not edited, Annie's):

| patch | knob (unset = off) | files | what |
|---|---|---|---|
| 0023-b7-emu | `VOLLIE_X3_EMU_B7=f` (0 < f < 1, with `VOLLIE_X3_EMU=2`) | ggml-cpu.c | 0006's Q4_0 GPU-row emulation as two tile16 partial sums over columns [0, f·nb) and [f·nb, nb); when the input is `MUL(RMS_NORM(x), gamma)` the kernels read x·gamma and apply 1/sqrt(mean+eps) last; not `attn_output`; scalar reference does the same |
| 0024-att-skip | `VOLLIE_ATT_SKIP=l,l` | src/models/llama.cpp | E3: the listed layers skip attn_norm and attention (ffn_inp = layer input); last-layer get_rows kept |
| 0025-e6-index | `VOLLIE_E6=1` | arch/arm/quants.c, ggml-cpu.c | E6: per Q4_0 tensor, a sorted fp16 table of distinct block scales (at most 2,048) and an 11-bit index stream built on first use; the one-row Q4_0 vec_dot path reads d = table[index] (NEON copy of the stock dot). Bit-identical by construction when every tensor has at most 2,048 scales |
| 0026-g2-reenc | `VOLLIE_REENC=g2`, `VOLLIE_ACT64=1` | llama-model-loader.cpp, quants.c | G2: at load, re-encode every Q4_0 tensor with one scale per 64 weights (Q4_0 rule on 64 values, fp16 d stored on both blocks), escapes (block pair kept as is) when the pair's error is above 3 % relative or above 3 % of the tensor's mean block energy, per-tensor escape log; needs `--no-mmap`. ACT64: Q8_0 activations with one scale per 64 |

Builds (lab, not tracked): `lab/llama.cpp-c3t20/build` (0023 compiled in, stock flags), `build-e3` (0023+0024),
`build-e6` (0023-0026, `GGML_CPU_REPACK=OFF`, `GGML_LLAMAFILE=OFF` so every Q4_0 product goes through the one-row vec_dot path
that E6 hooks), `build-m` (Metal, libllama for the dump tool).

## T10: planes or sketch for N7

Script `tom_t10_planes.py` (Q6_K decode asserted equal to gguf-py; selftest), outputs `tom-t10-out/{yi,llama2,deepseek}.txt`.
Truth = the exact head argmax on each dumped row (equal to the dump token on 1.0000 of rows). *host*.

`qh` plane = the top 2 bits of each 6-bit weight, centred (+7.5 in units of 16), times the scale. Variants: `s` = d·sc (with
sub-block scales), `d` = d only, `n` = no scale.

| subject (set rows) | plane-s miss at 16 / 64 / 256 | worst rank | sketch r512 top-256 / 1,024 / 4,096 | sketch r256 top-1,024 / 4,096 |
|---|---|---|---|---|
| Yi (3,519) | 3 / 0 / 0 | 21 | 0.9886 / 0.9980 / 0.9997 | 0.9903 / 0.9989 |
| Llama-2 (3,629) | 0 / 0 / 0 | 4 | 0.9986 / 0.9997 / 0.9997 | 0.9992 / 0.9997 |
| DeepSeek (2,730; CPU set 2,765) | 0 / 0 / 0 (CPU set 1 / 0 / 0) | 8 (20) | 0.9817 / 0.9960 / 1.0000 (CPU set 0.9779 / 0.9957 / 1.0000) | 0.9817 / 0.9996 |

Official and phone dumps (32 rows each): plane-s misses 0 at 16 on all; sketch r512 top-1,024 = 1.0000 on all.
Without sub-block scales the plane is useless (`d`: exact token in top 64 on 0.0000 of Yi and DeepSeek rows; Llama-2 0.0245):
d and sc each take both signs, so dropping sc flips about half the sub-blocks.

**Kill verdict.** Planes miss more than 0.5 % at 64 on any subject: **not met** (0 misses at 64 everywhere with sub-block
scales); B9 stays open, and only in the `s` form (2 bits plus the 6-bit sub-block scales). Rank 512 under 0.98 on any subject
(at the test's top 1,024 and 4,096): **not met** (lowest 0.9957). Note for the lead: at top 256, rank 512 is 0.9779 on
DeepSeek's CPU cross-check set and rank 256 is under 0.98 at top 1,024 on DeepSeek (0.9817 set, 0.9805 CPU set), so a
sketch shortlist of 256, or rank 256, would not pass.

## T11: is Llama-2's official tau a property of the prompt?

Scripts `tom_t11_spread.py` (selftest), `tom_t11_retrain.sh`; outputs `tom-t11-out/spread-1500.txt`,
`tom-t11-out/llama2-spread-3000.txt`. Head retrained on memo-09's 3,000 prompts with `tools/c3_head_train.py --tok`
(`lab/c3/head/m19/llama2/head-tok3000.pt`, log `train-head3000.log`). *host*.

1,500-prompt heads (memo-19): Llama-2 official tau 1.185 sat at about the 6.7th percentile of first windows and 3.7th of all
windows; Yi official at about the 67th to 69th; DeepSeek at about the 20th to 25th.

After the 3,000-prompt retrain (Llama-2): set top-1 0.4865 (1,500-prompt head 0.449; memo-09 0.497), set tau 1.437; held-out
top-1 0.472; official top-1 0.226, tau 1.2308; phone 0.097, tau 1.067. Spread: first windows (n 30) tau p10 1.231, median
1.455; all windows (n 107) p10 1.280, median 1.455. Official 1.2308 has 2 of 30 first windows below it (6.7 %) and 5.6 % of all
windows below it. About 0.038 of the −0.048 top-1 gap was training-set size.

**Kill verdict.** Official value below the set's 10th percentile on Llama-2 after the retrain: **met** on all windows (5.6 %);
on first windows it sits exactly at p10 (6.7 % below). Plan every Llama-2 row at the official value. Llama-2's low official
value is mostly a property of that prompt (Yi's official prompt is above its median, DeepSeek's in the lower quartile).

## T16: B7 as a discrete-event run

Script `tom_t16_des.py` (demo asserts the constant mode reproduces Bonnie's `body_ms`), output `tom-t16-out.txt`. Inputs:
R76's x4sg p10/p50/p90 rows of `lf_us`, `e2s_us`, cold launch against host gap (*device*), Bonnie's analytic model unchanged
(bonnie_base19 → bonnie_inv20 → ebony_inv20 → joint20). Outputs *estimated*. `qgap` = the host gap between queued kernels
(unmeasured; ED1).

| at 2,150 (k 2), gain ms per token | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| B7, qgap 0 | 16.51 | 16.13 | 15.40 |
| B7, qgap 0.02 | 14.39 | 14.80 | 14.20 |
| B7, qgap 0.06 | 11.52 | 12.26 | 11.95 |
| B7, qgap 0.148 (R76 relaunch gap) | 6.18 | 6.88 | 6.90 |
| same, against the constant-valued base, qgap 0.02 / 0.06 / 0.148 | 8.41 / 5.55 / 0.21 | 8.54 / 6.00 / 0.62 | 8.00 / 5.75 / 0.71 |
| analytic joint20 B7 (o cold) | 6.33 | 5.84 | 5.36 |
| B7 + own term last + head chunks 0.05, qgap 0.02 | 20.45 | 22.85 | 21.43 |

Caveat: the DES base pass is 7.8 to 8.8 ms slower than the constant-valued base at 2,150 (the base's ~0.1 ms inter-group host
gaps go cold about 30 % of the time by R76's 0.1 ms row); B7 gains part of its DES margin by removing those gaps. Against the
constant-valued base, the gain falls to 0.2 to 0.7 ms per token at qgap 0.148, so B7's price hinges on ED1.

Warming `o`: head chunks of 0.025 to 0.2 ms bring `o`'s cold share from 0.25 to 0.000 on Yi and DeepSeek but not on Llama-2
(0.097 to 0.25; its head work per layer is short). Own term last alone is partial (Yi 0.249). Own term last plus 0.05 ms chunks
gives 0.000 on all three (GPU idle before `o` 24 to 55 µs). Chunk enqueue cost charged at 14 µs / 4 per chunk.

**Kill verdict.** B7 under 3 ms per token on any subject at 2,150: **not met** on the DES (lowest 6.18 at qgap 0.148). It
would be met against the constant-valued base at qgap 0.148 (0.21 to 0.71); the reading depends on ED1's queued gap.

## T17: B7's numerics in the CPU emulation

Queue `tom_t17_queue.sh` (finished 03:43, 2026-12-11), log `lab/c3/logs/t20/queue-t17.log`, per-run logs in `lab/c3/logs/t20/`.
Build `lab/llama.cpp-c3t20/build` (c3 0001-0014 + 0023), `-t 8 -ngl 0`, *host*.

**Identity** (every knob unset against the stock build `lab/llama.cpp-c3/build`, per-chunk values equal on every chunk):

| subject | `-b 512` (4 chunks) | `-ub 32` (4) | `-ub 1` (2) |
|---|---|---|---|
| Llama-2 | 5.8104 6.3386 7.0099 7.9916 | 5.7851 6.3350 7.0107 7.9935 | 5.7791 6.3466 |
| Yi | 5.0145 6.9742 7.4150 8.4733 | 5.0084 6.9175 7.3651 8.4080 | 5.0373 6.9391 |

**B7** (`VOLLIE_X3_EMU=2 VOLLIE_X3_EMU_B7=0.42`: the emulated GPU rows as two partial sums over columns [0, 0.42 nb) and
[0.42 nb, nb), norm scale last) against the same build with knobs unset; "lane" = `VOLLIE_X3_EMU=2` alone:

| subject | setting | stock | lane | lane + B7 | B7 / stock | B7 / lane | running-PPL ratio B7 / stock, min to max over chunks |
|---|---|---|---|---|---|---|---|
| Llama-2 | `-b 512`, 40 chunks | 7.4071 | 7.4057 | 7.4058 | 0.9998 | 1.0000 | 0.9960 to 1.0003 |
| Yi | `-b 512`, 40 chunks | 7.6966 | 7.6816 | 7.6827 | 0.9982 | 1.0001 | 0.9951 to 0.9997 |
| Llama-2 | `-ub 1`, 10 chunks | 8.9745 | – | 8.9726 | 0.9998 | – | 0.9965 to 1.0012 |
| Yi | `-ub 1`, 10 chunks | 9.0047 | – | 9.0038 | 0.9999 | – | 0.9958 to 1.0024 |

**Kill verdict.** Above same-build stock x 1.01: **not met** on either subject at either setting (largest ratio 0.9999; largest
running ratio 1.0024). B7's split adds nothing measurable over the lane's own numerics (B7 / lane 1.0000 and 1.0001).
DEVIATION: `-ub 1` ran 10 chunks, not 40 (host load). Not run: greedy tokens on the prompt set (an emulated CPU decode of the set
is hours on this host); B7's label rests on the perplexity rows above.

## T12: E6

Bench (`tom_t12_e6.c`, outputs `tom-t12-out/`): e6_k1 and e6b_k1 (indices read 8 blocks at a time) bit-equal to 0017's
dot_k1 and stock's dot on 448 rows (2,000 distinct scales; 17.375 bytes per 32 w against Q4_0's 18). Android count
(`ndk-count.txt`): per 32 w, 0017 8.00 vector / 4.50 load-store / 3.50 scalar (32.0 instructions per 64 w); e6_k1 7.00 / 5.00 /
9.50 (43.0); e6b_k1 7.00 / 4.62 / 3.62 (30.5). Host time (*host*, load 46 to 52): e6_k1 / 0017 best/best 1.130 to 1.166, medians
1.165 to 1.179; e6b_k1 / 0017 best/best 0.943 to 0.975, medians 0.981 to 0.995.

ggml identity (patch 0025 in build-e6, queue `tom_t12_queue.sh`, log `lab/c3/logs/t20/queue-t12-t13.log`, finished 00:55),
VOLLIE_E6=1 against the same build with the knob unset, per-chunk values (*host*):

| subject | `-b 512` (4 chunks) | `-ub 32` (4) | `-ub 1` (2) |
|---|---|---|---|
| Llama-2 | 5.7960 6.3465 7.0095 7.9912, equal | 5.7585 6.3287 7.0014 7.9821, equal | 5.7878 6.3284, equal |
| Yi | 5.0304 6.9692 7.4056 8.4401, equal | 5.0233 6.9392 7.3882 8.4410, equal | 4.9855 6.9142, equal |

E6 took every Q4_0 tensor on both subjects: 224 of 224, none over 2,048 distinct scales (largest 1,949 on Llama-2, 1,790 on Yi;
the knob's per-tensor log lines are in the e6-* logs).

Rerun at load 15 (2026-12-11 05:00, runs f to h in `tom-t12-out/host-runs.txt`, IQR now tight): e6_k1 / 0017 median 1.167 to
1.183; e6b_k1 / 0017 median 0.977 to 0.997 (best/best 0.982 to 1.008).

**Kill verdict.** Any chunk differs: **not met** (every chunk equal, three settings, two subjects). Kernel above 1.10 x 0017
closes the CPU side: **met for the per-block form e6_k1** (best/best 1.13 to 1.17), **not met for the group form e6b_k1** (0.94
to 0.98); adopted on the CPU only under 1.05: e6b_k1 is under it by best/best on a host at load 46 to 52 (medians 0.98 to 0.995).
The hook in patch 0025 calls the per-block form, so E6 on the CPU needs the e6b form written into the patch before adoption; the
identity above holds for the numerics either form computes (both bit-equal to stock in the bench).

## T13: G2 (and N3) re-encode, 40 chunks

Queue `tom_t13_queue.sh` (build-e6, `-t 4`, `-lm none`; first start at 00:55 failed on `--no-mmap`, which this tree does not
have, and was restarted with `-lm none` at 01:33; the failed logs are in `lab/c3/logs/t20/old/`). G2 = `VOLLIE_REENC=g2`
(weights re-encoded at load, one scale per 64, escapes at 3 % relative or 3 % of the tensor's mean block energy) plus
`VOLLIE_ACT64=1` (activations one scale per 64), against the same build with knobs unset. Escaped blocks over all Q4_0 tensors:
Yi 0.605 %, Llama-2 0.766 %, DeepSeek 0.634 % (the knob's per-tensor log lines). *host*:

| subject | stock `-b 512` (40) | G2 | ratio | stock `-ub 1` (10) | G2 | ratio |
|---|---|---|---|---|---|---|
| Yi | 7.6862 | 7.7812 | 1.0124 | 8.9958 | 9.1894 | 1.0215 |
| Llama-2 | 7.4054 | 7.4968 | 1.0123 | 8.9651 | 9.0353 | 1.0078 |
| DeepSeek | 8.2228 | 8.3218 | 1.0120 | 9.7007 | 9.8008 | 1.0103 |

Running-PPL ratios over chunks: Yi 1.0095 to 1.0810 at `-b 512` and 1.0215 to 1.0896 at `-ub 1` (the first chunks carry the
high values); Llama-2 0.9890 to 1.0141 and 0.9935 to 1.0086; DeepSeek 1.0018 to 1.0143 and 1.0013 to 1.0103.

**Kill verdict.** Above same-build stock x 1.035 on any subject: **not met** (largest 1.0215, Yi at `-ub 1`). Yi's `-ub 1`
ratio is the one to carry into the budget: with E3 (1.0153 on Yi) the two together would not fit under 1.035 unless they
combine sub-additively; not measured together. N3: **not built** (needs memo-19's N3 definition; blocked). DEVIATION: `-ub 1`
10 chunks, not 40.

## T14: G2's grouped kernel

Bench `tom_t14_g2.c` (k = 1 and 2, escape fix-up included), counter `tom_t14_count.py`; outputs `tom-t14-out/host-runs.txt`,
`g2-ndk.s`, `ndk-count.txt`. Identity: the G2 kernel equals the scalar reference bit for bit (escape share 1.03 % on the
bench rows). Android build: NDK r28 `aarch64-linux-android28-clang -O3 -march=armv8.2-a+dotprod+fp16`, T1's classifier and A78
pipe rules.

| per 32 w per position | vector-pipe ops | loads/stores | A78 floor per 64 w |
|---|---|---|---|
| 0017 k1 (T1) | 8.00 | 4.50 | 7.0 cycles |
| G2 k1 main loop | 6.00 | 2.50 | 5.5 |
| G2 escape loop (about 1 % of pairs) | 7.00 | 3.00 | 7.0 |
| G2 k1 effective (1.03 % escapes) | about 6.01 (*estimated*) | | |
| G2 k2 main loop | 4.75 | 2.00 | 4.5 |

Host time (*host*, one thread, load 38 to 39 at the time): G2 k1 / 0017 k1 best/best 0.774 / 0.808 / 0.812 over three runs,
medians 0.634 / 0.787 / 0.937 with IQRs as wide as 0.40 to 1.47. G2 k2 / 0017 k2 best/best 0.775 / 0.600 / 0.714.

Rerun at load 15 (2026-12-11 05:00, runs d to f, 31 trials): G2 k1 / 0017 k1 median 0.777 to 0.778 (IQR 0.770 to 0.786),
best/best 0.766 to 0.786; G2 k2 / 0017 k2 median 0.754 to 0.755. Identity re-checked in each run.

**Kill verdict.** More than 6.5 of 8 at k = 1: **not met** (6.0). Host time above 0.82 of 0017: **not met** (0.777 median in the
clean rerun; the load-39 runs a to c gave best/best 0.774 to 0.812 with wide IQRs).

## T15: E3, two attention sublayers skipped

**Selection** on wikitext-2 train (`tom_t15_select.sh`, `tom_t15_pairs.py`, outputs `lab/c3/t15/*-singles.out`, `*-pairs.out`;
*host* float32 screen on Metal through Ebony's `ebony_att20.py`). Singles were screened on 2 chunks of slice A. Then every
non-adjacent pair of the six best singles from layer 2 on was screened on 6 chunks of slice B. The best pair per subject (ratio
to dense on slice B) is: Yi 5,15 (0.9891), Llama-2 13,30 (0.9669), DeepSeek 15,26 (1.0032).

**40 chunks of wikitext-2 test** (`tom_t15_queue.sh`, Metal build `lab/llama.cpp-c3t20/build-m`, `-ngl 99`, same build with the
knob unset as stock; log `lab/c3/logs/t20/queue-t15.log`), *host*:

| subject | set | stock `-b 512` | E3 `-b 512` | ratio | stock `-ub 1` | E3 `-ub 1` | ratio |
|---|---|---|---|---|---|---|---|
| Yi | 5,15 | 7.6670 | 7.7846 | 1.0153 | 7.6671 | 7.7846 | 1.0153 |
| Llama-2 | 13,30 | 7.4059 | 7.4000 | 0.9992 | 7.4058 | 7.3999 | 0.9992 |
| DeepSeek | 15,26 | 8.2102 | 8.4954 | **1.0347** | 8.2100 | 8.4954 | **1.0348** |

**Greedy page** (`tom_t15_greedy.py`, output `tom-t15-greedy.txt`: the prompt set, 128 tokens, Metal dump tool, stock against E3,
four replies per subject printed side by side):

| subject | identical replies | tokens equal by position | median first divergence (reply token) |
|---|---|---|---|
| Yi | 1 of 32 | 0.085 | 4 |
| Llama-2 | 2 of 32 | 0.192 | 15 |
| DeepSeek | 0 of 32 | 0.111 | 6 |

The replies read as fluent and on topic. They are different texts, not damaged copies: Yi's prompt 0 names a different donor of
the UN land, and prompt 1 gives a different framing of Denali. The page is for the owner to read; E3 is judged by the budget
alone (owner, 2026-12-10).

**Kill verdict.** Above stock x 1.02 on any subject: **met on DeepSeek** (1.0347 at `-b 512`, 1.0348 at `-ub 1`). Not met on Yi
(1.0153) or Llama-2 (0.9992). E3 at the sets chosen on train text is therefore closed for DeepSeek. The train-text screen picked
DeepSeek's pair at 1.0032, and the test text gives 1.035, so the screen did not transfer on DeepSeek. On Llama-2 the screen's
gain (0.967) also mostly disappears on test text (0.999).

## Blockers and deviations

- Host load 38 to 63 for most of the session; the T12 and T14 timings were rerun at load 15 (above).
- `-ub 1` perplexity ran 10 chunks, not 40 (T13, T17).
- N3 (T13) not built.
- T17 greedy tokens not run (an emulated CPU decode of the set is hours on this host).
- T13's first start failed on `--no-mmap` (not a flag in this tree; `-lm none` is); restarted, 38 minutes lost.
- c3 0015 does not apply after 0006 at this base; 0023 to 0026 are built on 0001-0014.
